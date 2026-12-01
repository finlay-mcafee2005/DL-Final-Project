"""Tests for the UN speeches/votes project.

Run with: uv run pytest test_un.py -v
Requires data/processed/ (build it with `uv run python un_data.py`).
"""

import json

import numpy as np
import pandas as pd
import pytest
import torch

import audio_tone
import plots
from comparison import EVAL_SPLITS, issue_rows, always_yes, best_threshold, last_session_vote, scores, target
from embed_cache import DEFAULT_MODEL, cache_dir, chunk_text, load_embeddings
from un_contrastive import (EXPERIMENTS, HYBRIDS, STAGE1, hybrid_decisions, mean_std, PairData, clip_logits, clip_loss, history_onehot,
                            optimizer_hparams, retrieval, train, train_contrastive)
from un_data import (ISSUES, OUT, TEST_START, VAL_START, VOTE_RECORD_GROUPS, load_processed,
                     load_split, vote_records)

pytestmark = pytest.mark.skipif(not (OUT / "speeches.csv").exists(),
                                reason="run `uv run python un_data.py` first")


@pytest.fixture(scope="module")
def data():
    return load_processed()


@pytest.fixture(scope="module")
def splits():
    return {s: load_split(s) for s in ["train", "val", "test", "test_heldout"]}


# ---------------------------------------------------------------- data: shapes, no NaNs

def test_one_speech_per_country_session(data):
    speeches, _, _ = data
    assert speeches["speech_id"].is_unique
    assert not speeches.duplicated(["iso3", "session"]).any()


def test_no_nans_in_required_columns(data):
    speeches, votes, resolutions = data
    assert not speeches[["speech_id", "iso3", "session", "year", "split", "text"]].isna().any().any()
    assert not votes[["speech_id", "undl_id", "vote"]].isna().any().any()
    assert not resolutions[["undl_id", "session", "title", "contested"]].isna().any().any()


def test_every_speech_has_votes_and_every_vote_a_speech(data):
    speeches, votes, resolutions = data
    assert set(speeches["speech_id"]) == set(votes["speech_id"])
    assert set(votes["undl_id"]) <= set(resolutions["undl_id"])
    assert (speeches["n_votes"] == speeches["speech_id"].map(votes.groupby("speech_id").size())).all()


def test_votes_are_yes_no_abstain(data):
    _, votes, _ = data
    assert set(votes["vote"]) == {"Y", "N", "A"}
    assert set(votes["last_vote"].dropna()) <= {"Y", "N", "A"}
    assert not votes.duplicated(["speech_id", "undl_id"]).any()


def test_votes_are_from_the_speech_session(data):
    speeches, votes, resolutions = data
    v = votes.merge(resolutions[["undl_id", "session"]], on="undl_id")
    v = v.merge(speeches[["speech_id", "session"]], on="speech_id", suffixes=("_vote", "_speech"))
    assert (v["session_vote"] == v["session_speech"]).all()


# ---------------------------------------------------------------- no time leakage

def test_splits_are_ordered_in_time(splits):
    train, val, test = (splits[s][0]["year"] for s in ["train", "val", "test"])
    assert train.max() < VAL_START <= val.min()
    assert val.max() < TEST_START <= test.min()
    assert splits["test_heldout"][0]["year"].min() >= TEST_START


def test_heldout_countries_never_in_train_or_val(splits):
    heldout = set(splits["test_heldout"][0]["iso3"])
    assert heldout
    for s in ["train", "val", "test"]:
        assert not heldout & set(splits[s][0]["iso3"])


def test_splits_do_not_share_speeches(splits):
    ids = [set(splits[s][0]["speech_id"]) for s in splits]
    assert sum(map(len, ids)) == len(set().union(*ids))


def test_history_only_uses_earlier_sessions(splits):
    for _, votes in splits.values():
        h = votes.dropna(subset=["last_vote_session"])
        assert (h["last_vote_session"] < h["session"]).all()


# ---------------------------------------------------------------- embeddings
# Built with `uv run python embed_cache.py`; skipped until the cache exists.

needs_embeddings = pytest.mark.skipif(
    not (cache_dir(DEFAULT_MODEL) / "meta.json").exists(),
    reason="run `uv run python embed_cache.py` first")


def test_chunks_keep_every_word_in_order_and_respect_the_limit():
    text = "Short one. " + "word " * 400 + "end. Another sentence here! And one more?"
    chunks = chunk_text(text, max_words=50)
    assert " ".join(chunks).split() == text.split()
    assert all(0 < len(c.split()) <= 50 for c in chunks)


@needs_embeddings
@pytest.mark.parametrize("kind,key", [("speeches", "speech_id"), ("resolutions", "undl_id")])
def test_every_row_has_one_finite_unit_embedding(data, kind, key):
    speeches, _, resolutions = data
    ids, X = load_embeddings(kind)
    meta = json.loads((cache_dir(DEFAULT_MODEL) / "meta.json").read_text())
    expected = (speeches if kind == "speeches" else resolutions)[key]
    if meta["limit"] is None:  # a --limit smoke-test cache only covers the first rows
        assert set(ids) == set(expected)
    assert len(ids) == len(set(ids)) == len(X)
    assert X.shape[1] == meta["dim"]
    assert np.isfinite(X).all()
    assert np.allclose(np.linalg.norm(X, axis=1), 1, atol=1e-4)


# ---------------------------------------------------------------- baselines

def test_scores_on_a_known_case():
    y = np.array([1, 1, 1, 0])
    assert scores(y, np.ones(4))["accuracy"] == 0.75
    assert scores(y, np.ones(4))["balanced_acc"] == 0.5
    assert scores(y, y.astype(float))["macro_f1"] == 1.0
    assert scores(y, np.array([0.9, 0.8, 0.7, 0.6]), best_threshold(y, np.array([0.9, 0.8, 0.7, 0.6])))["macro_f1"] == 1.0


@pytest.mark.parametrize("baseline", [always_yes, last_session_vote])
def test_baselines_give_one_probability_per_vote(splits, baseline):
    probs, threshold = baseline(splits)
    for s in EVAL_SPLITS:
        assert len(probs[s]) == len(splits[s][1])
        assert ((probs[s] >= 0) & (probs[s] <= 1)).all()
    assert 0 <= threshold <= 1


def test_last_session_vote_beats_always_yes_on_contested_test(splits):
    votes = splits["test"][1]
    contested = votes["contested"].to_numpy(bool)
    y = target(votes)[contested]
    history = last_session_vote(splits)[0]["test"][contested]
    assert scores(y, history)["macro_f1"] > scores(y, np.ones(len(y)))["macro_f1"] + 0.2


# ---------------------------------------------------------------- vote records (Stage 1)

def test_every_resolution_has_issue_tags(data):
    _, _, resolutions = data
    tags = resolutions[[f"issue_{k}" for k in ISSUES]]
    assert tags.dtypes.eq(bool).all()
    assert tags.any(axis=1).mean() > 0.75  # keyword rules should tag most resolutions


@pytest.mark.parametrize("split", ["train", "val", "test", "test_heldout"])
def test_one_vote_record_per_speech_with_valid_shares(splits, split):
    speeches, votes = splits[split]
    V = vote_records(votes)
    assert list(V.index) == list(votes["speech_id"].unique())
    assert set(V.index) == set(speeches["speech_id"])
    assert V.shape[1] == 3 * len(VOTE_RECORD_GROUPS)
    assert np.isfinite(V.to_numpy()).all()
    for group in VOTE_RECORD_GROUPS:
        total = V[[f"{group}_{v}" for v in "YNA"]].sum(axis=1)
        assert (np.isclose(total, 1) | np.isclose(total, 0)).all()
    assert np.allclose(V[["all_Y", "all_N", "all_A"]].sum(axis=1), 1)


# ---------------------------------------------------------------- Stage 2

def test_history_onehot_marks_exactly_one_column():
    h = history_onehot(["Y", "N", "A", None, np.nan])
    assert h.shape == (5, 4)
    assert (h.sum(axis=1) == 1).all()
    assert h[:, 3].tolist() == [0, 0, 0, 1, 1]  # last column = no match


@pytest.mark.parametrize("name", list(EXPERIMENTS))
def test_experiments_output_one_probability_per_vote(name):
    fn, _ = EXPERIMENTS[name]
    model, loss_fn, optimizer = fn(20)
    p = model(torch.randn(8, 20))
    assert p.shape == (8,)
    assert ((p >= 0) & (p <= 1)).all()
    assert isinstance(loss_fn, torch.nn.BCELoss)


class _TinySplit:
    """Stand-in for VoteData: y = 1 when the first feature is positive."""
    def __init__(self, n, seed):
        g = torch.Generator().manual_seed(seed)
        self.x = torch.randn(n, 6, generator=g)
        self.y = (self.x[:, 0] > 0).float()
    def __len__(self):
        return len(self.y)
    def features(self, idx, inputs):
        return self.x[idx]


def test_train_learns_a_simple_rule():
    data = {"train": _TinySplit(2000, 0), "val": _TinySplit(500, 1)}
    model, loss_fn, optimizer = EXPERIMENTS["probe_no_contrastive"][0](6)
    model, hist = train(model, loss_fn, optimizer, data, inputs=None, epochs=5,
                        batch_size=64, device=torch.device("cpu"), log=lambda *_: None)
    assert hist["val_macro_f1"].max() > 0.9
    assert hist["train_loss"].iloc[-1] < hist["train_loss"].iloc[0]


# ---------------------------------------------------------------- Stage 1

@pytest.mark.parametrize("name", list(STAGE1))
def test_stage1_heads_map_both_views_to_one_space(name):
    model, loss_fn, optimizer = STAGE1[name](20, 24)
    logits = clip_logits(model, torch.randn(5, 20), torch.randn(5, 24))
    assert logits.shape == (5, 5)
    assert torch.isfinite(clip_loss(loss_fn, logits))


def test_clip_loss_is_lower_when_the_diagonal_matches():
    loss_fn = torch.nn.CrossEntropyLoss()
    matched = clip_loss(loss_fn, torch.eye(6) * 10)
    shuffled = clip_loss(loss_fn, torch.eye(6)[torch.tensor([1, 2, 3, 4, 5, 0])] * 10)
    assert matched < 0.01 < shuffled


def test_stage1_batches_never_mix_sessions(splits):
    speeches, votes = splits["val"]
    tables = (torch.zeros(len(speeches), 4), pd.Index(speeches["speech_id"]))
    pairs = PairData(speeches, votes, tables)
    session = speeches.set_index("speech_id").loc[vote_records(votes).index, "session"].to_numpy()
    batches = list(pairs.batches(torch.Generator().manual_seed(0)))
    assert sum(len(b) for b in batches) == len(pairs)
    assert all(len(set(session[b.numpy()])) == 1 for b in batches)


class _TinyPairs:
    """Stand-in for PairData: the speech is a noisy linear view of the vote record."""
    def __init__(self, seed, n_sessions=8, per_session=30):
        g = torch.Generator().manual_seed(seed)
        self.V = torch.rand(n_sessions * per_session, 24, generator=g)
        mix = torch.randn(24, 16, generator=torch.Generator().manual_seed(99))
        self.S = self.V @ mix + 0.1 * torch.randn(len(self.V), 16, generator=g)
        self.sessions = list(torch.arange(len(self.V)).split(per_session))
    def __len__(self):
        return len(self.V)
    def batches(self, gen=None, max_batch=256):
        yield from self.sessions


def _logged_tags(log_dir):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    tags = set()
    for d in {f.parent for f in log_dir.rglob("events.out.tfevents.*")}:
        acc = EventAccumulator(str(d))
        acc.Reload()
        tags |= set(acc.Tags()["scalars"])
    return tags


def test_train_logs_every_epoch_to_tensorboard(tmp_path):
    from torch.utils.tensorboard import SummaryWriter
    data = {"train": _TinySplit(500, 0), "val": _TinySplit(200, 1)}
    model, loss_fn, optimizer = EXPERIMENTS["probe_no_contrastive"][0](6)
    writer = SummaryWriter(log_dir=str(tmp_path))
    train(model, loss_fn, optimizer, data, inputs=None, epochs=2, batch_size=64,
          device=torch.device("cpu"), log=lambda *_: None, writer=writer)
    writer.close()
    assert {"loss", "val/macro_f1", "val/threshold"} <= _logged_tags(tmp_path)
    assert {d.name for d in tmp_path.iterdir() if d.is_dir()} == {"loss_train", "loss_val"}


def test_train_contrastive_logs_retrieval_to_tensorboard(tmp_path):
    from torch.utils.tensorboard import SummaryWriter
    pairs = {"train": _TinyPairs(0), "val": _TinyPairs(1)}
    model, loss_fn, optimizer = STAGE1["contrastive_relu_adam"](16, 24)
    writer = SummaryWriter(log_dir=str(tmp_path))
    train_contrastive(model, loss_fn, optimizer, pairs, epochs=2, patience=2,
                      device=torch.device("cpu"), log=lambda *_: None, writer=writer)
    writer.close()
    assert {"val/top1", "val/top10"} <= _logged_tags(tmp_path)


def test_optimizer_hparams_records_name_lr_and_momentum():
    _, _, adam = STAGE1["contrastive_relu_adam"](16, 24)
    _, _, sgd = STAGE1["contrastive_relu_sgd"](16, 24)
    assert optimizer_hparams(adam) == {"optimizer": "Adam", "lr": 1e-3}
    assert optimizer_hparams(sgd) == {"optimizer": "SGD", "lr": 0.05, "momentum": 0.9}


def test_reproduce_runs_the_pipeline_in_order():
    import reproduce
    scripts = [args[0] for _, args in reproduce.steps("cpu", 5, skip_tests=False)]
    assert scripts == ["un_data.py", "embed_cache.py", "comparison.py", "un_contrastive.py",
                       "plots.py", "-m"]
    train_step = reproduce.steps("cpu", 5, skip_tests=True)[3][1]
    assert train_step == ["un_contrastive.py", "--seeds", "5", "--device", "cpu"]


def test_train_contrastive_beats_chance():
    pairs = {"train": _TinyPairs(0), "val": _TinyPairs(1)}
    model, loss_fn, optimizer = STAGE1["contrastive_relu_adam"](16, 24)
    model, hist = train_contrastive(model, loss_fn, optimizer, pairs, epochs=40, patience=40,
                                    device=torch.device("cpu"), log=lambda *_: None)
    r = retrieval(model, loss_fn, pairs["val"], torch.device("cpu"))
    assert r["top1"] > 5 * r["chance_top1"]


# ---------------------------------------------------------------- hybrid and seeds

class _Split:
    def __init__(self, y, no_history):
        self.y = torch.tensor(y, dtype=torch.float32)
        self.subsets = [("no_history", np.array(no_history, bool))]


def test_hybrid_uses_speech_only_where_there_is_no_history():
    nh = [0, 0, 1, 1, 0, 1]
    data = {s: _Split([1, 0, 1, 0, 1, 1], nh) for s in EVAL_SPLITS}
    p_history = {s: np.array([0.9, 0.1, 0.0, 0.0, 0.8, 0.0]) for s in EVAL_SPLITS}
    p_speech = {s: np.array([0.0, 1.0, 0.9, 0.2, 0.0, 0.7]) for s in EVAL_SPLITS}
    decisions, _ = hybrid_decisions(data, p_history, 0.5, p_speech)
    for s in EVAL_SPLITS:
        assert decisions[s].tolist() == [1, 0, 1, 0, 1, 1]  # history where nh=0, speech where nh=1
    assert set(HYBRIDS["hybrid_history_or_speech"]) <= set(EXPERIMENTS)


def test_mean_std_formats_one_and_several_seeds():
    df = pd.DataFrame({"baseline": ["a", "a", "b"], "subset": ["all"] * 3,
                       "macro_f1": [0.8, 0.9, 0.7]})
    t = mean_std(df, ["baseline"], ["subset"], "macro_f1")
    assert t.loc["a", "all"] == "0.850 ± 0.071"
    assert t.loc["b", "all"] == "0.700"


# ---------------------------------------------------------------- audio tone

def test_passages_cover_the_audio_and_respect_the_length_limits():
    segs = [{"start": t, "end": t + 2.0, "text": "Word word." if t % 6 == 4 else "word word"}
            for t in range(0, 60, 2)]
    passages = audio_tone.merge_segments(segs, min_s=5, max_s=12)
    assert passages[0]["start"] == 0 and passages[-1]["end"] == 60
    assert all(a["end"] == b["start"] for a, b in zip(passages, passages[1:]))  # no gaps
    assert all(5 <= p["end"] - p["start"] <= 12 for p in passages[:-1])
    words = sum(len(p["text"].split()) for p in passages)
    assert words == 2 * len(segs)


def test_short_leftover_joins_the_previous_passage():
    segs = [{"start": 0, "end": 6, "text": "A full sentence."}, {"start": 6, "end": 7, "text": "Thanks."}]
    passages = audio_tone.merge_segments(segs, min_s=5, max_s=20)
    assert len(passages) == 1 and passages[0]["end"] == 7


def test_country_codes_join_to_speech_ids():
    pytest.importorskip("pycountry")
    assert audio_tone.to_speech_id("AL") == "ALB_80"
    assert audio_tone.to_speech_id("us") == "USA_80"
    assert audio_tone.to_speech_id(None, "Kenya") == "KEN_80"
    assert audio_tone.is_english("EN") and not audio_tone.is_english("fr")


def test_scores_are_standardised_within_each_speech():
    df = pd.DataFrame({"speech_id": ["a"] * 3 + ["b"] * 3, "x": [1.0, 2, 3, 10, 20, 30]})
    z = audio_tone.zscore_within(df, ["x"])["x"]
    assert np.allclose(z[:3], z[3:])  # same pattern, different scale -> same z
    assert np.allclose(z.groupby(df["speech_id"]).mean(), 0)


def test_assembly_president_passages_are_recognised():
    chair = ["I now give the floor to His Excellency Lok Bahadur Thapa, Chair of Delegation of Nepal.",
             "I request protocol to escort His Excellency and invite him to address the Assembly.",
             "As the Assembly will hear an address by His Excellency Peter Pavel, President of the Czech Republic,",
             "On behalf of the General Assembly, I wish to thank the President for the statement he has just made.",
             "the floor."]
    leader = ["Your Excellency Mr. Antonio Guterres, Secretary General of the United Nations.",
              "We will not falter and we will not rest until we bring all of you home.",
              "I thank the President for giving me the floor to address this Assembly."]
    assert audio_tone.is_chair(chair).all()
    assert not audio_tone.is_chair(leader).any()


# ---------------------------------------------------------------- issue scores and figures

def test_issue_rows_cover_every_issue_and_other(splits):
    votes = splits["test"][1]
    rows = pd.DataFrame(issue_rows("always_yes", votes, np.ones(len(votes))))
    assert set(rows["issue"]) == set(ISSUES) | {"other"}
    contested = rows[rows["subset"] == "contested"]
    assert (contested["n"] <= rows[rows["subset"] == "all"]["n"].to_numpy()).all()
    assert (rows["balanced_acc"] == 0.5).all()  # always Yes is chance on every issue


def test_figures_are_drawn_from_minimal_results(tmp_path, monkeypatch):
    results, figures = tmp_path / "results", tmp_path / "figures"
    results.mkdir()
    monkeypatch.setattr(plots, "RESULTS", results)
    monkeypatch.setattr(plots, "FIGURES", figures)
    for name in ["contrastive_relu_adam", "probe_no_contrastive", "contrastive_probe"]:
        pd.DataFrame({"epoch": [1, 2, 3], "train_loss": [3, 2, 1.0], "val_loss": [3, 2.5, 2.6],
                      "seed": 42}).to_csv(results / f"{name}.csv", index=False)
    pd.DataFrame({"experiment": ["contrastive_relu_adam"] * 2, "seed": [42, 43],
                  "split": "test", "top1": [0.05, 0.06], "top10": [0.28, 0.30],
                  "chance_top1": 0.006, "chance_top10": 0.056}).to_csv(results / "retrieval.csv", index=False)
    rows = [{"baseline": b, "seed": 42, "split": "test", "subset": s, "macro_f1": f}
            for b, f in [("last_session_vote", 0.9), ("contrastive_probe", 0.75)]
            for s in ["all", "contested", "no_history"]]
    pd.DataFrame(rows).to_csv(results / "summary.csv", index=False)
    pd.DataFrame([{**r, "issue": i, "n": 100} for r in rows if r["subset"] == "contested"
                  for i in ["nuclear", "other"]]).to_csv(results / "by_issue.csv", index=False)
    for make in plots.FIGURES_ALL:
        make()
    assert {f.name for f in figures.glob("*.png")} == {
        "loss_curves.png", "retrieval.png", "results.png", "by_issue.png"}


# ---------------------------------------------------------------- balanced audio sample

def test_waterfill_splits_equally_without_exceeding_what_is_available():
    import balance_passages as bp
    assert bp.waterfill({"a": 100, "b": 100, "c": 10}, 150) == {"a": 70, "b": 70, "c": 10}
    assert sum(bp.waterfill({"a": 3, "b": 5}, 100).values()) == 8
    assert sorted(bp.waterfill({"a": 50, "b": 50, "c": 50}, 100).values()) == [33, 33, 34]


def test_multi_issue_passages_go_to_the_rarest_issue():
    import balance_passages as bp
    df = pd.DataFrame({f"issue_{k}": [False] * 4 for k in ISSUES})
    df.loc[[0, 1, 2], "issue_human_rights"] = True
    df.loc[2, "issue_colonialism"] = True          # colonialism is rarer than human rights
    s = bp.assign_strata(df)
    assert s.tolist() == ["human_rights", "human_rights", "colonialism", "other"]
    assert bp.assign_strata(df, include_other=False).isna().tolist() == [False, False, False, True]


def test_balanced_sample_is_equal_across_strata_and_countries():
    import balance_passages as bp
    rng = np.random.default_rng(0)
    n = 3000
    df = pd.DataFrame({"speech_id": rng.choice([f"C{i}_80" for i in range(30)], n)})
    for k in ISSUES:
        df[f"issue_{k}"] = rng.random(n) < 0.15
    s = bp.balanced_sample(df, n=700, seed=0)
    assert len(s) == 700 and s.index.is_unique
    per = s["stratum"].value_counts()
    assert per.max() - per.min() <= 1
    strata = df.assign(stratum=bp.assign_strata(df))
    for stratum, g in s.groupby("stratum"):
        c = g["speech_id"].value_counts()
        avail = strata.loc[strata["stratum"] == stratum, "speech_id"].value_counts()
        not_exhausted = c[c < avail.reindex(c.index)]  # countries that could have given more
        assert not_exhausted.empty or not_exhausted.max() - not_exhausted.min() <= 1
        assert c.max() <= not_exhausted.max() if len(not_exhausted) else True
    assert s.equals(bp.balanced_sample(df, n=700, seed=0))


def test_non_english_passages_are_tagged_from_their_translation():
    df = pd.DataFrame({"speech_id": ["FRA_80", "FRA_80"], "text": ["la paix", "le désarmement"],
                       "text_en": ["peace in the middle east", "nuclear disarmament"]})
    for c in audio_tone.MEASURES:
        df[c] = [0.0, 1.0]
    out = audio_tone.add_z_and_issues(df)
    assert out.loc[0, "issue_middle_east"] and out.loc[1, "issue_nuclear"]


# ---------------------------------------------------------------- audio across sessions

def test_floor_audio_urls_and_clip_helpers():
    pytest.importorskip("pycountry", reason="needs the audio extra: uv sync --extra audio")
    import audio_sessions as S
    assert S.iso2("USA") == "US" and S.iso2("GBR") == "GB"
    assert S.audio_url(70, 2015, "US").endswith("/mp3/ga/2015/70_US_FL.mp3")
    clips = S.spaced_clips(np.zeros(S.SR * 100), 6, 30)
    assert len(clips) == 3 and all(len(c) == 30 * S.SR for c in clips)
    assert len(S.trim(np.zeros(S.SR * 200))) == 150 * S.SR      # intro and thanks dropped
    assert len(S.trim(np.zeros(S.SR * 70))) == 70 * S.SR        # too short to trim
    chunks = S.text_chunks("We support peace. " * 50, max_words=60)
    assert len(chunks) > 1 and all(c.strip() for c in chunks)
