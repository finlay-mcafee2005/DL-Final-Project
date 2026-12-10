# Predicting UN Votes from General Debate Speeches

**COMP 395 – Deep Learning · Final Project · Occidental College**
Lucy Brodsky, Zane Derrod, Finlay McAfee

Every September, each UN member state gives a speech at the General Debate laying out what it cares about. A few months later, it casts dozens of recorded votes in the General Assembly. This project tests whether **what a country says predicts how it votes**, using a contrastive model that places speeches and votes in one shared embedding space.

> **Main question:** Can a country's General Debate speech in year *t* predict its General Assembly votes in session *t*, and does it add signal beyond the country's own voting history?

**Answer, in short:** speeches carry real information about votes. A speech finds its own country's voting record about 5× more often than chance, and contrastive pretraining makes that signal more useful for prediction. But once last session's vote is known, the speech adds nothing overall. It helps only on new resolutions with no history, where speech models reach 0.61 macro-F1 against 0.56 for history.

**Report:** [`report/main.pdf`](report/main.pdf) (IEEE format, LaTeX source in [`report/main.tex`](report/main.tex)).

---

## Results

All numbers are on the test sessions (2016–2025), as mean ± standard deviation over 5 seeds. Every neural model's Yes/No threshold is tuned on validation only.

### Vote prediction (macro-F1)

| Model | Uses | All votes | Contested | No history |
|---|---|---|---|---|
| Always Yes | — | 0.452 | 0.417 | 0.470 |
| TF-IDF + logistic regression | speech | 0.658 | 0.677 | 0.564 |
| Random forest | speech embeddings | 0.713 | 0.742 | 0.577 |
| `probe_no_contrastive` | speech embeddings | 0.738 ± 0.004 | 0.746 ± 0.005 | 0.590 ± 0.009 |
| `contrastive_probe` | Stage 1 speech head | **0.754 ± 0.006** | **0.759 ± 0.005** | **0.614 ± 0.005** |
| Last session's vote | history | 0.896 | 0.913 | 0.470 |
| `history_mlp` | history | **0.898 ± 0.001** | 0.914 ± 0.001 | 0.558 ± 0.012 |
| `probe_plus_history` | speech + history | 0.892 ± 0.001 | 0.912 ± 0.001 | 0.556 ± 0.008 |
| `contrastive_plus_history` | Stage 1 speech + history | 0.885 ± 0.003 | 0.906 ± 0.002 | 0.600 ± 0.005 |
| `hybrid_history_or_speech` | history, else speech | 0.897 ± 0.002 | **0.915 ± 0.001** | 0.570 ± 0.012 |

- **Contrastive pretraining helps speech-only prediction** by 0.013 to 0.024 macro-F1 on every subset, roughly two to three standard deviations.
- **Speech does not add to history.** Adding it lowers the overall score (0.885 vs. 0.898); the models overfit to the 7,440 training speeches (see the loss curves).
- **Speech helps where history is missing.** On votes with no matching resolution last session (about 18% of votes), speech models beat history by about 0.05.
- **The hybrid does not capture that gain.** Its threshold is tuned for overall macro-F1, which is dominated by votes that have history.

![Test macro-F1 for every model](report/figures/results.png)

### Stage 1: matching speeches to vote records

Within each test session, how often does a speech find its own country's vote record among roughly 170?

| Variant | Top-1 | Top-10 |
|---|---|---|
| ReLU, Adam, temperature 0.07 (reference) | 0.055 ± 0.007 | 0.289 ± 0.015 |
| Dropout 0.2 | 0.058 ± 0.004 | 0.294 ± 0.007 |
| Temperature 0.05 | 0.055 ± 0.007 | 0.281 ± 0.010 |
| GELU | 0.045 ± 0.004 | 0.265 ± 0.007 |
| SGD | 0.047 ± 0.003 | 0.266 ± 0.012 |
| Chance | 0.006 | 0.056 |

ReLU with Adam does a little better than GELU or SGD; temperature and dropout make no clear difference.

![Stage 1 retrieval against chance](report/figures/retrieval.png)

### By issue area

On contested test votes, speeches are most informative about colonialism (0.83 macro-F1 from speech alone) and nuclear issues (0.81), and least about development (0.69). Colonialism is the only issue where adding speech to history helps (0.929 vs. 0.920); it hurts most on development (0.857 vs. 0.879).

![Accuracy by issue area](report/figures/by_issue.png)

### Training curves

Validation loss bottoms out within a few epochs while training loss keeps falling, in both stages.

![Train and validation loss](report/figures/loss_curves.png)

---

## Data

| Dataset | What it contains | Unit we use |
|---|---|---|
| [UN General Debate Corpus](https://doi.org/10.7910/DVN/0TJX8Y) (Jankin, Baturo & Dasandi) | English text of every General Debate speech, 1946–2025 (`data/TXT/`), plus speaker metadata (`data/Speakers_by_session.xlsx`) | One speech per country per session |
| [UN General Assembly voting data](https://digitallibrary.un.org/record/4060887) (UN Dag Hammarskjöld Library) | Every recorded vote (Yes / No / Abstain) on adopted resolutions since 1946, with titles, agenda items and subject tags (`data/2026_10_15_votes_ga.csv.gz`) | One (country, resolution, vote) row |

Both are included in this repository. `un_data.py` joins them: 10,915 speeches with votes, 824,409 votes and 5,654 resolutions.

**Alignment.** The speech from the General Debate of session *t* is paired with every recorded vote in that same session.

**Splits.** Split by time, so the model never sees the future:

| Split | Sessions | Speeches | Votes |
|---|---|---|---|
| Train | 1946–2009 | 7,440 | 534,199 |
| Validation | 2010–2015 | 1,081 | 72,223 |
| Test | 2016–2025 | 1,801 | 171,726 |
| Test, held-out countries | 2016–2025 | 100 | 9,987 |

The held-out countries (Bulgaria, Bahamas, Comoros, Iraq, Iceland, Mauritius, New Zealand, Portugal, Slovenia, Yemen) never appear in training or validation, which checks that the model is not just memorizing country identity.

**Contested votes.** Over 80% of votes are Yes. A resolution is *contested* when at least 10% of the votes cast on it were No or Abstain (58% of resolutions). Results are reported on all votes, on contested votes, and on votes with **no history**: those whose resolution has no counterpart in the previous session.

**History.** A resolution is matched to last session's counterpart by its title (for example "Question of Palestine"), falling back to its agenda item. The country's vote on that counterpart is its "last-session vote"; 82% of votes have one.

**Issue areas.** The vote file has no issue codes, so each resolution is tagged with six areas after Voeten's codes (Middle East, nuclear, disarmament, human rights, colonialism, development) by keywords in its title, agenda item and subject tags. 84% of resolutions get at least one tag; the rest are "other".

---

## Method

The training setup mirrors Lab 3: every experiment is a function that returns `(model, loss_fn, optimizer)`, models are built from `nn.Sequential`, and shared training loops run them all.

### Architecture

```mermaid
flowchart LR
    subgraph ENC["Frozen encoder: all-MiniLM-L6-v2 (run once, cached)"]
        TXT["Speech text<br/>~2,900 words"] --> CH["Sentence chunks<br/>≤150 words"] --> MP["Mean-pool + L2 norm"] --> S["Speech s<br/>384-d"]
        RT["Resolution title,<br/>agenda, subjects"] --> R["Resolution r<br/>384-d"]
    end

    subgraph S1["Stage 1: contrastive pretraining"]
        V["Vote record v<br/>24-d"] --> H["h: 24 → 64 → 128"]
        G["g: 384 → 256 → 128"]
        G --> SIM["Cosine similarity / τ<br/>B × B logits, one session per batch"]
        H --> SIM
        SIM --> L1["Symmetric cross-entropy"]
    end

    subgraph S2["Stage 2: vote prediction"]
        X["Concatenate inputs x"] --> F["f: d → 256 → 64 → 1<br/>ReLU, ReLU, sigmoid"]
        F --> P["P(Yes)"]
        P --> L2["BCE loss<br/>threshold tuned on val macro-F1"]
    end

    S --> G
    S -- "raw s" --> X
    G -. "frozen g(s)" .-> X
    R --> X
    HIST["Last-session vote<br/>one-hot (Y / N / A / none)"] --> X
```

Each Stage 2 experiment feeds a different subset of `s` or `g(s)`, `r`, and the last-session vote into the same head `f` (see [Experiments](#experiments)).

### Frozen text encoder, small trainable heads

A pretrained sentence-transformer (`all-MiniLM-L6-v2`, 384 dimensions) embeds each speech and each resolution **once**, and the embeddings are cached to disk. Speeches are split into chunks of whole sentences up to 150 words, embedded, then mean-pooled. Every experiment trains only small MLP heads on top.

### Stage 1: contrastive pretraining (CLIP-style)

Two `nn.Sequential` projection heads map **speeches** and **vote records** into one 128-dimensional space. A vote record is a country's voting profile for the session: its share of Yes / No / Abstain in each issue area, plus "other" and "all", 24 numbers from `vote_records()` in `un_data.py`. In a batch of *B* country-sessions, the *B × B* similarity matrix should peak on the diagonal. The loss is `nn.CrossEntropyLoss` over that matrix in both directions. **Each batch holds one session**, so the model has to match on positions rather than on era.

```python
def contrastive_relu_adam(speech_dim, vote_dim, proj_dim=128):
    """Contrastive pretraining with 2-layer ReLU heads and Adam: the reference setup."""
    model = contrastive_heads(speech_dim, vote_dim, proj_dim)  # ModuleDict: "speech", "votes"
    return model, nn.CrossEntropyLoss(), torch.optim.Adam(model.parameters(), lr=1e-3)
```

### Stage 2: vote prediction

An `nn.Sequential` head reads one (country-session, resolution) pair and outputs P(Yes) through a final sigmoid, trained with `nn.BCELoss`. Its inputs are some combination of the speech embedding (raw, or through the frozen Stage 1 speech head), the resolution embedding, and the country's last-session vote as a one-hot (Yes / No / Abstain / none). Training keeps the epoch with the best validation macro-F1.

---

## Experiments

Each experiment changes **one thing** from another.

| Experiment | What changes | Question it tests |
|---|---|---|
| `contrastive_relu_adam` | Reference setup | Baseline contrastive model |
| `contrastive_gelu_adam` | ReLU → GELU | Does the activation matter? |
| `contrastive_relu_sgd` | Adam → SGD with momentum | Does the optimizer matter? |
| `contrastive_relu_adam_t0.05` | Temperature 0.07 → 0.05 | How sharp should the contrast be? |
| `contrastive_relu_adam_dropout` | Dropout 0.2 in the heads | Are we overfitting? |
| `probe_no_contrastive` | Stage 2 only, on raw frozen embeddings | Baseline for Stage 2 |
| `contrastive_probe` | Stage 2 on the frozen Stage 1 speech head | Does contrastive training help vote prediction? |
| `history_mlp` | Stage 2 head on resolution + last-session vote, no speech | How far does history alone get with the same head? |
| `probe_plus_history` | Adds last-session vote to `probe_no_contrastive` | Do raw speech embeddings add signal beyond history? |
| `contrastive_plus_history` | Adds last-session vote to `contrastive_probe` | Do speeches add signal beyond history? |
| `hybrid_history_or_speech` | `history_mlp` where a last-session vote exists, `contrastive_probe` where it doesn't | Can speeches fill the gaps history leaves? |

### Baselines

The bar to clear is "last session's vote," not random guessing.

| Baseline | Uses speech? | Uses history? | Purpose |
|---|---|---|---|
| `always_yes` | No | No | Shows how misleading raw accuracy is |
| `last_session_vote` | No | Yes | The strong, hard-to-beat baseline |
| `tfidf_logreg` | Yes | No | Classic NLP: is deep learning needed at all? |
| `random_forest` | Yes | No | Classical model on the same cached embeddings |

### Metrics

- **Vote prediction:** macro-F1 (headline), balanced accuracy and accuracy, on all, contested and no-history votes
- **Retrieval:** top-1 and top-10 accuracy for matching a speech to its country's vote record within the same session
- **Interpretability:** macro-F1 broken down by issue area

---

## Audio case study: tone of voice vs. words

Do leaders *sound* the way their words *read*, and does tone of voice relate to how a country votes? The audio is the UN's **floor recording**, the speaker's own voice rather than an interpreter's.

### Data

| Years | Source | Speeches |
|---|---|---|
| 2015–2025 | UN floor recordings (one per speech) | 2,086 |
| 2013–2014 | No floor track; the UN channel in the speaker's own language carries the original voice. The language is taken from what the country's leader used in 2015–2017 (English, French, Spanish, Arabic, Russian or Chinese); speeches in other languages are skipped | 309 |
| **Total** | **193 countries, 13 sessions** | **2,395** |

Before 2013 there is no usable per-speech audio: 2012 videos carry the English interpretation, and earlier years are RealPlayer streams or whole-meeting recordings. The 2025 General Debate is also studied passage by passage (187 speeches, 15,448 passages) from the [UN transcription corpus](https://huggingface.co/datasets/united-nations/transcription-corpus) (CC BY 4.0).

### Method

- **Voice:** arousal, dominance and valence ([`audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim`](https://huggingface.co/audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim)) over 24 sampled 10-second windows; pitch level and variation, loudness and share of pauses over the whole speech. The first 30 s and last 20 s are dropped (the Assembly President's introduction and thanks).
- **Speaking rate:** Whisper (`large-v3-turbo`) transcribes 6 evenly spaced 30-second clips; words per second, standardized within each language, because rates are not comparable across languages.
- **Text sentiment:** [`cardiffnlp/twitter-roberta-base-sentiment-latest`](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest) on the official English text, so every speech is scored the same way.
- **Votes:** each country's share of No and Abstain votes on contested resolutions in the same session (dissent).
- **Analysis:** Spearman correlations with every measure standardized within its session, pooled over all sessions with 95% confidence intervals from a bootstrap that resamples countries; also per session, on each country's average, and within country (a country's deviations from its own average).
- **Data checks:** Whisper's detected language was checked against each country's plausible languages ([`country_languages.json`](country_languages.json)); 90 speeches (4%) were re-detected with the larger model. Speaking rate is excluded for 24 speeches: Thai, Lao, Khmer and Burmese (written without word spaces) and rates under 0.5 words per second, where transcription failed.

### Findings (2,395 speeches)

| Measure vs. dissent | Pooled ρ (95% CI) | Country averages | Within country |
|---|---|---|---|
| Text sentiment | **−0.13 (−0.22 to −0.04)** | −0.17 (p = 0.02) | +0.04 (p = 0.06) |
| Speaking rate (within language) | +0.07 (0.00 to 0.15) | +0.07 (p = 0.35) | −0.01 |
| Arousal, dominance, valence, pitch, loudness, pauses | −0.07 to +0.05, all CIs include 0 | all p > 0.1 | all ≈ 0 |

1. **Words relate to votes.** Countries whose speeches are more negative dissent more on contested resolutions. The correlation is negative in every one of the 13 sessions (from −0.28 in 2024 to −0.003 in 2019), but it separates countries rather than years: a country's change in tone from one year to the next does not track its votes.
2. **Tone of voice adds nothing.** None of the six voice measures relates to voting. In the 2025 passage-level study the voice's intensity is also unrelated to the sentiment of the words (arousal r = 0.02); only vocal valence tracks them (r = 0.40), partly because the valence model reads the words itself.
3. **Speaking rate is a recent and weak pattern.** Faster speakers dissent slightly more, but only from 2020: ρ is between −0.13 and +0.06 in 2013–2019 and positive every year from 2020 (0.09 to 0.28). 2020 also changed how speeches were recorded (pre-recorded videos during COVID-19), so this is an observed pattern, not an explanation.

Adding 2013–2014 and fixing the detected languages each moved the results by less than 0.02, so neither choice drives the conclusions.

**Limitations.** The voice model was trained on English speech, so its scores are less reliable for other languages. The 2013–2014 channels rest on an assumption about each country's language; a different leader may have spoken another one. Whisper transcribes less common languages less accurately. All results are correlations within one kind of speech.

---

## Repository layout

| File | Purpose |
|---|---|
| `un_data.py` | Join speeches and votes, build time splits, flag contested resolutions, tag issues, match last-session votes, build vote records |
| `embed_cache.py` | Compute and save speech and resolution embeddings |
| `comparison.py` | Classical baselines |
| `reproduce.py` | Runs the whole pipeline below in order with one command |
| `un_contrastive.py` | Stage 1 and Stage 2 experiment functions, training loops, multi-seed runs, CSV and TensorBoard logging |
| `plots.py` | Report figures from `results/` into `report/figures/` (PNG and PDF) |
| `audio_tone.py` | Audio case study, passage level: tone of voice vs. text sentiment in the 2025 General Debate (all 187 speeches, every language) |
| `balance_passages.py` | Balanced sample of the 2025 passages: equal numbers per issue and per country |
| `audio_sessions.py` | Audio case study, speech level: tone of voice vs. votes for every usable recording, 2013–2025 (2,395 speeches) |
| `country_languages.json` | Languages plausible for each country (UN languages + widely spoken national ones, from CLDR), used to check Whisper's language detection |
| `test_un.py` | 54 tests: data integrity, no time or country leakage, embeddings, metrics, model shapes, training loops, TensorBoard logging, figures, audio pipeline |
| `data/` | Raw speeches and votes (tracked). `data/processed/`, `data/embeddings/` and `data/audio/` are generated and not tracked |
| `results/` | Generated by the pipeline: `baselines.csv`, `summary.csv` (Stage 2), `retrieval.csv` (Stage 1), `by_issue.csv`, one per-epoch history CSV per experiment, and `audio/`, `audio_all/`, `audio_sessions/` |
| `runs/` | TensorBoard training logs, one folder per experiment and seed (see [Training logs](#training-logs)) |
| `report/` | The final report: `main.pdf`, its LaTeX source `main.tex`, the bibliography `references.bib`, and `figures/` (the four figures above) |
| `transcripts/` | AI conversation transcript links in `links.md` (see [AI usage](#ai-usage)) |

---

## Getting started

Requires [uv](https://docs.astral.sh/uv/). Times are for an Apple-silicon MacBook; no NVIDIA GPU is needed. Three commands reproduce every result, figure and training log:

```bash
git clone https://github.com/finlay-mcafee2005/DL-Final-Project.git
cd DL-Final-Project
uv run python reproduce.py
```

`uv run` builds the environment from `uv.lock` on first use, and `reproduce.py` runs the steps below in order, picking CUDA, MPS or CPU automatically (about 25 to 50 minutes in total, depending on the machine). Use `--device cpu|cuda|mps` to choose a device, `--seeds 1` for a quicker single-seed check, and `--skip-tests` to skip the test suite. Each step can also be run on its own:

```bash
uv run python un_data.py
uv run python embed_cache.py --device mps
uv run python comparison.py
uv run python un_contrastive.py --device mps --seeds 5
uv run python plots.py
uv run pytest test_un.py -v
```

| Step | What it does | Time |
|---|---|---|
| `un_data.py` | Joins speeches and votes, builds splits → `data/processed/` | ~20 s |
| `embed_cache.py` | Caches sentence embeddings → `data/embeddings/` (downloads the encoder on first run) | ~7 min |
| `comparison.py` | Runs the four baselines | a few minutes |
| `un_contrastive.py --seeds 5` | Runs every experiment 5 times; `--experiment <name>` runs one | ~40 min |
| `plots.py` | Draws the figures | seconds |

### Training logs

Every Stage 1 and Stage 2 run is logged to TensorBoard in `runs/<experiment>/seed<seed>/`, with training and validation loss, validation metrics (top-1 and top-10 retrieval for Stage 1; macro-F1 and the tuned threshold for Stage 2) at every epoch, and each run's hyperparameters with its final test scores in the HPARAMS tab. The same per-epoch histories are saved as CSV files in `results/`.

```bash
uv run tensorboard --logdir runs
```

### Audio case study

The audio study needs extra packages and downloads about 2 GB of models plus the audio. Every run resumes where it left off if stopped.

```bash
uv sync --extra audio

# 2025, passage by passage (about 6 hours), then a balanced sample of passages
caffeinate -i uv run python audio_tone.py --device mps --whisper-model large-v3-turbo
uv run python balance_passages.py --n 1000

# 2015-2025, speech by speech (about 30 s per speech; --shard 1/3 splits it across machines)
caffeinate -i uv run python audio_sessions.py --device mps
uv run python audio_sessions.py --device mps --fix-languages   # re-detect implausible languages

# 2013-2014 through the speaker's language channel
uv run python audio_sessions.py --plan-old
caffeinate -i uv run python audio_sessions.py --sessions 68-69 --device mps

uv run python audio_sessions.py --analyze-only                 # rerun the analysis in seconds
```

`--languages en` on `audio_tone.py` reruns the original English-only 2025 study (74 speeches).

---

## Team and roles

| Role | Owns | Focus |
|---|---|---|
| **A: Data & baselines** | `un_data.py`, `embed_cache.py`, `comparison.py`, leakage tests | Correctness and no time leakage |
| **B: Stage 1, contrastive** | Speech and vote-record heads, contrastive experiments, retrieval metrics | A contrastive model that clearly beats chance at matching speeches to countries |
| **C: Stage 2, prediction** | Prediction head, probe and history experiments, shared training and logging code | The headline comparison against `last_session_vote` |
| **Everyone** | Evaluation, analysis, plots, report, presentation | A clear answer to the main question |

**Status:** complete. All experiments, figures and the audio case study are done, and the report ([`report/main.pdf`](report/main.pdf)) and presentation were submitted in December 2026.

---

## AI usage

Per the course AI policy, we used AI assistants as collaborators and every group member can explain any part of the code and report. Transcript links are in [`transcripts/links.md`](transcripts/links.md). Zane Derrod did not use AI tools.

| Group | Tool | What it was used for | Transcripts |
|---|---|---|---|
| Finlay McAfee, Lucy Brodsky | Claude | Planning the presentation and report split; drafting report sections (LaTeX, TikZ architecture figure, bibliography); this README's architecture diagram and AI section; presentation slides | [`transcripts/links.md`](transcripts/links.md) |

**How AI helped:** AI mostly saved time on the engineering and writing around ideas we chose and checked ourselves:

- **Data collection:** working out how to reach the UN's audio archive (per-speech floor recordings for 2015–2025, the speaker's language channel for 2013–2014) and scripting the download and measurement pipeline, which would have taken far longer by hand.
- **Debugging and setup:** the uv environment, Apple-silicon (MPS) runs, git merges and conflicts, and data problems such as Whisper detecting the wrong language.
- **Learning new tools quickly:** sentence-transformers, Whisper, wav2vec2 emotion models and TensorBoard.
- **Drafting:** README sections, LaTeX and TikZ figures, and presentation slides, which we then edited.

AI was also wrong at times: an early slide plan assumed a fine-tuned Transformer we never built, and a filter meant to drop the Assembly President's introductions also removed some leaders' own words. So we treated its output as a draft. All numbers in the report and README come from our own runs (`results/`), and AI-drafted text was checked against the code before use.

---

## References

- Baturo, A., Dasandi, N., & Mikhaylov, S. J. (2017). Understanding state preferences with text as data: Introducing the UN General Debate corpus. *Research & Politics*.
- Jankin, S., Baturo, A., & Dasandi, N. (2025). Words to unite nations: The complete United Nations General Debate Corpus, 1946–present. *Journal of Peace Research*, 62(4), 1339–1351.
- United Nations Dag Hammarskjöld Library. United Nations General Assembly voting data. UN Digital Library.
- Bailey, M., Strezhnev, A., & Voeten, E. (2017). Estimating dynamic state preferences from United Nations voting data. *Journal of Conflict Resolution*.
- Radford, A., et al. (2021). Learning transferable visual models from natural language supervision (CLIP). *ICML*.
- Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence embeddings using Siamese BERT-networks. *EMNLP*.
- Radford, A., et al. (2023). Robust speech recognition via large-scale weak supervision (Whisper). *ICML*.
- Wagner, J., et al. (2023). Dawn of the transformer era in speech emotion recognition: Closing the valence gap. *IEEE TPAMI*.
- United Nations. UN transcription corpus. Hugging Face, `united-nations/transcription-corpus`.

The report's full bibliography is in [`report/references.bib`](report/references.bib).
