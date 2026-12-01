"""Reproduce every result in the README and report with one command.

Runs the full pipeline in order and stops at the first step that fails:

    1. un_data.py        join speeches and votes, build the time splits  -> data/processed/
    2. embed_cache.py    cache sentence embeddings                       -> data/embeddings/
    3. comparison.py     the four non-neural baselines                   -> results/baselines.csv
    4. un_contrastive.py every Stage 1 and Stage 2 experiment, 5 seeds    -> results/, runs/
    5. plots.py          the report figures                              -> report/figures/
    6. pytest            the test suite

Usage (from a fresh clone; `uv run` creates the environment from uv.lock on first use):
    uv run python reproduce.py                  # everything, about 50 minutes on Apple silicon
    uv run python reproduce.py --device cpu     # force a device (cpu, cuda or mps)
    uv run python reproduce.py --seeds 1        # one seed instead of five, for a quicker check
    uv run python reproduce.py --skip-tests     # skip the test suite

Training logs are written to runs/ for TensorBoard:
    uv run tensorboard --logdir runs
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent


def steps(device, seeds, skip_tests):
    dev = ["--device", device] if device else []
    out = [
        ("Join speeches and votes", ["un_data.py"]),
        ("Cache sentence embeddings", ["embed_cache.py", *dev]),
        ("Run the baselines", ["comparison.py"]),
        ("Train every experiment", ["un_contrastive.py", "--seeds", str(seeds), *dev]),
        ("Draw the figures", ["plots.py"]),
    ]
    if not skip_tests:
        out.append(("Run the tests", ["-m", "pytest", "test_un.py", "-q"]))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--device", help="cpu, cuda or mps (default: auto)")
    p.add_argument("--seeds", type=int, default=5, help="seeds per experiment (default: 5)")
    p.add_argument("--skip-tests", action="store_true", help="do not run the test suite")
    a = p.parse_args()

    plan = steps(a.device, a.seeds, a.skip_tests)
    start = time.time()
    for i, (label, args) in enumerate(plan, 1):
        print(f"\n=== [{i}/{len(plan)}] {label}: python {' '.join(args)}", flush=True)
        t0 = time.time()
        result = subprocess.run([sys.executable, *args], cwd=ROOT)
        if result.returncode != 0:
            sys.exit(f"\nStep {i} ({label}) failed with exit code {result.returncode}.")
        print(f"=== done in {time.time() - t0:.0f}s", flush=True)

    print(f"\nAll steps finished in {(time.time() - start) / 60:.1f} minutes.")
    print("Results: results/   Figures: report/figures/   "
          "Training logs: uv run tensorboard --logdir runs")


if __name__ == "__main__":
    main()
