"""Compares freshly computed results against the committed baseline.

Reads recall@5 and MRR@5 from the "total" summary of each configuration,
ignores any timing fields, and fails (exit code 1) if either metric drops by
more than the configured tolerance. Prints a Markdown table to stdout for the
GitHub job summary; diagnostic messages go to stderr.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

K = 5
RECALL = f"recall_at_{K}"
MRR = f"mrr_at_{K}"

CONFIGS = [
    ("bm25", "3 BM25"),
    ("bm25_stemming", "4a stemming"),
    ("embeddings", "4b embeddings"),
    ("hybrid", "4c hybrid"),
]

# Deterministic configurations fail on any drop; embeddings/hybrid tolerate
# one answerable question (1 / 25 = 0.04) to absorb float32 differences.
TOLERANCE = {
    "bm25": 0.0,
    "bm25_stemming": 0.0,
    "embeddings": 0.04,
    "hybrid": 0.04,
}


def _load_total(path: Path) -> dict:
    obj = json.loads(path.read_text(encoding="utf-8"))
    return obj["summary"]["total"]


def _fmt_metric(value: float) -> str:
    return f"{value:.3f}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--baseline-dir",
        type=Path,
        default=Path(__file__).parent.parent / "results",
        help="Directory with the committed results (default: results/).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory with the freshly computed results.",
    )
    args = parser.parse_args()

    rows: list[tuple[str, str, str, str, str]] = []
    failed = False

    for name, label in CONFIGS:
        current_path = args.output_dir / f"{name}.json"
        if not current_path.exists():
            print(f"missing current result: {current_path}", file=sys.stderr)
            failed = True
            rows.append((label, "-", "-", "-", "FAIL"))
            continue

        baseline_path = args.baseline_dir / f"{name}.json"
        baseline = _load_total(baseline_path)
        current = _load_total(current_path)

        tolerance = TOLERANCE[name]
        baseline_cell = f"{_fmt_metric(baseline[RECALL])} / {_fmt_metric(baseline[MRR])}"
        current_cell = f"{_fmt_metric(current[RECALL])} / {_fmt_metric(current[MRR])}"

        deltas = []
        ok = True
        for metric in (RECALL, MRR):
            delta = current[metric] - baseline[metric]
            deltas.append(delta)
            if delta < -tolerance:
                ok = False

        delta_cell = " / ".join(f"{delta:+.3f}" for delta in deltas)
        if not ok:
            failed = True
            print(
                f"{label}: {RECALL} or {MRR} dropped below tolerance "
                f"(baseline {baseline_cell}, current {current_cell}, "
                f"tolerance {tolerance})",
                file=sys.stderr,
            )

        rows.append((label, baseline_cell, current_cell, delta_cell, "PASS" if ok else "FAIL"))

    header = "| Config | Baseline (recall@5 / MRR@5) | Current (recall@5 / MRR@5) | Δ (recall@5 / MRR@5) | Result |"
    separator = "|---|:---:|:---:|:---:|:---:|"
    table = [header, separator]
    table += [
        f"| {label} | {base} | {curr} | {delta} | {result} |"
        for label, base, curr, delta, result in rows
    ]
    print("\n".join(table))

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
