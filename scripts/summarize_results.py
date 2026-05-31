#!/usr/bin/env python
"""Summarize lm-eval JSON files produced by this repo."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="*", default=["results/*.json"])
    args = parser.parse_args()

    files = []
    for pattern in args.paths:
        files.extend(Path().glob(pattern))
    if not files:
        raise SystemExit("no result files found")

    for path in sorted(files):
        data = json.loads(path.read_text())
        print(f"\n{path}")
        for task, scores in sorted(data.get("results", {}).items()):
            metric = _preferred_metric(scores)
            if metric is None:
                continue
            name, value = metric
            print(f"  {task:35s} {name:18s} {value:.4f}")


def _preferred_metric(scores: dict) -> tuple[str, float] | None:
    for name in ("acc_norm,none", "acc,none", "exact_match,none", "perplexity,none"):
        value = scores.get(name)
        if isinstance(value, int | float):
            return name, float(value)
    for name, value in scores.items():
        if "stderr" not in name and isinstance(value, int | float):
            return name, float(value)
    return None


if __name__ == "__main__":
    main()

