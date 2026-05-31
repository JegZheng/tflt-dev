#!/usr/bin/env python
"""Convenience launcher for the official two-model reproduction."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN_EVAL = ROOT / "scripts" / "run_eval.py"

RUN_GROUPS = {
    "q4b": ["q4b_baseline_16t", "q4b_blkanc_K6_b050_p1518_16t"],
    "q30b": ["q30b_baseline_16t", "q30b_blkanc_K6_b050_p2225_16t"],
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", choices=RUN_GROUPS, default=list(RUN_GROUPS))
    parser.add_argument("--baselines", action="store_true", help="Also run baseline tags.")
    parser.add_argument("--config", default=str(ROOT / "configs" / "reproduce_official.yaml"))
    parser.add_argument("--out-dir", default=str(ROOT / "results"))
    parser.add_argument("--limit", type=int, default=None, help="Limit examples per task.")
    parser.add_argument("--device", default=None, help="Override device for all selected runs.")
    parser.add_argument("--batch-size", default=None, help="Override batch size for all selected runs.")
    args = parser.parse_args()

    tags = []
    for model_key in args.models:
        group = RUN_GROUPS[model_key]
        tags.extend(group if args.baselines else [group[-1]])

    cmd = [
        sys.executable,
        str(RUN_EVAL),
        "--config",
        args.config,
        "--out-dir",
        args.out_dir,
        "--run",
        *tags,
    ]
    if args.limit is not None:
        cmd += ["--limit", str(args.limit)]
    if args.device:
        cmd += ["--device", args.device]
    if args.batch_size:
        cmd += ["--batch-size", args.batch_size]
    print(" ".join(cmd))
    raise SystemExit(subprocess.call(cmd))


if __name__ == "__main__":
    main()

