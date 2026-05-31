#!/usr/bin/env python
"""Run configured lm-eval jobs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tflt_repro.config import load_experiment, merged_runs, select_runs
from tflt_repro.evaluate import evaluate_run


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "reproduce_official.yaml"))
    parser.add_argument("--run", nargs="+", default=["all"], help="Run tag(s), or all.")
    parser.add_argument("--out-dir", default=str(ROOT / "results"))
    parser.add_argument("--limit", type=int, default=None, help="Limit examples per task for smoke tests.")
    parser.add_argument("--device", default=None, help="Override configured device.")
    parser.add_argument("--batch-size", default=None, help="Override configured batch size.")
    parser.add_argument("--list", action="store_true", help="Only list configured runs.")
    parser.add_argument("--dry-run", action="store_true", help="Print selected runs without loading models.")
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    experiment = load_experiment(args.config)
    runs = select_runs(merged_runs(experiment), args.run)
    if args.list or args.dry_run:
        for run in runs:
            loop = run.get("loop")
            recipe = "baseline" if not loop else f"{loop['strategy']} K={loop['K']}"
            print(f"{run['tag']}: {run['model']} ({recipe})")
        return

    out_dir = Path(args.out_dir)
    for run in runs:
        result_path = out_dir / f"{run['tag']}.json"
        if args.skip_existing and result_path.exists():
            print(f"[{run['tag']}] exists, skipping: {result_path}")
            continue
        evaluate_run(
            run,
            out_dir=out_dir,
            limit=args.limit,
            device_override=args.device,
            batch_size_override=args.batch_size,
        )


if __name__ == "__main__":
    main()

