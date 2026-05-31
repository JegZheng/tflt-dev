from __future__ import annotations

import unittest
from pathlib import Path

from tflt_repro.config import load_experiment, merged_runs, select_runs


ROOT = Path(__file__).resolve().parents[1]


class ConfigTests(unittest.TestCase):
    def test_official_config_loads(self) -> None:
        exp = load_experiment(ROOT / "configs" / "reproduce_official.yaml")
        runs = merged_runs(exp)
        self.assertEqual(len(runs), 4)
        self.assertIn("tasks", runs[0])
        self.assertEqual(runs[1]["loop"]["strategy"], "block_anchored")

    def test_select_runs(self) -> None:
        exp = load_experiment(ROOT / "configs" / "reproduce_official.yaml")
        runs = select_runs(merged_runs(exp), ["q4b_baseline_16t"])
        self.assertEqual([run["tag"] for run in runs], ["q4b_baseline_16t"])


if __name__ == "__main__":
    unittest.main()

