from __future__ import annotations

import unittest

import torch

from tflt_repro.strategies import anchored_euler, iterate_map


class StrategyTests(unittest.TestCase):
    def test_anchored_beta_one_returns_natural_pass(self) -> None:
        x = torch.tensor([1.0, 2.0])
        out = anchored_euler(x, lambda z: z + 10.0, K=6, beta=1.0)
        torch.testing.assert_close(out, torch.tensor([11.0, 12.0]))

    def test_block_anchored_beta_zero_matches_euler_chain(self) -> None:
        x = torch.tensor([1.0])
        out = anchored_euler(x, lambda z: 2.0 * z, K=2, beta=0.0)
        torch.testing.assert_close(out, torch.tensor([2.25]))

    def test_iterate_map_euler(self) -> None:
        x = torch.tensor([1.0])
        out = iterate_map(x, lambda z: 2.0 * z, strategy="euler", K=2)
        torch.testing.assert_close(out, torch.tensor([2.25]))

    def test_ema_sched_validates_length(self) -> None:
        x = torch.tensor([1.0])
        with self.assertRaises(ValueError):
            iterate_map(x, lambda z: z, strategy="ema_sched", K=2, per_step_alphas=[0.1])


if __name__ == "__main__":
    unittest.main()

