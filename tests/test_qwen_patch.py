from __future__ import annotations

import unittest

import torch

from tflt_repro.patches.qwen import LoopConfig, patch_qwen_loop, unpatch_qwen_loop


class DummyConfig:
    use_cache = False
    use_return_dict = True
    model_type = "qwen3"


class DummyLayer(torch.nn.Module):
    def __init__(self, scale: float = 1.0, bias: float = 0.0):
        super().__init__()
        self.scale = scale
        self.bias = bias
        self.attention_type = "full_attention"

    def forward(self, hidden_states, **kwargs):
        return hidden_states * self.scale + self.bias


class DummyInner(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = DummyConfig()
        self.layers = torch.nn.ModuleList(
            [
                DummyLayer(bias=1.0),
                DummyLayer(scale=2.0),
                DummyLayer(bias=1.0),
                DummyLayer(bias=1.0),
            ]
        )
        self.norm = torch.nn.Identity()

    def embed_tokens(self, input_ids):
        return torch.zeros(input_ids.shape[0], input_ids.shape[1], 1)

    def forward(self, input_ids=None, inputs_embeds=None, **kwargs):
        hidden = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        for layer in self.layers:
            hidden = layer(hidden)
        return hidden


class DummyCausalLM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = DummyInner()

    def forward(self, *args, **kwargs):
        return self.model(*args, **kwargs)


class QwenPatchTests(unittest.TestCase):
    def test_block_anchored_patch_splits_loop_window(self) -> None:
        model = DummyCausalLM()
        patch_qwen_loop(
            model,
            LoopConfig(loop_indices=[1, 2], K=2, strategy="block_anchored", anchor_beta=0.0),
        )
        out = model(input_ids=torch.ones(1, 1, dtype=torch.long))
        torch.testing.assert_close(out.last_hidden_state, torch.tensor([[[4.5]]]))

    def test_unpatch_restores_forward(self) -> None:
        model = DummyCausalLM()
        original = model.model.forward
        patch_qwen_loop(model, LoopConfig(loop_indices=[1, 2]))
        unpatch_qwen_loop(model)
        self.assertIs(model.model.forward.__func__, original.__func__)


if __name__ == "__main__":
    unittest.main()
