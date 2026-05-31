"""Reproduction utilities for Training-Free Looped Transformers."""

from .patches.qwen import LoopConfig, describe_loop, patch_qwen_loop, unpatch_qwen_loop
from .strategies import anchored_euler, iterate_map

__all__ = [
    "LoopConfig",
    "anchored_euler",
    "describe_loop",
    "iterate_map",
    "patch_qwen_loop",
    "unpatch_qwen_loop",
]

