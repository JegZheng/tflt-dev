"""lm-evaluation-harness runner."""

from __future__ import annotations

import json
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .patches.qwen import LoopConfig, describe_loop, patch_qwen_loop


def evaluate_run(
    run: dict[str, Any],
    *,
    out_dir: str | Path,
    limit: int | None = None,
    device_override: str | None = None,
    batch_size_override: str | int | None = None,
) -> Path:
    """Load one configured model, run lm-eval, and write a JSON result."""

    try:
        from lm_eval import simple_evaluate
        from lm_eval.models.huggingface import HFLM
        from lm_eval.tasks import TaskManager
    except ImportError as exc:
        raise RuntimeError(
            "lm-eval is not installed. Install with `pip install -r requirements.txt`."
        ) from exc

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    tag = run["tag"]
    model_name = run["model"]
    dtype = _torch_dtype(run.get("dtype", "bfloat16"))
    device = device_override or run.get("device", "cuda:0")
    batch_size = batch_size_override if batch_size_override is not None else run.get("batch_size", "auto")
    batch_size = int(batch_size) if batch_size != "auto" else "auto"
    trust_remote_code = bool(run.get("trust_remote_code", True))

    print(f"[{tag}] loading {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote_code)
    model = _load_model(
        model_name,
        dtype=dtype,
        trust_remote_code=trust_remote_code,
        attn_implementation=run.get("attn_implementation", "sdpa"),
    )
    model.to(device)
    model.eval()

    if loop_cfg := run.get("loop"):
        patch_qwen_loop(model, LoopConfig.from_mapping(loop_cfg))
        loop_description = describe_loop(model)
        print(f"[{tag}] patched: {loop_description}")
    else:
        loop_description = "baseline"
        print(f"[{tag}] baseline")

    task_manager = None
    if include_path := run.get("include_path"):
        task_manager = TaskManager(include_path=include_path)

    tasks = run["tasks"]
    num_fewshot = int(run.get("num_fewshot", 0))
    run_limit = limit if limit is not None else run.get("limit")
    lm = HFLM(
        pretrained=model,
        tokenizer=tokenizer,
        batch_size=batch_size,
        add_bos_token=bool(run.get("add_bos_token", False)),
    )

    print(f"[{tag}] running {len(tasks)} task(s)")
    t0 = time.time()
    results = simple_evaluate(
        model=lm,
        tasks=tasks,
        num_fewshot=num_fewshot,
        limit=run_limit,
        bootstrap_iters=0,
        confirm_run_unsafe_code=bool(run.get("confirm_run_unsafe_code", True)),
        task_manager=task_manager,
    )
    elapsed = time.time() - t0

    summary = {
        "tag": tag,
        "model": model_name,
        "tasks": tasks,
        "num_fewshot": num_fewshot,
        "limit": run_limit,
        "loop": run.get("loop"),
        "loop_description": loop_description,
        "device": device,
        "batch_size": batch_size,
        "elapsed_s": elapsed,
        "versions": _versions(),
        "results": results.get("results", {}),
        "group_subtasks": results.get("group_subtasks", {}),
        "config": run,
    }
    result_path = out_path / f"{tag}.json"
    result_path.write_text(json.dumps(summary, indent=2, default=str))
    print(f"[{tag}] wrote {result_path}")
    return result_path


def _load_model(
    model_name: str,
    *,
    dtype: torch.dtype,
    trust_remote_code: bool,
    attn_implementation: str | None,
):
    kwargs: dict[str, Any] = {"trust_remote_code": trust_remote_code}
    if attn_implementation:
        kwargs["attn_implementation"] = attn_implementation
    try:
        return AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype, **kwargs)
    except TypeError:
        return AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype, **kwargs)


def _torch_dtype(name: str) -> torch.dtype:
    mapping = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    try:
        return mapping[name.lower()]
    except KeyError as exc:
        raise ValueError(f"unsupported dtype: {name!r}") from exc


def _versions() -> dict[str, str]:
    packages = ["torch", "transformers", "lm_eval"]
    found = {}
    for package in packages:
        try:
            found[package] = version(package)
        except PackageNotFoundError:
            found[package] = "not-installed"
    return found

