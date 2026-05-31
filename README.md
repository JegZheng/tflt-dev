# Training-Free Looped Transformer Reproduction

这个仓库是一个独立复现实验工程，用来复现
[L-z-Chen/Training-Free-Looped-Transformer](https://github.com/L-z-Chen/Training-Free-Looped-Transformer)
和论文 [Training-Free Looped Transformers](https://arxiv.org/pdf/2605.23872)
中的推理时 layer-loop 实验。

目标不是复制原仓库的单文件脚本，而是把复现拆成可维护的模块：

- `src/tflt_repro/strategies.py`: 与模型无关的 loop / RK / anchored Euler 策略，可单元测试。
- `src/tflt_repro/patches/qwen.py`: Qwen/Qwen-MoE decoder runtime patch，不改权重。
- `scripts/run_eval.py`: YAML 驱动的 `lm-evaluation-harness` runner。
- `scripts/reproduce.py`: 官方两模型 16-task 复现入口。
- `configs/`: 官方复现配置、论文 recipe 起点、smoke-test 配置。
- `tests/`: 不下载模型也能跑的本地策略和配置测试。

## Method

设 loop window 的一次自然前向为 `g(h)`。官方公开仓库的两模型复现脚本使用：

```text
natural = g(h_in)
h_iter  = h_in + (1/K) * (natural - h_in)
for t = 1..K-1:
    h_iter = h_iter + (1/K) * (g(h_iter) - h_iter)
h_out = beta * natural + (1 - beta) * h_iter
```

默认官方配置为 `strategy=block_anchored, K=6, beta=0.5, cache_strategy=first`。
本仓库也保留了论文描述的 mid-4 dense/block 与 MoE/layer recipe 起点，见
`configs/paper_recipe.yaml`。

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

检查环境：

```bash
python scripts/check_env.py
```

注意：完整复现需要 Hugging Face 上的 Qwen3 权限、本地 GPU，以及 `lm-eval`。30B
bf16 权重大约 60GB，建议 H100 80GB 或同等级显存。

## Run A Smoke Test

先用少量样本验证 pipeline：

```bash
python scripts/run_eval.py \
  --config configs/smoke.yaml \
  --run q4b_smoke_baseline q4b_smoke_loop \
  --limit 5 \
  --device cuda:0
```

## Reproduce Official 16-Task Runs

只跑 looped runs：

```bash
python scripts/reproduce.py --models q4b q30b
```

同时跑 baseline：

```bash
python scripts/reproduce.py --models q4b q30b --baselines
```

等价的底层入口：

```bash
python scripts/run_eval.py \
  --config configs/reproduce_official.yaml \
  --run q4b_baseline_16t q4b_blkanc_K6_b050_p1518_16t
```

输出默认写入 `results/<tag>.json`。汇总：

```bash
python scripts/summarize_results.py "results/*.json"
```

## Configs

`configs/reproduce_official.yaml` 对齐官方仓库：

| tag | model | window | recipe |
| --- | --- | --- | --- |
| `q4b_baseline_16t` | `Qwen/Qwen3-4B-Base` | none | baseline |
| `q4b_blkanc_K6_b050_p1518_16t` | `Qwen/Qwen3-4B-Base` | `[15,16,17,18]` | `block_anchored`, `K=6`, `beta=0.5` |
| `q30b_baseline_16t` | `Qwen/Qwen3-30B-A3B` | none | baseline |
| `q30b_blkanc_K6_b050_p2225_16t` | `Qwen/Qwen3-30B-A3B` | `[22,23,24,25]` | `block_anchored`, `K=6`, `beta=0.5` |

`configs/paper_recipe.yaml` 是论文 recipe 的起点。不同 `lm-eval` 版本中的
`mmlu_pro` / `gpqa` task 名称可能不同，正式跑前请用本地 `lm-eval --tasks list`
确认。

## Local Tests

这些测试不加载 Qwen 模型：

```bash
PYTHONPATH=src python -m unittest discover -s tests
```

## Implementation Notes

- Patch 是 runtime monkey patch，只替换 inner model 的 `forward`，不修改权重。
- 默认 `decode_mode=bypass`，和 loglikelihood 评估一致：loop 只发生在 prefill。
- `cache_strategy=first` 会用进入 loop window 前的 hidden state 写 KV cache，和官方复现脚本一致。
- 如果要做 generation 任务，可以把 `decode_mode` 改为 `full` 或 `first_n`，但 decode 成本会随 K 增加。

