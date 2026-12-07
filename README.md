# ToolForge-PT

**End-to-End LLM Post-Training (SFT, DPO, SimPO, GRPO), Data Decontamination, Verifiable Evaluation & vLLM GPU Profiling Platform for Tool-Calling Agents**

[![CI](https://github.com/zangdo/toolforge-pt/actions/workflows/ci.yml/badge.svg)](https://github.com/zangdo/toolforge-pt/actions/workflows/ci.yml)

ToolForge-PT systematically evaluates open-weights LLMs across modern post-training paradigms (**SFT**, **DPO**, **SimPO**, and online RLVR **GRPO**) for **structured tool calling and abstention**, pairing rigorous **data hygiene & train/test decontamination** with deterministic error taxonomy analysis and **vLLM BF16/FP8 GPU serving profiling**.

> **Full Technical Report (with real A100-80GB benchmarks & trace-level error analysis):** [`docs/REPORT.md`](docs/REPORT.md)

---

## Real Experimental Results (NVIDIA A100-SXM4-80GB, `glaive-function-calling-v2`)

Auditing `4,000` raw samples removed **`81.1%`** redundant/leaked records (`1,732` exact dupes, `1,147` MinHash near-dupes, `14` schema/label errors, `351` train/test 8-gram decontamination overlaps), yielding a strictly clean `534 train / 111 val / 111 test` benchmark.

### Post-Training & Scaling Comparison (`test` Split, N = 111, vLLM)

| Run ID | Model | Method | Quant | Pass@1 Acc | Schema Valid | Abstain F1 | P50 (ms) | Tok/s | Pareto |
|---|---|---|---|---:|---:|---:|---:|---:|:---:|
| **`qwen3b-grpo-fp8`** | **Qwen2.5-3B** | **GRPO** | **FP8** | **77.5%** | **83.8%** | **83.9%** | **171.7** | **130.2** | **YES** |
| `qwen3b-grpo-bf16` | Qwen2.5-3B | GRPO | BF16 | 76.6% | 82.9% | 82.6% | 203.6 | 108.2 | — |
| `qwen3b-simpo-bf16` | Qwen2.5-3B | SimPO | BF16 | 76.6% | 83.8% | 82.6% | 207.4 | 108.5 | — |
| `qwen3b-sft-bf16` | Qwen2.5-3B | SFT | BF16 | 75.7% | 82.9% | 81.8% | 209.3 | 108.3 | — |
| `qwen14b-base-bf16` | Qwen2.5-14B | Base | BF16 | 71.2% | 80.2% | 73.2% | 568.7 | 49.2 | — |
| `qwen3b-dpo-bf16` | Qwen2.5-3B | DPO | BF16 | 46.8%* | 46.8% | 63.8% | 179.0 | 106.2 | — |
| `qwen7b-base-bf16` | Qwen2.5-7B | Base | BF16 | 46.8%* | 46.8% | 63.8% | 290.1 | 93.2 | — |
| `qwen3b-base-bf16` | Qwen2.5-3B | Base | BF16 | 45.0% | 48.6% | 54.4% | 196.0 | 154.5 | — |

\* *Trace-level root-cause analysis in [`docs/REPORT.md`](docs/REPORT.md) shows `DPO` suffered short-sequence abstention mode collapse (avoided by length-normalized `SimPO` and online `GRPO`), while zero-shot `Qwen2.5-7B` omitted closing `</tool_call>` tags on all 59 tool calls.*

### Key Takeaways
- **3B Post-Trained Beats 14B Zero-Shot:** `qwen3b-grpo-fp8` achieves **`+32.5 pp`** over `3B Base` and **`+6.3 pp`** over `Qwen2.5-14B-Instruct` (`77.5%` vs. `71.2%`) at **`3.31×` lower P50 latency** (`171.7 ms` vs. `568.7 ms`) and **`2.64×` higher throughput**.
- **High-Concurrency Serving (`C=16`, vLLM BF16):** `3B` reaches **`1,230.9 tok/s`** (`436.1 ms` P95, `852×` KV-cache concurrency) vs. `7B`'s **`793.4 tok/s`** (`639.7 ms` P95, `465.5×` KV-cache concurrency).
- **Zero-Loss FP8 Speedup:** Serving GRPO in FP8 cut P50 latency by **15.7%** (`203.6 → 171.7 ms`) and raised throughput by **20.3%** with zero accuracy regressions (`1 improved / 0 regressed`).

---

## System Architecture

```text
toolforge-pt/
├── configs/                # Reproducible YAML configs (data, SFT, DPO, SimPO, GRPO, Llama, 7B, eval)
├── docs/REPORT.md          # Full technical report with A100-80GB results & trace error analysis
├── src/toolforge/
│   ├── data/               # HF adapters (Glaive/xLAM), MinHash dedup, schema/license audit, decontamination
│   ├── verifier/           # Deterministic JSON schema + AST matcher + 9-class error taxonomy + GRPO rewards
│   ├── training/           # Auto-GPU (T4/L4/A100-40/80) TRL/Unsloth trainers + W&B telemetry + resume
│   ├── evaluation/         # Pass@k benchmark harness + native batched vLLM profiler + Pareto frontier
│   ├── backend/            # FastAPI + SQLite run/trace store + interactive Run-Comparison Web Dashboard
│   └── cli.py              # Unified CLI (`toolforge audit|build-prefs|train|eval|profile|serve`)
├── notebooks/              # Thin Colab Pro+ (T4 / L4 / A100) launcher notebook
├── Dockerfile              # Containerized dashboard & API server
└── tests/                  # 24 unit & integration tests (pytest + GitHub Actions CI)
```

## Quickstart (Local CPU)

```bash
uv sync --extra dev --extra serve
uv run pytest

uv run toolforge audit --demo
uv run toolforge build-prefs
uv run toolforge train --config configs/train/qwen3b_grpo.yaml --dry-run
uv run toolforge eval --test-jsonl data/processed/train.jsonl --demo-matrix
uv run toolforge serve --port 8080
```
