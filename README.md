# ToolForge-PT

**End-to-End LLM Post-Training (SFT, DPO, SimPO, ORPO, GRPO), Data Hygiene, Verifiable Evaluation & GPU Profiling Platform for Tool-Calling Agents**

ToolForge-PT systematically compares open-weights LLMs (`Qwen2.5-3B-Instruct`, `Llama-3.2-3B-Instruct`, plus 7B/8B reference baselines) across modern post-training methods for **reliable multi-step tool calling and abstention**:

- **Baselines:** Zero-shot Prompting vs. Constrained/Guided JSON Decoding
- **Supervised Fine-Tuning:** LoRA / QLoRA (`SFT`)
- **Offline Preference Optimization:** `DPO` (reference-based) vs. `SimPO` / `ORPO` (reference-free)
- **Online RL with Verifiable Rewards (RLVR):** `GRPO` with deterministic schema, AST, abstention, and length-regularized rewards

## System Architecture

```text
toolforge-pt/
├── configs/                # Reproducible YAML configs (data, SFT, DPO, SimPO, GRPO, Llama, eval)
├── src/toolforge/
│   ├── data/               # HF adapters (xLAM/Glaive), MinHash dedup, license/schema audit, decontamination
│   ├── verifier/           # Deterministic JSON schema + AST matcher + error taxonomy + GRPO rewards
│   ├── training/           # Unsloth/TRL trainers (SFT, DPO, SimPO, ORPO, GRPO) + W&B telemetry + resume
│   ├── evaluation/         # Reproducible Pass@k benchmark + vLLM GPU profiler (BF16/FP8/AWQ) + Pareto
│   ├── backend/            # FastAPI + SQLite run/trace store + interactive Run-Comparison Web Dashboard
│   └── cli.py              # Unified CLI (`toolforge audit|build-prefs|train|eval|profile|serve`)
├── notebooks/              # Thin Colab Pro+ (NVIDIA L4 / A100) launcher notebook
├── Dockerfile              # Containerized dashboard & API server
└── tests/                  # Full unit & integration test suite (pytest + GitHub Actions CI)
```

## Quickstart (Local CPU Demo)

```bash
uv sync --extra dev --extra serve
uv run pytest

# 1. Run data hygiene, MinHash dedup, schema/license audit & decontamination
uv run toolforge audit --demo

# 2. Generate verifier-checked hard-negative preference pairs (DPO/SimPO/ORPO)
uv run toolforge build-prefs

# 3. Dry-run post-training configs (SFT / DPO / SimPO / GRPO)
uv run toolforge train --config configs/train/qwen3b_grpo.yaml --dry-run

# 4. Run reproducible benchmark matrix & Pareto comparison
uv run toolforge eval --test-jsonl data/processed/train.jsonl --demo-matrix
uv run toolforge profile --test-jsonl data/processed/train.jsonl --concurrency 1,4

# 5. Launch the FastAPI Run-Comparison & Pareto Web Dashboard
uv run toolforge serve --port 8080
```

## Colab Pro+ GPU Workflow (NVIDIA L4 24GB / A100)

Open [`notebooks/colab_runner.ipynb`](notebooks/colab_runner.ipynb) in Google Colab Pro+:
1. Add `WANDB_API_KEY` (and optionally `HF_TOKEN` for gated Llama models) in **Colab Secrets**.
2. Mount Google Drive for persistent checkpoints and auto-resume on disconnect.
3. Run `toolforge audit --from-hf`, `toolforge build-prefs`, `toolforge train`, and `toolforge eval --backend vllm --quantization fp8`.
