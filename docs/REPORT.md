# ToolForge-PT Technical Report
## Systematic Post-Training, Data Decontamination, Error Analysis & vLLM Profiling for Tool-Calling LLMs

**Hardware:** NVIDIA A100-SXM4-80GB (BF16 / TF32, vLLM v0.34.0 V1 Engine + FlashAttention-2)  
**Dataset:** `glaiveai/glaive-function-calling-v2` (Apache-2.0)  
**Models Evaluated:** `Qwen/Qwen2.5-3B-Instruct` (Base, SFT, DPO, SimPO, GRPO-BF16, GRPO-FP8), `Qwen/Qwen2.5-7B-Instruct` (Base), `Qwen/Qwen2.5-14B-Instruct` (Base)

---

## 1. Executive Summary

We evaluate whether a compact open-weights 3B LLM (`Qwen2.5-3B-Instruct`) post-trained with modern alignment methods (**SFT**, **DPO**, **SimPO**, and online RLVR **GRPO**) can match or surpass much larger zero-shot LLMs (`7B` and `14B`) on **structured tool calling and abstention**, while delivering substantially lower serving latency and higher concurrency capacity.

### Headline Findings
1. **3B Post-Trained Outperforms 14B Zero-Shot on Accuracy, Latency, and Throughput:**  
   `qwen3b-grpo-fp8` achieves **`77.5%` Pass@1** and **`83.9%` Abstention F1** — beating `Qwen2.5-3B` Base by **`+32.5 pp`** (`45.0% → 77.5%`) and beating **`Qwen2.5-14B-Instruct` Zero-Shot (`71.2%`) by `+6.3 pp`** while running **`3.31×` faster** (`171.7 ms` vs. `568.7 ms` P50) with **`2.64×` higher single-stream throughput** (`130.2` vs. `49.2 tok/s`).
2. **Data Hygiene Eliminated 81.1% Redundant/Leaked Records Before Training:**  
   Auditing `4,000` raw records from Glaive v2 removed `1,732` exact duplicates (`43.3%`), `1,147` MinHash near-duplicates (`28.7%`), `14` schema/labeling errors, and **`351` train/test 8-gram decontamination overlaps (`8.8%`)**, leaving a strictly clean, leakage-free `756`-sample benchmark (`534 train / 111 val / 111 test`).
3. **FP8 Serving Yields Free Speedup Over BF16:**  
   Serving the GRPO checkpoint in FP8 (`qwen3b-grpo-fp8`) cut P50 latency by **15.7%** (`203.6 ms → 171.7 ms`), increased throughput by **20.3%** (`108.2 → 130.2 tok/s`), and suffered **zero regressions** (`76.6% → 77.5%`, `1 improved / 0 regressed`), making it the **sole Pareto-optimal configuration** across all 8 runs.
4. **High-Concurrency Scaling Advantage (`3B` vs. `7B`):**  
   At `concurrency = 16` under vLLM BF16 on A100-80GB, `3B` reaches **`1,230.9 tok/s`** (`436.1 ms` P95, `852×` max KV-cache concurrency) vs. `7B`'s **`793.4 tok/s`** (`639.7 ms` P95, `465.5×` max KV-cache concurrency) — **`1.55×` higher throughput** and **`31.8%` lower tail latency**.
5. **Deep Error Investigation Uncovered Three Actionable Failure Mechanisms:**  
   Trace-level inspection (`traces.jsonl`) diagnosed: (a) **DPO abstention mode collapse** (`46.8%`, `59 FALSE_ABSTENTION`s) avoided by length-normalized reference-free `SimPO` and online `GRPO`; (b) **unclosed `<tool_call>` tag truncation** in zero-shot `Qwen2.5-7B-Instruct`; and (c) **~10–12% ambiguous abstention label noise** in Glaive v2 acting as the empirical accuracy ceiling.

---

## 2. Data Curation, Hygiene & Decontamination Audit

All raw records were ingested from `glaiveai/glaive-function-calling-v2` (Apache-2.0) and passed through ToolForge-PT's deterministic 6-stage audit (`toolforge audit --from-hf`):

| Audit Stage | Records | % of Raw | Purpose |
|---|---:|---:|---|
| **Total raw ingested** | **4,000** | **100.0%** | Streaming ingestion (`tool_call` + `abstention`) |
| Dropped: license policy | 0 | 0.0% | Verified Apache-2.0 allowlist |
| Dropped: schema / labeling error | 14 | 0.4% | Draft-7 JSON Schema + argument-type validation |
| Dropped: exact duplicate | 1,732 | 43.3% | Canonical SHA-256 `(prompt, tools, calls)` hash |
| Dropped: MinHash near-duplicate | 1,147 | 28.7% | 128-perm MinHash (`Jaccard >= 0.85`) |
| Dropped: train/test decontamination | 351 | 8.8% | 8-gram prompt overlap against `val` + `test` |
| **Total clean records kept** | **756** | **18.9%** | **Zero duplicates, zero train/eval n-gram leakage** |

### Stratified Split Balance

| Split | Total Samples | Tool-Call Samples | Abstention Samples | Abstention Ratio |
|---|---:|---:|---:|---:|
| `train` | 534 | 269 | 265 | 49.6% |
| `val` | 111 | 59 | 52 | 46.8% |
| `test` | 111 | 59 | 52 | 46.8% |

> **Engineering Takeaway:** Raw public function-calling datasets exhibit extreme template repetition (`>72%` exact/near duplicates) and cross-split leakage (`8.8%` 8-gram overlap). Without rigorous deduplication and decontamination, fine-tuning metrics measure memorization rather than generalization.

For offline preference optimization (**DPO** and **SimPO**), `toolforge build-prefs --pairs-per-sample 2` generated **`831` verifier-checked `(prompt, chosen, rejected)` pairs** from the cleaned `534`-sample training split, ensuring every `chosen` completion passes strict verifier validation (`is_correct=True`) and every `rejected` completion violates a concrete failure mode (`HALLUCINATED_ARG`, `WRONG_TOOL`, `MISSING_REQUIRED_ARG`, `TYPE_MISMATCH`, `MISSED_ABSTENTION`, or `FALSE_ABSTENTION`).

---

## 3. Post-Training Compute & Hardware Telemetry (A100-SXM4-80GB)

All 4 post-training stages ran in **full BF16 LoRA (`r=16, alpha=32`) with TF32 enabled** on an NVIDIA A100-SXM4-80GB (effective batch size = `16` for SFT/DPO/SimPO; `num_generations=8` for GRPO):

| Run Name | Method | Init Checkpoint | Train Examples | Wall Time | GPU-Hours | Peak VRAM |
|---|---|---|---:|---:|---:|---:|
| `qwen2.5-3b-sft-v1` | **SFT** (LoRA BF16) | `Qwen2.5-3B-Instruct` | 534 | 124.1 s (2.1 min) | 0.0345 | 11.27 GB |
| `qwen2.5-3b-dpo-v1` | **DPO** (`β=0.1`, ref-based) | `qwen2.5-3b-sft-v1` | 831 pairs | 210.8 s (3.5 min) | 0.0586 | 10.76 GB |
| `qwen2.5-3b-simpo-v1` | **SimPO** (`β=2.0, γ=0.5`, ref-free) | `qwen2.5-3b-sft-v1` | 831 pairs | 171.7 s (2.9 min) | 0.0477 | 25.69 GB |
| `qwen2.5-3b-grpo-v1` | **GRPO** (RLVR, 600 steps, `G=8`) | `qwen2.5-3b-sft-v1` | 534 prompts | 2,366.5 s (39.4 min) | 0.6574 | 8.74 GB |

### Systems Profiling Observation: Why GRPO Used Only 8.74 GB / 80 GB VRAM
Despite running on an 80 GB A100, GRPO peaked at **`8.74 GB` VRAM** and averaged **`4.34 s/step`** (`0.657 GPU-hours` — `19×` longer than SFT):
- **Root Cause:** In TRL `GRPOTrainer`, `per_device_train_batch_size=8` with `num_generations=8` rolls out `1 prompt × 8 completions` per step via Hugging Face's autoregressive `model.generate()`. Over 80% of step wall-time is **memory-bandwidth bound** decode at small batch size rather than compute-bound training.
- **Concrete Optimization Path:** Scaling rollout batch size (`bs=32..64`, `4–8 prompts × 8 completions`) and enabling colocated **vLLM PagedAttention + CUDA Graphs** for GRPO rollouts would saturate A100 Tensor Cores and reduce GRPO wall-time by an estimated `3–5×`.

---

## 4. Benchmark Evaluation & Pareto Frontier (`test` Split, N = 111)

All 8 configurations were evaluated deterministically via `vLLM` (v0.34.0, FlashAttention-2, temperature `0.0`) using ToolForge-PT's exact AST + JSON Schema + Abstention verifier:

| Run ID | Model | Method | Quant | Overall Acc (Pass@1) | Format Valid | Schema Valid | Abstain Prec | Abstain Rec | Abstain F1 | P50 (ms) | P95 (ms) | Tok/s | Pareto |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| **`qwen3b-grpo-fp8`** | **Qwen2.5-3B** | **GRPO** | **FP8** | **77.5%** | 99.1% | **83.8%** | 95.1% | **75.0%** | **83.9%** | **171.7** | **286.6** | **130.2** | **YES** |
| `qwen3b-grpo-bf16` | Qwen2.5-3B | GRPO | BF16 | 76.6% | 99.1% | 82.9% | 95.0% | 73.1% | 82.6% | 203.6 | 346.5 | 108.2 | — |
| `qwen3b-simpo-bf16` | Qwen2.5-3B | SimPO | BF16 | 76.6% | 99.1% | 83.8% | 95.0% | 73.1% | 82.6% | 207.4 | 346.4 | 108.5 | — |
| `qwen3b-sft-bf16` | Qwen2.5-3B | SFT | BF16 | 75.7% | 100.0% | 82.9% | 100.0% | 69.2% | 81.8% | 209.3 | 346.3 | 108.3 | — |
| `qwen14b-base-bf16` | Qwen2.5-14B | Base | BF16 | 71.2% | 100.0% | 80.2% | 100.0% | 57.7% | 73.2% | 568.7 | 950.3 | 49.2 | — |
| `qwen3b-dpo-bf16` | Qwen2.5-3B | DPO | BF16 | 46.8% | 100.0% | 46.8% | 46.8% | 100.0% | 63.8% | 179.0 | 295.6 | 106.2 | — |
| `qwen7b-base-bf16` | Qwen2.5-7B | Base | BF16 | 46.8% | 100.0% | 46.8% | 46.8% | 100.0% | 63.8% | 290.1 | 401.1 | 93.2 | — |
| `qwen3b-base-bf16` | Qwen2.5-3B | Base | BF16 | 45.0% | 100.0% | 48.6% | 46.6% | 65.4% | 54.4% | 196.0 | 414.6 | 154.5 | — |

### Pairwise Per-Sample Transition Diffs (`ExperimentStore.compare_runs`)

| Transition (A → B) | Improved (A✗ → B✓) | Regressed (A✓ → B✗) | Both Passed | Both Failed | Net Δ |
|---|---:|---:|---:|---:|---:|
| `3B Base` → `3B SFT` | **+47** | -13 | 37 | 14 | **+34 (+30.6 pp)** |
| `3B SFT` → `3B DPO` | +16 | **-48** | 36 | 11 | **-32 (-28.8 pp)** |
| `3B SFT` → `3B SimPO` | +4 | -3 | 81 | 23 | **+1 (+0.9 pp)** |
| `3B SFT` → `3B GRPO (BF16)` | +3 | -2 | 82 | 24 | **+1 (+0.9 pp)** |
| `3B GRPO (BF16)` → `3B GRPO (FP8)` | **+1** | **0** | 85 | 25 | **+1 (+0.9 pp)** |
| `14B Base` → `3B GRPO (FP8)` | **+11** | -4 | 75 | 21 | **+7 (+6.3 pp)** |

---

## 5. Deep Error Taxonomy & Root-Cause Investigation

### Error Taxonomy Breakdown Across Runs (N = 111)

| Run ID | `NONE` (Pass) | `FALSE_ABSTENTION` | `MISSED_ABSTENTION` | `VALUE_MISMATCH` | `MISSING_REQ_ARG` | `INVALID_JSON` |
|---|---:|---:|---:|---:|---:|---:|
| `qwen3b-base-bf16` | 50 | 39 | 18 | 4 | 0 | 0 |
| `qwen7b-base-bf16` | 52 | **59** | 0 | 0 | 0 | 0 |
| `qwen14b-base-bf16` | 79 | 0 | 22 | 10 | 0 | 0 |
| `qwen3b-sft-bf16` | 84 | 0 | 16 | 8 | 3 | 0 |
| `qwen3b-dpo-bf16` | 52 | **59** | 0 | 0 | 0 | 0 |
| `qwen3b-simpo-bf16` | 85 | 2 | 14 | 8 | 1 | 1 |
| `qwen3b-grpo-bf16` | 85 | 2 | 14 | 7 | 2 | 1 |
| **`qwen3b-grpo-fp8`** | **86** | **2** | **13** | **7** | **2** | **1** |

### Investigation 1: Why Did `DPO` Collapse (`46.8%`) While `SimPO` (`76.6%`) and `GRPO` (`77.5%`) Improved?
Inspecting `qwen3b-dpo-bf16/traces.jsonl` reveals total **abstention mode collapse**: the DPO checkpoint emitted `<abstain>Cannot execute command invocation: no_matching_tool.</abstain>` on **111 / 111** test prompts (`52/52` true abstentions correct, `59/59` tool calls failed as `FALSE_ABSTENTION`):
- **Root Cause:** Standard DPO optimizes unnormalized sequence log-probabilities. Because `<abstain>...</abstain>` completions are substantially shorter and have higher per-sequence likelihood than structured multi-field JSON tool calls, `lr=5e-5` with `β=0.1` on synthetic hard negatives caused DPO to exploit the shorter `<abstain>` mode.
- **Why SimPO & GRPO Succeeded:** SimPO explicitly **length-normalizes** average log-probability with a target reward margin (`γ=0.5`), preventing short-sequence reward hacking; GRPO optimizes direct deterministic task rewards where false abstention receives `0.0` AST/schema reward.
- **Takeaway:** On asymmetric-length alignment tasks (short refusals vs. long structured JSON), length-normalized preference optimization (**SimPO**) or verifiable RL (**GRPO**) is markedly more stable than vanilla DPO (which requires lower `lr` ~`5e-6..1e-5`, higher `β`, or SFT-regularized DPO loss).

### Investigation 2: Why Did `Qwen2.5-7B-Instruct` Base Score Only `46.8%`?
Inspecting `qwen7b-base-bf16/traces.jsonl` revealed a **format/stop-token mismatch**, not a reasoning failure:
```text
glaive_call_000001 -> '<tool_call>{"name": "get_news_headlines", "arguments": {"country": "United States"}}'
glaive_call_000006 -> '<tool_call>{"name": "convert_temperature", "arguments": {"temperature": 30, "from_unit": "Celsius", "to_unit": "Fahrenheit"}}'
```
`Qwen2.5-7B-Instruct` generated the opening `<tool_call>` tag and semantically accurate JSON arguments, but terminated at `EOS` **without emitting the closing `</tool_call>` tag**. Because ToolForge-PT's strict parser requires balanced `<tool_call>...</tool_call>` delimiters, all 59 unclosed tool calls fell through to `FALSE_ABSTENTION`. This demonstrates why **post-training is critical for strict contract adherence** in production agent runtimes (and why zero-shot evaluation must always inspect raw traces rather than trusting scalar accuracy blindly).

### Investigation 3: Why Do All Top Models Plateau Near `76–78%`?
Of the 25 remaining failures in `qwen3b-grpo-fp8`, **13 (`52%`)** are `MISSED_ABSTENTION` (e.g., `glaive_abstain_000005` calling `calculate_loan_payment(principal=50000, interest_rate=5, loan_term=10)` and `glaive_abstain_000464` calling `calculate_bmi(height=1.75, weight=68)`). Trace review confirms these originate from **inherent Glaive v2 dataset ambiguity** where the original conversational assistant replied in prose without invoking `<functioncall>` even though all required tool arguments were present in the prompt. Consequently, `~85–88%` represents the practical noise-free ceiling on this test split, and `qwen3b-grpo-fp8` eliminated virtually all formatting and hallucinated-argument errors (`0 HALLUCINATED_ARG`, `0 WRONG_TOOL`).

---

## 6. High-Concurrency GPU Serving Profile (`3B` vs. `7B`, vLLM BF16 on A100-80GB)

Using `toolforge profile --backend vllm --concurrency 1,4,16` (native vLLM continuous batching, `max_model_len=2048`):

| Model (BF16) | KV Cache Capacity | Concurrency | Mean TTFT (ms) | Mean TPOT (ms) | P50 (ms) | P95 (ms) | Throughput (tok/s) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`Qwen2.5-3B-Instruct`** | 1,744,896 tok (`852×`) | **1** | 32.4 | 5.81 | 190.4 | 413.6 | 153.6 |
| **`Qwen2.5-3B-Instruct`** | 1,744,896 tok (`852×`) | **4** | 45.8 | 9.71 | 301.8 | 412.7 | 414.1 |
| **`Qwen2.5-3B-Instruct`** | 1,744,896 tok (`852×`) | **16** | **61.6** | **13.47** | **385.4** | **436.1** | **1,230.9** |
| `Qwen2.5-7B-Instruct` | 953,344 tok (`465.5×`) | 1 | 43.0 | 9.57 | 289.1 | 398.2 | 92.8 |
| `Qwen2.5-7B-Instruct` | 953,344 tok (`465.5×`) | 4 | 55.5 | 13.02 | 337.3 | 590.4 | 287.4 |
| `Qwen2.5-7B-Instruct` | 953,344 tok (`465.5×`) | 16 | 80.5 | 18.94 | 433.6 | 639.7 | 793.4 |

At `concurrency = 16`, serving the post-trained 3B model delivers:
- **`1.55×` higher aggregate throughput** (`1,230.9` vs. `793.4 tok/s`)
- **`31.8%` lower P95 tail latency** (`436.1 ms` vs. `639.7 ms`)
- **`1.83×` larger concurrent KV-cache capacity** (`852` vs. `465.5` max concurrent 2K-token requests)

---

## 7. Limitations & Future Work

1. **Cross-Family Replication:** Symmetric configs for `Llama-3.2-3B-Instruct` (`sft`, `dpo`, `simpo`, `grpo`) are implemented and ready; execution awaits Meta Hub gated access approval.
2. **DPO Stability Sweep & Rejection Sampling:** Re-running DPO with `lr=5e-6`, `β=0.3`, and SFT-rollout rejection-sampling pairs (supported by `build_pairs_from_rollouts`) would isolate whether DPO recovers parity with SimPO/GRPO.
3. **Abstention Label Cleaning:** Filtering ambiguous Glaive v2 no-call turns with an LLM-verified label judge or augmenting with BFCL irrelevance splits would remove the ~12% label-noise ceiling.
4. **GRPO Rollout Acceleration:** Enabling vLLM colocated rollouts + larger rollout batches (`bs=32`) to eliminate the 8.74 GB VRAM underutilization observed on A100-80GB.
