"""Concurrency GPU profiler (BF16 / FP8 / AWQ) and Pareto frontier run comparison."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

from toolforge.data.schema import ToolCallingSample
from toolforge.evaluation.backends import InferenceBackend
from toolforge.evaluation.benchmark import compute_latency_profile
from toolforge.evaluation.schemas import BenchmarkRunReport, GenerationResult, LatencyProfile
from toolforge.training.formatting import format_prompt_messages


def profile_concurrency(
    backend: InferenceBackend,
    samples: list[ToolCallingSample],
    *,
    concurrency_levels: list[int] | None = None,
    warmup_requests: int = 2,
    max_requests: int = 32,
    quantization: str = "bfloat16",
    max_tokens: int = 256,
) -> list[LatencyProfile]:
    """Benchmark TTFT, TPOT, P50/P95 latency, and throughput across concurrency levels."""
    levels = concurrency_levels or [1, 4, 16]
    if not samples:
        return []

    subset = samples[:max_requests]
    prompts = [(format_prompt_messages(s), s) for s in subset]

    # Warmup pass (excluded from latency stats)
    for msgs, sample in prompts[: min(warmup_requests, len(prompts))]:
        backend.generate(msgs, sample=sample, temperature=0.0, max_tokens=max_tokens)

    profiles: list[LatencyProfile] = []
    for conc in levels:
        t0 = time.perf_counter()
        results: list[GenerationResult] = []

        # Use native batched inference for offline vLLM (avoids V1 engine thread deadlocks)
        probe_batch = backend.generate_batch(
            [prompts[0][0]], samples=[prompts[0][1]], temperature=0.0, max_tokens=max_tokens
        )
        if probe_batch is not None:
            t0 = time.perf_counter()
            for i in range(0, len(prompts), conc):
                chunk = prompts[i : i + conc]
                batch_res = backend.generate_batch(
                    [m for m, _ in chunk],
                    samples=[s for _, s in chunk],
                    temperature=0.0,
                    max_tokens=max_tokens,
                )
                if batch_res:
                    results.extend(batch_res)
        else:

            def _invoke(
                item: tuple[list[dict[str, str]], ToolCallingSample],
            ) -> GenerationResult:
                msgs, sample = item
                return backend.generate(msgs, sample=sample, temperature=0.0, max_tokens=max_tokens)

            with ThreadPoolExecutor(max_workers=conc) as pool:
                results = list(pool.map(_invoke, prompts))

        wall_s = time.perf_counter() - t0
        profiles.append(
            compute_latency_profile(
                results,
                concurrency=conc,
                quantization=quantization,
                wall_time_s=wall_s,
            )
        )
    return profiles


def mark_pareto_frontier(reports: list[BenchmarkRunReport]) -> list[BenchmarkRunReport]:
    """Flag runs that are Pareto-optimal on (overall_accuracy ↑, p50_latency_ms ↓)."""
    marked: list[BenchmarkRunReport] = []
    for i, r in enumerate(reports):
        dominated = False
        for j, other in enumerate(reports):
            if i == j:
                continue
            better_or_eq_acc = other.summary.overall_accuracy >= r.summary.overall_accuracy
            better_or_eq_lat = other.latency.p50_latency_ms <= r.latency.p50_latency_ms
            strictly_better = (
                other.summary.overall_accuracy > r.summary.overall_accuracy
                or other.latency.p50_latency_ms < r.latency.p50_latency_ms
            )
            if better_or_eq_acc and better_or_eq_lat and strictly_better:
                dominated = True
                break
        marked.append(r.model_copy(update={"is_pareto_optimal": not dominated}))
    return marked


def render_comparison_markdown(reports: list[BenchmarkRunReport]) -> str:
    """Generate a Markdown comparison table across models, methods, and quantizations."""
    ranked = mark_pareto_frontier(reports)
    ranked.sort(key=lambda r: r.summary.overall_accuracy, reverse=True)

    lines = [
        "# ToolForge-PT Benchmark & Pareto Comparison Report",
        "",
        "| Run ID | Method | Quant | Accuracy | Format | Schema | Abstain F1 | "
        "P50 (ms) | Tok/s | Pareto |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for r in ranked:
        s = r.summary
        lat = r.latency
        pareto_mark = "YES" if r.is_pareto_optimal else ""
        lines.append(
            f"| `{r.run_id}` | `{r.method}` | `{r.quantization}` | "
            f"{s.overall_accuracy * 100:.1f}% | {s.format_compliance * 100:.1f}% | "
            f"{s.schema_validity * 100:.1f}% | {s.abstention_f1 * 100:.1f}% | "
            f"{lat.p50_latency_ms:.1f} | {lat.throughput_tok_s:.1f} | {pareto_mark} |"
        )
    return "\n".join(lines) + "\n"
