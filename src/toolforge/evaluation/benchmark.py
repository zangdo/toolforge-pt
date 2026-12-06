"""Reproducible tool-calling benchmark runner with unbiased Pass@k and trace export."""

from __future__ import annotations

import math
from pathlib import Path

from toolforge.data.schema import ToolCallingSample
from toolforge.evaluation.backends import InferenceBackend
from toolforge.evaluation.schemas import (
    BenchmarkRunReport,
    EvalTraceRecord,
    GenerationResult,
    LatencyProfile,
)
from toolforge.training.formatting import format_prompt_messages
from toolforge.verifier.evaluator import VerificationResult, summarize_results, verify_response


def estimate_pass_at_k(num_samples: int, num_correct: int, k: int) -> float:
    """Unbiased Codex estimator for pass@k: 1 - C(n - c, k) / C(n, k)."""
    if k <= 0 or num_samples < k:
        return 0.0
    if num_samples - num_correct < k:
        return 1.0
    return 1.0 - (math.comb(num_samples - num_correct, k) / math.comb(num_samples, k))


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, math.ceil((pct / 100.0) * len(sorted_vals)) - 1))
    return sorted_vals[idx]


def _detect_peak_vram_gb() -> float | None:
    try:
        import torch

        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / (1024**3), 3)
    except ImportError:
        pass
    return None


def compute_latency_profile(
    generations: list[GenerationResult],
    *,
    concurrency: int = 1,
    quantization: str = "bfloat16",
    wall_time_s: float | None = None,
) -> LatencyProfile:
    """Aggregate TTFT, TPOT, P50/P95/P99 latency, and throughput from generation timings."""
    if not generations:
        return LatencyProfile(concurrency=concurrency, quantization=quantization)

    latencies = sorted(g.total_latency_ms for g in generations)
    ttfts = [g.ttft_ms for g in generations]
    tpots = [g.tpot_ms for g in generations if g.completion_tokens > 1]
    total_tokens = sum(g.completion_tokens for g in generations)

    effective_wall_s = wall_time_s if (wall_time_s and wall_time_s > 0) else sum(latencies) / 1000.0
    throughput = (total_tokens / effective_wall_s) if effective_wall_s > 0 else 0.0

    return LatencyProfile(
        concurrency=concurrency,
        quantization=quantization,
        num_requests=len(generations),
        mean_ttft_ms=round(sum(ttfts) / len(ttfts), 2),
        mean_tpot_ms=round(sum(tpots) / len(tpots), 2) if tpots else 0.0,
        p50_latency_ms=round(_percentile(latencies, 50), 2),
        p95_latency_ms=round(_percentile(latencies, 95), 2),
        p99_latency_ms=round(_percentile(latencies, 99), 2),
        throughput_tok_s=round(throughput, 2),
        peak_vram_gb=_detect_peak_vram_gb(),
    )


def run_benchmark(
    backend: InferenceBackend,
    samples: list[ToolCallingSample],
    *,
    run_id: str,
    model_id: str,
    method: str = "base",
    quantization: str = "bfloat16",
    num_samples_per_prompt: int = 1,
    temperature: float = 0.0,
    max_tokens: int = 384,
    output_dir: Path | None = None,
) -> tuple[BenchmarkRunReport, list[EvalTraceRecord]]:
    """Run deterministic evaluation across samples, compute pass@k, and export traces."""
    traces: list[EvalTraceRecord] = []
    first_attempt_results: list[VerificationResult] = []
    generations: list[GenerationResult] = []
    correct_counts_per_sample: list[int] = []

    for sample in samples:
        messages = format_prompt_messages(sample)
        prompt_preview = sample.user_prompt_text()[:160]
        correct_for_sample = 0

        for attempt in range(num_samples_per_prompt):
            gen = backend.generate(
                messages,
                sample=sample,
                temperature=temperature if num_samples_per_prompt > 1 else 0.0,
                max_tokens=max_tokens,
            )
            generations.append(gen)
            ver = verify_response(gen.text, sample)
            if ver.is_correct:
                correct_for_sample += 1
            if attempt == 0:
                first_attempt_results.append(ver)

            traces.append(
                EvalTraceRecord(
                    run_id=run_id,
                    sample_id=sample.sample_id,
                    attempt_idx=attempt,
                    prompt_preview=prompt_preview,
                    raw_output=gen.text,
                    ttft_ms=gen.ttft_ms,
                    total_latency_ms=gen.total_latency_ms,
                    completion_tokens=gen.completion_tokens,
                    verification=ver,
                )
            )
        correct_counts_per_sample.append(correct_for_sample)

    summary = summarize_results(first_attempt_results, samples)
    pass_at_k: dict[str, float] = {}
    if samples:
        for k in (1, 3, 5):
            if num_samples_per_prompt >= k:
                avg_pk = sum(
                    estimate_pass_at_k(num_samples_per_prompt, c, k)
                    for c in correct_counts_per_sample
                ) / len(samples)
                pass_at_k[f"pass@{k}"] = round(avg_pk, 4)

    latency = compute_latency_profile(generations, concurrency=1, quantization=quantization)
    report = BenchmarkRunReport(
        run_id=run_id,
        model_id=model_id,
        method=method,
        quantization=quantization,
        summary=summary,
        pass_at_k=pass_at_k,
        latency=latency,
    )

    if output_dir is not None:
        run_dir = output_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        with (run_dir / "traces.jsonl").open("w", encoding="utf-8") as f:
            for tr in traces:
                f.write(tr.model_dump_json() + "\n")
        (run_dir / "eval_report.json").write_text(
            report.model_dump_json(indent=2), encoding="utf-8"
        )

    return report, traces
