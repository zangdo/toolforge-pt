"""Pydantic schemas for reproducible evaluation runs, traces, and GPU latency profiles."""

from __future__ import annotations

from datetime import UTC, datetime

from pydantic import BaseModel, Field

from toolforge.verifier.evaluator import EvaluationSummary, VerificationResult


class GenerationResult(BaseModel):
    """Single inference response with fine-grained timing telemetry."""

    text: str
    ttft_ms: float = 0.0
    total_latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def tpot_ms(self) -> float:
        """Time per output token (excluding time to first token)."""
        if self.completion_tokens <= 1:
            return 0.0
        decode_ms = max(0.0, self.total_latency_ms - self.ttft_ms)
        return decode_ms / (self.completion_tokens - 1)


class EvalTraceRecord(BaseModel):
    """Per-sample trace persisted to traces.jsonl for run diffing and error analysis."""

    run_id: str
    sample_id: str
    attempt_idx: int = 0
    prompt_preview: str
    raw_output: str
    ttft_ms: float
    total_latency_ms: float
    completion_tokens: int
    verification: VerificationResult


class LatencyProfile(BaseModel):
    """Aggregated latency, throughput, and VRAM profile at a given concurrency."""

    concurrency: int = 1
    quantization: str = "bfloat16"
    num_requests: int = 0
    mean_ttft_ms: float = 0.0
    mean_tpot_ms: float = 0.0
    p50_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    p99_latency_ms: float = 0.0
    throughput_tok_s: float = 0.0
    peak_vram_gb: float | None = None


class BenchmarkRunReport(BaseModel):
    """Complete reproducible report for one (model, post-training method, quantization) run."""

    run_id: str
    model_id: str
    method: str = "base"
    quantization: str = "bfloat16"
    guided_json: bool = False
    timestamp_utc: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    summary: EvaluationSummary
    pass_at_k: dict[str, float] = Field(default_factory=dict)
    latency: LatencyProfile = Field(default_factory=LatencyProfile)
    is_pareto_optimal: bool = False
