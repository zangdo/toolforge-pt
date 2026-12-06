"""Reproducible benchmark harness and vLLM GPU latency/VRAM profiler."""

from toolforge.evaluation.backends import (
    InferenceBackend,
    MockInferenceBackend,
    OpenAICompatibleBackend,
    VLLMOfflineBackend,
)
from toolforge.evaluation.benchmark import (
    compute_latency_profile,
    estimate_pass_at_k,
    run_benchmark,
)
from toolforge.evaluation.profiler import (
    mark_pareto_frontier,
    profile_concurrency,
    render_comparison_markdown,
)
from toolforge.evaluation.schemas import (
    BenchmarkRunReport,
    EvalTraceRecord,
    GenerationResult,
    LatencyProfile,
)

__all__ = [
    "BenchmarkRunReport",
    "EvalTraceRecord",
    "GenerationResult",
    "InferenceBackend",
    "LatencyProfile",
    "MockInferenceBackend",
    "OpenAICompatibleBackend",
    "VLLMOfflineBackend",
    "compute_latency_profile",
    "estimate_pass_at_k",
    "mark_pareto_frontier",
    "profile_concurrency",
    "render_comparison_markdown",
    "run_benchmark",
]
