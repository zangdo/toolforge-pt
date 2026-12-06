"""Unit tests for Phase 3: benchmark runner, Pass@k, concurrency profiler, and Pareto analysis."""

from pathlib import Path

from typer.testing import CliRunner

from toolforge.cli import app
from toolforge.data import HygieneConfig, build_demo_dataset, run_hygiene_pipeline
from toolforge.evaluation import (
    BenchmarkRunReport,
    LatencyProfile,
    MockInferenceBackend,
    estimate_pass_at_k,
    mark_pareto_frontier,
    profile_concurrency,
    render_comparison_markdown,
    run_benchmark,
)
from toolforge.verifier import EvaluationSummary

runner = CliRunner()


def test_estimate_pass_at_k_exact_math() -> None:
    assert estimate_pass_at_k(4, 4, 1) == 1.0
    assert estimate_pass_at_k(4, 0, 1) == 0.0
    assert estimate_pass_at_k(4, 2, 1) == 0.5
    # 1 - C(2, 2)/C(4, 2) = 1 - 1/6 = 5/6
    assert abs(estimate_pass_at_k(4, 2, 2) - (5.0 / 6.0)) < 1e-9


def test_run_benchmark_and_trace_export(tmp_path: Path) -> None:
    splits, _ = run_hygiene_pipeline(build_demo_dataset(), HygieneConfig(seed=42))
    samples = splits["train"]
    backend = MockInferenceBackend(profile="grpo", seed=7)

    report, traces = run_benchmark(
        backend,
        samples,
        run_id="qwen3b-grpo-test",
        model_id="Qwen/Qwen2.5-3B-Instruct",
        method="grpo",
        quantization="fp8",
        num_samples_per_prompt=3,
        output_dir=tmp_path,
    )

    assert len(traces) == len(samples) * 3
    assert "pass@1" in report.pass_at_k
    assert "pass@3" in report.pass_at_k
    assert report.pass_at_k["pass@3"] >= report.pass_at_k["pass@1"]
    assert (tmp_path / "qwen3b-grpo-test" / "traces.jsonl").exists()
    assert (tmp_path / "qwen3b-grpo-test" / "eval_report.json").exists()


def test_pareto_frontier_marks_non_dominated_runs() -> None:
    def _mk(run_id: str, acc: float, p50: float) -> BenchmarkRunReport:
        return BenchmarkRunReport(
            run_id=run_id,
            model_id="m",
            method="sft",
            summary=EvaluationSummary(
                total=10,
                overall_accuracy=acc,
                format_compliance=1.0,
                schema_validity=acc,
                ast_exact_match=acc,
                abstention_precision=1.0,
                abstention_recall=1.0,
                abstention_f1=1.0,
            ),
            latency=LatencyProfile(p50_latency_ms=p50, throughput_tok_s=100.0),
        )

    fast_low = _mk("fast_low", acc=0.70, p50=50.0)
    dominated = _mk("dominated", acc=0.75, p50=120.0)  # worse acc AND slower than best
    best = _mk("best", acc=0.92, p50=90.0)

    marked = {
        r.run_id: r.is_pareto_optimal for r in mark_pareto_frontier([fast_low, dominated, best])
    }
    assert marked["fast_low"] is True
    assert marked["best"] is True
    assert marked["dominated"] is False

    md = render_comparison_markdown([fast_low, dominated, best])
    assert "Pareto" in md
    assert "`best`" in md


def test_profile_concurrency_and_cli_eval_demo_matrix(tmp_path: Path) -> None:
    splits, _ = run_hygiene_pipeline(build_demo_dataset(), HygieneConfig(seed=42))
    samples = splits["train"]
    be = MockInferenceBackend(profile="sft", seed=1)

    profiles = profile_concurrency(be, samples, concurrency_levels=[1, 2], warmup_requests=1)
    assert [p.concurrency for p in profiles] == [1, 2]
    assert all(p.num_requests == len(samples) for p in profiles)

    # End-to-end CLI eval --demo-matrix & profile
    data_dir = tmp_path / "data"
    eval_dir = tmp_path / "eval"
    assert runner.invoke(app, ["audit", "--demo", "--output-dir", str(data_dir)]).exit_code == 0

    res_eval = runner.invoke(
        app,
        [
            "eval",
            "--test-jsonl",
            str(data_dir / "train.jsonl"),
            "--output-dir",
            str(eval_dir),
            "--demo-matrix",
        ],
    )
    assert res_eval.exit_code == 0
    assert (eval_dir / "comparison_report.md").exists()

    res_prof = runner.invoke(
        app,
        [
            "profile",
            "--test-jsonl",
            str(data_dir / "train.jsonl"),
            "--backend",
            "mock",
            "--concurrency",
            "1,2",
        ],
    )
    assert res_prof.exit_code == 0
