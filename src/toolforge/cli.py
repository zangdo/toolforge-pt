"""Unified CLI for ToolForge-PT."""

from pathlib import Path
from typing import Annotated

import typer
import yaml
from rich.console import Console
from rich.table import Table

from toolforge import __version__
from toolforge.data import (
    HygieneConfig,
    build_demo_dataset,
    load_hf_datasets_from_config,
    read_jsonl,
    run_hygiene_pipeline,
    save_audit_artifacts,
)
from toolforge.evaluation import (
    BenchmarkRunReport,
    InferenceBackend,
    MockInferenceBackend,
    OpenAICompatibleBackend,
    VLLMOfflineBackend,
    mark_pareto_frontier,
    profile_concurrency,
    render_comparison_markdown,
    run_benchmark,
)
from toolforge.training import (
    PostTrainConfig,
    generate_hard_negative_pairs,
    run_training,
    write_preference_pairs,
)

app = typer.Typer(
    name="toolforge",
    help="End-to-end LLM Post-Training, Data Hygiene, Eval & Profiling CLI.",
    no_args_is_help=True,
)
console = Console()


def _resolve_backend(
    backend_name: str,
    model_id: str,
    *,
    method: str = "grpo",
    base_url: str = "http://localhost:8000/v1",
    quantization: str = "bfloat16",
    lora_path: str | None = None,
) -> InferenceBackend:
    if backend_name == "mock":
        return MockInferenceBackend(profile=method)
    if backend_name == "openai":
        return OpenAICompatibleBackend(base_url=base_url, model=model_id)
    if backend_name == "vllm":
        return VLLMOfflineBackend(model=model_id, quantization=quantization, lora_path=lora_path)
    raise typer.BadParameter(f"Unknown backend '{backend_name}'. Choose: mock, openai, vllm.")


@app.command()
def version() -> None:
    """Print ToolForge-PT version."""
    console.print(f"toolforge-pt [bold green]{__version__}[/bold green]")


@app.command()
def audit(
    config: Annotated[
        Path,
        typer.Option(
            "--config",
            "-c",
            help="Path to data hygiene & decontamination YAML config.",
        ),
    ] = Path("configs/data/default.yaml"),
    input_jsonl: Annotated[
        Path | None,
        typer.Option(
            "--input",
            "-i",
            help="Optional input JSONL of canonical ToolCallingSample records.",
        ),
    ] = None,
    output_dir: Annotated[
        Path | None,
        typer.Option(
            "--output-dir",
            "-o",
            help="Override output directory for cleaned splits and audit reports.",
        ),
    ] = None,
    demo: Annotated[
        bool,
        typer.Option(
            "--demo",
            help="Run on built-in synthetic demo dataset with planted anomalies.",
        ),
    ] = False,
    from_hf: Annotated[
        bool,
        typer.Option(
            "--from-hf",
            help="Fetch configured datasets from Hugging Face Hub before auditing.",
        ),
    ] = False,
) -> None:
    """Run dataset hygiene audit (dedup, schema/label checks, license & decontamination)."""
    raw_cfg: dict = {}
    if config.exists():
        raw_cfg = yaml.safe_load(config.read_text(encoding="utf-8")) or {}

    hygiene_block = raw_cfg.get("hygiene", {})
    splits_block = raw_cfg.get("splits", {})
    hygiene_cfg = HygieneConfig(
        seed=raw_cfg.get("seed", 42),
        train_ratio=splits_block.get("train_ratio", 0.80),
        val_ratio=splits_block.get("val_ratio", 0.10),
        test_ratio=splits_block.get("test_ratio", 0.10),
        **hygiene_block,
    )

    if input_jsonl is not None:
        samples = read_jsonl(input_jsonl)
    elif from_hf:
        samples = load_hf_datasets_from_config(config)
    elif demo:
        samples = build_demo_dataset()
    else:
        console.print(
            "[red]Specify --input <file.jsonl>, --from-hf, or --demo to run the audit.[/red]"
        )
        raise typer.Exit(code=1)

    splits, report = run_hygiene_pipeline(samples, hygiene_cfg)
    target_dir = output_dir or Path(raw_cfg.get("output_dir", "data/processed"))
    artifact_paths = save_audit_artifacts(splits, report, target_dir)

    table = Table(title="ToolForge-PT Data Hygiene & Decontamination Summary")
    table.add_column("Metric", style="cyan")
    table.add_column("Count", justify="right", style="bold")
    table.add_row("Total raw samples", str(report.total_raw))
    table.add_row("Dropped: license policy", str(report.dropped_license))
    table.add_row("Dropped: schema / label error", str(report.dropped_schema_or_label))
    table.add_row("Dropped: exact duplicate", str(report.dropped_exact_duplicate))
    table.add_row("Dropped: MinHash near-duplicate", str(report.dropped_near_duplicate))
    table.add_row("Dropped: train/test decontamination", str(report.dropped_decontamination))
    table.add_row("Total kept", f"[green]{report.total_kept}[/green]")
    console.print(table)
    console.print(
        f"Saved splits & reports to [bold]{target_dir}[/bold] "
        f"(report: {artifact_paths['report_md'].name})"
    )


@app.command("build-prefs")
def build_prefs(
    train_jsonl: Annotated[
        Path,
        typer.Option("--train", "-t", help="Path to cleaned train.jsonl."),
    ] = Path("data/processed/train.jsonl"),
    output_jsonl: Annotated[
        Path,
        typer.Option("--output", "-o", help="Path to write preference pairs JSONL."),
    ] = Path("data/processed/prefs_train.jsonl"),
    pairs_per_sample: Annotated[
        int,
        typer.Option("--pairs-per-sample", "-k", help="Hard negatives per training sample."),
    ] = 1,
    seed: Annotated[int, typer.Option("--seed")] = 42,
) -> None:
    """Build verifier-checked hard-negative preference pairs for DPO / SimPO / ORPO."""
    samples = read_jsonl(train_jsonl)
    pairs = generate_hard_negative_pairs(samples, pairs_per_sample=pairs_per_sample, seed=seed)
    write_preference_pairs(pairs, output_jsonl)
    console.print(
        f"Generated [bold green]{len(pairs)}[/bold green] verified preference pairs "
        f"-> [bold]{output_jsonl}[/bold]"
    )


@app.command()
def train(
    config: Annotated[
        Path,
        typer.Option("--config", "-c", help="Path to post-training YAML config."),
    ],
    output_dir: Annotated[
        Path | None,
        typer.Option("--output-dir", "-o", help="Override output/checkpoint directory."),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Validate config, data formatting, and reward wiring only."),
    ] = False,
    no_resume: Annotated[
        bool,
        typer.Option("--no-resume", help="Ignore existing checkpoints and train from scratch."),
    ] = False,
) -> None:
    """Launch SFT, DPO, SimPO, ORPO, or GRPO post-training run."""
    cfg = PostTrainConfig.from_yaml(config)
    if output_dir is not None:
        cfg = cfg.model_copy(update={"output_dir": output_dir})

    summary = run_training(cfg, dry_run=dry_run, resume=not no_resume)
    mode_tag = "[yellow]DRY RUN[/yellow]" if summary.dry_run else "[green]COMPLETED[/green]"
    console.print(
        f"{mode_tag} | run=[bold]{summary.run_name}[/bold] "
        f"method=[cyan]{summary.method}[/cyan] "
        f"examples={summary.num_train_examples} "
        f"out={summary.output_dir}"
    )


@app.command("eval")
def evaluate(
    test_jsonl: Annotated[
        Path,
        typer.Option("--test-jsonl", "-t", help="Path to test split JSONL."),
    ] = Path("data/processed/test.jsonl"),
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", "-o", help="Directory to store traces and eval reports."),
    ] = Path("outputs/eval"),
    backend: Annotated[
        str,
        typer.Option("--backend", "-b", help="Inference backend: mock, openai, or vllm."),
    ] = "mock",
    model_id: Annotated[
        str,
        typer.Option("--model", "-m", help="Model ID or path."),
    ] = "Qwen/Qwen2.5-3B-Instruct",
    run_id: Annotated[
        str,
        typer.Option("--run-id", help="Unique run identifier."),
    ] = "qwen2.5-3b-eval",
    method: Annotated[
        str,
        typer.Option("--method", help="Post-training method tag (base/sft/dpo/simpo/grpo)."),
    ] = "grpo",
    quantization: Annotated[
        str,
        typer.Option("--quantization", "-q", help="Precision: bfloat16, fp8, or awq."),
    ] = "bfloat16",
    base_url: Annotated[
        str,
        typer.Option("--base-url", help="OpenAI-compatible server URL (for --backend openai)."),
    ] = "http://localhost:8000/v1",
    lora_path: Annotated[
        str | None,
        typer.Option("--lora-path", help="Optional LoRA adapter path (for --backend vllm)."),
    ] = None,
    num_samples: Annotated[
        int,
        typer.Option("--num-samples", "-n", help="Completions per prompt (set >1 for Pass@k)."),
    ] = 1,
    demo_matrix: Annotated[
        bool,
        typer.Option("--demo-matrix", help="Run full mock comparison (base/sft/dpo/simpo/grpo)."),
    ] = False,
) -> None:
    """Run reproducible tool-calling benchmark, Pass@k, and Pareto comparison."""
    samples = read_jsonl(test_jsonl)
    reports: list[BenchmarkRunReport] = []

    if demo_matrix:
        for idx, m in enumerate(("base", "sft", "dpo", "simpo", "grpo")):
            mock_be = MockInferenceBackend(profile=m, seed=42 + idx)
            rep, _ = run_benchmark(
                mock_be,
                samples,
                run_id=f"qwen2.5-3b-{m}",
                model_id=model_id,
                method=m,
                quantization=quantization,
                num_samples_per_prompt=num_samples,
                output_dir=output_dir,
            )
            reports.append(rep)
    else:
        be = _resolve_backend(
            backend,
            model_id,
            method=method,
            base_url=base_url,
            quantization=quantization,
            lora_path=lora_path,
        )
        rep, _ = run_benchmark(
            be,
            samples,
            run_id=run_id,
            model_id=model_id,
            method=method,
            quantization=quantization,
            num_samples_per_prompt=num_samples,
            output_dir=output_dir,
        )
        reports.append(rep)

    ranked = mark_pareto_frontier(reports)
    comp_md = render_comparison_markdown(ranked)
    output_dir.mkdir(parents=True, exist_ok=True)
    comp_path = output_dir / "comparison_report.md"
    comp_path.write_text(comp_md, encoding="utf-8")

    table = Table(title="ToolForge-PT Benchmark & Pareto Summary")
    table.add_column("Run ID", style="cyan")
    table.add_column("Method")
    table.add_column("Acc", justify="right")
    table.add_column("Abstain F1", justify="right")
    table.add_column("P50 (ms)", justify="right")
    table.add_column("Tok/s", justify="right")
    table.add_column("Pareto", justify="center")
    for r in ranked:
        table.add_row(
            r.run_id,
            r.method,
            f"{r.summary.overall_accuracy * 100:.1f}%",
            f"{r.summary.abstention_f1 * 100:.1f}%",
            f"{r.latency.p50_latency_ms:.1f}",
            f"{r.latency.throughput_tok_s:.1f}",
            "[green]YES[/green]" if r.is_pareto_optimal else "-",
        )
    console.print(table)
    console.print(f"Saved comparison report -> [bold]{comp_path}[/bold]")


@app.command()
def profile(
    test_jsonl: Annotated[
        Path,
        typer.Option("--test-jsonl", "-t", help="Path to prompt JSONL for profiling."),
    ] = Path("data/processed/test.jsonl"),
    backend: Annotated[
        str,
        typer.Option("--backend", "-b", help="Inference backend: mock, openai, or vllm."),
    ] = "mock",
    model_id: Annotated[
        str,
        typer.Option("--model", "-m", help="Model ID or path."),
    ] = "Qwen/Qwen2.5-3B-Instruct",
    quantization: Annotated[
        str,
        typer.Option("--quantization", "-q", help="Precision: bfloat16, fp8, or awq."),
    ] = "bfloat16",
    concurrency: Annotated[
        str,
        typer.Option("--concurrency", help="Comma-separated concurrency levels, e.g. 1,4,16."),
    ] = "1,4",
    base_url: Annotated[
        str,
        typer.Option("--base-url", help="OpenAI-compatible server URL."),
    ] = "http://localhost:8000/v1",
) -> None:
    """Profile latency (TTFT, TPOT, P50/P95) and throughput across concurrency levels."""
    samples = read_jsonl(test_jsonl)
    levels = [int(x.strip()) for x in concurrency.split(",") if x.strip()]
    be = _resolve_backend(backend, model_id, base_url=base_url, quantization=quantization)
    profiles = profile_concurrency(
        be,
        samples,
        concurrency_levels=levels,
        quantization=quantization,
    )

    table = Table(title=f"GPU Serving Profile ({model_id} | {quantization})")
    table.add_column("Concurrency", justify="right", style="cyan")
    table.add_column("TTFT (ms)", justify="right")
    table.add_column("TPOT (ms)", justify="right")
    table.add_column("P50 (ms)", justify="right")
    table.add_column("P95 (ms)", justify="right")
    table.add_column("Throughput (tok/s)", justify="right", style="green")
    for p in profiles:
        table.add_row(
            str(p.concurrency),
            f"{p.mean_ttft_ms:.1f}",
            f"{p.mean_tpot_ms:.2f}",
            f"{p.p50_latency_ms:.1f}",
            f"{p.p95_latency_ms:.1f}",
            f"{p.throughput_tok_s:.1f}",
        )
    console.print(table)


@app.command()
def serve(
    host: Annotated[str, typer.Option("--host", help="Bind host.")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", "-p", help="Bind port.")] = 8080,
    db_path: Annotated[
        Path,
        typer.Option("--db-path", help="SQLite database path."),
    ] = Path("outputs/toolforge.db"),
    eval_dir: Annotated[
        Path,
        typer.Option("--eval-dir", help="Eval outputs directory to ingest on startup."),
    ] = Path("outputs/eval"),
) -> None:
    """Launch the FastAPI Run-Comparison & Pareto Web Dashboard."""
    import uvicorn

    from toolforge.backend.app import create_app

    api = create_app(db_path=db_path, eval_dir=eval_dir)
    console.print(
        f"Serving ToolForge-PT Dashboard at [bold green]http://{host}:{port}[/bold green]"
    )
    uvicorn.run(api, host=host, port=port)


if __name__ == "__main__":
    app()
