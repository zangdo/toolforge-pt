"""Unit & integration tests for Phase 4: SQLite store, run diffing, and FastAPI endpoints."""

from pathlib import Path

from fastapi.testclient import TestClient

from toolforge.backend.app import create_app
from toolforge.backend.store import ExperimentStore
from toolforge.data import HygieneConfig, build_demo_dataset, run_hygiene_pipeline
from toolforge.evaluation import MockInferenceBackend, run_benchmark


def test_store_ingest_and_fastapi_endpoints(tmp_path: Path) -> None:
    splits, _ = run_hygiene_pipeline(build_demo_dataset(), HygieneConfig(seed=42))
    samples = splits["train"]
    eval_dir = tmp_path / "eval"

    # Generate two runs (base vs grpo)
    run_benchmark(
        MockInferenceBackend(profile="base", seed=10),
        samples,
        run_id="qwen3b-base",
        model_id="Qwen/Qwen2.5-3B-Instruct",
        method="base",
        output_dir=eval_dir,
    )
    run_benchmark(
        MockInferenceBackend(profile="grpo", seed=20),
        samples,
        run_id="qwen3b-grpo",
        model_id="Qwen/Qwen2.5-3B-Instruct",
        method="grpo",
        output_dir=eval_dir,
    )

    db_path = tmp_path / "toolforge.db"
    store = ExperimentStore(db_path)
    assert store.ingest_eval_dir(eval_dir) == 2

    app = create_app(db_path=db_path, eval_dir=eval_dir)
    client = TestClient(app)

    assert client.get("/api/health").json() == {"status": "ok"}
    assert "ToolForge-PT" in client.get("/").text

    runs = client.get("/api/runs").json()
    assert len(runs) == 2
    assert any(r["is_pareto_optimal"] for r in runs)

    traces = client.get("/api/runs/qwen3b-base/traces").json()
    assert len(traces) == len(samples)

    diff = client.get("/api/compare?run_a=qwen3b-base&run_b=qwen3b-grpo").json()
    assert diff["shared_samples"] == len(samples)
    assert sum(diff["summary"].values()) == len(samples)
