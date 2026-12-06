"""FastAPI backend serving experiment analytics, run diffs, and the web dashboard."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse

from toolforge.backend.store import ExperimentStore

STATIC_DIR = Path(__file__).parent / "static"


def create_app(
    db_path: Path = Path("outputs/toolforge.db"),
    eval_dir: Path = Path("outputs/eval"),
) -> FastAPI:
    """Create and configure the ToolForge-PT FastAPI application."""
    store = ExperimentStore(db_path)
    if eval_dir.exists():
        store.ingest_eval_dir(eval_dir)

    app = FastAPI(
        title="ToolForge-PT Run Comparison & Profiling API",
        version="0.1.0",
    )

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        html_path = STATIC_DIR / "index.html"
        if not html_path.exists():
            return HTMLResponse("<h1>ToolForge-PT API</h1>")
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/api/ingest")
    def ingest(directory: str | None = None) -> dict[str, Any]:
        target = Path(directory) if directory else eval_dir
        ingested = store.ingest_eval_dir(target)
        return {"ingested_runs": ingested, "directory": str(target)}

    @app.get("/api/runs")
    def list_runs() -> list[dict[str, Any]]:
        return [r.model_dump() for r in store.list_runs()]

    @app.get("/api/runs/{run_id}/traces")
    def get_run_traces(
        run_id: str,
        only_failures: bool = Query(default=False),
        error_category: str | None = Query(default=None),
    ) -> list[dict[str, Any]]:
        traces = store.get_traces(
            run_id, only_failures=only_failures, error_category=error_category
        )
        return [t.model_dump() for t in traces]

    @app.get("/api/compare")
    def compare_runs(
        run_a: str = Query(..., description="Baseline run_id"),
        run_b: str = Query(..., description="Candidate run_id"),
    ) -> dict[str, Any]:
        result = store.compare_runs(run_a, run_b)
        if result["shared_samples"] == 0:
            raise HTTPException(
                status_code=404,
                detail=f"No overlapping traces found between '{run_a}' and '{run_b}'",
            )
        return result

    return app
