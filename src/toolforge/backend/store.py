"""Relational SQLite store for benchmark runs, traces, and side-by-side run comparisons."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from toolforge.evaluation.profiler import mark_pareto_frontier
from toolforge.evaluation.schemas import BenchmarkRunReport, EvalTraceRecord


class ExperimentStore:
    """SQLite-backed store for eval runs and per-sample traces."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS eval_runs (
                    run_id TEXT PRIMARY KEY,
                    model_id TEXT NOT NULL,
                    method TEXT NOT NULL,
                    quantization TEXT NOT NULL,
                    timestamp_utc TEXT NOT NULL,
                    overall_accuracy REAL NOT NULL,
                    format_compliance REAL NOT NULL,
                    schema_validity REAL NOT NULL,
                    ast_exact_match REAL NOT NULL,
                    abstention_f1 REAL NOT NULL,
                    p50_latency_ms REAL NOT NULL,
                    throughput_tok_s REAL NOT NULL,
                    peak_vram_gb REAL,
                    report_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS eval_traces (
                    run_id TEXT NOT NULL,
                    sample_id TEXT NOT NULL,
                    attempt_idx INTEGER NOT NULL,
                    is_correct INTEGER NOT NULL,
                    error_categories_json TEXT NOT NULL,
                    ttft_ms REAL NOT NULL,
                    total_latency_ms REAL NOT NULL,
                    trace_json TEXT NOT NULL,
                    PRIMARY KEY (run_id, sample_id, attempt_idx),
                    FOREIGN KEY (run_id) REFERENCES eval_runs(run_id) ON DELETE CASCADE
                );
                """
            )

    def upsert_run(
        self,
        report: BenchmarkRunReport,
        traces: list[EvalTraceRecord] | None = None,
    ) -> None:
        """Insert or update a benchmark run report and its per-sample traces."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO eval_runs (
                    run_id, model_id, method, quantization, timestamp_utc,
                    overall_accuracy, format_compliance, schema_validity,
                    ast_exact_match, abstention_f1, p50_latency_ms,
                    throughput_tok_s, peak_vram_gb, report_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    model_id=excluded.model_id,
                    method=excluded.method,
                    quantization=excluded.quantization,
                    timestamp_utc=excluded.timestamp_utc,
                    overall_accuracy=excluded.overall_accuracy,
                    format_compliance=excluded.format_compliance,
                    schema_validity=excluded.schema_validity,
                    ast_exact_match=excluded.ast_exact_match,
                    abstention_f1=excluded.abstention_f1,
                    p50_latency_ms=excluded.p50_latency_ms,
                    throughput_tok_s=excluded.throughput_tok_s,
                    peak_vram_gb=excluded.peak_vram_gb,
                    report_json=excluded.report_json
                """,
                (
                    report.run_id,
                    report.model_id,
                    report.method,
                    report.quantization,
                    report.timestamp_utc,
                    report.summary.overall_accuracy,
                    report.summary.format_compliance,
                    report.summary.schema_validity,
                    report.summary.ast_exact_match,
                    report.summary.abstention_f1,
                    report.latency.p50_latency_ms,
                    report.latency.throughput_tok_s,
                    report.latency.peak_vram_gb,
                    report.model_dump_json(),
                ),
            )

            if traces:
                conn.executemany(
                    """
                    INSERT INTO eval_traces (
                        run_id, sample_id, attempt_idx, is_correct,
                        error_categories_json, ttft_ms, total_latency_ms, trace_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(run_id, sample_id, attempt_idx) DO UPDATE SET
                        is_correct=excluded.is_correct,
                        error_categories_json=excluded.error_categories_json,
                        ttft_ms=excluded.ttft_ms,
                        total_latency_ms=excluded.total_latency_ms,
                        trace_json=excluded.trace_json
                    """,
                    [
                        (
                            t.run_id,
                            t.sample_id,
                            t.attempt_idx,
                            1 if t.verification.is_correct else 0,
                            json.dumps([c.value for c in t.verification.error_categories]),
                            t.ttft_ms,
                            t.total_latency_ms,
                            t.model_dump_json(),
                        )
                        for t in traces
                    ],
                )

    def ingest_eval_dir(self, eval_dir: Path) -> int:
        """Scan outputs/eval/*/eval_report.json and ingest all runs & traces."""
        if not eval_dir.exists():
            return 0
        count = 0
        for report_file in sorted(eval_dir.glob("*/eval_report.json")):
            report = BenchmarkRunReport.model_validate_json(report_file.read_text(encoding="utf-8"))
            traces_file = report_file.parent / "traces.jsonl"
            traces: list[EvalTraceRecord] = []
            if traces_file.exists():
                for line in traces_file.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        traces.append(EvalTraceRecord.model_validate_json(line))
            self.upsert_run(report, traces)
            count += 1
        return count

    def list_runs(self) -> list[BenchmarkRunReport]:
        """Return all stored runs with Pareto frontier flags computed."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT report_json FROM eval_runs "
                "ORDER BY overall_accuracy DESC, p50_latency_ms ASC"
            ).fetchall()
        reports = [BenchmarkRunReport.model_validate_json(r["report_json"]) for r in rows]
        return mark_pareto_frontier(reports)

    def get_traces(
        self,
        run_id: str,
        *,
        only_failures: bool = False,
        error_category: str | None = None,
    ) -> list[EvalTraceRecord]:
        """Fetch traces for a specific run with optional failure/error filtering."""
        query = "SELECT trace_json, error_categories_json FROM eval_traces WHERE run_id = ?"
        params: list[Any] = [run_id]
        if only_failures:
            query += " AND is_correct = 0"
        query += " ORDER BY sample_id ASC, attempt_idx ASC"

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()

        traces: list[EvalTraceRecord] = []
        for row in rows:
            if error_category:
                cats = json.loads(row["error_categories_json"])
                if error_category not in cats:
                    continue
            traces.append(EvalTraceRecord.model_validate_json(row["trace_json"]))
        return traces

    def compare_runs(self, run_a: str, run_b: str) -> dict[str, Any]:
        """Compute per-sample diff (improved, regressed, both_failed, both_passed)."""
        traces_a = {t.sample_id: t for t in self.get_traces(run_a) if t.attempt_idx == 0}
        traces_b = {t.sample_id: t for t in self.get_traces(run_b) if t.attempt_idx == 0}
        shared_ids = sorted(set(traces_a.keys()) & set(traces_b.keys()))

        counts = {"improved": 0, "regressed": 0, "both_passed": 0, "both_failed": 0}
        diffs: list[dict[str, Any]] = []

        for sid in shared_ids:
            ta, tb = traces_a[sid], traces_b[sid]
            ok_a, ok_b = ta.verification.is_correct, tb.verification.is_correct
            if not ok_a and ok_b:
                status = "improved"
            elif ok_a and not ok_b:
                status = "regressed"
            elif ok_a and ok_b:
                status = "both_passed"
            else:
                status = "both_failed"
            counts[status] += 1

            diffs.append(
                {
                    "sample_id": sid,
                    "status": status,
                    "prompt_preview": ta.prompt_preview,
                    "run_a": {
                        "is_correct": ok_a,
                        "errors": [c.value for c in ta.verification.error_categories],
                        "raw_output": ta.raw_output,
                        "latency_ms": ta.total_latency_ms,
                    },
                    "run_b": {
                        "is_correct": ok_b,
                        "errors": [c.value for c in tb.verification.error_categories],
                        "raw_output": tb.raw_output,
                        "latency_ms": tb.total_latency_ms,
                    },
                }
            )

        return {
            "run_a": run_a,
            "run_b": run_b,
            "shared_samples": len(shared_ids),
            "summary": counts,
            "diffs": diffs,
        }
