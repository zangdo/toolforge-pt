"""Unit tests for data hygiene, MinHash deduplication, license audit, and decontamination."""

from pathlib import Path

from typer.testing import CliRunner

from toolforge.cli import app
from toolforge.data import (
    DataProvenance,
    HygieneConfig,
    Message,
    ToolCall,
    ToolCallingSample,
    build_demo_dataset,
    read_jsonl,
    run_hygiene_pipeline,
)
from toolforge.data.synthetic import DEMO_TOOLS

runner = CliRunner()


def test_demo_dataset_catches_all_planted_anomalies() -> None:
    samples = build_demo_dataset()
    splits, report = run_hygiene_pipeline(samples, HygieneConfig(seed=42))

    assert report.total_raw == len(samples)
    assert report.dropped_license == 1
    assert report.dropped_schema_or_label == 1
    assert report.dropped_exact_duplicate == 1
    assert report.dropped_near_duplicate == 1
    assert report.total_kept == len(samples) - 4
    assert sum(len(v) for v in splits.values()) == report.total_kept
    assert "## Split Distribution" in report.to_markdown()


def test_decontamination_removes_train_test_ngram_overlap() -> None:
    prov = DataProvenance(source="unit_test", license="mit")
    shared_clause = "check stock inventory level for gpu sku 4090 at warehouse seven"

    train_leaked = ToolCallingSample(
        sample_id="train_leaked",
        messages=[Message(role="user", content=f"Please {shared_clause} right now")],
        tools=DEMO_TOOLS,
        expected_calls=[
            ToolCall(name="query_inventory", arguments={"sku": "4090", "warehouse_id": 7})
        ],
        provenance=prov,
        split="train",
    )
    train_clean = ToolCallingSample(
        sample_id="train_clean",
        messages=[Message(role="user", content="What is the weather in Da Nang in celsius?")],
        tools=DEMO_TOOLS,
        expected_calls=[
            ToolCall(name="get_weather", arguments={"city": "Da Nang", "unit": "celsius"})
        ],
        provenance=prov,
        split="train",
    )
    test_sample = ToolCallingSample(
        sample_id="test_001",
        messages=[Message(role="user", content=f"Urgent request: {shared_clause} immediately")],
        tools=DEMO_TOOLS,
        expected_calls=[
            ToolCall(name="query_inventory", arguments={"sku": "4090", "warehouse_id": 7})
        ],
        provenance=prov,
        split="test",
    )

    cfg = HygieneConfig(
        near_dedup_jaccard_threshold=0.99,  # isolate decontamination check
        decontamination_ngram_size=6,
    )
    splits, report = run_hygiene_pipeline([train_leaked, train_clean, test_sample], cfg)

    assert report.dropped_decontamination == 1
    assert [s.sample_id for s in splits["train"]] == ["train_clean"]
    assert [s.sample_id for s in splits["test"]] == ["test_001"]


def test_cli_audit_demo_writes_artifacts(tmp_path: Path) -> None:
    result = runner.invoke(
        app,
        ["audit", "--demo", "--output-dir", str(tmp_path)],
    )
    assert result.exit_code == 0
    assert (tmp_path / "train.jsonl").exists()
    assert (tmp_path / "val.jsonl").exists()
    assert (tmp_path / "test.jsonl").exists()
    assert (tmp_path / "audit_report.json").exists()
    assert (tmp_path / "audit_report.md").exists()

    train_records = read_jsonl(tmp_path / "train.jsonl")
    assert len(train_records) > 0
