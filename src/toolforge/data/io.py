"""JSONL serialization utilities for datasets and audit reports."""

from __future__ import annotations

from pathlib import Path

from toolforge.data.schema import AuditReport, ToolCallingSample


def write_jsonl(samples: list[ToolCallingSample], path: Path) -> None:
    """Write samples to a UTF-8 JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for sample in samples:
            f.write(sample.model_dump_json() + "\n")


def read_jsonl(path: Path) -> list[ToolCallingSample]:
    """Read ToolCallingSample records from a JSONL file."""
    samples: list[ToolCallingSample] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(ToolCallingSample.model_validate_json(line))
    return samples


def save_audit_artifacts(
    splits: dict[str, list[ToolCallingSample]],
    report: AuditReport,
    output_dir: Path,
) -> dict[str, Path]:
    """Save cleaned train/val/test splits plus JSON and Markdown audit reports."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for split_name, split_samples in splits.items():
        out_path = output_dir / f"{split_name}.jsonl"
        write_jsonl(split_samples, out_path)
        paths[split_name] = out_path

    report_json = output_dir / "audit_report.json"
    report_json.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    paths["report_json"] = report_json

    report_md = output_dir / "audit_report.md"
    report_md.write_text(report.to_markdown(), encoding="utf-8")
    paths["report_md"] = report_md
    return paths
