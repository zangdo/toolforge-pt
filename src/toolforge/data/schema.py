"""Unified Pydantic schemas for tool-calling samples and data hygiene reports."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ToolDefinition(BaseModel):
    """OpenAI-style function/tool schema definition."""

    name: str = Field(..., min_length=1)
    description: str = ""
    parameters: dict[str, Any] = Field(
        default_factory=lambda: {"type": "object", "properties": {}, "required": []}
    )


class ToolCall(BaseModel):
    """A single structured tool invocation."""

    name: str = Field(..., min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)


class Message(BaseModel):
    """A conversation message in a tool-calling episode."""

    role: Literal["system", "user", "assistant", "tool"]
    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)


class DataProvenance(BaseModel):
    """Dataset source and licensing provenance for auditability."""

    source: str
    license: str
    source_id: str | None = None


class ToolCallingSample(BaseModel):
    """Canonical representation of a single tool-calling or abstention example."""

    sample_id: str
    messages: list[Message] = Field(..., min_length=1)
    tools: list[ToolDefinition] = Field(default_factory=list)
    expected_calls: list[ToolCall] = Field(default_factory=list)
    should_abstain: bool = False
    abstention_reason: str | None = None
    provenance: DataProvenance
    split: Literal["train", "val", "test"] | None = None

    def user_prompt_text(self) -> str:
        """Return concatenated user message text for dedup & decontamination."""
        return "\n".join(m.content.strip() for m in self.messages if m.role == "user").strip()


class RejectionRecord(BaseModel):
    """Audit record explaining why a sample was dropped during data hygiene."""

    sample_id: str
    reason: str
    detail: str = ""


class AuditReport(BaseModel):
    """Structured summary produced by the data hygiene & decontamination pipeline."""

    total_raw: int
    total_kept: int
    dropped_license: int = 0
    dropped_schema_or_label: int = 0
    dropped_exact_duplicate: int = 0
    dropped_near_duplicate: int = 0
    dropped_decontamination: int = 0
    split_counts: dict[str, int] = Field(default_factory=dict)
    abstention_counts: dict[str, int] = Field(default_factory=dict)
    license_breakdown: dict[str, int] = Field(default_factory=dict)
    rejections_sample: list[RejectionRecord] = Field(default_factory=list)

    def to_markdown(self) -> str:
        """Render a clean Markdown report suitable for README / technical reports."""
        lines = [
            "# Data Hygiene & Decontamination Audit Report",
            "",
            "| Metric | Count |",
            "|---|---:|",
            f"| Total raw samples | {self.total_raw} |",
            f"| Dropped: license policy | {self.dropped_license} |",
            f"| Dropped: schema / labeling error | {self.dropped_schema_or_label} |",
            f"| Dropped: exact duplicate | {self.dropped_exact_duplicate} |",
            f"| Dropped: MinHash near-duplicate | {self.dropped_near_duplicate} |",
            f"| Dropped: train/test decontamination | {self.dropped_decontamination} |",
            f"| **Total kept** | **{self.total_kept}** |",
            "",
            "## Split Distribution",
            "",
            "| Split | Samples | Abstention Samples |",
            "|---|---:|---:|",
        ]
        for split in ("train", "val", "test"):
            count = self.split_counts.get(split, 0)
            abstain = self.abstention_counts.get(split, 0)
            lines.append(f"| `{split}` | {count} | {abstain} |")

        if self.license_breakdown:
            lines.extend(
                ["", "## License Breakdown (Kept)", "", "| License | Samples |", "|---|---:|"]
            )
            for lic, cnt in sorted(self.license_breakdown.items()):
                lines.append(f"| `{lic}` | {cnt} |")

        return "\n".join(lines) + "\n"
