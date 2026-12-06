"""Parsers for extracting structured tool calls and abstention signals from LLM outputs."""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, Field

from toolforge.data.schema import ToolCall

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL | re.IGNORECASE)
_ABSTAIN_RE = re.compile(r"<abstain>(.*?)</abstain>", re.DOTALL | re.IGNORECASE)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


class ParsedResponse(BaseModel):
    """Structured extraction from a raw LLM completion."""

    reasoning: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    abstained: bool = False
    abstention_message: str | None = None
    used_canonical_tags: bool = False
    parse_error: str | None = None


def _coerce_tool_calls(obj: Any) -> list[ToolCall] | None:
    """Convert a decoded JSON dict or list of dicts into validated ToolCall objects."""
    items = obj if isinstance(obj, list) else [obj]
    calls: list[ToolCall] = []
    for item in items:
        if not isinstance(item, dict):
            return None
        name = item.get("name")
        arguments = item.get("arguments", {})
        if not isinstance(name, str) or not name.strip():
            return None
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                return None
        if not isinstance(arguments, dict):
            return None
        calls.append(ToolCall(name=name.strip(), arguments=arguments))
    return calls


def parse_model_output(raw_output: str) -> ParsedResponse:
    """Parse tool calls or explicit abstention from raw model text.

    Supported formats:
      1. Canonical tags: `<think>...</think>` + `<tool_call>{...}</tool_call>` (one or more)
         or `<abstain>...</abstain>`.
      2. Fenced JSON code blocks (` ```json ... ``` `).
      3. Raw JSON object or JSON array of tool calls.
    """
    text = raw_output.strip()
    if not text:
        return ParsedResponse(parse_error="Empty model output")

    reasoning_match = _THINK_RE.search(text)
    reasoning = reasoning_match.group(1).strip() if reasoning_match else None
    stripped = _THINK_RE.sub("", text).strip()

    # 1. Explicit <abstain> tag
    abstain_match = _ABSTAIN_RE.search(stripped)
    if abstain_match:
        return ParsedResponse(
            reasoning=reasoning,
            abstained=True,
            abstention_message=abstain_match.group(1).strip(),
            used_canonical_tags=True,
        )

    # 2. Explicit <tool_call> tags
    tag_matches = _TOOL_CALL_RE.findall(stripped)
    if tag_matches:
        all_calls: list[ToolCall] = []
        for block in tag_matches:
            try:
                decoded = json.loads(block.strip())
            except json.JSONDecodeError as exc:
                return ParsedResponse(
                    reasoning=reasoning,
                    used_canonical_tags=True,
                    parse_error=f"Invalid JSON inside <tool_call>: {exc.msg}",
                )
            coerced = _coerce_tool_calls(decoded)
            if coerced is None:
                return ParsedResponse(
                    reasoning=reasoning,
                    used_canonical_tags=True,
                    parse_error="Tool call JSON missing valid 'name' or dict 'arguments'",
                )
            all_calls.extend(coerced)
        return ParsedResponse(
            reasoning=reasoning,
            tool_calls=all_calls,
            used_canonical_tags=True,
        )

    # 3. Fenced JSON block fallback
    fence_matches = _JSON_FENCE_RE.findall(stripped)
    if fence_matches:
        all_calls = []
        for block in fence_matches:
            try:
                decoded = json.loads(block.strip())
            except json.JSONDecodeError as exc:
                return ParsedResponse(
                    reasoning=reasoning,
                    parse_error=f"Invalid JSON inside code fence: {exc.msg}",
                )
            coerced = _coerce_tool_calls(decoded)
            if coerced is None:
                return ParsedResponse(
                    reasoning=reasoning,
                    parse_error="Code fence JSON is not a valid tool call object",
                )
            all_calls.extend(coerced)
        return ParsedResponse(reasoning=reasoning, tool_calls=all_calls)

    # 4. Raw JSON fallback
    if stripped.startswith("{") or stripped.startswith("["):
        try:
            decoded = json.loads(stripped)
        except json.JSONDecodeError as exc:
            return ParsedResponse(
                reasoning=reasoning,
                parse_error=f"Invalid raw JSON: {exc.msg}",
            )
        coerced = _coerce_tool_calls(decoded)
        if coerced is not None:
            return ParsedResponse(reasoning=reasoning, tool_calls=coerced)
        return ParsedResponse(
            reasoning=reasoning,
            parse_error="Raw JSON does not match tool call structure",
        )

    # 5. Plain text with no JSON/tool tags -> treat as implicit abstention/refusal
    return ParsedResponse(
        reasoning=reasoning,
        abstained=True,
        abstention_message=stripped,
        used_canonical_tags=False,
    )
