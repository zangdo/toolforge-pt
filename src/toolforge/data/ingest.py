"""Hugging Face dataset adapters (xLAM, Glaive) and verifiable abstention augmentation."""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any

import yaml

from toolforge.data.schema import (
    DataProvenance,
    Message,
    ToolCall,
    ToolCallingSample,
    ToolDefinition,
)

_TYPE_ALIASES: dict[str, str] = {
    "str": "string",
    "string": "string",
    "int": "integer",
    "integer": "integer",
    "float": "number",
    "double": "number",
    "number": "number",
    "bool": "boolean",
    "boolean": "boolean",
    "list": "array",
    "array": "array",
    "dict": "object",
    "object": "object",
}

_GLAIVE_FUNC_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


def normalize_parameter_schema(raw_params: Any) -> dict[str, Any]:
    """Normalize tool parameter specs (OpenAI JSON Schema or xLAM flat dict) to Draft-7."""
    if not isinstance(raw_params, dict):
        return {"type": "object", "properties": {}, "required": []}

    # Already OpenAI-style JSON Schema
    if raw_params.get("type") == "object" and isinstance(raw_params.get("properties"), dict):
        props: dict[str, Any] = {}
        for k, v in raw_params["properties"].items():
            if isinstance(v, dict):
                prop = dict(v)
                raw_type = str(prop.get("type", "string")).lower().split(",")[0].strip()
                prop["type"] = _TYPE_ALIASES.get(raw_type, "string")
                props[k] = prop
            else:
                props[k] = {"type": "string"}
        required = [r for r in raw_params.get("required", []) if r in props]
        return {"type": "object", "properties": props, "required": required}

    # xLAM flat format: {"param_name": {"type": "str, optional", "description": "..."}}
    props = {}
    required = []
    for k, v in raw_params.items():
        if not isinstance(v, dict):
            props[k] = {"type": "string"}
            continue
        type_str = str(v.get("type", "string")).lower()
        is_optional = "optional" in type_str or "default" in v
        base_type = re.split(r"[\s,\(\[]+", type_str)[0].strip()
        prop_schema: dict[str, Any] = {"type": _TYPE_ALIASES.get(base_type, "string")}
        if isinstance(v.get("description"), str):
            prop_schema["description"] = v["description"]
        props[k] = prop_schema
        if not is_optional:
            required.append(k)

    return {"type": "object", "properties": props, "required": required}


def parse_xlam_record(
    record: dict[str, Any],
    idx: int,
    license_name: str = "cc-by-4.0",
) -> ToolCallingSample | None:
    """Convert one Salesforce/xlam-function-calling-60k row into ToolCallingSample."""
    query = str(record.get("query", "")).strip()
    if not query:
        return None

    raw_tools = record.get("tools")
    raw_answers = record.get("answers")
    try:
        tools_list = json.loads(raw_tools) if isinstance(raw_tools, str) else raw_tools
        answers_list = json.loads(raw_answers) if isinstance(raw_answers, str) else raw_answers
    except json.JSONDecodeError:
        return None

    if not isinstance(tools_list, list) or not isinstance(answers_list, list):
        return None

    tools: list[ToolDefinition] = []
    for t in tools_list:
        if not isinstance(t, dict) or not t.get("name"):
            continue
        tools.append(
            ToolDefinition(
                name=str(t["name"]).strip(),
                description=str(t.get("description", "")).strip(),
                parameters=normalize_parameter_schema(t.get("parameters")),
            )
        )

    expected_calls: list[ToolCall] = []
    for a in answers_list:
        if not isinstance(a, dict) or not a.get("name"):
            continue
        args = a.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                return None
        if not isinstance(args, dict):
            return None
        expected_calls.append(ToolCall(name=str(a["name"]).strip(), arguments=args))

    if not tools or not expected_calls:
        return None

    return ToolCallingSample(
        sample_id=f"xlam_{idx:06d}",
        messages=[Message(role="user", content=query)],
        tools=tools,
        expected_calls=expected_calls,
        should_abstain=False,
        provenance=DataProvenance(
            source="xlam_function_calling",
            license=license_name,
            source_id=str(record.get("id", idx)),
        ),
    )


def _extract_json_objects(text: str) -> list[dict[str, Any]]:
    """Extract all top-level JSON objects embedded in free text using JSONDecoder."""
    decoder = json.JSONDecoder()
    objs: list[dict[str, Any]] = []
    idx = 0
    n = len(text)
    while idx < n:
        brace = text.find("{", idx)
        if brace == -1:
            break
        try:
            obj, end = decoder.raw_decode(text, brace)
            if isinstance(obj, dict):
                objs.append(obj)
            idx = end
        except json.JSONDecodeError:
            idx = brace + 1
    return objs


def parse_glaive_record(
    record: dict[str, Any],
    idx: int,
    license_name: str = "apache-2.0",
) -> ToolCallingSample | None:
    """Parse both tool-calling and abstention examples from glaive-function-calling-v2."""
    system_text = str(record.get("system", ""))
    chat_text = str(record.get("chat", ""))
    if not chat_text:
        return None

    user_match = re.search(r"USER:\s*(.*?)(?:\n\s*ASSISTANT:|$)", chat_text, re.DOTALL)
    if not user_match:
        return None
    user_query = user_match.group(1).strip()
    if not user_query:
        return None

    # Parse all declared tool JSON schemas from system prompt
    tools: list[ToolDefinition] = []
    seen_names: set[str] = set()
    for obj in _extract_json_objects(system_text):
        t_name = obj.get("name")
        if isinstance(t_name, str) and t_name.strip() and t_name.strip() not in seen_names:
            seen_names.add(t_name.strip())
            tools.append(
                ToolDefinition(
                    name=t_name.strip(),
                    description=str(obj.get("description", "")).strip(),
                    parameters=normalize_parameter_schema(obj.get("parameters")),
                )
            )

    if not tools:
        return None

    # Extract first assistant turn
    asst_match = re.search(
        r"ASSISTANT:\s*(.*?)(?:\n\s*(?:USER|FUNCTION RESPONSE):|<\|endoftext\|>|$)",
        chat_text,
        re.DOTALL,
    )
    asst_text = asst_match.group(1).strip() if asst_match else ""

    if "<functioncall>" not in asst_text:
        return ToolCallingSample(
            sample_id=f"glaive_abstain_{idx:06d}",
            messages=[Message(role="user", content=user_query)],
            tools=tools,
            expected_calls=[],
            should_abstain=True,
            abstention_reason="no_matching_tool",
            provenance=DataProvenance(
                source="glaive_fc_v2",
                license=license_name,
                source_id=str(idx),
            ),
        )

    fc_part = asst_text.split("<functioncall>", 1)[1].strip()
    # Glaive sometimes wraps arguments in single quotes: '{"city": "Hanoi"}'
    fc_part_fixed = re.sub(r'"arguments":\s*\'(.*?)\'\s*\}', r'"arguments": \1}', fc_part)
    fc_objs = _extract_json_objects(fc_part_fixed) or _extract_json_objects(fc_part)
    if not fc_objs:
        return None

    fc = fc_objs[0]
    call_name = fc.get("name")
    call_args = fc.get("arguments", {})
    if not isinstance(call_name, str) or not call_name.strip():
        return None
    if isinstance(call_args, str):
        try:
            call_args = json.loads(call_args)
        except json.JSONDecodeError:
            return None
    if not isinstance(call_args, dict):
        return None

    return ToolCallingSample(
        sample_id=f"glaive_call_{idx:06d}",
        messages=[Message(role="user", content=user_query)],
        tools=tools,
        expected_calls=[ToolCall(name=call_name.strip(), arguments=call_args)],
        should_abstain=False,
        provenance=DataProvenance(
            source="glaive_fc_v2",
            license=license_name,
            source_id=str(idx),
        ),
    )


def parse_glaive_abstention_record(
    record: dict[str, Any],
    idx: int,
    license_name: str = "apache-2.0",
) -> ToolCallingSample | None:
    """Backward-compatible wrapper returning only abstention rows from Glaive."""
    parsed = parse_glaive_record(record, idx, license_name=license_name)
    if parsed is not None and parsed.should_abstain:
        return parsed
    return None


def synthesize_abstention_samples(
    samples: list[ToolCallingSample],
    ratio: float = 0.15,
    seed: int = 42,
) -> list[ToolCallingSample]:
    """Create verifiable abstention samples by removing the required tool from tool list.

    Ensures a balanced, objectively verifiable abstention set for training and evaluation.
    """
    candidates = [s for s in samples if not s.should_abstain and len(s.tools) >= 2]
    if not candidates or ratio <= 0:
        return []

    rng = random.Random(seed)
    target_n = max(1, int(len(candidates) * ratio))
    chosen = rng.sample(candidates, min(target_n, len(candidates)))

    augmented: list[ToolCallingSample] = []
    for idx, sample in enumerate(chosen):
        used_names = {c.name for c in sample.expected_calls}
        remaining_tools = [t for t in sample.tools if t.name not in used_names]
        if not remaining_tools:
            continue
        augmented.append(
            ToolCallingSample(
                sample_id=f"synth_abstain_{idx:05d}_{sample.sample_id}",
                messages=sample.messages,
                tools=remaining_tools,
                expected_calls=[],
                should_abstain=True,
                abstention_reason="no_matching_tool",
                provenance=DataProvenance(
                    source=f"{sample.provenance.source}_abstention_aug",
                    license=sample.provenance.license,
                    source_id=sample.sample_id,
                ),
            )
        )
    return augmented


def load_hf_datasets_from_config(config_path: Path) -> list[ToolCallingSample]:
    """Load configured Hugging Face datasets (requires `pip install -e '.[data]'`)."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "Hugging Face `datasets` package not installed. Run: uv sync --extra data"
        ) from exc

    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    all_samples: list[ToolCallingSample] = []

    for src in cfg.get("sources", []):
        name = src["name"]
        hf_id = src["hf_id"]
        lic = src.get("license", "unknown")
        max_samples = int(src.get("max_samples", 2000))

        ds = load_dataset(hf_id, split="train", streaming=True)
        collected = 0
        for idx, row in enumerate(ds):
            if collected >= max_samples:
                break
            parsed: ToolCallingSample | None = None
            if "xlam" in name or "xlam" in hf_id.lower():
                parsed = parse_xlam_record(row, idx, license_name=lic)
            elif "glaive" in name or "glaive" in hf_id.lower():
                parsed = parse_glaive_record(row, idx, license_name=lic)

            if parsed is not None:
                all_samples.append(parsed)
                collected += 1

    # Add verifiable synthetic abstentions if abstention rate is low
    abstain_count = sum(1 for s in all_samples if s.should_abstain)
    if all_samples and (abstain_count / len(all_samples)) < 0.10:
        all_samples.extend(
            synthesize_abstention_samples(all_samples, ratio=0.15, seed=int(cfg.get("seed", 42)))
        )

    return all_samples
