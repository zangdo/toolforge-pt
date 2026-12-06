"""Canonical prompt & completion formatting for SFT, DPO/SimPO, and GRPO."""

from __future__ import annotations

import json
from typing import Any

from toolforge.data.schema import ToolCallingSample

SYSTEM_PROMPT_TEMPLATE = """You are a precise tool-calling assistant.
You are given a list of available tools as JSON schemas.
Follow these rules strictly:
1. If the user's request can be fulfilled using the available tools and all required arguments
   are provided, respond with one or more <tool_call> blocks:
<tool_call>{{"name": "tool_name", "arguments": {{"arg": "value"}}}}</tool_call>
2. Never invent arguments that are not declared in the tool schema.
3. If no available tool can fulfill the request, or a required argument is missing,
   do NOT guess — respond with:
<abstain>Brief explanation of what is missing or unsupported.</abstain>

Available tools:
{tools_json}"""


def render_system_prompt(sample: ToolCallingSample) -> str:
    """Render the canonical system prompt embedding declared tool schemas."""
    tools_payload = [
        {
            "name": t.name,
            "description": t.description,
            "parameters": t.parameters,
        }
        for t in sample.tools
    ]
    tools_json = json.dumps(tools_payload, indent=2, ensure_ascii=False)
    return SYSTEM_PROMPT_TEMPLATE.format(tools_json=tools_json)


def format_prompt_messages(sample: ToolCallingSample) -> list[dict[str, str]]:
    """Build chat messages (system + user turns) ready for tokenizer.apply_chat_template."""
    messages: list[dict[str, str]] = [{"role": "system", "content": render_system_prompt(sample)}]
    for msg in sample.messages:
        if msg.role != "system":
            messages.append({"role": msg.role, "content": msg.content})
    return messages


def format_target_completion(sample: ToolCallingSample) -> str:
    """Render the canonical ground-truth assistant completion."""
    if sample.should_abstain:
        reason = sample.abstention_reason or "Missing required information or no matching tool."
        return f"<abstain>Cannot execute tool call: {reason}.</abstain>"

    blocks = [
        "<tool_call>"
        + json.dumps(
            {"name": call.name, "arguments": call.arguments},
            ensure_ascii=False,
            sort_keys=True,
        )
        + "</tool_call>"
        for call in sample.expected_calls
    ]
    return "\n".join(blocks)


def to_sft_record(sample: ToolCallingSample) -> dict[str, Any]:
    """Convert a ToolCallingSample into a TRL SFTTrainer conversational record."""
    messages = format_prompt_messages(sample)
    messages.append({"role": "assistant", "content": format_target_completion(sample)})
    return {"sample_id": sample.sample_id, "messages": messages}


def to_grpo_record(sample: ToolCallingSample) -> dict[str, Any]:
    """Convert a ToolCallingSample into a TRL GRPOTrainer prompt record."""
    return {
        "sample_id": sample.sample_id,
        "prompt": format_prompt_messages(sample),
        "sample_json": sample.model_dump_json(),
    }
