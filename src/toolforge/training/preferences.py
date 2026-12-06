"""Verifier-backed hard-negative preference pair builder for DPO, SimPO, and ORPO."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from toolforge.data.schema import ToolCall, ToolCallingSample
from toolforge.training.formatting import format_prompt_messages, format_target_completion
from toolforge.verifier import RewardConfig, compute_grpo_reward, verify_response


class PreferencePair(BaseModel):
    """Canonical preference record compatible with TRL DPO/CPO(SimPO)/ORPO trainers."""

    sample_id: str
    prompt: list[dict[str, str]]
    chosen: list[dict[str, str]]
    rejected: list[dict[str, str]]
    negative_type: str


def _render_calls(calls: list[ToolCall]) -> str:
    return "\n".join(
        "<tool_call>"
        + json.dumps({"name": c.name, "arguments": c.arguments}, ensure_ascii=False, sort_keys=True)
        + "</tool_call>"
        for c in calls
    )


def _corrupt_sample(sample: ToolCallingSample, rng: random.Random) -> tuple[str, str] | None:
    """Create a realistic hard-negative completion aligned with our error taxonomy."""
    if sample.should_abstain:
        # Missed abstention: fabricate a call to one of the declared tools
        if not sample.tools:
            return None
        tool = rng.choice(sample.tools)
        fake_args: dict[str, Any] = {}
        props = tool.parameters.get("properties", {})
        for req in tool.parameters.get("required", []):
            ptype = props.get(req, {}).get("type", "string")
            fake_args[req] = 1 if ptype in {"integer", "number"} else "unknown"
        return _render_calls([ToolCall(name=tool.name, arguments=fake_args)]), "MISSED_ABSTENTION"

    # Non-abstention sample: pick a realistic failure mode
    first = sample.expected_calls[0]
    tool_map = {t.name: t for t in sample.tools}
    tool_def = tool_map.get(first.name)
    candidates: list[tuple[str, str]] = []

    # 1. Hallucinated argument
    hallucinated_args = dict(first.arguments)
    hallucinated_args["extra_context"] = "auto"
    candidates.append(
        (
            _render_calls([ToolCall(name=first.name, arguments=hallucinated_args)]),
            "HALLUCINATED_ARG",
        )
    )

    # 2. Wrong tool (if another declared tool exists)
    other_tools = [t for t in sample.tools if t.name != first.name]
    if other_tools:
        wrong_t = rng.choice(other_tools)
        candidates.append(
            (_render_calls([ToolCall(name=wrong_t.name, arguments=first.arguments)]), "WRONG_TOOL")
        )

    # 3. Missing required argument
    if tool_def is not None:
        required = tool_def.parameters.get("required", [])
        present_req = [r for r in required if r in first.arguments]
        if present_req:
            dropped_args = dict(first.arguments)
            dropped_args.pop(present_req[0], None)
            candidates.append(
                (
                    _render_calls([ToolCall(name=first.name, arguments=dropped_args)]),
                    "MISSING_REQUIRED_ARG",
                )
            )

    # 4. Type mismatch (flip int <-> str)
    for k, v in first.arguments.items():
        if isinstance(v, int) and not isinstance(v, bool):
            bad_args = dict(first.arguments)
            bad_args[k] = str(v)
            candidates.append(
                (_render_calls([ToolCall(name=first.name, arguments=bad_args)]), "TYPE_MISMATCH")
            )
            break

    # 5. False abstention
    candidates.append(
        ("<abstain>I do not have enough information to call a tool.</abstain>", "FALSE_ABSTENTION")
    )

    rng.shuffle(candidates)
    for neg_text, neg_type in candidates:
        res = verify_response(neg_text, sample)
        if not res.is_correct:
            return neg_text, neg_type
    return None


def generate_hard_negative_pairs(
    samples: list[ToolCallingSample],
    pairs_per_sample: int = 1,
    seed: int = 42,
) -> list[PreferencePair]:
    """Generate verifier-checked (prompt, chosen, rejected) pairs from clean samples."""
    rng = random.Random(seed)
    pairs: list[PreferencePair] = []

    for sample in samples:
        chosen_text = format_target_completion(sample)
        if not verify_response(chosen_text, sample).is_correct:
            continue

        prompt_msgs = format_prompt_messages(sample)
        seen_rejected: set[str] = set()
        for _ in range(pairs_per_sample * 3):
            if len(seen_rejected) >= pairs_per_sample:
                break
            corrupted = _corrupt_sample(sample, rng)
            if corrupted is None:
                continue
            neg_text, neg_type = corrupted
            if neg_text in seen_rejected:
                continue
            seen_rejected.add(neg_text)
            pairs.append(
                PreferencePair(
                    sample_id=sample.sample_id,
                    prompt=prompt_msgs,
                    chosen=[{"role": "assistant", "content": chosen_text}],
                    rejected=[{"role": "assistant", "content": neg_text}],
                    negative_type=neg_type,
                )
            )

    return pairs


def build_pairs_from_rollouts(
    samples: list[ToolCallingSample],
    rollouts_per_sample: list[list[str]],
    reward_config: RewardConfig | None = None,
) -> list[PreferencePair]:
    """Build rejection-sampling preference pairs from SFT model rollouts.

    Pairs the highest-reward verified completion (`is_correct=True`) with the
    lowest-reward failed completion (`is_correct=False`).
    """
    cfg = reward_config or RewardConfig()
    pairs: list[PreferencePair] = []

    for sample, candidates in zip(samples, rollouts_per_sample, strict=True):
        scored = [compute_grpo_reward(c, sample, cfg) for c in candidates]
        good = [
            (c, b) for c, b in zip(candidates, scored, strict=True) if b.verification.is_correct
        ]
        bad = [
            (c, b) for c, b in zip(candidates, scored, strict=True) if not b.verification.is_correct
        ]
        if not good or not bad:
            continue

        best_chosen, _ = max(good, key=lambda x: x[1].total)
        worst_rejected, worst_bd = min(bad, key=lambda x: x[1].total)
        neg_type = (
            worst_bd.verification.error_categories[0].value
            if worst_bd.verification.error_categories
            else "FAILED_ROLLOUT"
        )
        pairs.append(
            PreferencePair(
                sample_id=sample.sample_id,
                prompt=format_prompt_messages(sample),
                chosen=[{"role": "assistant", "content": best_chosen}],
                rejected=[{"role": "assistant", "content": worst_rejected}],
                negative_type=neg_type,
            )
        )

    return pairs


def write_preference_pairs(pairs: list[PreferencePair], path: Path) -> None:
    """Write preference pairs to JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for pair in pairs:
            f.write(pair.model_dump_json() + "\n")


def read_preference_pairs(path: Path) -> list[PreferencePair]:
    """Load preference pairs from JSONL."""
    pairs: list[PreferencePair] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                pairs.append(PreferencePair.model_validate_json(line))
    return pairs
