"""Verifiable multi-component reward function for GRPO (RLVR) post-training."""

from __future__ import annotations

from collections.abc import Callable

from pydantic import BaseModel

from toolforge.data.schema import ToolCallingSample
from toolforge.verifier.evaluator import VerificationResult, verify_response


class RewardConfig(BaseModel):
    """Weights for deterministic GRPO reward shaping (matches YAML train config)."""

    format_weight: float = 0.20
    schema_weight: float = 0.25
    ast_match_weight: float = 0.40
    abstention_weight: float = 0.15
    canonical_tag_bonus: float = 0.05
    length_penalty_threshold: int = 320
    length_penalty_per_word: float = 0.002
    max_length_penalty: float = 0.25


class RewardBreakdown(BaseModel):
    """Decomposed reward signal for logging and debugging RLVR runs."""

    total: float
    r_format: float
    r_schema: float
    r_ast: float
    r_abstention: float
    r_canonical_bonus: float
    r_length_penalty: float
    verification: VerificationResult


def compute_grpo_reward(
    raw_output: str,
    sample: ToolCallingSample,
    config: RewardConfig | None = None,
) -> RewardBreakdown:
    """Compute a dense, verifiable scalar reward in roughly [-0.25, 1.05]."""
    cfg = config or RewardConfig()
    res = verify_response(raw_output, sample)

    r_format = cfg.format_weight if res.format_valid else 0.0
    r_schema = cfg.schema_weight if res.schema_valid else 0.0
    r_ast = cfg.ast_match_weight if res.ast_match else 0.0
    r_abstention = cfg.abstention_weight if res.abstention_correct else 0.0
    r_canonical = cfg.canonical_tag_bonus if (res.format_valid and res.used_canonical_tags) else 0.0

    word_count = len(raw_output.split())
    excess = max(0, word_count - cfg.length_penalty_threshold)
    r_length_penalty = min(cfg.max_length_penalty, excess * cfg.length_penalty_per_word)

    total = r_format + r_schema + r_ast + r_abstention + r_canonical - r_length_penalty
    return RewardBreakdown(
        total=round(total, 6),
        r_format=r_format,
        r_schema=r_schema,
        r_ast=r_ast,
        r_abstention=r_abstention,
        r_canonical_bonus=r_canonical,
        r_length_penalty=round(r_length_penalty, 6),
        verification=res,
    )


def make_trl_reward_fn(
    config: RewardConfig | None = None,
) -> Callable[[list[str], list[ToolCallingSample]], list[float]]:
    """Return a batch reward callable compatible with TRL's GRPOTrainer."""
    cfg = config or RewardConfig()

    def _reward_fn(completions: list[str], samples: list[ToolCallingSample]) -> list[float]:
        return [
            compute_grpo_reward(comp, sample, cfg).total
            for comp, sample in zip(completions, samples, strict=True)
        ]

    return _reward_fn
