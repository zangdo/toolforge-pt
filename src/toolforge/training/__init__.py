"""Post-training pipelines (SFT, DPO, SimPO/ORPO, GRPO) with W&B tracking."""

from toolforge.training.config import PostTrainConfig, TrainSummary
from toolforge.training.formatting import (
    format_prompt_messages,
    format_target_completion,
    to_grpo_record,
    to_sft_record,
)
from toolforge.training.preferences import (
    PreferencePair,
    build_pairs_from_rollouts,
    generate_hard_negative_pairs,
    read_preference_pairs,
    write_preference_pairs,
)
from toolforge.training.runner import build_grpo_trl_reward_func, run_training

__all__ = [
    "PostTrainConfig",
    "PreferencePair",
    "TrainSummary",
    "build_grpo_trl_reward_func",
    "build_pairs_from_rollouts",
    "format_prompt_messages",
    "format_target_completion",
    "generate_hard_negative_pairs",
    "read_preference_pairs",
    "run_training",
    "to_grpo_record",
    "to_sft_record",
    "write_preference_pairs",
]
