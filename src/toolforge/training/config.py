"""Pydantic configuration models for SFT, DPO, SimPO, ORPO, and GRPO runs."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

from toolforge.verifier.rewards import RewardConfig


class ModelSpec(BaseModel):
    """Base model or adapter checkpoint specification."""

    name: str | None = None
    base_adapter_or_model: str | None = None
    max_seq_length: int = 2048
    load_in_4bit: bool = True
    dtype: Literal["bfloat16", "float16"] = "bfloat16"

    def resolved_model_id(self) -> str:
        target = self.name or self.base_adapter_or_model
        if not target:
            raise ValueError("Either model.name or model.base_adapter_or_model must be set")
        return target


class LoraSpec(BaseModel):
    """LoRA / QLoRA adapter hyperparameters."""

    r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: list[str] = Field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )


class DpoSpec(BaseModel):
    """Hyperparameters for DPO / SimPO / ORPO preference optimization."""

    beta: float = 0.1
    loss_type: str = "sigmoid"
    simpo_gamma: float = 0.5


class GrpoSpec(BaseModel):
    """Hyperparameters for online RLVR with TRL GRPOTrainer."""

    num_generations: int = 4
    max_prompt_length: int = 1536
    max_completion_length: int = 384
    beta: float = 0.04
    temperature: float = 0.8


class TrainingHyperparams(BaseModel):
    """Shared optimizer, batching, and checkpointing settings."""

    num_train_epochs: float = 2.0
    max_steps: int = -1
    per_device_train_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2.0e-4
    warmup_ratio: float = 0.05
    lr_scheduler_type: str = "cosine"
    logging_steps: int = 10
    save_steps: int = 100
    eval_steps: int = 100
    bf16: bool = True


class DataPathsSpec(BaseModel):
    """Input JSONL paths for training and validation splits."""

    train_path: Path = Path("data/processed/train.jsonl")
    val_path: Path = Path("data/processed/val.jsonl")
    prefs_path: Path = Path("data/processed/prefs_train.jsonl")


class WandbSpec(BaseModel):
    """Weights & Biases experiment tracking config."""

    project: str = "toolforge-pt"
    entity: str | None = None
    tags: list[str] = Field(default_factory=list)
    enabled: bool = True


class PostTrainConfig(BaseModel):
    """Top-level reproducible post-training YAML configuration."""

    method: Literal["sft", "dpo", "simpo", "orpo", "grpo"]
    run_name: str
    seed: int = 42
    output_dir: Path | None = None
    model: ModelSpec
    lora: LoraSpec = Field(default_factory=LoraSpec)
    dpo: DpoSpec = Field(default_factory=DpoSpec)
    grpo: GrpoSpec = Field(default_factory=GrpoSpec)
    rewards: RewardConfig = Field(default_factory=RewardConfig)
    training: TrainingHyperparams = Field(default_factory=TrainingHyperparams)
    data: DataPathsSpec = Field(default_factory=DataPathsSpec)
    wandb: WandbSpec = Field(default_factory=WandbSpec)

    def resolved_output_dir(self) -> Path:
        return self.output_dir or Path("outputs") / self.run_name

    @classmethod
    def from_yaml(cls, path: Path) -> PostTrainConfig:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        return cls.model_validate(raw)


class TrainSummary(BaseModel):
    """Structured telemetry artifact saved after every training run."""

    run_name: str
    method: str
    model_id: str
    num_train_examples: int
    output_dir: str
    dry_run: bool = False
    gpu_name: str | None = None
    peak_vram_gb: float | None = None
    wall_time_seconds: float = 0.0
    gpu_hours: float = 0.0
    resumed_from: str | None = None
