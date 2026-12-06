"""Unified post-training runner (SFT, DPO, SimPO, ORPO, GRPO) for Colab L4 / A100."""

from __future__ import annotations

import dataclasses
import inspect
import os
import time
from pathlib import Path
from typing import Any

from toolforge.data.io import read_jsonl
from toolforge.data.schema import ToolCallingSample
from toolforge.training.config import PostTrainConfig, TrainSummary
from toolforge.training.formatting import to_grpo_record, to_sft_record
from toolforge.training.preferences import read_preference_pairs
from toolforge.verifier.rewards import compute_grpo_reward


def detect_gpu_tier(total_vram_gb: float) -> str:
    """Classify NVIDIA GPU into a tuning tier: T4-16GB, L4-24GB, A100-40GB, or A100-80GB."""
    if total_vram_gb >= 70.0:
        return "A100-80GB"
    if total_vram_gb >= 35.0:
        return "A100-40GB"
    if total_vram_gb >= 20.0:
        return "L4-24GB"
    return "T4-16GB"


def apply_gpu_profile(cfg: PostTrainConfig, total_vram_gb: float) -> tuple[PostTrainConfig, str]:
    """Auto-tune precision, batch size, and GRPO group size for T4 / L4 / A100-40 / A100-80."""
    tier = detect_gpu_tier(total_vram_gb)
    model_upd: dict[str, Any] = {}
    train_upd: dict[str, Any] = {}
    grpo_upd: dict[str, Any] = {}

    if tier == "A100-80GB":
        # Full BF16 LoRA (no 4-bit dequant bottleneck) + high throughput batching
        model_upd = {"load_in_4bit": False, "dtype": "bfloat16"}
        train_upd["bf16"] = True
        if cfg.method == "sft":
            train_upd.update({"per_device_train_batch_size": 16, "gradient_accumulation_steps": 1})
        elif cfg.method in {"dpo", "simpo", "orpo"}:
            train_upd.update({"per_device_train_batch_size": 8, "gradient_accumulation_steps": 2})
        elif cfg.method == "grpo":
            train_upd.update({"per_device_train_batch_size": 8, "gradient_accumulation_steps": 1})
            grpo_upd["num_generations"] = 8
    elif tier == "A100-40GB":
        model_upd = {"load_in_4bit": False, "dtype": "bfloat16"}
        train_upd["bf16"] = True
        if cfg.method == "sft":
            train_upd.update({"per_device_train_batch_size": 8, "gradient_accumulation_steps": 2})
        elif cfg.method in {"dpo", "simpo", "orpo"}:
            train_upd.update({"per_device_train_batch_size": 4, "gradient_accumulation_steps": 4})
        elif cfg.method == "grpo":
            train_upd.update({"per_device_train_batch_size": 4, "gradient_accumulation_steps": 2})
            grpo_upd["num_generations"] = 6
    elif tier == "L4-24GB":
        model_upd = {"load_in_4bit": True, "dtype": "bfloat16"}
        train_upd["bf16"] = True
    else:  # T4-16GB (Turing: no native BF16 -> use FP16 + 4-bit QLoRA + smaller micro-batch)
        model_upd = {"load_in_4bit": True, "dtype": "float16"}
        train_upd["bf16"] = False
        if cfg.method == "sft":
            train_upd.update({"per_device_train_batch_size": 2, "gradient_accumulation_steps": 8})
        elif cfg.method in {"dpo", "simpo", "orpo"}:
            train_upd.update({"per_device_train_batch_size": 1, "gradient_accumulation_steps": 16})
        elif cfg.method == "grpo":
            train_upd.update({"per_device_train_batch_size": 1, "gradient_accumulation_steps": 8})
            grpo_upd["num_generations"] = 4

    tuned = cfg.model_copy(
        update={
            "model": cfg.model.model_copy(update=model_upd),
            "training": cfg.training.model_copy(update=train_upd),
            "grpo": cfg.grpo.model_copy(update=grpo_upd),
        }
    )
    return tuned, tier


def find_latest_checkpoint(output_dir: Path) -> Path | None:
    """Locate the highest-step checkpoint-* directory for Colab disconnect resume."""
    if not output_dir.exists():
        return None
    ckpts: list[tuple[int, Path]] = []
    for child in output_dir.iterdir():
        if child.is_dir() and child.name.startswith("checkpoint-"):
            try:
                step = int(child.name.split("-", 1)[1])
                ckpts.append((step, child))
            except ValueError:
                continue
    if not ckpts:
        return None
    ckpts.sort(key=lambda x: x[0])
    return ckpts[-1][1]


def _prepare_records(cfg: PostTrainConfig) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load and format dataset records for the selected post-training method."""
    if cfg.method == "sft":
        train_samples = read_jsonl(cfg.data.train_path)
        val_samples = read_jsonl(cfg.data.val_path) if cfg.data.val_path.exists() else []
        return [to_sft_record(s) for s in train_samples], [to_sft_record(s) for s in val_samples]

    if cfg.method in {"dpo", "simpo", "orpo"}:
        pairs = read_preference_pairs(cfg.data.prefs_path)
        return [p.model_dump() for p in pairs], []

    if cfg.method == "grpo":
        train_samples = read_jsonl(cfg.data.train_path)
        return [to_grpo_record(s) for s in train_samples], []

    raise ValueError(f"Unsupported post-training method: {cfg.method}")


def _extract_completion_text(completion: Any) -> str:
    """Handle both plain-string and conversational-list completions from TRL GRPOTrainer."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        last = completion[-1]
        if isinstance(last, dict):
            return str(last.get("content", ""))
    return str(completion)


def build_grpo_trl_reward_func(cfg: PostTrainConfig):
    """Build a reward function matching TRL GRPOTrainer's `(completions, **kwargs)` signature."""

    def toolforge_verifiable_reward(completions: list[Any], **kwargs: Any) -> list[float]:
        sample_jsons: list[str] = kwargs.get("sample_json", [])
        rewards: list[float] = []
        for comp, s_json in zip(completions, sample_jsons, strict=True):
            sample = ToolCallingSample.model_validate_json(s_json)
            text = _extract_completion_text(comp)
            rewards.append(compute_grpo_reward(text, sample, cfg.rewards).total)
        return rewards

    return toolforge_verifiable_reward


def _filter_init_kwargs(cls: type[Any], kwargs: dict[str, Any]) -> dict[str, Any]:
    """Filter kwargs to fields accepted by the installed transformers/TRL config version."""
    accepted: set[str] = set()
    if dataclasses.is_dataclass(cls):
        accepted = {f.name for f in dataclasses.fields(cls)}
    else:
        sig = inspect.signature(cls.__init__)
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
            return dict(kwargs)
        accepted = set(sig.parameters.keys()) - {"self"}

    filtered = dict(kwargs)
    # Handle transformers v5 removal of warmup_ratio -> warmup_steps
    if "warmup_ratio" in filtered and "warmup_ratio" not in accepted:
        ratio = filtered.pop("warmup_ratio")
        if "warmup_steps" in accepted and "warmup_steps" not in filtered:
            filtered["warmup_steps"] = ratio
    # Handle max_length vs max_seq_length across TRL versions
    if "max_length" in filtered and "max_length" not in accepted and "max_seq_length" in accepted:
        filtered["max_seq_length"] = filtered.pop("max_length")

    return {k: v for k, v in filtered.items() if k in accepted}


def _load_model_and_tokenizer(cfg: PostTrainConfig) -> tuple[Any, Any]:
    """Load base model or continue from a saved LoRA adapter (Unsloth or transformers+PEFT)."""
    import torch

    model_id = cfg.model.resolved_model_id()
    is_adapter_dir = (Path(model_id) / "adapter_config.json").exists()
    torch_dtype = torch.bfloat16 if cfg.model.dtype == "bfloat16" else torch.float16

    try:
        from unsloth import FastLanguageModel

        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=model_id,
            max_seq_length=cfg.model.max_seq_length,
            dtype=torch_dtype,
            load_in_4bit=cfg.model.load_in_4bit,
        )
        if not is_adapter_dir:
            model = FastLanguageModel.get_peft_model(
                model,
                r=cfg.lora.r,
                lora_alpha=cfg.lora.lora_alpha,
                lora_dropout=cfg.lora.lora_dropout,
                target_modules=cfg.lora.target_modules,
                use_gradient_checkpointing="unsloth",
                random_state=cfg.seed,
            )
        return model, tokenizer
    except ImportError:
        from peft import LoraConfig, PeftConfig, PeftModel, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        bnb_cfg = (
            BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch_dtype,
                bnb_4bit_use_double_quant=True,
            )
            if cfg.model.load_in_4bit
            else None
        )
        base_id = (
            PeftConfig.from_pretrained(model_id).base_model_name_or_path
            if is_adapter_dir
            else model_id
        )
        tokenizer = AutoTokenizer.from_pretrained(model_id if is_adapter_dir else base_id)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        base_model = AutoModelForCausalLM.from_pretrained(
            base_id,
            quantization_config=bnb_cfg,
            dtype=torch_dtype,
            device_map="auto",
        )
        if is_adapter_dir:
            model = PeftModel.from_pretrained(base_model, model_id, is_trainable=True)
        else:
            peft_cfg = LoraConfig(
                r=cfg.lora.r,
                lora_alpha=cfg.lora.lora_alpha,
                lora_dropout=cfg.lora.lora_dropout,
                target_modules=cfg.lora.target_modules,
                task_type="CAUSAL_LM",
            )
            model = get_peft_model(base_model, peft_cfg)
        return model, tokenizer


def run_training(
    cfg: PostTrainConfig,
    *,
    dry_run: bool = False,
    resume: bool = True,
    auto_gpu: bool = True,
) -> TrainSummary:
    """Execute or dry-run a post-training job and persist train_summary.json."""
    out_dir = cfg.resolved_output_dir()
    out_dir.mkdir(parents=True, exist_ok=True)

    train_records, val_records = _prepare_records(cfg)
    if not train_records:
        raise ValueError(f"No training records found for method '{cfg.method}'")

    latest_ckpt = find_latest_checkpoint(out_dir) if resume else None

    if dry_run:
        # Sanity-check GRPO reward wiring on the first record when applicable
        if cfg.method == "grpo":
            reward_fn = build_grpo_trl_reward_func(cfg)
            sample = ToolCallingSample.model_validate_json(train_records[0]["sample_json"])
            _ = reward_fn(
                completions=["<abstain>dry-run check</abstain>"],
                sample_json=[sample.model_dump_json()],
            )
        summary = TrainSummary(
            run_name=cfg.run_name,
            method=cfg.method,
            model_id=cfg.model.resolved_model_id(),
            num_train_examples=len(train_records),
            output_dir=str(out_dir),
            dry_run=True,
            resumed_from=str(latest_ckpt) if latest_ckpt else None,
        )
        (out_dir / "train_summary.json").write_text(
            summary.model_dump_json(indent=2), encoding="utf-8"
        )
        return summary

    # Real GPU training path (T4 16GB / L4 24GB / A100 40GB / A100 80GB)
    import torch
    from datasets import Dataset

    gpu_tier = "CPU"
    if torch.cuda.is_available():
        total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if auto_gpu:
            cfg, gpu_tier = apply_gpu_profile(cfg, total_vram_gb)
            print(
                f"[toolforge] Auto-tuned for {gpu_tier} ({total_vram_gb:.1f} GB VRAM): "
                f"4bit={cfg.model.load_in_4bit}, dtype={cfg.model.dtype}, "
                f"bs={cfg.training.per_device_train_batch_size}, "
                f"grad_accum={cfg.training.gradient_accumulation_steps}"
            )
        if total_vram_gb >= 20.0:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        torch.cuda.reset_peak_memory_stats()

    report_to = "none"
    wandb_mod = None
    if cfg.wandb.enabled and os.environ.get("WANDB_MODE", "").lower() != "disabled":
        import wandb

        wandb_mod = wandb
        tags = list(dict.fromkeys([*cfg.wandb.tags, gpu_tier.lower()]))
        wandb.init(
            project=cfg.wandb.project,
            entity=cfg.wandb.entity,
            name=cfg.run_name,
            tags=tags,
            config={**cfg.model_dump(mode="json"), "gpu_tier": gpu_tier},
        )
        report_to = "wandb"

    t0 = time.perf_counter()
    model, tokenizer = _load_model_and_tokenizer(cfg)
    train_ds = Dataset.from_list(train_records)
    val_ds = Dataset.from_list(val_records) if val_records else None

    hp = cfg.training
    use_bf16 = hp.bf16 and torch.cuda.is_available() and cfg.model.dtype == "bfloat16"
    use_fp16 = torch.cuda.is_available() and not use_bf16
    common_kwargs: dict[str, Any] = {
        "output_dir": str(out_dir),
        "run_name": cfg.run_name,
        "seed": cfg.seed,
        "per_device_train_batch_size": hp.per_device_train_batch_size,
        "gradient_accumulation_steps": hp.gradient_accumulation_steps,
        "learning_rate": hp.learning_rate,
        "warmup_ratio": hp.warmup_ratio,
        "lr_scheduler_type": hp.lr_scheduler_type,
        "logging_steps": hp.logging_steps,
        "save_steps": hp.save_steps,
        "bf16": use_bf16,
        "fp16": use_fp16,
        "dataloader_num_workers": 4 if gpu_tier.startswith("A100") else 2,
        "report_to": report_to,
    }
    if hp.max_steps > 0:
        common_kwargs["max_steps"] = hp.max_steps
    else:
        common_kwargs["num_train_epochs"] = hp.num_train_epochs

    if cfg.method == "sft":
        from trl import SFTConfig, SFTTrainer

        sft_kwargs = _filter_init_kwargs(
            SFTConfig, {"max_length": cfg.model.max_seq_length, **common_kwargs}
        )
        trainer = SFTTrainer(
            model=model,
            processing_class=tokenizer,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            args=SFTConfig(**sft_kwargs),
        )
    elif cfg.method == "dpo":
        from trl import DPOConfig, DPOTrainer

        dpo_kwargs = _filter_init_kwargs(
            DPOConfig,
            {
                "beta": cfg.dpo.beta,
                "loss_type": cfg.dpo.loss_type,
                "max_length": cfg.model.max_seq_length,
                **common_kwargs,
            },
        )
        trainer = DPOTrainer(
            model=model,
            ref_model=None,
            processing_class=tokenizer,
            train_dataset=train_ds,
            args=DPOConfig(**dpo_kwargs),
        )
    elif cfg.method == "simpo":
        cpo_cls = None
        try:
            from trl import CPOConfig, CPOTrainer

            cpo_cls = (CPOConfig, CPOTrainer)
        except ImportError:
            try:
                from trl.experimental.cpo import CPOConfig, CPOTrainer

                cpo_cls = (CPOConfig, CPOTrainer)
            except ImportError:
                cpo_cls = None

        if cpo_cls is not None:
            cpo_cfg_cls, cpo_trainer_cls = cpo_cls
            cpo_kwargs = _filter_init_kwargs(
                cpo_cfg_cls,
                {
                    "beta": cfg.dpo.beta,
                    "loss_type": "simpo",
                    "simpo_gamma": cfg.dpo.simpo_gamma,
                    "max_length": cfg.model.max_seq_length,
                    **common_kwargs,
                },
            )
            trainer = cpo_trainer_cls(
                model=model,
                processing_class=tokenizer,
                train_dataset=train_ds,
                args=cpo_cfg_cls(**cpo_kwargs),
            )
        else:
            # Fallback to reference-free DPO in newer TRL versions without CPOTrainer
            from trl import DPOConfig, DPOTrainer

            dpo_rf_kwargs = _filter_init_kwargs(
                DPOConfig,
                {
                    "beta": cfg.dpo.beta,
                    "reference_free": True,
                    "loss_type": "sigmoid",
                    "max_length": cfg.model.max_seq_length,
                    **common_kwargs,
                },
            )
            trainer = DPOTrainer(
                model=model,
                ref_model=None,
                processing_class=tokenizer,
                train_dataset=train_ds,
                args=DPOConfig(**dpo_rf_kwargs),
            )
    elif cfg.method == "orpo":
        try:
            from trl import ORPOConfig, ORPOTrainer
        except ImportError:
            from trl.experimental.orpo import ORPOConfig, ORPOTrainer

        orpo_kwargs = _filter_init_kwargs(
            ORPOConfig,
            {
                "beta": cfg.dpo.beta,
                "max_length": cfg.model.max_seq_length,
                **common_kwargs,
            },
        )
        trainer = ORPOTrainer(
            model=model,
            processing_class=tokenizer,
            train_dataset=train_ds,
            args=ORPOConfig(**orpo_kwargs),
        )
    elif cfg.method == "grpo":
        from trl import GRPOConfig, GRPOTrainer

        grpo_kwargs = _filter_init_kwargs(
            GRPOConfig,
            {
                "num_generations": cfg.grpo.num_generations,
                "max_prompt_length": cfg.grpo.max_prompt_length,
                "max_completion_length": cfg.grpo.max_completion_length,
                "beta": cfg.grpo.beta,
                "temperature": cfg.grpo.temperature,
                **common_kwargs,
            },
        )
        trainer = GRPOTrainer(
            model=model,
            processing_class=tokenizer,
            reward_funcs=[build_grpo_trl_reward_func(cfg)],
            train_dataset=train_ds,
            args=GRPOConfig(**grpo_kwargs),
        )
    else:
        raise ValueError(f"Unsupported method: {cfg.method}")

    trainer.train(resume_from_checkpoint=str(latest_ckpt) if latest_ckpt else None)
    trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))

    elapsed = time.perf_counter() - t0
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    peak_vram_gb = (
        round(torch.cuda.max_memory_allocated() / (1024**3), 3)
        if torch.cuda.is_available()
        else None
    )

    summary = TrainSummary(
        run_name=cfg.run_name,
        method=cfg.method,
        model_id=cfg.model.resolved_model_id(),
        num_train_examples=len(train_records),
        output_dir=str(out_dir),
        dry_run=False,
        gpu_name=gpu_name,
        peak_vram_gb=peak_vram_gb,
        wall_time_seconds=round(elapsed, 2),
        gpu_hours=round(elapsed / 3600.0, 4),
        resumed_from=str(latest_ckpt) if latest_ckpt else None,
    )
    (out_dir / "train_summary.json").write_text(summary.model_dump_json(indent=2), encoding="utf-8")

    if wandb_mod is not None:
        wandb_mod.summary.update(summary.model_dump())
        wandb_mod.finish()

    return summary
