"""Unit tests for Phase 2: HF adapters, preference builder, configs, and dry-run trainers."""

import json
from pathlib import Path

from typer.testing import CliRunner

from toolforge.cli import app
from toolforge.data import (
    HygieneConfig,
    build_demo_dataset,
    parse_glaive_abstention_record,
    parse_xlam_record,
    run_hygiene_pipeline,
    save_audit_artifacts,
    synthesize_abstention_samples,
)
from toolforge.training import (
    PostTrainConfig,
    build_grpo_trl_reward_func,
    build_pairs_from_rollouts,
    generate_hard_negative_pairs,
    read_preference_pairs,
    run_training,
    to_grpo_record,
    write_preference_pairs,
)
from toolforge.training.runner import apply_gpu_profile, detect_gpu_tier, find_latest_checkpoint
from toolforge.verifier import verify_response

runner = CliRunner()


def test_parse_xlam_record_normalizes_flat_schema() -> None:
    row = {
        "id": 101,
        "query": "Find flights from HAN to SGN for 2 adults.",
        "tools": json.dumps(
            [
                {
                    "name": "search_flights",
                    "description": "Search available flights",
                    "parameters": {
                        "origin": {"type": "str", "description": "Origin IATA code"},
                        "destination": {"type": "str", "description": "Destination IATA code"},
                        "adults": {"type": "int, optional", "description": "Passenger count"},
                    },
                }
            ]
        ),
        "answers": json.dumps(
            [
                {
                    "name": "search_flights",
                    "arguments": {"origin": "HAN", "destination": "SGN", "adults": 2},
                }
            ]
        ),
    }
    sample = parse_xlam_record(row, idx=0)
    assert sample is not None
    assert sample.tools[0].parameters["type"] == "object"
    assert sample.tools[0].parameters["properties"]["origin"]["type"] == "string"
    assert sample.tools[0].parameters["properties"]["adults"]["type"] == "integer"
    assert sample.tools[0].parameters["required"] == ["origin", "destination"]


def test_parse_glaive_and_synthesize_abstentions() -> None:
    glaive_row = {
        "system": (
            "SYSTEM: You have access to:\n"
            '{"name": "get_weather", "description": "Weather", '
            '"parameters": {"type": "object", "properties": {"city": {"type": "string"}}, '
            '"required": ["city"]}}'
        ),
        "chat": "USER: Tell me a joke about GPUs.\nASSISTANT: Why did the tensor cross the bus?",
    }
    abstain_sample = parse_glaive_abstention_record(glaive_row, idx=5)
    assert abstain_sample is not None
    assert abstain_sample.should_abstain is True
    assert abstain_sample.expected_calls == []

    demo = [
        s for s in build_demo_dataset() if not s.should_abstain and s.sample_id.startswith("clean")
    ]
    synth = synthesize_abstention_samples(demo, ratio=0.5, seed=42)
    assert len(synth) >= 1
    assert all(s.should_abstain for s in synth)


def test_hard_negative_pairs_are_verifier_checked() -> None:
    splits, _ = run_hygiene_pipeline(build_demo_dataset(), HygieneConfig(seed=42))
    train_samples = splits["train"]
    pairs = generate_hard_negative_pairs(train_samples, pairs_per_sample=2, seed=42)
    assert len(pairs) >= len(train_samples)

    sample_map = {s.sample_id: s for s in train_samples}
    for pair in pairs:
        sample = sample_map[pair.sample_id]
        assert verify_response(pair.chosen[0]["content"], sample).is_correct is True
        assert verify_response(pair.rejected[0]["content"], sample).is_correct is False


def test_build_pairs_from_rollouts_picks_best_and_worst() -> None:
    from toolforge.training import format_target_completion

    splits, _ = run_hygiene_pipeline(build_demo_dataset(), HygieneConfig(seed=42))
    call_sample = next(s for s in splits["train"] if not s.should_abstain)
    good_json = format_target_completion(call_sample)
    bad_json = "<tool_call>{broken</tool_call>"

    pairs = build_pairs_from_rollouts([call_sample], [[bad_json, good_json]])
    assert len(pairs) == 1
    assert pairs[0].chosen[0]["content"] == good_json
    assert pairs[0].rejected[0]["content"] == bad_json
    assert pairs[0].negative_type == "INVALID_JSON"


def test_all_yaml_train_configs_parse_and_dry_run(tmp_path: Path) -> None:
    # Prepare demo processed splits + prefs in tmp_path
    splits, report = run_hygiene_pipeline(build_demo_dataset(), HygieneConfig(seed=42))
    save_audit_artifacts(splits, report, tmp_path / "data")
    prefs = generate_hard_negative_pairs(splits["train"], pairs_per_sample=1, seed=42)
    write_preference_pairs(prefs, tmp_path / "data" / "prefs_train.jsonl")
    assert len(read_preference_pairs(tmp_path / "data" / "prefs_train.jsonl")) == len(prefs)

    config_files = [
        Path("configs/train/qwen3b_sft.yaml"),
        Path("configs/train/qwen3b_dpo.yaml"),
        Path("configs/train/qwen3b_simpo.yaml"),
        Path("configs/train/qwen3b_grpo.yaml"),
        Path("configs/train/llama3b_sft.yaml"),
    ]
    for cfg_path in config_files:
        cfg = PostTrainConfig.from_yaml(cfg_path)
        cfg = cfg.model_copy(
            update={
                "output_dir": tmp_path / "out" / cfg.run_name,
                "data": cfg.data.model_copy(
                    update={
                        "train_path": tmp_path / "data" / "train.jsonl",
                        "val_path": tmp_path / "data" / "val.jsonl",
                        "prefs_path": tmp_path / "data" / "prefs_train.jsonl",
                    }
                ),
            }
        )
        # Create fake checkpoint-100 to verify resume auto-detection
        (cfg.resolved_output_dir() / "checkpoint-100").mkdir(parents=True, exist_ok=True)
        assert find_latest_checkpoint(cfg.resolved_output_dir()).name == "checkpoint-100"

        summary = run_training(cfg, dry_run=True, resume=True)
        assert summary.dry_run is True
        assert summary.num_train_examples > 0
        assert (cfg.resolved_output_dir() / "train_summary.json").exists()

    # Verify GRPO reward function directly
    grpo_cfg = PostTrainConfig.from_yaml(Path("configs/train/qwen3b_grpo.yaml"))
    reward_fn = build_grpo_trl_reward_func(grpo_cfg)
    rec = to_grpo_record(splits["train"][0])
    scores = reward_fn(
        completions=[[{"role": "assistant", "content": "<abstain>test</abstain>"}]],
        sample_json=[rec["sample_json"]],
    )
    assert len(scores) == 1
    assert isinstance(scores[0], float)


def test_cli_build_prefs_and_train_dry_run(tmp_path: Path) -> None:
    res_audit = runner.invoke(app, ["audit", "--demo", "--output-dir", str(tmp_path)])
    assert res_audit.exit_code == 0

    prefs_out = tmp_path / "prefs_train.jsonl"
    res_prefs = runner.invoke(
        app,
        [
            "build-prefs",
            "--train",
            str(tmp_path / "train.jsonl"),
            "--output",
            str(prefs_out),
            "--pairs-per-sample",
            "1",
        ],
    )
    assert res_prefs.exit_code == 0
    assert prefs_out.exists()


def test_auto_gpu_profile_tiers_t4_l4_a100_40_and_80() -> None:
    assert detect_gpu_tier(15.0) == "T4-16GB"
    assert detect_gpu_tier(22.5) == "L4-24GB"
    assert detect_gpu_tier(39.5) == "A100-40GB"
    assert detect_gpu_tier(79.2) == "A100-80GB"

    grpo_cfg = PostTrainConfig.from_yaml(Path("configs/train/qwen3b_grpo.yaml"))
    tuned_80, tier_80 = apply_gpu_profile(grpo_cfg, 79.2)
    assert tier_80 == "A100-80GB"
    assert tuned_80.model.load_in_4bit is False
    assert tuned_80.training.per_device_train_batch_size == 8
    assert tuned_80.grpo.num_generations == 8

    tuned_t4, tier_t4 = apply_gpu_profile(grpo_cfg, 15.0)
    assert tier_t4 == "T4-16GB"
    assert tuned_t4.model.load_in_4bit is True
    assert tuned_t4.model.dtype == "float16"
    assert tuned_t4.training.bf16 is False
