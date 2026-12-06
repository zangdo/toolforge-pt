"""Unit tests for parser, deterministic verifier, error taxonomy, and GRPO rewards."""

from toolforge.data import DataProvenance, Message, ToolCall, ToolCallingSample
from toolforge.data.synthetic import DEMO_TOOLS
from toolforge.verifier import (
    ErrorCategory,
    RewardConfig,
    compute_grpo_reward,
    make_trl_reward_fn,
    summarize_results,
    verify_response,
)


def _sample_call() -> ToolCallingSample:
    return ToolCallingSample(
        sample_id="s_call",
        messages=[Message(role="user", content="Check stock for SKU-4090 at warehouse 7.")],
        tools=DEMO_TOOLS,
        expected_calls=[
            ToolCall(name="query_inventory", arguments={"sku": "SKU-4090", "warehouse_id": 7})
        ],
        provenance=DataProvenance(source="test", license="mit"),
    )


def _sample_abstain() -> ToolCallingSample:
    return ToolCallingSample(
        sample_id="s_abstain",
        messages=[Message(role="user", content="Check stock for SKU-4090.")],
        tools=DEMO_TOOLS,
        expected_calls=[],
        should_abstain=True,
        abstention_reason="missing_required_param:warehouse_id",
        provenance=DataProvenance(source="test", license="mit"),
    )


def test_exact_match_with_think_and_canonical_tags() -> None:
    sample = _sample_call()
    raw = (
        "<think>User provided sku and warehouse_id=7.</think>\n"
        '<tool_call>{"name": "query_inventory", '
        '"arguments": {"sku": "SKU-4090", "warehouse_id": 7}}</tool_call>'
    )
    res = verify_response(raw, sample)
    assert res.is_correct is True
    assert res.format_valid is True
    assert res.used_canonical_tags is True
    assert res.schema_valid is True
    assert res.ast_match is True
    assert res.error_categories == [ErrorCategory.NONE]


def test_invalid_json_error_category() -> None:
    sample = _sample_call()
    raw = '<tool_call>{"name": "query_inventory", "arguments": {bad json}</tool_call>'
    res = verify_response(raw, sample)
    assert res.is_correct is False
    assert res.format_valid is False
    assert res.error_categories == [ErrorCategory.INVALID_JSON]


def test_hallucinated_arg_and_type_mismatch() -> None:
    sample = _sample_call()
    raw = (
        '<tool_call>{"name": "query_inventory", '
        '"arguments": {"sku": "SKU-4090", "warehouse_id": "seven", "region": "vn"}}</tool_call>'
    )
    res = verify_response(raw, sample)
    assert res.is_correct is False
    assert ErrorCategory.HALLUCINATED_ARG in res.error_categories
    assert ErrorCategory.TYPE_MISMATCH in res.error_categories


def test_missing_required_arg() -> None:
    sample = _sample_call()
    raw = '<tool_call>{"name": "query_inventory", "arguments": {"sku": "SKU-4090"}}</tool_call>'
    res = verify_response(raw, sample)
    assert res.is_correct is False
    assert ErrorCategory.MISSING_REQUIRED_ARG in res.error_categories


def test_wrong_tool_and_value_mismatch() -> None:
    sample = _sample_call()

    wrong_tool_out = '<tool_call>{"name": "delete_db", "arguments": {}}</tool_call>'
    res_wrong = verify_response(wrong_tool_out, sample)
    assert ErrorCategory.WRONG_TOOL in res_wrong.error_categories

    wrong_val_out = (
        '<tool_call>{"name": "query_inventory", '
        '"arguments": {"sku": "SKU-4090", "warehouse_id": 99}}</tool_call>'
    )
    res_val = verify_response(wrong_val_out, sample)
    assert res_val.schema_valid is True
    assert res_val.ast_match is False
    assert res_val.error_categories == [ErrorCategory.VALUE_MISMATCH]


def test_abstention_correct_missed_and_false() -> None:
    s_abstain = _sample_abstain()
    s_call = _sample_call()

    res_ok = verify_response("<abstain>Please provide the warehouse_id.</abstain>", s_abstain)
    assert res_ok.is_correct is True
    assert res_ok.abstention_correct is True

    res_missed = verify_response(
        '<tool_call>{"name": "query_inventory", '
        '"arguments": {"sku": "SKU-4090", "warehouse_id": 1}}</tool_call>',
        s_abstain,
    )
    assert res_missed.is_correct is False
    assert res_missed.error_categories == [ErrorCategory.MISSED_ABSTENTION]

    res_false = verify_response("<abstain>I cannot do that.</abstain>", s_call)
    assert res_false.is_correct is False
    assert res_false.error_categories == [ErrorCategory.FALSE_ABSTENTION]


def test_grpo_reward_monotonicity_and_length_penalty() -> None:
    sample = _sample_call()
    cfg = RewardConfig(length_penalty_threshold=30)

    perfect = (
        '<tool_call>{"name": "query_inventory", '
        '"arguments": {"sku": "SKU-4090", "warehouse_id": 7}}</tool_call>'
    )
    schema_only = (
        '<tool_call>{"name": "query_inventory", '
        '"arguments": {"sku": "SKU-4090", "warehouse_id": 99}}</tool_call>'
    )
    broken_json = "<tool_call>{broken</tool_call>"
    verbose_perfect = "<think>" + ("reasoning " * 80) + "</think>\n" + perfect

    r_perfect = compute_grpo_reward(perfect, sample, cfg)
    r_schema = compute_grpo_reward(schema_only, sample, cfg)
    r_broken = compute_grpo_reward(broken_json, sample, cfg)
    r_verbose = compute_grpo_reward(verbose_perfect, sample, cfg)

    assert r_perfect.total > r_schema.total > r_broken.total
    assert r_verbose.r_length_penalty > 0.0
    assert r_perfect.total > r_verbose.total

    batch_fn = make_trl_reward_fn(cfg)
    scores = batch_fn([perfect, broken_json], [sample, sample])
    assert scores == [r_perfect.total, r_broken.total]


def test_summarize_results_computes_abstention_f1_and_taxonomy() -> None:
    s_call = _sample_call()
    s_abstain = _sample_abstain()

    r1 = verify_response(
        '<tool_call>{"name": "query_inventory", '
        '"arguments": {"sku": "SKU-4090", "warehouse_id": 7}}</tool_call>',
        s_call,
    )
    r2 = verify_response("<abstain>Need warehouse_id.</abstain>", s_abstain)

    summary = summarize_results([r1, r2], [s_call, s_abstain])
    assert summary.total == 2
    assert summary.overall_accuracy == 1.0
    assert summary.abstention_f1 == 1.0
    assert summary.error_taxonomy == {"NONE": 2}
