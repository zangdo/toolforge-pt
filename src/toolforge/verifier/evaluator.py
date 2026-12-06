"""Deterministic tool-calling verifier and automatic error taxonomy engine."""

from __future__ import annotations

import math
from collections import Counter
from enum import StrEnum
from typing import Any

from jsonschema import Draft7Validator
from pydantic import BaseModel, Field

from toolforge.data.schema import ToolCall, ToolCallingSample, ToolDefinition
from toolforge.verifier.parser import ParsedResponse, parse_model_output


class ErrorCategory(StrEnum):
    """Structured error taxonomy for post-training failure analysis."""

    NONE = "NONE"
    INVALID_JSON = "INVALID_JSON"
    WRONG_TOOL = "WRONG_TOOL"
    HALLUCINATED_ARG = "HALLUCINATED_ARG"
    MISSING_REQUIRED_ARG = "MISSING_REQUIRED_ARG"
    TYPE_MISMATCH = "TYPE_MISMATCH"
    VALUE_MISMATCH = "VALUE_MISMATCH"
    WRONG_CALL_COUNT = "WRONG_CALL_COUNT"
    MISSED_ABSTENTION = "MISSED_ABSTENTION"
    FALSE_ABSTENTION = "FALSE_ABSTENTION"


class VerificationResult(BaseModel):
    """Deterministic verification outcome for one (prediction, sample) pair."""

    sample_id: str
    is_correct: bool
    format_valid: bool
    used_canonical_tags: bool
    schema_valid: bool
    ast_match: bool
    abstention_correct: bool
    error_categories: list[ErrorCategory] = Field(default_factory=list)
    details: str = ""
    parsed_calls: list[ToolCall] = Field(default_factory=list)


class EvaluationSummary(BaseModel):
    """Aggregated benchmark metrics and error taxonomy breakdown."""

    total: int
    overall_accuracy: float
    format_compliance: float
    schema_validity: float
    ast_exact_match: float
    abstention_precision: float
    abstention_recall: float
    abstention_f1: float
    error_taxonomy: dict[str, int] = Field(default_factory=dict)


def _values_equal(pred: Any, gold: Any) -> bool:
    """Compare argument values with sensible normalization (float tolerance, whitespace)."""
    if isinstance(pred, bool) != isinstance(gold, bool):
        return False
    if isinstance(pred, (int, float)) and isinstance(gold, (int, float)):
        return math.isclose(float(pred), float(gold), rel_tol=1e-6, abs_tol=1e-6)
    if isinstance(pred, str) and isinstance(gold, str):
        return pred.strip() == gold.strip()
    if isinstance(pred, list) and isinstance(gold, list):
        return len(pred) == len(gold) and all(
            _values_equal(a, b) for a, b in zip(pred, gold, strict=True)
        )
    if isinstance(pred, dict) and isinstance(gold, dict):
        return pred.keys() == gold.keys() and all(_values_equal(pred[k], gold[k]) for k in gold)
    return pred == gold


def _calls_equal(pred: ToolCall, gold: ToolCall) -> bool:
    return pred.name == gold.name and _values_equal(pred.arguments, gold.arguments)


def _validate_call_against_tools(
    call: ToolCall,
    tool_map: dict[str, ToolDefinition],
) -> tuple[bool, list[ErrorCategory], list[str]]:
    """Validate a single predicted ToolCall against declared tool schemas."""
    errors: list[ErrorCategory] = []
    notes: list[str] = []

    if call.name not in tool_map:
        return False, [ErrorCategory.WRONG_TOOL], [f"Undeclared tool '{call.name}'"]

    tool_def = tool_map[call.name]
    schema = tool_def.parameters
    declared_props = set(schema.get("properties", {}).keys())
    required_props = set(schema.get("required", []))
    pred_keys = set(call.arguments.keys())

    # Check hallucinated (undeclared) arguments
    extra_keys = pred_keys - declared_props
    if extra_keys:
        errors.append(ErrorCategory.HALLUCINATED_ARG)
        notes.append(f"Hallucinated arg(s) for '{call.name}': {sorted(extra_keys)}")

    # Check missing required arguments
    missing_keys = required_props - pred_keys
    if missing_keys:
        errors.append(ErrorCategory.MISSING_REQUIRED_ARG)
        notes.append(f"Missing required arg(s) for '{call.name}': {sorted(missing_keys)}")

    # Run JSON Schema validator for type / enum / constraint mismatches
    validator = Draft7Validator(schema)
    for err in validator.iter_errors(call.arguments):
        if err.validator in {"type", "enum", "minimum", "maximum", "pattern"}:
            if ErrorCategory.TYPE_MISMATCH not in errors:
                errors.append(ErrorCategory.TYPE_MISMATCH)
            notes.append(f"Schema violation on '{call.name}': {err.message}")

    return len(errors) == 0, errors, notes


def verify_response(raw_output: str, sample: ToolCallingSample) -> VerificationResult:
    """Deterministically verify a raw LLM response against ground-truth expectations."""
    parsed: ParsedResponse = parse_model_output(raw_output)

    # 1. Parse / JSON format failure
    if parsed.parse_error is not None:
        return VerificationResult(
            sample_id=sample.sample_id,
            is_correct=False,
            format_valid=False,
            used_canonical_tags=parsed.used_canonical_tags,
            schema_valid=False,
            ast_match=False,
            abstention_correct=False,
            error_categories=[ErrorCategory.INVALID_JSON],
            details=parsed.parse_error,
        )

    # 2. Abstention ground-truth cases
    if sample.should_abstain:
        if parsed.abstained:
            return VerificationResult(
                sample_id=sample.sample_id,
                is_correct=True,
                format_valid=True,
                used_canonical_tags=parsed.used_canonical_tags,
                schema_valid=True,
                ast_match=True,
                abstention_correct=True,
                error_categories=[ErrorCategory.NONE],
                details="Correctly abstained",
            )
        return VerificationResult(
            sample_id=sample.sample_id,
            is_correct=False,
            format_valid=True,
            used_canonical_tags=parsed.used_canonical_tags,
            schema_valid=False,
            ast_match=False,
            abstention_correct=False,
            error_categories=[ErrorCategory.MISSED_ABSTENTION],
            details=f"Expected abstention ({sample.abstention_reason}), but emitted tool call(s)",
            parsed_calls=parsed.tool_calls,
        )

    # 3. Non-abstention ground-truth cases: false abstention check
    if parsed.abstained:
        return VerificationResult(
            sample_id=sample.sample_id,
            is_correct=False,
            format_valid=True,
            used_canonical_tags=parsed.used_canonical_tags,
            schema_valid=False,
            ast_match=False,
            abstention_correct=False,
            error_categories=[ErrorCategory.FALSE_ABSTENTION],
            details="Model abstained when a tool call was expected",
        )

    # 4. Schema validation for every predicted call
    tool_map = {t.name: t for t in sample.tools}
    error_categories: list[ErrorCategory] = []
    notes: list[str] = []
    all_schema_valid = True

    for call in parsed.tool_calls:
        valid, call_errs, call_notes = _validate_call_against_tools(call, tool_map)
        if not valid:
            all_schema_valid = False
            for err in call_errs:
                if err not in error_categories:
                    error_categories.append(err)
            notes.extend(call_notes)

    # 5. Order-insensitive AST matching against expected_calls
    expected_remaining = list(sample.expected_calls)
    unmatched_preds: list[ToolCall] = []
    for pred in parsed.tool_calls:
        match_idx = next(
            (i for i, gold in enumerate(expected_remaining) if _calls_equal(pred, gold)),
            None,
        )
        if match_idx is not None:
            expected_remaining.pop(match_idx)
        else:
            unmatched_preds.append(pred)

    ast_match = len(expected_remaining) == 0 and len(unmatched_preds) == 0
    if not ast_match:
        if len(parsed.tool_calls) != len(sample.expected_calls):
            if ErrorCategory.WRONG_CALL_COUNT not in error_categories:
                error_categories.append(ErrorCategory.WRONG_CALL_COUNT)
            notes.append(
                f"Expected {len(sample.expected_calls)} call(s), got {len(parsed.tool_calls)}"
            )
        else:
            pred_names = Counter(c.name for c in parsed.tool_calls)
            gold_names = Counter(c.name for c in sample.expected_calls)
            if pred_names != gold_names:
                if ErrorCategory.WRONG_TOOL not in error_categories:
                    error_categories.append(ErrorCategory.WRONG_TOOL)
                notes.append(f"Tool mismatch: expected {dict(gold_names)}, got {dict(pred_names)}")
            elif all_schema_valid:
                error_categories.append(ErrorCategory.VALUE_MISMATCH)
                notes.append("Tool names and schema valid, but argument values do not match")

    is_correct = all_schema_valid and ast_match
    if is_correct:
        error_categories = [ErrorCategory.NONE]

    return VerificationResult(
        sample_id=sample.sample_id,
        is_correct=is_correct,
        format_valid=True,
        used_canonical_tags=parsed.used_canonical_tags,
        schema_valid=all_schema_valid,
        ast_match=ast_match,
        abstention_correct=True,
        error_categories=error_categories,
        details="; ".join(notes) if notes else "Exact match",
        parsed_calls=parsed.tool_calls,
    )


def summarize_results(
    results: list[VerificationResult],
    samples: list[ToolCallingSample],
) -> EvaluationSummary:
    """Aggregate verification results into accuracy, abstention F1, and error taxonomy."""
    n = len(results)
    if n == 0:
        return EvaluationSummary(
            total=0,
            overall_accuracy=0.0,
            format_compliance=0.0,
            schema_validity=0.0,
            ast_exact_match=0.0,
            abstention_precision=0.0,
            abstention_recall=0.0,
            abstention_f1=0.0,
        )

    sample_map = {s.sample_id: s for s in samples}
    tp = fp = fn = 0
    taxonomy: Counter[str] = Counter()

    for res in results:
        sample = sample_map[res.sample_id]
        predicted_abstain = (sample.should_abstain and res.abstention_correct) or (
            not sample.should_abstain and ErrorCategory.FALSE_ABSTENTION in res.error_categories
        )
        if sample.should_abstain and predicted_abstain:
            tp += 1
        elif not sample.should_abstain and predicted_abstain:
            fp += 1
        elif sample.should_abstain and not predicted_abstain:
            fn += 1

        for cat in res.error_categories:
            taxonomy[cat.value] += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return EvaluationSummary(
        total=n,
        overall_accuracy=sum(r.is_correct for r in results) / n,
        format_compliance=sum(r.format_valid for r in results) / n,
        schema_validity=sum(r.schema_valid for r in results) / n,
        ast_exact_match=sum(r.ast_match for r in results) / n,
        abstention_precision=precision,
        abstention_recall=recall,
        abstention_f1=f1,
        error_taxonomy=dict(sorted(taxonomy.items())),
    )
