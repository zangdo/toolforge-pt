"""Data hygiene, MinHash near-deduplication, license audit, and train/test decontamination."""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter

from jsonschema import Draft7Validator, SchemaError, ValidationError
from pydantic import BaseModel, Field

from toolforge.data.schema import AuditReport, RejectionRecord, ToolCallingSample

DEFAULT_ALLOWED_LICENSES: set[str] = {
    "mit",
    "apache-2.0",
    "bsd-2-clause",
    "bsd-3-clause",
    "cc-by-4.0",
    "cc-by-sa-4.0",
    "cc0-1.0",
}

_MERSENNE_PRIME = (1 << 61) - 1
_MAX_HASH = (1 << 32) - 1


class HygieneConfig(BaseModel):
    """Configuration for dataset quality filtering and decontamination."""

    seed: int = 42
    train_ratio: float = 0.80
    val_ratio: float = 0.10
    test_ratio: float = 0.10
    remove_exact_duplicates: bool = True
    near_dedup_jaccard_threshold: float = 0.85
    minhash_num_perm: int = 128
    decontamination_ngram_size: int = 8
    validate_json_schemas: bool = True
    require_known_license: bool = True
    allowed_licenses: set[str] = Field(default_factory=lambda: set(DEFAULT_ALLOWED_LICENSES))


def _normalize_text(text: str) -> str:
    """Lowercase and collapse punctuation/whitespace for robust matching."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _tokenize(text: str) -> list[str]:
    norm = _normalize_text(text)
    return norm.split() if norm else []


def _char_shingles(text: str, k: int = 5) -> set[str]:
    norm = _normalize_text(text)
    if len(norm) <= k:
        return {norm} if norm else set()
    return {norm[i : i + k] for i in range(len(norm) - k + 1)}


def _build_minhash_params(num_perm: int, seed: int = 42) -> list[tuple[int, int]]:
    rng = random.Random(seed)
    return [
        (rng.randint(1, _MERSENNE_PRIME - 1), rng.randint(0, _MERSENNE_PRIME - 1))
        for _ in range(num_perm)
    ]


def compute_minhash(text: str, params: list[tuple[int, int]], shingle_k: int = 5) -> list[int]:
    """Compute a deterministic MinHash signature over character k-shingles."""
    shingles = _char_shingles(text, k=shingle_k)
    if not shingles:
        return [_MAX_HASH] * len(params)

    hashed_shingles = [
        int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=4).digest(), "big")
        for s in shingles
    ]
    signature: list[int] = []
    for a, b in params:
        min_val = min(((a * h + b) % _MERSENNE_PRIME) & _MAX_HASH for h in hashed_shingles)
        signature.append(min_val)
    return signature


def estimate_jaccard(sig_a: list[int], sig_b: list[int]) -> float:
    """Estimate Jaccard similarity from two equal-length MinHash signatures."""
    if not sig_a or len(sig_a) != len(sig_b):
        return 0.0
    matches = sum(1 for x, y in zip(sig_a, sig_b, strict=True) if x == y)
    return matches / len(sig_a)


def exact_fingerprint(sample: ToolCallingSample) -> str:
    """Compute a canonical SHA-256 hash of prompt + tool names + expected calls."""
    payload = {
        "prompt": _normalize_text(sample.user_prompt_text()),
        "tools": sorted(t.name for t in sample.tools),
        "should_abstain": sample.should_abstain,
        "expected_calls": [c.model_dump() for c in sample.expected_calls],
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def validate_license(sample: ToolCallingSample, allowed_licenses: set[str]) -> tuple[bool, str]:
    """Check whether the sample's provenance license is in the allowlist."""
    lic = sample.provenance.license.strip().lower()
    if lic not in allowed_licenses:
        return False, f"Disallowed or unknown license: '{sample.provenance.license}'"
    return True, ""


def validate_schema_and_labels(sample: ToolCallingSample) -> tuple[bool, str]:
    """Validate tool JSON schemas and verify ground-truth calls match declared schemas."""
    tool_map = {t.name: t for t in sample.tools}
    if len(tool_map) != len(sample.tools):
        return False, "Duplicate tool names declared in sample.tools"

    # 1. Validate each tool's JSON schema definition
    validators: dict[str, Draft7Validator] = {}
    for name, tool in tool_map.items():
        try:
            Draft7Validator.check_schema(tool.parameters)
            validators[name] = Draft7Validator(tool.parameters)
        except SchemaError as exc:
            return False, f"Invalid JSON Schema for tool '{name}': {exc.message}"

    # 2. Check abstention label consistency
    if sample.should_abstain and sample.expected_calls:
        return False, "Abstention sample must not have non-empty expected_calls"
    if not sample.should_abstain and not sample.expected_calls:
        return False, "Non-abstention sample must have at least one expected_call"

    # 3. Validate each expected tool call against declared schema
    for call in sample.expected_calls:
        if call.name not in validators:
            return False, f"Expected call references undeclared tool '{call.name}'"
        try:
            validators[call.name].validate(call.arguments)
        except ValidationError as exc:
            return False, f"Labeling error in call '{call.name}': {exc.message}"

    return True, ""


def extract_ngrams(text: str, n: int) -> set[tuple[str, ...]]:
    """Extract word n-grams (falls back to full token tuple for short texts)."""
    tokens = _tokenize(text)
    if not tokens:
        return set()
    if len(tokens) < n:
        return {tuple(tokens)}
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def decontaminate_train_against_eval(
    train_samples: list[ToolCallingSample],
    eval_samples: list[ToolCallingSample],
    ngram_size: int = 8,
) -> tuple[list[ToolCallingSample], list[RejectionRecord]]:
    """Remove training samples that share n-grams with val/test prompts."""
    eval_ngrams: set[tuple[str, ...]] = set()
    for s in eval_samples:
        eval_ngrams.update(extract_ngrams(s.user_prompt_text(), ngram_size))

    clean_train: list[ToolCallingSample] = []
    rejections: list[RejectionRecord] = []
    for sample in train_samples:
        sample_ngrams = extract_ngrams(sample.user_prompt_text(), ngram_size)
        overlap = sample_ngrams & eval_ngrams
        if overlap:
            first_hit = " ".join(next(iter(overlap)))
            rejections.append(
                RejectionRecord(
                    sample_id=sample.sample_id,
                    reason="decontamination_overlap",
                    detail=f"Shared {ngram_size}-gram with eval split: '{first_hit}'",
                )
            )
        else:
            clean_train.append(sample)

    return clean_train, rejections


def _stratified_split(
    samples: list[ToolCallingSample],
    config: HygieneConfig,
) -> dict[str, list[ToolCallingSample]]:
    """Split samples deterministically while preserving abstention balance."""
    rng = random.Random(config.seed)
    abstain_group = [s for s in samples if s.should_abstain]
    call_group = [s for s in samples if not s.should_abstain]
    rng.shuffle(abstain_group)
    rng.shuffle(call_group)

    splits: dict[str, list[ToolCallingSample]] = {"train": [], "val": [], "test": []}
    for group in (call_group, abstain_group):
        n = len(group)
        if n == 0:
            continue
        n_test = max(1, round(n * config.test_ratio)) if n >= 3 else 0
        n_val = max(1, round(n * config.val_ratio)) if n >= 4 else 0
        n_train = max(0, n - n_val - n_test)

        for s in group[:n_train]:
            splits["train"].append(s.model_copy(update={"split": "train"}))
        for s in group[n_train : n_train + n_val]:
            splits["val"].append(s.model_copy(update={"split": "val"}))
        for s in group[n_train + n_val :]:
            splits["test"].append(s.model_copy(update={"split": "test"}))

    return splits


def run_hygiene_pipeline(
    samples: list[ToolCallingSample],
    config: HygieneConfig | None = None,
) -> tuple[dict[str, list[ToolCallingSample]], AuditReport]:
    """Execute full data hygiene, deduplication, splitting, and decontamination."""
    cfg = config or HygieneConfig()
    rejections: list[RejectionRecord] = []

    dropped_license = 0
    dropped_schema = 0
    dropped_exact = 0
    dropped_near = 0

    # Stage 1 & 2: License audit + JSON schema / labeling validation
    validated: list[ToolCallingSample] = []
    for sample in samples:
        if cfg.require_known_license:
            ok, detail = validate_license(sample, cfg.allowed_licenses)
            if not ok:
                dropped_license += 1
                rejections.append(
                    RejectionRecord(sample_id=sample.sample_id, reason="license", detail=detail)
                )
                continue

        if cfg.validate_json_schemas:
            ok, detail = validate_schema_and_labels(sample)
            if not ok:
                dropped_schema += 1
                rejections.append(
                    RejectionRecord(
                        sample_id=sample.sample_id, reason="schema_or_label", detail=detail
                    )
                )
                continue

        validated.append(sample)

    # Stage 3: Exact deduplication
    deduped_exact: list[ToolCallingSample] = []
    seen_hashes: set[str] = set()
    for sample in validated:
        if cfg.remove_exact_duplicates:
            fp = exact_fingerprint(sample)
            if fp in seen_hashes:
                dropped_exact += 1
                rejections.append(
                    RejectionRecord(
                        sample_id=sample.sample_id,
                        reason="exact_duplicate",
                        detail=f"Duplicate fingerprint {fp[:12]}",
                    )
                )
                continue
            seen_hashes.add(fp)
        deduped_exact.append(sample)

    # Stage 4: MinHash near-duplicate removal
    minhash_params = _build_minhash_params(cfg.minhash_num_perm, seed=cfg.seed)
    kept_sigs: list[tuple[str, list[int]]] = []
    deduped_near: list[ToolCallingSample] = []
    for sample in deduped_exact:
        sig = compute_minhash(sample.user_prompt_text(), minhash_params)
        near_hit: tuple[str, float] | None = None
        for prev_id, prev_sig in kept_sigs:
            sim = estimate_jaccard(sig, prev_sig)
            if sim >= cfg.near_dedup_jaccard_threshold:
                near_hit = (prev_id, sim)
                break
        if near_hit is not None:
            dropped_near += 1
            rejections.append(
                RejectionRecord(
                    sample_id=sample.sample_id,
                    reason="near_duplicate",
                    detail=f"MinHash Jaccard={near_hit[1]:.2f} with {near_hit[0]}",
                )
            )
            continue
        kept_sigs.append((sample.sample_id, sig))
        deduped_near.append(sample)

    # Stage 5: Respect pre-assigned splits if present, otherwise stratified split
    if all(s.split is not None for s in deduped_near) and deduped_near:
        splits: dict[str, list[ToolCallingSample]] = {
            "train": [s for s in deduped_near if s.split == "train"],
            "val": [s for s in deduped_near if s.split == "val"],
            "test": [s for s in deduped_near if s.split == "test"],
        }
    else:
        splits = _stratified_split(deduped_near, cfg)

    # Stage 6: Decontaminate train split against val + test prompts
    eval_pool = splits["val"] + splits["test"]
    clean_train, decontam_rejections = decontaminate_train_against_eval(
        splits["train"], eval_pool, ngram_size=cfg.decontamination_ngram_size
    )
    splits["train"] = clean_train
    rejections.extend(decontam_rejections)

    all_kept = splits["train"] + splits["val"] + splits["test"]
    license_counts = Counter(s.provenance.license.lower() for s in all_kept)

    report = AuditReport(
        total_raw=len(samples),
        total_kept=len(all_kept),
        dropped_license=dropped_license,
        dropped_schema_or_label=dropped_schema,
        dropped_exact_duplicate=dropped_exact,
        dropped_near_duplicate=dropped_near,
        dropped_decontamination=len(decontam_rejections),
        split_counts={k: len(v) for k, v in splits.items()},
        abstention_counts={k: sum(1 for s in v if s.should_abstain) for k, v in splits.items()},
        license_breakdown=dict(license_counts),
        rejections_sample=rejections[:50],
    )
    return splits, report
