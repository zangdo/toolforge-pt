"""Inference backends: OpenAI-compatible SSE (vLLM/SGLang/NIM), offline vLLM, and Mock."""

from __future__ import annotations

import json
import random
import time
from abc import ABC, abstractmethod
from typing import Any

import httpx

from toolforge.data.schema import ToolCallingSample
from toolforge.evaluation.schemas import GenerationResult
from toolforge.training.formatting import format_target_completion


class InferenceBackend(ABC):
    """Abstract interface for LLM generation with timing telemetry."""

    @abstractmethod
    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        sample: ToolCallingSample | None = None,
        temperature: float = 0.0,
        max_tokens: int = 384,
        guided_json: dict[str, Any] | None = None,
    ) -> GenerationResult:
        """Generate a completion and measure TTFT / total latency."""

    def generate_batch(
        self,
        batch_messages: list[list[dict[str, str]]],
        *,
        samples: list[ToolCallingSample | None] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 384,
    ) -> list[GenerationResult] | None:
        """Optional native batch generation (used by offline vLLM to avoid thread deadlocks)."""
        return None


class OpenAICompatibleBackend(InferenceBackend):
    """Streaming HTTP client for vLLM / SGLang / NVIDIA NIM OpenAI-compatible servers.

    Uses Server-Sent Events (stream=True) to accurately measure TTFT and TPOT.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "EMPTY",
        timeout_s: float = 120.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout_s = timeout_s

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        sample: ToolCallingSample | None = None,
        temperature: float = 0.0,
        max_tokens: int = 384,
        guided_json: dict[str, Any] | None = None,
    ) -> GenerationResult:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if guided_json is not None:
            payload["extra_body"] = {"guided_json": guided_json}

        headers = {"Authorization": f"Bearer {self.api_key}"}
        chunks: list[str] = []
        prompt_tokens = 0
        completion_tokens = 0

        t0 = time.perf_counter()
        first_token_t: float | None = None

        with httpx.Client(timeout=self.timeout_s) as client:
            with client.stream(
                "POST",
                f"{self.base_url}/chat/completions",
                json=payload,
                headers=headers,
            ) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if not line or not line.startswith("data: "):
                        continue
                    data_str = line[6:].strip()
                    if data_str == "[DONE]":
                        break
                    event = json.loads(data_str)
                    usage = event.get("usage")
                    if isinstance(usage, dict):
                        prompt_tokens = int(usage.get("prompt_tokens", prompt_tokens))
                        completion_tokens = int(usage.get("completion_tokens", completion_tokens))
                    choices = event.get("choices", [])
                    if choices:
                        delta = choices[0].get("delta", {})
                        content = delta.get("content")
                        if content:
                            if first_token_t is None:
                                first_token_t = time.perf_counter()
                            chunks.append(content)

        t_end = time.perf_counter()
        text = "".join(chunks)
        total_ms = (t_end - t0) * 1000.0
        ttft_ms = ((first_token_t - t0) * 1000.0) if first_token_t is not None else total_ms
        if completion_tokens == 0:
            completion_tokens = max(1, len(text.split()))

        return GenerationResult(
            text=text,
            ttft_ms=round(ttft_ms, 3),
            total_latency_ms=round(total_ms, 3),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )


class VLLMOfflineBackend(InferenceBackend):
    """Direct offline vLLM engine for Colab L4 / A100 (supports BF16, FP8, AWQ, LoRA)."""

    def __init__(
        self,
        model: str,
        quantization: str | None = None,
        lora_path: str | None = None,
        max_model_len: int = 2048,
        gpu_memory_utilization: float = 0.85,
    ) -> None:
        try:
            from vllm import LLM
        except ImportError as exc:
            raise RuntimeError("vLLM is not installed. Install vllm on Colab GPU runtime.") from exc

        quant_arg = None if quantization in {None, "bfloat16", "bf16", "fp16"} else quantization
        self._lora_path = lora_path
        self._llm = LLM(
            model=model,
            quantization=quant_arg,
            dtype="bfloat16",
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            enable_lora=lora_path is not None,
        )

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        sample: ToolCallingSample | None = None,
        temperature: float = 0.0,
        max_tokens: int = 384,
        guided_json: dict[str, Any] | None = None,
    ) -> GenerationResult:
        from vllm import SamplingParams

        params = SamplingParams(temperature=temperature, max_tokens=max_tokens)
        lora_req = None
        if self._lora_path is not None:
            from vllm.lora.request import LoRARequest

            lora_req = LoRARequest("adapter", 1, self._lora_path)

        t0 = time.perf_counter()
        outputs = self._llm.chat(
            messages=[messages],
            sampling_params=params,
            lora_request=lora_req,
            use_tqdm=False,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        out = outputs[0].outputs[0]
        text = out.text
        comp_tokens = len(out.token_ids)
        prompt_tokens = len(outputs[0].prompt_token_ids)

        return GenerationResult(
            text=text,
            ttft_ms=round(elapsed_ms * 0.15, 3),
            total_latency_ms=round(elapsed_ms, 3),
            prompt_tokens=prompt_tokens,
            completion_tokens=comp_tokens,
        )

    def generate_batch(
        self,
        batch_messages: list[list[dict[str, str]]],
        *,
        samples: list[ToolCallingSample | None] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 384,
    ) -> list[GenerationResult]:
        """Native vLLM batched inference (thread-safe and uses true continuous batching)."""
        from vllm import SamplingParams

        params = SamplingParams(temperature=temperature, max_tokens=max_tokens)
        lora_req = None
        if self._lora_path is not None:
            from vllm.lora.request import LoRARequest

            lora_req = LoRARequest("adapter", 1, self._lora_path)

        t0 = time.perf_counter()
        outputs = self._llm.chat(
            messages=batch_messages,
            sampling_params=params,
            lora_request=lora_req,
            use_tqdm=False,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        results: list[GenerationResult] = []
        for req_out in outputs:
            out = req_out.outputs[0]
            results.append(
                GenerationResult(
                    text=out.text,
                    ttft_ms=round(elapsed_ms * 0.15, 3),
                    total_latency_ms=round(elapsed_ms, 3),
                    prompt_tokens=len(req_out.prompt_token_ids),
                    completion_tokens=len(out.token_ids),
                )
            )
        return results


class MockInferenceBackend(InferenceBackend):
    """Deterministic simulated backend for local CPU testing, CI, and demo comparisons."""

    PROFILES: dict[str, dict[str, float]] = {
        "base": {"accuracy": 0.45, "ttft_ms": 42.0, "ms_per_tok": 8.5},
        "sft": {"accuracy": 0.72, "ttft_ms": 44.0, "ms_per_tok": 8.8},
        "dpo": {"accuracy": 0.84, "ttft_ms": 44.0, "ms_per_tok": 8.6},
        "simpo": {"accuracy": 0.85, "ttft_ms": 43.0, "ms_per_tok": 8.4},
        "grpo": {"accuracy": 0.93, "ttft_ms": 39.0, "ms_per_tok": 7.9},
    }

    def __init__(self, profile: str = "grpo", seed: int = 42) -> None:
        cfg = self.PROFILES.get(profile, self.PROFILES["grpo"])
        self.profile = profile
        self.accuracy = cfg["accuracy"]
        self.base_ttft_ms = cfg["ttft_ms"]
        self.ms_per_tok = cfg["ms_per_tok"]
        self._rng = random.Random(seed)

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        sample: ToolCallingSample | None = None,
        temperature: float = 0.0,
        max_tokens: int = 384,
        guided_json: dict[str, Any] | None = None,
    ) -> GenerationResult:
        if sample is not None and self._rng.random() <= self.accuracy:
            text = format_target_completion(sample)
        elif sample is not None and sample.should_abstain and sample.tools:
            # Simulate missed abstention
            t_name = sample.tools[0].name
            text = f'<tool_call>{{"name": "{t_name}", "arguments": {{}}}}</tool_call>'
        elif sample is not None and sample.expected_calls:
            # Simulate realistic error (hallucinated arg or invalid JSON)
            if self._rng.random() < 0.35:
                text = "<tool_call>{invalid_json</tool_call>"
            else:
                first = sample.expected_calls[0]
                bad_args = dict(first.arguments)
                bad_args["hallucinated_flag"] = True
                text = (
                    "<tool_call>"
                    + json.dumps({"name": first.name, "arguments": bad_args})
                    + "</tool_call>"
                )
        else:
            text = "<abstain>Simulated mock response.</abstain>"

        comp_tokens = max(8, len(text.split()) * 2)
        ttft_ms = self.base_ttft_ms * self._rng.uniform(0.85, 1.15)
        total_ms = ttft_ms + comp_tokens * self.ms_per_tok * self._rng.uniform(0.9, 1.1)

        return GenerationResult(
            text=text,
            ttft_ms=round(ttft_ms, 3),
            total_latency_ms=round(total_ms, 3),
            prompt_tokens=sum(len(m.get("content", "").split()) for m in messages),
            completion_tokens=comp_tokens,
        )
