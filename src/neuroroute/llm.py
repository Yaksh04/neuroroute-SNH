import json
import os
from collections.abc import Sequence
from dataclasses import replace
from time import perf_counter, sleep

from openai import APIConnectionError, APIStatusError, OpenAI, omit
from openai.types.chat import ChatCompletionMessageParam

from .cache import DiskCache, make_cache_key
from .config import ConfigError, ModelConfig, ModelRegistry
from .cost import compute_cost
from .types import CallRecord

_MAX_ATTEMPTS = 4


class MockLLMClient:
    """Supply deterministic text and token counts to the shared wrapper."""

    def complete(
        self,
        request_key: str,
        messages: Sequence[ChatCompletionMessageParam],
        max_tokens: int,
        json_mode: bool,
    ) -> tuple[str, int, int]:
        text = f"Mock response {request_key[:12]}"
        if json_mode:
            text = json.dumps({"answer": text, "confidence": 0.75})
        tokens_in = max(1, len(json.dumps(list(messages))) // 4)
        tokens_out = min(max_tokens, max(1, len(text) // 4))
        return text, tokens_in, tokens_out


class LLMClient:
    def __init__(self, registry: ModelRegistry, cache: DiskCache | None = None) -> None:
        self._registry = registry
        self._cache = cache if cache is not None else DiskCache()
        mock_setting = os.getenv("NEUROROUTE_MOCK")
        use_mock = registry.mock if mock_setting is None else mock_setting == "1"
        self._mock = MockLLMClient() if use_mock else None

    def generate(
        self,
        tier: str,
        messages: Sequence[ChatCompletionMessageParam],
        temperature: float,
        max_tokens: int,
        json_mode: bool = False,
    ) -> tuple[str, CallRecord]:
        if (
            isinstance(max_tokens, bool)
            or not isinstance(max_tokens, int)
            or max_tokens < 1
        ):
            raise ValueError("max_tokens must be a positive integer")

        model = self._registry.get_model(tier)
        messages = list(messages)
        key = make_cache_key(
            (model.provider, model.base_url, model.model_name),
            messages,
            float(temperature),
            max_tokens,
            json_mode,
            self._mock is not None,
        )
        cached = self._cache.get(key)
        if cached is not None:
            text, record = cached
            return text, replace(record, cached=True)

        start = perf_counter()
        if self._mock is not None:
            text, tokens_in, tokens_out = self._mock.complete(
                key, messages, max_tokens, json_mode
            )
        else:
            text, tokens_in, tokens_out = _complete(
                model, messages, temperature, max_tokens, json_mode
            )
        record = CallRecord(
            node="llm",
            model=model.model_name,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            latency_s=perf_counter() - start,
            cost_usd=compute_cost(tokens_in, tokens_out, model),
        )
        self._cache.put(key, text, record)
        return text, record


def _complete(
    model: ModelConfig,
    messages: Sequence[ChatCompletionMessageParam],
    temperature: float,
    max_tokens: int,
    json_mode: bool,
) -> tuple[str, int, int]:
    if not model.base_url or not model.api_key:
        raise ConfigError(
            f"Live model {model.model_name!r} requires {model.base_url_env} "
            f"and {model.api_key_env}"
        )

    with OpenAI(
        base_url=model.base_url, api_key=model.api_key, max_retries=0, timeout=30.0
    ) as client:
        for attempt in range(_MAX_ATTEMPTS):
            try:
                response = client.chat.completions.create(
                    model=model.model_name,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    response_format={"type": "json_object"} if json_mode else omit,
                )
                break
            except (APIConnectionError, APIStatusError) as error:
                if attempt == _MAX_ATTEMPTS - 1 or not _is_transient(error):
                    raise
                sleep(2**attempt)

    if response.usage is None:
        raise ValueError("The model response did not include token usage")
    if not response.choices or response.choices[0].message.content is None:
        raise ValueError("The model response did not include text")
    return (
        response.choices[0].message.content,
        response.usage.prompt_tokens,
        response.usage.completion_tokens,
    )


def _is_transient(error: APIConnectionError | APIStatusError) -> bool:
    if isinstance(error, APIConnectionError):
        return True
    return error.status_code in {408, 409, 429} or 500 <= error.status_code < 600
