import json
import os
from collections.abc import Sequence
from dataclasses import dataclass, replace
from time import perf_counter, sleep

from openai import APIConnectionError, APIError, APIStatusError, OpenAI, omit
from openai.types.chat import ChatCompletionMessageParam
from openai.types.shared_params import (
    ResponseFormatJSONObject,
    ResponseFormatJSONSchema,
)

from .cache import DiskCache, make_cache_key
from .config import ConfigError, ModelConfig, ModelRegistry
from .cost import compute_cost
from .types import CallRecord, CallStatus

_MAX_ATTEMPTS = 4


@dataclass(frozen=True)
class _Completion:
    text: str = ""
    tokens_in: int | None = None
    tokens_out: int | None = None
    status: CallStatus = "ok"
    finish_reason: str | None = None
    status_code: int | None = None
    error_code: str | None = None
    retry_count: int = 0
    backoff_seconds: float = 0.0
    request_seconds: float | None = None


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
        system_prompt = "\n".join(
            str(message.get("content"))
            for message in messages
            if message["role"] == "system"
        )
        if '"difficulty"' in system_prompt and '"needs_retrieval"' in system_prompt:
            text = json.dumps(
                {
                    "difficulty": 0.3,
                    "risk": "low",
                    "needs_retrieval": False,
                    "needs_tool": False,
                    "modality": "text",
                    "rationale": "Mock estimate for a short text query.",
                }
            )
        elif '"verdict" and "confidence"' in system_prompt:
            text = json.dumps({"verdict": "unsure", "confidence": 0.5})
        elif '"reasoning", "answer", and "confidence" keys' in system_prompt:
            text = json.dumps(
                {"reasoning": "Mock reasoning.", "answer": text, "confidence": 0.75}
            )
        elif json_mode or "JSON object" in system_prompt:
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

    def get_model(self, tier: str) -> ModelConfig:
        return self._registry.get_model(tier)

    def generate(
        self,
        tier: str,
        messages: Sequence[ChatCompletionMessageParam],
        temperature: float,
        max_tokens: int,
        json_mode: bool = False,
        *,
        response_schema: ResponseFormatJSONSchema | None = None,
        use_cache: bool = True,
    ) -> tuple[str, CallRecord]:
        if (
            isinstance(max_tokens, bool)
            or not isinstance(max_tokens, int)
            or max_tokens < 1
        ):
            raise ValueError("max_tokens must be a positive integer")

        model = self.get_model(tier)
        messages = list(messages)
        model_key: tuple[str | None, ...] = (
            model.provider,
            model.base_url,
            model.model_name,
        )
        if model.reasoning_effort is not None:
            model_key += (model.reasoning_effort,)
        request_options: tuple[object, ...] = (
            model_key,
            messages,
            float(temperature),
            max_tokens,
            json_mode,
            self._mock is not None,
        )
        if response_schema is not None:
            request_options += (response_schema,)
        key = make_cache_key(*request_options)
        cached = self._cache.get(key) if use_cache else None
        if cached is not None:
            text, record = cached
            return text, replace(record, cached=True)

        start = perf_counter()
        try:
            if self._mock is not None:
                text, tokens_in, tokens_out = self._mock.complete(
                    key, messages, max_tokens, json_mode or response_schema is not None
                )
                completion = _Completion(
                    text, tokens_in, tokens_out, finish_reason="stop"
                )
            else:
                completion = _complete(
                    model, messages, temperature, max_tokens, json_mode, response_schema
                )
        except APIError as error:
            completion = _failed_completion(error)

        elapsed = perf_counter() - start
        record = CallRecord(
            node="llm",
            model=model.model_name,
            tokens_in=completion.tokens_in,
            tokens_out=completion.tokens_out,
            latency_s=elapsed,
            cost_usd=compute_cost(
                completion.tokens_in or 0, completion.tokens_out or 0, model
            ),
            status=completion.status,
            finish_reason=completion.finish_reason,
            raw_failure_text=(completion.text or None)
            if completion.status == "parse_failed"
            else None,
            status_code=completion.status_code,
            error_code=completion.error_code,
            prompt_tokens=completion.tokens_in,
            completion_tokens=completion.tokens_out,
            retry_count=completion.retry_count,
            backoff_seconds=completion.backoff_seconds,
            request_seconds=elapsed
            if self._mock is not None and completion.status == "ok"
            else completion.request_seconds,
        )
        if use_cache and record.status == "ok":
            self._cache.put(key, completion.text, record)
        return completion.text, record


def _complete(
    model: ModelConfig,
    messages: Sequence[ChatCompletionMessageParam],
    temperature: float,
    max_tokens: int,
    json_mode: bool,
    response_schema: ResponseFormatJSONSchema | None,
) -> _Completion:
    if not model.base_url or not model.api_key:
        raise ConfigError(
            f"Live model {model.model_name!r} requires {model.base_url_env} "
            f"and {model.api_key_env}"
        )

    effort = (
        {"reasoning_effort": model.reasoning_effort}
        if model.reasoning_effort is not None
        else None
    )
    provider_format: ResponseFormatJSONObject | ResponseFormatJSONSchema | None = (
        response_schema
    )
    if provider_format is None and json_mode:
        provider_format = {"type": "json_object"}
    backoff_seconds = 0.0
    with OpenAI(
        base_url=model.base_url, api_key=model.api_key, max_retries=0, timeout=30.0
    ) as client:
        for attempt in range(_MAX_ATTEMPTS):
            request_start = perf_counter()
            try:
                response = client.chat.completions.create(
                    model=model.model_name,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    response_format=provider_format
                    if provider_format is not None
                    else omit,
                    extra_body=effort,
                )
            except APIError as error:
                if attempt == _MAX_ATTEMPTS - 1 or not _is_transient(error):
                    return replace(
                        _failed_completion(error),
                        retry_count=attempt,
                        backoff_seconds=backoff_seconds,
                    )
                sleep_start = perf_counter()
                sleep(2**attempt)
                backoff_seconds += perf_counter() - sleep_start
            else:
                request_seconds = perf_counter() - request_start
                break

    usage = response.usage
    tokens_in = _token_count(usage.prompt_tokens) if usage is not None else None
    tokens_out = _token_count(usage.completion_tokens) if usage is not None else None
    if not response.choices:
        return _Completion(
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            status="api_error",
            retry_count=attempt,
            backoff_seconds=backoff_seconds,
            request_seconds=request_seconds,
        )

    choice = response.choices[0]
    content = choice.message.content
    text = content if isinstance(content, str) else ""
    return _Completion(
        text=text,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        status="ok" if text.strip() else "parse_failed",
        finish_reason=choice.finish_reason,
        retry_count=attempt,
        backoff_seconds=backoff_seconds,
        request_seconds=request_seconds,
    )


def _failed_completion(error: APIError) -> _Completion:
    body = error.body if isinstance(error.body, dict) else {}
    payload = body
    status_code = None
    if isinstance(error, APIStatusError):
        status_code = error.status_code
        try:
            response_body = error.response.json()
        except ValueError:
            pass
        else:
            if isinstance(response_body, dict):
                payload = response_body

    details = payload.get("error")
    details = details if isinstance(details, dict) else body
    code = details.get("code") or error.code
    parse_failed = status_code == 400 and code == "json_validate_failed"
    failed_text = details.get("failed_generation", payload.get("failed_generation"))
    finish_reason = details.get("finish_reason") or payload.get("finish_reason")
    usage = payload.get("usage") or details.get("usage")
    usage = usage if isinstance(usage, dict) else {}
    return _Completion(
        text=failed_text if parse_failed and isinstance(failed_text, str) else "",
        tokens_in=_token_count(usage.get("prompt_tokens")),
        tokens_out=_token_count(usage.get("completion_tokens")),
        status="parse_failed" if parse_failed else "api_error",
        finish_reason=finish_reason if isinstance(finish_reason, str) else None,
        status_code=status_code,
        error_code=code if isinstance(code, str) else None,
    )


def _token_count(value: object) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return None


def _is_transient(error: APIError) -> bool:
    if isinstance(error, APIConnectionError):
        return True
    return isinstance(error, APIStatusError) and (
        error.status_code in {408, 409, 429} or 500 <= error.status_code < 600
    )
