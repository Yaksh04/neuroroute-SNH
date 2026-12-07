import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from sys import float_info
from typing import Literal, cast

import yaml
from dotenv import dotenv_values

_TIERS = ("small", "medium", "large")
_MODEL_FIELDS = (
    "provider",
    "base_url_env",
    "api_key_env",
    "model_name",
    "price_in_per_1m",
    "price_out_per_1m",
)
_MODEL_OPTIONS = ("json_mode", "max_tokens", "reasoning_effort", "output_schema")
_DEFAULT_JSON_MODE = True
_DEFAULT_MAX_TOKENS = 512
OutputSchema = Literal["answer_first", "reasoning_first"]


class ConfigError(ValueError):
    """The model registry or local environment file could not be loaded."""


@dataclass(frozen=True)
class ModelConfig:
    provider: str
    base_url_env: str
    api_key_env: str
    model_name: str
    price_in_per_1m: float
    price_out_per_1m: float
    base_url: str | None = None
    api_key: str | None = field(default=None, repr=False)
    json_mode: bool = _DEFAULT_JSON_MODE
    max_tokens: int = _DEFAULT_MAX_TOKENS
    reasoning_effort: str | None = None
    output_schema: OutputSchema = "answer_first"


@dataclass(frozen=True)
class ModelRegistry:
    _models: dict[str, ModelConfig]
    mock: bool = False
    embedding_model: str | None = None

    def get_model(self, tier: str) -> ModelConfig:
        """Look up a model by tier. An unknown tier raises KeyError."""
        return self._models[tier]


def load_config(
    models_path: str | Path = "config/models.yaml",
    env_path: str | Path = ".env",
) -> ModelRegistry:
    """Load the registry and optional .env. Process variables take precedence."""
    try:
        document = yaml.safe_load(Path(models_path).read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise ConfigError(f"Could not load model registry at {models_path}") from exc

    root = _require_fields(document, ("models",), "registry", ("embedding_model",))
    tiers = _require_fields(root["models"], _TIERS, "models")
    try:
        environment = dotenv_values(env_path, encoding="utf-8-sig")
    except (OSError, UnicodeError) as exc:
        raise ConfigError(f"Could not load environment file at {env_path}") from exc

    models = {}
    for tier in _TIERS:
        location = f"models.{tier}"
        entry = _require_fields(tiers[tier], _MODEL_FIELDS, location, _MODEL_OPTIONS)
        base_url_env = _read_env_name(entry["base_url_env"], f"{location}.base_url_env")
        api_key_env = _read_env_name(entry["api_key_env"], f"{location}.api_key_env")
        json_mode = entry.get("json_mode", _DEFAULT_JSON_MODE)
        if not isinstance(json_mode, bool):
            raise ConfigError(f"{location}.json_mode must be a boolean")
        max_tokens = entry.get("max_tokens", _DEFAULT_MAX_TOKENS)
        if (
            isinstance(max_tokens, bool)
            or not isinstance(max_tokens, int)
            or max_tokens < 1
        ):
            raise ConfigError(f"{location}.max_tokens must be a positive integer")
        reasoning_effort = entry.get("reasoning_effort")
        output_schema = entry.get("output_schema", "answer_first")
        if output_schema not in ("answer_first", "reasoning_first"):
            raise ConfigError(
                f"{location}.output_schema must be answer_first or reasoning_first"
            )
        models[tier] = ModelConfig(
            provider=_read_text(entry["provider"], f"{location}.provider"),
            base_url_env=base_url_env,
            api_key_env=api_key_env,
            model_name=_read_text(entry["model_name"], f"{location}.model_name"),
            price_in_per_1m=_read_price(
                entry["price_in_per_1m"], f"{location}.price_in_per_1m"
            ),
            price_out_per_1m=_read_price(
                entry["price_out_per_1m"], f"{location}.price_out_per_1m"
            ),
            base_url=os.getenv(base_url_env, environment.get(base_url_env)) or None,
            api_key=os.getenv(api_key_env, environment.get(api_key_env)) or None,
            json_mode=json_mode,
            max_tokens=max_tokens,
            reasoning_effort=(
                None
                if reasoning_effort is None
                else _read_text(reasoning_effort, f"{location}.reasoning_effort")
            ),
            output_schema=cast(OutputSchema, output_schema),
        )
    embedding_model = (
        _read_text(root["embedding_model"], "embedding_model")
        if "embedding_model" in root
        else None
    )
    return ModelRegistry(
        models,
        mock=environment.get("NEUROROUTE_MOCK") == "1",
        embedding_model=embedding_model,
    )


def _require_fields(
    value: object,
    required: tuple[str, ...],
    location: str,
    optional: tuple[str, ...] = (),
) -> dict[str, object]:
    if not isinstance(value, dict) or not set(required) <= value.keys() <= set(
        required + optional
    ):
        raise ConfigError(f"{location} must have these fields: {', '.join(required)}")
    return value


def _read_text(value: object, location: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{location} must be a non-empty string")
    return value.strip()


def _read_env_name(value: object, location: str) -> str:
    name = _read_text(value, location)
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
        raise ConfigError(f"{location} must be an environment variable name")
    return name


def _read_price(value: object, location: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not 0 <= value <= float_info.max
    ):
        raise ConfigError(f"{location} must be a finite, non-negative number")
    return float(value)
