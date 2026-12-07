import os
from pathlib import Path

import pytest
import yaml

from neuroroute.config import ConfigError, load_config
from neuroroute.cost import compute_cost

ModelDocument = dict[str, dict[str, dict[str, object]]]


@pytest.fixture
def model_document() -> ModelDocument:
    input_prices = {"small": 2.0, "medium": 4.0, "large": 8.0}
    return {
        "models": {
            tier: {
                "provider": "test-provider",
                "base_url_env": "TEST_NEUROROUTE_BASE_URL",
                "api_key_env": "TEST_NEUROROUTE_API_KEY",
                "model_name": f"test-{tier}",
                "price_in_per_1m": price,
                "price_out_per_1m": 3 * price,
            }
            for tier, price in input_prices.items()
        }
    }


@pytest.fixture
def models_path(tmp_path: Path, model_document: ModelDocument) -> Path:
    path = tmp_path / "models.yaml"
    path.write_text(yaml.safe_dump(model_document), encoding="utf-8")
    return path


def test_load_config_reads_tiers_and_local_environment(
    models_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_path = tmp_path / ".env"
    env_path.write_text(
        "TEST_NEUROROUTE_BASE_URL=https://file.invalid\n"
        'TEST_NEUROROUTE_API_KEY="test key from file"\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("TEST_NEUROROUTE_BASE_URL", "https://process.invalid")
    monkeypatch.delenv("TEST_NEUROROUTE_API_KEY", raising=False)

    registry = load_config(models_path, env_path)
    model = registry.get_model("small")

    assert model.provider == "test-provider"
    assert model.model_name == "test-small"
    assert model.base_url == "https://process.invalid"
    assert model.api_key == "test key from file"
    assert "test key from file" not in repr(model)
    assert os.getenv("TEST_NEUROROUTE_API_KEY") is None
    assert registry.get_model("medium").model_name == "test-medium"
    assert registry.get_model("large").model_name == "test-large"
    with pytest.raises(KeyError, match="other"):
        registry.get_model("other")


def test_load_config_allows_missing_env_file(
    models_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("TEST_NEUROROUTE_BASE_URL", raising=False)
    monkeypatch.delenv("TEST_NEUROROUTE_API_KEY", raising=False)

    model = load_config(models_path, tmp_path / ".env").get_model("small")

    assert model.base_url is None
    assert model.api_key is None


def test_load_config_reads_optional_generation_settings(
    models_path: Path, tmp_path: Path, model_document: ModelDocument
) -> None:
    model_document["models"]["small"].update(
        json_mode=False,
        max_tokens=2048,
        reasoning_effort="low",
        output_schema="reasoning_first",
    )
    model_document["models"]["medium"]["reasoning_effort"] = None
    models_path.write_text(yaml.safe_dump(model_document), encoding="utf-8")

    registry = load_config(models_path, tmp_path / ".env")
    small = registry.get_model("small")
    medium = registry.get_model("medium")
    assert (small.json_mode, small.max_tokens, small.reasoning_effort) == (
        False,
        2048,
        "low",
    )
    assert (medium.json_mode, medium.max_tokens, medium.reasoning_effort) == (
        True,
        512,
        None,
    )
    assert small.output_schema == "reasoning_first"
    assert medium.output_schema == "answer_first"


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("json_mode", "false"),
        ("max_tokens", True),
        ("max_tokens", 0),
        ("reasoning_effort", " "),
        ("output_schema", "answer_only"),
        ("output_schema", None),
    ],
)
def test_load_config_rejects_invalid_generation_settings(
    models_path: Path,
    tmp_path: Path,
    model_document: ModelDocument,
    option: str,
    value: object,
) -> None:
    model_document["models"]["small"][option] = value
    models_path.write_text(yaml.safe_dump(model_document), encoding="utf-8")

    with pytest.raises(ConfigError, match=rf"models\.small\.{option}"):
        load_config(models_path, tmp_path / ".env")


def test_default_registry_loads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(Path(__file__).resolve().parents[1])

    registry = load_config(env_path=tmp_path / ".env")

    assert all(
        registry.get_model(tier).model_name for tier in ("small", "medium", "large")
    )
    assert registry.get_model("large").output_schema == "reasoning_first"
    assert registry.get_model("large").max_tokens >= 1024
    assert all(
        registry.get_model(tier).output_schema == "answer_first"
        for tier in ("small", "medium")
    )


@pytest.mark.parametrize("price", [-1, float("inf"), float("nan"), True, "2.0"])
def test_load_config_rejects_invalid_price(
    models_path: Path, tmp_path: Path, model_document: ModelDocument, price: object
) -> None:
    model_document["models"]["small"]["price_in_per_1m"] = price
    models_path.write_text(yaml.safe_dump(model_document), encoding="utf-8")

    with pytest.raises(ConfigError, match=r"models\.small\.price_in_per_1m"):
        load_config(models_path, tmp_path / ".env")


def test_load_config_requires_all_tiers(
    models_path: Path, tmp_path: Path, model_document: ModelDocument
) -> None:
    del model_document["models"]["large"]
    models_path.write_text(yaml.safe_dump(model_document), encoding="utf-8")

    with pytest.raises(ConfigError, match="small, medium, large"):
        load_config(models_path, tmp_path / ".env")


def test_load_config_rejects_invalid_env_name(
    models_path: Path, tmp_path: Path, model_document: ModelDocument
) -> None:
    model_document["models"]["medium"]["api_key_env"] = "invalid-name"
    models_path.write_text(yaml.safe_dump(model_document), encoding="utf-8")

    with pytest.raises(ConfigError, match=r"models\.medium\.api_key_env"):
        load_config(models_path, tmp_path / ".env")


def test_load_config_reports_malformed_yaml(models_path: Path, tmp_path: Path) -> None:
    models_path.write_text("models: [\n", encoding="utf-8")

    with pytest.raises(ConfigError, match="Could not load model registry"):
        load_config(models_path, tmp_path / ".env")


@pytest.mark.parametrize(
    ("tokens_in", "tokens_out", "expected"),
    [
        (250_000, 500_000, 3.5),
        (1_000_000, 0, 2.0),
        (0, 1_000_000, 6.0),
        (1, 1, 0.000008),
        (0, 0, 0.0),
    ],
)
def test_compute_cost_uses_input_and_output_rates(
    models_path: Path, tmp_path: Path, tokens_in: int, tokens_out: int, expected: float
) -> None:
    model = load_config(models_path, tmp_path / ".env").get_model("small")

    assert compute_cost(tokens_in, tokens_out, model) == pytest.approx(expected)


@pytest.mark.parametrize(("tokens_in", "tokens_out"), [(-1, 0), (0, -1), (True, 0)])
def test_compute_cost_rejects_invalid_token_counts(
    models_path: Path, tmp_path: Path, tokens_in: int, tokens_out: int
) -> None:
    model = load_config(models_path, tmp_path / ".env").get_model("small")

    with pytest.raises(ValueError, match="non-negative integer"):
        compute_cost(tokens_in, tokens_out, model)
