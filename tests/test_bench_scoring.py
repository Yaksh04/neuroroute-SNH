from pathlib import Path
from unittest.mock import Mock

import pytest

from bench.scoring import score_prediction
from neuroroute.cache import DiskCache
from neuroroute.config import load_config
from neuroroute.llm import LLMClient, MockLLMClient
from neuroroute.types import CallStatus


@pytest.mark.parametrize(
    ("prediction", "gold", "correct"),
    [
        ("The answer is (b).", "B", True),
        ("D then C", "C", False),
        ("Choose C.", "c", True),
        ("Definitely", "D", False),
        (" E ", "A", False),
        ("1", "1", True),
        ("A", "1", True),
        ("B", "1", False),
        ("3", "C", True),
    ],
)
def test_letter_scorer(prediction: str, gold: str, correct: bool) -> None:
    score = score_prediction(prediction, gold, "letter")
    assert (score.correct, score.method) == (correct, "letter")


@pytest.mark.parametrize(
    ("prediction", "gold", "correct"),
    [
        ("Start with 2, then pay $1,025.50.", "1025.5", True),
        ("The net total was -£42.75.", "-42.75", True),
        ("It was €−1,200.", "-1200", True),
        ("Answer = .5", "0.5", True),
        ("We got 6.2499999", "6.25", True),
        ("We got 6.2499", "6.25", False),
        ("First I got 6.25. Final: 8.", "6.25", False),
        ("An invalid thousands group: 1,23", "23", False),
        ("Unclear", "10", False),
    ],
)
def test_numeric_scorer(prediction: str, gold: str, correct: bool) -> None:
    score = score_prediction(prediction, gold, "numeric")
    assert (score.correct, score.method) == (correct, "numeric")


@pytest.mark.parametrize(
    ("prediction", "gold", "method"),
    [
        ("The PARIS!", "Paris", "text_exact"),
        ("It happened in New York City.", "New York", "text_contains"),
        ("green dark blue", "dark blue green", "text_f1"),
        ("James blue", "dark blue green", "text_no_match"),
        ("Iranian", "Iran", "text_no_match"),
        (" ", "Paris", "text_no_match"),
    ],
)
def test_text_scorer(prediction: str, gold: str, method: str) -> None:
    score = score_prediction(prediction, gold, "text")
    assert score.method == method
    assert score.correct == (method != "text_no_match")


@pytest.mark.parametrize("status", ["parse_failed", "api_error"])
def test_failed_run_cannot_score_as_correct(status: CallStatus) -> None:
    judge = Mock()
    score = score_prediction("Paris", "Paris", "text", status=status, judge=judge)
    assert (score.correct, score.method) == (False, status)
    judge.generate.assert_not_called()


def test_judge_only_sees_text_misses_and_uses_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NEUROROUTE_MOCK", "1")
    complete = Mock(return_value=('{"correct":true}', 20, 4))
    monkeypatch.setattr(MockLLMClient, "complete", complete)
    client = LLMClient(
        load_config(env_path=tmp_path / ".env"), DiskCache(tmp_path / "judge.sqlite3")
    )
    assert (
        score_prediction("Paris!", "Paris", "text", judge=client).method == "text_exact"
    )
    assert not score_prediction("B", "A", "letter", judge=client).correct
    first = score_prediction(
        "six years", "72 months", "text", question="How long?", judge=client
    )
    second = score_prediction(
        "six years", "72 months", "text", question="How long?", judge=client
    )
    assert first.correct and first.method == "judge" and first.judge_record is not None
    assert first.judge_record.model == client.get_model("large").model_name
    assert second.judge_record is not None and second.judge_record.cached
    complete.assert_called_once()
