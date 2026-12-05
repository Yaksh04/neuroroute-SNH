import pytest

from neuroroute.nodes.calculator_node import CalculatorNode, evaluate


@pytest.mark.parametrize(
    ("expression", "answer"),
    [
        ("2 + 3 * 4", 14),
        ("-(2 + 3) ** 2 + +8", -17),
        ("7 // 3 + 7 % 3", 3),
        ("2 ** -2 + 7 / 2", 3.75),
        ("3.5e2 - 0.5", 349.5),
    ],
)
def test_evaluate_arithmetic(expression: str, answer: float) -> None:
    result = CalculatorNode().run({"expression": expression}, {})

    assert result.status == "ok"
    assert result.output == str(answer)
    assert result.extra["value"] == answer
    assert result.records == []


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('math').sqrt(4)",
        "(1).__class__",
        "[1][0]",
        "[x for x in (1, 2)]",
        "True + 1",
        "x + 1",
        "2 ^ 3",
        "1; 2",
        "1 / 0",
        "2 ** (2 ** 16)",
        "1e309",
        "(-1) ** 0.5",
        "1+" * 100 + "1",
    ],
)
def test_rejects_unsafe_or_invalid_expressions(expression: str) -> None:
    with pytest.raises(ValueError):
        evaluate(expression)


def test_node_reports_unsafe_expression_as_failure() -> None:
    result = CalculatorNode().run({"expression": "abs(-1)"}, {})

    assert result.status == "parse_failed"
    assert result.output == ""
    assert result.extra["error"] == "Unsupported expression: Call"
