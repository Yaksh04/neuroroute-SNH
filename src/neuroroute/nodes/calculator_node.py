import ast
import operator

from ..types import NodeResult
from .base import Node

_BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPERATORS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_MAX_MAGNITUDE = 10**100
_MAX_EXPONENT = 100
_MAX_EXPRESSION_LENGTH = 512
_MAX_AST_NODES = 64


class CalculatorNode(Node):
    def run(self, inputs: dict[str, object], context: dict[str, object]) -> NodeResult:
        """Evaluate the arithmetic string in inputs['expression']."""
        expression = inputs.get("expression")
        if not isinstance(expression, str):
            return NodeResult(
                "",
                status="parse_failed",
                extra={"error": "Expected an expression string"},
            )
        try:
            value = evaluate(expression)
        except ValueError as error:
            return NodeResult("", status="parse_failed", extra={"error": str(error)})
        return NodeResult(str(value), extra={"value": value})


def evaluate(expression: str) -> int | float:
    """Evaluate numeric literals and bounded arithmetic using a Python AST."""
    expression = expression.strip()
    if not expression or len(expression) > _MAX_EXPRESSION_LENGTH:
        raise ValueError(
            f"Expression must contain 1 to {_MAX_EXPRESSION_LENGTH} characters"
        )
    try:
        tree = ast.parse(expression, mode="eval")
    except (SyntaxError, RecursionError) as error:
        raise ValueError("Invalid arithmetic expression") from error
    if sum(1 for _ in ast.walk(tree)) > _MAX_AST_NODES:
        raise ValueError("Expression is too complex")
    try:
        return _evaluate_node(tree.body)
    except ArithmeticError as error:
        raise ValueError("Arithmetic operation is undefined or out of range") from error


def _evaluate_node(node: ast.expr) -> int | float:
    if isinstance(node, ast.Constant):
        return _checked_number(node.value)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
        operand = _evaluate_node(node.operand)
        return _checked_number(_UNARY_OPERATORS[type(node.op)](operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
        left = _evaluate_node(node.left)
        right = _evaluate_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_EXPONENT:
            raise ValueError(f"Exponent magnitude exceeds {_MAX_EXPONENT}")
        return _checked_number(_BINARY_OPERATORS[type(node.op)](left, right))
    raise ValueError(f"Unsupported expression: {type(node).__name__}")


def _checked_number(value: object) -> int | float:
    if (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and -_MAX_MAGNITUDE <= value <= _MAX_MAGNITUDE
    ):
        return value
    raise ValueError(
        "Arithmetic values must be real numbers within the supported range"
    )
