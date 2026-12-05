from typing import Protocol

from ..types import NodeResult


class Node(Protocol):
    def run(self, inputs: dict[str, object], context: dict[str, object]) -> NodeResult:
        """Execute the node with its inputs and runtime context."""
        ...


def question_prompt(inputs: dict[str, object], context: dict[str, object]) -> str:
    question = inputs.get("question")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("inputs['question'] must be a non-empty string")

    passages = context.get("passages", ())
    if not isinstance(passages, (list, tuple)) or not all(
        isinstance(passage, str) for passage in passages
    ):
        raise ValueError("context['passages'] must be a list or tuple of strings")

    prompt = f"Question:\n{question.strip()}"
    if passages:
        prompt += "\n\nContext passages:\n" + "\n\n".join(passages)
    return prompt
