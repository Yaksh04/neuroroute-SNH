from typing import Protocol

from ..types import NodeResult


class Node(Protocol):
    def run(self, inputs: dict[str, object], context: dict[str, object]) -> NodeResult:
        """Execute the node with its inputs and runtime context."""
        ...
