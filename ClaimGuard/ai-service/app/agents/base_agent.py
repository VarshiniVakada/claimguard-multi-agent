"""Shared contract for local, bounded agent execution."""
from abc import ABC, abstractmethod
from typing import Generic, TypeVar

from pydantic import BaseModel

Input = TypeVar("Input", bound=BaseModel)
Output = TypeVar("Output", bound=BaseModel)


class AgentInputError(ValueError):
    """An explicitly recognized request limit, not an inference failure."""


class BaseAgent(ABC, Generic[Input, Output]):
    name: str
    objective: str
    tools: tuple[str, ...]
    input_model: type[Input]
    output_model: type[Output]

    def run(self, request: Input) -> Output:
        if not isinstance(request, self.input_model):
            raise TypeError("Unexpected agent input contract.")
        result = self.execute(request)
        if not isinstance(result, self.output_model):
            raise TypeError("Unexpected agent output contract.")
        return result

    @abstractmethod
    def execute(self, request: Input) -> Output:
        """Perform one stage and return its typed output."""
