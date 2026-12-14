from dataclasses import dataclass
from typing import Any, Protocol, Iterable
from ..core import ReasoningTask

@dataclass(frozen=True)
class BenchmarkExample:
    task: ReasoningTask
    grading_reference: Any

class DatasetAdapter(Protocol):
    name: str
    def load(self, split='test', limit=None, seed=42) -> Iterable[BenchmarkExample]: ...
    def manifest(self) -> dict: ...
