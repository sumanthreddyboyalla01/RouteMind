"""Dataset loading and task-specific automated evaluation engine."""

from backend.evaluation.dataset import (
    BenchmarkItem,
    DatasetValidationReport,
    DifficultyLevel,
    EvaluationMethod,
    TaskCategory,
    load_benchmark_dataset,
    summarize_dataset,
)
from backend.evaluation.evaluator import (
    EvaluationResult,
    EvaluationStatus,
    evaluate_response,
)

__all__ = [
    "BenchmarkItem",
    "DatasetValidationReport",
    "DifficultyLevel",
    "EvaluationMethod",
    "EvaluationResult",
    "EvaluationStatus",
    "TaskCategory",
    "evaluate_response",
    "load_benchmark_dataset",
    "summarize_dataset",
]
