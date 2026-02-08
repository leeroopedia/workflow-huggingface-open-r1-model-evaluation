"""Evaluation core: benchmark registry, job execution, and result analysis."""

from .benchmarks import (
    LIGHTEVAL_TASKS,
    SUPPORTED_BENCHMARKS,
    get_lighteval_tasks,
    register_lighteval_task,
)
from .runner import run_benchmark_jobs, run_lighteval_job

__all__ = [
    "LIGHTEVAL_TASKS",
    "SUPPORTED_BENCHMARKS",
    "get_lighteval_tasks",
    "register_lighteval_task",
    "run_benchmark_jobs",
    "run_lighteval_job",
]
