"""Tests for the benchmark registry."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation.benchmarks import (
    LIGHTEVAL_TASKS,
    SUPPORTED_BENCHMARKS,
    get_lighteval_tasks,
    register_lighteval_task,
)


def test_default_benchmarks_registered():
    """All expected default benchmarks should be registered."""
    expected = {"math_500", "aime24", "aime25", "gpqa", "lcb", "lcb_v4"}
    assert expected == set(SUPPORTED_BENCHMARKS)


def test_task_format():
    """Each task string should follow the lighteval pipe-delimited format."""
    for name, task_str in LIGHTEVAL_TASKS.items():
        for part in task_str.split(","):
            segments = part.split("|")
            assert len(segments) == 4, f"Task {name} has malformed part: {part}"
            assert segments[0] in ("lighteval", "extended")


def test_register_custom_task():
    """Custom tasks can be registered dynamically."""
    custom = {}
    register_lighteval_task(custom, "lighteval", "my_bench", "custom_task", 5)
    assert "my_bench" in custom
    assert custom["my_bench"] == "lighteval|custom_task|5|0"


def test_register_multi_task():
    """Comma-separated task lists should produce multiple pipe-delimited entries."""
    custom = {}
    register_lighteval_task(custom, "extended", "multi", "task_a,task_b", 0)
    parts = custom["multi"].split(",")
    assert len(parts) == 2
    assert parts[0] == "extended|task_a|0|0"
    assert parts[1] == "extended|task_b|0|0"


def test_get_lighteval_tasks_returns_list():
    """get_lighteval_tasks should return a plain list of strings."""
    tasks = get_lighteval_tasks()
    assert isinstance(tasks, list)
    assert all(isinstance(t, str) for t in tasks)
