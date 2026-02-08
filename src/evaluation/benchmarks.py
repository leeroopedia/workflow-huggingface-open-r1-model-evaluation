"""Benchmark registry for LightEval evaluation tasks.

Maintains a mapping of benchmark names to LightEval-formatted task strings.
Pre-registers the standard reasoning benchmarks used to evaluate models
against DeepSeek-R1 baselines.

Supported benchmarks:
    - math_500: MATH-500 general mathematics (4 responses per query)
    - aime24:   AIME 2024 competition math (64 responses per query)
    - aime25:   AIME 2025 competition math (64 responses per query)
    - gpqa:     GPQA Diamond graduate-level science (8 responses per query)
    - lcb:      LiveCodeBench code generation (16 responses per query)
    - lcb_v4:   LiveCodeBench v4 code generation (16 responses per query)
"""

from typing import Dict


def register_lighteval_task(
    configs: Dict[str, str],
    eval_suite: str,
    task_name: str,
    task_list: str,
    num_fewshot: int = 0,
) -> None:
    """Register a LightEval task configuration in the benchmark registry.

    Core tasks reference the LightEval tasks table. Custom tasks from
    the ``extended`` suite use scripts in ``scripts/evaluation/``.

    Args:
        configs: Dictionary to store the task configuration.
        eval_suite: Evaluation suite name (``"lighteval"`` or ``"extended"``).
        task_name: Short benchmark key used in CLI arguments.
        task_list: Comma-separated list of task identifiers within the suite.
        num_fewshot: Number of few-shot examples. Defaults to 0.
    """
    task_list = ",".join(
        f"{eval_suite}|{task}|{num_fewshot}|0" for task in task_list.split(",")
    )
    configs[task_name] = task_list


# ---------------------------------------------------------------------------
# Pre-registered benchmark tasks
# ---------------------------------------------------------------------------

LIGHTEVAL_TASKS: Dict[str, str] = {}

register_lighteval_task(LIGHTEVAL_TASKS, "lighteval", "math_500", "math_500", 0)
register_lighteval_task(LIGHTEVAL_TASKS, "lighteval", "aime24", "aime24", 0)
register_lighteval_task(LIGHTEVAL_TASKS, "lighteval", "aime25", "aime25", 0)
register_lighteval_task(LIGHTEVAL_TASKS, "lighteval", "gpqa", "gpqa:diamond", 0)
register_lighteval_task(LIGHTEVAL_TASKS, "extended", "lcb", "lcb:codegeneration", 0)
register_lighteval_task(LIGHTEVAL_TASKS, "extended", "lcb_v4", "lcb:codegeneration_v4", 0)


def get_lighteval_tasks() -> list[str]:
    """Return all registered benchmark names."""
    return list(LIGHTEVAL_TASKS.keys())


SUPPORTED_BENCHMARKS: list[str] = get_lighteval_tasks()
