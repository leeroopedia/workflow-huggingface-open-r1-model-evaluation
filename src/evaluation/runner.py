"""Evaluation job execution via LightEval CLI.

Provides two execution modes:

1. **Local CLI** (default): Runs ``lighteval vllm`` directly on the current
   machine.  Suitable for single-node evaluation with one or more GPUs.

2. **Slurm submission**: When a Slurm cluster is detected, jobs are submitted
   via ``sbatch`` so evaluation can run asynchronously on dedicated GPU nodes.

The main entry points are :func:`run_lighteval_job` (single benchmark) and
:func:`run_benchmark_jobs` (batch of benchmarks).
"""

import base64
import logging
import os
import subprocess
from typing import Optional

from .benchmarks import LIGHTEVAL_TASKS, get_lighteval_tasks

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Slurm helpers
# ---------------------------------------------------------------------------

user_home_directory = os.path.expanduser("~")

VLLM_SLURM_PREFIX = [
    "env",
    "-i",
    "bash",
    "-c",
    f"for f in /etc/profile.d/*.sh; do source $f; done; export HOME={user_home_directory}; sbatch ",
]


def is_slurm_available() -> bool:
    """Return ``True`` if a Slurm queueing system is reachable."""
    try:
        subprocess.run(
            ["sinfo"], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
        return True
    except FileNotFoundError:
        return False


# ---------------------------------------------------------------------------
# Local (non-Slurm) LightEval execution
# ---------------------------------------------------------------------------


def _build_lighteval_command(
    task_list: str,
    model_name: str,
    model_revision: str = "main",
    tensor_parallel: bool = False,
    data_parallel_size: int = 1,
    num_gpus: int = 1,
    trust_remote_code: bool = False,
    system_prompt: Optional[str] = None,
    max_model_length: int = 32768,
    max_new_tokens: int = 32768,
    temperature: float = 0.6,
    top_p: float = 0.95,
    gpu_memory_utilization: float = 0.8,
    output_dir: str = "data/evals",
) -> list[str]:
    """Build the ``lighteval vllm`` CLI command for local execution.

    Args:
        task_list: LightEval-formatted task string.
        model_name: HuggingFace model ID or local path.
        model_revision: Model revision / branch.
        tensor_parallel: Enable tensor parallelism for large models.
        data_parallel_size: Number of data-parallel replicas.
        num_gpus: Number of GPUs for tensor parallelism.
        trust_remote_code: Trust remote code in model config.
        system_prompt: Optional system prompt prepended to inputs.
        max_model_length: Maximum context length for vLLM.
        max_new_tokens: Maximum generation tokens.
        temperature: Sampling temperature.
        top_p: Top-p sampling threshold.
        gpu_memory_utilization: Fraction of GPU memory for vLLM.
        output_dir: Directory for evaluation results.

    Returns:
        Command as a list of strings suitable for :func:`subprocess.run`.
    """
    cmd = [
        "lighteval",
        "vllm",
        f"--model_args=pretrained={model_name},revision={model_revision},dtype=bfloat16,"
        f"max_model_length={max_model_length},gpu_memory_utilization={gpu_memory_utilization},"
        f"trust_remote_code={str(trust_remote_code).lower()}",
        f"--tasks={task_list}",
        f"--output_dir={output_dir}",
        "--use_chat_template",
    ]

    if tensor_parallel:
        cmd.append(f"--tensor_parallel_size={num_gpus}")

    if data_parallel_size > 1:
        cmd.append(f"--data_parallel_size={data_parallel_size}")

    cmd.extend([
        f"--generation_parameters=temperature={temperature},top_p={top_p},max_new_tokens={max_new_tokens}",
    ])

    if system_prompt is not None:
        cmd.append(f"--system_prompt={system_prompt}")

    return cmd


def run_lighteval_local(
    benchmark: str,
    model_name: str,
    model_revision: str = "main",
    trust_remote_code: bool = False,
    system_prompt: Optional[str] = None,
    data_parallel_size: int = 1,
    tensor_parallel: bool = False,
    num_gpus: int = 1,
    output_dir: str = "data/evals",
    **kwargs,
) -> subprocess.CompletedProcess:
    """Run a single benchmark locally via the ``lighteval vllm`` CLI.

    Args:
        benchmark: Benchmark key registered in :data:`LIGHTEVAL_TASKS`.
        model_name: HuggingFace model ID or local path.
        model_revision: Model revision / branch.
        trust_remote_code: Trust remote code in model config.
        system_prompt: Optional system prompt.
        data_parallel_size: Number of data-parallel replicas.
        tensor_parallel: Use tensor parallelism.
        num_gpus: GPU count for tensor parallelism.
        output_dir: Directory for evaluation results.
        **kwargs: Extra arguments forwarded to :func:`_build_lighteval_command`.

    Returns:
        Completed process result.

    Raises:
        ValueError: If *benchmark* is not registered.
    """
    if benchmark not in LIGHTEVAL_TASKS:
        raise ValueError(
            f"Unknown benchmark '{benchmark}'. "
            f"Supported: {get_lighteval_tasks()}"
        )

    task_list = LIGHTEVAL_TASKS[benchmark]
    cmd = _build_lighteval_command(
        task_list=task_list,
        model_name=model_name,
        model_revision=model_revision,
        tensor_parallel=tensor_parallel,
        data_parallel_size=data_parallel_size,
        num_gpus=num_gpus,
        trust_remote_code=trust_remote_code,
        system_prompt=system_prompt,
        output_dir=output_dir,
        **kwargs,
    )

    logger.info("Running: %s", " ".join(cmd))
    return subprocess.run(cmd, check=True)


# ---------------------------------------------------------------------------
# Slurm-based execution (matches open-r1 reference)
# ---------------------------------------------------------------------------


def run_lighteval_job(
    benchmark: str,
    training_args,
    model_args,
) -> None:
    """Submit a single LightEval benchmark as a Slurm job.

    This mirrors the open-r1 reference implementation. It requires a Slurm
    cluster and the ``slurm/evaluate.slurm`` script.

    Args:
        benchmark: Benchmark key from :data:`LIGHTEVAL_TASKS`.
        training_args: Training config with ``hub_model_id``,
            ``hub_model_revision``, and ``system_prompt`` attributes.
        model_args: Model config with ``trust_remote_code`` attribute.
    """
    from ..utils.hub import get_gpu_count_for_vllm, get_param_count_from_repo_id

    task_list = LIGHTEVAL_TASKS[benchmark]
    model_name = training_args.hub_model_id
    model_revision = training_args.hub_model_revision

    num_gpus = get_gpu_count_for_vllm(model_name, model_revision)
    if get_param_count_from_repo_id(model_name) >= 30_000_000_000:
        tensor_parallel = True
    else:
        num_gpus = 2
        tensor_parallel = False

    cmd = VLLM_SLURM_PREFIX.copy()
    cmd_args = [
        f"--gres=gpu:{num_gpus}",
        f"--job-name=or1_{benchmark}_{model_name.split('/')[-1]}_{model_revision}",
        "slurm/evaluate.slurm",
        benchmark,
        f'"{task_list}"',
        model_name,
        model_revision,
        f"{tensor_parallel}",
        f"{model_args.trust_remote_code}",
    ]
    if getattr(training_args, "system_prompt", None) is not None:
        prompt_encoded = base64.b64encode(
            training_args.system_prompt.encode()
        ).decode()
        cmd_args.append(prompt_encoded)
    cmd[-1] += " " + " ".join(cmd_args)
    logger.info("Submitting Slurm job: %s", " ".join(cmd))
    subprocess.run(cmd, check=True)


def run_benchmark_jobs(training_args, model_args) -> None:
    """Submit Slurm jobs for each requested benchmark.

    Args:
        training_args: Training config. ``training_args.benchmarks`` should be
            a list of benchmark keys or ``["all"]`` to evaluate all registered
            benchmarks.
        model_args: Model config forwarded to :func:`run_lighteval_job`.
    """
    benchmarks = training_args.benchmarks
    if len(benchmarks) == 1 and benchmarks[0] == "all":
        benchmarks = get_lighteval_tasks()

    for benchmark in benchmarks:
        logger.info("Launching benchmark: %s", benchmark)
        if benchmark in get_lighteval_tasks():
            run_lighteval_job(benchmark, training_args, model_args)
        else:
            raise ValueError(f"Unknown benchmark '{benchmark}'")
