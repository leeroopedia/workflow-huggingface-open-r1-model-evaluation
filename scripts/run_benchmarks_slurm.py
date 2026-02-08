#!/usr/bin/env python3
"""Submit LightEval benchmark jobs to a Slurm cluster.

Wraps the open-r1 evaluation pipeline for Slurm-based execution.
Requires a Slurm cluster with the ``slurm/evaluate.slurm`` script.

Usage:
    # Submit a single benchmark
    python scripts/run_benchmarks_slurm.py \\
        --model_id deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \\
        --benchmarks math_500

    # Submit all benchmarks
    python scripts/run_benchmarks_slurm.py \\
        --model_id deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \\
        --benchmarks all

    # List supported benchmarks
    python scripts/run_benchmarks_slurm.py --list_benchmarks
"""

import argparse
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation.benchmarks import SUPPORTED_BENCHMARKS
from src.evaluation.runner import run_benchmark_jobs

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


@dataclass
class TrainingArgsProxy:
    """Minimal proxy matching the attributes expected by run_benchmark_jobs."""

    hub_model_id: str
    hub_model_revision: str = "main"
    benchmarks: list[str] = field(default_factory=list)
    system_prompt: Optional[str] = None
    output_dir: str = ""


@dataclass
class ModelArgsProxy:
    """Minimal proxy matching the model_args expected by run_lighteval_job."""

    model_name_or_path: str = ""
    model_revision: str = ""
    trust_remote_code: bool = False


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model_id",
        type=str,
        default="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
        help="Hub model ID to evaluate.",
    )
    parser.add_argument(
        "--model_revision",
        type=str,
        default="main",
        help="Model revision / branch.",
    )
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        default=[],
        help="Benchmark names to evaluate. Use 'all' for all benchmarks.",
    )
    parser.add_argument(
        "--list_benchmarks",
        action="store_true",
        help="List all supported benchmarks and exit.",
    )
    parser.add_argument(
        "--trust_remote_code",
        action="store_true",
        help="Trust remote code in model config.",
    )
    parser.add_argument(
        "--system_prompt",
        type=str,
        default=None,
        help="System prompt for the benchmark.",
    )

    args = parser.parse_args()

    if args.list_benchmarks:
        print("Supported benchmarks:")
        for benchmark in SUPPORTED_BENCHMARKS:
            print(f"  - {benchmark}")
        return

    if not args.benchmarks:
        parser.error("--benchmarks is required (or use --list_benchmarks)")

    training_args = TrainingArgsProxy(
        hub_model_id=args.model_id,
        hub_model_revision=args.model_revision,
        benchmarks=args.benchmarks,
        system_prompt=args.system_prompt,
    )
    model_args = ModelArgsProxy(trust_remote_code=args.trust_remote_code)

    logger.info("Submitting Slurm jobs for model: %s", args.model_id)
    run_benchmark_jobs(training_args, model_args)
    logger.info("All benchmark jobs submitted.")


if __name__ == "__main__":
    main()
