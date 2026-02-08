#!/usr/bin/env python3
"""Run LightEval benchmarks on a HuggingFace model using vLLM backend.

This is the main entry point for local evaluation. It runs LightEval
with vLLM on the current machine (no Slurm required).

Usage:
    # Evaluate on MATH-500
    python scripts/run_evaluation.py \\
        --model_name deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B \\
        --benchmarks math_500

    # Evaluate on all benchmarks
    python scripts/run_evaluation.py \\
        --model_name deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \\
        --benchmarks all

    # Evaluate with tensor parallelism for large models
    python scripts/run_evaluation.py \\
        --model_name deepseek-ai/DeepSeek-R1-Distill-Qwen-32B \\
        --benchmarks math_500 aime24 \\
        --tensor_parallel \\
        --num_gpus 4

    # List available benchmarks
    python scripts/run_evaluation.py --list_benchmarks
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation.benchmarks import LIGHTEVAL_TASKS, SUPPORTED_BENCHMARKS
from src.evaluation.runner import run_lighteval_local

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
        help="HuggingFace model ID or local path (default: DeepSeek-R1-Distill-Qwen-1.5B)",
    )
    parser.add_argument(
        "--model_revision",
        type=str,
        default="main",
        help="Model revision / branch (default: main)",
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
        help="System prompt to prepend to evaluation inputs.",
    )
    parser.add_argument(
        "--tensor_parallel",
        action="store_true",
        help="Enable tensor parallelism (required for large models).",
    )
    parser.add_argument(
        "--data_parallel_size",
        type=int,
        default=1,
        help="Number of data-parallel replicas (default: 1).",
    )
    parser.add_argument(
        "--num_gpus",
        type=int,
        default=1,
        help="Number of GPUs for tensor parallelism (default: 1).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.6,
        help="Sampling temperature (default: 0.6).",
    )
    parser.add_argument(
        "--top_p",
        type=float,
        default=0.95,
        help="Top-p sampling threshold (default: 0.95).",
    )
    parser.add_argument(
        "--max_model_length",
        type=int,
        default=32768,
        help="Maximum context length for vLLM (default: 32768).",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=32768,
        help="Maximum generation tokens (default: 32768).",
    )
    parser.add_argument(
        "--gpu_memory_utilization",
        type=float,
        default=0.8,
        help="Fraction of GPU memory for vLLM (default: 0.8).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="data/evals",
        help="Output directory for results (default: data/evals).",
    )

    args = parser.parse_args()

    if args.list_benchmarks:
        print("Supported benchmarks:")
        for name in SUPPORTED_BENCHMARKS:
            task_str = LIGHTEVAL_TASKS[name]
            print(f"  {name:12s}  {task_str}")
        return

    if not args.benchmarks:
        parser.error("--benchmarks is required (or use --list_benchmarks)")

    benchmarks = args.benchmarks
    if len(benchmarks) == 1 and benchmarks[0] == "all":
        benchmarks = SUPPORTED_BENCHMARKS
        logger.info("Evaluating on all %d benchmarks", len(benchmarks))

    for benchmark in benchmarks:
        logger.info("Starting evaluation: %s", benchmark)
        run_lighteval_local(
            benchmark=benchmark,
            model_name=args.model_name,
            model_revision=args.model_revision,
            trust_remote_code=args.trust_remote_code,
            system_prompt=args.system_prompt,
            data_parallel_size=args.data_parallel_size,
            tensor_parallel=args.tensor_parallel,
            num_gpus=args.num_gpus,
            output_dir=args.output_dir,
            max_model_length=args.max_model_length,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            gpu_memory_utilization=args.gpu_memory_utilization,
        )
        logger.info("Completed: %s", benchmark)

    logger.info("All evaluations completed. Results saved to %s", args.output_dir)


if __name__ == "__main__":
    main()
