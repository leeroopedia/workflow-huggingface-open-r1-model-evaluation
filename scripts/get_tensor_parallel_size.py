#!/usr/bin/env python3
"""Compute optimal tensor-parallel size for a model.

Prints the recommended tensor-parallel GPU count based on the model's
attention head configuration.

Usage:
    python scripts/get_tensor_parallel_size.py \\
        --model_name deepseek-ai/DeepSeek-R1-Distill-Qwen-32B

    python scripts/get_tensor_parallel_size.py \\
        --model_name my-org/my-model --revision step-1000 --default_tp 4
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.parallelism import get_tensor_parallel_size


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model_name",
        type=str,
        required=True,
        help="HuggingFace model name or path.",
    )
    parser.add_argument(
        "--revision",
        type=str,
        default=None,
        help="Model revision if applicable.",
    )
    parser.add_argument(
        "--default_tp",
        type=int,
        default=8,
        help="Default TP size, typically GPUs per node (default: 8).",
    )

    args = parser.parse_args()
    tp = get_tensor_parallel_size(args.model_name, args.revision, args.default_tp)
    print(tp)


if __name__ == "__main__":
    main()
