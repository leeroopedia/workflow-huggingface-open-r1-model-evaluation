#!/usr/bin/env python3
"""Upload LightEval result files to the HuggingFace Hub.

Collects evaluation output files (parquet, JSON, or JSONL) and pushes them
to a Hub dataset repository for archival and comparison.

Usage:
    python scripts/upload_results.py \\
        --data_files data/evals/results.parquet \\
        --hub_repo_id my-org/eval-results \\
        --config_name deepseek-r1-1.5b-math500

    python scripts/upload_results.py \\
        --data_files data/evals/run1.jsonl data/evals/run2.jsonl \\
        --hub_repo_id my-org/eval-results \\
        --config_name deepseek-r1-7b-aime24
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation.results import upload_results_to_hub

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
        "--data_files",
        nargs="+",
        required=True,
        help="Paths to evaluation result files (parquet, json, or jsonl).",
    )
    parser.add_argument(
        "--hub_repo_id",
        type=str,
        required=True,
        help="Target HuggingFace Hub repository ID.",
    )
    parser.add_argument(
        "--config_name",
        type=str,
        default=None,
        help="Dataset config name for organizing results.",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        default=True,
        help="Make the Hub repository private (default: True).",
    )
    parser.add_argument(
        "--public",
        action="store_true",
        help="Make the Hub repository public.",
    )

    args = parser.parse_args()

    private = not args.public

    for f in args.data_files:
        if not Path(f).exists():
            parser.error(f"File not found: {f}")

    url = upload_results_to_hub(
        data_files=args.data_files,
        hub_repo_id=args.hub_repo_id,
        config_name=args.config_name,
        private=private,
    )
    print(f"Results uploaded: {url}")


if __name__ == "__main__":
    main()
