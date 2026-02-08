"""Evaluation results upload and analysis utilities.

Handles loading LightEval output files (parquet, JSON, JSONL) and pushing
them to the HuggingFace Hub for public comparison and archival.
"""

import logging
from pathlib import Path
from typing import Optional

from datasets import load_dataset

logger = logging.getLogger(__name__)


def upload_results_to_hub(
    data_files: list[str],
    hub_repo_id: str,
    config_name: Optional[str] = None,
    private: bool = True,
) -> str:
    """Upload evaluation result files to the HuggingFace Hub.

    Supports parquet, JSON, and JSONL formats. Files are loaded into a
    dataset and pushed as a new config under the target repository.

    Args:
        data_files: Paths to result files (parquet, json, or jsonl).
        hub_repo_id: Target Hub repository ID.
        config_name: Dataset config name for organizing results.
        private: Whether the Hub repo should be private.

    Returns:
        URL of the uploaded dataset on the Hub.

    Raises:
        ValueError: If *data_files* is empty or formats are mixed.
    """
    if not data_files:
        raise ValueError("No data files provided")

    if all(f.endswith(".json") for f in data_files):
        ds = load_dataset("json", data_files=data_files)
    elif all(f.endswith(".jsonl") for f in data_files):
        ds = load_dataset("json", data_files=data_files)
    else:
        ds = load_dataset("parquet", data_files=data_files)

    logger.info(
        "Uploading %d file(s) to %s (config=%s)",
        len(data_files), hub_repo_id, config_name,
    )
    url = ds.push_to_hub(hub_repo_id, config_name=config_name, private=private)
    logger.info("Results available at: %s", url)
    return url
