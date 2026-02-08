"""HuggingFace Hub utilities for model inspection.

Provides helpers to determine model size and optimal GPU allocation for
vLLM-based evaluation, including:

- Extracting parameter counts from safetensors metadata or model name patterns
- Computing GPU counts that satisfy vLLM's attention-head divisibility constraint
"""

import logging
import re

logger = logging.getLogger(__name__)


def get_param_count_from_repo_id(repo_id: str) -> int:
    """Get model parameter count from Hub metadata or name patterns.

    First attempts to read safetensors metadata. Falls back to parsing
    patterns like ``7b``, ``1.5b``, ``8x7b``, or ``42m`` from the repo ID.

    Args:
        repo_id: HuggingFace model repository identifier.

    Returns:
        Parameter count as an integer, or ``-1`` if undetermined.
    """
    try:
        from huggingface_hub import get_safetensors_metadata

        metadata = get_safetensors_metadata(repo_id)
        return list(metadata.parameter_count.values())[0]
    except Exception:
        pattern = r"((\d+(\.\d+)?)(x(\d+(\.\d+)?))?)([bm])"
        matches = re.findall(pattern, repo_id.lower())

        param_counts = []
        for full_match, number1, _, _, number2, _, unit in matches:
            if number2:
                number = float(number1) * float(number2)
            else:
                number = float(number1)

            if unit == "b":
                number *= 1_000_000_000
            elif unit == "m":
                number *= 1_000_000

            param_counts.append(number)

        if param_counts:
            return int(max(param_counts))
        return -1


def get_gpu_count_for_vllm(
    model_name: str,
    revision: str = "main",
    num_gpus: int = 8,
) -> int:
    """Compute the optimal GPU count for vLLM tensor parallelism.

    vLLM requires that ``num_attention_heads % num_gpus == 0`` and
    ``64 % num_gpus == 0``. This function decrements from *num_gpus*
    until both constraints are satisfied.

    Args:
        model_name: HuggingFace model ID or local path.
        revision: Model revision / branch.
        num_gpus: Starting (maximum) GPU count.

    Returns:
        Largest valid GPU count satisfying vLLM constraints.
    """
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(
        model_name, revision=revision, trust_remote_code=True
    )
    num_heads = config.num_attention_heads

    while num_heads % num_gpus != 0 or 64 % num_gpus != 0:
        logger.info(
            "Reducing num_gpus from %d to %d (num_heads=%d)",
            num_gpus, num_gpus - 1, num_heads,
        )
        num_gpus -= 1

    return num_gpus
