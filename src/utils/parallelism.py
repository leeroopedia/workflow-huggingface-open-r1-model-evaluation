"""Tensor parallelism sizing utility.

Determines the optimal tensor-parallel size for a model based on the
number of attention heads and available GPUs, using GCD-based fallback
when the default size is incompatible.
"""

import logging
from math import gcd

logger = logging.getLogger(__name__)


def get_tensor_parallel_size(
    model_name: str,
    revision: str | None = None,
    default_tp: int = 8,
) -> int:
    """Compute optimal tensor-parallel size for a given model.

    If the model's ``num_attention_heads`` is not divisible by *default_tp*,
    falls back to the GCD of the two values.

    Args:
        model_name: HuggingFace model ID or local path.
        revision: Model revision / branch.
        default_tp: Default tensor-parallel size (typically GPUs per node).

    Returns:
        Tensor-parallel size that evenly divides attention heads.
    """
    try:
        from transformers import AutoConfig

        config = AutoConfig.from_pretrained(
            model_name, revision=revision, trust_remote_code=True
        )
        num_heads = getattr(config, "num_attention_heads", None)

        if num_heads is not None and num_heads % default_tp != 0:
            tp = gcd(num_heads, default_tp)
            logger.info(
                "Adjusted TP size from %d to %d for %d attention heads",
                default_tp, tp, num_heads,
            )
            return max(tp, 1)
        return default_tp
    except Exception as e:
        logger.warning(
            "Failed to fetch config for %s@%s: %s — using default TP=%d",
            model_name, revision, e, default_tp,
        )
        return default_tp
