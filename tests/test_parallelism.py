"""Tests for parallelism sizing utilities."""

import sys
from pathlib import Path
from unittest.mock import MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Provide a mock transformers module so the lazy import inside
# get_tensor_parallel_size resolves without the real package installed.
_mock_transformers = MagicMock()
sys.modules.setdefault("transformers", _mock_transformers)

from src.utils.parallelism import get_tensor_parallel_size


def _mock_config(num_attention_heads: int):
    """Create a mock AutoConfig with a given number of attention heads."""
    config = MagicMock()
    config.num_attention_heads = num_attention_heads
    return config


def test_tp_divisible():
    """When heads are divisible by default_tp, return default_tp."""
    _mock_transformers.AutoConfig.from_pretrained.return_value = _mock_config(32)
    _mock_transformers.AutoConfig.from_pretrained.side_effect = None
    assert get_tensor_parallel_size("fake-model", default_tp=8) == 8


def test_tp_not_divisible():
    """When heads are not divisible by default_tp, fall back to GCD."""
    _mock_transformers.AutoConfig.from_pretrained.return_value = _mock_config(12)
    _mock_transformers.AutoConfig.from_pretrained.side_effect = None
    # GCD(12, 8) = 4
    assert get_tensor_parallel_size("fake-model", default_tp=8) == 4


def test_tp_fallback_on_error():
    """When config fetch fails, return default_tp."""
    _mock_transformers.AutoConfig.from_pretrained.side_effect = Exception("network error")
    assert get_tensor_parallel_size("bad-model", default_tp=8) == 8
    # Reset for other tests
    _mock_transformers.AutoConfig.from_pretrained.side_effect = None
