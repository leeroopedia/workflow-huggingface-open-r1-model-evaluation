"""Tests for Hub utilities."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.hub import get_param_count_from_repo_id


def test_parse_param_count_billions():
    """Should parse '7b' as 7 billion."""
    assert get_param_count_from_repo_id("org/model-7b") == 7_000_000_000


def test_parse_param_count_millions():
    """Should parse '42m' as 42 million."""
    assert get_param_count_from_repo_id("org/model-42m") == 42_000_000


def test_parse_param_count_decimal():
    """Should parse '1.5b' as 1.5 billion."""
    assert get_param_count_from_repo_id("org/model-1.5b") == 1_500_000_000


def test_parse_param_count_product():
    """Should parse '8x7b' as 56 billion."""
    assert get_param_count_from_repo_id("org/model-8x7b") == 56_000_000_000


def test_parse_param_count_unknown():
    """Should return -1 when no pattern matches."""
    assert get_param_count_from_repo_id("org/my-custom-model") == -1
