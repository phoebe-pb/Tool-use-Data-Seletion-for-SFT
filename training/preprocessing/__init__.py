"""Reusable, tokenizer-independent preprocessing for SFT data."""

from .qwen3_adapter import adapt_areal_message, adapt_areal_row

__all__ = ["adapt_areal_message", "adapt_areal_row"]
