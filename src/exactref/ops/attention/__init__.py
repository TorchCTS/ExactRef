"""Scaled dot-product attention: the definition, its backward and its named algorithms
(``proofs/scaled_dot_product_attention.md``, ``proofs/scaled_dot_product_attention_backward.md``, and
``proofs/attention_algorithms.md``)."""

from ._algorithms import AttentionAlgorithm
from ._forward import scaled_dot_product_attention

__all__ = ["scaled_dot_product_attention", "AttentionAlgorithm"]
