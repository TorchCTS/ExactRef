"""The regularized incomplete gamma functions (category ``special.incomplete_gamma``)."""

from ..ops.incomplete_gamma import (IncompleteGammaAlgorithm, regularized_gamma_p, regularized_gamma_p_algorithm, regularized_gamma_q,
                                    regularized_gamma_q_algorithm)

__all__ = [
    "regularized_gamma_p", "regularized_gamma_p_algorithm", "regularized_gamma_q", "regularized_gamma_q_algorithm", "IncompleteGammaAlgorithm"]
