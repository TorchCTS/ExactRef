"""The gamma family (internal): log_gamma, digamma, and polygamma, and their gradients. ``exactref.special`` re-exports
the public names. Proofs: ``proofs/log_gamma.md``, ``proofs/digamma.md``, ``proofs/polygamma.md`` (``foundations.md``,
Lemmas G and H)."""

from __future__ import annotations

import operator

from .._fenv import ieee
from ..boundaries import NO_INTEGER_GRADIENT, Boundary, OpSpec, Uses, register
from ..formats import Format, Rounding
from ..result import Result
from ._operands import operand
from .elementwise import multiply
from .functions import _CODES, _PSI_BASE, _forward, _forward_result, _gradient, _input

# the largest order the C takes as a code (FN_PSI_MAX in csrc/exactref.h), less one: the gradient of order n reads n + 1
_MAX_ORDER = 99999

for _name, _what, _derivative in (("log_gamma", "log |Gamma(x)|", "digamma"), ("digamma", "psi(x)", "polygamma"),
                                  ("polygamma", "psi_n(x)", "polygamma")):
    register(OpSpec(_name, boundaries={"function": Boundary("function", f"{_what}: one library function per element")},
                    guarantee="correctly_rounded"))
    register(OpSpec(f"{_name}.backward",
                    boundaries={"grad_x": {"derivative": Uses(_derivative, "the derivative, the next function of the family, as its forward"),
                                           "product": Uses("multiply", "grad * derivative")}},
                    guarantee="correctly_rounded", limitations=(NO_INTEGER_GRADIENT,)))


def _code(n: int) -> int:
    """psi_n's C number: digamma's for n = 0."""
    return _CODES["digamma"] if n == 0 else _PSI_BASE + n


def _order(n) -> int:
    if isinstance(n, bool):
        raise TypeError("polygamma's order must be an int, not a bool")
    try:
        n = operator.index(n)
    except TypeError:
        raise TypeError(f"polygamma's order must be an int, got {type(n).__name__}") from None
    if n < 0:
        raise ValueError(f"polygamma's order must be nonnegative, got {n}")
    if n > _MAX_ORDER:
        raise ValueError(f"polygamma's order must be at most {_MAX_ORDER}, got {n}")
    return n


def _real(op: str, x) -> None:
    if _input(op, x)[1].kind == "complex":
        raise TypeError(f"{op} takes real, integer and bool inputs, not complex ones")


def _times_next(op: str, x, grad, dtype, rounding, overflow, workers, n: int) -> Result:
    """The gradient of log_gamma (n = -1) or psi_n: grad times psi_(n+1)(x), the next function as its forward gives it,
    then the product rounded (PyTorch's formula)."""
    _real(op, x)

    def formula(G, X, fmt, wide, last):
        return multiply(G, _forward_result("digamma" if n == -1 else "polygamma", X, fmt, last["workers"], _code(n + 1)), **last)

    return _gradient(op, x, grad, dtype, rounding, overflow, workers, formula, _CODES["log_gamma"] if n == -1 else _code(n))


@ieee
def _log_gamma_backward(x, grad, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                        workers: int | None = None) -> Result:
    """The gradient of ``log_gamma(x)`` for the output gradient ``grad``: ``grad * digamma(x)``, in ``x``'s shape and
    dtype, each element the exact value rounded once. ``tolerance()`` bounds PyTorch's formula, ``grad * digamma(x)``
    with digamma as its forward's model gives it, then the product rounded. Where ``x`` or ``grad`` is not finite, or
    ``x`` is a pole, the value is that formula's by IEEE rules on exact values. Integer inputs have no gradient.
    Proof: ``proofs/log_gamma.md``."""
    return _times_next("log_gamma", x, grad, dtype, rounding, overflow, workers, -1)


@ieee
def log_gamma(x, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
              workers: int | None = None) -> Result:
    """The logarithm of the gamma function's magnitude, ``log |Gamma(x)|``, elementwise (``torch.lgamma``): the exact
    value rounded once.

    Each output element is the exact value rounded once to ``dtype`` (default: the input's format), a floating-point
    format; integer and bool inputs give float32 unless ``dtype`` says otherwise, as PyTorch gives. ``log_gamma(1)``
    and ``log_gamma(2)`` are +0; the poles, 0 and the negative integers, give +inf, as do +inf and -inf (at -inf the
    function has no limit, and the C standard's +inf, PyTorch's too, is taken). Every other value is rounded from
    strict enclosures refined until the rounding is certain (``ReferenceUnavailableError`` if a precision cap is
    reached first).

    ``tolerance()`` bounds an implementation whose log_gamma is within ``ulps`` units in the last place of the exact
    value in the compute format (default 1), then rounded to the output. ``x`` may also be an earlier result; a box
    that holds a pole has no bound. Proof: ``proofs/log_gamma.md``.
    """
    source = operand(x)

    def backward(grad, **options):
        return _log_gamma_backward(source, grad, **options)

    _real("log_gamma", x)
    return _forward("log_gamma", x, dtype, rounding, overflow, workers, backward)


@ieee
def _digamma_backward(x, grad, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                      workers: int | None = None) -> Result:
    """The gradient of ``digamma(x)``: ``grad * polygamma(1, x)``, as ``log_gamma.backward`` describes.
    Proof: ``proofs/digamma.md``."""
    return _times_next("digamma", x, grad, dtype, rounding, overflow, workers, 0)


@ieee
def digamma(x, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
            workers: int | None = None) -> Result:
    """The digamma function ``psi(x)``, the derivative of ``log_gamma``, elementwise: the exact value rounded once.

    As ``log_gamma``: ``digamma(+0)`` is -inf and ``digamma(-0)`` is +inf (the zero's sign names the side), the
    negative integers and -inf give NaN, and +inf gives +inf. ``tolerance()`` bounds an implementation whose digamma
    is within ``ulps`` units in the last place of the exact value in the compute format (default 1), then rounded to
    the output. Proof: ``proofs/digamma.md``.
    """
    source = operand(x)

    def backward(grad, **options):
        return _digamma_backward(source, grad, **options)

    _real("digamma", x)
    return _forward("digamma", x, dtype, rounding, overflow, workers, backward, _code(0))


@ieee
def _polygamma_backward(n, x, grad, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                        workers: int | None = None) -> Result:
    """The gradient of ``polygamma(n, x)``: ``grad * polygamma(n + 1, x)``, as ``log_gamma.backward`` describes.
    Proof: ``proofs/polygamma.md``."""
    n = _order(n)
    return _times_next("digamma" if n == 0 else "polygamma", x, grad, dtype, rounding, overflow, workers, n)


@ieee
def polygamma(n, x, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
              workers: int | None = None) -> Result:
    """The polygamma function ``psi_n(x)``, the n-th derivative of ``digamma``, elementwise: the exact value rounded
    once. ``n`` is a nonnegative int, as in ``torch.polygamma``; ``polygamma(0, x)`` is ``digamma(x)``.

    As ``log_gamma``. For n >= 1, at +-0 the one-sided limit the zero's sign names, ``(-1)**(n+1) n! / x**(n+1)``; at a
    negative integer +inf for odd n and NaN for even n, where the two sides go to opposite infinities; at +inf 0 with
    the sign of ``(-1)**(n+1)``; at -inf NaN. ``tolerance()`` bounds an implementation whose psi_n is within ``ulps``
    units in the last place of the exact value in the compute format (default 1), then rounded to the output; a box
    that holds a pole has no bound. Its gradient, ``polygamma.backward(n, x, grad)``, is ``grad * polygamma(n + 1, x)``. Proof:
    ``proofs/polygamma.md``.
    """
    n = _order(n)
    if n == 0:
        return digamma(x, dtype=dtype, rounding=rounding, overflow=overflow, workers=workers)
    source = operand(x)

    def backward(grad, **options):
        return _polygamma_backward(n, source, grad, **options)

    _real("polygamma", x)
    return _forward("polygamma", x, dtype, rounding, overflow, workers, backward, _code(n))


log_gamma.backward = _log_gamma_backward
digamma.backward = _digamma_backward
polygamma.backward = _polygamma_backward
