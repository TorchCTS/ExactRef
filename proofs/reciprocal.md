# reciprocal: proof

`exactref.reciprocal(x)` is `exactref.divide(1, x)`, with the 1 taken by its
value, so it adds no rounding and no format of its own. `divide.md` proves
its reference output (the exact fraction 1 / x rounded once, or for a complex
x the two parts of 1 / x; the special values of a division by zero or by an
infinity), its tolerance (one rounding in the compute format for a real x;
Smith's method with a = 1 and b = 0 for a complex one), its normal answer,
and its backward (`divide.md`, reciprocal).
