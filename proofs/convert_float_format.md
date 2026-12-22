# convert_float_format: proof

`exactref.convert_float_format(x, dtype)` is x in another floating-point
format (a complex x in another complex format, part by part). A real x is
`multiply(x, 1, dtype=dtype)` under its own name, a proxy, and a complex x
is that product of each part: a complex product by 1 + 0i would make the
other part of an infinite one NaN (inf * 0), where the conversion keeps it.

The product x * 1 is x exactly, a value of a binary format, so the
reference output is x rounded once to the target format O in the rounding
mode asked for, with O's overflow rule (`foundations.md`, Lemma 3) and O's
NaN encoding for a NaN. A zero keeps its sign, and an infinity stays one
where O has infinities.

**The tolerance.** `multiply.md`'s model for a one-term product is the
term rounded in the compute format, then the final rounding
(`foundations.md`, Lemma F). The term here is x itself, a value of the
input's format: the compute format holds it wherever it is at least as wide
as that format, so the model's only rounding is the final one, the
reference's own. For exact inputs the tolerance is therefore 0, and a
correctly rounding conversion has no freedom. With flush to zero the
conversion may give a zero where the input is below its read threshold or
the value is below the output's (`foundations.md`, Flush to zero between
formats, R1 and R2), and the bounds allow it. With a compute format
narrower than the input's, the model allows the value to pass through it
first, as `multiply.md` has it.

A conversion through an intermediate format is two conversions, each with
its own rounding: PyTorch's float64 to bfloat16, and to the float8 formats,
goes through float32, which is
`convert_float_format(convert_float_format(x, float32), O)`. The second call
takes the first's result as an input (`foundations.md`, Results as inputs).

**Uncertain inputs.** An earlier result converts within its radius: the
interval [x - r, x + r] rounded to O, by `multiply.md` with the exact
factor 1.

**The normal answer** is the input's normal value rounded once to O.

**The backward.** The conversion's derivative is 1, so grad_x is the output
gradient converted to x's format: this same operation on the gradient.
