# int_to_float, bool_conversion, int_to_int: proof

These three conversions move integers and bools between formats. This file proves the reference of each and that
its bounds hold every correct implementation. Every statement is about one element. The shared rules are in
`foundations.md`, Exact-value operations, Bool results, and Integers read in a floating-point format.

## int_to_float

`int_to_float(n, dtype)` is the integer n in the float format O. A bool input is 0 or 1.

**The reference output.** The integers are read exactly, and the reference is n rounded once to O in the rounding mode
asked for, with O's overflow rule (`foundations.md`, Lemma 3). It is `convert_float_format.md`'s product, the one-term
product n * 1, made on integers read at exponent 0. Every integer of magnitude at most 2**p that is within O's range
is a value of O (p its precision), so those convert with no rounding; a larger one is rounded to nearest even by
default, and one past O's largest value follows the overflow rule (in float8_e3m4, whose largest value is 15.5, the
integer 16 does). In float16, whose largest value is 65504, the integers up to 65519 round to 65504 or below, and
those from 65520 up give an infinity: 65520 is halfway between 65504 and 65536, and the tie goes to the even side,
past the largest value.

**The tolerance.** It is `multiply.md`'s model for a one-term product: the term rounded in the compute format C
and then the final rounding (`foundations.md`, Lemma F). The cases are fl_O(fl_C(n)) and fl_O(n). Where C holds n
or C is O, both are the reference and the tolerance is 0, away from a tie (int64 16777217 into float32 is a
midpoint, and either neighbour is in the model). For an output narrower than float32 C is float32, and an integer that
float32 does not hold may pass through it first: the bounds hold both values.

**An earlier result as input.** An integer result with bounds [l, h] has a stored integer n' in them, and the
output is one of the two cases at n'. Each case is a non-decreasing function of n' (`foundations.md`, Lemma 1, One
rounding at each end), so the bounds run from the smaller of the two cases at l to the larger of the two cases at
h. A box's bounds are therefore never narrower than a point's.

**Flush to zero** changes nothing: a nonzero integer is at least 1 in magnitude.

**What is not covered.** MPS turns the integer 65519 into the float16 infinity. The nearest value is 65504, the
reference, and MPS's output is not covered.

**The normal answer** is n rounded to C and then to O, each to nearest. **Backward:** an integer input has no
gradient, so there is none.

## bool_conversion

`bool_conversion` has two directions: to bool, x != 0, and from bool, 0 and 1 in the target format.

**The reference output.** To bool it is the truth value of `logical.md`: false for +0, -0, and the integer 0, and
true for every other value, an infinity and a NaN included. A complex x is true where either part is not 0. From
bool it is 0 for false and 1 for true (+0 and 1 in a float format, with an imaginary part +0 in a complex one);
every format holds both, so nothing is rounded.

**The tolerance.** With exact inputs the bounds are the reference and the tolerance is 0, in both directions. To
bool, on an earlier result (`logical.md`, An earlier result as input):

- a float result is "true" where its box does not hold 0, "false" where its box is the one point 0 with no
  infinity or NaN flag, and "either" elsewhere;
- an integer result with the bounds [l, h] is "true" where 0 is not in [l, h], "false" where l = h = 0, and
  "either" elsewhere.

From bool, a bool result that may be either converts to the bounds [0, 1]. With `flush_to_zero` an x below R1's
read threshold (`foundations.md`, Flush to zero between formats) may be read as a zero, so it is "either"
(`foundations.md`, Exact-value operations, Flush to zero, (a)); no float16 value is below that threshold under the
default compute format.

**The normal answer** is the reference. **Backward:** none.

## int_to_int

`int_to_int(n, dtype)` is the integer n in the integer format O of w bits. A bool input is 0 or 1.

**The reference output.** Where O holds n, the reference is n. Where it does not, the existing overflow rules
apply:

- wrap: the value of O congruent to n modulo 2**w;
- saturate: the end of O's range nearest n;
- error: the conversion raises.

*Proof that wrap is defined.* O's values are 2**w consecutive integers, [-2**(w - 1), 2**(w - 1) - 1] or
[0, 2**w - 1], so exactly one of them is congruent to n modulo 2**w. It is the integer whose w low bits are those
of n's two's-complement encoding. []

**The tolerance.** Integer arithmetic is exact: with exact inputs the bounds are the reference and the tolerance
is 0. For an integer result with bounds [l, h]:

- saturate is non-decreasing, so its bounds are the images of l and h;
- wrap is non-decreasing on each run of 2**w consecutive integers that maps onto O's range in order, so where l
  and h lie in one such run the bounds are their images, and where they do not, the bounds are O's whole range,
  which holds every output and can be wider than the image;
- error is decided on the earlier result's rounded value: the conversion raises where that value is outside O.
  Where it does not raise, a stored value inside O is returned as it is, so the bounds are [l, h] clipped to O's
  range.

**The normal answer** is the reference. **Backward:** none.
