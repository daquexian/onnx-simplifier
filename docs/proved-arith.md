# Proved arithmetic: symbolic sizes and integer accumulators

Two pieces of arithmetic in onnxsim are machine-checked, and the checked definitions are the code that runs. They are
written and proved in Lean 4 in nfcxx's `lean/Arith`, compiled to C by nfcxx, and linked in from
`third_party/proved_autograd` together with the [proved gradients](proved-grad.md).

## Symbolic sizes

`SymExpr` (`onnxsim/sym_expr.h`) is a polynomial in the sizes a model leaves open, such as `512*batch*seq + 8`. Shape
inference, the folding of reshape and transpose chains, model metrics and memory planning compute with it. Proved, for
**every value of the sizes**:

| Function | What holds |
|---|---|
| `+`, `-`, `*` | the value of the result is the sum, difference or product of the values |
| `TryExactDivide(a, b)` | an answer `q` satisfies `q * b = a` |
| `TryEqual(a, b)` | "equal" means equal in every run, "different" means different in every run |
| `ProvablyNonNegative(a)`, `TryCompare(a, b)` | an answer holds in every run whose sizes are at least 1 |

The last three may answer "unknown". That they answer whenever an answer exists is not claimed.

A coefficient that does not fit 64 bits used to wrap around. Now `+`, `-` and `*` throw `std::overflow_error`, shape
inference leaves the size unknown, and the questions answer "unknown".

## Integer accumulators

An integer matrix product or convolution sums `b + Σ w_k·d_k` in a 32-bit word that wraps around.
`onnxsim.proved_arith` (used by `onnxsim.quant_int_verify`) answers for sums of **any length**:

- `accumulator_ranges`: the least and greatest value over all activations in a box, both reached, and whether the word
  can wrap. The answer is exact in both directions: "fits" is true exactly when the wrapping machine is right for every
  activation. Wrapping in the middle of a sum does not matter, which is proved too.
- `padded_accumulator_ranges`: the same for a convolution's window over its padding.
- `dynamic_accumulator_ranges`: the same for a zero point chosen at run time.
- `max_safe_depth`, and `MaxSafeInt32Depth()` in C++: the longest sum that cannot wrap whatever the weights are. For
  int8 weights within ±127 and uint8 activations it is 66311, the limit the dynamic quantization passes apply.

## What is not proved

- The callers. In C++, the numbering of the symbols and the text of the request (`sym_expr.cpp`); in Python, adding up
  the positive and the negative weights of a channel (`proved_arith.py`); the parsing and printing on the Lean side.
- Two plain numbers, and `x + 0` or `x * 1`, are computed in C++ without a call, with a check for overflow.
- The rest of `quant_int_verify`: the rescaling of an accumulator to its output type, which is floating point; the model
  of saturating AVX2 kernels; and that the runtime computes the integer sum at all.
- The answers to short requests are kept and given again (`proved_arith.cpp`); that lookup is C++.
- nfcxx's compiler. Its output is compared with Lean's own compiler on fixed requests
  (nfcxx's `tests/lean-pathb/arith/run.sh`).

## Builds without the library

MSVC builds have no proved library. There `SymExpr` uses the C++ in `unproved::` (`sym_expr.cpp`), which
`sym_expr_proved_test` holds to the proved code on 20,000 random pairs of polynomials, and `onnxsim.proved_arith` raises
`ProvedAutogradUnavailable`.
