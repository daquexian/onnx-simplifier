# Proved gradients (`onnxsim.proved_grad`)

`onnxsim/graph_grad.py` is checked three ways: finite differences for every
rule, a comparison with `torch.autograd`, and Z3 proofs for seven rules
(`tests/test_formal_verify_grad_*.py`). The Z3 proofs have two limits that
are worth being plain about. Each one proves a *transcription* of the rule,
written again by hand in Z3, not the nodes the rule emits; and each is for
one small fixed shape (`MatMul` at 2x2x2).

`onnxsim.proved_grad` removes both limits for a subset of ops, by a different
route: the implementation that emits the gradient is itself what is proved,
and it is that implementation that runs.

## What is proved

The implementation is `backward` in nfcxx's `lean/Autograd` (Lean 4, no
Mathlib). Its theorem, `backward_correct`:

> For a shape-checked program, any input values, any seed `g` and any input
> tangents `d`: the sum over the inputs of `<grad_j, d_j>` equals
> `<g, tangent of the output along d>`.

That is the adjoint identity the Z3 tests state per rule, for the whole
reverse sweep at once: programs of any length, tensors of any size, fan-out
and accumulation included. It holds in every commutative ring and for every
choice of the transcendental functions, and depends on no axiom beyond
`propext` and `Quot.sound`.

| ONNX op | how it reaches the proof |
| --- | --- |
| `Add`, `Sub`, `Mul`, `Div`, `Neg`, `Identity` | directly; a broadcasting operand as an `Expand` of it |
| `Exp`, `Tanh`, `Sigmoid`, `Relu`, `Reciprocal`, `Sqrt`, `Log` | directly |
| `Softmax`, `LogSoftmax` (one axis, opset 13 on) | directly |
| `MatMul` (rank 2 and up, batch axes broadcast) | directly |
| `Transpose` (of the last two axes) | directly |
| `Expand`, `Squeeze`, `Unsqueeze`, `Reshape`, `Flatten` | directly |
| `ReduceSum`, `ReduceMean` (any axes, either `keepdims`) | a sum, a constant `1/n`, a squeeze |
| `GlobalAveragePool` | a mean over the spatial axes |
| `Gemm` (`alpha = beta = 1`) | transposes, a `MatMul`, a broadcasting `Add` |
| `LayerNormalization`, `InstanceNormalization` | means, a square root, a division, scale and bias |
| `BatchNormalization` (inference form) | the same, with the stored mean and variance |
| `Conv` (two spatial axes; stride, dilation, padding; no groups) | a read through the table of its windows, a reshape, a batched `MatMul` |
| `AveragePool` (padding counted, or none) | the same read, and a mean |
| `MaxPool` (no padding) | the same read, and a maximum |

"Directly" means the instruction the theorem is about has that operator's
meaning. The other rows are rewritten into those instructions first; the
rewriting is done by the library (by this module for `ReduceSum`'s axes and
`GlobalAveragePool`), and it is part of the model, not of what is proved.

The pieces the proof is built from are few: the adjoint of broadcasting is
summing, of a reshape the reshape back, of reading through an index table
adding through it, of a matrix product the products with the transposes; the
Jacobian of softmax is symmetric. Each is proved for any shape.

Not covered: `Conv` with groups or with one or three spatial axes, `MaxPool`
with padding, a general `Transpose`, training-mode `BatchNormalization`, and
everything else `graph_grad` has a rule for (`Erf`, `Clip`, `Abs`, `Gather`,
`Slice`, `Pad`, `Concat`, `Split`, `Where`, `Max`/`Min`, ...). A slice with any
of those is refused with `graph_grad.UnsupportedOpError`.

## What is not proved

- `onnxsim/proved_grad.py` itself: the text it writes for the library and the
  nodes it builds from the answer.
- The rewriting done before the proof applies: a broadcasting operand is
  modelled as an `Expand` of that operand, `Gemm` as transposes, a `MatMul`
  and an `Add`, and `ReduceSum` as the shape it sums down to. Each is what the
  ONNX specification says the operator computes, but that is a reading of the
  specification, not a theorem. `tests/test_proved_grad.py` covers that
  layer with the finite-difference experiment of `tests/test_graph_grad.py`.
- That the Lean meaning of an op is what a runtime computes for the ONNX op
  of the same name.
- Floating point: the proof is over a ring.
- The derivative table the theorem is stated against. It is the definition of
  "derivative" here, with three conventions where there is none: `Relu` has
  derivative 0 at 0 (as in `graph_grad`); a maximum passes the adjoint to
  every place it is attained, so a tie in a `MaxPool` window gets it at each
  tied place; and softmax's Jacobian is the table entry `y * (dx - sum(y * dx))`.
- The compiler. nfcxx's Lean frontend compiles the proved definition; the
  frontend is tested against Lean's own compiler, not verified.

## Using it

Build the library in an nfcxx checkout (Lean 4 via elan, and QBE):

    scripts/lean-pathb-run.sh -l libonnx_autograd.so lean/AutogradMain.lean \
        Nfcxx.Autograd.differentiateText

`.github/workflows/proved-grad.yml` does this in CI, from the nfcxx commit it
pins. Then:

    ONNXSIM_PROVED_AUTOGRAD=/path/to/libonnx_autograd.so pytest tests/test_proved_grad.py

```python
from onnxsim import proved_grad
grads = proved_grad.build_backward_proved(b, nodes, shapes, {"Y": "dY"}, ["W"])
```

The signature is `graph_grad.build_backward`'s.

## `build_backward` uses it

With `ONNXSIM_PROVED_AUTOGRAD` set, `graph_grad.build_backward` -- and so
`apply_qat`, `train_lora`, `compile_training` and everything else that
differentiates through it -- asks the proved implementation first:

- a slice it covers gets the proved gradient;
- a slice it refuses (an op without a proved rule, a symbolic shape, several
  seeds, a target that is not an input of the slice, a shape that does not
  follow from the slice) is left to the hand-written rules, with the builder
  untouched. `ONNXSIM_PROVED_AUTOGRAD_STRICT=1` makes the refusal an error
  instead;
- an op with a rule registered through `register_gradient` keeps its slice on
  the hand-written path: that registration is the caller's override.

`proved_grad.engine_counts` says how many calls each implementation answered,
and `proved_grad.last_refusal` why the proved one last declined. Without the
variable nothing changes: no library is looked for, and the output is byte
for byte what it was (the C++ port's parity tests pin that).

What the proved path emits stays inside `graph_grad.BACKWARD_OPS`: a
broadcast is a multiplication by a constant of ones over the repeated axes,
`Sign` is two comparisons, a squeeze is a `Reshape`, and an index-table read
is a `Gather` and a mask. Only the nodes the requested gradients depend on are
added.

The hand-written rules are still there, for the ops the proof does not cover
and for the browser/WASM path, whose C++ port has no proved counterpart.
