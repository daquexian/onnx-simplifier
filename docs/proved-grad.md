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
| `Exp`, `Tanh`, `Sigmoid`, `Relu`, `Reciprocal`, `Sqrt`, `Log`, `Abs`, `Erf`, `Softplus` | directly |
| `Softmax`, `LogSoftmax` (one axis, opset 13 on) | directly |
| `MatMul` (rank 2 and up, batch axes broadcast) | directly |
| `Expand`, `Squeeze`, `Unsqueeze`, `Reshape`, `Flatten` | directly |
| `ReduceSum`, `ReduceMean`, `ReduceMax`, `ReduceMin` (any axes, either `keepdims`) | a sum or a maximum, a constant `1/n`, a squeeze |
| `LeakyRelu`, `Elu`, `PRelu` | the positive and the negative part (`Relu`), scaled |
| `Max`, `Min` (two operands) | `(a + b ± abs(a - b)) / 2` |
| `Clip` | `lo + Relu(x - lo)`, then `hi - Relu(hi - x)` |
| `Where` | `y + c * (x - y)`, with the condition cast to 0 and 1 |
| `Transpose`, `Slice`, `Pad`, `Gather`, `DepthToSpace` | one read through an index table |
| `Concat`, `Split` | index tables, and a sum for `Concat` |
| `GlobalAveragePool` | a mean over the spatial axes |
| `Gemm` | transposes, a `MatMul`, scalings by `alpha` and `beta`, a broadcasting `Add` |
| `LayerNormalization`, `InstanceNormalization` | means, a square root, a division, scale and bias |
| `BatchNormalization` (inference form) | the same, with the stored mean and variance |
| `Conv` (one or two spatial axes; stride, dilation, padding, groups) | a read through the table of its windows, a reshape, a batched `MatMul` |
| `AveragePool` (padding counted or not) | the same read, and a mean |
| `MaxPool` (padding never wins) | the same read, and a maximum |
| `Dropout` (inference) | the identity |
| `QuantizeLinear`, `DequantizeLinear` | the identity: the straight-through convention, see below |

"Directly" means the instruction the theorem is about has that operator's
meaning. The other rows are rewritten into those instructions first -- by the
library, or, for the index tables, here (numpy's own slice, pad, take and
transpose applied to the positions of the entries) -- and the rewriting is
part of the model, not of what is proved.

The pieces the proof is built from are few: the adjoint of broadcasting is
summing, of a reshape the reshape back, of reading through an index table
adding through it, of a matrix product the products with the transposes; the
Jacobian of softmax is symmetric. Each is proved for any shape.

Where an operator has no derivative, the conventions are those of
`graph_grad`, and its tests for them pass through the proved path: `Relu` and
`Abs` have derivative 0 at 0; `Max`/`Min` split the adjoint between two equal
operands; a reduction to a maximum shares it among the tied places; `Clip`
passes none exactly on a bound.

Still with the hand-written rules: `Cast` between float types, three spatial
axes, a tensor with a symbolic dimension (a dynamic batch size -- the proof
is run on concrete shapes), `Max`/`Min` of three or more, pooling with
`ceil_mode`, and an op with a rule registered through `register_gradient`.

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
- The straight-through estimator. `QuantizeLinear` and `DequantizeLinear` are
  passed to the library as `Identity`, because that is what fake-quantization
  training wants; it is a convention, not a derivative, and the proof is
  silent about it.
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

`graph_grad.build_backward` -- and so `apply_qat`, `train_lora`,
`compile_training` and everything else that differentiates through it --
asks the proved implementation first whenever it is in use
(`proved_grad.enabled()`):

- **The Linux wheels ship the library** (`onnxsim/libonnx_autograd.so`, built
  from nfcxx's source bundle by `scripts/build_proved_autograd.sh` inside the
  wheel's manylinux container), and there it is on by default.
- `ONNXSIM_PROVED_AUTOGRAD=/path/to/libonnx_autograd.so` names another build
  of it; `ONNXSIM_PROVED_AUTOGRAD=0` switches it off.
- The macOS, Windows and Pyodide wheels and the C++/browser path have no
  library (the compiler behind it targets x86-64, arm64 and riscv64 through
  QBE, and has only been run on Linux), and use the hand-written rules.

What happens to a slice:

- one the proof covers gets the proved gradient; several seeds are summed,
  and a target the slice itself computes is differentiated from the slice
  without the node computing it;
- one it refuses is left to the hand-written rules, with the builder
  untouched. `ONNXSIM_PROVED_AUTOGRAD_STRICT=1` makes the refusal an error;
- an op with a rule registered through `register_gradient` keeps its slice on
  the hand-written path: that registration is the caller's override.

`proved_grad.engine_counts` says how many calls each implementation answered,
`proved_grad.last_refusal` why the proved one last declined, and
`proved_grad.refusal_counts` every reason so far. Switched off, the output is
byte for byte what it was (the C++ port's parity tests pin that, and run that
way).

What the proved path emits stays inside `graph_grad.BACKWARD_OPS`: a
broadcast is a multiplication by a constant of ones over the repeated axes,
`Sign` is two comparisons, a squeeze is a `Reshape`, and an index-table read
is a `Gather` and a mask. Only the nodes the requested gradients depend on are
added.

## What it costs

A compiled training step (`compile_training_loop`, Adam, CPU, 4 cores, median
of 30 steps), same model and data, with the library on and off. The losses
agree to six digits after 31 steps in every row.

| model | step, proved | step, hand-written | step graph, proved | step graph, hand-written |
| --- | --- | --- | --- | --- |
| MLP, 3 `Gemm` layers of 256, batch 64 | 1.33 ms | 1.23 ms | 81 kB | 81 kB |
| transformer block, hidden 128, 32 tokens, batch 8 | 4.12 ms | 3.35 ms | 340 kB | 167 kB |
| CNN, 3x32x32, 16 and 32 channels, batch 8 | 3.58 ms | 4.81 ms | 834 kB | 286 kB |
| CNN, 3x96x96, 32 and 64 channels, batch 8 | 56.9 ms | 78.7 ms | 12.5 MB | 2.3 MB |

Two things stand out. The normalizations cost time: the proved gradient of a
`LayerNormalization` recomputes its mean and spread rather than reading them
from the forward node, which shows in the transformer row. And the index
tables of a convolution cost size: one entry per kernel position per output
position, twice, so the step graph grows with the feature map -- 5x in the
last row, and proportionally more for larger images. Building the larger CNN
took 1.9 s against 0.3 s.

The hand-written rules are still there, for the slices the proof does not
cover and for the platforms without the library.
