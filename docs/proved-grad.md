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

| ONNX op | gradient emitted |
| --- | --- |
| `Add`, `Sub`, `Neg`, `Identity` | `g`, `-g` |
| `Mul` | `g * b`, `g * a` |
| `Exp` | `g * y` |
| `Tanh` | `g * (1 - y * y)` |
| `Sigmoid` | `g * (y * (1 - y))` |
| `Relu` | `g * Sign(y)` |
| `MatMul` (matrices) | `g @ b^T`, `a^T @ g` |
| `Transpose` (matrices) | `g^T` |

Elementwise operands must have the same shape. A slice that needs
broadcasting, another op, or an attribute is refused with
`graph_grad.UnsupportedOpError`.

## What is not proved

- `onnxsim/proved_grad.py` itself: the text it writes for the library and the
  nodes it builds from the answer. `tests/test_proved_grad.py` covers that
  layer with the finite-difference experiment of `tests/test_graph_grad.py`.
- That the Lean meaning of an op is what a runtime computes for the ONNX op
  of the same name.
- Floating point: the proof is over a ring.
- The derivative table the theorem is stated against. It is the definition of
  "derivative" here (`Relu` has derivative 0 at 0, as in `graph_grad`).
- The compiler. nfcxx's Lean frontend compiles the proved definition; the
  frontend is tested against Lean's own compiler, not verified.

## Using it

Build the library in an nfcxx checkout (Lean 4 via elan, and QBE):

    scripts/lean-pathb-run.sh -l libonnx_autograd.so lean/AutogradMain.lean \
        Nfcxx.Autograd.differentiateText

Then:

    ONNXSIM_PROVED_AUTOGRAD=/path/to/libonnx_autograd.so pytest tests/test_proved_grad.py

```python
from onnxsim import proved_grad
grads = proved_grad.build_backward_proved(b, nodes, shapes, {"Y": "dY"}, ["W"])
```

The signature is `graph_grad.build_backward`'s. Nothing in onnxsim calls it
yet: `apply_qat` and the other training entry points still use `graph_grad`.
Without the library it raises `ProvedAutogradUnavailable`; it never falls
back silently.
