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

## Where the library comes from

This repository carries the proved code as generated C:
`third_party/proved_autograd` holds the module nfcxx's Lean frontend writes
for `lean/Autograd` (`module.c.xz`, 1.4 MB), its runtime, the fixtures, and
`NFCXX_REF`, the nfcxx commit it was generated from. `setup.py` compiles it
into the package (`scripts/build_proved_autograd.sh`, about 40 s) for every
build that does not find the library in place: a wheel, an sdist, an
editable install. It takes a C compiler and a POSIX shell.

`scripts/update_proved_autograd.sh NFCXX_DIR` regenerates it (Lean and Ruby
needed); `.github/workflows/proved-grad.yml` regenerates it from `NFCXX_REF`
and fails if the result is not byte for byte what is committed, after
checking the proofs there. Generation is deterministic.

```python
from onnxsim import proved_grad
grads = proved_grad.build_backward_proved(b, nodes, shapes, {"Y": "dY"}, ["W"])
```

The signature is `graph_grad.build_backward`'s.
`ONNXSIM_PROVED_AUTOGRAD=/path/to/library` names another build of it.

## `build_backward` uses it

`graph_grad.build_backward` -- and so `apply_qat`, `train_lora`,
`compile_training` and everything else that differentiates through it --
asks the proved implementation first whenever it is in use
(`proved_grad.enabled()`):

- **A wheel that ships the library has it on by default**: the Linux, macOS,
  Windows and Pyodide wheels are all built to (see "Platforms" below).
- `ONNXSIM_PROVED_AUTOGRAD=/path/to/libonnx_autograd.so` names another build
  of it; `ONNXSIM_PROVED_AUTOGRAD=0` switches it off.
- A packaged library that this machine cannot load is a warning, once, and
  the hand-written rules from then on; one the variable names is an error.
- The C++/browser path (`ported_graph_grad`) does not use it: it has the
  hand-written rules only.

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

## Platforms

The library is one Lean module, compiled by nfcxx's Lean frontend, in two
forms. `scripts/build_proved_autograd.sh` takes either:

| wheel | library in the package | built from | checked how |
|---|---|---|---|
| Linux x86-64, arm64 | `libonnx_autograd.so` | assembly (QBE), in the manylinux container | the gradient tests, in CI and locally |
| macOS | `libonnx_autograd.dylib` | portable C, by the runner's clang | CI only: never built or run outside it |
| Windows | `onnx_autograd.dll` | portable C, cross-compiled with llvm-mingw | cross-built locally (imports: the UCRT and `KERNEL32` only); run in CI only |
| Pyodide (wasm32) | `libonnx_autograd.so`, an Emscripten side module | portable C, by `emcc` | run locally inside Pyodide 0.29.4 with `ctypes`; CI |

The portable C form (`lean-pathb-run.sh -c` in nfcxx) is the same lowered
module written as C99 instead of assembly, with the runtime built without its
POSIX-only parts. Built on Linux it answers every fixture as the assembly
build does, and the whole gradient suite passes on it; built for wasm32 (WASI
and Emscripten) it answers the same fixtures identically. `proved-grad.yml`'s
`portable` and `pyodide` jobs build it with each platform's own compiler on
every pull request and compare with the fixtures
(`scripts/check_proved_autograd.py`, standard library only).

Two things differ by platform:

- **Where the call runs.** On Linux, macOS and Windows a call runs on a thread
  of its own with a large stack. Pyodide has no threads, so there it runs on
  the interpreter's stack, and WebAssembly's call stack is about a megabyte
  that nobody can enlarge. The first Pyodide run ended the interpreter
  ("Maximum call stack size exceeded") on a CNN with 96x96 feature maps. The
  causes were fixed in nfcxx (tail-recursive list functions, the adjoints in a
  list, the sweep as a proved loop); the build without threads is now held to
  a 256 kB stack for 3000 nodes and a 50000-entry table, and inside Pyodide a
  5000-node chain and a 200000-entry table go through. A graph deeper than
  anything tried would still end the interpreter rather than raise.
- **What has not been run.** macOS and Windows builds exist only as CI jobs
  that have not run yet. Nothing in the C is specific to Linux, and the
  Windows DLL links, but "it compiles" is all that is known until those jobs
  do run.

`ported_graph_grad` (the C++ port behind the browser build) has no proved
counterpart. The same C could be linked into it, but the bridge that turns a
graph into the library's text and its answer back into nodes exists in Python
only (`proved_grad.py`), and porting that is not done.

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
last row, and proportionally more for larger images.

Building the gradient is linear in the size of the graph. `build_backward` on
a chain of elementwise nodes with broadcasts and skip connections:

| nodes | proved | hand-written |
| --- | --- | --- |
| 2000 | 0.05 s | 0.02 s |
| 8000 | 0.25 s | 0.08 s |
| 40000 | 1.57 s | 0.49 s |

and the larger CNN above builds in 0.31 s against 0.25 s. (Before the library
kept its tables in arrays these were quadratic: 19 s for the 8000 nodes, 1.9 s
for that CNN.)

## Symbolic dimensions

A shape may hold a size only known when the graph runs (a `str`, ONNX's
`dim_param`): a batch, a sequence length. The same name is the same size.

- **What is proved.** `backward_correct_sym`: for every assignment of sizes,
  the gradient program built once for the symbolic slice is, with the sizes
  put in, the one the proof is about in that run. The proved code only copies
  dimensions, so nothing about it changed; the shape check became one that
  holds for every assignment.
- **What this module adds.** A tensor of ones and the count a mean divides by
  cannot be initializers when a size is unknown. They are built from a tensor
  the graph already has with that size along an axis (`x < x`, cast, summed
  over the other axes, plus one), with ops of `BACKWARD_OPS` only -- no
  `Shape`. A `Reshape` is told to copy a size (`0`) or work one out (`-1`).
- **What is refused.** A symbolic channel or spatial size under `Conv` or a
  pool, and anything else whose gradient is an index table along that axis (a
  symbolic batch is fine: the tables are those of one sample); two different
  symbols, or a symbol and a number, where sizes must agree; and a reshape
  that would need a size it can neither copy nor work out (`[N*L, 4]` back to
  `[N, L, 4]`).

One gradient graph, run at several sizes, gives what the graph built for each
size gives: `tests/test_proved_grad.py` checks that for an MLP, broadcasting,
attention, `LayerNormalization`, a convolution with a symbolic batch, and
permutations, slices, gathers and reshapes under one. This is more than the
hand-written rules do with a `str` dimension: they refuse a `ReduceMean` over
one, and fail on a `Reshape`.

## Rules registered by the caller

`graph_grad.register_gradient` gives an op a rule of the caller's. The slice
is cut at the nodes that have one (`proved_grad.build_backward_with_rules`):
the proved implementation differentiates what lies between, with each cut
node's output as one more input, and a cut node's rule turns the gradient of
its output into gradients of its operands, which are seeds like the caller's
own. The cut nodes are taken last to first, so each one's gradient is
complete when its rule runs. The proof covers the parts between; a rule of
the caller's is the caller's. Each cut differentiates the rest of the slice
again, so the cost grows with their number.

## Why the hand-written rules are still there

Nothing in this repository's tests needs them any more when the library is
there: the builtin ops, symbolic sizes and registered rules all run on the
proved implementation, and what it refuses (an invalid `Conv`, a `ceil_mode`
pool, a `Max` of three operands) the hand-written rules refuse too. They are
still in the tree, and still what runs, in these places:

- **`build_backward(..., rules=...)`**, a whole rule table of the caller's.
  `pocketrl` uses it for a `Pow` rule and for casts whose source type it
  knows; `tests/test_graph_grad_templates.py` uses it to compare two
  hand-written variants.
- **The fallback itself**: a slice the proved implementation refuses, or a
  library that does not load, still goes to the hand-written rules (or to
  their C++ port, which the Python rules delegate to when the extension has
  it).
- **The C++ engine.** `graph_grad.cpp` and `ported_graph_grad.cpp` are the
  same rules in C++, behind the C++ API, the LoRA entry and the browser
  build, with parity tests that pin the Python rules to them byte for byte.
  Nothing proved reaches them: the bridge is Python.
- **macOS and Windows** build the library, but it has not run there yet.

Removing them is now three steps: `rules=` callers moved to registered
rules, the Python rules and their tests deleted (and `build_backward` made to
raise where it fell back), and the bridge ported to C++ so that the C++
engine can go too.
