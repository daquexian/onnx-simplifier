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

Refused, as the rules this replaced refused them: `Max`/`Min` of three or
more operands, pooling with `ceil_mode`, a `Cast` to a non-float type or to
float32 itself, `Gather` with indices of rank above 1 that are only known at
run time.

## `build_backward` is it

`graph_grad.build_backward` -- and so `apply_qat`, `train_lora`,
`compile_training` and everything else that differentiates through it --
emits what the library answers; there is no other implementation behind it.

- Every build compiles the library in (see "Platforms").
  `ONNXSIM_PROVED_AUTOGRAD=/path/to/libonnx_autograd.so` names another build
  of it. Without a library, `build_backward` raises
  `ProvedAutogradUnavailable`.
- A slice the proof covers gets the proved gradient; several seeds are
  summed, and a target the slice itself computes is differentiated from the
  slice without the node computing it.
- A slice it does not cover is refused (`UnsupportedOpError`) with the
  builder untouched.
- An op with a rule registered through `register_gradient` is where the
  slice is cut (see "Rules registered by the caller").
- The C++ API (`BuildBackward` in `graph_grad.h`, behind the LoRA and QAT
  entries, the pass registry and the browser build) is a client of the same
  library, linked in as the same generated C.

What the proved path emits stays inside `graph_grad.BACKWARD_OPS`: a
broadcast is a multiplication by a constant of ones over the repeated axes,
`Sign` is two comparisons, a squeeze is a `Reshape`, and an index-table read
is a `Gather` and a mask. Only the nodes the requested gradients depend on are
added. A weight broadcast over a batch for a matrix product is not written out:
`MatMul` broadcasts it.

## Platforms

The library is one Lean module, compiled by nfcxx's Lean frontend to portable
C (`third_party/proved_autograd`). There is one copy of it in a wheel: it is
linked into onnxsim's extension (`CMakeLists.txt`, `ONNXSIM_PROVED_AUTOGRAD`),
where the C++ API and `onnxsim.proved_grad` both call it.

| wheel | where the library is | compiled by |
|---|---|---|
| Linux x86-64, arm64 | the extension | the manylinux container's gcc |
| macOS | the extension | the runner's clang |
| Windows | the extension | llvm-mingw, cross-compiled |
| Pyodide (wasm32) | `libonnx_autograd.so` beside it, an Emscripten side module loaded with `ctypes` | `emcc` |

Under Pyodide the extension has a copy too, but it is the file that is tested
there, so it is the file that is used. A build with MSVC, which cannot compile
the runtime, also gets a file, when there is a gcc to make it.
`ONNXSIM_PROVED_AUTOGRAD` names another build (`scripts/build_proved_autograd.sh`
makes one, from the C or from nfcxx's assembly form) and is used before the
extension's.

The portable C form (`lean-pathb-run.sh -c` in nfcxx) is the same lowered
module written as C99 instead of assembly, with the runtime built without its
POSIX-only parts. Built on Linux it answers every fixture as the assembly
build does, and the whole gradient suite passes on it; built for wasm32 (WASI
and Emscripten) it answers the same fixtures identically. On every pull request
`build-and-test.yml`'s wheel jobs build it by itself with each platform's own
compiler and compare with the fixtures (`scripts/check_proved_autograd.py`,
standard library only), and run the gradient tests on the wheel;
`proved-grad.yml` checks the proofs, that the committed C is what nfcxx
generates, and the C inside Pyodide.

The library also carries the proved arithmetic of symbolic sizes and integer
accumulators: see [proved-arith.md](proved-arith.md).
Its short requests run on the caller's stack, on every platform.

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

CI has run it on Linux x86-64 and arm64, macOS arm64, Windows, s390x (big
endian, under qemu) and Pyodide.

The C++ library links the same generated C (`CMakeLists.txt`,
`ONNXSIM_PROVED_AUTOGRAD`). MSVC cannot compile it (the runtime uses GNU C),
so an MSVC build goes without and `BuildBackward` refuses there; the Windows
wheels are built with llvm-mingw, which can. The Emscripten build compiles it
without threads and with a 1 MB stack; that build has not been run with it.

## What it costs

A compiled training step (`compile_training_loop`, Adam, CPU, 4 cores, median
of 30 steps), same model and data, with the library on and off. The losses
agree to six digits after 31 steps in every row.

| model | step, proved | step, hand-written (removed) | step graph, proved | step graph, hand-written (removed) |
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
  symbolic batch is fine: the tables are those of one sample); and a reshape
  that would need a size it can neither copy nor work out (`[N*L, 4]` back to
  `[N, L, 4]`).
- **Sizes that must agree.** Two different names, a name and a number, or
  dimensions ONNX left without a name, where the sizes have to be the same
  (operands that broadcast, the inner sizes of a `MatMul`): refused by
  default, since the shape check has to hold for every assignment. Pass a
  list as `assumptions=` (`build_backward`, `build_backward_proved`; in C++
  `BuildBackwardSymbolic`'s last argument, in the pass `unify: true`) and
  they are taken to be equal instead; each pair so assumed is appended to it,
  by the names the caller gave -- `("N", "M")`, `("3", "K")`, a dimension
  without a name by its place, `"B[0]"`. The gradient graph is right for the
  runs in which the assumptions hold, and the proof is about the slice with
  one name for the two sizes. Accepting them is the caller's decision: two
  sizes that only broadcast because one is 1 when the graph runs are not
  equal, and the graph built on that assumption would be wrong for that run.
  `N` against `2*N` has no such reading and stays refused.
- **Names that are products.** A `dim_param` such as `2*N` or `N*L` is read
  as the product of its factors, in both clients.
- **In C++.** `BuildBackwardSymbolic` takes shapes whose dimensions are a
  number, a name, or neither (`GradDim`); the pass reads `dim_param`. It used
  to refuse any symbolic dimension.

One gradient graph, run at several sizes, gives what the graph built for each
size gives: `tests/test_proved_grad.py` checks that for an MLP, broadcasting,
attention, `LayerNormalization`, a convolution with a symbolic batch, and
permutations, slices, gathers and reshapes under one. This is more than the
hand-written rules did with a `str` dimension: they refused a `ReduceMean`
over one, and failed on a `Reshape`.

### Parts of a symbolic axis

Slices, zero pads, `Concat`, `Split` before the axis, and `Gather` of
constant places differentiate along an axis of unknown size: `logits[:, :-1]`,
`x[:, -3:]`, `x[:, 0]`, a prefix put before a sequence. With a known size the
gradient of a slice is a `Gather` through an index table; no table can be
written for an unknown one, so there it is a `Pad` with constant amounts, or,
where the amount is not a number, a `Concat` with zeros, and the gradient of
those is a `Slice`. That is why the three are in `BACKWARD_OPS`: the WebGPU
and WebNN providers list them at any rank (`qat_graph.py` has the
conditions). `step_next_token.onnx`, which holds all three, was run in
Chromium on WebGPU and on WebNN (its cpu device), with every node placed
there. They are emitted along a symbolic axis only, so no graph with static
shapes changed.

- **The size that is left** is `L-1`, which a shape may also say (`"L-1"`,
  `"L - 1"`, `"L+2"`). The graph is right for sizes that have the places
  named: `L` of at least 3 for `x[:, :3]`.
- **Names shape inference makes up** (`unk__0`) need no assumption. A name
  that no input of the slice has says nothing but "the size of this tensor",
  and is read as what the program works out. A name an input has is a claim
  about that input and is checked: `[N, L-1]` against an input `[N, M]` is
  refused, or reported as `("L-1", "M")` with `assumptions=`.
- **Still refused:** a `Concat` of two operands of unknown size (the slice
  back would have no constant bound), places counted from both ends in one
  `Gather`, and a step other than 1.

### Images of varying size

A convolution or pool with a symbolic channel or spatial size stays refused:
its gradient is an index table, and `qat_graph.py` says why `Conv` and
`ConvTranspose` are not in the set. What serves instead is a graph per size.
`compile_training_loop` does that: a model whose inputs have dimensions of no
fixed size is compiled once for each combination of sizes the feeds bring,
with one set of parameters and optimizer state across them, and the last
eight are kept (`MAX_COMPILED_SIZES`). `step_graph` is not available before
the first call then, and `quantize_forward` needs static shapes.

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

## What is left of the hand-written rules

In Python, nothing. `onnxsim/graph_grad.py` was some 3600 lines with a rule
per op; it is the interface now (`build_backward`, `SUPPORTED_OPS`,
`BACKWARD_OPS`, the registry), and every gradient it returns comes from the
library. There is no fallback: a slice the proved implementation refuses is
an `UnsupportedOpError`, and a build without the library a
`ProvedAutogradUnavailable`. `build_backward(..., rules=...)` now adds rules
for one call (it used to replace the table); `pocketrl` passes its `Pow` and
`Cast` rules that way. Gone with the rules: the Z3 checks of seven of them
(`tests/test_formal_verify_grad_*.py`), the templated-rule comparison, and
the Python half of the Python/C++ parity tests.

The bridge itself is thin. `proved_grad.py` was 2020 lines of translation: it
read each op's attributes and constant operands, built index tables, and
turned the library's instructions into ONNX nodes. All of that now lives
beside the proof, in nfcxx's `lean/Autograd/Onnx.lean` and `Emit.lean`, and
the module (540 lines) serializes the slice as it is and writes down the
nodes and initializers that come back. It is still not proved; it is in one
place, for every caller.

In C++, nothing either. `graph_grad.cpp` was 3000 lines of the same rules,
transcribed node for node from the Python, and `ported_graph_grad.cpp` held
the rest; `graph_grad_templates_gen.{h,py}` were eleven of them written a
third time in onnxscript. `graph_grad.cpp` is now the client `proved_grad.py`
is, in C++ (630 lines): it serializes the slice, calls the library, and
appends what comes back to the `GraphBuilder`. The two clients are held to
each other: `tests/test_proved_grad.py` builds every case through both and
compares the bytes, and `qat_parity_fixtures.txt` is regenerated from the
Python and checked against the C++ (`qat_graph_parity_test`). The parity
contract used to be "the same rules, written twice, emitting in the same
order"; it is now "the same text to the library".

What changed for a C++ caller: `BuildBackwardWithTemplatedRules`,
`BuildBackwardWithHandWrittenRules`, `BuildBackwardWithExtraRules` and the
pass option `rules` are gone (there is one implementation); emitted names are
`<prefix>proved_<n>_<k>`; a builder set to float64 gets float64 constants and
masks; what the C++ rules refused and the library proves (a `PRelu` slope
per channel, for one) is differentiated.
Symbolic dimensions go through `BuildBackwardSymbolic` (see "Symbolic
dimensions").

What the proved path does differently from the rules it replaced, for a
caller: the step graph is larger where a convolution is involved (see "What
it costs"); a tie in a `Max` or a pool is shared the same way; a gradient
graph may recompute a forward value the caller's graph does not name; and a
symbolic size is supported in more places (see "Symbolic dimensions").
