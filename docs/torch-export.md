# Exporting PyTorch spectrogram / attention models

`onnxsim.export_torch_model(model, example_inputs, path, ...)` exports any
`nn.Module` on torch's **dynamo** exporter (`torch.export`) -- unmodified, with no
monkeypatching of `torch` -- and handles what a plain `torch.onnx.export` leaves
open for spectrogram and attention models. It needs torch >= 2.9 and onnxscript.

| Piece | What happens |
|---|---|
| `torch.stft` | torch's own translation: the native ONNX `STFT` op (no DFT-basis constant) |
| `torch.istft` | torch's decomposition yields a graph onnxruntime rejects, so `aten.istft` is replaced by a registered translation that emits one `ai.onnxsim::ISTFT` node; its function body is embedded in the model (`onnxsim.attach_istft_function`) so any runtime can run it |
| `scaled_dot_product_attention` | at opset >= 23 the native `Attention` op; a non-causal call whose scores would exceed `attention_max_score_elements` is split along the query axis (identical result) |
| big intermediate activations | `chunk_modules` slices named sub-modules along one dim so each one's widest tensor stays under `max_activation_elements` |
| batch size | `batch_loop=True` exports at batch 1 and wraps the graph in an ONNX `Loop`: dynamic batch, one sample at a time |
| a repeated block | write it as `torch.while_loop` with a counter (needs torch >= 2.11) to get an ONNX `Loop`; `simplify(..., fix_inputs={"r": 4})` then sets the number of passes and unrolls it. [Accuracy of simplified looped models](looped-convnext-accuracy.md) |

`ai.onnxsim::ISTFT` (`contrib_schemas.cpp`; domain `ai.onnxsim`, never
`com.microsoft`) computes `torch.istft(view_as_complex(spec), ...)` on the
real-pair layout `[N, F, T, 2]`. Its function body is authored in onnxscript
(`scripts/codegen/generate_istft_function_template.py`) and checked in as
`contrib_schemas_istft_template.gen.h` and `onnxsim/istft_function.py`;
`tests/test_istft_op.py` keeps them in sync. The inverse-DFT basis is computed
inside the body, so the model carries no `n_fft x n_fft` constant. `length` is
supported up to the number of samples the transform yields.

## Why the translations are registered through a private torch API

`aten.istft` survives as a single node in the exported program, so a translation
can replace it. But the public `custom_translation_table` hard-codes
`is_complex=False` (torch has a TODO for it) and the dispatcher only considers
complex-flagged translations for a complex input, so a public registration is
never selected for `istft`. `export_torch_model` therefore builds torch's
registry itself (`torch.onnx._internal.exporter`) and registers with
`is_complex=True`. If that private API is missing or changes, the export fails with
a clear error. The two translations are also the only places this module depends
on it.

## Memory

Three independent mechanisms, all exact:

1. `Attention` + query chunking -- onnxruntime's CPU `Attention` kernel (and any
   decomposed fallback) still materialises `B*H*Lq*Lk` scores, so calls above
   `attention_max_score_elements` are split.
2. Module chunking (`chunk_modules`, `max_activation_elements`; for DeFormer
   `[("ResidualAttention", 0), ("ResidualMLP", "auto")]`) -- a selector is a class,
   a name or a predicate, optionally `(selector, dim)`; `"auto"` picks the largest
   non-feature dim, which matters for DeFormer's bottleneck MLP (`[1, K, Fr, T, C]`,
   a unit batch). This wraps module `forward`, because it changes the model's
   structure, which an op translation cannot.
3. Chunks are chained with a data dependency (an `IsNaN` term, not `0 * x`, which
   simplifiers fold away) because onnxruntime otherwise schedules independent
   chunks breadth-first and keeps all of them alive.

Both budgets are in float elements and bound the *widest single tensor*; a chunk's
real working set is several times that. Measured on the full 1 s / 12-stem
DeFormer-S (random weights, CPU onnxruntime 1.29):

* dynamo path, default budgets (2^25): **peak 5.83 GB**, 64 s, 9,022 nodes, output
  matching the earlier torch-verified reference to 4.9e-7.
* A budget sweep on the *previous* (TorchScript) exporter, same chunking logic,
  gave: 2^27 -> 12.8 GB, 2^25 -> 5.8 GB, 2^23 -> 4.8 GB (91k nodes). Not repeated on
  the dynamo path.
* Without the `Attention` op and chunking, onnxruntime asked for a single 7.3 GB
  scores buffer at 1 s of audio.

The ~4-5 GB floor is the 210 MB latent tensors and their permute/reshape copies.

## Batched runs

A graph exported at batch 1 has the batch size baked in, and exporting at batch B
multiplies live activations by about B (full DeFormer-S, previous exporter: 5.8 GB
at batch 1, 8.1 GB at batch 2). `batch_loop=True` (`onnxsim.wrap_in_batch_loop`,
usable on any batch-1 `ModelProto`) wraps the graph in an ONNX `Loop` over the
batch axis; onnxruntime runs one sample per iteration and frees its intermediates.
Measured on the previous exporter's graph: peak 4.9-5.2 GB for batch 1/2/4/6.
Verified on the dynamo path against torch at batch 1 and 3 (reduced DeFormer-S, ~1e-6).
Samples run sequentially, so time is linear in batch (~80 s/sample here). Assumes
every input/output carries the batch on axis 0.

## Dynamic axes

`export_torch_model(..., dynamic_axes={"x": {0: "batch", 1: "time"}})` (ONNX-style:
input name -> axis -> name; inputs sharing a name share a size) makes those axes
dynamic and names them in the graph. `dynamic_shapes=` takes torch.export's own spec
instead. Verified on small models: the STFT/ISTFT model and attention both export
with a dynamic batch *and* a dynamic time/sequence axis and match torch at other
sizes (the `ISTFT` op computes its frame count from the input at run time).

Things to know:

* **Give the example input size >= 2 along every dynamic axis.** torch.export always
  specializes a dimension whose example size is 0 or 1.
* **A model can pin an axis**: a length assert, constants built from the size, or
  size-dependent control flow make torch.export quietly specialize it to the example
  value, and the graph then rejects every other size. This is checked after the
  export and raises `ValueError` naming the axis, instead of handing back a graph
  that is static in disguise. DeFormer's time axis is such a case by design
  (`segment_samples` "fixes the latent grid"): only its batch can be dynamic.
* **Module chunking needs static sizes.** A module that sees a dynamic dimension is
  run whole, with a warning (22 modules for a DeFormer-S with a dynamic batch), so a
  dynamic batch through `dynamic_axes` gives up the memory bound -- fine for small
  models, an OOM at DeFormer's real size. Use **`batch_loop=True`** for a dynamic
  batch that keeps chunking and batch-1 memory (it is the default recommendation
  for DeFormer); `dynamic_axes` for axis 0 is rejected together with it.

## The real segment length (4 s) -- known limit

All numbers above are for a 1 s segment, which is *not* what DeFormer's pretrained
checkpoints use: its config sets `segment_samples: 176400` (4 s), "part of the
architecture (fixes the latent grid)". At 4 s (full DeFormer-S, random weights,
CPU onnxruntime 1.29, default budgets):

* the model **exports and runs**, correctly, but peaks at **~13-14 GB** -- it fits a
  16 GB machine with little margin and will OOM on anything smaller;
* the export takes ~2 min with `optimize=False` (115k nodes) but **over 30 min with
  torch's default `optimize=True`**, whose rewrite pass is roughly quadratic in graph
  size -- use `optimize=False` for graphs this large;
* the encoder is not the problem (0.8 GB); the bottleneck blocks are. One block peaks
  at 2.4 GB, three at 10.2 GB, six at 10.5 GB, and memory rises in steps at module
  boundaries (about +3.5 GB each) and is released only later, even though each
  attention/MLP part alone stays under 2 GB;
* PyTorch eager with the *same* chunking peaks at 4.5 GB for three blocks (10.9 GB
  unchunked), so the chunking is sound in principle; onnxruntime's execution of the
  chunked graph retains about the same as the unchunked model. Not caused by glibc
  heap fragmentation (forcing `mmap` for allocations >= 1 MB changed nothing), nor
  fixed by `ORT_DISABLE_ALL`, `PRIORITY_BASED` execution order or one thread.

The module-boundary tensors come from DeFormer's own `permute`/`reshape` between
the time- and frequency-attention steps, which module-level chunking cannot avoid.
Not solved; see the open question in the PR.

## Limits

* The time axis of a model using `torch.istft` should be static (the frame count is
  baked into the overlap-add).
* Below opset 23 attention stays decomposed and is not chunked.
* Not run: this branch's own `simplify` on these graphs (the C++ extension is not
  built in the dev container); a trained DeFormer checkpoint.
