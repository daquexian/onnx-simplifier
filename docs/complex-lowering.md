# Exporting STFT/iSTFT models (complex-free)

ONNX has a `COMPLEX64` dtype but almost no operator that accepts it, and
`torch.onnx.export` cannot emit `view_as_complex` / `torch.istft`. onnxsim
therefore carries spectrograms as **real pairs** (`[..., 2]` = re, im) and
lowers the two waveform/spectrogram boundaries to standard ops.

| Helper | Does |
|---|---|
| `onnxsim.real_stft` | `view_as_real(torch.stft(...))` as one `Conv1d` against a constant windowed-DFT basis |
| `onnxsim.real_istft` | `torch.istft` as `ConvTranspose1d` + window-envelope division |
| `onnxsim.patch_packed_stft(model)` | swaps a DeFormer-style model's `_stft`/`_istft` for the above |
| `onnxsim.export_torch_model(model, inputs, path, ...)` | model-agnostic export: lowers `torch.stft`/`istft` for the duration of the export (no model changes), optional `ISTFT`/`Attention` ops, bounded memory, optional simplify |

`istft_op=True` exports the inverse as a single `ai.onnxsim::ISTFT` node
instead (see `contrib_schemas.cpp`; domain `ai.onnxsim`, never
`com.microsoft`). The model embeds the op's function body
(`onnxsim/istft_function.py`, kept identical to the C++ copy by
`tests/test_istft_op.py`), so any runtime can execute it. The inverse-DFT basis
is computed inside the body, so the model carries no `n_fft x n_fft` constant.

Notes
- DeFormer-S exported this way matches PyTorch to ~1e-6 in onnxruntime.
- Memory (what actually bounds it). `export_torch_model` exposes three
  independent mechanisms, all exact:
  1. `attention_op=True` -- every 4-D SDPA call becomes an opset-23 `Attention`
     node (`onnxsim.sdpa_export`; exported at opset 20, the TorchScript
     exporter's ceiling, then converted to 23).
  2. Query chunking -- a non-causal attention whose scores would exceed
     `attention_max_score_elements` is split along the query axis (onnxruntime's
     CPU `Attention` kernel still materialises the scores).
  3. Module chunking (`chunk_modules`, `max_activation_elements`; for DeFormer
     `chunk_modules=[("ResidualAttention", 0), ("ResidualMLP", "auto")]`) --
     `ResidualAttention` blocks are sliced along their batch axis and
     position-wise `ResidualMLP` blocks along their largest token axis
     (`chunk_module_batches`, selector `(selector, dim)`, `"auto"` = largest
     non-feature dim). This matters because DeFormer's bottleneck MLP sees a
     unit batch (`[1, K, Fr, T, C]`): slicing dim 0 alone leaves its
     `[102672, 2048]` hidden layer (841 MB x several live) whole.
  Slices are chained with a data dependency (`sequence_after`, an `IsNaN` term
  -- not `0 * x`, which simplifiers fold away) because onnxruntime otherwise
  schedules independent chunks breadth-first and keeps all of them alive.
  Both budgets are in float elements and bound the *widest single tensor*; a
  chunk's real working set is several times that.

  Measured on a full 1 s / 12-stem DeFormer-S (random weights, CPU
  onnxruntime 1.29, one process, peak RSS; output bit-identical to the
  unchunked export in every row):

  | budget (elements) | nodes (raw) | peak RSS |
  |---|---|---|
  | decomposed attention, no chunking | ~7.8k | OOM (single 7.3 GB buffer) |
  | 2^27 (512 MB) | 9.6k | 12.8 GB |
  | **2^25 (128 MB, default)** | 25k | **5.8 GB** (5.55 GB simplified) |
  | 2^23 (32 MB) | 91k | 4.8 GB |

  The floor (~4-5 GB) is the 210 MB latent tensors and their permute/reshape
  copies, not attention or MLP hidden layers.
- Batched runs: a graph exported at batch 1 has the batch size baked in (it
  rejects any other batch), and re-exporting at batch B multiplies the live
  activations by about B -- full DeFormer-S needs 5.8 GB at batch 1 but 8.1 GB at
  batch 2 (~2.3 GB per extra sample), so a modest batch runs out of memory.
  `export_torch_model(..., batch_loop=True)` exports at batch 1 and wraps the
  graph in an ONNX `Loop` over the batch axis (`onnxsim.wrap_in_batch_loop`,
  usable on any batch-1 `ModelProto`): the batch is dynamic and onnxruntime runs
  one sample per iteration, freeing its intermediates each time. Measured on the
  same full DeFormer-S (peak RSS, CPU onnxruntime 1.29):

  | batch | static export | `batch_loop` |
  |---|---|---|
  | 1 | 5.8 GB | 4.9 GB |
  | 2 | 8.1 GB | 5.2 GB |
  | 4 | out of memory (extrapolated ~13 GB) | 5.1 GB |
  | 6 | out of memory | 5.2 GB |

  Outputs match the static batch-2 export to 4e-7. Samples run sequentially, so
  wall time is linear in batch (~80 s/sample here), as it is without the loop on
  this CPU. Assumes every input/output carries the batch on axis 0.
- Simplifying a finely chunked graph: the released onnxsim 0.8.1 wheel runs
  out of memory (and can segfault under an address-space limit) in *constant
  folding* on the 25k-node default export; `simplify_kwargs={"skip_constant_folding":
  True}` simplifies it in ~4 s / 2 GB (25,070 -> 11,258 nodes) with all
  ordering edges intact. Not tried with this branch's own `simplify` (its C++
  extension is not built in the dev container).
- `ISTFT` has no `length` argument; slice the output afterwards.
