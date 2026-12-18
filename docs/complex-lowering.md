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
| `onnxsim.export_deformer_onnx(model, path)` | patch, export (fixed shape), optionally simplify |

`istft_op=True` exports the inverse as a single `ai.onnxsim::ISTFT` node
instead (see `contrib_schemas.cpp`; domain `ai.onnxsim`, never
`com.microsoft`). The model embeds the op's function body
(`onnxsim/istft_function.py`, kept identical to the C++ copy by
`tests/test_istft_op.py`), so any runtime can execute it. The inverse-DFT basis
is computed inside the body, so the model carries no `n_fft x n_fft` constant.

Notes
- DeFormer-S exported this way matches PyTorch to ~1e-6 in onnxruntime.
- Attention memory: by default the exported attention is the decomposed
  `MatMul`/`Softmax` form, which materialises `B*H*Lq*Lk` scores (a 1 s,
  12-stem DeFormer-S asks onnxruntime for a single ~7.3 GB buffer).
  `export_deformer_onnx(..., attention_op=True)` exports every 4-D
  `scaled_dot_product_attention` as an opset-23 `Attention` node
  (`onnxsim.sdpa_export`; the TorchScript exporter stops at opset 20, so the
  model is exported at 20 and converted to 23). onnxruntime 1.29's CPU
  `Attention` kernel still materialises the scores, so non-causal calls whose
  scores exceed `attention_max_score_elements` (default 2^27 floats) are also
  split along the query axis -- identical result, bounded peak memory on any
  runtime. With both, the full 1 s / 12-stem DeFormer-S runs in onnxruntime
  (peak ~10 GB RSS on CPU, output matches PyTorch to ~1e-6). A runtime with a
  fused attention kernel can pass `attention_max_score_elements=None` to keep
  one `Attention` node per call. Masked / dropout / 3-D SDPA calls keep
  PyTorch's normal decomposition.
- `ISTFT` has no `length` argument; slice the output afterwards.
