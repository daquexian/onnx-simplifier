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
- The exported attention is the decomposed `MatMul`/`Softmax` form, so peak
  memory grows with `(slots x frames)^2`: a 1 s, 12-stem DeFormer-S needs a
  ~7 GB score buffer in onnxruntime on CPU. Export a shorter
  `segment_samples`, fewer stems, or use a runtime with a fused attention kernel.
- `ISTFT` has no `length` argument; slice the output afterwards.
