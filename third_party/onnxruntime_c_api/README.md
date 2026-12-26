The public headers of [ONNX Runtime](https://github.com/microsoft/onnxruntime)
v1.16.0 (MIT, see `LICENSE`), as in the NuGet package Microsoft.ML.OnnxRuntime
1.16.0 but for its CRLF line ends:

- `onnxruntime_c_api.h`, which `onnxsim/fitq_ort_kernels.cpp` compiles against;
- `onnxruntime_cxx_api.h` and the two headers it includes
  (`onnxruntime_cxx_inline.h`, `onnxruntime_float16.h`), which
  `ONNXSIM_RUNTIME_ORT=ON` builds compile against.

It is deliberately an old version. ONNX Runtime serves callers built for an older
API but not ones built for a newer API, so this version is the oldest runtime both
support. 1.16 is the first with the error-returning kernel callbacks.
