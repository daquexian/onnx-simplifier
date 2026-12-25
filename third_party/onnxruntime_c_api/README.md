`onnxruntime_c_api.h` from [ONNX Runtime](https://github.com/microsoft/onnxruntime)
v1.16.0 (MIT, see `LICENSE`), unmodified. `onnxsim/fitq_ort_kernels.cpp` compiles
against it.

It is deliberately an old version: ONNX Runtime accepts a custom-op library built
for an older API but not one built for a newer API, so this version is the oldest
runtime the library supports. 1.16 is the first with the error-returning kernel
callbacks.
