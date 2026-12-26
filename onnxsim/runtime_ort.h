/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * ONNX Runtime loaded at run time (ONNXSIM_RUNTIME_ORT) rather than linked, so
 * that building onnxsim needs neither an ONNX Runtime build nor a download.
 */
#pragma once

namespace onnxsim {

// Loads the ONNX Runtime shared library and points the Ort:: C++ API at it.
// Does nothing once that has succeeded; after a failure the next call tries
// again. The library is the file ONNXSIM_ORT_LIBRARY names or, when that is
// unset, the platform's usual name on the loader's search path. Throws
// std::runtime_error, saying what was tried, when none can be used.
void LoadRuntimeOrt();

}  // namespace onnxsim
