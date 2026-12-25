/*
 * SPDX-License-Identifier: Apache-2.0
 */
#include "runtime_ort.h"

#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#include "onnxruntime_cxx_api.h"

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace onnxsim {
namespace {

using GetApiBaseFn = const OrtApiBase*(ORT_API_CALL*)();

// The library is never unloaded: the environment and any tensor it handed out
// may live until the process ends.
GetApiBaseFn Open(const std::string& path, std::string* error) {
#ifdef _WIN32
  HMODULE handle = ::LoadLibraryA(path.c_str());
  if (handle == nullptr) {
    *error = path + ": LoadLibrary error " + std::to_string(::GetLastError());
    return nullptr;
  }
  auto fn = reinterpret_cast<GetApiBaseFn>(
      reinterpret_cast<void*>(::GetProcAddress(handle, "OrtGetApiBase")));
#else
  // RTLD_LOCAL: the library's own symbols must not serve anyone else's lookups.
  void* handle = ::dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (handle == nullptr) {
    const char* reason = ::dlerror();
    *error = reason != nullptr ? reason : path + ": dlopen failed";
    return nullptr;
  }
  auto fn = reinterpret_cast<GetApiBaseFn>(::dlsym(handle, "OrtGetApiBase"));
#endif
  if (fn == nullptr) {
    *error = path + ": not an ONNX Runtime library (no OrtGetApiBase)";
  }
  return fn;
}

const OrtApi* Load() {
  std::vector<std::string> candidates;
  const char* chosen = std::getenv("ONNXSIM_ORT_LIBRARY");
  if (chosen != nullptr && *chosen != '\0') {
    candidates = {chosen};
  } else {
#if defined(_WIN32)
    candidates = {"onnxruntime.dll"};
#elif defined(__APPLE__)
    candidates = {"libonnxruntime.dylib", "libonnxruntime.1.dylib"};
#else
    candidates = {"libonnxruntime.so.1", "libonnxruntime.so"};
#endif
  }
  std::string errors;
  for (const std::string& path : candidates) {
    std::string error;
    if (GetApiBaseFn get_api_base = Open(path, &error)) {
      const OrtApiBase* base = get_api_base();
      if (const OrtApi* api = base->GetApi(ORT_API_VERSION)) return api;
      error = path + ": ONNX Runtime " + base->GetVersionString() +
              " is too old, 1." + std::to_string(ORT_API_VERSION) +
              " or later is needed";
    }
    errors += (errors.empty() ? "" : "; ") + error;
  }
  throw std::runtime_error(
      "this build of onnxsim loads ONNX Runtime at run time and could not (" +
      errors +
      "). Set ONNXSIM_ORT_LIBRARY to the path of the ONNX Runtime shared "
      "library, pass an executor of your own, or turn constant folding off");
}

}  // namespace

void LoadRuntimeOrt() {
  // A static whose initializer throws is initialized anew by the next call.
  static const bool loaded = [] {
    Ort::InitApi(Load());
    return true;
  }();
  (void)loaded;
}

}  // namespace onnxsim
