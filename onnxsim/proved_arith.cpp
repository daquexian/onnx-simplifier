// SPDX-License-Identifier: Apache-2.0

#include "proved_arith.h"

#include <cstddef>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

#ifdef ONNXSIM_HAVE_PROVED_ARITH
extern "C" {
char* leanrt_call_string(const char* in, size_t n, size_t* out_len);
char* leanrt_call_string_here(const char* in, size_t n, size_t* out_len);
void leanrt_free_string(char* s);
const char* leanrt_last_panic(void);
}
#endif

namespace onnxsim {

#ifdef ONNXSIM_HAVE_PROVED_ARITH
namespace {

std::string Call(const std::string& request) {
  // A thread per call costs more than the arithmetic: small requests run on
  // this stack. The recursion of the code is as deep as a monomial is long.
  constexpr std::size_t kSmall = 1 << 16;
  std::size_t length = 0;
  char* raw =
      request.size() <= kSmall
          ? leanrt_call_string_here(request.data(), request.size(), &length)
          : leanrt_call_string(request.data(), request.size(), &length);
  // The library computes with 64-bit integers and ends the call at the first
  // result that needs more; nothing else ends one.
  if (raw == nullptr) {
    const std::string why = leanrt_last_panic();
    throw std::overflow_error(
        why.find("64 bits") != std::string::npos
            ? "symbolic arithmetic: a number does not fit 64 bits"
            : "symbolic arithmetic: " + why);
  }
  std::string answer(raw, length);
  leanrt_free_string(raw);
  if (answer.compare(0, 3, "ok\n") == 0) return answer.substr(3);
  if (answer.find("64-bit") != std::string::npos)
    throw std::overflow_error(
        "symbolic arithmetic: a number does not fit 64 bits");
  throw std::invalid_argument("proved arithmetic: " + answer);
}

}  // namespace
#endif

std::optional<std::string> ProvedArith(const std::string& request) {
#ifdef ONNXSIM_HAVE_PROVED_ARITH
  // The tensors of a model share a few sizes, so the same small sums and
  // products are asked for again and again: the answers are kept.
  constexpr std::size_t kMaxKept = 1 << 14;
  constexpr std::size_t kMaxRequest = 1 << 10;
  if (request.size() > kMaxRequest) return Call(request);
  static std::mutex* mutex = new std::mutex;
  static auto* kept = new std::unordered_map<std::string, std::string>;
  {
    std::lock_guard<std::mutex> lock(*mutex);
    const auto it = kept->find(request);
    if (it != kept->end()) return it->second;
  }
  std::string answer = Call(request);
  std::lock_guard<std::mutex> lock(*mutex);
  if (kept->size() >= kMaxKept) kept->clear();
  kept->emplace(request, answer);
  return answer;
#else
  (void)request;
  return std::nullopt;
#endif
}

std::int64_t MaxSafeInt32Depth() {
  static const std::int64_t depth = [] {
    if (auto answer = ProvedArith("arith depth 127 255"))
      return static_cast<std::int64_t>(std::stoll(*answer));
    return static_cast<std::int64_t>(std::numeric_limits<std::int32_t>::max()) /
           (127 * 255);
  }();
  return depth;
}

}  // namespace onnxsim
