// SPDX-License-Identifier: Apache-2.0
//
// Calls the machine-checked arithmetic of nfcxx's lean/Arith, which is linked
// in as generated C together with the proved autograd
// (third_party/proved_autograd; docs/proved-arith.md).
//
// A target that links the library compiles its sources with
// ONNXSIM_HAVE_PROVED_ARITH. The standalone unit tests and MSVC builds do not,
// and callers then use their own code.

#pragma once

#include <cstdint>
#include <optional>
#include <string>

namespace onnxsim {

// The answer to `request` (nfcxx's lean/Arith/Text.lean has the format)
// without its leading "ok\n". nullopt when this build has no library.
// Throws std::overflow_error when a number does not fit 64 bits, and
// std::invalid_argument when the request itself is refused.
std::optional<std::string> ProvedArith(const std::string& request);

// The most products of an int8 weight within +-127 and a uint8 activation less
// its zero point that an int32 accumulator can sum without ever wrapping
// around: 66311. Proved exact: safe up to it, and one more can wrap.
std::int64_t MaxSafeInt32Depth();

}  // namespace onnxsim
