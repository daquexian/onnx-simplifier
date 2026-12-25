// SPDX-License-Identifier: Apache-2.0
//
// Places of tensors in one block of memory. The placement is `plan` of nfcxx's
// lean/Arith/Plan.lean, proved for every input (docs/proved-arith.md): two
// tensors whose lifetimes meet never share a byte, unless one is written over
// the other, which it names as a donor and which nobody reads afterwards; and
// every tensor lies within the arena. That the arena is as small as it could be
// is not claimed.

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace onnxsim {

struct ArenaTensor {
  std::int64_t size = 0;
  // The nodes it is alive at: from the one that writes it to the last that
  // reads it, both included.
  std::int64_t first = 0;
  std::int64_t last = 0;
  // Earlier tensors (by index) that the node which writes this one may
  // overwrite with it, the preferred one first. One is taken only if this is
  // its last read and the sizes agree.
  std::vector<std::size_t> donors;
};

struct Arena {
  std::int64_t bytes = 0;
  std::vector<std::int64_t> offsets;  // of the tensors, in their order
};

// Best fit, the largest first; ties in the order given.
Arena PlaceInArena(const std::vector<ArenaTensor>& tensors);

// In C++, for builds without the proved library, and to compare with it
// (proved_graph_test.cpp).
namespace unproved {
Arena PlaceInArena(const std::vector<ArenaTensor>& tensors);
}  // namespace unproved

}  // namespace onnxsim
