// SPDX-License-Identifier: Apache-2.0
//
// C++ port of onnxsim/view_lattice.py: exact folding of chains of layout ops
// (Transpose, Reshape, Squeeze, Unsqueeze, Flatten, Identity, Slice, Expand)
// that compose to an identity, a plain Reshape or a single Transpose, with
// DYNAMIC-SHAPE support. The algebra lives in view_lattice_core.{h,cpp}
// (dependency-free, generic over SymExpr dims/strides -- read its header for
// the rules and the "a symbolic dim is >= 1" assumption); this file is the ONNX
// adapter: shapes come from InferSymbolicShapes (sym_shape_infer.h, seeded the
// way partial_shape_eval.cpp seeds it) so a chain through `[N, 3, H, W]` folds.
//
// Registry pass (RegisterViewLatticePasses()):
//
//   fold_view_chains   <- view_lattice.fold_view_chains
//     options: max_elements (int, default 4194304) -- cap on the index arrays
//     built for a copying Reshape of a fully static chain.
//     info: {chains: [{nodes, ops, kind, replaced, note}]} -- one entry per
//     chain examined, kind one of identity / reshape / transpose / irreducible
//     / skipped.
//
// A chain is a run of single-consumer layout ops, each consuming the previous
// one's output as its data input, whose intermediate values are not graph
// outputs or used in subgraphs, and whose parameters are constants. It is
// rewritten only when that strictly shortens it (or turns a no-op Transpose
// into an Identity). A tensor whose shape is unknown (or has a literal dim <=
// 0) makes the chain skipped.
//
// Emission for a "reshape" outcome: a fully literal output shape gets a literal
// int64 shape initializer; otherwise the chain's last Reshape's constant shape
// operand is reused when it has no 0 entries (a 0 would be relative to that
// Reshape's own input, not the chain's); otherwise a constant shape with -1 in
// the single non-literal position; otherwise the chain is left alone
// (replaced=false, note says why).

#pragma once

#include <onnx/onnx_pb.h>

#include <cstdint>
#include <string>
#include <vector>

namespace onnxsim {
namespace view_lattice {

struct ChainReport {
  std::vector<std::string> nodes;  // node names, in order
  std::vector<std::string> ops;    // op types, in order
  std::string kind;  // identity | reshape | transpose | irreducible | skipped
  bool replaced = false;
  std::string note;  // why a foldable chain was not rewritten, else empty
};

struct FoldedModel {
  onnx::ModelProto model;
  std::vector<ChainReport> chains;
};

FoldedModel FoldViewChains(const onnx::ModelProto& model,
                           std::int64_t max_elements = std::int64_t(1) << 22);

}  // namespace view_lattice

// Registers fold_view_chains.
void RegisterViewLatticePasses();

}  // namespace onnxsim
