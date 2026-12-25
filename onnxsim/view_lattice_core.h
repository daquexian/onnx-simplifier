// SPDX-License-Identifier: Apache-2.0
//
// Dependency-free core of the view-lattice pass (see onnxsim/view_lattice.py
// for the original Python prototype and its long-form description).
//
// Transpose, Reshape, Squeeze, Unsqueeze, Flatten, Identity, Slice and Expand
// never compute a value; they only re-address elements of their input. A chain
// of them is therefore an integer map from output coordinates to flat input
// positions. While every step stays a *strided view*
//
//     out[c] = in_flat[offset + sum_i c_i * stride_i]
//
// the map is a handful of integers and composing ops is O(rank). The folded
// map is then compared with three candidates -- identity, a plain row-major
// Reshape, a single Transpose -- and a chain equal to one of them can be
// replaced by that one op.
//
// DYNAMIC SHAPES. Every dimension, stride and offset is a SymExpr (sym_expr.h):
// an integer-coefficient polynomial in dim symbols. Static dims are the
// degenerate case, and for purely numeric input the behaviour is exactly that
// of the Python prototype. ASSUMPTION: a symbolic dim is >= 1 at run time (a
// zero-size tensor is never folded, and orderings such as `N < 2*N` rely on
// it). Every decision that would need an ordering or equality of symbolic
// values we cannot prove is resolved conservatively:
//
//   * Reshape's no-copy rule groups old/new axes by EXACT SymExpr equality of
//     the partial products. If two partial products are neither equal nor
//     provably ordered (all coefficients of their difference share a sign) the
//     view cannot be composed and the chain is skipped. The index-array
//     fallback for a copying Reshape exists only for fully static chains.
//   * Only a literal 1 dim is treated as a size-1 axis (dropped from the
//     reshape grouping, stride zeroed in the canonical form). A symbolic dim
//     could be 1 at run time but is never assumed to be.
//   * Slice on a symbolic axis is handled only when the selected range is
//     provably the whole axis (step 1 with start 0 / end past the end, or the
//     step -1 reversal); anything else bails.
//   * Expand on an axis needs d == n (SymExpr equality) or a literal 1 d.
//
// FoldChain runs `fold` of nfcxx's lean/Arith/View.lean: proved, for every size
// of at least 1, to name an operator that gives the same tensor as the chain
// (docs/proved-arith.md). The strided views below are the same method in C++,
// for builds without the proved library.
//
// No onnx:: type is used here, so this file builds standalone (and under WASM).

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "sym_expr.h"

namespace onnxsim {
namespace view_lattice {

using Shape = std::vector<SymExpr>;

// a == b as polynomials.
bool SymEq(const SymExpr& a, const SymExpr& b);
// The exact value of a non-symbolic expression.
std::optional<std::int64_t> AsInt(const SymExpr& a);
// a is the integer constant `v`.
bool IsLiteral(const SymExpr& a, std::int64_t v);
// -1 if a <= b is provable, +1 if a >= b is provable, 0 if a == b, nullopt if
// neither is. (Non-strict on purpose: Reshape grouping only needs "advance the
// side that cannot be larger", and stays valid when a symbolic dim is 1.)
std::optional<int> Compare(const SymExpr& a, const SymExpr& b);
SymExpr Prod(const Shape& s);
bool ShapeEq(const Shape& a, const Shape& b);
// Every dim numeric -> the ints.
std::optional<std::vector<std::int64_t>> AsInts(const Shape& s);

// One axis of an ONNX Slice (axis already normalised to [0, rank)).
struct SliceAxis {
  std::int64_t axis = 0;
  std::int64_t start = 0;
  std::int64_t end = 0;
  std::int64_t step = 1;
};

struct StridedView {
  Shape shape;
  Shape strides;
  SymExpr offset;

  static StridedView Contiguous(const Shape& shape);

  // Strides with the stride of every literal-1 axis zeroed: equal for equal
  // maps.
  Shape CanonicalStrides() const;
  // Same map (shape, canonical strides, offset all equal).
  bool SameMap(const StridedView& other) const;

  StridedView Transpose(
      const std::vector<std::int64_t>& perm) const;  // perm must be valid
  std::optional<StridedView> Slice(const std::vector<SliceAxis>& axes) const;
  std::optional<StridedView> Expand(const Shape& new_shape) const;
  std::optional<StridedView> Reshape(const Shape& new_shape) const;
};

struct Op {
  enum class Kind { kIdentity, kTranspose, kReshape, kSlice, kExpand };
  Kind kind = Kind::kIdentity;
  std::vector<std::int64_t> perm;  // kTranspose
  Shape shape;                     // kReshape / kExpand target
  std::vector<SliceAxis> axes;     // kSlice

  static Op Identity() { return Op(); }
  static Op Transpose(std::vector<std::int64_t> perm);
  static Op Reshape(Shape shape);
  static Op Expand(Shape shape);
  static Op Slice(std::vector<SliceAxis> axes);
};

// Applies one op to a view; nullopt when it cannot be expressed as a view
// (a copying Reshape, an incompatible Expand, an empty or undecidable Slice,
// an invalid perm).
std::optional<StridedView> ApplyOp(const Op& op, const StridedView& v);

// Composes all ops over a contiguous view of `in_shape`; nullopt as soon as one
// step is not a view. (Exposed for tests; FoldChain also handles copies.)
std::optional<StridedView> ComposeView(const std::vector<Op>& ops,
                                       const Shape& in_shape);

enum class Outcome { kIdentity, kReshape, kTranspose, kIrreducible, kSkipped };
const char* OutcomeName(Outcome o);

struct FoldResult {
  Outcome outcome = Outcome::kSkipped;
  std::vector<std::int64_t> perm;  // kTranspose
  Shape out_shape;  // the composed output shape (empty when kSkipped)
};

// Folds `ops` (applied to a tensor of `in_shape`) and names the single op the
// chain equals, if any. The output shape is DERIVED from the composition and
// returned in FoldResult::out_shape; if `expected_out` is non-null the chain is
// kSkipped when the derived shape differs from it. kSkipped also covers an
// undecidable symbolic step, an empty slice, and a copying Reshape on a
// symbolic or > max_elements chain.
FoldResult FoldChain(const std::vector<Op>& ops, const Shape& in_shape,
                     const Shape* expected_out, std::int64_t max_elements);
inline FoldResult FoldChain(const std::vector<Op>& ops, const Shape& in_shape,
                            const Shape& expected_out,
                            std::int64_t max_elements) {
  return FoldChain(ops, in_shape, &expected_out, max_elements);
}

// FoldChain in C++, for builds without the proved library, and to compare with
// it (proved_graph_test.cpp).
namespace unproved {
FoldResult FoldChain(const std::vector<Op>& ops, const Shape& in_shape,
                     const Shape* expected_out, std::int64_t max_elements);
}  // namespace unproved

}  // namespace view_lattice
}  // namespace onnxsim
