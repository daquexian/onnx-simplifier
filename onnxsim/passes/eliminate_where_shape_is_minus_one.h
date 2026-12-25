// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

// ATTENTION: The code in this file is highly EXPERIMENTAL.
// Adventurous users should note that the APIs will probably change.

#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

#include "onnx/defs/tensor_util.h"
#include "onnxoptimizer/pass.h"
#include "onnxoptimizer/passes/pass_util.h"

namespace ONNX_NAMESPACE {
namespace optimization {
// onnxsim's own passes live in this nested namespace so their class
// names never collide (ODR) with the same-named passes compiled into
// onnxoptimizer; RegisterOrReplace still keys them by getPassName().
namespace onnxsim_passes {

// Before:
//   Y = Where(Equal(S, [-1, -1]), A, S)   S: computed from Shape
// After:
//   Y = S
//
// torch.Tensor.expand exports as this, to let -1 keep a dimension. A size read
// from a Shape is never negative, so the condition is always false.
struct EliminateWhereShapeIsMinusOne final : public PredicateBasedPass {
  explicit EliminateWhereShapeIsMinusOne()
      : PredicateBasedPass(PassType::Fuse, PassEfficiency::Complete,
                           PassOptimizationType::Compute) {}

  std::string getPassName() const override {
    return "eliminate_where_shape_is_minus_one";
  }

  bool patternMatchPredicate(Node* node) override {
    return CheckKind(node, "Where", 0, "Equal") &&
           HasDimsOfInputOfNode(node, 0);
  }

  bool runTransform(Node* node, Graph&,
                    NodeDestroyType& destroy_current) override {
    Node* equal = PrevNode(node, 0);
    if (!((IsNonNegative(equal->input(0), 0) && IsNegative(equal->input(1))) ||
          (IsNonNegative(equal->input(1), 0) && IsNegative(equal->input(0))))) {
      return false;
    }
    // Where broadcasts, so its result is only the third input itself if neither
    // of the others is larger.
    const Value* chosen = node->input(2);
    if (!FitsIn(node->input(0), chosen) || !FitsIn(node->input(1), chosen) ||
        !tryReplacingAllUsesWith(node->output(), node->input(2))) {
      return false;
    }
    destroy_current = NodeDestroyType::DestroyOne;
    return true;
  }

 private:
  static bool IsNegative(const Value* v) {
    std::vector<int64_t> values;
    return GetValueFromInput(v, values) && !values.empty() &&
           std::all_of(values.begin(), values.end(),
                       [](int64_t i) { return i < 0; });
  }

  static bool IsNonNegative(const Value* v, int depth) {
    if (depth > 16) {
      return false;
    }
    std::vector<int64_t> values;
    if (GetValueFromInput(v, values)) {
      return std::all_of(values.begin(), values.end(),
                         [](int64_t i) { return i >= 0; });
    }
    Node* node = const_cast<Node*>(v->node());
    if (node->has_domain() && !node->domain().empty() &&
        node->domain() != "ai.onnx") {
      return false;
    }
    if (CheckKind(node, "Shape")) {
      return true;
    }
    if (CheckKind(node, kConcat)) {
      const auto inputs = node->inputs();
      return std::all_of(inputs.begin(), inputs.end(), [depth](const Value* i) {
        return IsNonNegative(i, depth + 1);
      });
    }
    // These only pick or rearrange elements of their first input.
    return (CheckKind(node, kUnsqueeze) || CheckKind(node, kSqueeze) ||
            CheckKind(node, "Gather") || CheckKind(node, kSlice) ||
            CheckKind(node, kReshape)) &&
           IsNonNegative(node->input(0), depth + 1);
  }

  // Whether broadcasting `v` against `to` gives the shape of `to`.
  static bool FitsIn(const Value* v, const Value* to) {
    if (!v->has_sizes() || !to->has_sizes()) {
      return false;
    }
    const auto& a = v->sizes();
    const auto& b = to->sizes();
    if (a.size() > b.size()) {
      return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
      const auto& da = a[a.size() - 1 - i];
      const auto& db = b[b.size() - 1 - i];
      if (!da.is_int || (da.dim != 1 && (!db.is_int || db.dim != da.dim))) {
        return false;
      }
    }
    return true;
  }
};

}  // namespace onnxsim_passes
}  // namespace optimization
}  // namespace ONNX_NAMESPACE
