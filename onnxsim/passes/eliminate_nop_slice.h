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

// Removes a Slice that takes all of every axis it names:
//   Y = Slice(X, starts=[0, 0], ends=[INT_MAX, INT_MAX], axes=[1, 2])
// TensorFlow's strided_slice converts to these for x[:, :, :, ...].
struct EliminateNopSlice final : public PredicateBasedPass {
  explicit EliminateNopSlice()
      : PredicateBasedPass(PassType::Nop, PassEfficiency::Complete,
                           PassOptimizationType::Compute) {}

  std::string getPassName() const override { return "eliminate_nop_slice"; }

  bool patternMatchPredicate(Node* node) override {
    return CheckKind(node, kSlice);
  }

  bool runTransform(Node* node, Graph&,
                    NodeDestroyType& destroy_current) override {
    std::vector<int64_t> starts, ends, axes, steps;
    if (!GetValueFromAttrOrInput(node, kstarts, 1, starts) ||
        !GetValueFromAttrOrInput(node, kends, 2, ends) ||
        starts.size() != ends.size()) {
      return false;
    }
    // Axes are only needed to look up a size, but one that is given and not
    // constant leaves the Slice unknown.
    const bool has_axes = HasInput(node, 3) || node->hasAttribute(kaxes);
    if (has_axes && (!GetValueFromAttrOrInput(node, kaxes, 3, axes) ||
                     axes.size() != starts.size())) {
      return false;
    }
    if (HasInput(node, 4) &&
        (!GetValueFromAttrOrInput(node, Symbol("steps"), 4, steps) ||
         steps.size() != starts.size())) {
      return false;
    }
    const Value* x = node->input(0);
    for (size_t i = 0; i < starts.size(); ++i) {
      if (!steps.empty() && steps[i] != 1) {
        return false;
      }
      int64_t size = -1;
      if (x->has_sizes()) {
        const int64_t rank = static_cast<int64_t>(x->sizes().size());
        const int64_t axis = AddYIfNegative<int64_t>(
            has_axes ? axes[i] : static_cast<int64_t>(i), rank);
        if (axis < 0 || axis >= rank) {
          return false;
        }
        if (x->sizes()[axis].is_int) {
          size = x->sizes()[axis].dim;
        }
      }
      // INT32_MAX and up is how "to the end" is spelled for an unknown size.
      const bool to_end = ends[i] >= std::numeric_limits<int32_t>::max() ||
                          (size >= 0 && ends[i] >= size);
      const bool from_start =
          starts[i] == 0 || (size >= 0 && starts[i] < 0 && starts[i] <= -size);
      if (!to_end || !from_start) {
        return false;
      }
    }
    if (!tryReplacingAllUsesWith(node->output(), node->input(0))) {
      return false;
    }
    destroy_current = NodeDestroyType::DestroyOne;
    return true;
  }

 private:
  static bool HasInput(const Node* node, size_t i) {
    return node->inputs().size() > i &&
           node->input(i)->node()->kind() != kUndefined;
  }

  // Indices may be int32 or int64.
  static bool GetValueFromAttrOrInput(const Node* node, Symbol attr,
                                      size_t input, std::vector<int64_t>& out) {
    if (node->hasAttribute(attr)) {
      out = node->is(attr);
      return true;
    }
    if (!HasInput(node, input) ||
        FetchConstantTensor(node->input(input)) == nullptr) {
      return false;
    }
    out = GetIntsFromValue(node->input(input));
    return !out.empty();
  }
};

}  // namespace onnxsim_passes
}  // namespace optimization
}  // namespace ONNX_NAMESPACE
