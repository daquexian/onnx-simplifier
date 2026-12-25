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
//   Y = Reshape(Transpose(X, perm=[0, 2, 3, 1]), [1, 400, 1])   X: [1, 1, 20,
//   20]
// After:
//   Y = Reshape(X, [1, 400, 1])
//
// A Transpose that keeps the order of every axis longer than one leaves the
// elements where they were in memory, and a Reshape only looks at that order.
struct EliminateUnitTransposeBeforeReshape final : public PredicateBasedPass {
  explicit EliminateUnitTransposeBeforeReshape()
      : PredicateBasedPass(PassType::Fuse, PassEfficiency::Complete,
                           PassOptimizationType::Compute) {}

  std::string getPassName() const override {
    return "eliminate_unit_transpose_before_reshape";
  }

  bool patternMatchPredicate(Node* node) override {
    return CheckKind(node, kReshape, 0, kTranspose) &&
           HasDimsOfInputOfNode(PrevNode(node, 0), 0) &&
           PrevNode(node, 0)->hasAttribute(kperm) && IsConstantTensor(node, 1);
  }

  bool runTransform(Node* node, Graph& graph,
                    NodeDestroyType& destroy_current) override {
    destroy_current = NodeDestroyType::DestroyZero;
    Node* transpose = PrevNode(node, 0);
    const auto& dims = transpose->input()->sizes();
    const auto& perm = transpose->is(kperm);
    if (perm.size() != dims.size()) {
      return false;
    }
    int64_t last = -1;
    for (int64_t axis : perm) {
      if (dims[axis].is_int && dims[axis].dim == 1) {
        continue;
      }
      if (axis < last) {
        return false;
      }
      last = axis;
    }

    std::vector<int64_t> target;
    if (!GetValueFromInput(node, 1, target)) {
      return false;
    }
    // A 0 copies a dimension of the Transpose's output, so spell it out.
    bool changed = false;
    if (GetValueFromAttrWithDefault(node, Symbol("allowzero"),
                                    static_cast<int64_t>(0)) == 0) {
      for (size_t i = 0; i < target.size(); ++i) {
        if (target[i] != 0) {
          continue;
        }
        if (i >= perm.size() || !dims[perm[i]].is_int ||
            dims[perm[i]].dim <= 0) {
          return false;
        }
        target[i] = dims[perm[i]].dim;
        changed = true;
      }
    }
    if (changed) {
      Tensor t;
      t.sizes().push_back(static_cast<int64_t>(target.size()));
      t.elem_type() = ONNX_NAMESPACE::TensorProto_DataType_INT64;
      t.int64s().swap(target);
      node->replaceInput(1, graph.addInitializerAndCreateValue(t));
    }
    node->replaceInput(0, transpose->input());
    if (transpose->output()->uses().empty()) {
      transpose->destroy();
    }
    return true;
  }
};

}  // namespace onnxsim_passes
}  // namespace optimization
}  // namespace ONNX_NAMESPACE
