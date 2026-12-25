// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

// ATTENTION: The code in this file is highly EXPERIMENTAL.
// Adventurous users should note that the APIs will probably change.

#pragma once

#include <cstdint>
#include <string>
#include <utility>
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

// Before (around an LSTM whose batch is 1):
//   A = Reshape(X, [1, 24, 256])       or Squeeze, or Unsqueeze
//   Y = Transpose(A, perm=[1, 0, 2])
// After:
//   Y = Reshape(X, [24, 1, 256])
//
// The counterpart of eliminate_unit_transpose_before_reshape: a Transpose that
// keeps the order of every axis longer than one only changes the shape, which
// the Reshape before it can do as well.
//
// Declined when something else reads A, since nothing would be saved, and
// unless all of its sizes but one are known.
struct EliminateUnitTransposeAfterReshape final : public PredicateBasedPass {
  explicit EliminateUnitTransposeAfterReshape()
      : PredicateBasedPass(PassType::Fuse, PassEfficiency::Complete,
                           PassOptimizationType::Compute) {}

  std::string getPassName() const override {
    return "eliminate_unit_transpose_after_reshape";
  }

  bool patternMatchPredicate(Node* node) override {
    return CheckKind(node, kTranspose) && node->hasAttribute(kperm) &&
           (CheckKind(node, kTranspose, 0, kReshape) ||
            CheckKind(node, kTranspose, 0, kSqueeze) ||
            CheckKind(node, kTranspose, 0, kUnsqueeze)) &&
           node->input()->uses().size() == 1 && node->input()->has_sizes();
  }

  bool runTransform(Node* node, Graph& graph,
                    NodeDestroyType& destroy_current) override {
    destroy_current = NodeDestroyType::DestroyZero;
    // Before opset 5 the shape of a Reshape was an attribute.
    if (getOpsetVersion(graph) < 5) {
      return false;
    }
    const auto& dims = node->input()->sizes();
    const auto& perm = node->is(kperm);
    if (perm.size() != dims.size()) {
      return false;
    }
    int64_t last = -1;
    bool has_unknown = false;
    std::vector<int64_t> target;
    for (int64_t axis : perm) {
      const bool known = dims[axis].is_int && dims[axis].dim >= 0;
      // A 0 would copy a dimension of X, and rules out a -1.
      if ((known && dims[axis].dim == 0) || (!known && has_unknown)) {
        return false;
      }
      has_unknown = has_unknown || !known;
      target.push_back(known ? dims[axis].dim : -1);
      if (target.back() == 1) {
        continue;
      }
      if (axis < last) {
        return false;
      }
      last = axis;
    }

    Tensor t;
    t.sizes().push_back(static_cast<int64_t>(target.size()));
    t.elem_type() = ONNX_NAMESPACE::TensorProto_DataType_INT64;
    t.int64s().swap(target);
    Node* fused = graph.create(kReshape, 1);
    fused->addInput(PrevNode(node, 0)->input(0));
    fused->addInput(graph.addInitializerAndCreateValue(t));
    fused->output()->copyMetadata(node->output());
    fused->insertBefore(node);
    if (!tryReplacingAllUsesWith(node, fused)) {
      return false;
    }
    destroy_current = NodeDestroyType::DestroyOne;
    return true;
  }
};

}  // namespace onnxsim_passes
}  // namespace optimization
}  // namespace ONNX_NAMESPACE
