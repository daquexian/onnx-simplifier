// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

// ATTENTION: The code in this file is highly EXPERIMENTAL.
// Adventurous users should note that the APIs will probably change.

#pragma once

#include <algorithm>
#include <cstddef>
#include <string>
#include <vector>

#include "onnxoptimizer/pass.h"
#include "onnxoptimizer/passes/pass_util.h"

namespace ONNX_NAMESPACE {
namespace optimization {
// onnxsim's own passes live in this nested namespace so their class
// names never collide (ODR) with the same-named passes compiled into
// onnxoptimizer; RegisterOrReplace still keys them by getPassName().
namespace onnxsim_passes {

// Before:
//   C = Concat(A, B)
//   Y = Concat(X1, C)    Z = Concat(X2, C)
// After:
//   Y = Concat(X1, A, B)    Z = Concat(X2, A, B)
//
// onnx-optimizer's own pass only does this for a C with a single use. With
// several, C goes away just the same as long as every use is a Concat along
// the same axis, as in a GRU whose gates all read one context tensor.
struct FuseConsecutiveConcats final : public PredicateBasedPass {
  explicit FuseConsecutiveConcats()
      : PredicateBasedPass(PassType::Fuse, PassEfficiency::Partial,
                           PassOptimizationType::Compute) {}

  std::string getPassName() const override {
    return "fuse_consecutive_concats";
  }

  bool patternMatchPredicate(Node* node) override {
    return CheckKind(node, kConcat) && node->hasAttribute(kaxis) &&
           std::any_of(node->inputs().begin(), node->inputs().end(),
                       [node](Value* v) { return IsFusible(v, node); });
  }

  bool runTransform(Node* node, Graph&,
                    NodeDestroyType& destroy_current) override {
    destroy_current = NodeDestroyType::DestroyZero;
    std::vector<Value*> inputs;
    std::vector<Node*> fused;
    for (Value* v : node->inputs()) {
      if (!IsFusible(v, node)) {
        inputs.push_back(v);
        continue;
      }
      Node* inner = v->node();
      inputs.insert(inputs.end(), inner->inputs().begin(),
                    inner->inputs().end());
      if (std::find(fused.begin(), fused.end(), inner) == fused.end()) {
        fused.push_back(inner);
      }
    }
    // A Concat of a shared Concat with itself, over and over, would double its
    // inputs each time.
    if (inputs.size() > kMaxInputs &&
        std::any_of(fused.begin(), fused.end(), [](Node* inner) {
          return inner->output()->uses().size() > 1;
        })) {
      return false;
    }
    node->removeAllInputs();
    for (Value* v : inputs) {
      node->addInput(v);
    }
    for (Node* inner : fused) {
      if (inner->output()->uses().empty()) {
        inner->destroy();
      }
    }
    return true;
  }

 private:
  static constexpr size_t kMaxInputs = 32;

  static bool IsFusible(Value* v, Node* node) {
    Node* inner = v->node();
    if (!CheckKind(inner, kConcat) || !inner->hasAttribute(kaxis)) {
      return false;
    }
    // Returning a graph output counts as a use by another kind of node.
    const auto uses = v->uses();
    return std::all_of(uses.begin(), uses.end(),
                       [node](const Use& use) {
                         return CheckKind(use.user, kConcat) &&
                                use.user->hasAttribute(kaxis) &&
                                use.user->i(kaxis) == node->i(kaxis);
                       }) &&
           inner->i(kaxis) == node->i(kaxis);
  }
};

}  // namespace onnxsim_passes
}  // namespace optimization
}  // namespace ONNX_NAMESPACE
