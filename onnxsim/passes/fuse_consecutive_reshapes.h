// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

// ATTENTION: The code in this file is highly EXPERIMENTAL.
// Adventurous users should note that the APIs will probably change.

#pragma once

// Before:
//   Y = Reshape(X, shape1)
//   Z = Reshape(Y, shape2)
// After:
//   Z = Reshape(X, shape2)
//
// Only the final target shape determines Z -- X and Y always have the same
// total element count (that's what makes `Y = Reshape(X, shape1)` valid in
// the first place), so a `-1` (infer-from-size) entry in shape2 resolves
// identically whether it is X or Y that feeds the node.
//
// The one part of Reshape's semantics that *does* depend on which tensor
// feeds the node is a literal `0` entry in shape2 under the default
// allowzero=0: it means "copy this dimension from the node's input", i.e.
// from Y's shape today, which would silently become X's shape after fusion
// -- and X and Y can disagree at that position (that's the whole reason
// shape1 exists). So this pass only fires when the node opts out of that
// semantic entirely via allowzero=1, or when every entry of shape2 is one that
// the fusion cannot disturb:
//   - a constant other than 0;
//   - at a position where X and Y have the same static size;
//   - a runtime value that shape1 also has, at a position past X's rank. If it
//     were 0, `Y = Reshape(X, shape1)` would already fail.
// The last two are what [N, C, H * W] -> [1, N, C, H, W] -> [N, C, H, W] with a
// dynamic H and W needs.
//
// Otherwise, from opset 14 on, the fused node gets allowzero=1 if every entry
// of shape2 is a positive constant or a size: Shape(...)[i], or sums and
// products of those. [N, C * D, H, W] -> [N, C, D, H, W] -> [N, C, D, H * W]
// needs this, as H * W is at the position of X's W. A size is only 0 if some
// tensor of the model is empty. Its 0 then stays a 0, as the exporter meant it,
// rather than copying whatever size Y has there. In all other cases the
// attribute has no effect.
#include <algorithm>
#include <cstdint>
#include <optional>
#include <vector>

#include "onnxoptimizer/pass.h"
#include "onnxoptimizer/passes/pass_util.h"

namespace ONNX_NAMESPACE {
namespace optimization {
// onnxsim's own passes live in this nested namespace so their class
// names never collide (ODR) with the same-named passes compiled into
// onnxoptimizer; RegisterOrReplace still keys them by getPassName().
namespace onnxsim_passes {

struct FuseConsecutiveReshapes final : public PredicateBasedPass {
  explicit FuseConsecutiveReshapes()
      : PredicateBasedPass(PassType::Fuse, PassEfficiency::Complete,
                           PassOptimizationType::Compute) {}

  std::string getPassName() const override {
    return "fuse_consecutive_reshapes";
  }

  bool patternMatchPredicate(Node* node) override {
    return CheckKind(node, kReshape, 0, kReshape);
  }

  bool runTransform(Node* n, Graph& graph,
                    NodeDestroyType& destroy_current) override {
    destroy_current = NodeDestroyType::DestroyZero;

    Node* prev = PrevNode(n, 0);
    if (!AllowZero(n) && !SameWithoutFirst(n, prev)) {
      if (prev->output()->uses().size() != 1 || !HasAllowZero(graph) ||
          !OnlySizes(n)) {
        return false;
      }
      n->i_(Symbol("allowzero"), 1);
    }

    n->replaceInput(0, prev->input(0));
    if (prev->output()->uses().empty()) {
      prev->destroy();
    }
    return true;
  }

 private:
  // One entry of a target shape: a constant, or the only element of `value`.
  struct Entry {
    std::optional<int64_t> constant;
    Value* value;
  };

  static bool AllowZero(Node* n) {
    return n->hasAttribute(Symbol("allowzero")) &&
           n->i(Symbol("allowzero")) == 1;
  }

  static bool HasAllowZero(Graph& graph) {
    for (const OpSetID& opset : graph.opset_versions_mutable()) {
      if (opset.domain().empty() || opset.domain() == "ai.onnx") {
        return opset.version() >= 14;
      }
    }
    return false;
  }

  // Whether every element of `v` is a size of some tensor, a positive constant,
  // or a sum or product of those. Not a difference or a quotient: these can be
  // 0, or the special -1, while no tensor is empty.
  static bool IsSize(Value* v, int depth = 8) {
    if (const Tensor* t = FetchConstantTensor(v)) {
      if (t->elem_type() != ONNX_NAMESPACE::TensorProto_DataType_INT64) {
        return false;
      }
      const std::vector<int64_t> values = ParseTensorData<int64_t>(t);
      return std::all_of(values.begin(), values.end(),
                         [](int64_t d) { return d > 0; });
    }
    if (CheckKind(v, "Shape")) {
      return true;
    }
    if (depth == 0) {
      return false;
    }
    if (CheckKind(v, "Gather") || CheckKind(v, kSlice) ||
        CheckKind(v, kSqueeze) || CheckKind(v, kUnsqueeze)) {
      return IsSize(v->node()->input(0), depth - 1);
    }
    if (CheckKind(v, kMul) || CheckKind(v, kAdd) || CheckKind(v, kConcat)) {
      const auto inputs = v->node()->inputs();
      return std::all_of(inputs.begin(), inputs.end(), [&](Value* input) {
        return IsSize(input, depth - 1);
      });
    }
    return false;
  }

  static bool OnlySizes(Node* n) {
    std::vector<Entry> target;
    return AppendEntries(n->input(1), target) &&
           std::all_of(target.begin(), target.end(), [](const Entry& e) {
             return e.constant ? *e.constant > 0 : IsSize(e.value);
           });
  }

  static bool AppendEntries(Value* v, std::vector<Entry>& entries) {
    if (const Tensor* t = FetchConstantTensor(v)) {
      if (t->elem_type() != ONNX_NAMESPACE::TensorProto_DataType_INT64 ||
          t->sizes().size() != 1) {
        return false;
      }
      for (int64_t d : ParseTensorData<int64_t>(t)) {
        entries.push_back({d, nullptr});
      }
      return true;
    }
    if (v->has_sizes() && v->sizes().size() == 1 && v->sizes()[0].is_int &&
        v->sizes()[0].dim == 1) {
      entries.push_back({std::nullopt, v});
      return true;
    }
    // Only a Concat of vectors along their one axis is spelled out.
    if (!CheckKind(v, kConcat)) {
      return false;
    }
    for (Value* input : v->node()->inputs()) {
      if (CheckKind(input, kConcat) || !AppendEntries(input, entries)) {
        return false;
      }
    }
    return true;
  }

  static bool SameWithoutFirst(Node* second, Node* first) {
    std::vector<Entry> target;
    if (!AppendEntries(second->input(1), target)) {
      return false;
    }
    Value* x = first->input(0);
    Value* y = first->output();
    std::vector<Entry> first_target;
    const bool first_known = !AllowZero(first) && x->has_sizes() &&
                             AppendEntries(first->input(1), first_target);
    const auto static_dim = [](Value* v, size_t i) -> std::optional<int64_t> {
      if (!v->has_sizes() || i >= v->sizes().size() || !v->sizes()[i].is_int ||
          v->sizes()[i].dim <= 0) {
        return std::nullopt;
      }
      return v->sizes()[i].dim;
    };
    for (size_t i = 0; i < target.size(); ++i) {
      if (target[i].constant && *target[i].constant != 0) {
        continue;
      }
      if (static_dim(x, i) && static_dim(x, i) == static_dim(y, i)) {
        continue;
      }
      if (target[i].constant || !first_known) {
        return false;
      }
      const size_t rank = x->sizes().size();
      if (first_target.size() <= rank ||
          std::none_of(first_target.begin() + rank, first_target.end(),
                       [&](const Entry& e) {
                         return !e.constant && e.value == target[i].value;
                       })) {
        return false;
      }
    }
    return true;
  }
};

}  // namespace onnxsim_passes
}  // namespace optimization
}  // namespace ONNX_NAMESPACE
