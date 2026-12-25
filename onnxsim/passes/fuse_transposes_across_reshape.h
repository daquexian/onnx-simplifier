// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

// ATTENTION: The code in this file is highly EXPERIMENTAL.
// Adventurous users should note that the APIs will probably change.

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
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

// Before (cutting an image into windows):
//   A = Transpose(X, perm=[0, 2, 3, 1])                  X: [1, 48, 32, 32]
//   B = Reshape(A, [1, 4, 8, 4, 8, 48])
//   Y = Transpose(B, perm=[0, 1, 3, 2, 4, 5])
// After:
//   B = Reshape(X, [1, 48, 4, 8, 4, 8])
//   Y = Transpose(B, perm=[0, 2, 4, 3, 5, 1])
//
// A Reshape that only splits dimensions can split them before the first
// Transpose just as well, and one that only merges dimensions can merge them
// after the second one. Either way the two Transposes meet and become one.
//
// Declined unless all shapes are static, and when something else reads the
// values in between, since nothing would be saved.
struct FuseTransposesAcrossReshape final : public PredicateBasedPass {
  explicit FuseTransposesAcrossReshape()
      : PredicateBasedPass(PassType::Fuse, PassEfficiency::Complete,
                           PassOptimizationType::Compute) {}

  std::string getPassName() const override {
    return "fuse_transposes_across_reshape";
  }

  bool patternMatchPredicate(Node* node) override {
    return CheckKind(node, kTranspose, 0, kReshape, 0, kTranspose) &&
           node->hasAttribute(kperm) &&
           PrevNode(node, 0)->output()->uses().size() == 1 &&
           PrevNode(PrevNode(node, 0), 0)->hasAttribute(kperm) &&
           PrevNode(PrevNode(node, 0), 0)->output()->uses().size() == 1;
  }

  bool runTransform(Node* second, Graph& graph,
                    NodeDestroyType& destroy_current) override {
    destroy_current = NodeDestroyType::DestroyZero;
    Node* reshape = PrevNode(second, 0);
    Node* first = PrevNode(reshape, 0);
    const Shape x = StaticShape(first->input());
    const Shape out = StaticShape(reshape->output());
    const auto& first_perm = first->is(kperm);
    const auto& second_perm = second->is(kperm);
    if (x.empty() || out.empty() || first_perm.size() != x.size() ||
        second_perm.size() != out.size()) {
      return false;
    }
    Shape in;
    for (int64_t axis : first_perm) {
      in.push_back(x[axis]);
    }

    if (const auto split = GroupAxes(in, out)) {
      // The axes of `out` that each axis of X is split into, in X's order.
      std::vector<const std::vector<int64_t>*> by_x_axis(x.size());
      for (size_t i = 0; i < first_perm.size(); ++i) {
        by_x_axis[first_perm[i]] = &(*split)[i];
      }
      std::vector<int64_t> target;
      std::vector<int64_t> moved_to(out.size());
      for (const auto* axes : by_x_axis) {
        for (int64_t axis : *axes) {
          moved_to[axis] = static_cast<int64_t>(target.size());
          target.push_back(out[axis]);
        }
      }
      std::vector<int64_t> perm;
      for (int64_t axis : second_perm) {
        perm.push_back(moved_to[axis]);
      }
      reshape->replaceInput(0, first->input());
      reshape->replaceInput(1, MakeShape(graph, target));
      SetShape(reshape->output(), target);
      second->is_(kperm, std::move(perm));
      first->destroy();
      return true;
    }

    if (const auto merged = GroupAxes(out, in)) {
      // The Reshape goes last, and takes over from the second Transpose.
      std::vector<int64_t> perm;
      Shape transposed;
      Shape target;
      for (int64_t axis : second_perm) {
        for (int64_t i : (*merged)[axis]) {
          perm.push_back(first_perm[i]);
          transposed.push_back(in[i]);
        }
        target.push_back(out[axis]);
      }
      Node* last = graph.create(kReshape, 1);
      last->addInput(first->output());
      last->addInput(MakeShape(graph, target));
      last->insertBefore(second);
      last->output()->setElemType(second->output()->elemType());
      SetShape(last->output(), target);
      if (!tryReplacingAllUsesWith(second->output(), last->output())) {
        last->destroy();
        return false;
      }
      first->is_(kperm, std::move(perm));
      SetShape(first->output(), transposed);
      destroy_current = NodeDestroyType::DestroyOne;
      return true;
    }
    return false;
  }

 private:
  using Shape = std::vector<int64_t>;

  // Empty for a scalar as well as for a shape that is not fully known.
  static Shape StaticShape(Value* v) {
    Shape shape;
    if (!v->has_sizes()) {
      return {};
    }
    for (const Dimension& d : v->sizes()) {
      if (!d.is_int || d.dim <= 0) {
        return {};
      }
      shape.push_back(d.dim);
    }
    return shape;
  }

  static void SetShape(Value* v, const Shape& shape) {
    v->setSizes(std::vector<Dimension>(shape.begin(), shape.end()));
  }

  static Value* MakeShape(Graph& graph, Shape shape) {
    Tensor t;
    t.sizes().push_back(static_cast<int64_t>(shape.size()));
    t.elem_type() = ONNX_NAMESPACE::TensorProto_DataType_INT64;
    t.int64s().swap(shape);
    return graph.addInitializerAndCreateValue(t);
  }

  // The consecutive axes of `fine` whose product is each axis of `coarse`, or
  // nothing if an axis of `fine` straddles two of `coarse`. An axis of length
  // one may end up in either neighbour, as it does not affect the layout.
  static std::optional<std::vector<std::vector<int64_t>>> GroupAxes(
      const Shape& coarse, const Shape& fine) {
    std::vector<std::vector<int64_t>> groups(coarse.size());
    size_t next = 0;
    for (size_t i = 0; i < coarse.size(); ++i) {
      int64_t size = 1;
      while (size < coarse[i]) {
        if (next == fine.size()) {
          return std::nullopt;
        }
        size *= fine[next];
        groups[i].push_back(static_cast<int64_t>(next++));
      }
      if (size != coarse[i]) {
        return std::nullopt;
      }
    }
    for (; next < fine.size(); ++next) {
      if (fine[next] != 1) {
        return std::nullopt;
      }
      groups.back().push_back(static_cast<int64_t>(next));
    }
    return groups;
  }
};

}  // namespace onnxsim_passes
}  // namespace optimization
}  // namespace ONNX_NAMESPACE
