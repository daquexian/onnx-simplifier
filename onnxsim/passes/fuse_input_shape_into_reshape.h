// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

// ATTENTION: The code in this file is highly EXPERIMENTAL.
// Adventurous users should note that the APIs will probably change.

#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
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
//   Z = Reshape(X, Concat(Slice(Shape(X), 0, 2), [-1]))
// After:
//   Z = Reshape(X, [0, 0, -1])
//
// Reshape's 0 means "copy this dimension of X", which is exactly what a target
// element read out of X's own Shape at the same position asks for. The target
// may be built from any mix of Concat, Slice, Gather, Unsqueeze, Squeeze and
// constants over Shape(X).
//
// This is what a flatten or a layer norm over a dynamic image exports as, and
// the constant target gives shape inference the rank and the static dimensions
// of Z, which the dynamic one usually hides from everything downstream. When
// the target turns out to be X's own shape, the Reshape is removed.
//
// Declined when any element is something else (another tensor's dimension, or
// X's at another position), when X's rank is unknown, and with allowzero=1,
// where 0 is a literal zero.
struct FuseInputShapeIntoReshape final : public PredicateBasedPass {
  explicit FuseInputShapeIntoReshape()
      : PredicateBasedPass(PassType::Fuse, PassEfficiency::Complete,
                           PassOptimizationType::Compute) {}

  std::string getPassName() const override {
    return "fuse_input_shape_into_reshape";
  }

  bool patternMatchPredicate(Node* node) override {
    return CheckKind(node, kReshape) && node->inputs().size() == 2 &&
           HasDimsOfInputOfNode(node, 0) && !IsConstantTensor(node, 1) &&
           GetValueFromAttrWithDefault(node, Symbol("allowzero"),
                                       static_cast<int64_t>(0)) == 0;
  }

  bool runTransform(Node* node, Graph& graph,
                    NodeDestroyType& destroy_current) override {
    const auto elements = Evaluate(node->input(1), node->input(0), 0);
    if (!elements || elements->is_scalar) {
      return false;
    }
    std::vector<Element> items = elements->items;
    const auto& dims = node->input(0)->sizes();
    // Reshape reads a literal 0 as the same copy of X's dimension.
    for (size_t i = 0; i < items.size(); ++i) {
      if (!items[i].is_dim && items[i].value == 0) {
        if (i >= dims.size()) {
          return false;
        }
        items[i] = {true, static_cast<int64_t>(i)};
      }
    }
    ResolveInferredDim(dims, items);

    bool identity = items.size() == dims.size();
    std::vector<int64_t> target;
    target.reserve(items.size());
    for (size_t i = 0; i < items.size(); ++i) {
      const Element& e = items[i];
      const bool own_dim = e.is_dim && e.value == static_cast<int64_t>(i);
      const std::optional<int64_t> known =
          e.is_dim ? StaticDim(dims[e.value]) : std::optional<int64_t>(e.value);
      if (!known && !own_dim) {
        return false;
      }
      target.push_back(known ? *known : 0);
      identity =
          identity &&
          (own_dim || (known && *known > 0 && StaticDim(dims[i]) == known));
    }

    if (identity && tryReplacingAllUsesWith(node->output(), node->input(0))) {
      destroy_current = NodeDestroyType::DestroyOne;
      return true;
    }

    Tensor t;
    t.sizes().push_back(static_cast<int64_t>(target.size()));
    t.elem_type() = ONNX_NAMESPACE::TensorProto_DataType_INT64;
    t.int64s().swap(target);
    node->replaceInput(1, graph.addInitializerAndCreateValue(t));
    destroy_current = NodeDestroyType::DestroyZero;
    return true;
  }

 private:
  // One element of the target: a constant, or dimension `value` of X.
  struct Element {
    bool is_dim;
    int64_t value;
  };
  // An int64 scalar or vector. Nothing of a higher rank is represented, so the
  // elements never depend on how a matrix would be laid out.
  struct Elements {
    bool is_scalar = false;
    std::vector<Element> items;
  };

  static std::optional<int64_t> StaticDim(const Dimension& d) {
    return d.is_int && d.dim > 0 ? std::optional<int64_t>(d.dim) : std::nullopt;
  }

  // Replaces a -1 in the target with what it stands for, when every dimension
  // of X is accounted for: for X of [1, H, 16], [1, H, -1] is [1, H, 16]. Shape
  // inference alone cannot tell, not knowing that the two H are equal.
  static void ResolveInferredDim(const std::vector<Dimension>& dims,
                                 std::vector<Element>& items) {
    Element* inferred = nullptr;
    // X's dimensions of unknown size that the target does not mention.
    std::vector<bool> unmatched(dims.size());
    int64_t x_size = 1, target_size = 1;
    for (size_t i = 0; i < dims.size(); ++i) {
      const auto known = StaticDim(dims[i]);
      unmatched[i] = !known;
      if (known && !Multiply(x_size, *known)) {
        return;
      }
    }
    for (Element& e : items) {
      if (!e.is_dim && e.value == -1) {
        if (inferred != nullptr) {
          return;
        }
        inferred = &e;
        continue;
      }
      const auto known =
          e.is_dim ? StaticDim(dims[e.value]) : std::optional<int64_t>(e.value);
      if (known) {
        if (*known <= 0 || !Multiply(target_size, *known)) {
          return;
        }
      } else if (unmatched[e.value]) {
        unmatched[e.value] = false;
      } else {
        return;
      }
    }
    if (inferred == nullptr) {
      return;
    }
    const auto left = std::count(unmatched.begin(), unmatched.end(), true);
    if (left == 0 && x_size % target_size == 0) {
      *inferred = {false, x_size / target_size};
    } else if (left == 1 && x_size == target_size) {
      const auto it = std::find(unmatched.begin(), unmatched.end(), true);
      *inferred = {true, static_cast<int64_t>(it - unmatched.begin())};
    }
  }

  // product *= factor, or false if that overflows. Both are positive.
  static bool Multiply(int64_t& product, int64_t factor) {
    if (product > std::numeric_limits<int64_t>::max() / factor) {
      return false;
    }
    product *= factor;
    return true;
  }

  // The number of axes a Squeeze or an Unsqueeze names, or -1 if unknown.
  static int64_t AxesCount(const Node* node) {
    if (node->hasAttribute(kaxes)) {
      return static_cast<int64_t>(node->is(kaxes).size());
    }
    std::vector<int64_t> axes;
    if (node->inputs().size() == 2 && GetValueFromInput(node->input(1), axes)) {
      return static_cast<int64_t>(axes.size());
    }
    return -1;
  }

  // The elements of `v`, or nullopt if it is not a scalar or a vector made of
  // constants and dimensions of `x` only.
  static std::optional<Elements> Evaluate(const Value* v, const Value* x,
                                          int depth) {
    // Real shape computations are a few nodes deep; this bounds the recursion.
    if (depth > 16) {
      return std::nullopt;
    }
    std::vector<int64_t> constant;
    if (GetValueFromInput(v, constant)) {
      const Tensor* tensor = FetchConstantTensor(v);
      if (tensor->sizes().size() > 1) {
        return std::nullopt;
      }
      Elements out;
      out.is_scalar = tensor->sizes().empty();
      for (int64_t c : constant) {
        out.items.push_back({false, c});
      }
      return out;
    }

    Node* node = const_cast<Node*>(v->node());
    if (node->has_domain() && !node->domain().empty() &&
        node->domain() != "ai.onnx") {
      return std::nullopt;
    }
    if (CheckKind(node, "Shape")) {
      if (node->input() != x) {
        return std::nullopt;
      }
      const auto [start, end] = FetchStartAndEndAttrOfShape(node);
      Elements out;
      for (int64_t i = start; i < end; ++i) {
        out.items.push_back({true, i});
      }
      return out;
    }
    if (CheckKind(node, kConcat)) {
      Elements out;
      for (const Value* input : node->inputs()) {
        const auto part = Evaluate(input, x, depth + 1);
        if (!part || part->is_scalar) {
          return std::nullopt;
        }
        out.items.insert(out.items.end(), part->items.begin(),
                         part->items.end());
      }
      return out;
    }
    if (CheckKind(node, kUnsqueeze) || CheckKind(node, kSqueeze)) {
      // Scalar to one-element vector, or back.
      const bool to_scalar = CheckKind(node, kSqueeze);
      auto data = Evaluate(node->input(0), x, depth + 1);
      if (!data || data->is_scalar == to_scalar || data->items.size() != 1 ||
          AxesCount(node) != 1) {
        return std::nullopt;
      }
      data->is_scalar = to_scalar;
      return data;
    }
    if (CheckKind(node, "Gather")) {
      const auto data = Evaluate(node->input(0), x, depth + 1);
      std::vector<int64_t> indices;
      if (!data || data->is_scalar ||
          !GetValueFromInput(node->input(1), indices)) {
        return std::nullopt;
      }
      const auto& index_sizes = FetchConstantTensor(node->input(1))->sizes();
      if (index_sizes.size() > 1) {
        return std::nullopt;
      }
      const int64_t n = static_cast<int64_t>(data->items.size());
      Elements out;
      out.is_scalar = index_sizes.empty();
      for (int64_t i : indices) {
        i = AddYIfNegative<int64_t>(i, n);
        if (i < 0 || i >= n) {
          return std::nullopt;
        }
        out.items.push_back(data->items[i]);
      }
      return out;
    }
    if (CheckKind(node, kSlice)) {
      return EvaluateSlice(node, x, depth);
    }
    return std::nullopt;
  }

  static std::optional<Elements> EvaluateSlice(Node* node, const Value* x,
                                               int depth) {
    const auto data = Evaluate(node->input(0), x, depth + 1);
    int64_t start = 0, end = 0, step = 1;
    if (!data || data->is_scalar) {
      return std::nullopt;
    }
    if (node->inputs().size() == 1) {
      // Opset < 10: starts and ends are attributes.
      if (!FetchSoleIntValueOfAttr(node, kstarts, start) ||
          !FetchSoleIntValueOfAttr(node, kends, end)) {
        return std::nullopt;
      }
    } else if (!FetchSoleIntValueOfTensor(node->input(1), start) ||
               !FetchSoleIntValueOfTensor(node->input(2), end) ||
               (node->inputs().size() == 5 &&
                !FetchSoleIntValueOfTensor(node->input(4), step))) {
      return std::nullopt;
    }
    if (step != 1) {
      return std::nullopt;
    }
    const int64_t n = static_cast<int64_t>(data->items.size());
    start = std::clamp<int64_t>(AddYIfNegative<int64_t>(start, n), 0, n);
    end = std::clamp<int64_t>(AddYIfNegative<int64_t>(end, n), start, n);
    Elements out;
    out.items.assign(data->items.begin() + start, data->items.begin() + end);
    return out;
  }
};

}  // namespace onnxsim_passes
}  // namespace optimization
}  // namespace ONNX_NAMESPACE
