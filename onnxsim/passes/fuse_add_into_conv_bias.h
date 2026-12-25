// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

// ATTENTION: The code in this file is highly EXPERIMENTAL.
// Adventurous users should note that the APIs will probably change.

#pragma once

#include <cstdint>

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
//   Y = Add(Conv(X, W, B), A)      (or ConvTranspose)
// After:
//   Y = Conv(X, W, B + A)
//
// for constant B and A, where A is one value or one per output channel. The sum
// is emitted as nodes on constants, which the constant folder materialises.
// fuse_add_bias_into_conv covers the Conv that has no bias yet.
struct FuseAddIntoConvBias final : public PredicateBasedPass {
  explicit FuseAddIntoConvBias()
      : PredicateBasedPass(PassType::Fuse, PassEfficiency::Complete,
                           PassOptimizationType::Compute) {}

  std::string getPassName() const override { return "fuse_add_into_conv_bias"; }

  // Index (0 or 1) of the Add operand that is a Conv used only by this Add and
  // with a constant bias, or -1 if neither is.
  static int ConvOperandIndex(Node* add) {
    for (int i = 0; i < 2; ++i) {
      Value* v = add->input(i);
      if ((CheckKind(v, kConv) || CheckKind(v, kConvTranspose)) &&
          v->uses().size() == 1 && v->node()->inputs().size() == 3 &&
          IsConstantTensor(v->node(), 2)) {
        return i;
      }
    }
    return -1;
  }

  bool patternMatchPredicate(Node* node) override {
    if (!CheckKind(node, kAdd) || node->inputs().size() != 2) {
      return false;
    }
    const int conv_index = ConvOperandIndex(node);
    return conv_index >= 0 && IsConstantTensor(node, 1 - conv_index);
  }

  bool runTransform(Node* node, Graph& graph,
                    NodeDestroyType& destroy_current) override {
    destroy_current = NodeDestroyType::DestroyZero;
    const int conv_index = ConvOperandIndex(node);
    Node* conv = node->input(conv_index)->node();
    Value* addend = node->input(1 - conv_index);
    const Tensor* bias_t = FetchConstantTensor(conv->input(2));
    const Tensor* addend_t = FetchConstantTensor(addend);
    if (bias_t == nullptr || addend_t == nullptr ||
        bias_t->elem_type() != addend_t->elem_type() ||
        bias_t->sizes().size() != 1 || !conv->input(1)->has_sizes()) {
      return false;
    }

    // Right-aligned against the output, only the channel axis (1) may be
    // longer than one, and the addend may not raise the output's rank.
    const int64_t channels = bias_t->sizes()[0];
    const int64_t rank = static_cast<int64_t>(conv->input(1)->sizes().size());
    const auto& sizes = addend_t->sizes();
    const int64_t offset = rank - static_cast<int64_t>(sizes.size());
    if (offset < 0) {
      return false;
    }
    for (size_t i = 0; i < sizes.size(); ++i) {
      const bool channel_axis = offset + static_cast<int64_t>(i) == 1;
      if (sizes[i] != 1 && !(channel_axis && sizes[i] == channels)) {
        return false;
      }
    }

    Tensor shape_t;
    shape_t.elem_type() = ONNX_NAMESPACE::TensorProto_DataType_INT64;
    shape_t.sizes().push_back(1);
    shape_t.int64s().push_back(-1);
    Node* flat = graph.create(kReshape, 1);
    flat->addInput(addend);
    flat->addInput(graph.addInitializerAndCreateValue(shape_t));
    flat->insertBefore(conv);
    Node* sum = graph.create(kAdd, 1);
    sum->addInput(conv->input(2));
    sum->addInput(flat->output());
    sum->insertBefore(conv);
    // A Constant node may sit after the Conv it is now an input of.
    if (addend->node()->kind() == kConstant && conv->isBefore(addend->node())) {
      addend->node()->moveBefore(flat);
    }

    if (!conv->output()->has_sizes() && node->output()->has_sizes()) {
      conv->output()->setSizes(node->output()->sizes());
    }
    if (!tryReplacingAllUsesWith(node->output(), conv->output())) {
      sum->destroy();
      flat->destroy();
      return false;
    }
    conv->replaceInput(2, sum->output());
    destroy_current = NodeDestroyType::DestroyOne;
    return true;
  }
};

}  // namespace onnxsim_passes
}  // namespace optimization
}  // namespace ONNX_NAMESPACE
