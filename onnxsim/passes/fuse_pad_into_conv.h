// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

// ATTENTION: The code in this file is highly EXPERIMENTAL.
// Adventurous users should note that the APIs will probably change.

#pragma once

// Before:
//   P = Pad(X) - opset 10 and below (or) Pad(X, Pads, [Constant_value]) - opset
//   11 and above Z = Conv(P, Y)
// After:
//   Z = Conv(X, Y) with "pads" attribute set
//
// the pass handles the case when Pad is zero-padding the input
// (i.e. mode=constant and Constant_value=0)

#include <algorithm>
#include <numeric>

#include "onnx/defs/tensor_util.h"
#include "onnxoptimizer/pass.h"
#include "onnxoptimizer/passes/pass_util.h"

namespace ONNX_NAMESPACE {
namespace optimization {
// onnxsim's own passes live in this nested namespace so their class
// names never collide (ODR) with the same-named passes compiled into
// onnxoptimizer; RegisterOrReplace still keys them by getPassName().
namespace onnxsim_passes {

struct FusePadIntoConv final : public PredicateBasedPass {
  explicit FusePadIntoConv()
      : PredicateBasedPass(PassType::Fuse, PassEfficiency::Complete,
                           PassOptimizationType::Compute) {}
  std::string getPassName() const override { return "fuse_pad_into_conv"; }
  bool patternMatchPredicate(Node* node) override {
    return CheckKind(node, kConv, 0, kPad);
  }
  bool runTransform(Node* n, Graph& graph,
                    NodeDestroyType& destroy_current) override {
    destroy_current = NodeDestroyType::DestroyZero;

    // Only worth it if the Pad goes away, so every use must be the data input
    // of a Conv; each of them takes the padding over on its own visit.
    const auto pad_uses = n->input(0)->uses();
    if (std::any_of(pad_uses.begin(), pad_uses.end(), [](const Use& use) {
          return !CheckKind(use.user, kConv) || use.offset != 0;
        })) {
      return false;
    }

    Node* conv = n;
    Node* pad = PrevNode(n, 0);

    // Process 'pads' data
    std::vector<int64_t> pads;
    if (!GetValueFromAttrOrInput(pad, kpads, 1, pads)) {
      return false;
    }

    // Process 'mode'
    std::string default_pad_mode{"constant"};

    // cannot fuse if the pad mode is not "Constant"
    if (GetValueFromAttrWithDefault(pad, kmode, default_pad_mode) !=
        default_pad_mode) {
      return false;
    }

    // Process 'Constant_value'
    {
      union ConstantValueType {
        int32_t i32;
        int64_t i64;
        float f32;
        double f64;
        uint8_t ui8;
        int8_t i8;
        uint16_t ui16;
        int16_t i16;
      } cv;

#define Define_GetConstantValueFromInput(token) \
  (GetValueFromInput(pad, 2, cv.token) && cv.token == decltype(cv.token)(0))

      do {
        // Legacy (opset <= 10) Pad carries its fill value as the 'value'
        // attribute; a nonzero one is not the implicit zero padding of Conv.
        if (GetValueFromAttr(pad, kvalue, cv.f64)) {
          if (cv.f64 == double(0)) {
            break;
          }
          return false;
        }
        if (pad->inputs().size() >= 3) {
          if (pad->input(2)->uniqueName().empty()) {
            break;
          }
          if (Define_GetConstantValueFromInput(i32) ||
              Define_GetConstantValueFromInput(i64) ||
              Define_GetConstantValueFromInput(f32) ||
              Define_GetConstantValueFromInput(f64) ||
              Define_GetConstantValueFromInput(ui8) ||
              Define_GetConstantValueFromInput(i8) ||
              Define_GetConstantValueFromInput(ui16) ||
              Define_GetConstantValueFromInput(i16)) {
            break;
          }
          return false;
        }
      } while (0);

#undef Define_GetConstantValueFromInput
    }

    // check if some values in 'pads' prevents us from fusing it into 'Conv'
    // node
    int pads_size = static_cast<int>(pads.size());

    // check if padding is applied only on feature dims
    if (pads[0] != 0 || pads[1] != 0 || pads[pads_size / 2] != 0 ||
        pads[pads_size / 2 + 1] != 0) {
      return false;
    }

    // check if padding is only positive
    if (std::any_of(pads.begin(), pads.end(),
                    [](int64_t local_value) { return local_value < 0; })) {
      return false;
    }

    // Clean the auto_pad if NOTSET
    if (conv->hasAttribute(Symbol("auto_pad"))) {
      if (conv->s(Symbol("auto_pad")) != "NOTSET") {
        return false;
      }
      conv->removeAttribute(Symbol("auto_pad"));
    }

    int conv_pads_size = pads_size - 4;
    std::vector<int64_t> conv_pads(conv_pads_size, 0);
    // Fuse into existing padding, if available
    if (conv->hasAttribute(kpads)) {
      conv_pads = conv->is(kpads);
    }

    for (int i = 2, j = 0; i < pads_size / 2; ++i, ++j) {
      conv_pads[j] += pads[i];
      conv_pads[conv_pads_size / 2 + j] += pads[pads_size / 2 + i];
    }

    conv->is_(kpads, std::move(conv_pads));
    conv->replaceInput(0, pad->inputs()[0]);
    if (pad->output()->uses().empty()) {
      pad->destroy();
    }

    return true;
  }
};

}  // namespace onnxsim_passes
}  // namespace optimization
}  // namespace ONNX_NAMESPACE
