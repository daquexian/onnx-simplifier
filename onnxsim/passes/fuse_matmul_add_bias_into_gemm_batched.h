// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

// ATTENTION: The code in this file is highly EXPERIMENTAL.
// Adventurous users should note that the APIs will probably change.

#pragma once

// Before:
//   Z = MatMul(X, W)          // X rank >= 3, W a 2-D constant [K, N]
//   A = Z + b                 // b broadcastable over the last (N) axis
// After:
//   X2 = Reshape(X, [-1, K])
//   G  = Gemm(X2, W, b)       // alpha=beta=1, transA=transB=0  -> [-1, N]
//   A  = Reshape(G, [d0, ..., d_{r-2}, N])
//
// `fuse_matmul_add_bias_into_gemm` only fuses the 2-D case. Transformer models
// apply linear layers to rank-3 activations `[B, S, K] . [K, N]`, so the MatMul
// is batched and that pass bails. This pass collapses the leading dims to a
// single 2-D Gemm and reshapes back.
//
// NOTE: This is a node-count / graph-shape rewrite (it trades a batched MatMul
// for Reshape + Gemm + Reshape). Batched MatMul and 2-D Gemm are equivalent
// work and modern runtimes execute batched MatMul natively, so this is not
// guaranteed to be faster. It is registered as PassType::Other, so
// GetFuseAndEliminationPass does not select it, but Simplify() names it
// explicitly and it therefore DOES run by default (see onnxsim.cpp); use
// skip_optimization to turn it off.
//
// How the output shape [d0, ..., d_{r-2}, N] is rebuilt depends on how many
// leading dims are unknown:
//   - none: a constant shape.
//   - one:  still a constant shape, with -1 in that position.
//   - more: it has to be computed at runtime, Concat(Slice(Shape(X)), [N]).
//     That trades MatMul + Add for seven nodes, so under the default
//     GemmFusionBackend::kOrtCpu the pass leaves such a MatMul alone;
//     kUnrestricted still rewrites it.
//
// Under kOrtCpu the pass also leaves a MatMul alone when neither Reshape would
// go away again, since MatMul + Add then becomes three nodes and runs no
// faster. A Reshape goes away when it meets another one, or when only
// element-wise ops are between it and another such linear layer (see
// eliminate_reshape_around_elementwise.h). A ConvNeXt V2 block has neither: its
// GRN between the two layers reduces over the leading dims.

#include <unordered_set>
#include <vector>

#include "eliminate_reshape_around_elementwise.h"
#include "gemm_fusion_backend.h"
#include "onnx/common/assertions.h"
#include "onnxoptimizer/pass.h"
#include "onnxoptimizer/passes/pass_util.h"

namespace ONNX_NAMESPACE {
namespace optimization {
// onnxsim's own passes live in this nested namespace so their class
// names never collide (ODR) with the same-named passes compiled into
// onnxoptimizer; RegisterOrReplace still keys them by getPassName().
namespace onnxsim_passes {

struct FuseMatMulAddBiasIntoGemmBatched final : public PredicateBasedPass {
  explicit FuseMatMulAddBiasIntoGemmBatched()
      : PredicateBasedPass(PassType::Other, PassEfficiency::Complete,
                           PassOptimizationType::Compute) {}
  std::string getPassName() const override {
    return "fuse_matmul_add_bias_into_gemm_batched";
  }

  // This pass instance is reused across every round of onnxsim's
  // simplification fixed point, but a batch of reserved names is only valid
  // for the graph state it was reserved against -- other passes/rounds can
  // introduce new names in between. Drop any leftover reservation from a
  // prior runPass() call so nextReservedName() always reserves fresh against
  // the current graph (mirrors ExtractConstantToInitializer's own
  // initializePass, same rationale).
  bool initializePass(Graph&) override {
    reserved_names_.clear();
    reserved_used_ = 0;
    return false;
  }

  static Value* MakeInt64Constant(Graph& graph, std::vector<int64_t> data,
                                  std::string name) {
    Tensor t;
    t.setName(std::move(name));
    t.sizes().push_back(static_cast<int64_t>(data.size()));
    t.elem_type() = TensorProto_DataType_INT64;
    t.int64s() = std::move(data);
    return graph.addInitializerAndCreateValue(std::move(t));
  }

  // The leading dims of the output shape as Reshape operands, with -1 standing
  // for the (at most one) unknown dim. Returns false when no constant shape can
  // express them: two or more unknown dims, or an unknown dim next to a zero
  // one, where Reshape cannot infer the -1.
  static bool ConstantLeadingDims(const std::vector<Dimension>& x_shape,
                                  std::vector<int64_t>& leading_dims) {
    int unknown = 0;
    bool has_zero = false;
    leading_dims.clear();
    for (size_t i = 0; i + 1 < x_shape.size(); ++i) {
      if (x_shape[i].is_int) {
        has_zero |= x_shape[i].dim == 0;
        leading_dims.push_back(x_shape[i].dim);
      } else {
        ++unknown;
        leading_dims.push_back(-1);
      }
    }
    return unknown == 0 || (unknown == 1 && !has_zero);
  }

  // Add is commutative, so the MatMul may be either operand. Exporters differ:
  // HuggingFace linear layers emit ``Add(bias, MatMul(x, W))`` (MatMul second).
  // Return the operand index feeding the fusible MatMul, or -1.
  static int MatMulOperandIndex(Node* node) {
    if (node->kind() != kAdd || node->inputs().size() != 2) {
      return -1;
    }
    for (int i = 0; i < 2; ++i) {
      if (CheckKind(node->input(i), kMatMul) &&
          node->input(i)->uses().size() == 1) {
        return i;
      }
    }
    return -1;
  }

  static bool IsFusible(Node* node) {
    const int mm_idx = MatMulOperandIndex(node);
    if (mm_idx < 0) {
      return false;
    }
    Value* matmul_out = node->input(mm_idx);
    Node* matmul = matmul_out->node();
    Value* x = matmul->input(0);
    Value* w = matmul->input(1);

    // X: rank >= 3 with a static trailing dim K.
    if (!x->has_sizes()) {
      return false;
    }
    const auto& x_shape = x->sizes();
    if (x_shape.size() < 3 || !x_shape.back().is_int) {
      return false;
    }
    const int64_t k = x_shape.back().dim;

    // ONNX Runtime's CPU execution provider has no fast Gemm kernel for
    // FLOAT16 (it falls back to a naive/reference path) even though its
    // MatMul kernel does -- see fuse_matmul_add_bias_into_gemm.h's file
    // comment for the measurement (a K=1024, N=4096 case: ~110ms for
    // MatMul+Add vs. ~7.8s for the fused Gemm). Under the default
    // GemmFusionBackend::kOrtCpu (see gemm_fusion_backend.h), bail out for
    // any type but FLOAT32 so this pass only fires where the fusion is
    // actually a speedup on that backend; GemmFusionBackend::kUnrestricted
    // skips this guard for a deployment target where it does not apply.
    if (onnxsim::GetGemmFusionBackend() ==
            onnxsim::GemmFusionBackend::kOrtCpu &&
        x->elemType() != TensorProto_DataType_FLOAT) {
      return false;
    }

    // W: a 2-D constant [K, N] with static dims, matching K.
    if (!IsConstantTensor(w) || !w->has_sizes()) {
      return false;
    }
    const auto& w_shape = w->sizes();
    if (w_shape.size() != 2 || !w_shape[0].is_int || !w_shape[1].is_int) {
      return false;
    }
    if (w_shape[0].dim != k) {
      return false;
    }
    const int64_t n = w_shape[1].dim;

    // bias: 1-D, broadcastable over the N axis only ([N] or [1]).
    Value* bias = node->input(1 - mm_idx);
    if (!bias->has_sizes()) {
      return false;
    }
    const auto& bias_shape = bias->sizes();
    if (bias_shape.size() != 1 || !bias_shape[0].is_int) {
      return false;
    }
    if (bias_shape[0].dim != n && bias_shape[0].dim != 1) {
      return false;
    }

    std::vector<int64_t> leading_dims;
    if (!ConstantLeadingDims(x_shape, leading_dims)) {
      // The output shape would have to be computed at runtime; see the file
      // comment for why that is not worth it by default.
      if (onnxsim::GetGemmFusionBackend() ==
          onnxsim::GemmFusionBackend::kOrtCpu) {
        return false;
      }
      // Slice with its bounds as inputs needs opset >= 10.
      const int opset = getOpsetVersion(*node->owningGraph());
      if (opset != 0 && opset < 10) {
        return false;
      }
    }
    return true;
  }

  using Elementwise = EliminateReshapeAroundElementwise;

  // Whether ``node`` is the bias Add of a linear layer that this pass rewrites,
  // or the Reshape it has already become.
  static bool IsLinearOutput(Node* node) {
    return IsFusible(node) || (node->kind() == kReshape &&
                               CheckKind(node->input(0)->node(), kGemm));
  }

  // Whether only element-wise ops lie between ``x``, the input of a linear
  // layer, and the outputs of other linear layers, so that the Reshapes on both
  // sides cancel. The conditions are those of
  // eliminate_reshape_around_elementwise. ``source``, if given, has to be one
  // of those outputs.
  static bool ComesFromLinear(const Value* x, const Node* reader,
                              const Value* source = nullptr) {
    for (const auto& d : x->sizes()) {
      if (!d.is_int) return false;
    }
    std::unordered_set<const Node*> region = {reader};
    std::vector<const Value*> pending = {x};
    bool from_linear = false;
    bool from_source = source == nullptr;
    while (!pending.empty()) {
      const Value* v = pending.back();
      pending.pop_back();
      for (const auto& use : v->uses()) {
        if (region.count(use.user) == 0) return false;
      }
      Node* producer = const_cast<Node*>(v->node());
      if (IsLinearOutput(producer)) {
        from_linear = true;
        from_source |= v == source;
        continue;
      }
      if (!Elementwise::IsElementwise(producer) || !v->has_sizes() ||
          !Elementwise::SameShape(v->sizes(), x->sizes())) {
        return false;
      }
      region.insert(producer);
      for (const Value* in : producer->inputs()) {
        if (Elementwise::IsTrailingBroadcastConstant(in)) continue;
        if (region.count(in->node()) == 0) pending.push_back(in);
      }
    }
    return from_linear && from_source;
  }

  // Whether another linear layer reads ``out`` through element-wise ops only.
  static bool GoesToLinear(const Value* out) {
    std::unordered_set<const Node*> seen;
    std::vector<const Value*> pending = {out};
    while (!pending.empty()) {
      const Value* v = pending.back();
      pending.pop_back();
      for (const auto& use : v->uses()) {
        Node* user = use.user;
        if (!seen.insert(user).second) continue;
        if (user->kind() == kMatMul && use.offset == 0) {
          const auto uses = user->output()->uses();
          if (uses.size() == 1 && IsFusible(uses[0].user) &&
              ComesFromLinear(v, user, out)) {
            return true;
          }
        } else if (Elementwise::IsElementwise(user)) {
          pending.push_back(user->output());
        }
      }
    }
    return false;
  }

  static bool IsWorthRewriting(Node* add) {
    Node* matmul = add->input(MatMulOperandIndex(add))->node();
    const Value* x = matmul->input(0);
    if (CheckKind(x->node(), kReshape) && x->uses().size() == 1) return true;
    const auto uses = add->output()->uses();
    bool only_reshaped = !uses.empty();
    for (const auto& use : uses) {
      // Not a Reshape, but attention head pruning (pruning.py) recognizes the
      // joint query/key/value projection before a Split by its Gemm.
      if (use.user->kind() == Symbol("Split")) return true;
      only_reshaped &= use.user->kind() == kReshape && use.offset == 0;
    }
    return only_reshaped || ComesFromLinear(x, matmul) ||
           GoesToLinear(add->output());
  }

  bool patternMatchPredicate(Node* node) override {
    return IsFusible(node) && (onnxsim::GetGemmFusionBackend() !=
                                   onnxsim::GemmFusionBackend::kOrtCpu ||
                               IsWorthRewriting(node));
  }

  bool runTransform(Node* n, Graph& graph,
                    NodeDestroyType& destroy_current) override {
    destroy_current = NodeDestroyType::DestroyZero;

    const int mm_idx = MatMulOperandIndex(n);
    Node* matmul = n->input(mm_idx)->node();
    Value* x = matmul->input(0);
    Value* w = matmul->input(1);
    Value* bias = n->input(1 - mm_idx);

    const auto& x_shape = x->sizes();
    const int64_t rank = static_cast<int64_t>(x_shape.size());
    const int64_t k = x_shape.back().dim;
    const int64_t out_n = w->sizes()[1].dim;

    // X2 = Reshape(X, [-1, K])
    Node* pre = graph.create(kReshape, 1);
    pre->addInput(x);
    pre->addInput(MakeInt64Constant(graph, {-1, k}, nextReservedName(graph)));

    // G = Gemm(X2, W, bias)
    Node* gemm = graph.create(kGemm, 1);
    gemm->addInput(pre->output());
    gemm->addInput(w);
    gemm->addInput(bias);
    gemm->f_(kalpha, 1.0);
    gemm->f_(kbeta, 1.0);
    gemm->i_(ktransA, 0);
    gemm->i_(ktransB, 0);

    // Reconstruct the output shape [d0, ..., d_{r-2}, N].
    std::vector<int64_t> leading_dims;
    const bool constant_shape = ConstantLeadingDims(x_shape, leading_dims);

    // A = Reshape(G, out_shape)
    Node* post = graph.create(kReshape, n->outputs().size());
    post->addInput(gemm->output());

    // Order nodes: pre -> gemm -> [shape ops] -> post -> n.
    pre->insertBefore(n);
    gemm->insertBefore(n);

    if (constant_shape) {
      std::vector<int64_t> out_shape = std::move(leading_dims);
      out_shape.push_back(out_n);
      post->addInput(MakeInt64Constant(graph, std::move(out_shape),
                                       nextReservedName(graph)));
    } else {
      // shape(X) -> slice off the last dim -> concat with [N]
      Node* shape = graph.create(Symbol("Shape"), 1);
      shape->addInput(x);
      shape->insertBefore(n);

      Node* slice = graph.create(kSlice, 1);
      slice->addInput(shape->output());
      slice->addInput(
          MakeInt64Constant(graph, {0}, nextReservedName(graph)));  // starts
      slice->addInput(MakeInt64Constant(graph, {rank - 1},
                                        nextReservedName(graph)));  // ends
      slice->addInput(
          MakeInt64Constant(graph, {0}, nextReservedName(graph)));  // axes
      slice->insertBefore(n);

      Node* concat = graph.create(kConcat, 1);
      concat->addInput(slice->output());
      concat->addInput(
          MakeInt64Constant(graph, {out_n}, nextReservedName(graph)));
      concat->i_(kaxis, 0);
      concat->insertBefore(n);

      post->addInput(concat->output());
    }

    for (int i = 0; i < static_cast<int>(n->outputs().size()); ++i) {
      post->outputs()[i]->copyMetadata(n->outputs()[i]);
    }
    post->insertBefore(n);

    if (!tryReplacingAllUsesWith(n, post)) {
      return false;
    }
    // Destroy the Add; the now-dead MatMul is cleaned up by DCE.
    destroy_current = NodeDestroyType::DestroyOne;
    return true;
  }

 private:
  // Each match mints up to 5 fresh initializer names (pre-reshape's shape,
  // plus either the post-reshape's shape or -- on the dynamic-leading-dims
  // path -- Slice's starts/ends/axes and Concat's [N]). Each of those,
  // undrawn from a reservation, would go through
  // Graph::addInitializerAndCreateValue -> getNextUniqueName(), and every
  // such call pays a full graph (and subgraph) scan of its own -- on a
  // transformer model with dozens of batched Linear layers this made the
  // pass's modify-phase cost scale with matches * graph size instead of
  // matches (see model-regression CI's pass-phase profiling: BERT showed
  // ~1.4ms/match here despite patternMatchPredicate being ~0). Same fix as
  // ExtractConstantToInitializer (onnxsim issue #651): draw from a batch
  // reserved via Graph::reserveUniqueNames() (one scan per batch) instead of
  // one scan per name.
  static constexpr size_t kNameBatchSize = 256;
  std::vector<std::string> reserved_names_;
  size_t reserved_used_ = 0;

  std::string nextReservedName(Graph& graph) {
    if (reserved_used_ >= reserved_names_.size()) {
      reserved_names_ = graph.reserveUniqueNames(kNameBatchSize);
      reserved_used_ = 0;
    }
    return std::move(reserved_names_[reserved_used_++]);
  }
};

}  // namespace onnxsim_passes
}  // namespace optimization
}  // namespace ONNX_NAMESPACE
