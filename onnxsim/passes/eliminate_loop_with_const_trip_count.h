// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

// ATTENTION: The code in this file is highly EXPERIMENTAL.
// Adventurous users should note that the APIs will probably change.

#pragma once

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "counted_loop.h"
#include "onnxoptimizer/pass.h"
#include "onnxoptimizer/passes/pass_util.h"

namespace ONNX_NAMESPACE {
namespace optimization {
// onnxsim's own passes live in this nested namespace so their class
// names never collide (ODR) with the same-named passes compiled into
// onnxoptimizer; RegisterOrReplace still keys them by getPassName().
namespace onnxsim_passes {

// Unrolls a `Loop` node into its constituent iterations when the trip count
// is a compile-time constant (and, if a break condition is also present,
// that condition is provably true on every iteration). This is the `Loop`
// analogue of onnxoptimizer's eliminate_if_with_const_cond: both exist to
// turn a control-flow construct that most downstream ONNX consumers either
// can't ingest at all, or ingest only in restricted form, into plain
// feed-forward ops once the control decision is already known at
// graph-simplification time. A `Loop` over a statically-known range -- the
// ONNX shape emitted for a Python `for i in range(N): ...` with no `break`
// -- is a common case: TVM's Relax ONNX frontend, for one, has no `Loop`
// support at all.
//
// Three forms of `Loop` are unrolled:
//
//  1. Trip-count loop, with or without a break condition, where the break
//     condition (if present) can never fire: the initial `cond` input is a
//     constant `true` and the body's `cond_out` output either forwards the
//     body's own `cond` input unchanged (so by induction it stays `true`
//     forever) or is itself a constant `true`. The body then runs exactly
//     `trip_count` times.
//  2. Any loop (trip count constant or not) whose initial `cond` is a
//     constant `false`: per the Loop spec the condition is checked before
//     every iteration including the first, so the body never runs at all --
//     the loop's outputs are just its initial loop-carried inputs.
//  3. A loop, with or without a trip count, whose condition compares a counter
//     that has a constant start and step with a constant, e.g.
//     `while i < 4: ...; i = i + 1`. torch.while_loop is exported like this.
//     See counted_loop.h.
//
// Only loop-carried dependencies are handled; a `Loop` with scan-outputs is
// left alone (scan-output unrolling needs to synthesize an
// Unsqueeze+Concat per output, which is a reasonable follow-up but adds
// opset-version-dependent node construction this pass doesn't need for the
// common trip-count/accumulator case).
struct EliminateLoopWithConstTripCount final : public FullGraphBasedPass {
  explicit EliminateLoopWithConstTripCount()
      : FullGraphBasedPass(PassType::Nop, PassEfficiency::Complete,
                           PassOptimizationType::Compute) {}

  std::string getPassName() const override {
    return "eliminate_loop_with_const_trip_count";
  }

  // Upper bound on how many iterations this pass will unroll, to keep a
  // constant-but-huge trip count from blowing up the graph.
  static constexpr int64_t kMaxUnrollIterations = 1024;

  PassAnalysisType getPassAnalysisType() const override {
    return PassAnalysisType::CountBased;
  }

  std::shared_ptr<PostPassAnalysis> runPass(Graph &graph) override {
    return std::make_shared<CountBasedPassAnalysis>(
        this, UnrollLoops(graph, nullptr), false, false);
  }

  // Unrolls the loops of `graph` and of its subgraphs, innermost first: a loop
  // whose body holds another subgraph cannot be unrolled. `outer` reads the
  // graphs around `graph`, where the constants of a nested loop often are. (A
  // PredicateBasedPass would only see one graph at a time.)
  unsigned int UnrollLoops(Graph &graph, const ::onnxsim::LoopGraph *outer) {
    unsigned int num_changes = 0;
    ::onnxsim::LoopGraph reader = Reader(graph, outer);
    for (auto it = graph.begin(); it != graph.end(); ++it) {
      Node *node = *it;
      num_changes += DescendOnGraphAttributesAndCount(
          node, [&](Graph &g) { return UnrollLoops(g, &reader); });
      if (const auto trips = UnrollableTripCount(node, reader)) {
        Unroll(node, graph, *trips);
        it.destroyCurrent();
        ++num_changes;
        reader = Reader(graph, outer);  // it refers to nodes of the graph
      }
    }
    return num_changes;
  }

  // The trip count of `loop_node` in the graph that `graph` reads, or nullopt
  // when it is not a known constant.
  static std::optional<int64_t> TripCount(Node *loop_node,
                                          const ::onnxsim::LoopGraph &graph) {
    const auto &inputs = loop_node->inputs();
    const bool has_cond = inputs[1]->node()->kind() != kUndefined;
    if (!has_cond) {
      // Per the Loop spec, when `cond` is omitted the body runs unconditionally
      // for exactly `trip_count` iterations and cond_out is ignored.
      const auto trips = graph.constant(inputs[0]->uniqueName());
      return trips ? std::optional<int64_t>(std::max<int64_t>(*trips, 0))
                   : std::nullopt;
    }
    const auto body = loop_node->g(kbody);
    ::onnxsim::LoopDescription loop;
    loop.outer = graph;
    loop.body = Reader(*body, &loop.outer);
    for (const auto *v : inputs) {
      loop.inputs.push_back(v->node()->kind() == kUndefined ? ""
                                                            : v->uniqueName());
    }
    for (const auto *v : body->inputs()) {
      loop.body_inputs.push_back(v->uniqueName());
    }
    for (const auto *v : body->outputs()) {
      loop.body_outputs.push_back(v->uniqueName());
    }
    return ::onnxsim::LoopTrips(loop);
  }

  static std::optional<int64_t> ConstantScalar(const Tensor *t) {
    if (t == nullptr) {
      return std::nullopt;
    }
    if (t->elem_type() == TensorProto_DataType_INT64) {
      const auto data = ParseTensorData<int64_t>(t);
      if (data.size() == 1) return data[0];
    } else if (t->elem_type() == TensorProto_DataType_BOOL) {
      const auto data = ParseTensorData<bool>(t);
      if (data.size() == 1) return data[0] ? 1 : 0;
    }
    return std::nullopt;
  }

  static std::optional<int64_t> ConstantScalar(const Value *v) {
    return ConstantScalar(FetchConstantTensor(v));
  }

  // Reads `graph`, and constants of the graphs around it through `outer`, which
  // must outlive the reader. The graph is indexed on first use: most graphs
  // hold no loop to ask about.
  static ::onnxsim::LoopGraph Reader(const Graph &graph,
                                     const ::onnxsim::LoopGraph *outer) {
    struct Index {
      bool built = false;
      std::unordered_map<std::string, const Value *> values;
      std::unordered_set<std::string> inputs;
    };
    const auto lazy = std::make_shared<Index>();
    const auto index = [&graph, lazy]() -> const Index & {
      if (!lazy->built) {
        lazy->built = true;
        for (const auto *node : graph.nodes()) {
          if (node->outputs().size() == 1 && node->kind() != kCaptured &&
              node->kind() != kUndefined) {
            lazy->values[node->output()->uniqueName()] = node->output();
          }
        }
        for (const auto *v : graph.inputs()) {
          lazy->inputs.insert(v->uniqueName());
        }
      }
      return *lazy;
    };
    ::onnxsim::LoopGraph reader;
    reader.constant = [&graph, index, outer](
                          const std::string &name) -> std::optional<int64_t> {
      // An initializer named like an input is only that input's default.
      if (index().inputs.count(name) != 0) return std::nullopt;
      if (const Tensor *t = graph.getInitializer(name)) {
        return ConstantScalar(t);
      }
      const auto it = index().values.find(name);
      if (it != index().values.end()) return ConstantScalar(it->second);
      return outer != nullptr ? outer->constant(name) : std::nullopt;
    };
    reader.producer =
        [index](const std::string &name) -> std::optional<::onnxsim::LoopNode> {
      const auto it = index().values.find(name);
      if (it == index().values.end()) return std::nullopt;
      const Node *node = it->second->node();
      if (!node->domain().empty() && node->domain() != "ai.onnx") {
        return std::nullopt;
      }
      ::onnxsim::LoopNode out{node->kind().toString(), {}};
      for (const auto *v : node->inputs()) {
        out.inputs.push_back(v->uniqueName());
      }
      return out;
    };
    return reader;
  }

  // Every value of `graph` a loop body can capture, by name: node outputs,
  // graph inputs and initializers. The last two are not produced by any node in
  // graph.nodes(). Missing them would leave an inlined body reading its weights
  // through a kCaptured placeholder, which no later pass recognizes as a
  // constant until the model is exported and imported again.
  static std::unordered_map<std::string, Value *> ValuesByName(Graph &graph) {
    std::unordered_map<std::string, Value *> values;
    if (!graph.initializers().empty()) {
      // Graph has no accessor for the node that owns the initializer values;
      // reach it through a temporary one, as eliminate_duplicate_initializer
      // does.
      Tensor dummy;
      dummy.setName(graph.getNextUniqueName());
      const std::string dummy_name = dummy.name();
      Node *initializer_node =
          graph.addInitializerAndCreateValue(dummy)->node();
      graph.eraseInitializer(dummy_name);
      for (auto *v : initializer_node->outputs()) {
        values[v->uniqueName()] = v;
      }
    }
    for (auto *v : graph.inputs()) {
      values[v->uniqueName()] = v;
    }
    for (auto *x : graph.nodes()) {
      for (auto *x_output : x->outputs()) {
        values[x_output->uniqueName()] = x_output;
      }
    }
    return values;
  }

  // The number of passes to unroll `node` into, or nullopt when it is not a
  // Loop that can be unrolled. `graph` reads the graph that holds it.
  static std::optional<int64_t> UnrollableTripCount(
      Node *node, const ::onnxsim::LoopGraph &graph) {
    if (node->kind() != kLoop || !node->hasAttribute(kbody)) {
      return std::nullopt;
    }
    const auto &inputs = node->inputs();
    if (inputs.size() < 2) {
      return std::nullopt;
    }
    const size_t n = inputs.size() - 2;
    if (node->outputs().size() != n) {
      // Has scan-outputs; not handled by this pass.
      return std::nullopt;
    }

    if (inputs[0]->node()->kind() == kUndefined &&
        inputs[1]->node()->kind() == kUndefined) {
      return std::nullopt;  // endless
    }
    const auto trips = TripCount(node, graph);
    if (!trips || *trips > kMaxUnrollIterations) {
      return std::nullopt;
    }
    if (*trips == 0) {
      return trips;  // the body is not needed, whatever it holds
    }

    const auto body = node->g(kbody);
    if (body->inputs().size() != 2 + n || body->outputs().size() != 1 + n) {
      return std::nullopt;  // unexpected body signature
    }
    // copyAttributes does not rewrite lexical captures inside nested graph
    // attributes. The IR tracks subgraph-bearing nodes sparsely, so use its
    // graph walk instead of scanning every body node and attribute.
    bool has_nested_graph = false;
    body->forSelfAndEachSubGraph([&](Graph *graph) {
      has_nested_graph = has_nested_graph || graph != body.get();
    });
    if (has_nested_graph) {
      return std::nullopt;
    }

    return trips;
  }

  // Puts the passes in front of `loop_node`, whose outputs are then unused.
  static void Unroll(Node *loop_node, Graph &parent_graph, int64_t trip_count) {
    const auto &loop_inputs = loop_node->inputs();
    const size_t n = loop_inputs.size() - 2;

    std::vector<Value *> carry(n);
    for (size_t j = 0; j < n; ++j) {
      carry[j] = loop_inputs[2 + j];
    }

    if (trip_count > 0) {
      const auto body = loop_node->g(kbody);

      const auto unique_name_to_value_in_parent = ValuesByName(parent_graph);

      for (int64_t iter = 0; iter < trip_count; ++iter) {
        Node *iter_const = parent_graph.create(kConstant, 1);
        {
          Tensor t;
          t.elem_type() = TensorProto_DataType_INT64;
          t.int64s().push_back(iter);
          iter_const->t_(kvalue, t);
        }
        iter_const->output()->setElemType(TensorProto_DataType_INT64);
        iter_const->output()->setSizes({});
        iter_const->insertBefore(loop_node);

        Node *cond_const = parent_graph.create(kConstant, 1);
        {
          Tensor t;
          t.elem_type() = TensorProto_DataType_BOOL;
          t.int32s().push_back(1);
          cond_const->t_(kvalue, t);
        }
        cond_const->output()->setElemType(TensorProto_DataType_BOOL);
        cond_const->output()->setSizes({});
        cond_const->insertBefore(loop_node);

        std::unordered_map<std::string, Value *> value_dict;
        value_dict[body->inputs()[0]->uniqueName()] = iter_const->output();
        value_dict[body->inputs()[1]->uniqueName()] = cond_const->output();
        for (size_t j = 0; j < n; ++j) {
          value_dict[body->inputs()[2 + j]->uniqueName()] = carry[j];
        }

        for (auto *node : body->nodes()) {
          auto *new_node =
              parent_graph.create(node->kind(), node->outputs().size());
          new_node->insertBefore(loop_node);
          new_node->copyAttributes(*node);
          for (const auto *input : node->inputs()) {
            const auto &unique_name = input->uniqueName();
            auto vit = value_dict.find(unique_name);
            if (vit != value_dict.end()) {
              new_node->addInput(vit->second);
              continue;
            }
            if (input->node()->kind() == kCaptured) {
              auto it = unique_name_to_value_in_parent.find(unique_name);
              if (it == unique_name_to_value_in_parent.end()) {
                // a value from the parent graph of parent_graph
                auto *captured_node = parent_graph.create(kCaptured, 1);
                captured_node->output()->setUniqueName(unique_name);
                new_node->addInput(captured_node->output());
              } else {
                new_node->addInput(it->second);
              }
            } else if (input->node()->kind() == kParam) {
              ONNX_ASSERT(body->is_constant_initializer(input));
              const Tensor &initializer_subgraph =
                  *body->getInitializer(unique_name);
              // Copy the tensor under a fresh name: the body is inlined once
              // per iteration, so reusing its original initializer name
              // verbatim would add several distinctly-owned initializers
              // under the same name to parent_graph, one per iteration.
              Tensor initializer_parent_graph = initializer_subgraph;
              initializer_parent_graph.setName(
                  parent_graph.getNextUniqueName());
              new_node->addInput(parent_graph.addInitializerAndCreateValue(
                  initializer_parent_graph));
            } else {
              ONNX_ASSERTM(false,
                           "loop body input not in value_dict can only be "
                           "captured, param, or a body input/carried value");
            }
          }
          for (size_t i = 0; i < node->outputs().size(); ++i) {
            const auto *output_in_subgraph = node->outputs()[i];
            auto *output_in_parent_graph = new_node->outputs()[i];
            value_dict[output_in_subgraph->uniqueName()] =
                output_in_parent_graph;
          }
        }

        // Resolve this iteration's loop-carried outputs (body outputs
        // [1 .. n], skipping cond_out at index 0 -- it is never needed here:
        // either it was already proven constant-true, or the outer `cond`
        // input was omitted and cond_out is spec-ignored).
        const auto &body_outputs = body->outputs();
        for (size_t j = 0; j < n; ++j) {
          const auto *output_in_subgraph = body_outputs[1 + j];
          const auto &unique_name = output_in_subgraph->uniqueName();
          Value *resolved = nullptr;
          auto it = value_dict.find(unique_name);
          if (it != value_dict.end()) {
            resolved = it->second;
          } else if (output_in_subgraph->node()->kind() == kCaptured) {
            auto parent_it = unique_name_to_value_in_parent.find(unique_name);
            if (parent_it == unique_name_to_value_in_parent.end()) {
              auto *captured_node = parent_graph.create(kCaptured, 1);
              captured_node->insertBefore(loop_node);
              captured_node->output()->setUniqueName(unique_name);
              resolved = captured_node->output();
            } else {
              resolved = parent_it->second;
            }
          } else if (output_in_subgraph->node()->kind() == kParam) {
            ONNX_ASSERT(body->is_constant_initializer(output_in_subgraph));
            const Tensor &initializer_subgraph =
                *body->getInitializer(unique_name);
            Tensor initializer_parent_graph = initializer_subgraph;
            initializer_parent_graph.setName(parent_graph.getNextUniqueName());
            resolved = parent_graph.addInitializerAndCreateValue(
                initializer_parent_graph);
          } else {
            ONNX_ASSERTM(false,
                         "loop body output not in value_dict can only be "
                         "captured or param");
          }
          carry[j] = resolved;
        }
      }
    }

    for (size_t j = 0; j < n; ++j) {
      Value *output = loop_node->outputs()[j];
      // A graph output keeps its name by giving it to the value that replaces
      // it. That must not rename a graph input, nor another graph output.
      const auto graph_outputs = parent_graph.outputs();
      const auto is_graph_output = [&](const Value *v) {
        return std::find(graph_outputs.begin(), graph_outputs.end(), v) !=
               graph_outputs.end();
      };
      const auto kind = carry[j]->node()->kind();
      if (is_graph_output(output) &&
          (kind == kParam || kind == kCaptured || is_graph_output(carry[j]))) {
        Node *identity = parent_graph.create(kIdentity, 1);
        identity->addInput(carry[j]);
        identity->insertBefore(loop_node);
        identity->output()->copyMetadata(carry[j]);
        carry[j] = identity->output();
      }
      output->replaceAllUsesWith(carry[j]);
    }
  }
};

}  // namespace onnxsim_passes
}  // namespace optimization
}  // namespace ONNX_NAMESPACE
