// SPDX-License-Identifier: Apache-2.0
//
// How often a Loop runs, when that can be told without running it.
//
// A Loop says so directly when it has a constant trip count and nothing that
// can stop it earlier. Exporters also write loops that have no trip count and
// only a condition on a counter, e.g. what torch.while_loop becomes:
//
//   i = 0
//   while i < limit: x = body(x); i = i + 1
//
// The number of passes is just as fixed there when start, step and limit are
// constants. The analysis reads a graph through callbacks and has no ONNX
// dependency, so that the pass that unrolls loops (on onnx's graph IR) and
// model_info (on GraphProto) share it. model_info.py has a Python twin,
// _loop_trips.

#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace onnxsim {

// A node of the default ONNX domain with one output.
struct LoopNode {
  std::string op_type;
  std::vector<std::string> inputs;
};

struct LoopGraph {
  // The value of the one-element INT64 or BOOL constant `name`, looked up in
  // the enclosing graphs too, or nullopt when it is not one.
  std::function<std::optional<int64_t>(const std::string& name)> constant;
  // The node of this very graph that produces `name`, if there is one.
  std::function<std::optional<LoopNode>(const std::string& name)> producer;
};

struct LoopDescription {
  LoopGraph outer;  // the graph that holds the Loop
  LoopGraph body;
  std::vector<std::string> inputs;        // of the Loop; "" when omitted
  std::vector<std::string> body_inputs;   // iteration, condition, carried...
  std::vector<std::string> body_outputs;  // condition, carried..., scans...
};

// The number of times the body runs, or nullopt when it is not known. A
// condition counts if it is constant, forwarded unchanged, or a comparison of
// int64 values that change by a constant amount per pass. An omitted initial
// condition is taken as true, with the body's own condition still able to stop
// the loop.
std::optional<int64_t> LoopTrips(const LoopDescription& loop);

}  // namespace onnxsim
