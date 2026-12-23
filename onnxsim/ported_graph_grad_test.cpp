/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Exercises ported_graph_grad.cpp: the graph_grad_* / qat_* passes, directly
 * and through the pass registry. That the backward pass leaves the same bytes
 * as the Python client is checked in tests/test_proved_grad.py.
 *
 * Plain asserts and a failure counter, like the other *_test.cpp files here --
 * this repository vendors no gtest.
 */
#include "ported_graph_grad.h"

#include <onnx/onnx_pb.h>

#include <cstdio>
#include <functional>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "json_lite.h"
#include "onnx/defs/parser.h"
#include "pass_registry.h"
#include "qat_graph_builder.h"
#include "raw_data_le.h"

namespace {

int g_failures = 0;

void Check(bool condition, const std::string& what) {
  if (!condition) {
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    ++g_failures;
  }
}

void CheckThrows(const std::function<void()>& fn, const std::string& needle,
                 const std::string& what) {
  try {
    fn();
  } catch (const std::exception& e) {
    Check(std::string(e.what()).find(needle) != std::string::npos,
          what + " (message \"" + e.what() + "\" lacks \"" + needle + "\")");
    return;
  }
  Check(false, what + " (no exception)");
}

onnx::ModelProto Parse(const std::string& text) {
  onnx::ModelProto m;
  const auto status = onnx::OnnxParser::Parse(m, text.c_str());
  if (!status.IsOK()) {
    throw std::runtime_error("parse failed: " + status.ErrorMessage());
  }
  return m;
}

// The slice model for a graph body: inputs/outputs typed, so their shapes
// reach the pass; intermediate shapes via value_info entries the text
// declares itself.
onnx::ModelProto Slice(const std::string& graph) {
  return Parse("<ir_version: 8, opset_import: [\"\" : 17]> " + graph);
}

std::vector<std::string> OpTypes(const onnx::ModelProto& m) {
  std::vector<std::string> ops;
  for (const auto& n : m.graph().node()) ops.push_back(n.op_type());
  return ops;
}

const onnx::TensorProto* Init(const onnx::ModelProto& m,
                              const std::string& name) {
  for (const auto& t : m.graph().initializer()) {
    if (t.name() == name) return &t;
  }
  return nullptr;
}

std::vector<float> Floats(const onnx::TensorProto& t) {
  return onnxsim::DecodeLE<float>(t.raw_data());
}

std::string Grad(const onnxsim::PassResult& r, const std::string& target) {
  for (const auto& pair : r.info.AsObject().at("gradients").AsArray()) {
    if (pair.AsArray()[0].AsString() == target) {
      return pair.AsArray()[1].AsString();
    }
  }
  return "";
}

onnxsim::PassResult Backward(const onnx::ModelProto& slice,
                             const std::string& seed, const std::string& g,
                             const std::vector<std::string>& targets,
                             const std::string& extra = "") {
  std::string t = "[";
  for (size_t i = 0; i < targets.size(); ++i) {
    t += (i ? ",\"" : "\"") + targets[i] + "\"";
  }
  t += "]";
  return onnxsim::RunPass("graph_grad_build_backward", {slice},
                          "{\"grad_outputs\": [[\"" + seed + "\", \"" + g +
                              "\"]], \"targets\": " + t + extra + "}");
}

// Every name the backward adds is under the builder's prefix and the number
// of this run: "<prefix>proved_<counter + 1>_".
bool AllUnder(const onnx::ModelProto& m, const std::string& prefix) {
  for (const auto& n : m.graph().node()) {
    for (const auto& out : n.output()) {
      if (out.rfind(prefix, 0) != 0) return false;
    }
  }
  for (const auto& t : m.graph().initializer()) {
    if (t.name().rfind(prefix, 0) != 0) return false;
  }
  return m.graph().node_size() > 0;
}

void TestLeakyRelu() {
  const auto slice = Slice(R"(
    g (float[2, 3] X) => (float[2, 3] Y) { Y = LeakyRelu <alpha = 0.25> (X) })");
  const auto r = Backward(slice, "Y", "gY", {"X"}, ", \"prefix\": \"bw_\"");
  const auto& m = *r.model;
  for (const auto& n : m.graph().node()) {
    Check(BackwardOps().count(n.op_type()) == 1,
          "LeakyRelu's backward stays in the allowlist: " + n.op_type());
  }
  Check(AllUnder(m, "bw_proved_1_"),
        "the names of the first run are under <prefix>proved_1_");
  Check(m.graph().node(0).has_domain() && m.graph().node(0).domain().empty(),
        "every delta node carries an explicit empty domain");
  bool alpha = false;
  for (const auto& t : m.graph().initializer()) {
    alpha = alpha || (t.data_type() == onnx::TensorProto::FLOAT &&
                      Floats(t) == std::vector<float>({0.25f}));
  }
  Check(alpha, "LeakyRelu's alpha is an initializer");
  Check(Grad(r, "X").rfind("bw_proved_1_", 0) == 0, "LeakyRelu gradient name");
  Check(r.info.AsObject().at("counter").AsInt() == 1,
        "one run takes one number of the builder's counter");
}

void TestCounterResume() {
  const auto slice = Slice(R"(
    g (float[4] X) => (float[4] Y) { Y = Softplus (X) })");
  const auto r = Backward(slice, "Y", "gY", {"X"}, ", \"counter\": 41");
  Check(AllUnder(*r.model, "proved_42_"), "numbering resumes after counter");
  Check(Grad(r, "X").rfind("proved_42_", 0) == 0, "Softplus gradient name");
  Check(r.info.AsObject().at("counter").AsInt() == 42, "counter advanced");
}

void TestGlobalAveragePool() {
  const auto slice = Slice(R"(
    g (float[1, 2, 2, 5] X) => (float[1, 2, 1, 1] Y) {
      Y = GlobalAveragePool (X)
    })");
  const auto r = Backward(slice, "Y", "gY", {"X"});
  bool scale = false;
  for (const auto& t : r.model->graph().initializer()) {
    if (t.data_type() != onnx::TensorProto::FLOAT) continue;
    for (float v : Floats(t)) {
      scale = scale || v == static_cast<float>(1.0 / 10.0);
    }
  }
  Check(scale, "GlobalAveragePool scale is 1/N rounded once to float32");
}

void TestSplitAndDropout() {
  const auto slice = Slice(R"(
    g (float[2, 5] X) => (float[2, 2] A, float[2, 3] B) <int64[2] sizes = {2, 3}, float[2, 2] a, float[2, 3] b, float[2, 5] d> {
      d = Dropout (X)
      a, b = Split <axis = 1> (d, sizes)
      A = Neg (a)
      B = Neg (b)
    })");
  // Only the second Split output carries a gradient.
  const auto r = Backward(slice, "B", "gB", {"X"});
  for (const auto& n : r.model->graph().node()) {
    Check(BackwardOps().count(n.op_type()) == 1,
          "Split's backward stays in the allowlist: " + n.op_type());
  }
  Check(!Grad(r, "X").empty(), "Dropout passes the gradient through");
}

void TestRefusals() {
  {
    // A slope per channel was refused by the hand-written rule; it is proved.
    const auto r = Backward(Slice(R"(
      g (float[2, 3] X, float[3] S) => (float[2, 3] Y) { Y = PRelu (X, S) })"),
                            "Y", "gY", {"X", "S"});
    Check(!Grad(r, "X").empty() && !Grad(r, "S").empty(),
          "PRelu with a slope per channel is differentiated, slope included");
  }
  CheckThrows(
      [] {
        Backward(Slice(R"(
          g (float[2] X) => (float[2] Y) <bool tm = {1}> { Y = Dropout (X, , tm) })"),
                 "Y", "gY", {"X"});
      },
      "Dropout in training mode", "Dropout in training mode is refused");
  CheckThrows(
      [] {
        Backward(Slice(R"(
          g (float[2] X) => (float[2] Y) { Y = Sin (X) })"),
                 "Y", "gY", {"X"});
      },
      "UnsupportedOpError: no proved gradient rule for ai.onnx::Sin",
      "an op without a rule is refused");
  {
    // A dim_param is a size only known when the graph runs: one gradient
    // graph for every size.
    const auto r = Backward(Slice(R"(
      g (float[N, 3] X, float[3, 4] W) => (float[N, 4] Y) { Y = MatMul (X, W) })"),
                            "Y", "gY", {"X", "W"});
    Check(!Grad(r, "X").empty() && !Grad(r, "W").empty(),
          "a symbolic batch is differentiated");
    Check(r.info.AsObject().at("assumptions").AsArray().empty(),
          "nothing had to be assumed for it");
  }
  {
    // Two names where the sizes must agree: refused, unless the caller lets
    // them be taken as equal, and then it is told.
    const auto two = Slice(R"(
      g (float[N, 3] X, float[M, 3] B) => (float[N, 3] Y) { Y = Add (X, B) })");
    CheckThrows([&] { Backward(two, "Y", "gY", {"X", "B"}); },
                "do not broadcast", "two different sizes are refused");
    const auto r = Backward(two, "Y", "gY", {"X", "B"}, ", \"unify\": true");
    const auto& assumed = r.info.AsObject().at("assumptions").AsArray();
    Check(assumed.size() == 1 && assumed[0].AsArray()[0].AsString() == "N" &&
              assumed[0].AsArray()[1].AsString() == "M",
          "with unify, N = M is assumed and reported");
  }
  CheckThrows(
      [] {
        Backward(Slice(R"(
          g (float[2] X) => (float[2] Y) { Y = Elu (X) })"),
                 "Y", "gY", {"Z"});
      },
      "target 'Z' is not reachable", "an unreachable target is refused");
}

void TestAddIsAnAlias() {
  const auto add = Slice(R"(
    g (float[2] X, float[2] W) => (float[2] Y) { Y = Add (X, W) })");
  const auto r = Backward(add, "Y", "gY", {"W"});
  Check(r.model->functions_size() == 0 && r.model->graph().node_size() == 0 &&
            Grad(r, "W") == "gY",
        "the gradient of a same-shape Add is the seed itself");
  CheckThrows(
      [&] { Backward(add, "Y", "gY", {"W"}, ", \"rules\": \"supported\""); },
      "no option 'rules'", "there is one implementation: no rule set to pick");
}

void TestAdamAndSgd() {
  auto r = onnxsim::RunPass(
      "qat_adam_update", std::vector<onnx::ModelProto>{},
      R"({"param": "p", "grad": "g", "m": "m", "v": "v", "lr": "lr",
          "m_correction": "mc", "v_correction": "vc", "counter": 3,
          "shared_const_values": [0.8999999761581421],
          "shared_const_names": ["my_beta1"]})");
  const auto& outs = r.info.AsObject().at("outputs").AsArray();
  Check(outs.size() == 3, "adam returns three outputs");
  bool reused = false;
  for (const auto& n : r.model->graph().node()) {
    for (const auto& in : n.input()) reused = reused || in == "my_beta1";
  }
  Check(reused, "adam reuses an already-interned beta1");
  Check(Init(*r.model, "beta1_4") == nullptr,
        "no duplicate beta1 initializer is created");
  const auto& shared = r.info.AsObject().at("shared_consts").AsArray();
  Check(shared.size() == 4, "beta2, 1-beta1, 1-beta2 and eps newly interned");
  Check(r.info.AsObject().at("counter").AsInt() == 3 + 4 + 14,
        "adam numbering: 4 new constants and 14 nodes after counter 3");

  r = onnxsim::RunPass("qat_sgd_momentum_update",
                       std::vector<onnx::ModelProto>{},
                       R"({"param": "p", "grad": "g", "mom": "mom",
                           "lr": "lr", "momentum": 0.5, "prefix": "s_"})");
  Check(OpTypes(*r.model) ==
            std::vector<std::string>({"Mul", "Add", "Mul", "Sub"}),
        "sgd emits Mul, Add, Mul, Sub");
  const auto* mom = Init(*r.model, "s_momentum_1");
  Check(mom != nullptr && Floats(*mom) == std::vector<float>({0.5f}),
        "sgd momentum constant");
}

void TestMakeStepGraph() {
  const auto body = Parse(R"(
    <ir_version: 8, opset_import: ["" : 17]>
    body (float[batch, 3] x, float[3] w) => (float[1, 1] loss) {
      y = Mul (x, w)
      loss = ReduceMean <keepdims = 0> (y)
      w2 = Sub (w, lr)
    })");
  const auto r = onnxsim::RunPass(
      "qat_make_step_graph", {body},
      R"({"constants": ["x"], "state": [["w", "w2"]], "scalars": ["lr"],
          "loss": "loss", "graph_name": "step"})");
  const auto& g = r.model->graph();
  Check(g.name() == "step", "step graph name");
  Check(g.input_size() == 3 && g.input(0).name() == "x" &&
            g.input(1).name() == "w" && g.input(2).name() == "lr",
        "inputs: constants, state, scalars");
  Check(g.input(0).type().tensor_type().shape().dim(0).dim_param() == "batch",
        "a symbolic constant dimension passes through");
  Check(g.input(2).type().tensor_type().shape().dim_size() == 0,
        "scalars are rank 0");
  Check(g.output_size() == 2 && g.output(0).name() == "w2" &&
            g.output(1).type().tensor_type().shape().dim_size() == 2,
        "outputs: next state, then the declared [1, 1] loss");
  Check(r.model->ir_version() == 8 && r.model->opset_import(0).version() == 17,
        "opset 17 / IR 8");
  CheckThrows(
      [&] {
        onnxsim::RunPass("qat_make_step_graph", {body},
                         R"({"constants": ["nope"]})");
      },
      "not declared", "an undeclared constant is refused");
}

void TestGradientModelAndOpSets() {
  const auto forward = Parse(R"(
    <ir_version: 8, opset_import: ["" : 17]>
    f (float[2, 3] x, float[3, 4] w) => (float loss) {
      y = MatMul (x, w)
      loss = ReduceSum <keepdims = 0> (y)
    })");
  const auto r = onnxsim::RunPass("graph_grad_gradient_model", {forward},
                                  R"({"loss": "loss", "wrt": ["w"]})");
  Check(r.model->graph().output_size() == 1 &&
            r.model->graph().output(0).name() == "grad_grad_0",
        "gradient model output per wrt");

  const auto sets = onnxsim::RunPass("graph_grad_op_sets",
                                     std::vector<onnx::ModelProto>{}, "{}");
  Check(!sets.model.has_value(), "op sets is analysis-only");
  const auto defaults = sets.info.AsObject().at("default_ops").AsArray();
  bool split = false, sin = false;
  for (const auto& v : defaults) {
    split = split || v.AsString() == "Split";
    sin = sin || v.AsString() == "Sin";
  }
  Check(split && !sin, "default ops include Split, not Sin");
  Check(sets.info.AsObject().at("supported_ops").AsArray().size() ==
            SupportedOps().size(),
        "supported_ops is the parity-pinned table");
}

}  // namespace

int main() {
  onnxsim::ListPassNames();
  if (onnxsim::FindPass("graph_grad_build_backward") == nullptr) {
    onnxsim::RegisterGraphGradPasses();
  }
  const std::vector<std::pair<const char*, void (*)()>> tests = {
      {"LeakyRelu", TestLeakyRelu},
      {"CounterResume", TestCounterResume},
      {"GlobalAveragePool", TestGlobalAveragePool},
      {"SplitAndDropout", TestSplitAndDropout},
      {"Refusals", TestRefusals},
      {"AddIsAnAlias", TestAddIsAnAlias},
      {"AdamAndSgd", TestAdamAndSgd},
      {"MakeStepGraph", TestMakeStepGraph},
      {"GradientModelAndOpSets", TestGradientModelAndOpSets},
  };
  for (const auto& [name, fn] : tests) {
    try {
      fn();
    } catch (const std::exception& e) {
      Check(false, std::string(name) + " threw: " + e.what());
    }
  }
  if (g_failures != 0) {
    std::fprintf(stderr, "%d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("ported_graph_grad_test: all passed\n");
  return 0;
}
