/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Exercises graph_grad.{h,cpp}: the C++ client of the proved autograd.
 *
 * What a gradient is is not tested here. The emitter is proved (nfcxx
 * lean/Autograd), tests/test_proved_grad.py compares what it emits with
 * finite differences, and the same file holds this client to the Python one
 * byte for byte. Nothing in this build evaluates an ONNX graph anyway. What
 * is checked here is the client: that a slice reaches the library with its
 * attributes, constants and shapes, that the answer lands in the builder
 * under names of its own, that refusals come back as the right exception, and
 * that the emitted graph stays inside the operator allowlist.
 *
 * Plain asserts and a failure counter, like sym_expr_test.cpp -- this
 * repository vendors no gtest.
 */
#include "graph_grad.h"

#include <onnx/onnx_pb.h>

#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "qat_graph_builder.h"

namespace {

int g_failures = 0;

void Check(bool condition, const std::string& what) {
  if (!condition) {
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    ++g_failures;
  }
}

// `body` must throw `E` with a message containing `fragment`: the type is
// what a caller switches on, the message tells a human which node it was.
template <typename E>
void CheckThrows(const std::function<void()>& body, const std::string& fragment,
                 const std::string& what) {
  try {
    body();
  } catch (const E& error) {
    const std::string message = error.what();
    Check(message.find(fragment) != std::string::npos,
          what + " (message was: " + message + ")");
    return;
  } catch (const std::exception& error) {
    Check(false, what + " -- threw the wrong type: " + error.what());
    return;
  }
  Check(false, what + " -- nothing was thrown");
}

using Shapes = std::map<std::string, std::vector<int64_t>>;
using Seeds = std::map<std::string, std::string>;

onnx::AttributeProto IntAttr(const std::string& name, int64_t value) {
  onnx::AttributeProto attribute;
  attribute.set_name(name);
  attribute.set_type(onnx::AttributeProto::INT);
  attribute.set_i(value);
  return attribute;
}

onnx::AttributeProto IntsAttr(const std::string& name,
                              const std::vector<int64_t>& values) {
  onnx::AttributeProto attribute;
  attribute.set_name(name);
  attribute.set_type(onnx::AttributeProto::INTS);
  for (int64_t value : values) attribute.add_ints(value);
  return attribute;
}

onnx::AttributeProto FloatAttr(const std::string& name, float value) {
  onnx::AttributeProto attribute;
  attribute.set_name(name);
  attribute.set_type(onnx::AttributeProto::FLOAT);
  attribute.set_f(value);
  return attribute;
}

onnx::NodeProto Node(const std::string& op_type,
                     const std::vector<std::string>& inputs,
                     const std::vector<std::string>& outputs,
                     const std::vector<onnx::AttributeProto>& attrs = {}) {
  onnx::NodeProto node;
  node.set_op_type(op_type);
  for (const std::string& input : inputs) node.add_input(input);
  for (const std::string& output : outputs) node.add_output(output);
  for (const onnx::AttributeProto& attr : attrs) *node.add_attribute() = attr;
  return node;
}

std::set<std::string> OpTypeSet(const GraphBuilder& b) {
  std::set<std::string> types;
  for (const onnx::NodeProto& node : b.nodes()) types.insert(node.op_type());
  return types;
}

size_t Count(const GraphBuilder& b, const std::string& op_type) {
  size_t count = 0;
  for (const onnx::NodeProto& node : b.nodes()) {
    count += node.op_type() == op_type;
  }
  return count;
}

void TheSupportedOpsAreWhatTheLibraryHasARuleFor() {
  // Every op the client lists is one the library differentiates; an op it
  // does not list is refused by the library, not by a table here.
  const std::set<std::string>& ops = SupportedOps();
  for (const char* op : {"Add", "Conv", "MatMul", "LayerNormalization",
                         "Softmax", "Split", "Elu", "Flatten", "Where"}) {
    Check(ops.count(op) == 1, std::string(op) + " is supported");
  }
  for (const char* op : {"Sin", "Loop", "If", "LSTM", "Constant"}) {
    Check(ops.count(op) == 0, std::string(op) + " is not listed");
  }
}

void TheBackwardOpsSitInsideEpFriendlyOps() {
  for (const std::string& op : BackwardOps()) {
    Check(EpFriendlyOps().count(op) == 1,
          "backward op " + op + " is one the execution providers run");
  }
  for (const char* op : {"Where", "Expand", "Shape", "Sign", "Loop"}) {
    Check(BackwardOps().count(op) == 0,
          std::string(op) + " is not a backward op");
  }
}

void TheEmittedBackwardStaysInsideTheOperatorAllowlist() {
  struct Case {
    const char* name;
    std::vector<onnx::NodeProto> nodes;
    Shapes shapes;
    std::vector<std::string> targets;
  };
  const std::vector<Case> cases = {
      {"elementwise with a broadcast",
       {Node("Mul", {"X", "S"}, {"M"}), Node("Tanh", {"M"}, {"T"}),
        Node("Sub", {"T", "X"}, {"Y"})},
       {{"X", {2, 3}}, {"S", {3}}, {"M", {2, 3}}, {"T", {2, 3}}, {"Y", {2, 3}}},
       {"X", "S"}},
      {"softmax over a projection",
       {Node("MatMul", {"X", "W"}, {"H"}),
        Node("Softmax", {"H"}, {"P"}, {IntAttr("axis", -1)}),
        Node("ReduceSum", {"P", "axes"}, {"Y"}, {IntAttr("keepdims", 0)})},
       {{"X", {2, 3}}, {"W", {3, 4}}, {"H", {2, 4}}, {"P", {2, 4}}, {"Y", {2}}},
       {"X", "W"}},
      {"a convolution and a pool",
       {Node(
            "Conv", {"X", "K"}, {"C"},
            {IntsAttr("kernel_shape", {3, 3}), IntsAttr("pads", {1, 1, 1, 1})}),
        Node("MaxPool", {"C"}, {"Y"},
             {IntsAttr("kernel_shape", {2, 2}), IntsAttr("strides", {2, 2})})},
       {{"X", {1, 2, 4, 4}},
        {"K", {3, 2, 3, 3}},
        {"C", {1, 3, 4, 4}},
        {"Y", {1, 3, 2, 2}}},
       {"X", "K"}},
      {"a layer normalization",
       {Node("LayerNormalization", {"X", "G", "B"}, {"Y"},
             {IntAttr("axis", -1), FloatAttr("epsilon", 1e-5f)})},
       {{"X", {2, 4}}, {"G", {4}}, {"B", {4}}, {"Y", {2, 4}}},
       {"X", "G", "B"}},
      {"leaky relu and gemm",
       {Node("Gemm", {"X", "W", "C"}, {"G"}, {FloatAttr("alpha", 0.5f)}),
        Node("LeakyRelu", {"G"}, {"Y"}, {FloatAttr("alpha", 0.2f)})},
       {{"X", {3, 4}}, {"W", {4, 2}}, {"C", {2}}, {"G", {3, 2}}, {"Y", {3, 2}}},
       {"X", "W", "C"}},
  };
  for (const Case& c : cases) {
    GraphBuilder b("bw_");
    const std::string axes = b.ConstInt64({1}, "axes");
    std::vector<onnx::NodeProto> nodes = c.nodes;
    for (onnx::NodeProto& node : nodes) {
      for (std::string& input : *node.mutable_input()) {
        if (input == "axes") input = axes;
      }
    }
    const size_t before = b.nodes().size();
    std::map<std::string, std::string> grads;
    try {
      grads = BuildBackward(b, nodes, c.shapes, {{"Y", "dY"}}, c.targets);
    } catch (const std::exception& error) {
      Check(false, std::string(c.name) + " threw: " + error.what());
      continue;
    }
    Check(b.nodes().size() > before, std::string(c.name) + " emits nodes");
    for (const std::string& op : OpTypeSet(b)) {
      Check(BackwardOps().count(op) == 1,
            std::string(c.name) + " emitted " + op + ", outside the allowlist");
    }
    Check(grads.size() == c.targets.size(),
          std::string(c.name) + ": one gradient per target, nothing else");
    for (const std::string& target : c.targets) {
      Check(grads.count(target) == 1 && !grads[target].empty(),
            std::string(c.name) + ": a gradient for " + target);
    }
    for (const onnx::NodeProto& node : b.nodes()) {
      Check(node.output(0).rfind("bw_proved_", 0) == 0,
            std::string(c.name) + ": " + node.output(0) +
                " is under the builder's prefix");
    }
  }
}

void AnOpWithNoRuleIsRefusedByName() {
  GraphBuilder b;
  CheckThrows<UnsupportedOpError>(
      [&] {
        BuildBackward(b, {Node("Sin", {"X"}, {"Y"})}, {{"X", {2}}, {"Y", {2}}},
                      {{"Y", "dY"}}, {"X"});
      },
      "Sin", "an op without a rule is refused by name");
  Check(b.nodes().empty() && b.initializer().empty() && b.counter() == 0,
        "a refusal leaves the builder untouched");
}

void AnUnsupportedOpIsRefusedEvenWhenNoGradientReachesIt() {
  // The slice is what the caller declared differentiable; a node in it with
  // no rule is a mistake in that declaration wherever the node sits.
  GraphBuilder b;
  CheckThrows<UnsupportedOpError>(
      [&] {
        BuildBackward(
            b, {Node("Sin", {"X"}, {"Side"}), Node("Neg", {"X"}, {"Y"})},
            {{"X", {2}}, {"Side", {2}}, {"Y", {2}}}, {{"Y", "dY"}}, {"X"});
      },
      "Sin", "an unsupported op off the gradient's path is refused too");
}

void ShapesThatDoNotFitAreRefused() {
  GraphBuilder b;
  CheckThrows<UnsupportedOpError>(
      [&] {
        BuildBackward(b, {Node("Add", {"X", "W"}, {"Y"})},
                      {{"X", {2, 3}}, {"W", {4}}, {"Y", {2, 3}}}, {{"Y", "dY"}},
                      {"X"});
      },
      "broadcast", "operands that do not broadcast are refused");
}

void ABroadcastGradientIsSummedBackToTheOperandShape() {
  GraphBuilder b;
  const auto grads =
      BuildBackward(b, {Node("Add", {"X", "Bias"}, {"Y"})},
                    {{"X", {2, 3}}, {"Bias", {3}}, {"Y", {2, 3}}},
                    {{"Y", "dY"}}, {"X", "Bias"});
  Check(grads.at("X") == "dY", "the full-shape operand takes the seed as is");
  Check(Count(b, "ReduceSum") == 1,
        "the broadcast operand's gradient is summed over the added axis");
}

void ATensorReadTwiceAccumulatesItsContributions() {
  GraphBuilder b;
  const auto grads = BuildBackward(
      b, {Node("Neg", {"X"}, {"A"}), Node("Mul", {"X", "A"}, {"Y"})},
      {{"X", {2}}, {"A", {2}}, {"Y", {2}}}, {{"Y", "dY"}}, {"X"});
  Check(Count(b, "Add") >= 1 && !grads.at("X").empty(),
        "two readers of X leave an Add of their contributions");
}

void AnIdentityAliasesTheSeedInsteadOfEmittingANode() {
  GraphBuilder b;
  const auto grads =
      BuildBackward(b, {Node("Identity", {"X"}, {"Y"})},
                    {{"X", {2}}, {"Y", {2}}}, {{"Y", "dY"}}, {"X"});
  Check(grads.at("X") == "dY" && b.nodes().empty(),
        "the gradient through an Identity is the seed itself");
}

void ATargetNoGradientReachesIsReportedRatherThanSilentlyMissing() {
  GraphBuilder b;
  CheckThrows<std::invalid_argument>(
      [&] {
        BuildBackward(b, {Node("Neg", {"X"}, {"Y"})},
                      {{"X", {2}}, {"Y", {2}}, {"Z", {2}}}, {{"Y", "dY"}},
                      {"Z"});
      },
      "'Z' is not reachable", "an unreachable target is reported");
  Check(b.nodes().empty() && b.counter() == 0,
        "and nothing of the attempt stays in the builder");
}

void ATargetInsideTheSliceAndSeveralSeeds() {
  // H is computed by the slice and asked for; two outputs carry a seed.
  GraphBuilder b("s_");
  const auto grads =
      BuildBackward(b,
                    {Node("MatMul", {"X", "W"}, {"H"}),
                     Node("Relu", {"H"}, {"Y"}), Node("Neg", {"H"}, {"Z"})},
                    {{"X", {2, 3}},
                     {"W", {3, 4}},
                     {"H", {2, 4}},
                     {"Y", {2, 4}},
                     {"Z", {2, 4}}},
                    {{"Y", "dY"}, {"Z", "dZ"}}, {"W", "H"});
  Check(grads.count("W") == 1 && grads.count("H") == 1 && grads.size() == 2,
        "gradients for an input and for a tensor the slice computes");
  // Two seeds, each with one run for W and one for H: four runs, and their
  // results added up per target.
  Check(b.counter() >= 4, "each run takes a number of the builder's counter");
  Check(grads.at("W").rfind("s_proved_sum_", 0) == 0 &&
            grads.at("H").rfind("s_proved_sum_", 0) == 0,
        "the contributions of the seeds are added");
}

void AConstantNodeIsReadLikeAnInitializer() {
  onnx::NodeProto constant = Node("Constant", {}, {"shape"});
  onnx::AttributeProto* value = constant.add_attribute();
  value->set_name("value");
  value->set_type(onnx::AttributeProto::TENSOR);
  value->mutable_t()->set_data_type(onnx::TensorProto::INT64);
  value->mutable_t()->add_dims(2);
  value->mutable_t()->add_int64_data(3);
  value->mutable_t()->add_int64_data(-1);
  GraphBuilder b;
  const auto grads =
      BuildBackward(b, {constant, Node("Reshape", {"X", "shape"}, {"Y"})},
                    {{"X", {2, 6}}, {"Y", {3, 4}}}, {{"Y", "dY"}}, {"X"});
  Check(Count(b, "Reshape") == 1 && !grads.at("X").empty(),
        "a Reshape whose shape is a Constant node of the slice is read");

  GraphBuilder c;
  CheckThrows<UnsupportedOpError>(
      [&] {
        BuildBackward(c, {Node("Reshape", {"X", "unknown"}, {"Y"})},
                      {{"X", {2, 6}}, {"unknown", {2}}, {"Y", {3, 4}}},
                      {{"Y", "dY"}}, {"X"});
      },
      "", "a Reshape whose shape is not a constant is refused");
}

void AnAttributeReachesTheLibrary() {
  // The same node with two values of an attribute gives two backwards.
  const auto run = [](int64_t axis) {
    GraphBuilder b;
    BuildBackward(b, {Node("Softmax", {"X"}, {"Y"}, {IntAttr("axis", axis)})},
                  {{"X", {2, 3}}, {"Y", {2, 3}}}, {{"Y", "dY"}}, {"X"});
    std::string text;
    for (const onnx::NodeProto& node : b.nodes()) {
      text += node.SerializeAsString();
    }
    for (const onnx::TensorProto& tensor : b.initializer()) {
      text += tensor.SerializeAsString();
    }
    return text;
  };
  Check(run(0) != run(1), "Softmax's axis changes its backward");
  Check(run(1) == run(-1), "a negative axis counts from the end");
}

void TheFloatTypeOfTheBuilderReachesEveryConstantAndMask() {
  GraphBuilder b;
  b.SetFloatType(onnx::TensorProto::DOUBLE);
  BuildBackward(b,
                {Node("LeakyRelu", {"X"}, {"A"}, {FloatAttr("alpha", 0.25f)}),
                 Node("ReduceMean", {"A"}, {"Y"},
                      {IntsAttr("axes", {1}), IntAttr("keepdims", 0)})},
                {{"X", {2, 3}}, {"A", {2, 3}}, {"Y", {2}}}, {{"Y", "dY"}},
                {"X"});
  bool floats = false;
  for (const onnx::TensorProto& tensor : b.initializer()) {
    Check(tensor.data_type() == onnx::TensorProto::DOUBLE ||
              tensor.data_type() == onnx::TensorProto::INT64,
          "a float64 builder gets float64 constants: " + tensor.name());
    floats = floats || tensor.data_type() == onnx::TensorProto::DOUBLE;
  }
  Check(floats, "the backward has float constants at all");
  for (const onnx::NodeProto& node : b.nodes()) {
    if (node.op_type() != "Cast") continue;
    Check(node.attribute(0).i() == onnx::TensorProto::DOUBLE,
          "a mask is cast to the builder's float type");
  }
}

void SymbolicSizesAndWhatIsAssumedAboutThem() {
  const std::vector<onnx::NodeProto> nodes = {
      Node("Add", {"X", "B"}, {"S"}), Node("MatMul", {"S", "W"}, {"Y"})};
  // X is [N, 3]; B has a first size without a name; W is [K, 2].
  const std::map<std::string, GradShape> shapes = {
      {"X", {{-1, "N"}, {3, ""}}},
      {"B", {{-1, ""}, {3, ""}}},
      {"W", {{-1, "K"}, {2, ""}}},
  };
  GraphBuilder strict;
  CheckThrows<UnsupportedOpError>(
      [&] {
        BuildBackwardSymbolic(strict, nodes, shapes, {{"Y", "dY"}},
                              {"X", "B", "W"});
      },
      "do not broadcast", "sizes not known to agree are refused");
  Check(strict.nodes().empty() && strict.counter() == 0,
        "and the builder is untouched");

  GraphBuilder b;
  SizeAssumptions assumed;
  const auto grads = BuildBackwardSymbolic(b, nodes, shapes, {{"Y", "dY"}},
                                           {"X", "B", "W"}, &assumed);
  Check(grads.size() == 3, "with assumptions allowed, three gradients");
  const SizeAssumptions want = {{"N", "B[0]"}, {"3", "K"}};
  Check(assumed == want,
        "what was assumed: N = B[0] (the size without a name, by its place) "
        "and K = 3");

  // The same sizes given the same name need no assumption, and give the same
  // nodes.
  GraphBuilder named;
  SizeAssumptions none;
  BuildBackwardSymbolic(named, nodes,
                        {{"X", {{-1, "N"}, {3, ""}}},
                         {"B", {{-1, "N"}, {3, ""}}},
                         {"W", {{3, ""}, {2, ""}}}},
                        {{"Y", "dY"}}, {"X", "B", "W"}, &none);
  Check(none.empty(), "nothing is assumed when the names already agree");
  Check(named.nodes().size() == b.nodes().size(),
        "and the backward is the one the assumptions gave");
}

void ANameTheTextFormatCannotCarryIsRefused() {
  GraphBuilder b;
  CheckThrows<UnsupportedOpError>(
      [&] {
        BuildBackward(b, {Node("Neg", {"a b"}, {"Y"})},
                      {{"a b", {2}}, {"Y", {2}}}, {{"Y", "dY"}}, {"a b"});
      },
      "cannot be passed", "a tensor name with a space is refused");
}

}  // namespace

int main() {
  TheSupportedOpsAreWhatTheLibraryHasARuleFor();
  TheBackwardOpsSitInsideEpFriendlyOps();
  TheEmittedBackwardStaysInsideTheOperatorAllowlist();
  AnOpWithNoRuleIsRefusedByName();
  AnUnsupportedOpIsRefusedEvenWhenNoGradientReachesIt();
  ShapesThatDoNotFitAreRefused();
  ABroadcastGradientIsSummedBackToTheOperandShape();
  ATensorReadTwiceAccumulatesItsContributions();
  AnIdentityAliasesTheSeedInsteadOfEmittingANode();
  ATargetNoGradientReachesIsReportedRatherThanSilentlyMissing();
  ATargetInsideTheSliceAndSeveralSeeds();
  AConstantNodeIsReadLikeAnInitializer();
  AnAttributeReachesTheLibrary();
  TheFloatTypeOfTheBuilderReachesEveryConstantAndMask();
  SymbolicSizesAndWhatIsAssumedAboutThem();
  ANameTheTextFormatCannotCarryIsRefused();

  if (g_failures != 0) {
    std::fprintf(stderr, "%d check(s) failed\n", g_failures);
    return 1;
  }
  std::fprintf(stderr, "all graph_grad checks passed\n");
  return 0;
}
