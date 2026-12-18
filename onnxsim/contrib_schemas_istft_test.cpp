/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Exercises the ai.onnxsim::ISTFT extension op registered by
 * contrib_schemas.cpp through the real ONNX C++ schema API: registration (in
 * its own domain, never com.microsoft), the context-dependent function body
 * (with and without the optional `window` input), and shape inference.
 *
 * The body's *numerics* are checked against torch.istft through onnxruntime
 * by tests/test_istft_op.py, which extracts the very same raw strings from
 * contrib_schemas.cpp; this test covers what only the C++ side can: that the
 * schema registers and that FunctionBuilder accepts and assembles the text.
 */
#include <onnx/defs/function.h>
#include <onnx/defs/schema.h>
#include <onnx/shape_inference/implementation.h>

#include <cstdio>
#include <string>

#include "contrib_schemas.h"

using onnx::AttributeProto;
using onnx::FunctionBodyBuildContextImpl;
using onnx::FunctionProto;
using onnx::ModelProto;
using onnx::NodeProto;
using onnx::OpSchema;
using onnx::OpSchemaRegistry;
using onnx::TensorProto;
using onnx::TypeProto;

namespace {

int g_failures = 0;

void Check(bool cond, const std::string& what) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    ++g_failures;
  }
}

NodeProto MakeISTFTNode(bool with_window, int64_t n_fft, int64_t hop,
                        int64_t center) {
  NodeProto node;
  node.set_op_type("ISTFT");
  node.set_domain("ai.onnxsim");
  node.add_input("spec");
  if (with_window) {
    node.add_input("window");
  }
  node.add_output("output");
  auto add_int_attr = [&](const char* name, int64_t value) {
    auto* attr = node.add_attribute();
    attr->set_name(name);
    attr->set_type(AttributeProto::INT);
    attr->set_i(value);
  };
  add_int_attr("n_fft", n_fft);
  add_int_attr("hop_length", hop);
  add_int_attr("normalized", 0);
  add_int_attr("center", center);
  return node;
}

TypeProto FloatType(const std::vector<int64_t>& dims) {
  TypeProto t;
  auto* tensor = t.mutable_tensor_type();
  tensor->set_elem_type(TensorProto::FLOAT);
  auto* shape = tensor->mutable_shape();
  for (int64_t d : dims) {
    shape->add_dim()->set_dim_value(d);
  }
  return t;
}

bool HasOp(const FunctionProto& fn, const std::string& op_type) {
  for (const auto& n : fn.node()) {
    if (n.op_type() == op_type) return true;
  }
  return false;
}

void TestRegistered() {
  onnxsim::RegisterContribOpSchemas();
  const OpSchema* schema = OpSchemaRegistry::Schema("ISTFT", 1, "ai.onnxsim");
  Check(schema != nullptr, "ISTFT should be registered in ai.onnxsim");
  Check(schema != nullptr && schema->HasContextDependentFunction(),
        "ISTFT should have a context-dependent function body");
  Check(OpSchemaRegistry::Schema("ISTFT", 1, "com.microsoft") == nullptr,
        "ISTFT must not be registered in ONNX Runtime's com.microsoft domain");
}

void TestBodyBuilds(bool with_window) {
  const OpSchema* schema = OpSchemaRegistry::Schema("ISTFT", 1, "ai.onnxsim");
  if (schema == nullptr) return;
  NodeProto node = MakeISTFTNode(with_window, 64, 16, 1);
  std::vector<TypeProto> input_types = {FloatType({2, 33, 9, 2})};
  if (with_window) {
    input_types.push_back(FloatType({64}));
  }
  FunctionBodyBuildContextImpl ctx(node, input_types);
  FunctionProto fn;
  const bool built = schema->BuildContextDependentFunction(ctx, fn);
  const std::string tag = with_window ? " (with window)" : " (no window)";
  Check(built, "body should build" + tag);
  if (!built) return;
  Check(fn.node_size() > 0, "body should not be empty" + tag);
  Check(fn.node(fn.node_size() - 1).output(0) == "output",
        "last body node must produce `output`" + tag);
  Check(HasOp(fn, "ScatterElements"), "overlap-add via ScatterElements" + tag);
  Check(HasOp(fn, "ConstantOfShape") == !with_window,
        "rectangular window is synthesised only when no window input" + tag);
  // BuildFunction always lists the schema's declared formal inputs; the
  // optional `window` is simply left unreferenced when the call site omits it.
  Check(fn.input_size() == 2, "formal inputs follow the schema" + tag);
  bool window_used = false;
  for (const auto& n : fn.node()) {
    for (const auto& in : n.input()) {
      if (in == "window") window_used = true;
    }
  }
  Check(window_used == with_window,
        "`window` is referenced only when the call site provides it" + tag);
}

void TestShapeInference() {
  onnxsim::RegisterContribOpSchemas();
  for (int center = 0; center <= 1; ++center) {
    ModelProto model;
    model.set_ir_version(9);
    auto* default_opset = model.add_opset_import();
    default_opset->set_domain("");
    default_opset->set_version(18);
    auto* ext_opset = model.add_opset_import();
    ext_opset->set_domain("ai.onnxsim");
    ext_opset->set_version(1);
    auto* graph = model.mutable_graph();
    graph->set_name("g");
    auto* in = graph->add_input();
    in->set_name("spec");
    *in->mutable_type() = FloatType({2, 33, 9, 2});
    *graph->add_node() = MakeISTFTNode(false, 64, 16, center);
    graph->add_output()->set_name("output");
    onnx::shape_inference::InferShapes(model);
    const auto& out = graph->output(0);
    const bool ok = out.type().has_tensor_type() &&
                    out.type().tensor_type().has_shape() &&
                    out.type().tensor_type().shape().dim_size() == 2;
    Check(ok || graph->value_info_size() > 0,
          "output shape should be inferred");
    // L = n_fft + hop*(T-1) - 2*(center ? n_fft/2 : 0)
    const int64_t want = 64 + 16 * 8 - (center ? 64 : 0);
    const onnx::TypeProto* t = nullptr;
    if (out.type().has_tensor_type()) t = &out.type();
    for (const auto& vi : graph->value_info()) {
      if (vi.name() == "output") t = &vi.type();
    }
    Check(t != nullptr && t->tensor_type().shape().dim_size() == 2 &&
              t->tensor_type().shape().dim(0).dim_value() == 2 &&
              t->tensor_type().shape().dim(1).dim_value() == want,
          "output shape should be [2, " + std::to_string(want) +
              "] for center=" + std::to_string(center));
  }
}

}  // namespace

int main() {
  TestRegistered();
  TestBodyBuilds(false);
  TestBodyBuilds(true);
  TestShapeInference();
  if (g_failures != 0) {
    std::fprintf(stderr, "%d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("contrib_schemas_istft_test: OK\n");
  return 0;
}
