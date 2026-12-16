/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Exercises ported_view_lattice.{h,cpp}: the fold_view_chains pass (the ONNX
 * adapter over view_lattice_core), directly and through the pass registry:
 * static folds (parity with the Python prototype's cases) and dynamic-shape
 * folds. Numerical equivalence of the rewrites is checked with onnxruntime in
 * tests/test_ported_view_lattice.py.
 *
 * Plain asserts and a failure counter, like the other *_test.cpp files here --
 * this repository vendors no gtest.
 */
#include "ported_view_lattice.h"

#include <onnx/onnx_pb.h>

#include <cstdio>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "json_lite.h"
#include "onnx/defs/parser.h"
#include "pass_registry.h"

namespace {

namespace vl = onnxsim::view_lattice;

int g_failures = 0;

void Check(bool condition, const std::string& what) {
  if (!condition) {
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    ++g_failures;
  }
}

onnx::ModelProto Parse(const std::string& text) {
  onnx::ModelProto m;
  const auto status = onnx::OnnxParser::Parse(m, text.c_str());
  if (!status.IsOK())
    throw std::runtime_error("parse failed: " + status.ErrorMessage());
  return m;
}

std::vector<std::string> OpTypes(const onnx::ModelProto& m) {
  std::vector<std::string> out;
  for (const auto& n : m.graph().node()) out.push_back(n.op_type());
  return out;
}

std::vector<std::string> Kinds(const vl::FoldedModel& r) {
  std::vector<std::string> out;
  for (const auto& c : r.chains) out.push_back(c.kind);
  return out;
}

using Strs = std::vector<std::string>;

const onnx::TensorProto* FindInit(const onnx::ModelProto& m,
                                  const std::string& name) {
  for (const auto& t : m.graph().initializer())
    if (t.name() == name) return &t;
  return nullptr;
}

std::vector<int64_t> Int64s(const onnx::TensorProto& t) {
  return std::vector<int64_t>(t.int64_data().begin(), t.int64_data().end());
}

void TestStaticRoundTrip() {
  const auto m = Parse(R"(
    <ir_version: 8, opset_import: ["" : 17]>
    g (float[2,3,4,5] x) => (float[2,3,4,5] y)
      <int64[3] s1 = {2,20,3}, int64[4] s2 = {2,4,5,3}> {
      t = Transpose<perm=[0,2,3,1]>(x)
      r = Reshape(t, s1)
      r2 = Reshape(r, s2)
      y = Transpose<perm=[0,3,1,2]>(r2)
    })");
  const auto r = vl::FoldViewChains(m);
  Check(Kinds(r) == Strs{"identity"}, "static: identity");
  Check(OpTypes(r.model) == Strs{"Identity"}, "static: one Identity");
  Check(r.chains.size() == 1 && r.chains[0].replaced, "static: replaced");
  Check(
      FindInit(r.model, "s1") == nullptr && FindInit(r.model, "s2") == nullptr,
      "static: shape initializers dropped");
}

void TestTwoTransposesBecomeOne() {
  const auto m = Parse(R"(
    <ir_version: 8, opset_import: ["" : 17]>
    g (float[2,3,4] x) => (float[4,2,3] y) {
      a = Transpose<perm=[1,0,2]>(x)
      y = Transpose<perm=[2,1,0]>(a)
    })");
  const auto r = vl::FoldViewChains(m);
  Check(Kinds(r) == Strs{"transpose"}, "two transposes: kind");
  Check(OpTypes(r.model) == Strs{"Transpose"}, "two transposes: one op");
  if (r.model.graph().node_size() == 1) {
    const auto& n = r.model.graph().node(0);
    std::vector<int64_t> perm(n.attribute(0).ints().begin(),
                              n.attribute(0).ints().end());
    Check(perm == std::vector<int64_t>({2, 0, 1}), "two transposes: perm");
  }
}

void TestBreaksChain() {
  // An intermediate with two consumers breaks the chain.
  const auto m = Parse(R"(
    <ir_version: 8, opset_import: ["" : 17]>
    g (float[2,3] x) => (float[2,3] y, float[3,2] z) {
      a = Transpose<perm=[1,0]>(x)
      y = Transpose<perm=[1,0]>(a)
      z = Identity(a)
    })");
  const auto r = vl::FoldViewChains(m);
  Check(OpTypes(r.model) == Strs({"Transpose", "Transpose", "Identity"}),
        "shared intermediate: untouched");
  for (const auto& c : r.chains)
    Check(!c.replaced, "shared intermediate: nothing replaced");
}

void TestDynamicRoundTrip() {
  const auto m = Parse(R"(
    <ir_version: 8, opset_import: ["" : 17]>
    g (float[N,3,4,5] x) => (float[N,3,4,5] y)
      <int64[3] s1 = {0,20,3}, int64[4] s2 = {0,4,5,3}> {
      t = Transpose<perm=[0,2,3,1]>(x)
      r = Reshape(t, s1)
      r2 = Reshape(r, s2)
      y = Transpose<perm=[0,3,1,2]>(r2)
    })");
  const auto r = vl::FoldViewChains(m);
  Check(Kinds(r) == Strs{"identity"}, "dynamic N: identity");
  Check(OpTypes(r.model) == Strs{"Identity"}, "dynamic N: one Identity");
}

void TestAttentionHeads() {
  const auto m = Parse(R"(
    <ir_version: 8, opset_import: ["" : 17]>
    g (float[N,S,512] x) => (float[N,S,512] y)
      <int64[4] s1 = {0,0,8,64}, int64[3] s2 = {0,0,512}> {
      a = Reshape(x, s1)
      b = Transpose<perm=[0,2,1,3]>(a)
      c = Transpose<perm=[0,2,1,3]>(b)
      y = Reshape(c, s2)
    })");
  const auto r = vl::FoldViewChains(m);
  Check(Kinds(r) == Strs{"identity"}, "heads: identity");
  Check(OpTypes(r.model) == Strs{"Identity"}, "heads: one Identity");
}

void TestDynamicSkipsCopy() {
  const auto m = Parse(R"(
    <ir_version: 8, opset_import: ["" : 17]>
    g (float[N,3,4] x) => (float[N,12] y) <int64[2] s = {0,12}> {
      t = Transpose<perm=[0,2,1]>(x)
      y = Reshape(t, s)
    })");
  const auto r = vl::FoldViewChains(m);
  Check(Kinds(r) == Strs{"skipped"}, "dynamic copy: skipped");
  Check(OpTypes(r.model) == Strs({"Transpose", "Reshape"}),
        "dynamic copy: untouched");
}

void TestReshapeEmission() {
  // One dynamic dim in the output: -1 in that slot (the last Reshape's own
  // shape has a 0, which is relative to ITS input and so cannot be reused).
  const auto m = Parse(R"(
    <ir_version: 8, opset_import: ["" : 17]>
    g (float[N,3,4] x) => (float[N,12] y) <int64[2] s = {0,12}> {
      t = Transpose<perm=[0,2,1]>(x)
      u = Transpose<perm=[0,2,1]>(t)
      y = Reshape(u, s)
    })");
  const auto r = vl::FoldViewChains(m);
  Check(Kinds(r) == Strs{"reshape"} && OpTypes(r.model) == Strs{"Reshape"},
        "reshape emission: one Reshape");
  if (r.model.graph().node_size() == 1) {
    const auto* s = FindInit(r.model, r.model.graph().node(0).input(1));
    Check(s && Int64s(*s) == std::vector<int64_t>({-1, 12}),
          "reshape emission: [-1, 12]");
  }
  // Two dynamic dims: the ones in the same position as in x become 0.
  const auto m2 = Parse(R"(
    <ir_version: 8, opset_import: ["" : 17]>
    g (float[N,S,6] x) => (float[N,S,2,3] y)
      <int64[4] s0 = {0,0,3,2}, int64[3] s1 = {0,0,6}, int64[4] s2 = {0,0,2,3}> {
      a = Reshape(x, s0)
      b = Reshape(a, s1)
      y = Reshape(b, s2)
    })");
  const auto r2 = vl::FoldViewChains(m2);
  Check(Kinds(r2) == Strs{"reshape"} && OpTypes(r2.model) == Strs{"Reshape"},
        "reshape emission 2: one Reshape");
  if (r2.model.graph().node_size() == 1) {
    const auto* s = FindInit(r2.model, r2.model.graph().node(0).input(1));
    Check(s && Int64s(*s) == std::vector<int64_t>({0, 0, 2, 3}),
          "reshape emission 2: [0, 0, 2, 3]");
  }
  // Several dynamic output dims that do not line up with x's, and a last
  // Reshape whose shape operand has 0s (relative to its own input): nothing to
  // emit, so the chain is left alone and says why.
  const auto m3 = Parse(R"(
    <ir_version: 8, opset_import: ["" : 17]>
    g (float[N,S,M] x) => (float[?,1,?] y) <int64[2] s0 = {-1,0}, int64[3] s1 = {0,1,-1}> {
      a = Reshape(x, s0)
      y = Reshape(a, s1)
    })");
  const auto r3 = vl::FoldViewChains(m3);
  Check(OpTypes(r3.model) == Strs({"Reshape", "Reshape"}),
        "no emission: untouched");
  Check(Kinds(r3) == Strs{"reshape"} && !r3.chains[0].replaced &&
            !r3.chains[0].note.empty(),
        "no emission: reshape kind, not replaced, with a note");
  // A plain static-literal output keeps emitting a literal shape.
  const auto m4 = Parse(R"(
    <ir_version: 8, opset_import: ["" : 17]>
    g (float[2,3,4] x) => (float[6,4] y) <int64[2] s0 = {6,4}, int64[3] s1 = {2,3,4}> {
      a = Reshape(x, s1)
      y = Reshape(a, s0)
    })");
  const auto r4 = vl::FoldViewChains(m4);
  Check(Kinds(r4) == Strs{"reshape"} && OpTypes(r4.model) == Strs{"Reshape"},
        "static reshape chain");
  if (r4.model.graph().node_size() == 1) {
    const auto* s = FindInit(r4.model, r4.model.graph().node(0).input(1));
    Check(s && Int64s(*s) == std::vector<int64_t>({6, 4}),
          "static reshape: literal [6, 4]");
  }
}

void TestDynamicSlice() {
  const auto m = Parse(R"(
    <ir_version: 8, opset_import: ["" : 17]>
    g (float[N,4] x) => (float[N,4] y)
      <int64[1] st = {-1}, int64[1] en = {-9223372036854775808}, int64[1] ax = {0}, int64[1] sp = {-1}> {
      a = Slice(x, st, en, ax, sp)
      y = Slice(a, st, en, ax, sp)
    })");
  const auto r = vl::FoldViewChains(m);
  Check(Kinds(r) == Strs{"identity"} && OpTypes(r.model) == Strs{"Identity"},
        "double reverse of a dynamic axis");
  // A prefix of a dynamic axis cannot be computed exactly.
  const auto m2 = Parse(R"(
    <ir_version: 8, opset_import: ["" : 17]>
    g (float[N,4] x) => (float[2,4] y)
      <int64[1] st = {0}, int64[1] en = {2}, int64[1] ax = {0}> {
      y = Slice(x, st, en, ax)
    })");
  const auto r2 = vl::FoldViewChains(m2);
  Check(Kinds(r2) == Strs{"skipped"},
        "prefix slice of a dynamic axis is skipped");
}

void TestSqueezeWithoutAxesOnDynamicDim() {
  // Squeeze with no axes drops run-time size-1 dims; a symbolic dim might be
  // one.
  const auto m = Parse(R"(
    <ir_version: 8, opset_import: ["" : 17]>
    g (float[N,1,4] x) => (float[M,4] y) {
      s = Squeeze(x)
      y = Transpose<perm=[0,1]>(s)
    })");
  const auto r = vl::FoldViewChains(m);
  Check(OpTypes(r.model) == Strs({"Squeeze", "Identity"}),
        "squeeze w/o axes on a dynamic dim: Squeeze kept");
  Check(r.chains.size() == 1 && r.chains[0].ops == Strs{"Transpose"},
        "squeeze w/o axes: not part of any chain");
}

void TestRegistry() {
  const auto m = Parse(R"(
    <ir_version: 8, opset_import: ["" : 17]>
    g (float[N,3,4,5] x) => (float[N,3,4,5] y)
      <int64[3] s1 = {0,20,3}, int64[4] s2 = {0,4,5,3}> {
      t = Transpose<perm=[0,2,3,1]>(x)
      r = Reshape(t, s1)
      r2 = Reshape(r, s2)
      y = Transpose<perm=[0,3,1,2]>(r2)
    })");
  const auto res = onnxsim::RunPass("fold_view_chains", {m});
  Check(res.model.has_value() && OpTypes(*res.model) == Strs{"Identity"},
        "registry: rewritten model");
  const auto& chains = res.info.AsObject().at("chains").AsArray();
  Check(chains.size() == 1, "registry: one chain reported");
  if (chains.size() == 1) {
    const auto& c = chains[0].AsObject();
    Check(c.at("kind").AsString() == "identity" && c.at("replaced").AsBool(),
          "registry: chain report");
    Check(c.at("ops").AsArray().size() == 4 &&
              c.at("nodes").AsArray().size() == 4,
          "registry: chain ops/nodes");
  }
  // max_elements: a static copying Reshape beyond the cap is skipped.
  const auto big = Parse(R"(
    <ir_version: 8, opset_import: ["" : 17]>
    g (float[2,3] x) => (float[2,3] y) <int64[1] s = {6}, int64[2] s2 = {3,2}> {
      t = Transpose<perm=[1,0]>(x)
      a = Reshape(t, s)
      b = Reshape(a, s2)
      y = Transpose<perm=[1,0]>(b)
    })");
  const auto capped =
      onnxsim::RunPass("fold_view_chains", {big}, R"({"max_elements": 4})");
  Check(capped.info.AsObject()
                .at("chains")
                .AsArray()[0]
                .AsObject()
                .at("kind")
                .AsString() == "skipped",
        "registry: max_elements caps the copy fallback");
  const auto uncapped = onnxsim::RunPass("fold_view_chains", {big});
  Check(uncapped.info.AsObject()
                .at("chains")
                .AsArray()[0]
                .AsObject()
                .at("kind")
                .AsString() == "identity",
        "registry: default cap evaluates the copy fallback");
  bool threw = false;
  try {
    onnxsim::RunPass("fold_view_chains", {m}, R"({"bogus": 1})");
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  Check(threw, "registry: unknown option rejected");
}

}  // namespace

int main() {
  onnxsim::ListPassNames();  // built-ins first
  if (onnxsim::FindPass("fold_view_chains") == nullptr)
    onnxsim::RegisterViewLatticePasses();
  Check(onnxsim::FindPass("fold_view_chains") != nullptr,
        "registered: fold_view_chains");
  const std::vector<std::pair<const char*, std::function<void()>>> tests = {
      {"StaticRoundTrip", TestStaticRoundTrip},
      {"TwoTransposesBecomeOne", TestTwoTransposesBecomeOne},
      {"BreaksChain", TestBreaksChain},
      {"DynamicRoundTrip", TestDynamicRoundTrip},
      {"AttentionHeads", TestAttentionHeads},
      {"DynamicSkipsCopy", TestDynamicSkipsCopy},
      {"ReshapeEmission", TestReshapeEmission},
      {"DynamicSlice", TestDynamicSlice},
      {"SqueezeWithoutAxesOnDynamicDim", TestSqueezeWithoutAxesOnDynamicDim},
      {"Registry", TestRegistry},
  };
  for (const auto& [name, fn] : tests) {
    try {
      fn();
    } catch (const std::exception& e) {
      std::fprintf(stderr, "FAIL: %s threw: %s\n", name, e.what());
      ++g_failures;
    }
  }
  if (g_failures) {
    std::fprintf(stderr, "%d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("ported_view_lattice_test: all passed\n");
  return 0;
}
