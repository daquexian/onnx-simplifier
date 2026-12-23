// SPDX-License-Identifier: Apache-2.0
//
// See ported_graph_grad.h. No gradient rule lives here: the passes hand the
// slice to BuildBackward (graph_grad.h), which is a client of the proved
// autograd.

#include "ported_graph_grad.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "graph_grad_model.h"
#include "pass_registry.h"
#include "qat_graph_builder.h"

namespace onnxsim {

namespace {

using Shape = std::vector<int64_t>;
using OptStr = std::optional<std::string>;

// ---------------------------------------------------------------------------
// Small helpers

const onnx::AttributeProto* FindAttr(const onnx::NodeProto& node,
                                     const std::string& name) {
  for (const onnx::AttributeProto& a : node.attribute()) {
    if (a.name() == name) return &a;
  }
  return nullptr;
}

onnx::AttributeProto IntAttr(const std::string& name, int64_t value) {
  onnx::AttributeProto a;
  a.set_name(name);
  a.set_type(onnx::AttributeProto::INT);
  a.set_i(value);
  return a;
}

std::string Quoted(const std::string& s) { return "'" + s + "'"; }

// A shape as Python prints a tuple: "(2, 3)", "(3,)", "()".
std::string TupleStr(const Shape& shape, size_t begin = 0) {
  std::string out = "(";
  for (size_t i = begin; i < shape.size(); ++i) {
    if (i != begin) out += ", ";
    out += std::to_string(shape[i]);
  }
  if (shape.size() - begin == 1) out += ",";
  return out + ")";
}

std::string Where(const onnx::NodeProto& node) {
  return "(node " + Quoted(node.output_size() > 0 ? node.output(0) : "") + ")";
}

// onnx.helper.make_node(..., domain="") marks the (proto2) domain field as
// present; GraphBuilder::OpInto leaves it unset. Same graph, different
// bytes -- so every node a delta carries gets the explicit empty domain.
void NormalizeDomains(onnx::GraphProto* graph) {
  for (onnx::NodeProto& node : *graph->mutable_node()) {
    if (!node.has_domain()) node.set_domain("");
  }
}

// The delta model: `nodes` and `initializers` from the given offsets on, the
// builder's functions, opset 17 / IR 8 like a step graph.
onnx::ModelProto DeltaModel(const GraphBuilder& b, size_t node_begin,
                            size_t init_begin) {
  onnx::ModelProto model;
  model.set_ir_version(kStepGraphIrVersion);
  onnx::OperatorSetIdProto* opset = model.add_opset_import();
  opset->set_domain("");
  opset->set_version(kStepGraphOpset);
  std::set<std::string> domains;
  for (const onnx::FunctionProto& fn : b.functions()) {
    *model.add_functions() = fn;
    domains.insert(fn.domain());
  }
  for (const std::string& d : domains) {
    onnx::OperatorSetIdProto* fn_opset = model.add_opset_import();
    fn_opset->set_domain(d);
    fn_opset->set_version(1);
  }
  onnx::GraphProto* graph = model.mutable_graph();
  graph->set_name("graph_grad_fragment");
  for (size_t i = node_begin; i < b.nodes().size(); ++i) {
    *graph->add_node() = b.nodes()[i];
  }
  for (size_t i = init_begin; i < b.initializer().size(); ++i) {
    *graph->add_initializer() = b.initializer()[i];
  }
  NormalizeDomains(graph);
  return model;
}

// Shapes from a model's value_info/input/output, first declaration winning.
std::map<std::string, GradShape> ShapesOf(const onnx::GraphProto& graph) {
  std::map<std::string, GradShape> shapes;
  const auto take = [&](const onnx::ValueInfoProto& vi) {
    if (!vi.type().has_tensor_type() || !vi.type().tensor_type().has_shape()) {
      return;
    }
    if (shapes.count(vi.name()) != 0) return;
    // A dim_param is a size only known when the graph runs; a dimension with
    // neither a value nor a name is one too, and a size of its own.
    GradShape dims;
    for (const auto& d : vi.type().tensor_type().shape().dim()) {
      if (d.has_dim_value()) {
        dims.push_back({d.dim_value(), ""});
      } else {
        dims.push_back({-1, d.has_dim_param() ? d.dim_param() : ""});
      }
    }
    shapes.emplace(vi.name(), std::move(dims));
  };
  for (const auto& vi : graph.value_info()) take(vi);
  for (const auto& vi : graph.input()) take(vi);
  for (const auto& vi : graph.output()) take(vi);
  return shapes;
}

// The marker a binding uses to re-raise graph_grad's own refusal type
// (Python: graph_grad.UnsupportedOpError, a ValueError subclass).
constexpr const char* kUnsupportedMarker = "UnsupportedOpError: ";

json::Value StringArray(const std::vector<std::string>& items) {
  std::vector<json::Value> out;
  for (const std::string& s : items) out.push_back(json::Value::String(s));
  return json::Value::Array(std::move(out));
}

void ResumeBuilder(GraphBuilder& b, const PassArgs& a) {
  b.ResumeNumbering(a.GetInt("counter"));
  const std::vector<double> values = a.GetFloatList("shared_const_values");
  const std::vector<std::string> names = a.GetStringList("shared_const_names");
  if (values.size() != names.size()) {
    throw std::invalid_argument(
        "shared_const_values and shared_const_names differ in length");
  }
  for (size_t i = 0; i < values.size(); ++i) {
    b.InternSharedConst(static_cast<float>(values[i]), names[i]);
  }
}

// The shared constants interned since `before`, as [[name, value], ...].
json::Value NewSharedConsts(const GraphBuilder& b,
                            const std::set<std::string>& before) {
  std::vector<std::pair<std::string, uint32_t>> fresh;
  for (const auto& entry : b.shared_consts()) {
    if (before.count(entry.second) == 0) {
      fresh.emplace_back(entry.second, entry.first);
    }
  }
  std::sort(fresh.begin(), fresh.end());
  std::vector<json::Value> out;
  for (const auto& entry : fresh) {
    float value = 0.0f;
    std::memcpy(&value, &entry.second, sizeof(value));
    out.push_back(
        json::Value::Array({json::Value::String(entry.first),
                            json::Value::Double(static_cast<double>(value))}));
  }
  return json::Value::Array(std::move(out));
}

std::set<std::string> SharedNames(const GraphBuilder& b) {
  std::set<std::string> names;
  for (const auto& entry : b.shared_consts()) names.insert(entry.second);
  return names;
}

std::vector<PassOptionSpec> BuilderOptions() {
  return {
      OptString("prefix", "", "the builder's name prefix"),
      OptInt("counter", 0, "the builder's name counter before this call"),
      Opt("shared_const_values", PassOptionType::kFloatList, "[]",
          "values of the builder's interned scalar constants"),
      Opt("shared_const_names", PassOptionType::kStringList, "[]",
          "names of the builder's interned scalar constants, same order"),
  };
}

// The value info a step-graph input/output is declared with in `body`.
const onnx::ValueInfoProto* Declared(const onnx::GraphProto& graph,
                                     const std::string& name) {
  for (const auto& vi : graph.input()) {
    if (vi.name() == name) return &vi;
  }
  return nullptr;
}

}  // namespace

std::vector<std::string> DefaultBackwardOpTypes() {
  return std::vector<std::string>(SupportedOps().begin(), SupportedOps().end());
}

BackwardFragment GraphGradBackward(
    const onnx::ModelProto& slice,
    const std::vector<std::pair<std::string, std::string>>& grad_outputs,
    const std::vector<std::string>& targets, const std::string& prefix,
    int64_t counter, bool unify) {
  GraphBuilder b(prefix);
  b.ResumeNumbering(counter);
  for (const onnx::TensorProto& t : slice.graph().initializer()) {
    b.initializer().push_back(t);
  }
  const size_t init_begin = b.initializer().size();
  const std::vector<onnx::NodeProto> nodes(slice.graph().node().begin(),
                                           slice.graph().node().end());
  const std::map<std::string, GradShape> shapes = ShapesOf(slice.graph());
  std::map<std::string, std::string> seeds;
  for (const auto& entry : grad_outputs) seeds.insert(entry);

  BackwardFragment out;
  const std::map<std::string, std::string> grads = BuildBackwardSymbolic(
      b, nodes, shapes, seeds, targets, unify ? &out.assumptions : nullptr);
  out.delta = DeltaModel(b, 0, init_begin);
  for (const std::string& t : targets) {
    out.gradients.emplace_back(t, grads.at(t));
  }
  out.counter = b.counter();
  return out;
}

void RegisterGraphGradPasses() {
  {
    PassInfo p;
    p.name = "graph_grad_build_backward";
    p.category = "training";
    p.description =
        "Reverse-mode AD over a slice of an ONNX graph, the gradient emitted "
        "as ordinary ONNX nodes from a WebGPU/WebNN/NPU-friendly op set. The "
        "input model's nodes are the forward slice (topologically ordered), "
        "its initializers the constants a rule may read (shape/axes/pads "
        "operands), its value_info/input/output entries the static shape of "
        "every tensor the slice touches. Returns only the new nodes, "
        "initializers and model-local functions, named "
        "<prefix><hint>_<n> from `counter` on, so they append to a "
        "qat_graph.GraphBuilder in place. info: {gradients: [[target, "
        "tensor], ...], counter}. Refusals carry the prefix "
        "'UnsupportedOpError: '. Port of onnxsim/graph_grad.py "
        "build_backward with its default rule table (graph_grad.cpp plus "
        "the Python-only and multi-output rules in ported_graph_grad.cpp).";
    p.model_inputs = {"slice"};
    p.options = {
        Opt("grad_outputs", PassOptionType::kStringPairList, "",
            "[[forward tensor, tensor holding dL/d(it)], ...]: the seeds"),
        Opt("targets", PassOptionType::kStringList, "",
            "tensors to return gradients for"),
        OptString("prefix", "", "the builder's name prefix"),
        OptInt("counter", 0, "the builder's name counter before this call"),
        OptBool("unify", false,
                "take sizes that must agree and are not known to (two "
                "dim_params, a dim_param and a number) as equal, and report "
                "them in info[\"assumptions\"]"),
    };
    p.run = [](const PassArgs& a) {
      BackwardFragment f;
      try {
        f = GraphGradBackward(a.model(0), a.GetStringPairList("grad_outputs"),
                              a.GetStringList("targets"), a.GetString("prefix"),
                              a.GetInt("counter"), a.GetBool("unify"));
      } catch (const UnsupportedOpError& e) {
        throw std::invalid_argument(std::string(kUnsupportedMarker) + e.what());
      }
      PassResult r;
      r.model = std::move(f.delta);
      std::vector<json::Value> pairs;
      for (const auto& g : f.gradients) {
        pairs.push_back(json::Value::Array(
            {json::Value::String(g.first), json::Value::String(g.second)}));
      }
      r.info.MutableObject()["gradients"] =
          json::Value::Array(std::move(pairs));
      r.info.MutableObject()["counter"] = json::Value::Int(f.counter);
      std::vector<json::Value> assumed;
      for (const auto& pair : f.assumptions) {
        assumed.push_back(
            json::Value::Array({json::Value::String(pair.first),
                                json::Value::String(pair.second)}));
      }
      r.info.MutableObject()["assumptions"] =
          json::Value::Array(std::move(assumed));
      return r;
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "graph_grad_gradient_model";
    p.category = "training";
    p.description =
        "The gradient of a whole model: the forward nodes a scalar float "
        "`loss` needs, followed by the nodes computing d loss / d wrt[k] "
        "(graph_grad's rules), with one output <prefix>grad_<k> per wrt. "
        "Shapes come from onnx shape inference; a wrt the loss does not "
        "reach gets a zero. Same as the C API's onnxsim_gradient_model "
        "(graph_grad_model.h BuildGradientModel). Refusals carry the prefix "
        "'UnsupportedOpError: '.";
    p.options = {
        Opt("loss", PassOptionType::kString, "", "the scalar loss value"),
        Opt("wrt", PassOptionType::kStringList, "",
            "values to differentiate against"),
        OptString("prefix", "grad_", "prefix of every new tensor name"),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      try {
        r.model =
            BuildGradientModel(a.model(0), a.GetString("loss"),
                               a.GetStringList("wrt"), a.GetString("prefix"));
      } catch (const UnsupportedOpError& e) {
        throw std::invalid_argument(std::string(kUnsupportedMarker) + e.what());
      }
      return r;
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "qat_adam_update";
    p.category = "training";
    p.description =
        "Emits one Adam step (param', m', v') as ONNX nodes, the "
        "bias-correction factors fed as per-step scalars and beta1/beta2/eps "
        "interned as shared constants. Takes no model; returns the new nodes "
        "and initializers of a qat_graph.GraphBuilder resumed at "
        "(prefix, counter, shared constants). info: {outputs: [param', m', "
        "v'], counter, shared_consts: [[name, value], ...] (newly interned)}. "
        "Port of onnxsim/qat_graph.py adam_update.";
    p.model_inputs = {};
    p.options = {
        Opt("param", PassOptionType::kString, "", ""),
        Opt("grad", PassOptionType::kString, "", ""),
        Opt("m", PassOptionType::kString, "", ""),
        Opt("v", PassOptionType::kString, "", ""),
        Opt("lr", PassOptionType::kString, "", ""),
        Opt("m_correction", PassOptionType::kString, "", ""),
        Opt("v_correction", PassOptionType::kString, "", ""),
        OptFloat("eps", static_cast<double>(kAdamEps), "Adam's epsilon"),
    };
    for (PassOptionSpec& o : BuilderOptions()) p.options.push_back(o);
    p.run = [](const PassArgs& a) {
      GraphBuilder b(a.GetString("prefix"));
      ResumeBuilder(b, a);
      const std::set<std::string> before = SharedNames(b);
      const AdamOutputs o = AdamUpdate(
          b, a.GetString("param"), a.GetString("grad"), a.GetString("m"),
          a.GetString("v"), a.GetString("lr"), a.GetString("m_correction"),
          a.GetString("v_correction"), static_cast<float>(a.GetFloat("eps")));
      PassResult r;
      r.model = DeltaModel(b, 0, 0);
      r.info.MutableObject()["outputs"] =
          StringArray({o.param_next, o.m_next, o.v_next});
      r.info.MutableObject()["counter"] = json::Value::Int(b.counter());
      r.info.MutableObject()["shared_consts"] = NewSharedConsts(b, before);
      return r;
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "qat_sgd_momentum_update";
    p.category = "training";
    p.description =
        "Emits one heavy-ball momentum SGD step (param', mom') as ONNX "
        "nodes, `momentum` interned as a shared constant. Takes no model; "
        "returns the new nodes and initializers of a qat_graph.GraphBuilder "
        "resumed at (prefix, counter, shared constants). info: {outputs: "
        "[param', mom'], counter, shared_consts}. Port of "
        "onnxsim/qat_graph.py sgd_momentum_update.";
    p.model_inputs = {};
    p.options = {
        Opt("param", PassOptionType::kString, "", ""),
        Opt("grad", PassOptionType::kString, "", ""),
        Opt("mom", PassOptionType::kString, "", ""),
        Opt("lr", PassOptionType::kString, "", ""),
        OptFloat("momentum", static_cast<double>(kSgdMomentum),
                 "the momentum decay"),
    };
    for (PassOptionSpec& o : BuilderOptions()) p.options.push_back(o);
    p.run = [](const PassArgs& a) {
      GraphBuilder b(a.GetString("prefix"));
      ResumeBuilder(b, a);
      const std::set<std::string> before = SharedNames(b);
      const SgdMomentumOutputs o = SgdMomentumUpdate(
          b, a.GetString("param"), a.GetString("grad"), a.GetString("mom"),
          a.GetString("lr"), static_cast<float>(a.GetFloat("momentum")));
      PassResult r;
      r.model = DeltaModel(b, 0, 0);
      r.info.MutableObject()["outputs"] =
          StringArray({o.param_next, o.mom_next});
      r.info.MutableObject()["counter"] = json::Value::Int(b.counter());
      r.info.MutableObject()["shared_consts"] = NewSharedConsts(b, before);
      return r;
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "qat_make_step_graph";
    p.category = "training";
    p.description =
        "Closes a builder's nodes, initializers and model-local functions "
        "(the input model's graph and functions) into a step graph: inputs "
        "are the constants, state, scalars and per-step inputs in that "
        "order, outputs the next state then the loss; opset 17 / IR 8 plus "
        "one opset per function domain, every function call inlined. The "
        "constants', state's and per-step inputs' types are taken from the "
        "input model's graph inputs of the same name. Port of "
        "onnxsim/qat_graph.py make_step_graph with simplify=False.";
    p.model_inputs = {"body"};
    p.options = {
        Opt("constants", PassOptionType::kStringList, "[]",
            "inputs fixed across steps"),
        Opt("state", PassOptionType::kStringPairList, "[]",
            "[[state input, output carrying its next value], ...]"),
        Opt("scalars", PassOptionType::kStringList, "[]",
            "rank-0 float per-step inputs"),
        Opt("per_step", PassOptionType::kStringList, "[]",
            "other per-step inputs"),
        Opt("loss", PassOptionType::kString, "null", "loss output, if any"),
        Opt("loss_shape", PassOptionType::kIntList, "[]",
            "the loss output's shape, unless the body declares the loss "
            "among its outputs"),
        OptString("graph_name", "onnxsim_step", "graph name"),
    };
    p.run = [](const PassArgs& a) {
      const onnx::ModelProto& body = a.model(0);
      const onnx::GraphProto& g = body.graph();
      const auto declared = [&](const std::string& name) {
        const onnx::ValueInfoProto* vi = Declared(g, name);
        if (vi == nullptr) {
          throw std::invalid_argument("qat_make_step_graph: " + Quoted(name) +
                                      " is not declared as an input of the "
                                      "body model");
        }
        return vi;
      };
      GraphBuilder b;
      for (const auto& n : g.node()) b.nodes().push_back(n);
      for (const auto& t : g.initializer()) b.initializer().push_back(t);
      // Registers each function once, by (domain, name), via a throwaway
      // call whose node is dropped again.
      for (const auto& fn : body.functions()) {
        b.Call(fn, {});
        b.nodes().pop_back();
      }
      StepGraphSpec spec;
      spec.graph_name = a.GetString("graph_name");
      // Placeholders: the declared types (symbolic dims included) are copied
      // over verbatim below.
      for (const std::string& c : a.GetStringList("constants")) {
        declared(c);
        spec.constants.push_back({c, {}, onnx::TensorProto::FLOAT});
      }
      for (const auto& s : a.GetStringPairList("state")) {
        declared(s.first);
        spec.state.push_back({s.first, {}, s.second});
      }
      spec.scalars = a.GetStringList("scalars");
      for (const std::string& ps : a.GetStringList("per_step")) {
        declared(ps);
        spec.per_step.push_back({ps, {}, onnx::TensorProto::FLOAT});
      }
      const std::optional<std::string> loss = a.GetOptionalString("loss");
      if (loss.has_value()) spec.loss_output = *loss;
      StepGraph step = MakeStepGraph(b, spec);
      onnx::GraphProto* out = step.model.mutable_graph();
      // Every input but the scalars takes its declared type; each state
      // output the type of its state input (FLOAT, the state's shape).
      for (onnx::ValueInfoProto& vi : *out->mutable_input()) {
        const onnx::ValueInfoProto* d = Declared(g, vi.name());
        bool scalar = false;
        for (const std::string& s : spec.scalars)
          scalar = scalar || s == vi.name();
        if (d != nullptr && !scalar) *vi.mutable_type() = d->type();
      }
      for (int i = 0; i < out->output_size(); ++i) {
        onnx::ValueInfoProto* vi = out->mutable_output(i);
        if (i < static_cast<int>(spec.state.size())) {
          const onnx::ValueInfoProto* d = declared(spec.state[i].input);
          *vi->mutable_type()->mutable_tensor_type()->mutable_shape() =
              d->type().tensor_type().shape();
        } else {
          // The loss: its declaration among the body's outputs when there is
          // one (symbolic dims and all), `loss_shape` otherwise.
          const onnx::ValueInfoProto* d = nullptr;
          for (const auto& o : g.output()) {
            if (o.name() == vi->name()) d = &o;
          }
          if (d != nullptr) {
            *vi->mutable_type() = d->type();
            continue;
          }
          onnx::TensorShapeProto* shape =
              vi->mutable_type()->mutable_tensor_type()->mutable_shape();
          shape->clear_dim();
          for (int64_t dim : a.GetIntList("loss_shape")) {
            shape->add_dim()->set_dim_value(dim);
          }
        }
      }
      PassResult r;
      r.model = std::move(step.model);
      return r;
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "graph_grad_op_sets";
    p.category = "analysis";
    p.description =
        "The operator sets graph_grad and qat_graph are built around. info: "
        "{backward_ops: graph_grad.BACKWARD_OPS, supported_ops: "
        "graph_grad.SUPPORTED_OPS (the parity-pinned rule table), "
        "default_ops: what build_backward differentiates by default "
        "(graph_grad.supported_ops() without custom registrations), "
        "ep_friendly_ops: qat_graph.EP_FRIENDLY_OPS}, each sorted.";
    p.model_inputs = {};
    p.returns_model = false;
    p.run = [](const PassArgs&) {
      PassResult r;
      const auto sorted = [](const std::set<std::string>& s) {
        return StringArray(std::vector<std::string>(s.begin(), s.end()));
      };
      r.info.MutableObject()["backward_ops"] = sorted(BackwardOps());
      r.info.MutableObject()["supported_ops"] = sorted(SupportedOps());
      r.info.MutableObject()["default_ops"] =
          StringArray(DefaultBackwardOpTypes());
      r.info.MutableObject()["ep_friendly_ops"] = sorted(EpFriendlyOps());
      return r;
    };
    RegisterPass(std::move(p));
  }
}

}  // namespace onnxsim
