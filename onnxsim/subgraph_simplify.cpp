#include "subgraph_simplify.h"

#include <onnx/shape_inference/implementation.h>

#include <exception>
#include <iterator>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace onnxsim {
namespace {

using Names = std::unordered_set<std::string>;
using Renames = std::unordered_map<std::string, std::string>;

template <typename Fn>
void ForEachSubgraph(onnx::NodeProto& node, Fn&& fn) {
  for (auto& attr : *node.mutable_attribute()) {
    if (attr.has_g()) fn(*attr.mutable_g());
    for (auto& g : *attr.mutable_graphs()) fn(g);
  }
}

template <typename Fn>
void ForEachSubgraph(const onnx::NodeProto& node, Fn&& fn) {
  for (const auto& attr : node.attribute()) {
    if (attr.has_g()) fn(attr.g());
    for (const auto& g : attr.graphs()) fn(g);
  }
}

bool HasSubgraph(const onnx::GraphProto& graph) {
  bool found = false;
  for (const auto& node : graph.node()) {
    ForEachSubgraph(node, [&found](const onnx::GraphProto&) { found = true; });
  }
  return found;
}

// Names of the values that ``graph`` or a graph nested in it defines.
void CollectDefined(const onnx::GraphProto& graph, Names& names) {
  for (const auto& vi : graph.input()) names.insert(vi.name());
  for (const auto& t : graph.initializer()) names.insert(t.name());
  for (const auto& t : graph.sparse_initializer()) {
    names.insert(t.values().name());
  }
  for (const auto& node : graph.node()) {
    for (const auto& out : node.output()) names.insert(out);
    ForEachSubgraph(node, [&names](const onnx::GraphProto& g) {
      CollectDefined(g, names);
    });
  }
}

void CollectNodeNames(const onnx::GraphProto& graph, Names& names) {
  for (const auto& node : graph.node()) {
    names.insert(node.name());
    ForEachSubgraph(node, [&names](const onnx::GraphProto& g) {
      CollectNodeNames(g, names);
    });
  }
}

// Names that ``graph`` reads from an enclosing graph, in order of first use.
void CollectCaptured(const onnx::GraphProto& graph, Names scope, Names& seen,
                     std::vector<std::string>& captured) {
  auto use = [&](const std::string& name) {
    if (!name.empty() && !scope.count(name) && seen.insert(name).second) {
      captured.push_back(name);
    }
  };
  for (const auto& vi : graph.input()) scope.insert(vi.name());
  for (const auto& t : graph.initializer()) scope.insert(t.name());
  for (const auto& t : graph.sparse_initializer()) {
    scope.insert(t.values().name());
  }
  for (const auto& node : graph.node()) {
    for (const auto& in : node.input()) use(in);
    ForEachSubgraph(node, [&](const onnx::GraphProto& g) {
      CollectCaptured(g, scope, seen, captured);
    });
    for (const auto& out : node.output()) scope.insert(out);
  }
  for (const auto& vi : graph.output()) use(vi.name());
}

std::vector<std::string> Captured(const onnx::GraphProto& graph) {
  Names seen;
  std::vector<std::string> captured;
  CollectCaptured(graph, {}, seen, captured);
  return captured;
}

std::string FreshName(const std::string& base, Names& used) {
  for (size_t i = 0;; ++i) {
    std::string name = base + "_" + std::to_string(i);
    if (used.insert(name).second) return name;
  }
}

void RenameValues(onnx::GraphProto& graph, const Renames& renames) {
  auto rename = [&renames](std::string* name) {
    const auto it = renames.find(*name);
    if (it != renames.end()) *name = it->second;
  };
  for (auto& vi : *graph.mutable_input()) rename(vi.mutable_name());
  for (auto& vi : *graph.mutable_output()) rename(vi.mutable_name());
  for (auto& vi : *graph.mutable_value_info()) rename(vi.mutable_name());
  for (auto& t : *graph.mutable_initializer()) rename(t.mutable_name());
  for (auto& t : *graph.mutable_sparse_initializer()) {
    rename(t.mutable_values()->mutable_name());
  }
  for (auto& q : *graph.mutable_quantization_annotation()) {
    rename(q.mutable_tensor_name());
    for (auto& p : *q.mutable_quant_parameter_tensor_names()) {
      rename(p.mutable_value());
    }
  }
  for (auto& node : *graph.mutable_node()) {
    for (auto& in : *node.mutable_input()) rename(&in);
    for (auto& out : *node.mutable_output()) rename(&out);
    ForEachSubgraph(
        node, [&renames](onnx::GraphProto& g) { RenameValues(g, renames); });
  }
}

void RenameNodes(onnx::GraphProto& graph, const Names& keep, Names& used) {
  for (auto& node : *graph.mutable_node()) {
    if (!node.name().empty() && !keep.count(node.name()) &&
        !used.insert(node.name()).second) {
      node.set_name(FreshName(node.name(), used));
    }
    ForEachSubgraph(node,
                    [&](onnx::GraphProto& g) { RenameNodes(g, keep, used); });
  }
}

// Moves output ``i`` of ``graph`` to a node of its own. A model may return one
// of its inputs or initializers, or the same value twice; a body may not
// return a value of an enclosing graph.
void AddIdentityBeforeOutput(onnx::GraphProto& graph, int i, Names& used) {
  auto* output = graph.mutable_output(i);
  auto* node = graph.add_node();
  node->set_op_type("Identity");
  node->add_input(output->name());
  output->set_name(FreshName(output->name(), used));
  node->add_output(output->name());
}

void GiveOutputsTheirOwnNodes(onnx::GraphProto& graph, Names& used) {
  Names produced;
  for (const auto& node : graph.node()) {
    for (const auto& out : node.output()) produced.insert(out);
  }
  for (int i = 0; i < graph.output_size(); ++i) {
    if (!produced.erase(graph.output(i).name())) {
      AddIdentityBeforeOutput(graph, i, used);
    }
  }
}

// What an enclosing model knows about the values a body may capture.
struct Scope {
  explicit Scope(const onnx::ModelProto& model) {
    const auto& graph = model.graph();
    for (const auto& t : graph.initializer()) initializers[t.name()] = &t;
    for (const auto& vi : graph.input()) {
      types[vi.name()] = &vi.type();
      // Only a default value: the caller may pass another one.
      initializers.erase(vi.name());
    }
    for (const auto& vi : graph.value_info()) types[vi.name()] = &vi.type();
    for (const auto& vi : graph.output()) types[vi.name()] = &vi.type();
    for (const auto& node : graph.node()) {
      if (node.op_type() == "Constant" && node.output_size() == 1 &&
          (node.domain().empty() || node.domain() == "ai.onnx")) {
        constants[node.output(0)] = &node;
      }
    }
  }

  std::unordered_map<std::string, const onnx::TensorProto*> initializers;
  std::unordered_map<std::string, const onnx::NodeProto*> constants;
  std::unordered_map<std::string, const onnx::TypeProto*> types;
};

bool HasElementType(const onnx::TypeProto& type) {
  if (type.has_tensor_type()) {
    return type.tensor_type().elem_type() != onnx::TensorProto::UNDEFINED;
  }
  return type.value_case() != onnx::TypeProto::VALUE_NOT_SET;
}

const onnx::TypeProto* FindType(const onnx::GraphProto& graph,
                                const std::string& name) {
  for (const auto* infos :
       {&graph.input(), &graph.value_info(), &graph.output()}) {
    for (const auto& vi : *infos) {
      if (vi.name() == name) return &vi.type();
    }
  }
  return nullptr;
}

// Records the type of an intermediate value.
void SetType(onnx::GraphProto& graph, const std::string& name,
             const onnx::TypeProto& type) {
  if (name.empty()) return;
  for (const auto& vi : graph.output()) {
    if (vi.name() == name) return;
  }
  for (auto& vi : *graph.mutable_value_info()) {
    if (vi.name() == name) {
      *vi.mutable_type() = type;
      return;
    }
  }
  auto* vi = graph.add_value_info();
  vi->set_name(name);
  *vi->mutable_type() = type;
}

bool HasShape(const onnx::TypeProto& type) {
  return type.has_tensor_type() && type.tensor_type().has_shape();
}

// Clears from ``assumed`` what ``actual`` does not confirm. Returns whether
// there was anything to clear.
bool KeepConfirmed(const onnx::TypeProto& actual, onnx::TypeProto& assumed) {
  auto& shape = *assumed.mutable_tensor_type()->mutable_shape();
  if (!HasShape(actual) ||
      actual.tensor_type().shape().dim_size() != shape.dim_size()) {
    assumed.mutable_tensor_type()->clear_shape();
    return true;
  }
  bool cleared = false;
  for (int i = 0; i < shape.dim_size(); ++i) {
    auto& dim = *shape.mutable_dim(i);
    const auto& other = actual.tensor_type().shape().dim(i);
    if (dim.value_case() == onnx::TensorShapeProto::Dimension::VALUE_NOT_SET ||
        (dim.has_dim_value() && other.has_dim_value() &&
         dim.dim_value() == other.dim_value()) ||
        (dim.has_dim_param() && other.has_dim_param() &&
         dim.dim_param() == other.dim_param())) {
      continue;
    }
    dim.clear_value();
    cleared = true;
  }
  return cleared;
}

// Exporters leave out the shape of a value that a Loop carries from one
// iteration to the next, since it may change. Assume the shape it starts with
// and keep the part that the body returns again: by induction, that part holds
// in every iteration.
void InferCarriedShapes(onnx::ModelProto& model, onnx::NodeProto& loop) {
  onnx::GraphProto* body = nullptr;
  ForEachSubgraph(loop, [&body](onnx::GraphProto& g) { body = &g; });
  const int carried = loop.input_size() - 2;
  if (body == nullptr || carried <= 0 || body->input_size() != carried + 2 ||
      body->output_size() < carried + 1) {
    return;
  }
  std::unordered_map<int, onnx::TypeProto> assumed;
  for (int i = 0; i < carried; ++i) {
    const auto* type = FindType(model.graph(), loop.input(i + 2));
    if (type != nullptr && HasShape(*type) && HasElementType(*type) &&
        !HasShape(body->input(i + 2).type())) {
      assumed[i] = *type;
    }
  }
  const onnx::GraphProto original = *body;
  while (!assumed.empty()) {
    *body = original;
    for (const auto& [i, type] : assumed) {
      *body->mutable_input(i + 2)->mutable_type() = type;
    }
    try {
      onnx::shape_inference::InferShapes(model);
    } catch (const std::exception&) {
      break;
    }
    bool confirmed = true;
    for (auto it = assumed.begin(); it != assumed.end();) {
      confirmed &=
          !KeepConfirmed(body->output(it->first + 1).type(), it->second);
      it = HasShape(it->second) ? std::next(it) : assumed.erase(it);
    }
    if (!confirmed) continue;
    // The final value has the same shape, also after zero iterations.
    for (const auto& [i, type] : assumed) {
      SetType(*model.mutable_graph(), loop.output(i), type);
    }
    onnx::shape_inference::InferShapes(model);
    return;
  }
  *body = original;
}

bool SameConstant(const onnx::NodeProto& a, const onnx::NodeProto& b) {
  return a.op_type() == b.op_type() && a.domain() == b.domain() &&
         a.attribute_size() == 1 && b.attribute_size() == 1 &&
         a.attribute(0).SerializeAsString() ==
             b.attribute(0).SerializeAsString();
}

// Adds what the simplified ``part`` needs to ``model``. False if they disagree.
bool MergeImports(const onnx::ModelProto& part, onnx::ModelProto& model) {
  auto domain = [](const std::string& d) {
    return d == "ai.onnx" ? std::string() : d;
  };
  std::vector<const onnx::OperatorSetIdProto*> missing;
  for (const auto& opset : part.opset_import()) {
    bool found = false;
    for (const auto& known : model.opset_import()) {
      if (domain(known.domain()) != domain(opset.domain())) continue;
      if (known.version() != opset.version()) return false;
      found = true;
    }
    if (!found) missing.push_back(&opset);
  }
  for (const auto* opset : missing) *model.add_opset_import() = *opset;
  for (const auto& fn : part.functions()) {
    bool found = false;
    for (const auto& known : model.functions()) {
      found |= known.domain() == fn.domain() && known.name() == fn.name() &&
               known.overload() == fn.overload();
    }
    if (!found) *model.add_functions() = fn;
  }
  if (part.ir_version() > model.ir_version()) {
    model.set_ir_version(part.ir_version());
  }
  return true;
}

// ``body`` as a model. Its own inputs come first, then the captured values that
// are not constant. False if some type is unknown.
bool BodyToModel(const onnx::ModelProto& model, const onnx::GraphProto& body,
                 const Scope& scope, const std::vector<std::string>& captured,
                 onnx::ModelProto& part) {
  part.set_ir_version(model.ir_version());
  *part.mutable_opset_import() = model.opset_import();
  *part.mutable_functions() = model.functions();
  auto& graph = *part.mutable_graph();
  graph = body;
  if (graph.name().empty()) graph.set_name("body");
  graph.clear_node();
  for (const auto& name : captured) {
    const auto init = scope.initializers.find(name);
    if (init != scope.initializers.end()) {
      *graph.add_initializer() = *init->second;
      continue;
    }
    const auto constant = scope.constants.find(name);
    if (constant != scope.constants.end()) {
      *graph.add_node() = *constant->second;
      continue;
    }
    const auto type = scope.types.find(name);
    if (type == scope.types.end()) return false;
    auto* input = graph.add_input();
    input->set_name(name);
    *input->mutable_type() = *type->second;
  }
  graph.mutable_node()->MergeFrom(body.node());

  Names used;
  CollectDefined(graph, used);
  GiveOutputsTheirOwnNodes(graph, used);
  for (const auto& vi : graph.input()) {
    if (!HasElementType(vi.type())) return false;
  }
  for (const auto& vi : graph.output()) {
    if (!HasElementType(vi.type())) return false;
  }
  return true;
}

// Turns the simplified ``part`` back into a body. False if it does not fit.
bool ModelToBody(const onnx::GraphProto& old_body, const Scope& scope,
                 const std::vector<std::string>& captured,
                 const std::vector<std::string>& input_names, Names& used,
                 Names& used_node_names, onnx::GraphProto& graph) {
  if (graph.input_size() != static_cast<int>(input_names.size()) ||
      graph.output_size() != old_body.output_size() ||
      graph.sparse_initializer_size() != old_body.sparse_initializer_size()) {
    return false;
  }
  for (int i = 0; i < graph.input_size(); ++i) {
    if (graph.input(i).name() != input_names[i]) return false;
  }

  // Take the captured values out again.
  graph.mutable_input()->DeleteSubrange(
      old_body.input_size(), graph.input_size() - old_body.input_size());
  const Names captured_names(captured.begin(), captured.end());
  auto& initializers = *graph.mutable_initializer();
  for (int i = initializers.size() - 1; i >= 0; --i) {
    const auto it = scope.initializers.find(initializers[i].name());
    if (it != scope.initializers.end() &&
        captured_names.count(initializers[i].name()) &&
        initializers[i].SerializeAsString() ==
            it->second->SerializeAsString()) {
      initializers.DeleteSubrange(i, 1);
    }
  }
  auto& nodes = *graph.mutable_node();
  for (int i = nodes.size() - 1; i >= 0; --i) {
    if (nodes[i].output_size() != 1) continue;
    const auto it = scope.constants.find(nodes[i].output(0));
    if (it != scope.constants.end() &&
        captured_names.count(nodes[i].output(0)) &&
        SameConstant(nodes[i], *it->second)) {
      nodes.DeleteSubrange(i, 1);
    }
  }

  // The simplifier only avoided the names inside ``part``.
  Names old_names, new_names;
  CollectDefined(old_body, old_names);
  CollectDefined(graph, new_names);
  Renames renames;
  for (const auto& name : new_names) {
    if (!name.empty() && !old_names.count(name) && !used.insert(name).second) {
      renames[name] = FreshName(name, used);
    }
  }
  RenameValues(graph, renames);
  Names old_node_names;
  CollectNodeNames(old_body, old_node_names);
  RenameNodes(graph, old_node_names, used_node_names);
  GiveOutputsTheirOwnNodes(graph, used);

  for (const auto& name : Captured(graph)) {
    if (!captured_names.count(name)) return false;
  }
  // Types of values that are no longer in the body.
  Names defined;
  CollectDefined(graph, defined);
  auto& infos = *graph.mutable_value_info();
  for (int i = infos.size() - 1; i >= 0; --i) {
    if (!defined.count(infos[i].name())) infos.DeleteSubrange(i, 1);
  }
  graph.set_name(old_body.name());
  return true;
}

void SimplifyBody(onnx::ModelProto& model, onnx::GraphProto& body,
                  const Scope& scope, const MainGraphSimplifier& simplify,
                  Names& used, Names& used_node_names) {
  const std::vector<std::string> captured = Captured(body);
  onnx::ModelProto part;
  if (!BodyToModel(model, body, scope, captured, part)) return;
  std::vector<std::string> input_names;
  for (const auto& vi : part.graph().input()) input_names.push_back(vi.name());
  try {
    simplify(part);
    if (SimplifySubgraphs(part, simplify)) simplify(part);
  } catch (const std::exception&) {
    // E.g. an op the checker rejects. The body itself is untouched.
    return;
  }
  if (!ModelToBody(body, scope, captured, input_names, used, used_node_names,
                   *part.mutable_graph()) ||
      !MergeImports(part, model)) {
    return;
  }
  body.Swap(part.mutable_graph());
}

}  // namespace

bool SimplifySubgraphs(onnx::ModelProto& model,
                       const MainGraphSimplifier& simplify) {
  if (!HasSubgraph(model.graph())) return false;
  // The simplifier's own shape inference does not look into bodies, nor at the
  // outputs of the nodes that have them.
  try {
    onnx::shape_inference::InferShapes(model);
  } catch (const std::exception&) {
    // Bodies whose types are not all known are skipped.
  }
  for (auto& node : *model.mutable_graph()->mutable_node()) {
    if (node.op_type() == "Loop" &&
        (node.domain().empty() || node.domain() == "ai.onnx")) {
      InferCarriedShapes(model, node);
    }
  }
  const Scope scope(model);
  Names used, used_node_names;
  CollectDefined(model.graph(), used);
  CollectNodeNames(model.graph(), used_node_names);
  for (auto& node : *model.mutable_graph()->mutable_node()) {
    ForEachSubgraph(node, [&](onnx::GraphProto& body) {
      SimplifyBody(model, body, scope, simplify, used, used_node_names);
    });
  }
  return true;
}

}  // namespace onnxsim
