#include "model_info.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iterator>
#include <optional>
#include <set>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "counted_loop.h"
#include "model_metrics.h"
#include "onnx/defs/tensor_proto_util.h"
#include "onnx/shape_inference/implementation.h"

namespace {

using onnxsim::DTypeMap;
using onnxsim::GraphView;
using onnxsim::Metrics;
using onnxsim::NodeView;
using onnxsim::Shape;
using onnxsim::ShapeMap;
using onnxsim::SymExpr;
using onnxsim::SymRatio;

// Recursively tally op types, descending into every subgraph carried by a node
// attribute (the ``g`` of e.g. an ``If`` branch, or the ``graphs`` of
// ``Loop``). Every initializer of each graph is counted as a ``Constant``,
// matching the Python ``ModelInfo.get_info``.
void CountGraphOps(const onnx::GraphProto& graph,
                   std::map<std::string, int64_t>& op_nums) {
  for (const auto& node : graph.node()) {
    op_nums[node.op_type()] += 1;
    for (const auto& attr : node.attribute()) {
      if (attr.has_g()) {
        CountGraphOps(attr.g(), op_nums);
      }
      for (const auto& subgraph : attr.graphs()) {
        CountGraphOps(subgraph, op_nums);
      }
    }
  }
  op_nums["Constant"] += graph.initializer_size();
}

// Bytes of a single tensor's data when it lives in an external file, read from
// the ``length`` entry of its ``external_data`` record. Zero for tensors held
// inline (whose bytes are already part of the graph's serialized size).
int64_t TensorExternalSize(const onnx::TensorProto& tensor) {
  if (tensor.data_location() != onnx::TensorProto::EXTERNAL) {
    return 0;
  }
  for (const auto& entry : tensor.external_data()) {
    if (entry.key() == "length") {
      try {
        return std::stoll(entry.value());
      } catch (...) {
        return 0;
      }
    }
  }
  return 0;
}

// Total external-data bytes across every tensor a graph holds -- initializers
// as well as tensors carried in node attributes -- recursing into subgraphs.
// This mirrors Python's ``_external_data_size`` and never loads the data
// itself.
int64_t ExternalDataSize(const onnx::GraphProto& graph) {
  int64_t total = 0;
  for (const auto& initializer : graph.initializer()) {
    total += TensorExternalSize(initializer);
  }
  for (const auto& node : graph.node()) {
    for (const auto& attr : node.attribute()) {
      if (attr.has_t()) {
        total += TensorExternalSize(attr.t());
      }
      for (const auto& tensor : attr.tensors()) {
        total += TensorExternalSize(tensor);
      }
      if (attr.has_g()) {
        total += ExternalDataSize(attr.g());
      }
      for (const auto& subgraph : attr.graphs()) {
        total += ExternalDataSize(subgraph);
      }
    }
  }
  return total;
}

// Format a byte count with 1024-based binary units, matching the Python
// ``human_readable_size`` (e.g. 1536 -> "1.5KiB").
std::string HumanReadableSize(int64_t num) {
  double value = static_cast<double>(num);
  static const char* const kUnits[] = {"",   "Ki", "Mi", "Gi",
                                       "Ti", "Pi", "Ei", "Zi"};
  char buf[64];
  for (const char* unit : kUnits) {
    if (std::fabs(value) < 1024.0) {
      std::snprintf(buf, sizeof(buf), "%.1f%sB", value, unit);
      return buf;
    }
    value /= 1024.0;
  }
  std::snprintf(buf, sizeof(buf), "%.1fYiB", value);
  return buf;
}

int64_t OpCount(const std::map<std::string, int64_t>& op_nums,
                const std::string& key) {
  auto it = op_nums.find(key);
  return it != op_nums.end() ? it->second : 0;
}

// --- ONNX glue for the metric core -------------------------------------------
// The heavy lifting (MAC counters, memory liveness) lives in model_metrics.*,
// which is free of ONNX types. These helpers reduce a shape-inferred
// ``GraphProto`` to the ``GraphView`` that core operates on.

// A tensor's shape as a list of SymExpr dims, or nullopt when it is not fully
// usable: no tensor type, no shape (unknown rank), any dimension that is
// neither a fixed value nor a dim_param, or rank 0 (a scalar -- matching the
// Python ``_known`` rule that a metric-bearing shape has rank >= 1).
std::optional<Shape> ExtractShape(const onnx::TypeProto& type) {
  if (!type.has_tensor_type()) return std::nullopt;
  const auto& tensor_type = type.tensor_type();
  if (!tensor_type.has_shape()) return std::nullopt;
  Shape shape;
  for (const auto& dim : tensor_type.shape().dim()) {
    if (dim.has_dim_value()) {
      shape.push_back(SymExpr(dim.dim_value()));
    } else if (!dim.dim_param().empty()) {
      shape.push_back(SymExpr::Symbol(dim.dim_param()));
    } else {
      return std::nullopt;  // dimension is entirely unknown
    }
  }
  if (shape.empty()) return std::nullopt;
  return shape;
}

// Record a value_info's shape (if fully known) and element size (if fixed) into
// the maps the core reads.
void AddValueInfo(const onnx::ValueInfoProto& value_info, ShapeMap& shapes,
                  DTypeMap& dtypes) {
  if (auto shape = ExtractShape(value_info.type())) {
    shapes[value_info.name()] = std::move(*shape);
  }
  if (value_info.type().has_tensor_type()) {
    if (auto esize = onnxsim::ElemSize(
            static_cast<int>(value_info.type().tensor_type().elem_type()))) {
      dtypes[value_info.name()] = *esize;
    }
  }
}

// Shape of a named tensor, or nullptr when unknown (the same contract as
// model_metrics.cpp's Lookup, which is file-local there).
const Shape* FindShape(const ShapeMap& shapes, const std::string& name) {
  if (name.empty()) return nullptr;
  auto it = shapes.find(name);
  return it == shapes.end() ? nullptr : &it->second;
}

int64_t IntAttr(const onnx::NodeProto& node, const std::string& name,
                int64_t dflt) {
  for (const auto& attr : node.attribute()) {
    if (attr.name() == name && attr.type() == onnx::AttributeProto::INT) {
      return attr.i();
    }
  }
  return dflt;
}

// C++ port of model_info.py's _attention_score_bytes: bytes of the S x S score
// matrix (batch * heads * Sq * Skv elements at the query's element size) that a
// materializing attention kernel holds for `node`. Covers the ai.onnx Attention
// op (3D packed or 4D) and the com.microsoft contrib ops; zero for any other
// node or when a required shape or the element size is unknown. Like the
// Python version, Skv excludes any past KV cache.
SymExpr AttentionScoreBytes(const onnx::NodeProto& node, const ShapeMap& shapes,
                            const DTypeMap& dtypes) {
  const std::string& domain = node.domain();
  const std::string& op = node.op_type();
  const bool std_attention =
      op == "Attention" && (domain.empty() || domain == "ai.onnx");
  const bool ms_attention = domain == "com.microsoft" &&
                            (op == "Attention" || op == "MultiHeadAttention" ||
                             op == "GroupQueryAttention");
  if (!std_attention && !ms_attention) return SymExpr(0);
  if (node.input_size() == 0) return SymExpr(0);

  const Shape* q = FindShape(shapes, node.input(0));
  if (q == nullptr || q->size() < 3) return SymExpr(0);
  const auto esize_it = dtypes.find(node.input(0));
  if (esize_it == dtypes.end()) return SymExpr(0);
  const SymExpr esize(esize_it->second);

  SymExpr batch, heads, sq, skv;
  if (std_attention) {
    const Shape* k =
        node.input_size() > 1 ? FindShape(shapes, node.input(1)) : nullptr;
    if (k == nullptr) return SymExpr(0);
    if (q->size() == 4 && k->size() == 4) {
      batch = (*q)[0];
      heads = (*q)[1];
      sq = (*q)[2];
      skv = (*k)[2];
    } else if (q->size() == 3 && k->size() == 3) {
      const int64_t qh = IntAttr(node, "q_num_heads", 0);
      if (qh <= 0) return SymExpr(0);
      batch = (*q)[0];
      heads = SymExpr(qh);
      sq = (*q)[1];
      skv = (*k)[1];
    } else {
      return SymExpr(0);
    }
  } else {
    const int64_t num_heads = IntAttr(node, "num_heads", 0);
    if (num_heads <= 0 || q->size() != 3) return SymExpr(0);
    batch = (*q)[0];
    heads = SymExpr(num_heads);
    sq = (*q)[1];
    if (op == "Attention") {  // com.microsoft self-attention: Skv == Sq
      skv = sq;
    } else {
      const Shape* k =
          node.input_size() > 1 ? FindShape(shapes, node.input(1)) : nullptr;
      if (k == nullptr || (k->size() != 3 && k->size() != 4)) {
        return SymExpr(0);
      }
      skv = k->size() == 4 ? (*k)[2] : (*k)[1];
    }
  }
  return batch * heads * sq * skv * esize;
}

// A graph together with the graphs enclosing it, innermost first.
struct Scope {
  const onnx::GraphProto* graph;
  const Scope* outer;
};

// The value of the one-element INT64 or BOOL constant `name` (an initializer or
// a Constant node's output, seen through Identity) visible from `scope`, or
// nullopt when it is not one.
std::optional<int64_t> ConstantScalar(std::string name, const Scope* scope) {
  auto read = [](const onnx::TensorProto& t) -> std::optional<int64_t> {
    int64_t elements = 1;
    for (int64_t d : t.dims()) elements *= d;
    if (elements != 1 || t.data_location() == onnx::TensorProto::EXTERNAL) {
      return std::nullopt;
    }
    if (t.data_type() == onnx::TensorProto::INT64) {
      const auto data = onnx::ParseData<int64_t>(&t);
      if (data.size() == 1) return data[0];
    } else if (t.data_type() == onnx::TensorProto::BOOL) {
      if (t.raw_data().size() == 1) return t.raw_data()[0] != 0 ? 1 : 0;
      if (t.int32_data_size() == 1) return t.int32_data(0) != 0 ? 1 : 0;
    }
    return std::nullopt;
  };
  for (; scope != nullptr; scope = scope->outer) {
    const onnx::GraphProto& graph = *scope->graph;
    for (const auto& initializer : graph.initializer()) {
      if (initializer.name() == name) return read(initializer);
    }
    // Backwards: a node only reads what earlier nodes produce, so one pass
    // follows a whole chain of Identity nodes.
    for (int i = graph.node_size() - 1; i >= 0; --i) {
      const onnx::NodeProto& node = graph.node(i);
      if (node.output_size() == 0 || node.output(0) != name) continue;
      if (node.op_type() == "Identity" && node.input_size() == 1) {
        name = node.input(0);
        for (const auto& initializer : graph.initializer()) {
          if (initializer.name() == name) return read(initializer);
        }
        continue;
      }
      if (node.op_type() == "Constant") {
        for (const auto& attr : node.attribute()) {
          if (attr.name() == "value" && attr.has_t()) return read(attr.t());
          if (attr.name() == "value_int") return attr.i();
        }
      }
      return std::nullopt;
    }
    for (const auto& input : graph.input()) {
      if (input.name() == name) return std::nullopt;
    }
  }
  return std::nullopt;
}

// Reads `scope` for LoopTrips (counted_loop.h).
onnxsim::LoopGraph LoopReader(const Scope& scope) {
  std::unordered_map<std::string, const onnx::NodeProto*> producers;
  for (const auto& node : scope.graph->node()) {
    if (node.output_size() == 1 &&
        (node.domain().empty() || node.domain() == "ai.onnx")) {
      producers[node.output(0)] = &node;
    }
  }
  onnxsim::LoopGraph reader;
  reader.constant = [&scope](const std::string& name) {
    return ConstantScalar(name, &scope);
  };
  reader.producer =
      [producers = std::move(producers)](
          const std::string& name) -> std::optional<onnxsim::LoopNode> {
    const auto it = producers.find(name);
    if (it == producers.end()) return std::nullopt;
    const onnx::NodeProto& node = *it->second;
    return onnxsim::LoopNode{node.op_type(),
                             {node.input().begin(), node.input().end()}};
  };
  return reader;
}

// How often a node's subgraphs run, for NodeView::subgraph_runs: the number of
// passes of a Loop when that is known (see LoopTrips), 1 for anything else (a
// Loop whose number of passes depends on its data, If, ...).
int64_t SubgraphRuns(const onnx::NodeProto& node, const Scope& scope) {
  if (node.op_type() != "Loop") return 1;
  for (const auto& attr : node.attribute()) {
    if (attr.name() != "body" || !attr.has_g()) continue;
    const onnx::GraphProto& body = attr.g();
    const Scope inner{&body, &scope};
    onnxsim::LoopDescription loop;
    loop.outer = LoopReader(scope);
    loop.body = LoopReader(inner);
    loop.inputs.assign(node.input().begin(), node.input().end());
    for (const auto& v : body.input()) loop.body_inputs.push_back(v.name());
    for (const auto& v : body.output()) loop.body_outputs.push_back(v.name());
    return onnxsim::LoopTrips(loop).value_or(1);
  }
  return 1;
}

// Reduce a graph (and its control-flow subgraphs) to a GraphView. Shapes and
// dtypes are inherited by value so a subgraph sees the tensors captured from
// its enclosing scope, exactly as the Python metrics thread them down.
GraphView BuildGraphView(const onnx::GraphProto& graph, ShapeMap shapes,
                         DTypeMap dtypes, const Scope* outer = nullptr) {
  const Scope scope{&graph, outer};
  GraphView view;
  view.shapes = std::move(shapes);
  view.dtypes = std::move(dtypes);

  for (const auto& value_info : graph.input()) {
    AddValueInfo(value_info, view.shapes, view.dtypes);
  }
  for (const auto& value_info : graph.output()) {
    AddValueInfo(value_info, view.shapes, view.dtypes);
  }
  for (const auto& value_info : graph.value_info()) {
    AddValueInfo(value_info, view.shapes, view.dtypes);
  }
  for (const auto& initializer : graph.initializer()) {
    if (initializer.dims_size() > 0) {  // rank-0 scalars carry no metric shape
      Shape shape;
      for (int i = 0; i < initializer.dims_size(); ++i) {
        shape.push_back(SymExpr(initializer.dims(i)));
      }
      view.shapes[initializer.name()] = std::move(shape);
    }
    if (auto esize =
            onnxsim::ElemSize(static_cast<int>(initializer.data_type()))) {
      view.dtypes[initializer.name()] = *esize;
    }
  }

  for (const auto& value_info : graph.input()) {
    view.inputs.push_back(value_info.name());
  }
  for (const auto& value_info : graph.output()) {
    view.outputs.push_back(value_info.name());
  }
  for (const auto& initializer : graph.initializer()) {
    view.initializers.push_back(initializer.name());
  }

  for (const auto& node : graph.node()) {
    NodeView node_view;
    node_view.op_type = node.op_type();
    for (const auto& name : node.input()) node_view.inputs.push_back(name);
    for (const auto& name : node.output()) node_view.outputs.push_back(name);
    node_view.subgraph_runs = SubgraphRuns(node, scope);
    node_view.attention_score_bytes =
        AttentionScoreBytes(node, view.shapes, view.dtypes);
    for (const auto& attr : node.attribute()) {
      if (attr.type() == onnx::AttributeProto::INT) {
        node_view.attr_ints[attr.name()] = attr.i();
      }
    }
    for (const auto& attr : node.attribute()) {
      if (attr.has_g()) {
        node_view.subgraphs.push_back(
            BuildGraphView(attr.g(), view.shapes, view.dtypes, &scope));
      }
      for (const auto& subgraph : attr.graphs()) {
        node_view.subgraphs.push_back(
            BuildGraphView(subgraph, view.shapes, view.dtypes, &scope));
      }
    }
    view.nodes.push_back(std::move(node_view));
  }
  return view;
}

// --- Shapes of loop-carried values -------------------------------------------

// The value infos of a graph and all its subgraphs, to undo a tentative shape.
class ValueInfoSnapshot {
 public:
  explicit ValueInfoSnapshot(onnx::GraphProto* graph)
      : graph_(graph),
        input_(graph->input()),
        output_(graph->output()),
        value_info_(graph->value_info()) {
    for (auto& node : *graph->mutable_node()) {
      for (auto& attr : *node.mutable_attribute()) {
        if (attr.has_g()) nested_.emplace_back(attr.mutable_g());
        for (auto& g : *attr.mutable_graphs()) nested_.emplace_back(&g);
      }
    }
  }

  void Restore() const {
    *graph_->mutable_input() = input_;
    *graph_->mutable_output() = output_;
    *graph_->mutable_value_info() = value_info_;
    for (const auto& nested : nested_) nested.Restore();
  }

 private:
  using ValueInfos = std::remove_const_t<
      std::remove_reference_t<decltype(onnx::GraphProto().input())>>;
  onnx::GraphProto* graph_;
  ValueInfos input_, output_, value_info_;
  std::vector<ValueInfoSnapshot> nested_;
};

// The shape recorded for `name` in the innermost graph of `scope` that knows
// the value, or nullopt when it is not fully known.
std::optional<onnx::TensorShapeProto> RecordedShape(const std::string& name,
                                                    const Scope* scope) {
  for (; scope != nullptr; scope = scope->outer) {
    for (const auto& initializer : scope->graph->initializer()) {
      if (initializer.name() != name) continue;
      onnx::TensorShapeProto shape;
      for (int64_t d : initializer.dims()) shape.add_dim()->set_dim_value(d);
      return shape;
    }
    for (const auto* infos : {&scope->graph->input(), &scope->graph->output(),
                              &scope->graph->value_info()}) {
      for (const auto& info : *infos) {
        if (info.name() != name) continue;
        if (!info.type().tensor_type().has_shape()) return std::nullopt;
        const auto& shape = info.type().tensor_type().shape();
        for (const auto& dim : shape.dim()) {
          if (!dim.has_dim_value() && dim.dim_param().empty()) {
            return std::nullopt;
          }
        }
        return shape;
      }
    }
  }
  return std::nullopt;
}

bool SameShape(const onnx::TensorShapeProto& a,
               const onnx::TensorShapeProto& b) {
  if (a.dim_size() != b.dim_size()) return false;
  for (int i = 0; i < a.dim_size(); ++i) {
    if (a.dim(i).has_dim_value() != b.dim(i).has_dim_value() ||
        a.dim(i).dim_value() != b.dim(i).dim_value() ||
        a.dim(i).dim_param() != b.dim(i).dim_param()) {
      return false;
    }
  }
  return true;
}

// Record `shape` for the node output `name` of `graph`.
void RecordShape(onnx::GraphProto* graph, const std::string& name,
                 int32_t elem_type, const onnx::TensorShapeProto& shape) {
  for (auto* infos : {graph->mutable_output(), graph->mutable_value_info()}) {
    for (auto& info : *infos) {
      if (info.name() == name) {
        *info.mutable_type()->mutable_tensor_type()->mutable_shape() = shape;
        return;
      }
    }
  }
  auto* info = graph->add_value_info();
  info->set_name(name);
  info->mutable_type()->mutable_tensor_type()->set_elem_type(elem_type);
  *info->mutable_type()->mutable_tensor_type()->mutable_shape() = shape;
}

// PropagateLoopShapes for the Loops of `graph`, a graph of `model`.
void PropagateLoopShapesIn(onnx::ModelProto& model, onnx::GraphProto* graph,
                           const Scope* outer) {
  const Scope scope{graph, outer};
  for (auto& node : *graph->mutable_node()) {
    if (node.op_type() != "Loop") {
      for (auto& attr : *node.mutable_attribute()) {
        if (attr.has_g()) {
          PropagateLoopShapesIn(model, attr.mutable_g(), &scope);
        }
      }
      continue;
    }
    onnx::GraphProto* body = nullptr;
    for (auto& attr : *node.mutable_attribute()) {
      if (attr.name() == "body" && attr.has_g()) body = attr.mutable_g();
    }
    if (body == nullptr) continue;
    const int carried = node.input_size() - 2;
    if (carried > 0 && body->input_size() == carried + 2 &&
        body->output_size() > carried && node.output_size() >= carried) {
      const ValueInfoSnapshot snapshot(&*model.mutable_graph());
      std::vector<std::pair<int, onnx::TensorShapeProto>> assumed;
      for (int i = 0; i < carried; ++i) {
        const auto& type = body->input(i + 2).type();
        if (!type.has_tensor_type() || type.tensor_type().has_shape()) continue;
        if (auto shape = RecordedShape(node.input(i + 2), &scope)) {
          *body->mutable_input(i + 2)
               ->mutable_type()
               ->mutable_tensor_type()
               ->mutable_shape() = *shape;
          assumed.emplace_back(i, std::move(*shape));
        }
      }
      if (!assumed.empty()) {
        onnx::shape_inference::InferShapes(model);
        PropagateLoopShapesIn(model, body, &scope);
        const Scope inner{body, &scope};
        bool holds = true;
        for (const auto& [i, shape] : assumed) {
          const auto next = RecordedShape(body->output(i + 1).name(), &inner);
          holds = holds && next && SameShape(*next, shape);
        }
        if (holds) {
          for (const auto& [i, shape] : assumed) {
            if (node.output(i).empty()) continue;
            RecordShape(graph, node.output(i),
                        body->input(i + 2).type().tensor_type().elem_type(),
                        shape);
          }
          onnx::shape_inference::InferShapes(model);
          continue;
        }
        snapshot.Restore();
      }
    }
    PropagateLoopShapesIn(model, body, &scope);
  }
}

// The string form of a metric for metadata_props, mirroring Python's
// ``_metric_str``: a concrete value as its plain integer, a symbolic one as its
// factored formula (e.g. "512*batch").
std::string MetricStr(const SymExpr& value) {
  return value.is_symbolic() ? value.str_factored()
                             : std::to_string(value.to_int());
}

// The string form of compute density (FLOP/Byte) for metadata_props. 0 when no
// traffic is known; a decimal when concrete; the simplified formula when the
// dynamic dims do not cancel.
std::string DensityStr(const ModelInfo& info) {
  if (info.mem_access.representative() == 0) return "0";
  const SymRatio ratio(info.Flops(), info.mem_access);
  if (ratio.is_symbolic()) return ratio.str();
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.17g", ratio.representative());
  return buf;
}

// Set ``key`` -> ``value`` in a proto's metadata_props, overwriting any
// existing entry with that key. Works for any message that has a repeated
// StringStringEntryProto metadata_props (ModelProto and NodeProto here).
template <typename Proto>
void SetMetadata(Proto& proto, const std::string& key,
                 const std::string& value) {
  for (auto& entry : *proto.mutable_metadata_props()) {
    if (entry.key() == key) {
      entry.set_value(value);
      return;
    }
  }
  auto* entry = proto.add_metadata_props();
  entry->set_key(key);
  entry->set_value(value);
}

// --- Graph diff (DiffGraphs / FormatGraphDiff) -------------------------------

NodeDiffEntry MakeNodeDiffEntry(const onnx::NodeProto& node) {
  NodeDiffEntry entry;
  entry.op_type = node.op_type();
  entry.name = node.name();
  entry.inputs.assign(node.input().begin(), node.input().end());
  entry.outputs.assign(node.output().begin(), node.output().end());
  return entry;
}

// A node's output names joined with a separator unlikely to appear in an ONNX
// identifier, used as the map key so a node's *set* of output names (order
// preserved, exactly as ONNX requires them unique within the graph) acts as
// its diff identity.
std::string OutputKey(const NodeDiffEntry& entry) {
  std::string key;
  for (const auto& name : entry.outputs) {
    key += name;
    key.push_back('\x1f');
  }
  return key;
}

// Every named tensor the (top-level) graph produces or consumes: node
// outputs, initializers and graph inputs. A node *input* that is neither an
// initializer nor another node's output is a graph input already, so this set
// covers every value a diff could plausibly care about.
std::set<std::string> GraphValueNames(const onnx::GraphProto& graph) {
  std::set<std::string> names;
  for (const auto& node : graph.node()) {
    for (const auto& name : node.output()) {
      if (!name.empty()) names.insert(name);
    }
  }
  for (const auto& init : graph.initializer()) names.insert(init.name());
  for (const auto& input : graph.input()) names.insert(input.name());
  return names;
}

std::string NodeLabel(const NodeDiffEntry& entry) {
  std::string name = entry.name;
  if (name.empty()) {
    for (size_t i = 0; i < entry.outputs.size(); ++i) {
      if (i > 0) name.push_back('/');
      name += entry.outputs[i];
    }
  }
  return entry.op_type + " (" + name + ")";
}

std::string JoinList(const std::vector<std::string>& items) {
  std::string out = "[";
  for (size_t i = 0; i < items.size(); ++i) {
    if (i > 0) out += ", ";
    out += items[i];
  }
  out.push_back(']');
  return out;
}

// Append at most `limit` lines to `out`, followed by an "... and N more" line
// when there were more, so a large model's diff section stays readable.
void AppendCapped(std::string& out, const std::vector<std::string>& lines,
                  size_t limit) {
  for (size_t i = 0; i < lines.size() && i < limit; ++i) {
    out += lines[i];
    out.push_back('\n');
  }
  if (lines.size() > limit) {
    out += "  ... and " + std::to_string(lines.size() - limit) + " more\n";
  }
}

}  // namespace

void PropagateLoopShapes(onnx::ModelProto& model) {
  const ValueInfoSnapshot snapshot(model.mutable_graph());
  try {
    PropagateLoopShapesIn(model, model.mutable_graph(), nullptr);
  } catch (...) {
    snapshot.Restore();
  }
}

void AnnotateModelInfo(onnx::ModelProto& model) {
  // Model-level totals (and model_size) come from the model as given, before we
  // add any metadata_props, so the reported size matches the Python annotator.
  const ModelInfo info = GetModelInfo(model);

  SetMetadata(model, "onnxsim.macs", MetricStr(info.macs));
  SetMetadata(model, "onnxsim.flops", MetricStr(info.Flops()));
  SetMetadata(model, "onnxsim.mem_access", MetricStr(info.mem_access));
  SetMetadata(model, "onnxsim.memory_footprint",
              MetricStr(info.memory_footprint));
  SetMetadata(model, "onnxsim.compute_density", DensityStr(info));
  SetMetadata(model, "onnxsim.model_size", std::to_string(info.model_size));

  // Per-node metrics need tensor shapes; infer them on a copy (best-effort) and
  // reduce to a GraphView. Shape inference only adds value_info -- it never
  // reorders or changes the node list -- so view.nodes[i] lines up with the
  // model's node i, and we write the per-node metadata onto the original nodes.
  onnx::ModelProto inferred = model;
  try {
    onnx::shape_inference::InferShapes(inferred);
    PropagateLoopShapes(inferred);
  } catch (...) {
  }
  const GraphView view =
      BuildGraphView(inferred.graph(), ShapeMap{}, DTypeMap{});
  auto* graph = model.mutable_graph();
  if (view.nodes.size() == static_cast<std::size_t>(graph->node_size())) {
    for (int i = 0; i < graph->node_size(); ++i) {
      const SymExpr macs = onnxsim::NodeMacs(view.nodes[i], view.shapes);
      const SymExpr mem =
          onnxsim::NodeMemAccess(view.nodes[i], view.shapes, view.dtypes);
      onnx::NodeProto* node = graph->mutable_node(i);
      SetMetadata(*node, "onnxsim.macs", MetricStr(macs));
      SetMetadata(*node, "onnxsim.flops", MetricStr(macs * SymExpr(2)));
      SetMetadata(*node, "onnxsim.mem_access", MetricStr(mem));
    }
  }
}

ModelInfo GetModelInfo(const onnx::ModelProto& model,
                       bool run_shape_inference) {
  ModelInfo info;
  CountGraphOps(model.graph(), info.op_nums);
  info.initializer_count = model.graph().initializer_size();
  // ByteSizeLong() (not the 32-bit ByteSize()) so models above 2GB do not
  // overflow; external tensor data is then added from metadata. Op counts and
  // size come from the model as given -- not the shape-inferred copy below,
  // whose extra value_info would inflate the serialized size.
  info.model_size = static_cast<int64_t>(model.graph().ByteSizeLong()) +
                    ExternalDataSize(model.graph());

  const GraphView view = GetGraphView(model, run_shape_inference);
  const Metrics metrics = onnxsim::ComputeMetrics(view);
  info.macs = metrics.macs;
  info.mem_access = metrics.mem_access;
  info.memory_footprint = onnxsim::PeakMemoryFootprint(view);
  return info;
}

onnxsim::GraphView GetGraphView(const onnx::ModelProto& model,
                                bool run_shape_inference) {
  // The compute/memory metrics need tensor shapes. By default run shape
  // inference on a copy (it mutates in place). Best-effort: if it throws (e.g.
  // models > 2GB), fall back to whatever value_info the model already carries
  // -- unshaped nodes then contribute 0, mirroring the Python warning path.
  // When the caller already inferred shapes (e.g. with data propagation), skip
  // the pass and read the model's existing value_info directly.
  onnx::ModelProto inferred;
  const onnx::GraphProto* graph = &model.graph();
  if (run_shape_inference) {
    inferred = model;
    try {
      onnx::shape_inference::InferShapes(inferred);
      PropagateLoopShapes(inferred);
    } catch (...) {
    }
    graph = &inferred.graph();
  }
  return BuildGraphView(*graph, ShapeMap{}, DTypeMap{});
}

std::string FormatSimplifyingInfo(const onnx::ModelProto& model_ori,
                                  const onnx::ModelProto& model_opt) {
  const ModelInfo ori = GetModelInfo(model_ori);
  const ModelInfo opt = GetModelInfo(model_opt);

  // Each row is {name, original, simplified}; the simplified cell gets a
  // trailing " *" when the metric improved (a smaller count / size).
  std::vector<std::array<std::string, 3>> rows;
  rows.push_back({"", "Original Model", "Simplified Model"});

  std::set<std::string> keys;
  for (const auto& entry : ori.op_nums) keys.insert(entry.first);
  for (const auto& entry : opt.op_nums) keys.insert(entry.first);
  for (const auto& key : keys) {
    const int64_t o = OpCount(ori.op_nums, key);
    const int64_t s = OpCount(opt.op_nums, key);
    std::string simplified = std::to_string(s);
    if (s < o) simplified += " *";
    rows.push_back({key, std::to_string(o), simplified});
  }

  std::string size_cell = HumanReadableSize(opt.model_size);
  if (opt.model_size < ori.model_size) size_cell += " *";
  rows.push_back({"Model Size", HumanReadableSize(ori.model_size), size_cell});

  std::string init_cell = std::to_string(opt.initializer_count);
  if (opt.initializer_count < ori.initializer_count) init_cell += " *";
  rows.push_back(
      {"Initializers", std::to_string(ori.initializer_count), init_cell});

  // Symbolic metric rows: a smaller representative magnitude (every dynamic dim
  // -> 1) counts as the improvement, since "<" on a genuine formula is not
  // decidable.
  auto add_metric = [&](const std::string& name, const SymExpr& o,
                        const SymExpr& s, std::string (*fmt)(const SymExpr&)) {
    std::string cell = fmt(s);
    if (s.representative() < o.representative()) cell += " *";
    rows.push_back({name, fmt(o), cell});
  };
  add_metric("MACs", ori.macs, opt.macs, onnxsim::HumanReadableNum);
  add_metric("FLOPs", ori.Flops(), opt.Flops(), onnxsim::HumanReadableNum);
  add_metric("Memory Access", ori.mem_access, opt.mem_access,
             onnxsim::HumanReadableSize);
  add_metric("Memory Footprint", ori.memory_footprint, opt.memory_footprint,
             onnxsim::HumanReadableSize);

  // Compute density (FLOP/Byte) is a ratio and not strictly better-or-worse, so
  // it is shown without a flag. Zero traffic -> 0 to avoid dividing by zero.
  auto density_cell = [](const ModelInfo& mi) -> std::string {
    if (mi.mem_access.representative() == 0) {
      return onnxsim::HumanReadableDensity(SymRatio(SymExpr(0), SymExpr(1)));
    }
    return onnxsim::HumanReadableDensity(SymRatio(mi.Flops(), mi.mem_access));
  };
  rows.push_back({"Compute Density", density_cell(ori), density_cell(opt)});

  std::array<size_t, 3> width = {0, 0, 0};
  for (const auto& row : rows) {
    for (size_t c = 0; c < 3; ++c) {
      width[c] = std::max(width[c], row[c].size());
    }
  }

  auto border = [&]() {
    std::string line = "+";
    for (size_t c = 0; c < 3; ++c) {
      line.append(width[c] + 2, '-');
      line.push_back('+');
    }
    line.push_back('\n');
    return line;
  };
  auto render = [&](const std::array<std::string, 3>& row) {
    std::string line = "|";
    for (size_t c = 0; c < 3; ++c) {
      line.push_back(' ');
      line.append(row[c]);
      line.append(width[c] - row[c].size(), ' ');
      line.append(" |");
    }
    line.push_back('\n');
    return line;
  };

  std::string out;
  out += border();
  out += render(rows.front());
  out += border();
  for (size_t i = 1; i < rows.size(); ++i) {
    out += render(rows[i]);
  }
  out += border();
  return out;
}

GraphDiff DiffGraphs(const onnx::ModelProto& model_ori,
                     const onnx::ModelProto& model_opt) {
  std::map<std::string, NodeDiffEntry> ori_by_output;
  for (const auto& node : model_ori.graph().node()) {
    NodeDiffEntry entry = MakeNodeDiffEntry(node);
    ori_by_output.emplace(OutputKey(entry), std::move(entry));
  }
  std::map<std::string, NodeDiffEntry> opt_by_output;
  for (const auto& node : model_opt.graph().node()) {
    NodeDiffEntry entry = MakeNodeDiffEntry(node);
    opt_by_output.emplace(OutputKey(entry), std::move(entry));
  }

  GraphDiff diff;
  for (const auto& [key, before] : ori_by_output) {
    auto it = opt_by_output.find(key);
    if (it == opt_by_output.end()) {
      diff.removed_nodes.push_back(before);
    } else {
      const NodeDiffEntry& after = it->second;
      if (after.op_type != before.op_type || after.inputs != before.inputs) {
        diff.changed_nodes.emplace_back(before, after);
      }
    }
  }
  for (const auto& [key, after] : opt_by_output) {
    if (ori_by_output.find(key) == ori_by_output.end()) {
      diff.added_nodes.push_back(after);
    }
  }

  const std::set<std::string> ori_values = GraphValueNames(model_ori.graph());
  const std::set<std::string> opt_values = GraphValueNames(model_opt.graph());
  std::set_difference(ori_values.begin(), ori_values.end(), opt_values.begin(),
                      opt_values.end(),
                      std::back_inserter(diff.removed_values));
  std::set_difference(opt_values.begin(), opt_values.end(), ori_values.begin(),
                      ori_values.end(), std::back_inserter(diff.added_values));
  return diff;
}

std::string FormatGraphDiff(const onnx::ModelProto& model_ori,
                            const onnx::ModelProto& model_opt, size_t limit) {
  const GraphDiff diff = DiffGraphs(model_ori, model_opt);

  std::string out = "Graph diff (matched by node output / value name):\n";

  out += "Nodes removed (" + std::to_string(diff.removed_nodes.size()) + "):\n";
  {
    std::vector<std::string> lines;
    for (const auto& n : diff.removed_nodes)
      lines.push_back("  - " + NodeLabel(n));
    AppendCapped(out, lines, limit);
  }

  out += "Nodes added (" + std::to_string(diff.added_nodes.size()) + "):\n";
  {
    std::vector<std::string> lines;
    for (const auto& n : diff.added_nodes)
      lines.push_back("  + " + NodeLabel(n));
    AppendCapped(out, lines, limit);
  }

  out += "Nodes changed (" + std::to_string(diff.changed_nodes.size()) + "):\n";
  {
    std::vector<std::string> lines;
    for (const auto& [before, after] : diff.changed_nodes) {
      std::string label = NodeLabel(after);
      if (before.op_type != after.op_type) {
        lines.push_back("  ~ " + label + ": " + before.op_type + " -> " +
                        after.op_type);
      } else {
        lines.push_back("  ~ " + label + ": inputs " + JoinList(before.inputs) +
                        " -> " + JoinList(after.inputs));
      }
    }
    AppendCapped(out, lines, limit);
  }

  out +=
      "Values removed (" + std::to_string(diff.removed_values.size()) + "):\n";
  {
    std::vector<std::string> lines;
    for (const auto& v : diff.removed_values) lines.push_back("  - " + v);
    AppendCapped(out, lines, limit);
  }

  out += "Values added (" + std::to_string(diff.added_values.size()) + "):\n";
  {
    std::vector<std::string> lines;
    for (const auto& v : diff.added_values) lines.push_back("  + " + v);
    AppendCapped(out, lines, limit);
  }

  return out;
}

// Joins up to `limit` entries of `items` with ", ", appending a "... (+N
// more)" marker when there were more. The metadata_props-value counterpart of
// ``AppendCapped``: that one writes one line per entry into a multi-line
// report, but a metadata_props value is a single flat string, so this stays
// on one line.
std::string JoinCapped(const std::vector<std::string>& items, size_t limit) {
  std::string out;
  for (size_t i = 0; i < items.size() && i < limit; ++i) {
    if (i > 0) out += ", ";
    out += items[i];
  }
  if (items.size() > limit) {
    out += ", ... (+" + std::to_string(items.size() - limit) + " more)";
  }
  return out;
}

void RecordCappedListMetadata(onnx::ModelProto& model, const std::string& key,
                              const std::vector<std::string>& items,
                              size_t limit) {
  SetMetadata(model, key + ".count", std::to_string(items.size()));
  SetMetadata(model, key, JoinCapped(items, limit));
}

// Counts top-level-graph nodes in `model_ori` that had a non-empty
// doc_string but whose matched node in `model_opt` -- same output name(s),
// the identity DiffGraphs itself matches nodes by -- carries none: either
// the node was removed/fused away entirely, or whatever pass rebuilt it
// didn't carry doc_string over (onnx-optimizer's fusion/elimination passes
// generally don't). Reported as a plain count rather than the text itself:
// doc_string is free-form prose, not a stable list of identifiers, so
// there's no meaningful capped list to show here -- just how much was lost.
static size_t CountDroppedDocStrings(const onnx::ModelProto& model_ori,
                                     const onnx::ModelProto& model_opt) {
  std::set<std::string> opt_keys_with_doc_string;
  for (const auto& node : model_opt.graph().node()) {
    if (!node.doc_string().empty()) {
      opt_keys_with_doc_string.insert(OutputKey(MakeNodeDiffEntry(node)));
    }
  }

  size_t dropped = 0;
  for (const auto& node : model_ori.graph().node()) {
    if (!node.doc_string().empty() &&
        !opt_keys_with_doc_string.count(OutputKey(MakeNodeDiffEntry(node)))) {
      ++dropped;
    }
  }
  return dropped;
}

void RecordSimplifyDiffMetadata(onnx::ModelProto& sim_model,
                                const onnx::ModelProto& model_ori,
                                size_t limit) {
  const GraphDiff diff = DiffGraphs(model_ori, sim_model);

  std::vector<std::string> removed;
  removed.reserve(diff.removed_nodes.size());
  for (const auto& n : diff.removed_nodes) removed.push_back(NodeLabel(n));

  std::vector<std::string> changed;
  changed.reserve(diff.changed_nodes.size());
  for (const auto& [before, after] : diff.changed_nodes) {
    changed.push_back(NodeLabel(before) + " -> " + NodeLabel(after));
  }

  RecordCappedListMetadata(sim_model, "onnxsim.removed_nodes", removed, limit);
  RecordCappedListMetadata(sim_model, "onnxsim.changed_nodes", changed, limit);
  RecordCappedListMetadata(sim_model, "onnxsim.removed_values",
                           diff.removed_values, limit);
  SetMetadata(sim_model, "onnxsim.dropped_doc_strings",
              std::to_string(CountDroppedDocStrings(model_ori, sim_model)));
}
