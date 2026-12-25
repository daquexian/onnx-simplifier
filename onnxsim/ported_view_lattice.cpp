// SPDX-License-Identifier: Apache-2.0
//
// ONNX adapter for the view-lattice core; see ported_view_lattice.h.

#include "ported_view_lattice.h"

#include <onnx/shape_inference/implementation.h>

#include <algorithm>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "json_lite.h"
#include "pass_registry.h"
#include "sym_expr.h"
#include "sym_shape_infer.h"
#include "view_lattice_core.h"

namespace onnxsim {
namespace view_lattice {

namespace {

namespace vl = onnxsim::view_lattice;

const std::set<std::string>& ViewOps() {
  static const std::set<std::string> ops = {"Transpose", "Reshape", "Squeeze",
                                            "Unsqueeze", "Flatten", "Identity",
                                            "Slice",     "Expand"};
  return ops;
}

bool IsDefaultDomain(const onnx::NodeProto& n) {
  return n.domain().empty() || n.domain() == "ai.onnx";
}

// ---- ONNX -> Sym* adapter (mirrors partial_shape_eval.cpp's seeding) -------

template <typename T>
T ReadLE(const char* p) {
  std::make_unsigned_t<T> v = 0;
  for (std::size_t i = 0; i < sizeof(T); ++i)
    v |= static_cast<std::make_unsigned_t<T>>(static_cast<unsigned char>(p[i]))
         << (8 * i);
  return static_cast<T>(v);
}

// An INT64/INT32 tensor of any rank as its row-major values.
std::optional<std::vector<std::int64_t>> IntValues(
    const onnx::TensorProto& tp) {
  if (tp.data_location() == onnx::TensorProto::EXTERNAL) return std::nullopt;
  const auto dt = tp.data_type();
  if (dt != onnx::TensorProto::INT64 && dt != onnx::TensorProto::INT32)
    return std::nullopt;
  std::vector<std::int64_t> vals;
  if (tp.has_raw_data()) {
    const std::string& raw = tp.raw_data();
    if (dt == onnx::TensorProto::INT64) {
      vals.resize(raw.size() / sizeof(std::int64_t));
      for (std::size_t i = 0; i < vals.size(); ++i)
        vals[i] = ReadLE<std::int64_t>(raw.data() + i * 8);
    } else {
      vals.resize(raw.size() / sizeof(std::int32_t));
      for (std::size_t i = 0; i < vals.size(); ++i)
        vals[i] = ReadLE<std::int32_t>(raw.data() + i * 4);
    }
  } else if (dt == onnx::TensorProto::INT64) {
    vals.assign(tp.int64_data().begin(), tp.int64_data().end());
  } else {
    vals.assign(tp.int32_data().begin(), tp.int32_data().end());
  }
  std::int64_t expect = 1;
  for (std::int64_t d : tp.dims()) expect *= d;
  if (static_cast<std::int64_t>(vals.size()) != expect) return std::nullopt;
  return vals;
}

std::optional<SymTensor> IntTensorToSymTensor(const onnx::TensorProto& tp) {
  if (tp.dims_size() > 1) return std::nullopt;
  auto vals = IntValues(tp);
  if (!vals) return std::nullopt;
  SymTensor t;
  t.scalar = tp.dims_size() == 0;
  for (std::int64_t v : *vals) t.data.emplace_back(v);
  return t;
}

SymNode ToSymNode(const onnx::NodeProto& node) {
  SymNode n;
  n.op_type = IsDefaultDomain(node) ? node.op_type() : "";
  n.input.assign(node.input().begin(), node.input().end());
  n.output.assign(node.output().begin(), node.output().end());
  for (const auto& attr : node.attribute()) {
    SymAttr a;
    a.name = attr.name();
    switch (attr.type()) {
      case onnx::AttributeProto::INT:
        a.i = attr.i();
        break;
      case onnx::AttributeProto::INTS:
        a.ints.assign(attr.ints().begin(), attr.ints().end());
        break;
      case onnx::AttributeProto::STRING:
        a.s = attr.s();
        break;
      case onnx::AttributeProto::TENSOR:
        if (auto t = IntTensorToSymTensor(attr.t())) a.t = std::move(*t);
        break;
      default:
        break;
    }
    n.attribute.push_back(std::move(a));
  }
  return n;
}

// The shape of a type; a dim_value -> literal, a dim_param -> its symbol, an
// unnamed dim -> `unnamed(i)` (a distinct fresh symbol). nullopt: rank unknown.
template <typename Fresh>
std::optional<SymShape> TypeToSymShape(const onnx::TypeProto& type,
                                       const Fresh& unnamed) {
  if (!type.has_tensor_type() || !type.tensor_type().has_shape())
    return std::nullopt;
  SymShape shape;
  int i = 0;
  for (const auto& dim : type.tensor_type().shape().dim()) {
    if (dim.has_dim_value())
      shape.emplace_back(dim.dim_value());
    else if (!dim.dim_param().empty())
      shape.push_back(SymExpr::Symbol(dim.dim_param()));
    else
      shape.push_back(SymExpr::Symbol(unnamed(i)));
    ++i;
  }
  return shape;
}

// Constants of the top-level graph: initializers (that no feed can override)
// and Constant nodes. `ints` holds the values of the integer ones.
struct Consts {
  std::set<std::string> names;
  std::map<std::string, std::vector<std::int64_t>> ints;
};

Consts CollectConsts(const onnx::GraphProto& g) {
  Consts c;
  std::set<std::string> fed;
  for (const auto& in : g.input()) fed.insert(in.name());
  for (const auto& t : g.initializer()) {
    if (fed.count(t.name())) continue;
    c.names.insert(t.name());
    if (auto v = IntValues(t)) c.ints[t.name()] = std::move(*v);
  }
  for (const auto& n : g.node()) {
    if (n.op_type() != "Constant" || !IsDefaultDomain(n) ||
        n.output_size() != 1)
      continue;
    for (const auto& a : n.attribute()) {
      if (a.name() == "value") {
        c.names.insert(n.output(0));
        if (auto v = IntValues(a.t())) c.ints[n.output(0)] = std::move(*v);
      } else if (a.name() == "value_ints") {
        c.names.insert(n.output(0));
        c.ints[n.output(0)] =
            std::vector<std::int64_t>(a.ints().begin(), a.ints().end());
      } else if (a.name() == "value_int") {
        c.names.insert(n.output(0));
        c.ints[n.output(0)] = {a.i()};
      }
    }
  }
  return c;
}

// Symbolic shapes of every tensor InferSymbolicShapes can reach, seeded from
// the ONNX-shape-inferred model's inputs / value_info / outputs and every
// initializer.
std::map<std::string, SymShape> InferSymShapes(const onnx::ModelProto& model,
                                               const Consts& consts) {
  onnx::ModelProto inferred = model;
  try {
    onnx::shape_inference::InferShapes(inferred);
  } catch (...) {
    inferred = model;  // no ONNX shapes: only what the symbolic rules derive
  }
  const onnx::GraphProto& g = inferred.graph();
  std::vector<SymNode> nodes;
  nodes.reserve(g.node_size());
  for (const auto& n : g.node()) nodes.push_back(ToSymNode(n));

  std::map<std::string, SymTensor> initializers;
  std::map<std::string, SymShape> seed;
  for (const auto& init : g.initializer()) {
    if (auto t = IntTensorToSymTensor(init))
      initializers[init.name()] = std::move(*t);
    SymShape s;
    for (std::int64_t d : init.dims()) s.emplace_back(d);
    seed[init.name()] = std::move(s);
  }
  for (const auto& node :
       nodes) {  // Constant nodes' values, as ShapeGraph::initializer
    if (node.op_type != "Constant" || node.output.size() != 1 ||
        node.output[0].empty())
      continue;
    if (initializers.count(node.output[0])) continue;
    if (const SymAttr* a = node.attr("value")) {
      if (a->t) initializers[node.output[0]] = *a->t;
    } else if (const SymAttr* a2 = node.attr("value_ints")) {
      std::vector<SymExpr> v(a2->ints.begin(), a2->ints.end());
      initializers[node.output[0]] = SymTensor::Vector(std::move(v));
    } else if (const SymAttr* a3 = node.attr("value_int")) {
      if (a3->i)
        initializers[node.output[0]] = SymTensor::Scalar(SymExpr(*a3->i));
    }
  }
  (void)consts;
  std::int64_t fresh = 0;
  auto add = [&](const onnx::ValueInfoProto& vi, bool is_input) {
    if (seed.count(vi.name())) return;
    auto s = TypeToSymShape(vi.type(), [&](int i) {
      // A graph input's unnamed dim gets a stable symbol so it can flow through
      // the rules; anywhere else it is a fresh, never-equal one.
      return is_input ? "__dyn_" + vi.name() + "_" + std::to_string(i)
                      : "__unk_" + std::to_string(fresh++);
    });
    if (s) seed[vi.name()] = std::move(*s);
  };
  for (const auto& vi : g.input()) add(vi, true);
  for (const auto& vi : g.value_info()) add(vi, false);
  for (const auto& vi : g.output()) add(vi, false);

  ShapeGraph sg;
  sg.node = std::move(nodes);
  sg.value_info = std::move(seed);
  sg.initializer = std::move(initializers);
  return InferSymbolicShapes(sg);
}

// ---- parsing a node into a core Op ----------------------------------------

struct ParsedOp {
  vl::Op op;
};

class Folder {
 public:
  Folder(const onnx::ModelProto& model, std::int64_t max_elements)
      : out_(model),
        max_elements_(max_elements),
        graph_(*out_.mutable_graph()) {}

  FoldedModel Run();

 private:
  const vl::Shape* ShapeOf(const std::string& name) const {
    auto it = shapes_.find(name);
    return it == shapes_.end() ? nullptr : &it->second;
  }
  std::optional<ParsedOp> Parse(const onnx::NodeProto& n) const;
  std::optional<ParsedOp> ParseSlice(const onnx::NodeProto& n,
                                     std::size_t rank) const;
  std::optional<vl::Shape> ExpandTarget(
      const vl::Shape& in, const std::vector<std::int64_t>& t) const;
  std::map<std::string, int> UseCounts() const;
  std::string UniqueName(const std::string& base) const;

  onnx::ModelProto out_;
  std::int64_t max_elements_;
  onnx::GraphProto& graph_;
  Consts consts_;
  std::map<std::string, vl::Shape>
      shapes_;  // usable shapes only (rank known, literal dims > 0)
  std::set<std::string> all_names_;
};

std::optional<std::vector<std::int64_t>> ConstInts(const Consts& c,
                                                   const std::string& name) {
  auto it = c.ints.find(name);
  if (it == c.ints.end()) return std::nullopt;
  return it->second;
}

std::optional<vl::Shape> Folder::ExpandTarget(
    const vl::Shape& in, const std::vector<std::int64_t>& t) const {
  const std::size_t rank = std::max(in.size(), t.size());
  vl::Shape out(rank);
  for (std::size_t i = 0; i < rank; ++i) {
    const std::size_t from_end = rank - 1 - i;
    const std::optional<SymExpr> d =
        from_end < in.size()
            ? std::optional<SymExpr>(in[in.size() - 1 - from_end])
            : std::nullopt;
    const std::optional<std::int64_t> tv =
        from_end < t.size()
            ? std::optional<std::int64_t>(t[t.size() - 1 - from_end])
            : std::nullopt;
    if (tv && *tv <= 0) return std::nullopt;
    if (!tv || *tv == 1) {
      out[i] = d ? *d : SymExpr(1);
    } else if (!d || vl::IsLiteral(*d, 1) || vl::SymEq(*d, SymExpr(*tv))) {
      out[i] = SymExpr(*tv);
    } else {
      return std::nullopt;  // would need the symbolic dim to be 1 or equal to
                            // *tv
    }
  }
  return out;
}

std::optional<ParsedOp> Folder::ParseSlice(const onnx::NodeProto& n,
                                           std::size_t rank) const {
  std::vector<std::int64_t> starts, ends, axes, steps;
  if (n.input_size() == 1) {  // opset < 10: attributes
    bool have_axes = false;
    for (const auto& a : n.attribute()) {
      if (a.name() == "starts") starts.assign(a.ints().begin(), a.ints().end());
      if (a.name() == "ends") ends.assign(a.ints().begin(), a.ints().end());
      if (a.name() == "axes") {
        axes.assign(a.ints().begin(), a.ints().end());
        have_axes = true;
      }
    }
    if (!have_axes)
      for (std::size_t i = 0; i < starts.size(); ++i)
        axes.push_back(static_cast<std::int64_t>(i));
    steps.assign(starts.size(), 1);
  } else {
    std::vector<std::string> names(n.input().begin(), n.input().end());
    names.resize(std::max<std::size_t>(5, names.size()));
    for (std::size_t k = 1; k < 5; ++k)
      if (!names[k].empty() && !consts_.ints.count(names[k]))
        return std::nullopt;
    if (names[1].empty() || names[2].empty()) return std::nullopt;
    starts = consts_.ints.at(names[1]);
    ends = consts_.ints.at(names[2]);
    if (!names[3].empty()) {
      axes = consts_.ints.at(names[3]);
    } else {
      for (std::size_t i = 0; i < starts.size(); ++i)
        axes.push_back(static_cast<std::int64_t>(i));
    }
    steps = names[4].empty() ? std::vector<std::int64_t>(starts.size(), 1)
                             : consts_.ints.at(names[4]);
  }
  if (starts.size() != ends.size() || starts.size() != axes.size() ||
      starts.size() != steps.size())
    return std::nullopt;
  std::vector<vl::SliceAxis> spec;
  std::set<std::int64_t> seen;
  for (std::size_t i = 0; i < starts.size(); ++i) {
    if (steps[i] == 0) return std::nullopt;
    std::int64_t a = axes[i];
    if (a < 0) a += static_cast<std::int64_t>(rank);
    if (a < 0 || a >= static_cast<std::int64_t>(rank) || !seen.insert(a).second)
      return std::nullopt;
    spec.push_back({a, starts[i], ends[i], steps[i]});
  }
  return ParsedOp{vl::Op::Slice(std::move(spec))};
}

std::optional<ParsedOp> Folder::Parse(const onnx::NodeProto& n) const {
  if (!ViewOps().count(n.op_type()) || !IsDefaultDomain(n) ||
      n.input_size() < 1 || n.input(0).empty() || n.output_size() != 1)
    return std::nullopt;
  const vl::Shape* in = ShapeOf(n.input(0));
  const vl::Shape* out = ShapeOf(n.output(0));
  if (!in || !out) return std::nullopt;
  const std::string& t = n.op_type();
  if (t == "Identity") return ParsedOp{vl::Op::Identity()};
  if (t == "Transpose") {
    std::vector<std::int64_t> perm;
    bool have = false;
    for (const auto& a : n.attribute())
      if (a.name() == "perm") {
        perm.assign(a.ints().begin(), a.ints().end());
        have = true;
      }
    if (!have)
      for (std::size_t i = in->size(); i-- > 0;)
        perm.push_back(static_cast<std::int64_t>(i));
    if (perm.size() != in->size()) return std::nullopt;
    return ParsedOp{vl::Op::Transpose(std::move(perm))};
  }
  if (t == "Reshape" || t == "Squeeze" || t == "Unsqueeze" || t == "Flatten") {
    // Row-major flat order is preserved, so the inferred output shape is the
    // whole semantics; the shape/axes operand only has to be a constant.
    if (t != "Flatten" && n.input_size() > 1 &&
        !consts_.names.count(n.input(1)))
      return std::nullopt;
    if (t == "Reshape" && n.input_size() < 2) return std::nullopt;
    if (t == "Squeeze") {
      bool has_axes = n.input_size() > 1;
      for (const auto& a : n.attribute()) has_axes |= a.name() == "axes";
      // Without axes Squeeze drops every run-time size-1 dim; a symbolic dim
      // might be one, so the inferred shape is not trustworthy.
      if (!has_axes)
        for (const auto& d : *in)
          if (!vl::AsInt(d)) return std::nullopt;
    }
    return ParsedOp{vl::Op::Reshape(*out)};
  }
  if (t == "Expand") {
    if (n.input_size() < 2) return std::nullopt;
    auto tv = ConstInts(consts_, n.input(1));
    if (!tv) return std::nullopt;
    auto target = ExpandTarget(*in, *tv);
    if (!target) return std::nullopt;
    return ParsedOp{vl::Op::Expand(std::move(*target))};
  }
  return ParseSlice(n, in->size());
}

// References to each name by node inputs (including inside subgraphs) and graph
// outputs.
void CountUses(const onnx::GraphProto& g, std::map<std::string, int>& counts) {
  for (const auto& n : g.node()) {
    for (const auto& i : n.input())
      if (!i.empty()) ++counts[i];
    for (const auto& a : n.attribute()) {
      if (a.type() == onnx::AttributeProto::GRAPH) CountUses(a.g(), counts);
      if (a.type() == onnx::AttributeProto::GRAPHS)
        for (const auto& sub : a.graphs()) CountUses(sub, counts);
    }
  }
  for (const auto& o : g.output())
    if (!o.name().empty()) ++counts[o.name()];
}

std::map<std::string, int> Folder::UseCounts() const {
  std::map<std::string, int> c;
  CountUses(graph_, c);
  return c;
}

std::string Folder::UniqueName(const std::string& base) const {
  std::string name = base;
  for (int i = 0; all_names_.count(name); ++i)
    name = base + "_" + std::to_string(i);
  return name;
}

onnx::TensorProto Int64Vector(const std::string& name,
                              const std::vector<std::int64_t>& v) {
  onnx::TensorProto t;
  t.set_name(name);
  t.set_data_type(onnx::TensorProto::INT64);
  t.add_dims(static_cast<std::int64_t>(v.size()));
  for (std::int64_t x : v) t.add_int64_data(x);
  return t;
}

// The inferred shape of the chain's output must have the derived rank, and
// agree wherever both dims are literal.
bool InferredShapeAgrees(const vl::Shape& inferred, const vl::Shape& derived) {
  if (inferred.size() != derived.size()) return false;
  for (std::size_t i = 0; i < inferred.size(); ++i) {
    auto a = vl::AsInt(inferred[i]);
    auto b = vl::AsInt(derived[i]);
    if (a && b && *a != *b) return false;
  }
  return true;
}

bool HasZero(const std::vector<std::int64_t>& v) {
  return std::find(v.begin(), v.end(), 0) != v.end();
}

FoldedModel Folder::Run() {
  FoldedModel result;
  consts_ = CollectConsts(graph_);
  for (const auto& [name, s] : InferSymShapes(out_, consts_)) {
    bool ok = true;
    for (const auto& d : s)
      if (auto v = vl::AsInt(d); v && *v <= 0) ok = false;
    if (ok) shapes_[name] = s;
  }
  for (const auto& n : graph_.node()) {
    for (const auto& i : n.input()) all_names_.insert(i);
    for (const auto& o : n.output()) all_names_.insert(o);
  }
  for (const auto& t : graph_.initializer()) all_names_.insert(t.name());

  std::vector<onnx::NodeProto> nodes(graph_.node().begin(),
                                     graph_.node().end());
  std::map<std::string, int> counts = UseCounts();
  std::unordered_map<std::string, std::vector<std::size_t>> consumer_of;
  std::vector<std::optional<ParsedOp>> parsed(nodes.size());
  for (std::size_t i = 0; i < nodes.size(); ++i) {
    parsed[i] = Parse(nodes[i]);
    if (ViewOps().count(nodes[i].op_type()) && nodes[i].input_size() > 0 &&
        !nodes[i].input(0).empty())
      consumer_of[nodes[i].input(0)].push_back(i);
  }

  std::vector<std::vector<std::size_t>> chains;
  std::vector<bool> taken(nodes.size(), false);
  for (std::size_t i = 0; i < nodes.size(); ++i) {
    if (taken[i] || !parsed[i]) continue;
    std::vector<std::size_t> chain = {i};
    while (true) {
      const std::string& o = nodes[chain.back()].output(0);
      auto it = consumer_of.find(o);
      const std::size_t nn = it == consumer_of.end() ? 0 : it->second.size();
      if (counts[o] != 1 || nn != 1 || taken[it->second[0]] ||
          !parsed[it->second[0]])
        break;
      chain.push_back(it->second[0]);
    }
    for (std::size_t k : chain) taken[k] = true;
    chains.push_back(std::move(chain));
  }

  std::map<std::size_t, onnx::NodeProto>
      replace;  // position of last node -> new node
  std::set<std::size_t> drop;
  std::vector<onnx::TensorProto> new_inits;
  for (const auto& chain : chains) {
    ChainReport rep;
    for (std::size_t i : chain) {
      rep.nodes.push_back(nodes[i].name().empty()
                              ? nodes[i].op_type() + "_" + std::to_string(i)
                              : nodes[i].name());
      rep.ops.push_back(nodes[i].op_type());
    }
    const std::string x = nodes[chain.front()].input(0);
    const std::string y = nodes[chain.back()].output(0);
    std::vector<vl::Op> ops;
    for (std::size_t i : chain) ops.push_back(parsed[i]->op);
    const vl::Shape& in_shape = shapes_.at(x);
    // The output shape is derived from the composition itself:
    // InferSymbolicShapes gives a fresh symbol to the output of a Slice over a
    // symbolic axis, so the inferred shape of y can be less precise than what
    // the views compute. It is only used as a sanity check where both it and
    // the derived dim are literal.
    vl::FoldResult fr = vl::FoldChain(ops, in_shape, nullptr, max_elements_);
    if (fr.outcome != vl::Outcome::kSkipped &&
        !InferredShapeAgrees(shapes_.at(y), fr.out_shape))
      fr = vl::FoldResult{};
    const vl::Shape out_shape = fr.out_shape;
    rep.kind = vl::OutcomeName(fr.outcome);

    std::optional<onnx::NodeProto> repl;
    if (fr.outcome == vl::Outcome::kIdentity &&
        !(chain.size() == 1 && rep.ops[0] == "Identity")) {
      onnx::NodeProto nd;
      nd.set_op_type("Identity");
      nd.add_input(x);
      nd.add_output(y);
      nd.set_name(UniqueName(y + "_view_identity"));
      repl = std::move(nd);
    } else if (fr.outcome == vl::Outcome::kTranspose && chain.size() > 1) {
      onnx::NodeProto nd;
      nd.set_op_type("Transpose");
      nd.add_input(x);
      nd.add_output(y);
      nd.set_name(UniqueName(y + "_view_transpose"));
      auto* a = nd.add_attribute();
      a->set_name("perm");
      a->set_type(onnx::AttributeProto::INTS);
      for (std::int64_t p : fr.perm) a->add_ints(p);
      repl = std::move(nd);
    } else if (fr.outcome == vl::Outcome::kReshape && chain.size() > 1) {
      std::string shape_name;
      const auto lits = vl::AsInts(out_shape);
      const onnx::NodeProto& last = nodes[chain.back()];
      if (lits) {
        shape_name = UniqueName(y + "_view_shape");
        new_inits.push_back(Int64Vector(shape_name, *lits));
        all_names_.insert(shape_name);
      } else {
        // The last Reshape's own constant operand, if it means the same thing
        // from x: no 0 entries (those copy dims of ITS input) unless allowzero.
        bool allowzero = false;
        for (const auto& a : last.attribute())
          if (a.name() == "allowzero") allowzero = a.i() != 0;
        std::optional<std::vector<std::int64_t>> lv;
        if (last.op_type() == "Reshape" && last.input_size() > 1)
          lv = ConstInts(consts_, last.input(1));
        if (lv && (allowzero || !HasZero(*lv))) {
          shape_name = last.input(1);
        } else {
          std::size_t nonlit = 0;
          std::vector<std::int64_t> v;
          for (const auto& d : out_shape) {
            if (auto i = vl::AsInt(d)) {
              v.push_back(*i);
            } else {
              v.push_back(-1);
              ++nonlit;
            }
          }
          if (nonlit > 1) {
            // Several dynamic dims: a dim that sits at the same position with
            // the same symbolic value in x can be spelled 0 ("copy from the
            // input").
            nonlit = 0;
            for (std::size_t j = 0; j < out_shape.size(); ++j) {
              if (v[j] != -1) continue;
              if (j < in_shape.size() && vl::SymEq(in_shape[j], out_shape[j]))
                v[j] = 0;
              else
                ++nonlit;
            }
          }
          if (nonlit <= 1) {
            shape_name = UniqueName(y + "_view_shape");
            new_inits.push_back(Int64Vector(shape_name, v));
            all_names_.insert(shape_name);
          } else {
            rep.note =
                "output shape has several dynamic dims and no reusable "
                "constant shape operand or positional match";
          }
        }
      }
      if (!shape_name.empty()) {
        onnx::NodeProto nd;
        nd.set_op_type("Reshape");
        nd.add_input(x);
        nd.add_input(shape_name);
        nd.add_output(y);
        nd.set_name(UniqueName(y + "_view_reshape"));
        repl = std::move(nd);
      }
    }
    rep.replaced = repl.has_value();
    result.chains.push_back(std::move(rep));
    if (repl) {
      replace[chain.back()] = std::move(*repl);
      drop.insert(chain.begin(), chain.end());
    }
  }

  if (replace.empty()) {
    result.model = std::move(out_);
    return result;
  }

  std::set<std::string> dead;
  std::set<std::string> removed_inputs;
  for (std::size_t i : drop) {
    dead.insert(nodes[i].output(0));
    for (int k = 1; k < nodes[i].input_size(); ++k)
      if (!nodes[i].input(k).empty()) removed_inputs.insert(nodes[i].input(k));
  }
  for (const auto& [pos, nd] : replace) dead.erase(nd.output(0));

  graph_.clear_node();
  for (std::size_t i = 0; i < nodes.size(); ++i) {
    auto it = replace.find(i);
    if (it != replace.end())
      *graph_.add_node() = it->second;
    else if (!drop.count(i))
      *graph_.add_node() = nodes[i];
  }
  for (auto& t : new_inits) *graph_.add_initializer() = std::move(t);

  std::vector<onnx::ValueInfoProto> vis(graph_.value_info().begin(),
                                        graph_.value_info().end());
  graph_.clear_value_info();
  for (auto& vi : vis)
    if (!dead.count(vi.name())) *graph_.add_value_info() = std::move(vi);

  std::map<std::string, int> still;
  CountUses(graph_, still);
  std::vector<onnx::TensorProto> keep;
  for (const auto& t : graph_.initializer())
    if (!(removed_inputs.count(t.name()) && !still[t.name()]))
      keep.push_back(t);
  graph_.clear_initializer();
  for (auto& t : keep) *graph_.add_initializer() = std::move(t);

  result.model = std::move(out_);
  return result;
}

json::Value StrList(const std::vector<std::string>& v) {
  std::vector<json::Value> out;
  for (const auto& s : v) out.push_back(json::Value::String(s));
  return json::Value::Array(std::move(out));
}

}  // namespace

FoldedModel FoldViewChains(const onnx::ModelProto& model,
                           std::int64_t max_elements) {
  return Folder(model, max_elements).Run();
}

}  // namespace view_lattice

void RegisterViewLatticePasses() {
  PassInfo p;
  p.name = "fold_view_chains";
  p.category = "transform";
  p.description =
      "Folds chains of layout ops (Transpose, Reshape, Squeeze, Unsqueeze, "
      "Flatten, Identity, Slice, "
      "Expand) whose composition is an identity, a plain Reshape or a single "
      "Transpose, by composing them "
      "as strided views over symbolic (dynamic-shape) dims. A symbolic dim is "
      "assumed >= 1. Chains whose "
      "folding would need an ordering of symbolic values, or a copying Reshape "
      "on a dynamic tensor, are "
      "skipped. info: {chains: [{nodes, ops, kind, replaced, note}]}, one "
      "entry per chain examined, kind "
      "one of identity / reshape / transpose / irreducible / skipped. Port of "
      "onnxsim/view_lattice.py "
      "fold_view_chains.";
  p.options = {OptInt("max_elements", std::int64_t(1) << 22,
                      "cap on the index arrays built for a copying Reshape of "
                      "a fully static chain")};
  p.run = [](const PassArgs& a) {
    auto r = view_lattice::FoldViewChains(a.model(0), a.GetInt("max_elements"));
    PassResult out;
    out.model = std::move(r.model);
    std::vector<json::Value> chains;
    for (const auto& c : r.chains) {
      chains.push_back(json::Value::Object({
          {"nodes", view_lattice::StrList(c.nodes)},
          {"ops", view_lattice::StrList(c.ops)},
          {"kind", json::Value::String(c.kind)},
          {"replaced", json::Value::Bool(c.replaced)},
          {"note", json::Value::String(c.note)},
      }));
    }
    out.info.MutableObject()["chains"] = json::Value::Array(std::move(chains));
    return out;
  };
  RegisterPass(std::move(p));
}

}  // namespace onnxsim
