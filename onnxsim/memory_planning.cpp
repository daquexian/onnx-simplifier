#include "memory_planning.h"

#include <algorithm>
#include <set>

#include "arena.h"

namespace onnxsim {

namespace {

// Ops whose ONNX semantics guarantee a single output that is strictly
// shape- and dtype-identical to their first input, computed purely
// elementwise (output[i] depends only on input[i]) -- so an executor can
// always compute the output by overwriting the input's own storage in
// place, with no numerical difference from writing to a separate buffer.
// This is a curated allowlist, not a schema query (nothing here parses
// attributes or checks the actual input/output types), so it deliberately
// excludes anything with an exception -- e.g. not "Transpose", whose output
// (unless the permutation happens to be the identity, which nothing here
// checks) physically reorders elements rather than computing the same
// index in place.
bool IsInPlaceSafeOp(const std::string& op_type) {
  static const std::set<std::string> kSafeOps = {
      "Relu",     "Sigmoid",  "Tanh",        "LeakyRelu",  "Elu",      "Selu",
      "Softplus", "Softsign", "HardSigmoid", "Clip",       "Neg",      "Abs",
      "Sqrt",     "Exp",      "Log",         "Reciprocal", "Identity", "Erf",
      "Celu",     "Round",    "Ceil",        "Floor",      "Sign",
  };
  return kSafeOps.count(op_type) > 0;
}

// Ops that reinterpret their first input's element sequence under a
// different shape without moving any bytes -- ONNX requires row-major/
// C-contiguous tensor layout, and none of these ops permute element order
// (they only regroup, split, or insert/remove size-1 dimensions), so their
// output is byte-for-byte identical to their input whenever the sizes
// TensorBytes() reports actually agree (checked the same as every other
// candidate, at the call site). This is a *stronger* guarantee than
// IsInPlaceSafeOp's "safe to compute in place" -- these ops need no
// computation at all, the output is a pure view -- but it is folded into
// the same aliasing pass since the resulting placement is
// identical: one shared slot for input and output alike. Not "Transpose"
// (see IsInPlaceSafeOp) or "Expand"/"Tile" (which do move/duplicate bytes).
bool IsViewOp(const std::string& op_type) {
  static const std::set<std::string> kViewOps = {
      "Reshape",
      "Flatten",
      "Squeeze",
      "Unsqueeze",
  };
  return kViewOps.count(op_type) > 0;
}

// Elementwise *binary* ops whose ONNX semantics compute output[i] purely from
// (input0[i], input1[i]) -- so, absent broadcasting (checked separately: the
// candidate operand's byte size must equal the output's), an executor can
// compute the output by overwriting either operand's own storage in place,
// same as IsInPlaceSafeOp's unary allowlist but with two candidate operands
// instead of one. A curated allowlist for the same reason as the unary one:
// nothing here parses attributes or checks broadcast shapes itself, so it
// only lists ops that are unconditionally elementwise-safe when the shapes
// already match.
bool IsInPlaceSafeBinaryOp(const std::string& op_type) {
  static const std::set<std::string> kSafeBinaryOps = {
      "Add", "Sub", "Mul", "Div", "Max", "Min", "And", "Or", "Xor", "Mod",
  };
  return kSafeBinaryOps.count(op_type) > 0;
}

}  // namespace

MemoryPlan ComputeActivationMemoryPlan(const GraphView& graph,
                                       bool attention_tiled) {
  MemoryPlan plan;

  const std::set<std::string> weights(graph.initializers.begin(),
                                      graph.initializers.end());
  const std::set<std::string> graph_inputs(graph.inputs.begin(),
                                           graph.inputs.end());
  const std::set<std::string> graph_outputs(graph.outputs.begin(),
                                            graph.outputs.end());

  // Last node index consuming each tensor; a graph output is "consumed" at
  // `end` so it stays live through the whole pass -- the same liveness
  // convention PeakMemoryFootprint uses (model_metrics.cpp).
  const int end = static_cast<int>(graph.nodes.size());
  std::map<std::string, int> last_use;
  for (int i = 0; i < end; ++i) {
    for (const std::string& name : NamesRead(graph.nodes[i]))
      last_use[name] = i;
  }
  for (const std::string& out : graph.outputs) last_use[out] = end;

  // Producer node index of each non-weight tensor: -1 for a graph input
  // (available before node 0), else the index of the node that outputs it.
  std::map<std::string, int> produced_at;
  for (const std::string& in : graph.inputs) {
    if (weights.find(in) == weights.end()) produced_at[in] = -1;
  }
  for (int i = 0; i < end; ++i) {
    for (const std::string& name : graph.nodes[i].outputs) {
      if (!name.empty() && weights.find(name) == weights.end()) {
        produced_at[name] = i;
      }
    }
  }

  // How many (node, input-slot) pairs consume each tensor across the whole
  // graph, a tensor that a node's subgraphs read counting as one more -- the
  // in-place-aliasing pass below only aliases a tensor whose sole consumer is
  // the one candidate node.
  std::map<std::string, int> consumer_count;
  for (const NodeView& node : graph.nodes) {
    const std::set<std::string> direct(node.inputs.begin(), node.inputs.end());
    for (const std::string& name : node.inputs) {
      if (!name.empty()) ++consumer_count[name];
    }
    if (node.subgraphs.empty()) continue;
    for (const std::string& name : NamesRead(node)) {
      if (!direct.count(name)) ++consumer_count[name];
    }
  }

  // Whether the node that writes `out0` may write it over `cand`:
  //   * not a weight, a graph input, or a declared graph output (an
  //     externally-owned buffer, or one the caller reads only after the
  //     whole graph finishes, so overwriting it mid-run would be observed
  //     as corruption rather than reused space);
  //   * consumed exactly once, by this node.
  // PlaceInArena checks the rest: `cand` is not read later, and both have the
  // same size, which also rules out an operand that is broadcast.
  const auto is_alias_eligible = [&](const std::string& cand) {
    if (cand.empty() || weights.count(cand) || graph_inputs.count(cand) ||
        graph_outputs.count(cand)) {
      return false;
    }
    const auto cit = consumer_count.find(cand);
    return cit != consumer_count.end() && cit->second == 1;
  };

  // The operands a node could compute its output over, the preferred one
  // first: input[0] of a safe unary op or a view (see IsInPlaceSafeOp and
  // IsViewOp), either input of a safe binary one (IsInPlaceSafeBinaryOp). At
  // most one is taken. A chain of such nodes needs a single slot.
  const auto donors = [&](const NodeView& node) {
    std::vector<std::string> names;
    std::size_t operands = 0;
    if (IsInPlaceSafeOp(node.op_type) || IsViewOp(node.op_type)) {
      operands = 1;
    } else if (IsInPlaceSafeBinaryOp(node.op_type) && node.inputs.size() == 2) {
      operands = 2;
    }
    if (node.outputs.size() != 1) return names;
    for (std::size_t k = 0; k < std::min(operands, node.inputs.size()); ++k) {
      if (is_alias_eligible(node.inputs[k])) names.push_back(node.inputs[k]);
    }
    return names;
  };

  // One request per plannable tensor, in the order they are produced, with
  // everything unplannable going to `unplanned`. An unconsumed intermediate
  // (no `last_use` entry, not a graph output) defaults to staying live
  // through `end`, the same "never freed" fallback the live-set walk behind
  // PeakMemoryFootprint implicitly applies to it. `naive_bytes` is summed per
  // tensor: it is the no-optimization-at-all baseline.
  std::vector<ArenaTensor> requests;
  std::vector<std::string> names;  // of the first requests
  std::map<std::string, std::size_t> index;
  std::vector<std::pair<int, std::string>> in_order;
  for (const auto& [name, start] : produced_at)
    in_order.push_back({start, name});
  std::sort(in_order.begin(), in_order.end());
  for (const auto& [start, name] : in_order) {
    const auto bytes = TensorBytes(name, graph.shapes, graph.dtypes);
    if (!bytes || bytes->is_symbolic()) {
      plan.unplanned.push_back(name);
      continue;
    }
    const auto it = last_use.find(name);
    const int last = it == last_use.end() ? end : it->second;
    plan.naive_bytes += bytes->to_int();
    ArenaTensor request{bytes->to_int(), start, last, {}};
    if (start >= 0) {
      for (const std::string& donor : donors(graph.nodes[start])) {
        const auto found = index.find(donor);
        if (found != index.end()) request.donors.push_back(found->second);
      }
    }
    index[name] = requests.size();
    names.push_back(name);
    requests.push_back(std::move(request));
  }
  std::sort(plan.unplanned.begin(), plan.unplanned.end());

  // Control-flow subgraphs (If/Loop/Scan bodies): each is planned
  // independently, in its own arena starting at offset 0 (see the header's
  // `subgraph_plans` doc), and the owning graph reserves room for it in its
  // *own* arena for the span the owning node executes -- a synthetic
  // interval, [i, i], sized to the sum of that node's subgraphs' arena_bytes
  // (every subgraph counted, mirroring PeakMemoryFootprint's conservative
  // "add every subgraph's peak" convention even though e.g. only one of an
  // If's two branches actually runs). It is placed exactly like a tensor that
  // is alive at node i only, so it avoids everything live while node i runs,
  // but it is not a real tensor: never eligible for aliasing, and never given
  // an entry in `plan.offsets`.
  for (int i = 0; i < end; ++i) {
    const NodeView& node = graph.nodes[i];
    if (node.subgraphs.empty()) continue;

    std::string key_base;
    for (const std::string& out : node.outputs) {
      if (!out.empty()) {
        key_base = out;
        break;
      }
    }
    if (key_base.empty()) key_base = "#node" + std::to_string(i);

    int64_t reserved = 0;
    for (std::size_t s = 0; s < node.subgraphs.size(); ++s) {
      MemoryPlan sub_plan =
          ComputeActivationMemoryPlan(node.subgraphs[s], attention_tiled);
      reserved += sub_plan.arena_bytes;
      plan.subgraph_plans[key_base + "#" + std::to_string(s)] =
          std::move(sub_plan);
    }
    if (reserved <= 0) continue;

    plan.subgraph_reserved_bytes += reserved;
    requests.push_back({reserved, i, i, {}});
  }

  // Materializing attention (attention_tiled == false): each attention node
  // holds its S x S score matrix as transient workspace while it runs. Like
  // the subgraph reservation above, this is a synthetic [i, i] interval -- not
  // a tensor, never aliased, never in `offsets` -- that is kept disjoint from
  // everything live at node i. Attention nodes with an unknown or
  // symbolic score size contribute nothing (the same best-effort rule as the
  // Python footprint). The tiled default skips this loop entirely.
  if (!attention_tiled) {
    for (int i = 0; i < end; ++i) {
      const SymExpr& score = graph.nodes[i].attention_score_bytes;
      if (score.is_symbolic() || score.to_int() <= 0) continue;
      requests.push_back({score.to_int(), i, i, {}});
    }
  }

  // Greedy best fit, the largest first -- the standard greedy-by-size
  // heuristic, which is what makes this "fragmentation-aware" rather than a
  // naive bump allocator. An aliased tensor and the value(s) it shares storage
  // with all report the identical (offset, size).
  const Arena arena = PlaceInArena(requests);
  plan.arena_bytes = arena.bytes;
  for (std::size_t k = 0; k < names.size(); ++k)
    plan.offsets[names[k]] = {arena.offsets[k], requests[k].size};

  return plan;
}

}  // namespace onnxsim
