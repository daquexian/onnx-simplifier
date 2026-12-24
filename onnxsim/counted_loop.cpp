// SPDX-License-Identifier: Apache-2.0
#include "counted_loop.h"

#include <algorithm>

namespace onnxsim {
namespace {

// Bounds that keep every value of a counter far from int64 overflow, in here
// and in the model itself: |start| and |step| below 2^40 over 2^20 passes.
constexpr int64_t kMaxCoefficient = int64_t{1} << 40;
constexpr int64_t kMaxCountedTrips = int64_t{1} << 20;
constexpr int kMaxDepth = 8;

// A value that is `start + pass * step` on the given (0-based) pass.
struct Linear {
  int64_t start = 0;
  int64_t step = 0;
};

std::optional<Linear> Bounded(int64_t start, int64_t step) {
  if (start < -kMaxCoefficient || start > kMaxCoefficient ||
      step < -kMaxCoefficient || step > kMaxCoefficient) {
    return std::nullopt;
  }
  return Linear{start, step};
}

std::string SkipIdentity(const LoopGraph& graph, std::string name) {
  while (const auto node = graph.producer(name)) {
    if (node->op_type != "Identity" || node->inputs.size() != 1) break;
    name = node->inputs[0];
  }
  return name;
}

// By how much carried value `index` grows per pass, if by a constant.
std::optional<int64_t> CarriedStep(const LoopDescription& loop,
                                   std::size_t index) {
  if (index + 1 >= loop.body_outputs.size()) return std::nullopt;
  const std::string& before = loop.body_inputs[index + 2];
  const std::string after =
      SkipIdentity(loop.body, loop.body_outputs[index + 1]);
  if (after == before) return 0;
  const auto node = loop.body.producer(after);
  if (!node || node->inputs.size() != 2) return std::nullopt;
  const std::string& a = node->inputs[0];
  const std::string& b = node->inputs[1];
  if (node->op_type == "Add") {
    if (SkipIdentity(loop.body, a) == before) return loop.body.constant(b);
    if (SkipIdentity(loop.body, b) == before) return loop.body.constant(a);
  }
  if (node->op_type == "Sub" && SkipIdentity(loop.body, a) == before) {
    const auto step = loop.body.constant(b);
    if (step && *step <= kMaxCoefficient && *step >= -kMaxCoefficient) {
      return -*step;
    }
  }
  return std::nullopt;
}

// `name` as a linear function of the pass. `loop` is null in the outer graph,
// where nothing changes from pass to pass.
std::optional<Linear> AsLinear(const LoopGraph& graph,
                               const LoopDescription* loop,
                               const std::string& name, int depth = 0) {
  if (depth > kMaxDepth) return std::nullopt;
  if (const auto value = graph.constant(name)) return Bounded(*value, 0);
  if (loop != nullptr) {
    const auto& inputs = loop->body_inputs;
    if (name == inputs[0]) return Linear{0, 1};
    for (std::size_t i = 2; i < inputs.size(); ++i) {
      if (name != inputs[i]) continue;
      if (i >= loop->inputs.size()) return std::nullopt;
      const auto start = loop->outer.constant(loop->inputs[i]);
      const auto step = CarriedStep(*loop, i - 2);
      if (!start || !step) return std::nullopt;
      return Bounded(*start, *step);
    }
  }
  const auto node = graph.producer(name);
  if (!node) return std::nullopt;
  if (node->op_type == "Identity" && node->inputs.size() == 1) {
    return AsLinear(graph, loop, node->inputs[0], depth + 1);
  }
  if ((node->op_type != "Add" && node->op_type != "Sub") ||
      node->inputs.size() != 2) {
    return std::nullopt;
  }
  const auto a = AsLinear(graph, loop, node->inputs[0], depth + 1);
  if (!a) return std::nullopt;
  const auto b = AsLinear(graph, loop, node->inputs[1], depth + 1);
  if (!b) return std::nullopt;
  return node->op_type == "Add"
             ? Bounded(a->start + b->start, a->step + b->step)
             : Bounded(a->start - b->start, a->step - b->step);
}

// The comparison that produces `name`, as a value that is negative exactly on
// the passes where the comparison holds.
std::optional<Linear> NegativeWhileTrue(const LoopGraph& graph,
                                        const LoopDescription* loop,
                                        const std::string& name) {
  const auto node = graph.producer(SkipIdentity(graph, name));
  if (!node || node->inputs.size() != 2) return std::nullopt;
  const std::string& op = node->op_type;
  const bool less = op == "Less" || op == "LessOrEqual";
  if (!less && op != "Greater" && op != "GreaterOrEqual") return std::nullopt;
  const auto low = AsLinear(graph, loop, node->inputs[less ? 0 : 1]);
  if (!low) return std::nullopt;
  const auto high = AsLinear(graph, loop, node->inputs[less ? 1 : 0]);
  if (!high) return std::nullopt;
  const int64_t or_equal = op == "Less" || op == "Greater" ? 0 : 1;
  return Bounded(low->start - high->start - or_equal, low->step - high->step);
}

}  // namespace

std::optional<int64_t> LoopTrips(const LoopDescription& loop) {
  if (loop.inputs.empty() || loop.body_inputs.size() < 2 ||
      loop.body_outputs.empty()) {
    return std::nullopt;
  }

  // The condition before the first pass.
  if (loop.inputs.size() > 1 && !loop.inputs[1].empty()) {
    if (const auto start = loop.outer.constant(loop.inputs[1])) {
      if (*start == 0) return 0;
    } else {
      const auto compared =
          NegativeWhileTrue(loop.outer, nullptr, loop.inputs[1]);
      if (!compared) return std::nullopt;
      if (compared->start >= 0) return 0;
    }
  }

  const bool has_limit = !loop.inputs[0].empty();
  std::optional<int64_t> limit;
  if (has_limit) {
    limit = loop.outer.constant(loop.inputs[0]);
    if (!limit) return std::nullopt;
    limit = std::max<int64_t>(*limit, 0);
  }

  // The condition for going on after each pass.
  const std::string go_on = SkipIdentity(loop.body, loop.body_outputs[0]);
  if (go_on == loop.body_inputs[1]) return limit;
  if (const auto value = loop.body.constant(go_on)) {
    if (*value != 0) return limit;
    return has_limit ? std::min<int64_t>(*limit, 1) : 1;
  }
  const auto compared = NegativeWhileTrue(loop.body, &loop, go_on);
  if (!compared) return std::nullopt;
  const bool limit_is_small = has_limit && *limit <= kMaxCountedTrips;
  int64_t trips = 1;
  if (compared->start < 0) {
    if (compared->step <= 0) {  // never stops by itself
      return compared->step == 0 || limit_is_small ? limit : std::nullopt;
    }
    // The first pass on which the comparison fails is the last one that runs.
    const int64_t gap = -compared->start;
    trips = (gap + compared->step - 1) / compared->step + 1;
  }
  if (trips > kMaxCountedTrips && !limit_is_small) return std::nullopt;
  return has_limit ? std::min(trips, *limit) : trips;
}

}  // namespace onnxsim
