// SPDX-License-Identifier: Apache-2.0
#include "counted_loop.h"

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <stdexcept>

#include "proved_arith.h"

namespace onnxsim {
namespace {

constexpr int kMaxDepth = 8;

std::string SkipIdentity(const LoopGraph& graph, std::string name) {
  while (const auto node = graph.producer(name)) {
    if (node->op_type != "Identity" || node->inputs.size() != 1) break;
    name = node->inputs[0];
  }
  return name;
}

// Writes the values of one loop, operator first. Everything it cannot read is
// an unknown with a number of its own.
class Writer {
 public:
  explicit Writer(const LoopDescription& loop) : loop_(loop) {}

  std::string Unknown() { return "?" + std::to_string(unknowns_++); }

  // `name` before the first pass (`in_body` false) or on a pass.
  std::string Value(const std::string& name, bool in_body, int depth = 0) {
    const LoopGraph& graph = in_body ? loop_.body : loop_.outer;
    if (depth > kMaxDepth) return Unknown();
    if (const auto value = graph.constant(name)) return std::to_string(*value);
    if (in_body) {
      const auto& inputs = loop_.body_inputs;
      if (name == inputs[0]) return "i";
      const auto it = std::find(inputs.begin() + 2, inputs.end(), name);
      if (it != inputs.end()) {
        const std::size_t index = it - inputs.begin() - 2;
        carried_ = std::max(carried_, index + 1);
        return "c" + std::to_string(index);
      }
    }
    const auto node = graph.producer(name);
    if (!node) return Unknown();
    if (node->op_type == "Identity" && node->inputs.size() == 1)
      return Value(node->inputs[0], in_body, depth + 1);
    const bool add = node->op_type == "Add";
    if ((!add && node->op_type != "Sub") || node->inputs.size() != 2)
      return Unknown();
    const std::string a = Value(node->inputs[0], in_body, depth + 1);
    const std::string b = Value(node->inputs[1], in_body, depth + 1);
    return (add ? "+ " : "- ") + a + " " + b;
  }

  std::string Condition(const std::string& name, bool in_body) {
    const LoopGraph& graph = in_body ? loop_.body : loop_.outer;
    const std::string source = SkipIdentity(graph, name);
    if (in_body && source == loop_.body_inputs[1]) return "same";
    if (const auto value = graph.constant(source))
      return *value != 0 ? "true" : "false";
    const auto node = graph.producer(source);
    if (!node || node->inputs.size() != 2) return Unknown();
    const std::string& op = node->op_type;
    const bool less = op == "Less" || op == "LessOrEqual";
    if (!less && op != "Greater" && op != "GreaterOrEqual") return Unknown();
    const std::string low = Value(node->inputs[less ? 0 : 1], in_body);
    const std::string high = Value(node->inputs[less ? 1 : 0], in_body);
    const bool strict = op == "Less" || op == "Greater";
    return (strict ? "< " : "<= ") + low + " " + high;
  }

  // A line for each carried value up to the last that was written so far.
  std::string Carried() {
    std::string lines;
    for (std::size_t j = 0; j < carried_; ++j) {
      const bool given = j + 2 < loop_.inputs.size();
      const auto first = given ? loop_.outer.constant(loop_.inputs[j + 2])
                               : std::optional<int64_t>();
      lines +=
          "\n" + (first ? std::to_string(*first) : Unknown()) + ";" + Next(j);
    }
    return lines;
  }

 private:
  // Carried value `j` after a pass, if it is the one before plus a constant.
  std::string Next(std::size_t j) {
    if (j + 1 >= loop_.body_outputs.size()) return Unknown();
    const std::string& before = loop_.body_inputs[j + 2];
    const std::string itself = "c" + std::to_string(j);
    const std::string after =
        SkipIdentity(loop_.body, loop_.body_outputs[j + 1]);
    if (after == before) return itself;
    const auto node = loop_.body.producer(after);
    if (!node || node->inputs.size() != 2 ||
        (node->op_type != "Add" && node->op_type != "Sub"))
      return Unknown();
    std::string sum = node->op_type == "Add" ? "+" : "-";
    for (const std::string& operand : node->inputs) {
      if (SkipIdentity(loop_.body, operand) == before) {
        sum += " " + itself;
      } else {
        const auto value = loop_.body.constant(operand);
        sum += " " + (value ? std::to_string(*value) : Unknown());
      }
    }
    return sum;
  }

  const LoopDescription& loop_;
  std::size_t carried_ = 0;
  std::size_t unknowns_ = 0;
};

std::optional<int64_t> ReadCount(const std::string& answer) {
  if (answer == "none") return std::nullopt;
  int64_t n = 0;
  const char* end = answer.data() + answer.size();
  const auto r = std::from_chars(answer.data(), end, n);
  if (r.ec != std::errc() || r.ptr != end)
    throw std::runtime_error("unexpected trip count: " + answer);
  return n;
}

}  // namespace

std::optional<int64_t> CountTrips(const std::string& request) {
  if (const auto answer = ProvedArith(request)) return ReadCount(*answer);
  return unproved::CountTrips(request);
}

std::optional<int64_t> LoopTrips(const LoopDescription& loop) {
  if (loop.inputs.empty() || loop.body_inputs.size() < 2 ||
      loop.body_outputs.empty()) {
    return std::nullopt;
  }
  Writer writer(loop);
  const bool has_limit = !loop.inputs[0].empty();
  const auto limit = has_limit ? loop.outer.constant(loop.inputs[0])
                               : std::optional<int64_t>();
  const bool has_start = loop.inputs.size() > 1 && !loop.inputs[1].empty();
  std::string request =
      "arith trips " + (limit ? std::to_string(*limit) : "-") + "\n";
  request += has_start ? writer.Condition(loop.inputs[1], false) : "true";
  request += "\n" + writer.Condition(loop.body_outputs[0], true);
  request += writer.Carried();
  const auto trips = CountTrips(request);
  // An unknown trip count was left out. It matters unless the first condition
  // already fails, which is the only way to get no pass without one.
  if (has_limit && !limit && trips != 0) return std::nullopt;
  return trips;
}

namespace unproved {
namespace {

// Bounds that keep every value of a counter far from int64 overflow, in here
// and in the model itself: |start| and |step| up to 2^40 over 2^20 passes.
constexpr int64_t kMaxCoefficient = int64_t{1} << 40;
constexpr int64_t kMaxCountedTrips = int64_t{1} << 20;

// A value that is `start + pass * step` on the given (0-based) pass.
struct Linear {
  int64_t start = 0;
  int64_t step = 0;
};
using MaybeLinear = std::optional<Linear>;

MaybeLinear Bounded(int64_t start, int64_t step) {
  if (start < -kMaxCoefficient || start > kMaxCoefficient ||
      step < -kMaxCoefficient || step > kMaxCoefficient) {
    return std::nullopt;
  }
  return Linear{start, step};
}

std::vector<std::string> Split(const std::string& text, char at) {
  std::vector<std::string> parts(1);
  for (char c : text) {
    if (c == at)
      parts.emplace_back();
    else
      parts.back() += c;
  }
  return parts;
}

std::optional<int64_t> Number(const std::string& word) {
  int64_t n = 0;
  const char* end = word.data() + word.size();
  const auto r = std::from_chars(word.data(), end, n);
  if (r.ec != std::errc() || r.ptr != end) return std::nullopt;
  return n;
}

// By how much carried value `itself` grows on a pass that makes `next` of it.
std::optional<int64_t> Step(const std::vector<std::string>& next,
                            const std::string& itself) {
  if (next.size() == 1 && next[0] == itself) return 0;
  if (next.size() != 3) return std::nullopt;
  if (next[0] == "+" && next[1] == itself) return Number(next[2]);
  if (next[0] == "+" && next[2] == itself) return Number(next[1]);
  if (next[0] == "-" && next[1] == itself) {
    const auto step = Number(next[2]);
    if (step && Bounded(*step, 0)) return -*step;
  }
  return std::nullopt;
}

struct Trips {
  std::vector<std::string> carried;  // "FIRST;NEXT"

  // The value whose first word is `*at`, which moves past it.
  MaybeLinear Value(const std::vector<std::string>& words, std::size_t* at,
                    bool on_a_pass) const {
    const std::string& word = words.at((*at)++);
    if (word == "+" || word == "-") {
      const MaybeLinear a = Value(words, at, on_a_pass);
      const MaybeLinear b = Value(words, at, on_a_pass);
      if (!a || !b) return std::nullopt;
      return word == "+" ? Bounded(a->start + b->start, a->step + b->step)
                         : Bounded(a->start - b->start, a->step - b->step);
    }
    if (word == "i") return Linear{0, 1};
    if (word[0] == 'c') {
      const auto index = Number(word.substr(1));
      if (!on_a_pass || !index ||
          static_cast<std::size_t>(*index) >= carried.size())
        return std::nullopt;
      const auto parts = Split(carried[*index], ';');
      const auto start = Number(parts.at(0));
      const auto step = Step(Split(parts.at(1), ' '), word);
      if (!start || !step) return std::nullopt;
      return Bounded(*start, *step);
    }
    const auto number = Number(word);
    return number ? Bounded(*number, 0) : std::nullopt;
  }

  // For a comparison, a value that is negative exactly on the passes where it
  // holds. `still`: neither side ever changes.
  MaybeLinear NegativeWhileTrue(const std::string& condition, bool on_a_pass,
                                bool* still) const {
    const auto words = Split(condition, ' ');
    if (words[0] != "<" && words[0] != "<=") return std::nullopt;
    std::size_t at = 1;
    const MaybeLinear low = Value(words, &at, on_a_pass);
    const MaybeLinear high = Value(words, &at, on_a_pass);
    if (!low || !high) return std::nullopt;
    *still = low->step == 0 && high->step == 0;
    return Linear{low->start - high->start - (words[0] == "<=" ? 1 : 0),
                  low->step - high->step};
  }
};

}  // namespace

std::optional<int64_t> CountTrips(const std::string& request) {
  static const std::string kHead = "arith trips ";
  std::vector<std::string> lines = Split(request, '\n');
  if (request.compare(0, kHead.size(), kHead) != 0 || lines.size() < 3)
    throw std::invalid_argument("not a loop: " + request);
  const auto limit = Number(lines[0].substr(kHead.size()));
  const std::string start = lines[1], next = lines[2];
  const Trips loop{{lines.begin() + 3, lines.end()}};
  bool still = false;

  if (start == "false") return 0;
  if (start != "true") {
    const auto compared = loop.NegativeWhileTrue(start, false, &still);
    if (!compared) return std::nullopt;
    if (compared->start >= 0) return 0;
  }
  const auto cap = [&](int64_t n) {
    return limit ? std::min(n, std::max<int64_t>(*limit, 0)) : n;
  };
  std::optional<int64_t> until_limit;
  if (limit) until_limit = std::max<int64_t>(*limit, 0);

  if (next == "true" || next == "same") return until_limit;
  if (next == "false") return cap(1);
  const auto compared = loop.NegativeWhileTrue(next, true, &still);
  if (!compared) return std::nullopt;
  const bool few = limit && *limit <= kMaxCountedTrips;
  if (compared->start >= 0) return cap(1);
  // Never stops by itself, unless one side reaches the end of int64 first: two
  // sides that grow alike do, after enough passes.
  if (compared->step <= 0) return few || still ? until_limit : std::nullopt;
  // The first pass on which the comparison fails is the last one that runs.
  const int64_t trips =
      (-compared->start + compared->step - 1) / compared->step + 1;
  if (trips > kMaxCountedTrips && !few) return std::nullopt;
  return cap(trips);
}

}  // namespace unproved
}  // namespace onnxsim
