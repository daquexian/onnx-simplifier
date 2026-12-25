// Self-contained tests for LoopTrips. Compile & run:
//   g++ -std=c++20 counted_loop.cpp proved_arith.cpp counted_loop_test.cpp &&
//   ./a.out
// Exits non-zero (via assert) on the first failure.

#undef NDEBUG
#include "counted_loop.h"

#include <cassert>
#include <functional>
#include <iostream>
#include <map>

using namespace onnxsim;

namespace {

using Constants = std::map<std::string, int64_t>;
using Nodes = std::map<std::string, LoopNode>;

LoopGraph Reader(Constants constants, Nodes nodes) {
  LoopGraph graph;
  graph.constant =
      [constants](const std::string& name) -> std::optional<int64_t> {
    const auto it = constants.find(name);
    if (it == constants.end()) return std::nullopt;
    return it->second;
  };
  graph.producer = [nodes](const std::string& name) -> std::optional<LoopNode> {
    const auto it = nodes.find(name);
    if (it == nodes.end()) return std::nullopt;
    return it->second;
  };
  return graph;
}

// i = start; while (true, then i' `cmp` limit) i' = i `op` step
LoopDescription While(int64_t start, const std::string& op, int64_t step,
                      const std::string& cmp, int64_t limit) {
  const Constants constants{
      {"start", start}, {"step", step}, {"limit", limit}, {"true", 1}};
  LoopDescription loop;
  loop.outer = Reader(constants, {});
  loop.body = Reader(constants, {{"next", {op, {"i", "step"}}},
                                 {"go", {cmp, {"next", "limit"}}}});
  loop.inputs = {"", "true", "start"};
  loop.body_inputs = {"iter", "cond", "i"};
  loop.body_outputs = {"go", "next"};
  return loop;
}

// Against running the loop, over every small combination.
void TestMatchesExecution() {
  const std::map<std::string, std::function<bool(int64_t, int64_t)>> compare{
      {"Less", [](int64_t a, int64_t b) { return a < b; }},
      {"LessOrEqual", [](int64_t a, int64_t b) { return a <= b; }},
      {"Greater", [](int64_t a, int64_t b) { return a > b; }},
      {"GreaterOrEqual", [](int64_t a, int64_t b) { return a >= b; }}};
  for (const auto& [name, holds] : compare) {
    for (const std::string op : {"Add", "Sub"}) {
      for (int64_t start = -4; start <= 4; ++start) {
        for (int64_t step = -3; step <= 3; ++step) {
          for (int64_t limit = -6; limit <= 6; ++limit) {
            int64_t i = start, trips = 0;
            do {
              i += op == "Add" ? step : -step;
              ++trips;
            } while (holds(i, limit) && trips < 50);
            LoopDescription loop = While(start, op, step, name, limit);
            const auto got = LoopTrips(loop);
            if (trips == 50) {
              assert(!got);  // endless
            } else {
              assert(got && *got == trips);
            }
            loop.inputs[0] = "step";  // and a trip count
            assert(LoopTrips(loop) ==
                   std::min(trips, std::max<int64_t>(step, 0)));
          }
        }
      }
    }
  }
}

void TestInitialCondition() {
  // The comparison made once before the loop, as torch.while_loop does.
  for (int64_t limit : {-1, 0, 1, 4}) {
    LoopDescription loop = While(0, "Add", 1, "Less", limit);
    loop.outer = Reader({{"start", 0}, {"limit", limit}},
                        {{"first", {"Less", {"start", "limit"}}}});
    loop.inputs[1] = "first";
    assert(LoopTrips(loop) == std::max<int64_t>(limit, 0));
  }
  LoopDescription loop = While(0, "Add", 1, "Less", 4);
  loop.inputs[1] = "unknown";
  assert(!LoopTrips(loop));
}

void TestUnknown() {
  const LoopDescription good = While(0, "Add", 1, "Less", 4);
  assert(LoopTrips(good) == 4);

  LoopDescription loop = good;
  loop.inputs[2] = "input";  // start
  assert(!LoopTrips(loop));
  loop = good;
  loop.inputs[0] = "input";  // trip count
  assert(!LoopTrips(loop));
  assert(!LoopTrips(While(0, "Mul", 2, "Less", 4)));
  assert(!LoopTrips(While(0, "Add", 1, "Equal", 4)));
  // Step or limit not constant, or a counter reset by the body.
  loop = good;
  loop.body = Reader({{"step", 1}}, {{"next", {"Add", {"i", "step"}}},
                                     {"go", {"Less", {"next", "limit"}}}});
  assert(!LoopTrips(loop));
  loop.body = Reader({{"limit", 4}}, {{"next", {"Add", {"i", "step"}}},
                                      {"go", {"Less", {"next", "limit"}}}});
  assert(!LoopTrips(loop));
  // Values that could overflow, or too many passes to vouch for.
  assert(!LoopTrips(While(INT64_MAX - 1, "Add", 1, "Less", INT64_MAX)));
  assert(!LoopTrips(While(0, "Sub", INT64_MIN, "Less", 4)));
  assert(!LoopTrips(While(0, "Add", 1, "Less", int64_t{1} << 30)));
}

void TestIterationNumberAndExpressions() {
  // while iter + 1 < limit - 2, with a trip count that is higher.
  LoopDescription loop;
  const Constants constants{{"one", 1}, {"two", 2}, {"limit", 7}, {"m", 100}};
  loop.outer = Reader(constants, {});
  loop.body = Reader(constants, {{"n", {"Add", {"iter", "one"}}},
                                 {"n2", {"Identity", {"n"}}},
                                 {"l", {"Sub", {"limit", "two"}}},
                                 {"c", {"Greater", {"l", "n2"}}},
                                 {"go", {"Identity", {"c"}}}});
  loop.inputs = {"m", ""};
  loop.body_inputs = {"iter", "cond"};
  loop.body_outputs = {"go"};
  assert(LoopTrips(loop) == 5);
  loop.body_outputs = {"cond"};
  assert(LoopTrips(loop) == 100);
}

}  // namespace

// Two sides that grow alike keep their distance only until one of them passes
// the end of int64. A trip count that is large enough does not save the loop
// from that, so there is no answer.
void TestBothSidesWrap() {
  const int64_t step = int64_t{1} << 40, limit = int64_t{1} << 24;
  int64_t trips = 0;
  for (uint64_t low = 0, high = step; trips < limit;
       low += step, high += step) {
    ++trips;
    if (static_cast<int64_t>(low) >= static_cast<int64_t>(high)) break;
  }
  assert(trips == int64_t{1} << 23);

  const Constants constants{{"zero", 0}, {"step", step}, {"limit", limit}};
  LoopDescription loop;
  loop.outer = Reader(constants, {});
  loop.body = Reader(constants, {{"next_a", {"Add", {"a", "step"}}},
                                 {"next_b", {"Add", {"b", "step"}}},
                                 {"go", {"Less", {"a", "b"}}}});
  loop.inputs = {"limit", "", "zero", "step"};
  loop.body_inputs = {"iter", "cond", "a", "b"};
  loop.body_outputs = {"go", "next_a", "next_b"};
  assert(!LoopTrips(loop));
  // With few passes neither gets there.
  loop.outer = Reader({{"zero", 0}, {"step", step}, {"limit", 1000}}, {});
  assert(LoopTrips(loop) == 1000);
}

int main() {
  TestBothSidesWrap();
  TestMatchesExecution();
  TestInitialCondition();
  TestUnknown();
  TestIterationNumberAndExpressions();
  std::cout << "all counted_loop tests passed\n";
  return 0;
}
