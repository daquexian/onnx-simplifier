// Standalone test for the ONNX-free memory-planning core:
//   g++ -std=c++20 memory_planning.cpp arena.cpp model_metrics.cpp \
//       sym_expr.cpp proved_arith.cpp memory_planning_test.cpp -o t && ./t
#include "memory_planning.h"

#include <cassert>
#include <iostream>

#include "sym_expr.h"

namespace {

using onnxsim::ComputeActivationMemoryPlan;
using onnxsim::GraphView;
using onnxsim::MemoryPlan;
using onnxsim::NodeView;
using onnxsim::SymExpr;

// Single Conv: x [1,3,8,8] f32 -> y [1,4,8,8] f32, weight w [4,3,3,3] f32.
// x is read by the same node that produces y, so under the allocator's
// conservative same-node-boundary rule they can never share space: the
// planned arena must be exactly xb + yb, and it must exclude the weight
// (weights stay resident, not part of the activation arena) -- which doubles
// as a cross-check against PeakMemoryFootprint: wb + xb + yb (from
// model_metrics_test.cpp's TestMemAccessAndPeak) minus the resident weight
// wb is exactly this arena.
void TestSingleNodeNoReuse() {
  GraphView g;
  g.shapes["x"] = {SymExpr(1), SymExpr(3), SymExpr(8), SymExpr(8)};
  g.shapes["w"] = {SymExpr(4), SymExpr(3), SymExpr(3), SymExpr(3)};
  g.shapes["y"] = {SymExpr(1), SymExpr(4), SymExpr(8), SymExpr(8)};
  for (const char* n : {"x", "w", "y"}) g.dtypes[n] = 4;  // float32
  g.inputs = {"x"};
  g.outputs = {"y"};
  g.initializers = {"w"};
  NodeView conv;
  conv.op_type = "Conv";
  conv.inputs = {"x", "w"};
  conv.outputs = {"y"};
  g.nodes = {conv};

  const int64_t xb = 1LL * 3 * 8 * 8 * 4;  // 768
  const int64_t yb = 1LL * 4 * 8 * 8 * 4;  // 1024

  const MemoryPlan plan = ComputeActivationMemoryPlan(g);
  assert(plan.unplanned.empty());
  assert(plan.offsets.count("w") == 0);  // weights are never planned
  assert(plan.naive_bytes == xb + yb);
  assert(plan.arena_bytes ==
         xb + yb);  // no reuse possible: only one pair, overlapping
  assert(plan.offsets.at("x").second == xb);
  assert(plan.offsets.at("y").second == yb);
}

// A 3-node Relu chain x -> a -> b -> y (graph output), all tensors the same
// size S=100 bytes. Relu is in-place-safe (see IsInPlaceSafeOp), so a and b
// are each the sole input of the next Relu and neither is a weight/graph
// input/graph output -- they union into one group with y (Relu(b) -> y
// unions b into y too). x stays its own group: it is a graph input, which
// the aliasing pass never overwrites. The two groups still overlap at the
// x/a boundary under the same-node-boundary conservative rule, so they still
// need separate slots -- arena_bytes is unchanged at 200 (half of the 400 a
// naive "one slot per tensor" allocation would need) -- but now via one
// slot for x and one *shared* slot for {a, b, y}, rather than the
// non-aliased packing's two independently-reused slots.
void TestChainReuse() {
  GraphView g;
  for (const char* n : {"x", "a", "b", "y"}) {
    g.shapes[n] = {SymExpr(25)};
    g.dtypes[n] = 4;  // float32 -> 25*4 = 100 bytes
  }
  g.inputs = {"x"};
  g.outputs = {"y"};

  NodeView n0, n1, n2;
  n0.op_type = n1.op_type = n2.op_type = "Relu";
  n0.inputs = {"x"};
  n0.outputs = {"a"};
  n1.inputs = {"a"};
  n1.outputs = {"b"};
  n2.inputs = {"b"};
  n2.outputs = {"y"};
  g.nodes = {n0, n1, n2};

  const MemoryPlan plan = ComputeActivationMemoryPlan(g);
  assert(plan.unplanned.empty());
  assert(plan.naive_bytes == 400);
  assert(plan.arena_bytes == 200);  // 2x compression, now via aliasing

  const auto& off = plan.offsets;
  assert(off.at("x").first != off.at("a").first);  // still can't share with x
  assert(off.at("a") == off.at("b"));  // a, b, y are literally one group now
  assert(off.at("b") == off.at("y"));
}

// A pure elementwise chain with no graph-input/output boundary in the
// middle -- x -> Relu -> a -> Sigmoid -> b -> Tanh -> c -> Neg -> d ->
// Identity -> out -- unions a, b, c, d and out into a single group (each is
// the sole consumer of the previous value, and none is a weight/graph
// input/graph output), leaving only x (a graph input, never aliased) in a
// group of its own. So the arena is exactly 2 slots regardless of how long
// the chain is, while naive_bytes keeps growing with every tensor -- the
// asymptotic case aliasing is for, versus TestChainReuse's short chain where
// disjoint-interval reuse alone already got to the same arena size.
void TestInPlaceAliasingCollapsesWholeChain() {
  GraphView g;
  for (const char* n : {"x", "a", "b", "c", "d", "out"}) {
    g.shapes[n] = {SymExpr(25)};
    g.dtypes[n] = 4;  // 100 bytes each
  }
  g.inputs = {"x"};
  g.outputs = {"out"};

  NodeView relu, sigmoid, tanh, neg, identity;
  relu.op_type = "Relu";
  relu.inputs = {"x"};
  relu.outputs = {"a"};
  sigmoid.op_type = "Sigmoid";
  sigmoid.inputs = {"a"};
  sigmoid.outputs = {"b"};
  tanh.op_type = "Tanh";
  tanh.inputs = {"b"};
  tanh.outputs = {"c"};
  neg.op_type = "Neg";
  neg.inputs = {"c"};
  neg.outputs = {"d"};
  identity.op_type = "Identity";
  identity.inputs = {"d"};
  identity.outputs = {"out"};
  g.nodes = {relu, sigmoid, tanh, neg, identity};

  const MemoryPlan plan = ComputeActivationMemoryPlan(g);
  assert(plan.unplanned.empty());
  assert(plan.naive_bytes == 600);  // 6 tensors x 100 bytes, no reuse credit
  assert(plan.arena_bytes == 200);  // just x's slot + one shared slot

  const auto& off = plan.offsets;
  assert(off.at("x").first != off.at("a").first);
  assert(off.at("a") == off.at("b"));
  assert(off.at("b") == off.at("c"));
  assert(off.at("c") == off.at("d"));
  assert(off.at("d") == off.at("out"));
}

// A chain of pure view ops -- Reshape -> Squeeze -> Unsqueeze -> Flatten --
// reinterprets the same 100 bytes under a different shape at every step with
// no computation at all, so they union into one group exactly like the
// in-place-safe unary chain above; x (a graph input) stays separate. Real
// Reshape/Squeeze/Unsqueeze also take a second (shape/axes) input, which
// this test's Reshape node includes ("s") -- it is never a shape/dtype
// candidate for anything and correctly plays no role in the plan.
void TestViewOpsAliasWholeChain() {
  GraphView g;
  for (const char* n : {"x", "a", "b", "c", "out"}) {
    g.shapes[n] = {SymExpr(25)};
    g.dtypes[n] = 4;  // 100 bytes each
  }
  g.inputs = {"x"};
  g.outputs = {"out"};

  NodeView reshape, squeeze, unsqueeze, flatten;
  reshape.op_type = "Reshape";
  reshape.inputs = {"x",
                    "s"};  // "s" (the shape tensor) is deliberately unmodeled
  reshape.outputs = {"a"};
  squeeze.op_type = "Squeeze";
  squeeze.inputs = {"a"};
  squeeze.outputs = {"b"};
  unsqueeze.op_type = "Unsqueeze";
  unsqueeze.inputs = {"b"};
  unsqueeze.outputs = {"c"};
  flatten.op_type = "Flatten";
  flatten.inputs = {"c"};
  flatten.outputs = {"out"};
  g.nodes = {reshape, squeeze, unsqueeze, flatten};

  const MemoryPlan plan = ComputeActivationMemoryPlan(g);
  assert(plan.unplanned.empty());
  assert(plan.naive_bytes == 500);  // 5 tensors x 100 bytes (x, a, b, c, out)
  assert(plan.arena_bytes == 200);  // x's slot + one shared slot

  const auto& off = plan.offsets;
  assert(off.at("x").first != off.at("a").first);
  assert(off.at("a") == off.at("b"));
  assert(off.at("b") == off.at("c"));
  assert(off.at("c") == off.at("out"));
}

// View ops (IsViewOp) and in-place-safe compute ops (IsInPlaceSafeOp) freely
// mix in the same union-find group: x -> Reshape -> a -> Relu -> b ->
// Flatten -> out. x is a graph input and stays separate (Reshape's own
// aliasing is blocked the same way any other op's would be); a, b and out
// all end up in one group despite two different op categories producing the
// edges between them.
void TestViewAndInPlaceOpsShareOneGroup() {
  GraphView g;
  for (const char* n : {"x", "a", "b", "out"}) {
    g.shapes[n] = {SymExpr(25)};
    g.dtypes[n] = 4;  // 100 bytes each
  }
  g.inputs = {"x"};
  g.outputs = {"out"};

  NodeView reshape, relu, flatten;
  reshape.op_type = "Reshape";
  reshape.inputs = {"x", "s"};
  reshape.outputs = {"a"};
  relu.op_type = "Relu";
  relu.inputs = {"a"};
  relu.outputs = {"b"};
  flatten.op_type = "Flatten";
  flatten.inputs = {"b"};
  flatten.outputs = {"out"};
  g.nodes = {reshape, relu, flatten};

  const MemoryPlan plan = ComputeActivationMemoryPlan(g);
  assert(plan.unplanned.empty());
  assert(plan.naive_bytes == 400);  // 4 tensors x 100 bytes
  assert(plan.arena_bytes == 200);  // x's slot + one shared slot

  const auto& off = plan.offsets;
  assert(off.at("x").first != off.at("a").first);
  assert(off.at("a") == off.at("b"));
  assert(off.at("b") == off.at("out"));
}

// `a` feeds two separate in-place-eligible ops (Neg -> y1, Sigmoid -> y2).
// Without the "sole consumer" guard in the aliasing pass, both would try to
// alias `a` away, incorrectly merging y1 and y2 into the same slot despite
// both being live simultaneously (both are graph outputs, live through the
// end) -- corrupting whichever one a real executor computed second.
void TestInPlaceAliasingBlockedByMultipleConsumers() {
  GraphView g;
  for (const char* n : {"x", "a", "y1", "y2"}) {
    g.shapes[n] = {SymExpr(4)};
    g.dtypes[n] = 4;  // 16 bytes each
  }
  g.inputs = {"x"};
  g.outputs = {"y1", "y2"};

  NodeView relu, neg, sigmoid;
  relu.op_type = "Relu";
  relu.inputs = {"x"};
  relu.outputs = {"a"};
  neg.op_type = "Neg";
  neg.inputs = {"a"};
  neg.outputs = {"y1"};
  sigmoid.op_type = "Sigmoid";
  sigmoid.inputs = {"a"};
  sigmoid.outputs = {"y2"};
  g.nodes = {relu, neg, sigmoid};

  const MemoryPlan plan = ComputeActivationMemoryPlan(g);
  assert(plan.unplanned.empty());
  assert(plan.offsets.at("y1").first != plan.offsets.at("y2").first);
}

// Binary in-place aliasing / operand donation: x -> Relu -> a, then
// y = Add(a, w) with w a weight. `a` is the sole consumer of x's Relu output
// and the sole consumer feeding Add, so it is eligible to donate into y
// (see IsInPlaceSafeBinaryOp); w is a weight, never planned at all.
//   produced_at: x=-1, a=0, y=1 (w excluded, it's a weight)
//   last_use:    x=0 (consumed by Relu), a=1 (consumed by Add), y=end=2
//   union(a, y) -> one group spanning [min(0,1), max(1,2)] = [0,2], size S
//   x's own group: [-1,0], size S
// x and the {a,y} group still block each other under the conservative
// same-node-boundary rule (x.end==0 == group.start==0), so they still need
// separate slots -- but arena_bytes is 2*S (x's slot + one shared slot for
// {a,y}) rather than 3*S (one slot each for x, a, y with no donation), i.e.
// donating `a` into `y` shrinks the arena versus the naive baseline.
void TestBinaryInPlaceAliasingDonatesOperand() {
  GraphView g;
  for (const char* n : {"x", "a", "y"}) {
    g.shapes[n] = {SymExpr(25)};
    g.dtypes[n] = 4;  // 100 bytes each
  }
  g.shapes["w"] = {SymExpr(25)};
  g.dtypes["w"] = 4;
  g.inputs = {"x"};
  g.outputs = {"y"};
  g.initializers = {"w"};

  NodeView relu, add;
  relu.op_type = "Relu";
  relu.inputs = {"x"};
  relu.outputs = {"a"};
  add.op_type = "Add";
  add.inputs = {"a", "w"};
  add.outputs = {"y"};
  g.nodes = {relu, add};

  const MemoryPlan plan = ComputeActivationMemoryPlan(g);
  assert(plan.unplanned.empty());
  assert(plan.offsets.count("w") == 0);  // weights are never planned
  assert(plan.naive_bytes == 300);       // x + a + y, 100 bytes each
  assert(plan.arena_bytes == 200);       // x's slot + one shared {a, y} slot

  const auto& off = plan.offsets;
  assert(off.at("a") == off.at("y"));  // donated into one group
  assert(off.at("x").first != off.at("a").first);
}

// Both operands of the Add are otherwise alias-eligible (each the sole
// consumer of its own Relu), but at most one may be donated: input[0] (`a`)
// is tried first and succeeds, so `b` is left as an ordinary, independently
// tracked tensor rather than also being folded into the group.
//   nodes: Relu(x1)->a, Relu(x2)->b, Add(a,b)->y
//   produced_at: x1=-1, x2=-1, a=0, b=1, y=2
//   last_use:    x1=0, x2=1, a=2 (consumed by Add), b=2 (consumed by Add),
//                y=end=3
//   union(a, y) only -- b is never unioned with anything
//   groups (all size S=100): x1=[-1,0], x2=[-1,1], b=[1,2], {a,y}=[0,3]
//   greedy best-fit, largest-first/name tie-break order b, x1, x2, {a,y}:
//     b       -> offset 0                       (no blockers)
//     x1      -> offset 0   (disjoint from b: x1 ends at 0, b starts at 1)
//     x2      -> offset 100 (overlaps both b and x1)
//     {a,y}   -> offset 200 (overlaps b, x1, and x2)
//   arena_bytes = 300, naive_bytes = 5*100 = 500 (x1, x2, a, b, y)
void TestBinaryInPlaceAliasingOtherOperandStillTracked() {
  GraphView g;
  for (const char* n : {"x1", "x2", "a", "b", "y"}) {
    g.shapes[n] = {SymExpr(25)};
    g.dtypes[n] = 4;  // 100 bytes each
  }
  g.inputs = {"x1", "x2"};
  g.outputs = {"y"};

  NodeView relu1, relu2, add;
  relu1.op_type = "Relu";
  relu1.inputs = {"x1"};
  relu1.outputs = {"a"};
  relu2.op_type = "Relu";
  relu2.inputs = {"x2"};
  relu2.outputs = {"b"};
  add.op_type = "Add";
  add.inputs = {"a", "b"};
  add.outputs = {"y"};
  g.nodes = {relu1, relu2, add};

  const MemoryPlan plan = ComputeActivationMemoryPlan(g);
  assert(plan.unplanned.empty());
  assert(plan.naive_bytes == 500);
  assert(plan.arena_bytes == 300);

  const auto& off = plan.offsets;
  assert(off.at("a") == off.at("y"));  // a donated into y's group
  assert(off.at("b") != off.at("a"));  // b is its own, separate group
  assert(off.at("b") != off.at("y"));
  assert(off.at("b").first == 0);
  assert(off.at("a").first == 200);
  assert(off.at("y").first == 200);
}

// `scale` ([1], 4 bytes) broadcasts up to the output's shape ([25], 100
// bytes) under ONNX's Add semantics, so its byte size never matches the
// output's -- it must never be aliased, no matter how eligible it otherwise
// looks (sole consumer, not a weight/input/output). `a` ([25], 100 bytes) is
// the exact-shape operand and is still eligible, so this also exercises the
// "input[0] doesn't qualify -> fall back to input[1]" order, since `scale`
// is input[0] here.
//   nodes: Relu(s0)->scale, Relu(x)->a, Add(scale,a)->y
//   produced_at: s0=-1, x=-1, scale=0, a=1, y=2
//   last_use:    s0=0, x=1, scale=2 (consumed by Add), a=2 (consumed by Add),
//                y=end=3
//   union(a, y) only -- scale's bytes (4) != y's bytes (100), so it's
//   rejected regardless of being tried first
//   groups: s0=[-1,0] (4B), x=[-1,1] (100B), scale=[0,2] (4B),
//           {a,y}=[1,3] (100B)
//   greedy best-fit, largest-first (100B: x, {a,y}; then 4B: s0, scale):
//     x       -> offset 0
//     {a,y}   -> offset 100 (overlaps x)
//     s0      -> offset 100 (disjoint from x's *time* interval; only
//                overlaps in fallback bookkeeping, see below)
//     scale   -> offset 200 (overlaps x, {a,y}, and s0)
//   arena_bytes = 204, naive_bytes = 4 + 100 + 4 + 100 + 100 = 308
void TestBinaryInPlaceAliasingSkipsBroadcastOperand() {
  GraphView g;
  g.shapes["s0"] = {SymExpr(1)};
  g.shapes["scale"] = {SymExpr(1)};
  g.dtypes["s0"] = g.dtypes["scale"] = 4;  // 4 bytes each
  for (const char* n : {"x", "a", "y"}) {
    g.shapes[n] = {SymExpr(25)};
    g.dtypes[n] = 4;  // 100 bytes each
  }
  g.inputs = {"s0", "x"};
  g.outputs = {"y"};

  NodeView relu_s, relu_x, add;
  relu_s.op_type = "Relu";
  relu_s.inputs = {"s0"};
  relu_s.outputs = {"scale"};
  relu_x.op_type = "Relu";
  relu_x.inputs = {"x"};
  relu_x.outputs = {"a"};
  add.op_type = "Add";
  add.inputs = {"scale", "a"};
  add.outputs = {"y"};
  g.nodes = {relu_s, relu_x, add};

  const MemoryPlan plan = ComputeActivationMemoryPlan(g);
  assert(plan.unplanned.empty());
  assert(plan.naive_bytes == 308);
  assert(plan.arena_bytes == 204);

  const auto& off = plan.offsets;
  assert(off.at("a") == off.at("y"));      // a still donated (input[1])
  assert(off.at("scale") != off.at("y"));  // broadcast operand never aliased
  assert(off.at("scale").second == 4);
  assert(off.at("y").second == 100);
}

// `a` is consumed by two nodes -- Neg(a) -> y1, and Add(a, a) -> y2, the
// latter using the *same* tensor as both operands. The consumer-count guard
// counts (node, input-slot) pairs, so Add(a, a) alone contributes two
// consumer events for `a` (consumer_count["a"] ends up 3: one for Neg, two
// for Add), well past the "consumed exactly once" bar -- so neither the
// unary nor the binary aliasing pass ever touches `a`, and this is safe
// (never double-aliases `a` into both y1 and y2, which are simultaneously
// live graph outputs) without any special-casing for the repeated operand.
void TestBinaryInPlaceAliasingBlockedByMultipleConsumers() {
  GraphView g;
  for (const char* n : {"x", "a", "y1", "y2"}) {
    g.shapes[n] = {SymExpr(25)};
    g.dtypes[n] = 4;  // 100 bytes each
  }
  g.inputs = {"x"};
  g.outputs = {"y1", "y2"};

  NodeView relu, neg, add;
  relu.op_type = "Relu";
  relu.inputs = {"x"};
  relu.outputs = {"a"};
  neg.op_type = "Neg";
  neg.inputs = {"a"};
  neg.outputs = {"y1"};
  add.op_type = "Add";
  add.inputs = {"a", "a"};  // same tensor as both operands
  add.outputs = {"y2"};
  g.nodes = {relu, neg, add};

  const MemoryPlan plan = ComputeActivationMemoryPlan(g);
  assert(plan.unplanned.empty());
  assert(plan.naive_bytes == 400);
  assert(plan.arena_bytes == 300);  // no donation possible anywhere

  const auto& off = plan.offsets;
  assert(off.at("a") != off.at("y1"));
  assert(off.at("a") != off.at("y2"));
  assert(off.at("y1") != off.at("y2"));  // both live simultaneously
}

// A tensor with a symbolic (dynamic) dimension has no concrete byte size, so
// it must be excluded from the plan (`unplanned`) rather than guessed, and
// must not contribute to naive_bytes/arena_bytes.
void TestSymbolicShapeUnplanned() {
  GraphView g;
  g.shapes["x"] = {SymExpr::Symbol("batch"), SymExpr(8)};
  g.shapes["y"] = {SymExpr::Symbol("batch"), SymExpr(8)};
  g.dtypes["x"] = g.dtypes["y"] = 4;
  g.inputs = {"x"};
  g.outputs = {"y"};
  NodeView relu;
  relu.op_type = "Relu";
  relu.inputs = {"x"};
  relu.outputs = {"y"};
  g.nodes = {relu};

  const MemoryPlan plan = ComputeActivationMemoryPlan(g);
  assert(plan.offsets.empty());
  assert(plan.naive_bytes == 0);
  assert(plan.arena_bytes == 0);
  assert(plan.unplanned.size() == 2);  // both x and y are symbolically sized
}

// x -> Relu -> a -> Neg -> b, then an If whose branch reads `a` although the
// node itself has no such input: `a` lives until the If, so neither `b` nor
// anything else may take its place.
void TestTensorCapturedBySubgraphStaysAlive() {
  GraphView g;
  for (const char* n : {"x", "a", "b", "c", "y", "inner"}) {
    g.shapes[n] = {SymExpr(25)};
    g.dtypes[n] = 4;  // 100 bytes each
  }
  g.inputs = {"x"};
  g.outputs = {"y"};
  GraphView branch;
  branch.shapes = g.shapes;
  branch.dtypes = g.dtypes;
  branch.nodes = {{"Relu", {"a"}, {"inner"}, {}, {}}};
  branch.outputs = {"inner"};
  g.nodes = {{"Relu", {"x"}, {"a"}, {}, {}},
             {"Neg", {"a"}, {"b"}, {}, {}},
             {"Softmax", {"b"}, {"c"}, {}, {}},
             {"If", {"c"}, {"y"}, {}, {branch}}};
  const MemoryPlan plan = ComputeActivationMemoryPlan(g);
  assert(plan.offsets.at("a").first != plan.offsets.at("b").first);
  assert(plan.offsets.at("a").first != plan.offsets.at("c").first);
  // a, c, y and the 100 bytes of the branch while the If runs.
  assert(onnxsim::PeakMemoryFootprint(g).to_int() >= 400);
  assert(plan.arena_bytes >= 400);
}

// A node with two control-flow subgraphs (modeling an `If`'s then_branch /
// else_branch) between a graph input `x` and graph output `y`. Each
// subgraph is a handful of unconsumed graph inputs with no nodes at all --
// the simplest way to pin down an exact, contrived arena size for this test
// (each input gets its own slot: nothing consumes it, so under the "last
// used through end" fallback for an unconsumed intermediate, every one of
// them is simultaneously live) -- branch0 needs 3*100=300 bytes, branch1
// needs 5*100=500. Both count towards the reservation (see
// IsInPlaceSafeBinaryOp's sibling doc comment on the reservation loop:
// every subgraph of a node is summed, mirroring PeakMemoryFootprint, even
// though only one of an If's two branches actually runs).
void TestSubgraphsPlannedIndependentlyAndReserved() {
  GraphView branch0;
  for (const char* n : {"p0", "p1", "p2"}) {
    branch0.shapes[n] = {SymExpr(25)};
    branch0.dtypes[n] = 4;  // 100 bytes each
    branch0.inputs.push_back(n);
  }

  GraphView branch1;
  for (const char* n : {"q0", "q1", "q2", "q3", "q4"}) {
    branch1.shapes[n] = {SymExpr(25)};
    branch1.dtypes[n] = 4;  // 100 bytes each
    branch1.inputs.push_back(n);
  }

  GraphView g;
  g.shapes["x"] = {SymExpr(25)};
  g.shapes["y"] = {SymExpr(25)};
  g.dtypes["x"] = g.dtypes["y"] = 4;  // 100 bytes each
  g.inputs = {"x"};
  g.outputs = {"y"};

  NodeView if_node;
  if_node.op_type = "If";
  if_node.inputs = {"x"};
  if_node.outputs = {"y"};
  if_node.subgraphs = {branch0, branch1};
  g.nodes = {if_node};

  const MemoryPlan plan = ComputeActivationMemoryPlan(g);
  assert(plan.unplanned.empty());
  assert(plan.naive_bytes ==
         200);  // only x and y count -- the top-level graph's tensors
  assert(plan.subgraph_reserved_bytes == 800);  // 300 (branch0) + 500 (branch1)
  // x and y both overlap the reservation (live while the If node runs) and
  // each other (same-node-boundary rule), so all three need separate slots:
  // 800 (reservation) + 100 (x) + 100 (y).
  assert(plan.arena_bytes == 1000);

  // The reservation is not a real tensor: it never appears in `offsets`.
  assert(plan.offsets.count("y#reserved") == 0);
  assert(plan.offsets.size() == 2);  // just x and y

  assert(plan.subgraph_plans.size() == 2);
  const MemoryPlan& sub0 = plan.subgraph_plans.at("y#0");
  const MemoryPlan& sub1 = plan.subgraph_plans.at("y#1");
  assert(sub0.arena_bytes == 300);
  assert(sub0.naive_bytes == 300);
  assert(sub0.offsets.size() == 3);
  assert(sub1.arena_bytes == 500);
  assert(sub1.naive_bytes == 500);
  assert(sub1.offsets.size() == 5);
  // Each subgraph's offsets start fresh at/near 0 in its own arena --
  // entirely independent address space from the parent's.
  assert(sub0.offsets.at("p0").first == 0);
  assert(sub1.offsets.at("q0").first == 0);
}

// A single-subgraph node (modeling a `Loop`/`Scan` body) reuses the same
// tensor name ("x") inside the subgraph as the outer graph does -- proving
// the two scopes' offsets are independent: the same name means two entirely
// different tensors that happen to share a name, not the same storage.
void TestSingleSubgraphNodeReservation() {
  GraphView body;
  body.shapes["x"] = {SymExpr(10)};
  body.dtypes["x"] = 4;  // 40 bytes, unrelated to the outer graph's "x"
  body.inputs = {"x"};

  GraphView g;
  g.shapes["x"] = {SymExpr(25)};
  g.shapes["y"] = {SymExpr(25)};
  g.dtypes["x"] = g.dtypes["y"] = 4;  // 100 bytes each
  g.inputs = {"x"};
  g.outputs = {"y"};

  NodeView loop;
  loop.op_type = "Loop";
  loop.inputs = {"x"};
  loop.outputs = {"y"};
  loop.subgraphs = {body};
  g.nodes = {loop};

  const MemoryPlan plan = ComputeActivationMemoryPlan(g);
  assert(plan.subgraph_reserved_bytes == 40);
  assert(plan.subgraph_plans.size() == 1);
  const MemoryPlan& sub = plan.subgraph_plans.at("y#0");
  assert(sub.arena_bytes == 40);
  assert(sub.offsets.at("x").second == 40);
  // The outer "x" is unaffected -- still its own 100-byte tensor, at its own
  // offset in the outer arena.
  assert(plan.offsets.at("x").second == 100);
}

// A node with a subgraph but no non-empty output name at all falls back to
// a synthetic "#node<i>" key rather than crashing or colliding.
void TestSubgraphNodeWithoutOutputNameFallsBackToSyntheticKey() {
  GraphView body;
  body.shapes["z"] = {SymExpr(1)};
  body.dtypes["z"] = 4;
  body.inputs = {"z"};

  GraphView g;
  g.shapes["x"] = {SymExpr(1)};
  g.dtypes["x"] = 4;
  g.inputs = {"x"};
  g.outputs = {};

  NodeView weird;
  weird.op_type = "If";
  weird.inputs = {"x"};
  weird.outputs = {""};  // no real output name
  weird.subgraphs = {body};
  g.nodes = {weird};

  const MemoryPlan plan = ComputeActivationMemoryPlan(g);
  assert(plan.subgraph_plans.count("#node0#0") == 1);
  assert(plan.subgraph_reserved_bytes ==
         plan.subgraph_plans.at("#node0#0").arena_bytes);
}

// Single Conv (x -> y) with a materializing-attention workspace of 512 bytes
// attached to it. Tiled ignores the workspace entirely; attention_tiled=false
// reserves it on top of the live set at that node, so the arena grows by
// exactly the workspace, and the workspace never shares space with x or y.
void TestMaterializedAttentionWorkspaceReservedAtNode() {
  GraphView g;
  g.shapes["x"] = {SymExpr(1), SymExpr(3), SymExpr(8), SymExpr(8)};
  g.shapes["y"] = {SymExpr(1), SymExpr(4), SymExpr(8), SymExpr(8)};
  for (const char* n : {"x", "y"}) g.dtypes[n] = 4;  // float32
  g.inputs = {"x"};
  g.outputs = {"y"};
  NodeView relu;
  relu.op_type = "Relu";
  relu.inputs = {"x"};
  relu.outputs = {"y"};
  relu.attention_score_bytes = SymExpr(512);
  g.nodes = {relu};

  const int64_t xb = 1LL * 3 * 8 * 8 * 4;  // 768
  const int64_t yb = 1LL * 4 * 8 * 8 * 4;  // 1024

  const MemoryPlan tiled = ComputeActivationMemoryPlan(g);
  assert(tiled.arena_bytes == xb + yb);  // x and y alias or not, unchanged
  const MemoryPlan materialized = ComputeActivationMemoryPlan(g, false);
  assert(materialized.arena_bytes == tiled.arena_bytes + 512);
  assert(materialized.naive_bytes == tiled.naive_bytes);
  assert(materialized.offsets == tiled.offsets);
}

}  // namespace

int main() {
  TestSingleNodeNoReuse();
  TestChainReuse();
  TestInPlaceAliasingCollapsesWholeChain();
  TestViewOpsAliasWholeChain();
  TestViewAndInPlaceOpsShareOneGroup();
  TestInPlaceAliasingBlockedByMultipleConsumers();
  TestBinaryInPlaceAliasingDonatesOperand();
  TestBinaryInPlaceAliasingOtherOperandStillTracked();
  TestBinaryInPlaceAliasingSkipsBroadcastOperand();
  TestBinaryInPlaceAliasingBlockedByMultipleConsumers();
  TestSymbolicShapeUnplanned();
  TestTensorCapturedBySubgraphStaysAlive();
  TestSubgraphsPlannedIndependentlyAndReserved();
  TestSingleSubgraphNodeReservation();
  TestSubgraphNodeWithoutOutputNameFallsBackToSyntheticKey();
  TestMaterializedAttentionWorkspaceReservedAtNode();
  std::cout << "all memory_planning tests passed\n";
  return 0;
}
