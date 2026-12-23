#pragma once

// Reverse-mode automatic differentiation over a slice of an ONNX graph, with
// the gradient itself emitted as ordinary ONNX nodes.
//
// The gradient is not derived here. BuildBackward hands the slice to the
// machine-checked `backward` of nfcxx's lean/Autograd, compiled to C and
// linked into this library (third_party/proved_autograd), and writes down the
// nodes that come back; docs/proved-grad.md says what is proved and what is
// not. onnxsim/proved_grad.py is the same client in Python, and the two are
// held to each other byte for byte: same slice in, same builder afterwards.
// There are no rules to keep in step any more, in either language.
//
// The emitted nodes go into the same GraphBuilder the forward and the Adam
// update go into, so a browser-built training step composes exactly as the
// Python one does.

#include <onnx/onnx_pb.h>

#include <functional>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "qat_graph_builder.h"

// The complete set of operators the rules can emit.
//
// This is graph_grad.py's BACKWARD_OPS, and it must stay identical to it. The
// membership reasoning (no Where, no boolean logic, no Expand, no control
// flow -- a mask is a float 0/1 from Cast(Greater), a broadcast is a multiply
// by a constant) lives next to the Python set, on the same principle
// qat_graph_builder.h states for EpFriendlyOps.
//
// It is a subset of EpFriendlyOps(): a backward is appended to the same
// builder as the forward, so anything it can produce is something the
// execution provider has to be able to run.
const std::set<std::string>& BackwardOps();

// The op types BuildBackward can differentiate -- the keys of the rule table.
//
// Callers that pick the slice themselves (block discovery for QAT, say)
// should test against this rather than rediscovering the list by catching
// UnsupportedOpError.
const std::set<std::string>& SupportedOps();

// Raised for a node whose op type has no VJP rule, and for a node whose op
// type is covered but whose particular configuration is not (a 1-D MatMul
// operand, a Reduce* whose reduced axes cannot be recovered from the shapes
// alone). Either way this module refuses to differentiate that node rather
// than guessing, which is the point -- see the Python class' docstring.
//
// Derived from std::invalid_argument for the reason the Python one derives
// from ValueError: BuildBackward's other refusals (a missing shape, an
// unreachable target) are plain std::invalid_argument, and a caller that
// wants to treat "cannot differentiate this slice" as one condition catches
// the base.
class UnsupportedOpError : public std::invalid_argument {
 public:
  explicit UnsupportedOpError(const std::string& what)
      : std::invalid_argument(what) {}
};

// Appends the reverse-mode gradient of `nodes` to `b` and returns where each
// target's gradient landed, as {target name: tensor holding its gradient}.
//
// Nothing is added to the forward graph and no forward node is modified: the
// rules read forward tensors by name, node *outputs* included where reusing
// them is cheaper than recomputing (Sigmoid, Tanh, Exp, Sqrt, Softmax). So
// the caller must place these nodes after the forward ones in the same graph
// and keep the forward intermediates available.
//
// `nodes` are the forward nodes to differentiate, topologically ordered;
// nodes outside the slice must not be included. `shapes` is the static shape
// of every tensor the slice touches, inputs and outputs included -- needed at
// build time because undoing a broadcast and undoing a reduction are both
// shape arithmetic, and requiring them is why this emits no Shape/Gather
// plumbing. `grad_outputs` maps a forward tensor to the tensor holding
// dL/d(that tensor) and seeds the walk. `targets` are the tensors to return
// gradients for.
//
// A returned name may be one of `grad_outputs`' own values when the path is a
// pure alias (a lone Identity), so it is not guaranteed to name a node in
// `b`.
//
// Throws UnsupportedOpError for a node this module will not differentiate --
// for *every* node in the slice with an unknown op type, including one no
// gradient reaches, so a caller learns the slice is out of scope from the
// shape of the graph rather than from whether a seed happened to reach it.
// Throws std::invalid_argument if a target is not reachable from
// `grad_outputs` through `nodes` (a disconnected target almost always means
// the slice or the target list is wrong, and a zero gradient would hide it),
// or if a shape is missing from `shapes`.
std::map<std::string, std::string> BuildBackward(
    GraphBuilder& b, const std::vector<onnx::NodeProto>& nodes,
    const std::map<std::string, std::vector<int64_t>>& shapes,
    const std::map<std::string, std::string>& grad_outputs,
    const std::vector<std::string>& targets);

// A dimension of a shape that may hold sizes only known when the graph runs:
// a number (`value` >= 0, no `name`), a named size (ONNX's dim_param; the
// same name is the same size), or a size without a name (`value` < 0, no
// `name`), which is a size of its own.
struct GradDim {
  int64_t value = -1;
  std::string name;
};
using GradShape = std::vector<GradDim>;

// Sizes taken to be equal: ("N", "M"), ("K", "5"); a dimension without a name
// is written by its place, "X[1]".
using SizeAssumptions = std::vector<std::pair<std::string, std::string>>;

// BuildBackward for shapes with symbolic dimensions (a batch, a sequence
// length). One gradient graph is right for every size; docs/proved-grad.md,
// "Symbolic dimensions", says what is refused (a symbolic channel or spatial
// size under a convolution, for one).
//
// Two sizes that must agree and are not known to -- two names, a name and a
// number, dimensions without a name -- refuse the slice, unless
// `assumptions` is given: then they are taken to be equal and each pair so
// assumed is appended to it. The gradient graph is right for the runs in
// which they hold, and accepting them is the caller's decision: two sizes
// that only broadcast because one of them is 1 at run time are not equal.
std::map<std::string, std::string> BuildBackwardSymbolic(
    GraphBuilder& b, const std::vector<onnx::NodeProto>& nodes,
    const std::map<std::string, GradShape>& shapes,
    const std::map<std::string, std::string>& grad_outputs,
    const std::vector<std::string>& targets,
    SizeAssumptions* assumptions = nullptr);

// Whether the proved autograd is linked into this library (not under MSVC).
bool HasProvedAutograd();

// The proved autograd itself: a program in its text format in, its answer out
// (nfcxx's lean/Autograd/Onnx.lean and Emit.lean; "ok" or "error: REASON" on
// the first line). onnxsim/proved_grad.py calls it through the extension.
// Throws std::runtime_error when there is none, or when it fails.
std::string ProvedDifferentiateText(const std::string& text);
