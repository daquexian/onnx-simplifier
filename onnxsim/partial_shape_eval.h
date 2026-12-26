#pragma once

// Partial shape evaluation (issue #139): folding shape-family subgraphs
// (Shape/Gather/Slice/Concat/..., and single-dynamic-dim Reshape targets)
// into Constant nodes using ONNX's own data-propagating shape inference plus
// onnxsim's native symbolic evaluator (issue #532). See this file's own
// .cpp for the two entry points' shared design note.

#include <onnx/onnx_pb.h>
#include <onnx/shape_inference/implementation.h>  // for shape_inference::ModelLocalFunctionsMap

namespace onnx {
class Graph;
}  // namespace onnx

// Runs ordinary (non-data-propagating) ONNX shape inference over `model` in
// place.
void _InferShapes(onnx::ModelProto& model);

// Forget the declared dims of `g`'s node outputs (graph outputs and
// value_info) that contradict what inference derives from the graph inputs, so
// that the next ordinary inference fills them in afresh.
//
// Ordinary inference merges into an existing shape and gives up on a node when
// the two disagree, so a stale declaration (left over from another export
// resolution, or outdated by overwrite_input_shapes) would otherwise survive,
// spread to every consumer and be folded into constants by a Shape node.
// Declarations that merely add information (symbolic dim names, shapes of
// custom or schemaless ops) are kept. Values inside nested subgraphs are left
// as declared. Returns whether anything changed.
bool DropContradictedShapesOnGraph(
    onnx::Graph& g, const onnx::shape_inference::ModelLocalFunctionsMap&
                        model_local_functions = {});

// Give the output of every Reshape in `g` whose target is only partly constant,
// such as Concat([1], h, w, [16]), the rank and the static dims that the target
// does tell. ONNX's own inference gives such a Reshape no shape at all, which
// then hides the static dims from everything downstream. Returns whether
// anything changed.
bool RefineReshapeShapesOnGraph(onnx::Graph& g);

// Whether `g` has a Resize or Upsample with constant scales, which is what
// SettleResizeSizesOnGraph is about.
bool HasConstantResizeScales(const onnx::Graph& g);

// Make the output size of every Resize and Upsample in `g` with constant scales
// unambiguous. The size is floor(size * scale), which onnxruntime computes in
// float32 and ONNX's own inference, also the one onnxruntime runs when it loads
// a model, in float64. A scale such as float32(35 / 18) gives 35 in the first
// and 34 in the second. An exporter that leaves the scale to be computed at
// runtime hides that, but once it is folded, the model no longer loads. The
// size of the first is kept: the scales are replaced by the sizes where that is
// the same computation, otherwise, for an interpolation, the scale is raised to
// the next float32.
// Needs up to date shapes, and forgets those that follow from a size it
// corrects. Returns whether anything changed.
bool SettleResizeSizesOnGraph(onnx::Graph& g);

// Rewrite every node of `model` whose lone output is provably a fully static
// shape-derived value into a `Constant` node, so the ordinary constant folder
// and optimizer can take it from there. Mutates `model` in place; a no-op
// leaves it byte-for-byte unchanged.
void _EvalPartialShape(onnx::ModelProto& model);

// Graph-native counterpart of _EvalPartialShape, reached without a
// ModelProto <-> Graph round trip. `model_local_functions` is forwarded
// unchanged to the InferShapesOnGraph call this makes internally (see that
// function's own doc comment, onnx/common/graph_shape_inference.h) --
// omitted (the default, empty) if the graph's owning model has no
// model-local functions, or the caller doesn't have them on hand. Returns
// whether anything changed.
bool _EvalPartialShapeOnGraph(
    onnx::Graph& g, const onnx::shape_inference::ModelLocalFunctionsMap&
                        model_local_functions = {});

// Unset the recurrent initial states of RNN/GRU/LSTM nodes in `graph` (and
// its nested subgraphs) that are provably all zeros (issue #314), so the
// batch-dependent subgraph that used to compute them becomes dead.
void EliminateZeroRnnInitialState(onnx::Graph& graph);
