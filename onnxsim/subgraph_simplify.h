#pragma once

#include <onnx/onnx_pb.h>

#include <functional>

namespace onnxsim {

// Simplifies the main graph of a self-contained model in place.
using MainGraphSimplifier = std::function<void(onnx::ModelProto&)>;

// Simplifies every If/Loop/Scan body in ``model``'s main graph, and the bodies
// nested in them, with ``simplify``. Returns whether there was any such body;
// if so the main graph is worth simplifying again, since bodies may no longer
// use some of its values.
//
// Each body is handed to ``simplify`` as a model of its own. A constant that
// the body takes from an enclosing graph is a constant there too, and any other
// captured value is a graph input. Constants that come back unchanged stay in
// the enclosing graph, so shared weights stay shared.
//
// A body keeps its inputs and outputs. It is left as it is when it cannot be
// expressed as a model (e.g. a captured value of unknown type) or when its
// simplified form does not fit back in.
bool SimplifySubgraphs(onnx::ModelProto& model,
                       const MainGraphSimplifier& simplify);

}  // namespace onnxsim
