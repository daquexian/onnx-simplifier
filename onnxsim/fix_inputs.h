// SPDX-License-Identifier: Apache-2.0
//
// Turns graph inputs into constants. A model may take a value as a runtime
// input that a given deployment never changes -- a Loop's trip count, a
// threshold, a mode flag -- and as long as it is an input, nothing that depends
// on it can be simplified (a Loop is only unrolled when its trip count is
// known). Registered as the pass "fix_inputs", so every binding has it.

#pragma once

#include <onnx/onnx_pb.h>

#include <string>
#include <utility>
#include <vector>

namespace onnxsim {

// Replaces each named graph input by a Constant node of the input's declared
// element type and shape. `values` pairs an input name with its elements in
// row-major order, separated by commas ("4", "1,3,224,224", "true").
//
// A single element fills a fully static shape. One unknown dim is inferred from
// the number of elements; more than one is an error, and so is an input that
// declares no shape at all. An initializer giving the input a default value is
// dropped.
//
// Throws std::invalid_argument for an unknown or repeated input name, an
// unsupported element type, an element that does not parse as or fit in that
// type, or a number of elements that does not match the shape.
onnx::ModelProto FixInputs(
    const onnx::ModelProto& model,
    const std::vector<std::pair<std::string, std::string>>& values);

// Called by RegisterBuiltinPasses().
void RegisterFixInputsPass();

}  // namespace onnxsim
