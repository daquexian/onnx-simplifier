#include "sym_shape_infer.h"

#include <algorithm>
#include <functional>
#include <map>
#include <set>
#include <stdexcept>
#include <string>

#include "shaping_rules.h"

namespace onnxsim {
namespace {

std::optional<int64_t> ConcreteInt(const SymExpr& e) {
  if (e.is_symbolic()) return std::nullopt;
  return e.to_int();
}

// Ops whose output(0) shape equals input(0) shape. Elementwise ops with extra
// data inputs (Clip's min/max, PRelu's slope, LayerNormalization's scale/bias)
// still take their shape from input(0); so do the in-place scatters
// (ScatterND/ScatterElements), whose output has the shape of `data` (input 0)
// -- this is what lets M2 shape the causal-mask subgraph in encoder/decoder
// models like BART instead of stalling at Shape(ScatterND(...)).
bool IsUnaryShapePreserving(const std::string& op) {
  static const std::set<std::string> kUnary = {
      "Relu",
      "LeakyRelu",
      "PRelu",
      "Sigmoid",
      "HardSigmoid",
      "HardSwish",
      "Tanh",
      "Erf",
      "Gelu",
      "Exp",
      "Log",
      "Sqrt",
      "Reciprocal",
      "Neg",
      "Abs",
      "Sign",
      "Softmax",
      "LogSoftmax",
      "Hardmax",
      "Softplus",
      "Softsign",
      "Elu",
      "Selu",
      "Celu",
      "Mish",
      "Cast",
      "CastLike",
      "Identity",
      "Clip",
      "Round",
      "Floor",
      "Ceil",
      "Not",
      "Shrink",
      "ThresholdedRelu",
      "LayerNormalization",
      "BatchNormalization",
      "InstanceNormalization",
      "GroupNormalization",
      "RMSNormalization",
      "SimplifiedLayerNormalization",
      "Dropout",
      "LpNormalization",
      "QuantizeLinear",
      "DequantizeLinear",
      "ScatterND",
      "ScatterElements",
  };
  return kUnary.count(op) != 0;
}

// Ops that broadcast their (n) inputs to a common shape.
bool IsBroadcastNary(const std::string& op) {
  static const std::set<std::string> kBroadcast = {
      "Add",         "Sub",        "Mul",       "Div",        "Pow",
      "Mod",         "Max",        "Min",       "Mean",       "Sum",
      "Greater",     "Less",       "Equal",     "And",        "Or",
      "Xor",         "BitwiseAnd", "BitwiseOr", "BitwiseXor", "GreaterOrEqual",
      "LessOrEqual",
  };
  return kBroadcast.count(op) != 0;
}

// The dispatch layer: reads each node's operands and attributes out of the
// SymGraph, then calls the pure rule in shaping_rules.h. The rules themselves
// (broadcasting, Reshape's 0/-1, Conv/pool output sizes, ...) live there.
class ShapeInferer {
 public:
  // The value of an integer tensor, or nullptr if it is unknown.
  using ValueOf = std::function<const SymTensor*(const std::string&)>;

  // `shapes` holds the known shapes, and receives the inferred ones.
  ShapeInferer(std::map<std::string, SymShape>& shapes, ValueOf value_of)
      : shapes_(shapes), value_of_(std::move(value_of)) {}

  void Visit(const SymNode& node) {
    if (node.output.empty()) return;
    try {
      if (node.op_type == "Split") {
        VisitSplit(node);
      } else {
        Record(node.output[0], Infer(node));
      }
    } catch (const std::overflow_error&) {
      // A size that does not fit 64 bits: left unknown.
    }
  }

 private:
  void Record(const std::string& name, std::optional<SymShape> shape) {
    if (!shape || name.empty()) return;
    auto [known, inserted] = shapes_.try_emplace(name, *shape);
    if (inserted) return;
    // A size that was known already is worth more than a symbol for it.
    if (known->second.size() == shape->size()) {
      for (std::size_t i = 0; i < shape->size(); ++i) {
        if ((*shape)[i].is_symbolic() && !known->second[i].is_symbolic())
          (*shape)[i] = known->second[i];
      }
    }
    known->second = std::move(*shape);
  }

  // Only the size along the axis differs from the input's, and only that is
  // left to a symbol if the parts are not given.
  void VisitSplit(const SymNode& node) {
    if (node.input.empty()) return;
    const auto x = Operand(node.input[0]);
    if (!x) return;
    int64_t axis = IntAttr(node, "axis", 0).value();
    if (axis < 0) axis += static_cast<int64_t>(x->size());
    if (axis < 0 || axis >= static_cast<int64_t>(x->size())) return;
    const auto parts = IntListOperand(node, "split", 1);
    for (std::size_t i = 0; i < node.output.size(); ++i) {
      SymShape shape = *x;
      if (parts && i < parts->size()) {
        shape[axis] = SymExpr((*parts)[i]);
      } else {
        const SymShape* known = Shape(node.output[i]);
        shape[axis] =
            known && known->size() == x->size() ? (*known)[axis] : fresh_();
      }
      Record(node.output[i], std::move(shape));
    }
  }

  const SymShape* Shape(const std::string& name) const {
    if (name.empty()) return nullptr;
    auto it = shapes_.find(name);
    return it == shapes_.end() ? nullptr : &it->second;
  }

  // A copy of the known shape of `name`, or nullopt if it is unknown.
  std::optional<SymShape> Operand(const std::string& name) const {
    const SymShape* s = Shape(name);
    if (!s) return std::nullopt;
    return *s;
  }

  std::optional<int64_t> IntAttr(const SymNode& node, const std::string& name,
                                 int64_t fallback) const {
    if (const SymAttr* a = node.attr(name)) {
      if (a->i) return *a->i;
    }
    return fallback;
  }

  static bool HasInput(const SymNode& node, std::size_t index) {
    return index < node.input.size() && !node.input[index].empty();
  }

  // The int list from attribute `attr_name`, else from the value of input
  // `input_index` (opset >= 13 moved axes/starts/... to data inputs). Requires
  // every element concrete.
  std::optional<std::vector<int64_t>> IntListOperand(
      const SymNode& node, const std::string& attr_name,
      std::size_t input_index) const {
    if (const SymAttr* a = node.attr(attr_name)) return a->ints;
    if (HasInput(node, input_index)) {
      if (const SymTensor* value = value_of_(node.input[input_index])) {
        std::vector<int64_t> out;
        for (const SymExpr& e : value->data) {
          auto c = ConcreteInt(e);
          if (!c) return std::nullopt;
          out.push_back(*c);
        }
        return out;
      }
    }
    return std::nullopt;
  }

  // auto_pad other than its default. The rules only know explicit pads.
  static bool HasAutoPad(const SymNode& node) {
    const SymAttr* a = node.attr("auto_pad");
    return a && a->s != "NOTSET" && !a->s.empty();
  }

  // Conv/pool attributes as plain values. An absent attribute becomes an empty
  // vector, which the rules read as the per-axis default.
  shaping::WindowAttrs WindowAttrsOf(const SymNode& node) const {
    shaping::WindowAttrs a;
    if (const SymAttr* s = node.attr("strides")) a.strides = s->ints;
    if (const SymAttr* d = node.attr("dilations")) a.dilations = d->ints;
    if (const SymAttr* p = node.attr("pads")) a.pads = p->ints;
    a.ceil_mode = IntAttr(node, "ceil_mode", 0).value() != 0;
    return a;
  }

  // --- dispatch -----------------------------------------------------------

  std::optional<SymShape> Infer(const SymNode& node) {
    const std::string& op = node.op_type;
    if (op == "MatMul") return InferMatMul(node);
    if (op == "Gemm") return InferGemm(node);
    if (op == "Conv") return InferConvPool(node, /*is_pool=*/false);
    if (op == "ConvTranspose") return InferConvTranspose(node);
    if (op == "Resize") return InferResize(node);
    if (op == "Shape") return InferShape(node);
    if (op == "ConstantOfShape") return InferConstantOfShape(node);
    if (op == "Range") return InferRange(node);
    if (op == "MaxPool" || op == "AveragePool" || op == "LpPool")
      return InferConvPool(node, /*is_pool=*/true);
    if (op == "GlobalAveragePool" || op == "GlobalMaxPool" ||
        op == "GlobalLpPool")
      return InferGlobalPool(node);
    if (op == "Transpose") return InferTranspose(node);
    if (op == "Concat") return InferConcat(node);
    if (op == "Flatten") return InferFlatten(node);
    if (op == "Reshape") return InferReshape(node);
    if (op == "Squeeze") return InferSqueeze(node);
    if (op == "Unsqueeze") return InferUnsqueeze(node);
    if (op == "Expand") return InferExpand(node);
    if (op == "Gather") return InferGather(node);
    if (op == "Slice") return InferSlice(node);
    if (op.rfind("Reduce", 0) == 0) return InferReduce(node);
    if (op == "Where") return InferWhere(node);
    if (IsUnaryShapePreserving(op)) {
      if (const SymShape* s = Shape(node.input.empty() ? "" : node.input[0]))
        return *s;
      return std::nullopt;
    }
    if (IsBroadcastNary(op)) return InferBroadcast(node);
    return std::nullopt;
  }

  std::optional<SymShape> InferBroadcast(const SymNode& node) {
    std::vector<SymShape> ins;
    for (const std::string& name : node.input) {
      if (name.empty()) continue;
      auto s = Operand(name);
      if (!s) return std::nullopt;
      ins.push_back(std::move(*s));
    }
    if (ins.empty()) return std::nullopt;
    return shaping::Broadcast(ins, fresh_);
  }

  std::optional<SymShape> InferWhere(const SymNode& node) {
    if (node.input.size() < 3) return std::nullopt;
    std::vector<SymShape> ins;
    for (int i = 0; i < 3; ++i) {
      auto s = Operand(node.input[i]);
      if (!s) return std::nullopt;
      ins.push_back(std::move(*s));
    }
    return shaping::Broadcast(ins, fresh_);
  }

  std::optional<SymShape> InferMatMul(const SymNode& node) {
    if (node.input.size() < 2) return std::nullopt;
    auto a = Operand(node.input[0]);
    auto b = Operand(node.input[1]);
    if (!a || !b) return std::nullopt;
    return shaping::MatMul(*a, *b, fresh_);
  }

  std::optional<SymShape> InferGemm(const SymNode& node) {
    if (node.input.size() < 2) return std::nullopt;
    auto a = Operand(node.input[0]);
    auto b = Operand(node.input[1]);
    if (!a || !b) return std::nullopt;
    return shaping::Gemm(*a, *b, IntAttr(node, "transA", 0).value() != 0,
                         IntAttr(node, "transB", 0).value() != 0);
  }

  // Conv (kernel from the weight) and pooling (kernel from kernel_shape).
  std::optional<SymShape> InferConvPool(const SymNode& node, bool is_pool) {
    if (node.input.empty() || HasAutoPad(node)) return std::nullopt;
    auto x = Operand(node.input[0]);
    if (!x) return std::nullopt;
    const shaping::WindowAttrs attrs = WindowAttrsOf(node);
    if (!is_pool) {
      if (node.input.size() < 2) return std::nullopt;
      auto w = Operand(node.input[1]);
      if (!w) return std::nullopt;
      return shaping::Conv(*x, *w, attrs, fresh_);
    }
    const SymAttr* k = node.attr("kernel_shape");
    if (!k) return std::nullopt;
    return shaping::Pool(*x, k->ints, attrs, fresh_);
  }

  std::optional<SymShape> InferConvTranspose(const SymNode& node) {
    if (node.input.size() < 2 || HasAutoPad(node) || node.attr("output_shape"))
      return std::nullopt;
    auto x = Operand(node.input[0]);
    auto w = Operand(node.input[1]);
    if (!x || !w) return std::nullopt;
    std::vector<int64_t> output_padding;
    if (const SymAttr* p = node.attr("output_padding"))
      output_padding = p->ints;
    return shaping::ConvTranspose(*x, *w, IntAttr(node, "group", 1).value(),
                                  WindowAttrsOf(node), output_padding);
  }

  // Only a Resize to explicit sizes for all axes. Its scales are floats, which
  // have no SymTensor.
  std::optional<SymShape> InferResize(const SymNode& node) {
    const SymAttr* policy = node.attr("keep_aspect_ratio_policy");
    if (!HasInput(node, 3) || node.attr("axes") ||
        (policy && policy->s != "stretch"))
      return std::nullopt;
    const SymTensor* sizes = value_of_(node.input[3]);
    if (!sizes || !sizes->is_vector()) return std::nullopt;
    return sizes->data;
  }

  // A vector with an element per dimension, less what start/end leave out.
  std::optional<SymShape> InferShape(const SymNode& node) {
    if (node.input.empty() || node.attr("start") || node.attr("end"))
      return std::nullopt;
    const SymShape* x = Shape(node.input[0]);
    if (!x) return std::nullopt;
    return SymShape{SymExpr(static_cast<int64_t>(x->size()))};
  }

  std::optional<SymShape> InferConstantOfShape(const SymNode& node) {
    if (node.input.empty()) return std::nullopt;
    const SymTensor* target = value_of_(node.input[0]);
    if (!target || !target->is_vector()) return std::nullopt;
    return target->data;
  }

  // Counting up to a size, as index grids do.
  std::optional<SymShape> InferRange(const SymNode& node) {
    if (node.input.size() < 3) return std::nullopt;
    const SymTensor* start = value_of_(node.input[0]);
    const SymTensor* limit = value_of_(node.input[1]);
    const SymTensor* delta = value_of_(node.input[2]);
    if (!start || !limit || !delta || start->size() != 1 ||
        limit->size() != 1 || delta->size() != 1 ||
        ConcreteInt(start->data[0]) != 0 || ConcreteInt(delta->data[0]) != 1) {
      return std::nullopt;
    }
    // A negative limit would give no elements.
    if (!NonNegativeForAnySize(limit->data[0])) return std::nullopt;
    return SymShape{limit->data[0]};
  }

  std::optional<SymShape> InferGlobalPool(const SymNode& node) {
    if (node.input.empty()) return std::nullopt;
    auto x = Operand(node.input[0]);
    if (!x) return std::nullopt;
    return shaping::GlobalPool(*x);
  }

  std::optional<SymShape> InferTranspose(const SymNode& node) {
    if (node.input.empty()) return std::nullopt;
    auto x = Operand(node.input[0]);
    if (!x) return std::nullopt;
    std::optional<std::vector<int64_t>> perm;
    if (const SymAttr* a = node.attr("perm")) perm = a->ints;
    return shaping::Transpose(*x, perm);
  }

  std::optional<SymShape> InferConcat(const SymNode& node) {
    std::vector<SymShape> ins;
    for (const std::string& name : node.input) {
      auto s = Operand(name);
      if (!s) return std::nullopt;
      ins.push_back(std::move(*s));
    }
    return shaping::Concat(ins, IntAttr(node, "axis", 0).value());
  }

  std::optional<SymShape> InferFlatten(const SymNode& node) {
    if (node.input.empty()) return std::nullopt;
    auto x = Operand(node.input[0]);
    if (!x) return std::nullopt;
    return shaping::Flatten(*x, IntAttr(node, "axis", 1).value());
  }

  std::optional<SymShape> InferReshape(const SymNode& node) {
    if (node.input.size() < 2) return std::nullopt;
    SymShape target;
    if (const SymTensor* value = value_of_(node.input[1])) {
      target = value->data;
    } else {
      return std::nullopt;
    }
    const bool allowzero = IntAttr(node, "allowzero", 0).value() != 0;
    for (const SymExpr& e : target) {
      // Only a constant can be told to be a -1. The rule reads a 0 as a copy of
      // the input's dimension.
      if (e.is_symbolic() ? !NonNegativeForAnySize(e)
                          : (allowzero && e.is_zero())) {
        return std::nullopt;
      }
    }
    // The input shape may be unknown; the rule then makes fresh symbols.
    return shaping::ReshapeTo(Operand(node.input[0]), target, fresh_);
  }

  std::optional<SymShape> InferSqueeze(const SymNode& node) {
    if (node.input.empty()) return std::nullopt;
    auto x = Operand(node.input[0]);
    if (!x) return std::nullopt;
    auto axes = IntListOperand(node, "axes", 1);
    if (!axes && HasInput(node, 1)) return std::nullopt;
    return shaping::Squeeze(*x, axes);
  }

  std::optional<SymShape> InferUnsqueeze(const SymNode& node) {
    if (node.input.empty()) return std::nullopt;
    auto x = Operand(node.input[0]);
    auto axes = IntListOperand(node, "axes", 1);
    if (!x || !axes) return std::nullopt;
    return shaping::Unsqueeze(*x, *axes);
  }

  std::optional<SymShape> InferExpand(const SymNode& node) {
    if (node.input.size() < 2) return std::nullopt;
    auto x = Operand(node.input[0]);
    if (!x) return std::nullopt;
    if (auto target = IntListOperand(node, "shape", 1)) {
      return shaping::Expand(*x, *target, fresh_);
    }
    const SymTensor* target = value_of_(node.input[1]);
    if (!target || !target->is_vector()) return std::nullopt;
    return shaping::Broadcast({*x, target->data}, fresh_);
  }

  std::optional<SymShape> InferGather(const SymNode& node) {
    if (node.input.size() < 2) return std::nullopt;
    auto data = Operand(node.input[0]);
    auto idx = Operand(node.input[1]);
    if (!data || !idx) return std::nullopt;
    return shaping::Gather(*data, *idx, IntAttr(node, "axis", 0).value());
  }

  std::optional<SymShape> InferSlice(const SymNode& node) {
    if (node.input.empty()) return std::nullopt;
    auto x = Operand(node.input[0]);
    if (!x) return std::nullopt;
    auto starts = IntListOperand(node, "starts", 1);
    auto ends = IntListOperand(node, "ends", 2);
    auto axes = IntListOperand(node, "axes", 3);
    auto steps = IntListOperand(node, "steps", 4);
    if (!starts || !ends) return std::nullopt;
    // Present but unknown is not the same as absent, which has a default.
    if ((!axes && HasInput(node, 3)) || (!steps && HasInput(node, 4)))
      return std::nullopt;
    return shaping::Slice(*x, *starts, *ends, axes, steps, fresh_);
  }

  std::optional<SymShape> InferReduce(const SymNode& node) {
    if (node.input.empty()) return std::nullopt;
    auto x = Operand(node.input[0]);
    if (!x) return std::nullopt;
    const bool keepdims = IntAttr(node, "keepdims", 1).value() != 0;
    auto axes = IntListOperand(node, "axes", 1);
    if (!axes && HasInput(node, 1)) return std::nullopt;
    const bool noop_empty =
        IntAttr(node, "noop_with_empty_axes", 0).value() != 0;
    return shaping::Reduce(*x, keepdims, axes, noop_empty);
  }

  std::map<std::string, SymShape>& shapes_;
  ValueOf value_of_;
  shaping::FreshDims fresh_;
};

}  // namespace

std::map<std::string, SymShape> InferSymbolicShapes(const ShapeGraph& graph) {
  std::map<std::string, SymShape> shapes = graph.value_info;
  ShapeInferer inferer(shapes, [&](const std::string& name) {
    auto it = graph.initializer.find(name);
    return it == graph.initializer.end() ? nullptr : &it->second;
  });
  for (const SymNode& node : graph.node) inferer.Visit(node);
  return shapes;
}

ShapesAndValues EvaluateShapesAndValues(SymGraph graph) {
  SymValueEvaluator values(graph);
  ShapeInferer shapes(
      graph.shape, [&](const std::string& name) { return values.Value(name); });
  for (const SymNode& node : graph.node) {
    shapes.Visit(node);
    values.Visit(node);
  }
  return {std::move(graph.shape), values.Take()};
}

}  // namespace onnxsim
