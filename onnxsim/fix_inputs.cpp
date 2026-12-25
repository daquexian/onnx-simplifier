// SPDX-License-Identifier: Apache-2.0
#include "fix_inputs.h"

#include <clocale>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <limits>
#include <set>
#include <stdexcept>

#include "pass_registry.h"

namespace onnxsim {

namespace {

[[noreturn]] void Fail(const std::string& input, const std::string& what) {
  throw std::invalid_argument("fix_inputs: input '" + input + "': " + what);
}

std::string Trim(const std::string& s) {
  const char* ws = " \t\r\n";
  const size_t begin = s.find_first_not_of(ws);
  if (begin == std::string::npos) {
    return "";
  }
  return s.substr(begin, s.find_last_not_of(ws) - begin + 1);
}

std::vector<std::string> SplitElements(const std::string& text) {
  std::vector<std::string> out;
  size_t start = 0;
  while (true) {
    const size_t comma = text.find(',', start);
    out.push_back(Trim(text.substr(start, comma - start)));
    if (comma == std::string::npos) {
      return out;
    }
    start = comma + 1;
  }
}

int64_t ParseInt(const std::string& input, const std::string& text, int64_t lo,
                 int64_t hi) {
  size_t used = 0;
  long long value = 0;
  try {
    value = std::stoll(text, &used);
  } catch (const std::exception&) {
    used = 0;
  }
  if (used == 0 || used != text.size()) {
    Fail(input, "'" + text + "' is not an integer in range");
  }
  if (value < lo || value > hi) {
    Fail(input, "'" + text + "' does not fit the input's element type");
  }
  return value;
}

uint64_t ParseUInt(const std::string& input, const std::string& text) {
  size_t used = 0;
  unsigned long long value = 0;
  // stoull accepts and wraps a leading minus sign.
  if (!text.empty() && text[0] != '-') {
    try {
      value = std::stoull(text, &used);
    } catch (const std::exception&) {
      used = 0;
    }
  }
  if (used == 0 || used != text.size()) {
    Fail(input, "'" + text + "' is not an unsigned integer in range");
  }
  return value;
}

// [+-] digits [. digits] [(e|E) [+-] digits], with a digit before or after the
// point.
bool IsDecimal(const std::string& text) {
  size_t i = 0;
  const auto sign = [&] {
    if (i < text.size() && (text[i] == '+' || text[i] == '-')) {
      ++i;
    }
  };
  const auto digits = [&] {
    const size_t begin = i;
    while (i < text.size() && text[i] >= '0' && text[i] <= '9') {
      ++i;
    }
    return i - begin;
  };
  sign();
  size_t mantissa = digits();
  if (i < text.size() && text[i] == '.') {
    ++i;
    mantissa += digits();
  }
  if (mantissa == 0) {
    return false;
  }
  if (i < text.size() && (text[i] == 'e' || text[i] == 'E')) {
    ++i;
    sign();
    if (digits() == 0) {
      return false;
    }
  }
  return i == text.size();
}

double ParseFloat(const std::string& input, const std::string& text) {
  if (text == "inf" || text == "+inf") {
    return std::numeric_limits<double>::infinity();
  }
  if (text == "-inf") {
    return -std::numeric_limits<double>::infinity();
  }
  if (text == "nan") {
    return std::numeric_limits<double>::quiet_NaN();
  }
  // Not a string stream: in the llvm-mingw Windows wheels `stream >> value`
  // rejects a plain "1" on some runs. strtod follows the process locale's
  // decimal separator, so it is given that one, and only for a decimal number.
  std::string number = text;
  double value = 0;
  bool ok = IsDecimal(text);
  if (ok) {
    const size_t point = number.find('.');
    if (point != std::string::npos) {
      number.replace(point, 1, std::localeconv()->decimal_point);
    }
    char* end = nullptr;
    value = std::strtod(number.c_str(), &end);
    ok = end == number.c_str() + number.size() && std::isfinite(value);
  }
  if (!ok) {
    Fail(input, "'" + text + "' is not a number");
  }
  return value;
}

template <typename T>
int32_t ParseSmallInt(const std::string& input, const std::string& text) {
  return static_cast<int32_t>(ParseInt(input, text,
                                       std::numeric_limits<T>::min(),
                                       std::numeric_limits<T>::max()));
}

// Appends one element to the typed field `t`'s data type is stored in.
void AppendElement(const std::string& input, const std::string& text,
                   onnx::TensorProto& t) {
  switch (t.data_type()) {
    case onnx::TensorProto::FLOAT: {
      const double value = ParseFloat(input, text);
      if (std::isfinite(value) &&
          std::fabs(value) > std::numeric_limits<float>::max()) {
        Fail(input, "'" + text + "' does not fit the input's element type");
      }
      t.add_float_data(static_cast<float>(value));
      return;
    }
    case onnx::TensorProto::DOUBLE:
      t.add_double_data(ParseFloat(input, text));
      return;
    case onnx::TensorProto::INT64:
      t.add_int64_data(ParseInt(input, text,
                                std::numeric_limits<int64_t>::min(),
                                std::numeric_limits<int64_t>::max()));
      return;
    case onnx::TensorProto::INT32:
      t.add_int32_data(ParseSmallInt<int32_t>(input, text));
      return;
    case onnx::TensorProto::INT16:
      t.add_int32_data(ParseSmallInt<int16_t>(input, text));
      return;
    case onnx::TensorProto::INT8:
      t.add_int32_data(ParseSmallInt<int8_t>(input, text));
      return;
    case onnx::TensorProto::UINT16:
      t.add_int32_data(ParseSmallInt<uint16_t>(input, text));
      return;
    case onnx::TensorProto::UINT8:
      t.add_int32_data(ParseSmallInt<uint8_t>(input, text));
      return;
    case onnx::TensorProto::UINT64:
      t.add_uint64_data(ParseUInt(input, text));
      return;
    case onnx::TensorProto::UINT32: {
      const uint64_t value = ParseUInt(input, text);
      if (value > std::numeric_limits<uint32_t>::max()) {
        Fail(input, "'" + text + "' does not fit the input's element type");
      }
      t.add_uint64_data(value);
      return;
    }
    case onnx::TensorProto::BOOL:
      if (text == "true" || text == "True" || text == "1") {
        t.add_int32_data(1);
      } else if (text == "false" || text == "False" || text == "0") {
        t.add_int32_data(0);
      } else {
        Fail(input, "'" + text + "' is not a bool (true/false/1/0)");
      }
      return;
    default:
      Fail(input,
           "unsupported element type " +
               onnx::TensorProto_DataType_Name(
                   static_cast<onnx::TensorProto_DataType>(t.data_type())));
  }
}

onnx::TensorProto MakeTensor(const onnx::ValueInfoProto& vi,
                             const std::string& text) {
  const std::string& name = vi.name();
  if (!vi.type().has_tensor_type()) {
    Fail(name, "only tensor inputs can be fixed");
  }
  const auto& type = vi.type().tensor_type();
  if (!type.has_shape()) {
    Fail(name, "the model declares no shape for it");
  }
  const std::vector<std::string> elements = SplitElements(text);
  const int64_t count = static_cast<int64_t>(elements.size());

  int unknown = -1;
  int64_t known = 1;
  for (int i = 0; i < type.shape().dim_size(); ++i) {
    const auto& dim = type.shape().dim(i);
    if (dim.has_dim_value()) {
      known *= dim.dim_value();
    } else if (unknown >= 0) {
      Fail(name, "its shape has more than one unknown dim");
    } else {
      unknown = i;
    }
  }
  int64_t inferred = 0;
  if (unknown >= 0) {
    if (known <= 0 || count % known != 0) {
      Fail(name, std::to_string(count) +
                     " element(s) do not match its declared shape");
    }
    inferred = count / known;
  } else if (count != known && count != 1) {
    Fail(name, "expected " + std::to_string(known) + " element(s) or 1, got " +
                   std::to_string(count));
  }

  onnx::TensorProto t;
  t.set_data_type(type.elem_type());
  for (int i = 0; i < type.shape().dim_size(); ++i) {
    t.add_dims(i == unknown ? inferred : type.shape().dim(i).dim_value());
  }
  const int64_t total = unknown >= 0 ? count : known;
  for (int64_t i = 0; i < total; ++i) {
    AppendElement(name, elements[count == 1 ? 0 : static_cast<size_t>(i)], t);
  }
  return t;
}

}  // namespace

onnx::ModelProto FixInputs(
    const onnx::ModelProto& model,
    const std::vector<std::pair<std::string, std::string>>& values) {
  onnx::ModelProto out = model;
  if (values.empty()) {
    return out;
  }
  onnx::GraphProto& graph = *out.mutable_graph();

  std::set<std::string> fixed;
  std::vector<onnx::NodeProto> constants;
  for (const auto& [name, text] : values) {
    if (!fixed.insert(name).second) {
      Fail(name, "given more than once");
    }
    const onnx::ValueInfoProto* input = nullptr;
    for (const auto& vi : graph.input()) {
      if (vi.name() == name) {
        input = &vi;
      }
    }
    if (input == nullptr) {
      Fail(name, "the model has no such input");
    }
    onnx::NodeProto node;
    node.set_op_type("Constant");
    node.add_output(name);
    auto* attr = node.add_attribute();
    attr->set_name("value");
    attr->set_type(onnx::AttributeProto::TENSOR);
    *attr->mutable_t() = MakeTensor(*input, text);
    constants.push_back(std::move(node));
  }

  for (int i = graph.input_size() - 1; i >= 0; --i) {
    if (fixed.count(graph.input(i).name()) != 0) {
      graph.mutable_input()->DeleteSubrange(i, 1);
    }
  }
  for (int i = graph.initializer_size() - 1; i >= 0; --i) {
    if (fixed.count(graph.initializer(i).name()) != 0) {
      graph.mutable_initializer()->DeleteSubrange(i, 1);
    }
  }
  // Constant nodes rather than initializers: before IR version 4 an
  // initializer has to be a graph input as well. They go first to keep the
  // nodes topologically sorted.
  const int old_size = graph.node_size();
  for (auto& node : constants) {
    *graph.add_node() = std::move(node);
  }
  const int added = static_cast<int>(constants.size());
  for (int i = old_size - 1; i >= 0; --i) {
    graph.mutable_node()->SwapElements(i, i + added);
  }
  return out;
}

void RegisterFixInputsPass() {
  PassInfo p;
  p.name = "fix_inputs";
  p.category = "transform";
  p.description =
      "Replaces graph inputs by constants of their declared element type and "
      "shape, so that simplification can use the values -- for example to "
      "unroll a Loop whose trip count is a model input. The inputs are removed "
      "from the model. Also available as onnxsim.simplify(fix_inputs=...) and "
      "`onnxsim --fix-input`.";
  p.options = {
      Opt("values", PassOptionType::kStringPairList, "",
          "[[input name, value], ...]; a value is its elements in row-major "
          "order separated by commas, or a single element for all of them"),
  };
  p.run = [](const PassArgs& a) {
    PassResult r;
    r.model = FixInputs(a.model(0), a.GetStringPairList("values"));
    return r;
  };
  RegisterPass(std::move(p));
}

}  // namespace onnxsim
