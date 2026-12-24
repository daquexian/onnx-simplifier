#include "graph_grad.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "raw_data_le.h"

// The gradient is not written here. It is emitted by the machine-checked
// `backward` of nfcxx's lean/Autograd, compiled to C and linked into this
// library (third_party/proved_autograd; docs/proved-grad.md says what is
// proved and what is not). This file is the client: it hands the slice over
// as it is -- shapes, integer constants, nodes with their attributes -- and
// writes down the nodes and initializers that come back. onnxsim/proved_grad.py
// is the same client in Python, and the two are held to each other byte for
// byte (tests/test_proved_grad.py): same lines in, same builder afterwards.
//
// The formats are in nfcxx's lean/Autograd/Onnx.lean (what goes in) and
// Emit.lean (what comes back).

#ifndef ONNXSIM_NO_PROVED_AUTOGRAD
extern "C" {
char* leanrt_call_string(const char* in, size_t n, size_t* out_len);
void leanrt_free_string(char* s);
const char* leanrt_last_panic(void);
}
#endif

namespace {

using Shape = std::vector<int64_t>;

// The text format separates names by spaces and lines by newlines; `~` stands
// for an operand left out, and `?` starts a name of the library's.
std::string Token(const std::string& name) {
  bool bad = name.empty() || name == "~" || name[0] == '?';
  for (unsigned char ch : name) bad = bad || std::isspace(ch);
  if (bad) {
    throw UnsupportedOpError("tensor name '" + name +
                             "' cannot be passed to the proved autograd");
  }
  return name;
}

// A float as Python's repr writes it (the shortest digits that read back as
// the same number; "1.0", "1e-05"), so both clients send the same text.
std::string FloatText(double value) {
  if (std::isnan(value)) return "nan";
  if (std::isinf(value)) return value < 0 ? "-inf" : "inf";
  char buffer[64];
  const auto result = std::to_chars(buffer, buffer + sizeof(buffer), value,
                                    std::chars_format::scientific);
  const std::string text(buffer, result.ptr);  // [-]d[.ddd]e[+-]XX
  const size_t e = text.find('e');
  const bool negative = text[0] == '-';
  std::string digits;
  for (size_t i = negative ? 1 : 0; i < e; ++i) {
    if (text[i] != '.') digits += text[i];
  }
  const int exponent = std::stoi(text.substr(e + 1));
  std::string out = negative ? "-" : "";
  if (exponent < -4 || exponent >= 16) {
    out += digits.substr(0, 1);
    if (digits.size() > 1) out += "." + digits.substr(1);
    out += exponent < 0 ? "e-" : "e+";
    const std::string magnitude = std::to_string(std::abs(exponent));
    out += (magnitude.size() < 2 ? "0" : "") + magnitude;
  } else if (exponent < 0) {
    out += "0." + std::string(static_cast<size_t>(-exponent - 1), '0') + digits;
  } else {
    const size_t whole = static_cast<size_t>(exponent) + 1;
    if (digits.size() <= whole) {
      out += digits + std::string(whole - digits.size(), '0') + ".0";
    } else {
      out += digits.substr(0, whole) + "." + digits.substr(whole);
    }
  }
  return out;
}

bool IsIntegerType(int32_t type) {
  switch (type) {
    case onnx::TensorProto::INT64:
    case onnx::TensorProto::INT32:
    case onnx::TensorProto::INT16:
    case onnx::TensorProto::INT8:
    case onnx::TensorProto::UINT8:
    case onnx::TensorProto::UINT16:
    case onnx::TensorProto::UINT32:
    case onnx::TensorProto::UINT64:
    case onnx::TensorProto::BOOL:
      return true;
    default:
      return false;
  }
}

size_t ElementSize(int32_t type) {
  switch (type) {
    case onnx::TensorProto::INT64:
    case onnx::TensorProto::UINT64:
      return 8;
    case onnx::TensorProto::INT32:
    case onnx::TensorProto::UINT32:
      return 4;
    case onnx::TensorProto::INT16:
    case onnx::TensorProto::UINT16:
      return 2;
    default:
      return 1;
  }
}

// The values of an integer (or boolean) tensor, row-major.
std::vector<int64_t> IntegerValues(const onnx::TensorProto& tensor) {
  std::vector<int64_t> values;
  const int32_t type = tensor.data_type();
  if (!tensor.raw_data().empty()) {
    const std::string& raw = tensor.raw_data();
    const size_t width = ElementSize(type);
    for (size_t at = 0; at + width <= raw.size(); at += width) {
      switch (type) {
        case onnx::TensorProto::INT64: {
          values.push_back(
              static_cast<int64_t>(onnxsim::LoadLE<int64_t>(raw.data() + at)));
          break;
        }
        case onnx::TensorProto::UINT64: {
          values.push_back(
              static_cast<int64_t>(onnxsim::LoadLE<uint64_t>(raw.data() + at)));
          break;
        }
        case onnx::TensorProto::INT32: {
          values.push_back(
              static_cast<int64_t>(onnxsim::LoadLE<int32_t>(raw.data() + at)));
          break;
        }
        case onnx::TensorProto::UINT32: {
          values.push_back(
              static_cast<int64_t>(onnxsim::LoadLE<uint32_t>(raw.data() + at)));
          break;
        }
        case onnx::TensorProto::INT16: {
          values.push_back(
              static_cast<int64_t>(onnxsim::LoadLE<int16_t>(raw.data() + at)));
          break;
        }
        case onnx::TensorProto::UINT16: {
          values.push_back(
              static_cast<int64_t>(onnxsim::LoadLE<uint16_t>(raw.data() + at)));
          break;
        }
        case onnx::TensorProto::INT8:
          values.push_back(static_cast<int8_t>(raw[at]));
          break;
        default:  // UINT8, BOOL
          values.push_back(static_cast<uint8_t>(raw[at]));
          break;
      }
    }
    return values;
  }
  if (type == onnx::TensorProto::INT64) {
    values.assign(tensor.int64_data().begin(), tensor.int64_data().end());
  } else if (type == onnx::TensorProto::UINT64 ||
             type == onnx::TensorProto::UINT32) {
    for (uint64_t v : tensor.uint64_data()) {
      values.push_back(static_cast<int64_t>(v));
    }
  } else {
    values.assign(tensor.int32_data().begin(), tensor.int32_data().end());
  }
  return values;
}

// The constants a slice can read: the builder's initializers and the Constant
// nodes of the slice (the first of a name wins, as in a graph).
std::map<std::string, onnx::TensorProto> ConstantsOf(
    const GraphBuilder& b, const std::vector<onnx::NodeProto>& nodes) {
  std::map<std::string, onnx::TensorProto> found;
  for (const onnx::TensorProto& tensor : b.initializer()) {
    found.emplace(tensor.name(), tensor);
  }
  for (const onnx::NodeProto& node : nodes) {
    if (node.op_type() != "Constant" ||
        !(node.domain().empty() || node.domain() == "ai.onnx")) {
      continue;
    }
    for (const onnx::AttributeProto& attr : node.attribute()) {
      onnx::TensorProto tensor;
      if (attr.name() == "value") {
        tensor = attr.t();
      } else if (attr.name() == "value_int") {
        tensor.set_data_type(onnx::TensorProto::INT64);
        tensor.add_int64_data(attr.i());
      } else if (attr.name() == "value_ints") {
        tensor.set_data_type(onnx::TensorProto::INT64);
        tensor.add_dims(attr.ints_size());
        for (int64_t v : attr.ints()) tensor.add_int64_data(v);
      } else if (attr.name() == "value_float") {
        tensor.set_data_type(onnx::TensorProto::FLOAT);
      } else if (attr.name() == "value_floats") {
        tensor.set_data_type(onnx::TensorProto::FLOAT);
        tensor.add_dims(attr.floats_size());
      } else {
        continue;
      }
      found.emplace(node.output(0), tensor);
    }
  }
  return found;
}

// An attribute as the library reads it: `name=i:INT`, `name=is:INT,INT`,
// `name=f:TEXT` or `name=s:TEXT`; anything else by its name alone, which is
// enough to refuse it.
std::string AttributeText(const onnx::AttributeProto& attr) {
  const std::string& name = attr.name();
  switch (attr.type()) {
    case onnx::AttributeProto::INT:
      return name + "=i:" + std::to_string(attr.i());
    case onnx::AttributeProto::INTS: {
      std::string text = name + "=is:";
      for (int i = 0; i < attr.ints_size(); ++i) {
        if (i) text += ",";
        text += std::to_string(attr.ints(i));
      }
      return text;
    }
    case onnx::AttributeProto::FLOAT:
      return name + "=f:" + FloatText(static_cast<double>(attr.f()));
    case onnx::AttributeProto::STRING:
      return name + "=s:" + Token(attr.s());
    default:
      return name + "=other:";
  }
}

// The words of a line. Split by hand: `stream >> word` asks the stream's
// locale what a space is, and in the llvm-mingw build of the extension that
// extraction gives no words at all.
std::vector<std::string> Words(const std::string& text) {
  std::vector<std::string> words;
  size_t at = 0;
  while (at < text.size()) {
    while (at < text.size() && (text[at] == ' ' || text[at] == '\t')) ++at;
    size_t end = at;
    while (end < text.size() && text[end] != ' ' && text[end] != '\t') ++end;
    if (end > at) words.push_back(text.substr(at, end - at));
    at = end;
  }
  return words;
}

std::vector<int64_t> Dims(const std::vector<std::string>& words, size_t at) {
  std::vector<int64_t> dims;
  if (words.size() <= at) return dims;
  std::istringstream in(words[at]);
  for (std::string part; std::getline(in, part, ',');) {
    if (!part.empty()) dims.push_back(std::stoll(part));
  }
  return dims;
}

// A float as the library writes it: a number, `recip:N` (1/N), `float:TEXT`
// (the number TEXT) or `min` (the most negative float).
float Number(const std::string& text) {
  if (text.rfind("recip:", 0) == 0) {
    return static_cast<float>(1.0 / std::stod(text.substr(6)));
  }
  if (text.rfind("float:", 0) == 0) {
    return static_cast<float>(std::stod(text.substr(6)));
  }
  if (text == "min") return std::numeric_limits<float>::lowest();
  return static_cast<float>(std::stod(text));
}

// `init NAME i64|f32 DIMS|VALUES` or `init NAME ones DIMS`. The library
// writes floats; in a builder set to double (GraphBuilder::SetFloatType) they
// are doubles, like every other constant of that graph.
onnx::TensorProto ReadInitializer(const std::string& line, int32_t float_type) {
  const size_t bar = line.find('|');
  const std::vector<std::string> words = Words(line.substr(0, bar));
  const std::vector<std::string> values = bar == std::string::npos
                                              ? std::vector<std::string>{}
                                              : Words(line.substr(bar + 1));
  onnx::TensorProto tensor;
  const std::string& kind = words.at(2);
  const std::vector<int64_t> dims = Dims(words, 3);
  for (int64_t d : dims) tensor.add_dims(d);
  std::string raw;
  if (kind == "i64") {
    tensor.set_data_type(onnx::TensorProto::INT64);
    for (const std::string& v : values) {
      int64_t n = std::stoll(v);
      // raw_data is little-endian whatever the host is.
      if (!onnxsim::kHostIsLittleEndian) onnxsim::ReverseBytes(&n, sizeof(n));
      raw.append(reinterpret_cast<const char*>(&n), sizeof(n));
    }
  } else {
    tensor.set_data_type(float_type);
    const auto append = [&](float f) {
      if (float_type == onnx::TensorProto::DOUBLE) {
        double d = f;
        if (!onnxsim::kHostIsLittleEndian) onnxsim::ReverseBytes(&d, sizeof(d));
        raw.append(reinterpret_cast<const char*>(&d), sizeof(d));
      } else {
        if (!onnxsim::kHostIsLittleEndian) onnxsim::ReverseBytes(&f, sizeof(f));
        raw.append(reinterpret_cast<const char*>(&f), sizeof(f));
      }
    };
    if (kind == "ones") {
      int64_t count = 1;
      for (int64_t d : dims) count *= d;
      for (int64_t i = 0; i < count; ++i) append(1.0f);
    } else {
      for (const std::string& v : values) append(Number(v));
    }
  }
  tensor.set_name(words.at(1));
  tensor.set_raw_data(raw);
  return tensor;
}

// `node OP OUT IN ...|K=V;K=V`. Attributes in the order of their names, as
// onnx.helper.make_node writes them. A Cast to float (a mask from a
// comparison) is a cast to the builder's float type.
onnx::NodeProto ReadNode(const std::string& line, int32_t float_type) {
  const size_t bar = line.find('|');
  const std::vector<std::string> words = Words(line.substr(0, bar));
  onnx::NodeProto node;
  for (size_t i = 3; i < words.size(); ++i) node.add_input(words[i]);
  node.add_output(words.at(2));
  node.set_op_type(words.at(1));
  std::map<std::string, std::vector<int64_t>> attrs;
  if (bar != std::string::npos) {
    std::istringstream in(line.substr(bar + 1));
    for (std::string part; std::getline(in, part, ';');) {
      const size_t eq = part.find('=');
      if (part.empty() || eq == std::string::npos) continue;
      std::vector<int64_t>& numbers = attrs[part.substr(0, eq)];
      std::istringstream values(part.substr(eq + 1));
      for (std::string v; std::getline(values, v, ',');) {
        numbers.push_back(std::stoll(v));
      }
    }
  }
  for (const auto& [name, numbers] : attrs) {
    onnx::AttributeProto* attr = node.add_attribute();
    attr->set_name(name);
    // Attributes that are lists of integers even when they hold one.
    if (name == "axes" || name == "perm" || numbers.size() > 1) {
      for (int64_t n : numbers) attr->add_ints(n);
      attr->set_type(onnx::AttributeProto::INTS);
    } else {
      const bool to_float = name == "to" && words.at(1) == "Cast" &&
                            numbers.at(0) == onnx::TensorProto::FLOAT;
      attr->set_i(to_float ? float_type : numbers.at(0));
      attr->set_type(onnx::AttributeProto::INT);
    }
  }
  return node;
}

struct Item {
  bool is_node = false;
  onnx::NodeProto node;
  onnx::TensorProto tensor;
};

struct Plan {
  std::map<std::string, std::optional<std::string>> wanted;
  std::vector<Item> items;
  SizeAssumptions assumed;
};

std::vector<std::string> Differentiate(const std::string& text) {
  const std::string result = ProvedDifferentiateText(text);
  std::vector<std::string> lines;
  std::istringstream in(result);
  for (std::string line; std::getline(in, line);) lines.push_back(line);
  if (!lines.empty() && lines[0] == "ok") {
    lines.erase(lines.begin());
    return lines;
  }
  if (!lines.empty() && lines[0].rfind("error: ", 0) == 0) {
    throw UnsupportedOpError(lines[0].substr(7));
  }
  throw std::runtime_error("unexpected answer from the proved autograd");
}

// A size that is another one plus or less a number (`L-1`, `L + 2`), as that
// size and the rest without spaces (`-1`); any other name has no rest.
std::pair<std::string, std::string> SplitShift(const std::string& size) {
  const size_t digits = size.find_last_not_of("0123456789");
  if (digits == std::string::npos || digits + 1 == size.size()) {
    return {size, ""};
  }
  const size_t sign = size.find_last_not_of(" \t", digits);
  if (sign == std::string::npos || sign == 0 ||
      (size[sign] != '-' && size[sign] != '+')) {
    return {size, ""};
  }
  const size_t end = size.find_last_not_of(" \t", sign - 1);
  if (end == std::string::npos) return {size, ""};
  return {size.substr(0, end + 1), size[sign] + size.substr(digits + 1)};
}

// One run of the library: the gradient of `output` (seeded by `seed`) against
// `targets`, all inputs of `nodes`. Nothing is added to `b` here.
Plan MakePlan(const GraphBuilder& b, const std::vector<onnx::NodeProto>& nodes,
              const std::map<std::string, GradShape>& shapes,
              const std::string& output, const std::string& seed,
              const std::vector<std::string>& targets, int64_t number,
              bool unify) {
  std::set<std::string> touched(targets.begin(), targets.end());
  touched.insert(output);
  for (const onnx::NodeProto& node : nodes) {
    for (const std::string& name : node.input()) {
      if (!name.empty()) touched.insert(name);
    }
    for (const std::string& name : node.output()) {
      if (!name.empty()) touched.insert(name);
    }
  }
  const std::map<std::string, onnx::TensorProto> constants =
      ConstantsOf(b, nodes);
  // A size only known when the graph runs becomes a symbol of the library's
  // text: s0, s1, ... for the names in the order they are met, u1, u2, ...
  // for each dimension without one. `called` is what the caller calls each.
  std::map<std::string, std::string> symbols;
  std::map<std::string, std::string> called;
  int64_t unnamed = 0;
  std::string text;
  // Emitted tensors are named PREFIX0, PREFIX1, ...; the library refuses a
  // prefix that some forward name starts with, so the builder's own counter
  // picks it. Tensors the translation adds to the forward side (the 0/1 form
  // of a Where's condition) get the other.
  text += "prefix " +
          Token(b.prefix() + "proved_" + std::to_string(number) + "_") + "\n";
  text += "fresh " +
          Token(b.prefix() + "pvin_" + std::to_string(number) + "_") + "\n";
  for (const std::string& name : touched) {
    const auto constant = constants.find(name);
    const auto shape = shapes.find(name);
    std::optional<GradShape> dims;
    if (shape != shapes.end()) {
      dims = shape->second;
    } else if (constant != constants.end()) {
      dims = GradShape();
      for (int64_t d : constant->second.dims()) dims->push_back({d, ""});
    }
    if (dims) {
      text += "tensor " + Token(name);
      for (size_t axis = 0; axis < dims->size(); ++axis) {
        const GradDim& d = (*dims)[axis];
        if (!d.name.empty()) {
          // A product (`2*N`, `N*L`) is one of its factors' symbols.
          std::string product;
          std::istringstream factors(d.name);
          for (std::string factor; std::getline(factors, factor, '*');) {
            const size_t first = factor.find_first_not_of(" \t");
            const size_t last = factor.find_last_not_of(" \t");
            factor = first == std::string::npos
                         ? std::string()
                         : factor.substr(first, last - first + 1);
            const bool number =
                !factor.empty() &&
                factor.find_first_not_of("0123456789") == std::string::npos;
            if (!number) {
              const auto [base, shift] = SplitShift(factor);
              auto found = symbols.find(base);
              if (found == symbols.end()) {
                found =
                    symbols.emplace(base, "s" + std::to_string(symbols.size()))
                        .first;
                called[found->second] = base;
              }
              factor = found->second + shift;
            }
            product += (product.empty() ? "" : "*") + factor;
          }
          text += " " + Token(product);
        } else if (d.value >= 0) {
          text += " " + std::to_string(d.value);
        } else {
          const std::string symbol = "u" + std::to_string(++unnamed);
          called[symbol] = name + "[" + std::to_string(axis) + "]";
          text += " " + symbol;
        }
      }
      text += "\n";
    }
    if (constant != constants.end() &&
        IsIntegerType(constant->second.data_type())) {
      const onnx::TensorProto& tensor = constant->second;
      text += "ints " + Token(name) + " ";
      if (tensor.dims_size() == 0) {
        text += "s";
      } else {
        for (int i = 0; i < tensor.dims_size(); ++i) {
          if (i) text += ",";
          text += std::to_string(tensor.dims(i));
        }
      }
      for (int64_t v : IntegerValues(tensor)) text += " " + std::to_string(v);
      text += "\n";
    }
  }
  for (const onnx::NodeProto& node : nodes) {
    const bool standard = node.domain().empty() || node.domain() == "ai.onnx";
    if (node.op_type() == "Constant" && standard) continue;
    text += "onnx " +
            Token(standard ? node.op_type()
                           : node.domain() + "::" + node.op_type()) +
            " " + std::to_string(node.output_size()) + " " +
            std::to_string(node.input_size());
    for (const std::string& name : node.output()) {
      text += " " + (name.empty() ? std::string("~") : Token(name));
    }
    for (const std::string& name : node.input()) {
      text += " " + (name.empty() ? std::string("~") : Token(name));
    }
    for (const onnx::AttributeProto& attr : node.attribute()) {
      text += " " + AttributeText(attr);
    }
    text += "\n";
  }
  text += "output " + Token(output) + "\n";
  text += "emit " + Token(seed) + "\n";
  text += "want";
  for (const std::string& target : targets) text += " " + Token(target);
  text += "\n";
  if (unify) text += "unify\n";

  Plan plan;
  std::map<std::string, std::optional<std::string>> grads;
  for (const std::string& line : Differentiate(text)) {
    try {
      if (line.rfind("grad ", 0) == 0) {
        const std::vector<std::string> words = Words(line);
        grads[words.at(1)] = words.at(2) == "-"
                                 ? std::optional<std::string>()
                                 : std::optional<std::string>(words.at(2));
      } else if (line.rfind("assume ", 0) == 0) {
        // A size is a product of symbols and numbers (`2*s0`).
        const std::vector<std::string> words = Words(line);
        std::vector<std::string> sides;
        for (size_t i = 1; i < words.size(); ++i) {
          std::string side;
          std::istringstream factors(words[i]);
          for (std::string factor; std::getline(factors, factor, '*');) {
            const auto [base, shift] = SplitShift(factor);
            const auto found = called.find(base);
            side += (side.empty() ? "" : "*") +
                    (found == called.end() ? base : found->second) + shift;
          }
          sides.push_back(side);
        }
        plan.assumed.emplace_back(sides.at(0), sides.at(1));
      } else if (line.rfind("init ", 0) == 0) {
        Item item;
        item.tensor = ReadInitializer(line, b.float_type());
        plan.items.push_back(std::move(item));
      } else if (line.rfind("node ", 0) == 0) {
        Item item;
        item.is_node = true;
        item.node = ReadNode(line, b.float_type());
        plan.items.push_back(std::move(item));
      } else if (!line.empty()) {
        throw std::runtime_error("unexpected line from the proved autograd: " +
                                 line);
      }

    } catch (const std::out_of_range&) {
      // A line that does not have the words its kind has: say which.
      throw std::runtime_error("malformed line from the proved autograd: '" +
                               line + "'");
    }
  }
  for (const std::string& target : targets) {
    const auto found = grads.find(target);
    plan.wanted[target] = found == grads.end() ? std::nullopt : found->second;
  }
  return plan;
}

}  // namespace

bool HasProvedAutograd() {
#ifdef ONNXSIM_NO_PROVED_AUTOGRAD
  return false;
#else
  return true;
#endif
}

std::string ProvedDifferentiateText(const std::string& text) {
#ifdef ONNXSIM_NO_PROVED_AUTOGRAD
  (void)text;
  throw std::runtime_error(
      "this build of onnxsim has no proved autograd library, so it cannot "
      "differentiate (docs/proved-grad.md)");
#else
  size_t length = 0;
  char* answer = leanrt_call_string(text.data(), text.size(), &length);
  if (answer == nullptr) {
    const char* why = leanrt_last_panic();
    throw std::runtime_error(std::string("the proved autograd failed: ") +
                             (why ? why : ""));
  }
  std::string result(answer, length);
  leanrt_free_string(answer);
  return result;
#endif
}

const std::set<std::string>& BackwardOps() {
  // The complete set of operators a gradient graph may contain; the library
  // writes everything with these (graph_grad.py's BACKWARD_OPS says why each
  // is there, and why Where, Expand, Shape and control flow are not).
  static const std::set<std::string>* ops = new std::set<std::string>{
      "Add",       "Cast",    "Concat", "Div",  "Exp", "Gather",   "Greater",
      "Identity",  "Less",    "MatMul", "Mul",  "Neg", "Pad",      "ReduceMean",
      "ReduceSum", "Reshape", "Slice",  "Sqrt", "Sub", "Transpose"};
  return *ops;
}

const std::set<std::string>& SupportedOps() {
  // graph_grad.py's SUPPORTED_OPS: what the proved implementation has a rule
  // for.
  static const std::set<std::string>* ops =
      new std::set<std::string>{"Abs",          "Add",
                                "AveragePool",  "BatchNormalization",
                                "Cast",         "Clip",
                                "Concat",       "Conv",
                                "DepthToSpace", "DequantizeLinear",
                                "Div",          "Dropout",
                                "Elu",          "Erf",
                                "Exp",          "Expand",
                                "Flatten",      "Gather",
                                "Gemm",         "GlobalAveragePool",
                                "Identity",     "InstanceNormalization",
                                "IsNaN",        "LayerNormalization",
                                "LeakyRelu",    "Log",
                                "LogSoftmax",   "MatMul",
                                "Max",          "MaxPool",
                                "Min",          "Mul",
                                "Neg",          "PRelu",
                                "Pad",          "QuantizeLinear",
                                "Reciprocal",   "ReduceMax",
                                "ReduceMean",   "ReduceMin",
                                "ReduceSum",    "Relu",
                                "Reshape",      "Sigmoid",
                                "Slice",        "Softmax",
                                "Softplus",     "Split",
                                "Sqrt",         "Squeeze",
                                "Sub",          "Tanh",
                                "Transpose",    "Unsqueeze",
                                "Where"};
  return *ops;
}

std::map<std::string, std::string> BuildBackward(
    GraphBuilder& b, const std::vector<onnx::NodeProto>& nodes,
    const std::map<std::string, std::vector<int64_t>>& shapes,
    const std::map<std::string, std::string>& grad_outputs,
    const std::vector<std::string>& targets) {
  std::map<std::string, GradShape> symbolic;
  for (const auto& [name, dims] : shapes) {
    GradShape& shape = symbolic[name];
    for (int64_t d : dims) shape.push_back({d, ""});
  }
  return BuildBackwardSymbolic(b, nodes, symbolic, grad_outputs, targets);
}

std::map<std::string, std::string> BuildBackwardSymbolic(
    GraphBuilder& b, const std::vector<onnx::NodeProto>& nodes,
    const std::map<std::string, GradShape>& shapes,
    const std::map<std::string, std::string>& grad_outputs,
    const std::vector<std::string>& targets, SizeAssumptions* assumptions) {
  const bool unify = assumptions != nullptr;
  std::set<std::string> produced;
  for (const onnx::NodeProto& node : nodes) {
    for (const std::string& name : node.output()) {
      if (!name.empty()) produced.insert(name);
    }
  }
  // One run of the library per seed, and within it one for the targets that
  // are inputs of the slice plus one for each target the slice computes: the
  // gradient against such a tensor is that of the slice with the node
  // computing it taken out, where the tensor is an input.
  int64_t counter = b.counter();
  std::vector<Plan> plans;
  for (const auto& [output, seed] : grad_outputs) {
    std::vector<std::string> direct;
    for (const std::string& t : targets) {
      if (!produced.count(t)) direct.push_back(t);
    }
    if (!direct.empty()) {
      plans.push_back(
          MakePlan(b, nodes, shapes, output, seed, direct, ++counter, unify));
    }
    for (const std::string& target : targets) {
      if (!produced.count(target)) continue;
      std::vector<onnx::NodeProto> rest;
      for (const onnx::NodeProto& node : nodes) {
        if (std::find(node.output().begin(), node.output().end(), target) ==
            node.output().end()) {
          rest.push_back(node);
        }
      }
      plans.push_back(
          MakePlan(b, rest, shapes, output, seed, {target}, ++counter, unify));
    }
  }
  std::map<std::string, std::vector<std::string>> found;
  for (const Plan& plan : plans) {
    for (const auto& [target, name] : plan.wanted) {
      if (name) found[target].push_back(*name);
    }
  }
  for (const std::string& target : targets) {
    if (found[target].empty()) {
      std::string seeds;
      for (const auto& entry : grad_outputs) {
        seeds += (seeds.empty() ? "'" : ", '") + entry.first + "'";
      }
      throw std::invalid_argument("target '" + target +
                                  "' is not reachable from [" + seeds +
                                  "] through the slice");
    }
  }
  if (assumptions != nullptr) {
    for (const Plan& plan : plans) {
      for (const auto& pair : plan.assumed) {
        if (std::find(assumptions->begin(), assumptions->end(), pair) ==
            assumptions->end()) {
          assumptions->push_back(pair);
        }
      }
    }
  }
  // Nothing can be refused from here on: the names under the prefixes are
  // taken.
  b.ResumeNumbering(counter);
  for (const Plan& plan : plans) {
    for (const Item& item : plan.items) {
      if (item.is_node) {
        b.nodes().push_back(item.node);
      } else {
        b.initializer().push_back(item.tensor);
      }
    }
  }
  std::map<std::string, std::string> result;
  for (const std::string& target : targets) {
    std::string total = found[target][0];
    for (size_t i = 1; i < found[target].size(); ++i) {
      total = b.Op("Add", {total, found[target][i]}, "proved_sum");
    }
    result[target] = total;
  }
  return result;
}
