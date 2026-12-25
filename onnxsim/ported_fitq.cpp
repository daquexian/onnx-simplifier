// SPDX-License-Identifier: Apache-2.0
//
// See ported_fitq.h. Every decoded weight must be bit-identical to FITQ's
// reference reader, which fixes the order of the float32 operations and rotates
// in float64, so floating-point contraction is disabled.

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

#include "ported_fitq.h"

#include <onnx/defs/parser.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <optional>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "fitq_decode.h"
#include "mmap_file.h"
#include "pass_registry.h"
#include "ported_numeric_analysis.h"
#include "ported_reconstruct.h"
#include "raw_data_le.h"
#include "tensor_pool_hash.h"

namespace onnxsim {

namespace {

constexpr const char* kManifestName = "fitq_manifest.json";
constexpr const char* kConfigName = "config.json";
constexpr const char* kDomain = "ai.onnxsim.fitq";
constexpr int64_t kDomainVersion = 1;

// Weights decoded at a time, to bound the float64 scratch space.
constexpr int64_t kChunkWeights = int64_t{1} << 20;

std::string Quoted(const std::string& s) { return "'" + s + "'"; }

std::string ShapeText(const std::vector<int64_t>& shape) {
  std::string out = "[";
  for (size_t i = 0; i < shape.size(); ++i) {
    out += (i ? ", " : "") + std::to_string(shape[i]);
  }
  return out + "]";
}

const json::Value* Find(const json::Value& object, std::string_view key) {
  const auto& members = object.AsObject();
  const auto it = members.find(std::string(key));
  return it == members.end() ? nullptr : &it->second;
}

const json::Value& Need(const json::Value& object, std::string_view key) {
  const json::Value* value = Find(object, key);
  if (value == nullptr)
    throw std::invalid_argument("no " + Quoted(std::string(key)));
  return *value;
}

std::vector<int64_t> IntList(const json::Value& value,
                             const std::string& what) {
  std::vector<int64_t> out;
  for (const auto& item : value.AsArray(what)) out.push_back(item.AsInt(what));
  return out;
}

// The bytes a tensor takes, or nullopt for a negative or overflowing shape.
std::optional<uint64_t> ByteSize(const std::vector<int64_t>& shape,
                                 uint64_t item_size) {
  uint64_t size = item_size;
  for (int64_t dim : shape) {
    if (dim < 0) return std::nullopt;
    const auto d = static_cast<uint64_t>(dim);
    if (d != 0 && size > std::numeric_limits<uint64_t>::max() / d) {
      return std::nullopt;
    }
    size *= d;
  }
  return size;
}

// An allocation size for `rows` x `cols` items. Decoding grows the data up to
// 64-fold, which a 32-bit build (WebAssembly) may not be able to address.
size_t AllocationSize(int64_t rows, int64_t cols, uint64_t item_size) {
  const auto size = ByteSize({rows, cols}, item_size);
  if (!size || *size > std::string().max_size()) {
    throw std::runtime_error("a " + std::to_string(rows) + "x" +
                             std::to_string(cols) +
                             " weight does not fit in memory");
  }
  return static_cast<size_t>(*size);
}

struct Dtype {
  int32_t onnx_type;
  uint64_t size;
};

// The safetensors dtypes a weight can be read as. BF16 becomes FLOAT.
std::optional<Dtype> FindDtype(const std::string& name) {
  using T = onnx::TensorProto;
  static const std::map<std::string, Dtype> kDtypes = {
      {"F64", {T::DOUBLE, 8}},  {"F32", {T::FLOAT, 4}},
      {"F16", {T::FLOAT16, 2}}, {"BF16", {T::FLOAT, 2}},
      {"I64", {T::INT64, 8}},   {"I32", {T::INT32, 4}},
      {"I16", {T::INT16, 2}},   {"I8", {T::INT8, 1}},
      {"U64", {T::UINT64, 8}},  {"U32", {T::UINT32, 4}},
      {"U16", {T::UINT16, 2}},  {"U8", {T::UINT8, 1}},
      {"BOOL", {T::BOOL, 1}}};
  const auto it = kDtypes.find(name);
  if (it == kDtypes.end()) return std::nullopt;
  return it->second;
}

float HalfToFloat(uint16_t h) {
  const int exponent = (h >> 10) & 31;
  const int mantissa = h & 1023;
  float value;
  if (exponent == 31) {
    value = mantissa ? std::numeric_limits<float>::quiet_NaN()
                     : std::numeric_limits<float>::infinity();
  } else if (exponent == 0) {
    value = std::ldexp(static_cast<float>(mantissa), -24);
  } else {
    value = std::ldexp(static_cast<float>(mantissa + 1024), exponent - 25);
  }
  return h & 0x8000 ? -value : value;
}

bool IsPowerOfTwo(int64_t x) { return x > 0 && (x & (x - 1)) == 0; }

// ---------------------------------------------------------------------------
// Canonical JSON (section 1.2): Python's json.dumps with sorted keys, no
// whitespace and ASCII output.

void AppendCanonicalString(const std::string& s, std::string& out) {
  static constexpr char kHex[] = "0123456789abcdef";
  const auto escape = [&out](uint32_t unit) {
    out += "\\u";
    for (int shift = 12; shift >= 0; shift -= 4)
      out += kHex[(unit >> shift) & 15];
  };
  out += '"';
  for (size_t i = 0; i < s.size();) {
    const auto c = static_cast<unsigned char>(s[i]);
    const int length = c < 0x80 ? 1 : c >> 5 == 6 ? 2 : c >> 4 == 14 ? 3 : 4;
    if ((length == 4 && c >> 3 != 30) || i + length > s.size()) {
      throw std::invalid_argument("a string is not UTF-8");
    }
    uint32_t cp = length == 1 ? c : c & (0x7F >> length);
    for (int k = 1; k < length; ++k) {
      const auto next = static_cast<unsigned char>(s[i + k]);
      if (next >> 6 != 2) throw std::invalid_argument("a string is not UTF-8");
      cp = (cp << 6) | (next & 0x3F);
    }
    i += length;
    switch (cp) {
      case '"':
        out += "\\\"";
        break;
      case '\\':
        out += "\\\\";
        break;
      case '\b':
        out += "\\b";
        break;
      case '\f':
        out += "\\f";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        if (cp >= 0x20 && cp < 0x7F) {
          out += static_cast<char>(cp);
        } else if (cp < 0x10000) {
          escape(cp);
        } else {
          escape(0xD800 + ((cp - 0x10000) >> 10));
          escape(0xDC00 + ((cp - 0x10000) & 0x3FF));
        }
    }
  }
  out += '"';
}

void AppendCanonical(const json::Value& value, std::string& out) {
  switch (value.type()) {
    case json::Value::Type::kNumber: {
      const std::string text = value.Dump();
      out += text.find_first_of(".eE") == std::string::npos
                 ? text
                 : numeric_analysis::PyFloatRepr(value.AsDouble());
      return;
    }
    case json::Value::Type::kString:
      AppendCanonicalString(value.AsString(), out);
      return;
    case json::Value::Type::kArray: {
      out += '[';
      const char* separator = "";
      for (const auto& item : value.AsArray()) {
        out += separator;
        AppendCanonical(item, out);
        separator = ",";
      }
      out += ']';
      return;
    }
    case json::Value::Type::kObject: {
      out += '{';
      const char* separator = "";
      for (const auto& [key, item] : value.AsObject()) {
        out += separator;
        AppendCanonicalString(key, out);
        out += ':';
        AppendCanonical(item, out);
        separator = ",";
      }
      out += '}';
      return;
    }
    default:
      out += value.Dump();
  }
}

std::string Sha256Hex(const std::vector<std::string_view>& chunks) {
  return tensor_pool::ToHex(tensor_pool::Sha256OfChunks(chunks));
}

float UnitOf(const json::Value& record) {
  const float unit = static_cast<float>(Need(record, "unit").AsDouble("unit"));
  if (!std::isfinite(unit)) throw std::invalid_argument("unit is not finite");
  return unit;
}

// The layout-invariant digest of section 1.2, rule 11.
std::string WeightsSha256(const json::Value& digests,
                          const json::Value& tensors) {
  auto logical = json::Value::Object();
  for (const auto& [name, record] : tensors.AsObject("tensors")) {
    auto members = record.AsObject("a tensor record");
    members.erase("parts");
    members.erase("shard");
    if (members.count("unit")) {
      const float unit = UnitOf(record);
      uint32_t bits;
      std::memcpy(&bits, &unit, sizeof bits);
      std::string big_endian;
      for (int shift = 24; shift >= 0; shift -= 8) {
        big_endian += static_cast<char>(bits >> shift);
      }
      members["unit"] = json::Value::String(tensor_pool::ToHex(big_endian));
    }
    logical.MutableObject()[name] = json::Value::Object(std::move(members));
  }
  std::string text;
  AppendCanonical(json::Value::Object({{"tensor_sha256", digests},
                                       {"tensors", std::move(logical)}}),
                  text);
  return Sha256Hex({text});
}

// ---------------------------------------------------------------------------
// Trellis codes by run-time index (sections 2 and 3)

int FindCode(const std::string& name) {
  for (size_t i = 0; i < fitq::kCodes.size(); ++i) {
    if (fitq::kCodes[i].op_name == "TrellisDecode_" + name) {
      return static_cast<int>(i);
    }
  }
  return -1;
}

using TileDecoder = void (*)(const uint32_t*, uint8_t*, size_t);
using RingDecoder = void (*)(const uint32_t*, int, uint8_t*);

template <size_t... kIndex>
constexpr std::array<TileDecoder, sizeof...(kIndex)> TileDecoders(
    std::index_sequence<kIndex...>) {
  return {&fitq::DecodeTile<kIndex>...};
}

template <size_t... kIndex>
constexpr std::array<RingDecoder, sizeof...(kIndex)> RingDecoders(
    std::index_sequence<kIndex...>) {
  return {&fitq::DecodeRing<kIndex>...};
}

constexpr auto kAllCodes = std::make_index_sequence<fitq::kCodes.size()>();
constexpr auto kTileDecoders = TileDecoders(kAllCodes);
constexpr auto kRingDecoders = RingDecoders(kAllCodes);

// Words per packedrow row, whose values come in rings of 256 and a tail.
int64_t TableRowWords(const fitq::Code& code, int64_t cols) {
  const int tail = static_cast<int>(cols % 256);
  const int steps = tail / code.values_per_step;
  if (cols % 32 || tail % code.values_per_step || steps % 4 ||
      (tail && steps * code.coarse_bits < code.window)) {
    throw FitqFormatError("invalid packedrow width " + std::to_string(cols));
  }
  return cols / 256 * fitq::RingWords(code, 256) + fitq::RingWords(code, tail);
}

void LoadWords(const char* from, uint32_t* to, int64_t n) {
  if constexpr (kHostIsLittleEndian) {
    std::memcpy(to, from, static_cast<size_t>(n) * 4);
  } else {
    for (int64_t i = 0; i < n; ++i) to[i] = LoadLE<uint32_t>(from + 4 * i);
  }
}

// ---------------------------------------------------------------------------
// Hadamard rotation (section 1.3)

// Multiplies each length-`block` slice of a row by the normalized Sylvester
// Hadamard matrix (which is its own inverse).
void HadamardRow(double* row, int64_t cols, int64_t block) {
  for (int64_t half = 1; half < block; half *= 2) {
    for (int64_t start = 0; start < cols; start += 2 * half) {
      double* a = row + start;
      double* b = a + half;
      for (int64_t i = 0; i < half; ++i) {
        const double x = a[i];
        const double y = b[i];
        a[i] = x + y;
        b[i] = x - y;
      }
    }
  }
  const double norm = std::sqrt(static_cast<double>(block));
  for (int64_t i = 0; i < cols; ++i) row[i] /= norm;
}

// The same along the columns of `rows` whole blocks.
void HadamardColumns(double* x, int64_t rows, int64_t cols, int64_t block) {
  for (int64_t half = 1; half < block; half *= 2) {
    for (int64_t start = 0; start < rows; start += 2 * half) {
      for (int64_t r = start; r < start + half; ++r) {
        double* a = x + r * cols;
        double* b = a + half * cols;
        for (int64_t i = 0; i < cols; ++i) {
          const double u = a[i];
          const double v = b[i];
          a[i] = u + v;
          b[i] = u - v;
        }
      }
    }
  }
  const double norm = std::sqrt(static_cast<double>(block));
  for (int64_t i = 0; i < rows * cols; ++i) x[i] /= norm;
}

std::vector<float> Signs(std::string_view words, int64_t n) {
  std::vector<float> out(static_cast<size_t>(n));
  for (int64_t i = 0; i < n; ++i) {
    // Bit i of little-endian words is bit i % 8 of byte i / 8.
    const auto byte = static_cast<unsigned char>(words[i / 8]);
    out[i] = (byte >> (i % 8)) & 1 ? -1.0f : 1.0f;
  }
  return out;
}

std::filesystem::path Utf8Path(const std::string& path) {
  return std::filesystem::path(std::u8string(path.begin(), path.end()));
}

}  // namespace

// ---------------------------------------------------------------------------
// FitqCheckpoint

FitqCheckpoint FitqCheckpoint::Open(const std::string& dir) {
  if (dir.empty()) throw std::invalid_argument("empty checkpoint directory");
  FitqCheckpoint c;
  c.dir_ = dir;
  const Bytes manifest = c.ReadFile(kManifestName);
  c.Load(std::string(manifest.data.get(), manifest.size));
  return c;
}

FitqCheckpoint FitqCheckpoint::FromFiles(std::map<std::string, Bytes> files) {
  FitqCheckpoint c;
  c.files_ = std::move(files);
  const Bytes manifest = c.ReadFile(kManifestName);
  c.Load(std::string(manifest.data.get(), manifest.size));
  return c;
}

FitqCheckpoint::Bytes FitqCheckpoint::ReadFile(const std::string& name) const {
  const auto it = files_.find(name);
  if (it != files_.end()) return it->second;
  if (dir_.empty()) {
    throw FitqFormatError("the checkpoint has no " + Quoted(name));
  }
  const std::string path = dir_ + "/" + name;
  Bytes out;
  std::tie(out.data, out.size) = tensor_pool::TryMmapFile(path);
  if (out.data != nullptr) return out;
  std::ifstream file(Utf8Path(path), std::ios::binary);
  if (!file) throw FitqFormatError("cannot open " + Quoted(path));
  auto text = std::make_shared<std::string>(
      std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
  out.data = std::shared_ptr<const char[]>(text, text->data());
  out.size = text->size();
  return out;
}

bool FitqCheckpoint::IsOwnFile(const std::string& path) const {
  if (dir_.empty()) return false;
  std::vector<std::string> names = {kManifestName, kConfigName};
  for (const auto& [name, bytes] : files_) names.push_back(name);
  for (const auto& name : names) {
    std::error_code error;
    if (std::filesystem::equivalent(Utf8Path(path), Utf8Path(dir_ + "/" + name),
                                    error)) {
      return true;
    }
  }
  return false;
}

std::string FitqCheckpoint::ReadConfigJson() const {
  const Bytes config = ReadFile(kConfigName);
  return std::string(config.data.get(), config.size);
}

void FitqCheckpoint::Load(const std::string& manifest) {
  // FITQ 1.0 names. Their formulas differ from the fq codes of the same rate,
  // and the spec requires a version-2 reader to refuse them outright.
  static const std::set<std::string> kLegacyCodes = {"t2", "t2p5", "t3", "t3p5",
                                                     "t4", "t5",   "t6"};
  try {
    json::Value root = json::Parse(manifest);
    const json::Value& format = Need(root, "format");
    const json::Value& version = Need(root, "version");
    if (format.Dump() != "\"FITQ\"" || version.Dump() != "2") {
      throw FitqFormatError(std::string(kManifestName) + " is " +
                            format.Dump() + " version " + version.Dump() +
                            "; only FITQ container version 2 is supported");
    }
    meta_ = Need(root, "meta");
    tensors_ = Need(root, "tensors");

    const json::Value* features = Find(meta_, "required_features");
    if (features != nullptr && !features->is_null() &&
        features->Dump() != "[]") {
      throw FitqFormatError(
          "checkpoint needs FITQ features this reader does not implement: " +
          features->Dump());
    }
    const std::string& order = Need(root, "tile_order").AsString("tile_order");
    if (order != "input_major") {
      throw FitqFormatError("unknown tile order " + Quoted(order));
    }
    const json::Value* trim = Find(meta_, "trim");
    if (!Need(meta_, "partial").is_null() ||
        (trim != nullptr && !trim->is_null())) {
      throw FitqFormatError(
          "checkpoint is marked partial or trimmed: it does not hold a "
          "complete model");
    }
    for (const auto& [name, record] : tensors_.AsObject("tensors")) {
      const json::Value* code = Find(record, "code");
      if (code != nullptr && code->is_string() &&
          kLegacyCodes.count(code->AsString())) {
        throw FitqFormatError(Quoted(name) + " uses the FITQ 1.0 code " +
                              Quoted(code->AsString()) +
                              ", which is illegal in container version 2");
      }
    }

    // The signature covers the file's own bytes with the signature zeroed.
    const std::string& signature =
        Need(meta_, "signature").AsString("signature");
    const std::string field = "\"signature\":\"";
    const std::string signed_field = field + signature + "\"";
    const std::string zeroed_field = field + std::string(64, '0') + "\"";
    std::string blanked;
    size_t from = 0;
    for (size_t at;
         (at = manifest.find(signed_field, from)) != std::string::npos;
         from = at + signed_field.size()) {
      blanked.append(manifest, from, at - from);
      blanked += zeroed_field;
    }
    blanked.append(manifest, from, std::string::npos);
    if (Sha256Hex({blanked}) != signature) {
      throw FitqFormatError(std::string(kManifestName) +
                            " does not match its signature");
    }
    if (Need(meta_, "weights_sha256").AsString("weights_sha256") !=
        WeightsSha256(Need(meta_, "tensor_sha256"), tensors_)) {
      throw FitqFormatError("weights_sha256 does not match the tensor records");
    }
    for (const auto& shard : Need(meta_, "shards").AsArray("shards")) {
      IndexShard(Need(shard, "file").AsString("shard file"));
    }
  } catch (const FitqFormatError&) {
    throw;
  } catch (const std::invalid_argument& e) {
    throw FitqFormatError(std::string("malformed ") + kManifestName + ": " +
                          e.what());
  }
}

void FitqCheckpoint::IndexShard(const std::string& file) {
  // The name comes from the manifest, so do not let it leave the checkpoint
  // directory.
  const std::string suffix = ".safetensors";
  const bool plain = std::all_of(file.begin(), file.end(), [](char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
           (c >= '0' && c <= '9') || c == '_' || c == '.' || c == '-';
  });
  if (!plain || file.size() <= suffix.size() ||
      file.compare(file.size() - suffix.size(), suffix.size(), suffix) != 0) {
    throw FitqFormatError("invalid shard file name " + Quoted(file));
  }
  const Bytes bytes = ReadFile(file);
  files_[file] = bytes;  // keeps the spans below valid
  const uint64_t header_size =
      bytes.size < 8 ? 0 : LoadLE<uint64_t>(bytes.data.get());
  if (bytes.size < 8 || header_size > bytes.size - 8) {
    throw FitqFormatError(Quoted(file) + " is not a safetensors file");
  }
  const uint64_t base = 8 + header_size;
  const uint64_t data_size = bytes.size - base;
  json::Value header;
  try {
    header = json::Parse(std::string(bytes.data.get() + 8, header_size));
    std::map<std::string, Span> spans;
    for (const auto& [name, info] : header.AsObject("header")) {
      if (name == "__metadata__") continue;
      const auto offsets = IntList(Need(info, "data_offsets"), "data_offsets");
      if (offsets.size() != 2 || offsets[0] < 0 || offsets[1] < offsets[0] ||
          static_cast<uint64_t>(offsets[1]) > data_size) {
        throw FitqFormatError(Quoted(file) + " is truncated or corrupt: " +
                              Quoted(name) + " is outside the file");
      }
      Span span;
      span.dtype = Need(info, "dtype").AsString("dtype");
      span.shape = IntList(Need(info, "shape"), "shape");
      span.bytes = std::string_view(bytes.data.get() + base + offsets[0],
                                    offsets[1] - offsets[0]);
      spans.emplace(name, std::move(span));
    }
    shards_.push_back(std::move(spans));
  } catch (const FitqFormatError&) {
    throw;
  } catch (const std::invalid_argument& e) {
    throw FitqFormatError(Quoted(file) +
                          " has a malformed safetensors header: " + e.what());
  }
}

const json::Value& FitqCheckpoint::Record(const std::string& name) const {
  const json::Value* record = Find(tensors_, name);
  if (record == nullptr) {
    throw std::invalid_argument("not in the FITQ checkpoint: " + Quoted(name));
  }
  return *record;
}

std::vector<std::string> FitqCheckpoint::Names() const {
  std::vector<std::string> out;
  for (const auto& [name, record] : tensors_.AsObject()) {
    if (Has(name)) out.push_back(name);
  }
  return out;
}

bool FitqCheckpoint::Has(const std::string& weight) const {
  const json::Value* record = Find(tensors_, weight);
  if (record == nullptr) return false;
  const json::Value* kind = Find(*record, "kind");
  return kind == nullptr || kind->Dump() != "\"signs\"";
}

const FitqCheckpoint::Span& FitqCheckpoint::Entry(
    const std::string& name, const std::string& part) const {
  const json::Value& record = Record(name);
  const json::Value* key = Find(Need(record, "parts"), part);
  const int64_t shard = Need(record, "shard").AsInt("shard");
  if (key != nullptr && shard >= 0 &&
      static_cast<uint64_t>(shard) < shards_.size()) {
    const auto& spans = shards_[shard];
    const auto it = spans.find(key->AsString("part"));
    if (it != spans.end()) return it->second;
  }
  throw FitqFormatError(Quoted(name) + ": part " + Quoted(part) +
                        " is missing from the shards");
}

const FitqCheckpoint::Span& FitqCheckpoint::Part(
    const std::string& name, const std::string& part,
    const std::vector<int64_t>& shape) const {
  static const std::map<std::string, std::string> kDtypes = {
      {"streams", "U32"}, {"s_row", "F32"}, {"out_signs", "U32"},
      {"u8", "U8"},       {"scale", "F16"}, {"bits", "U32"}};
  const std::string& dtype = kDtypes.at(part);
  const Span& span = Entry(name, part);
  if (span.dtype != dtype || span.shape != shape ||
      ByteSize(shape, FindDtype(dtype)->size) != span.bytes.size()) {
    throw FitqFormatError(Quoted(name) + ": part " + Quoted(part) + " is " +
                          span.dtype + " " + ShapeText(span.shape) +
                          ", expected " + dtype + " " + ShapeText(shape));
  }
  return span;
}

void FitqCheckpoint::Verify(const std::string& name) const {
  if (verified_.count(name)) return;
  std::vector<std::string_view> chunks;
  for (const auto& [part, key] :
       Need(Record(name), "parts").AsObject("parts")) {
    chunks.push_back(Entry(name, part).bytes);
  }
  const json::Value* want = Find(Need(meta_, "tensor_sha256"), name);
  if (want == nullptr || !want->is_string() ||
      want->AsString() != Sha256Hex(chunks)) {
    throw FitqFormatError(Quoted(name) + " does not match its SHA-256 digest");
  }
  verified_.insert(name);
}

bool FitqCheckpoint::IsExact(const std::string& weight) const {
  return Need(Record(weight), "kind").AsString("kind") == "exact";
}

int64_t FitqCheckpoint::A8Block(int64_t cols) const {
  int64_t block = 128;
  if (const json::Value* value = Find(meta_, "a8_block_size")) {
    if (value->is_null()) return cols;
    block = value->is_number() ? value->AsInt("a8_block_size") : 0;
    if (block < 16 || !IsPowerOfTwo(block)) {
      throw FitqFormatError("invalid a8_block_size " + value->Dump());
    }
  }
  return std::min(block, cols & -cols);
}

FitqCheckpoint::Matrix FitqCheckpoint::Layout(const std::string& weight) const {
  const json::Value& record = Record(weight);
  try {
    const std::string& kind = Need(record, "kind").AsString("kind");
    const bool trellis = kind == "packed" || kind == "packedrow";
    if (!trellis && kind != "plain8" && kind != "int8row") {
      throw FitqFormatError(Quoted(weight) + " has unknown storage kind " +
                            Quoted(kind));
    }
    Matrix m;
    const auto shape = IntList(Need(record, "shape"), "shape");
    // The bound keeps the products below far from overflowing; the parts' sizes
    // are then checked against the file.
    constexpr int64_t kMaxDim = int64_t{1} << 31;
    if (shape.size() != 2 || shape[0] < 1 || shape[1] < 1 ||
        shape[0] > kMaxDim || shape[1] > kMaxDim) {
      throw FitqFormatError(Quoted(weight) + " has invalid shape " +
                            ShapeText(shape));
    }
    m.rows = shape[0];
    m.cols = shape[1];
    m.table = kind == "int8row" || kind == "packedrow";
    if (trellis) {
      const std::string& code = Need(record, "code").AsString("code");
      m.code = FindCode(code);
      if (m.code < 0) {
        throw FitqFormatError(Quoted(weight) + " has unknown code " +
                              Quoted(code));
      }
      m.unit = UnitOf(record);
      m.centre = fitq::kCodes[m.code].centre;
    }
    if (m.table) {
      if (trellis) {
        const int64_t words = TableRowWords(fitq::kCodes[m.code], m.cols);
        m.streams = &Part(weight, "streams", {m.rows, words});
      } else {
        m.codes = &Part(weight, "u8", {m.rows, m.cols});
      }
      m.row_scale = &Part(weight, "scale", {m.rows});
      return m;
    }

    m.rot_in = Need(record, "rot_in").AsInt("rot_in");
    m.rot_out = Need(record, "rot_out").AsInt("rot_out");
    for (const auto& [block, dim] :
         {std::pair{m.rot_in, m.cols}, std::pair{m.rot_out, m.rows}}) {
      if (!IsPowerOfTwo(block) || dim % block != 0) {
        throw FitqFormatError(Quoted(weight) + ": invalid rotation block " +
                              std::to_string(block));
      }
    }
    if (m.rows % 16 || m.cols % 16) {
      throw FitqFormatError(Quoted(weight) + ": " + std::to_string(m.rows) +
                            "x" + std::to_string(m.cols) +
                            " is not made of 16x16 tiles");
    }
    if (trellis) {
      m.streams = &Part(
          weight, "streams",
          {m.cols / 16, m.rows / 16, fitq::TileWords(fitq::kCodes[m.code])});
    } else {
      m.codes = &Part(weight, "u8", {m.rows, m.cols});
    }
    m.row_scale = &Part(weight, "s_row", {m.rows});
    if (m.rot_in > 1) {
      m.sign_in_name = Need(record, "sign_in").AsString("sign_in");
      const json::Value& signs = Record(m.sign_in_name);
      if (Need(signs, "n").AsInt("n") != m.cols) {
        throw FitqFormatError(Quoted(weight) +
                              ": input signs have the wrong length");
      }
      m.sign_in = &Part(m.sign_in_name, "bits", {(m.cols + 31) / 32});
    }
    if (m.rot_out > 1) {
      m.sign_out = &Part(weight, "out_signs", {(m.rows + 31) / 32});
    }
    return m;
  } catch (const FitqFormatError&) {
    throw;
  } catch (const std::invalid_argument& e) {
    throw FitqFormatError("malformed record for " + Quoted(weight) + ": " +
                          e.what());
  }
}

void FitqCheckpoint::DecodeCodes(const Matrix& m, int64_t row_begin,
                                 int64_t row_end, uint8_t* out) {
  if (m.codes != nullptr) {
    std::memcpy(out, m.codes->bytes.data() + row_begin * m.cols,
                static_cast<size_t>((row_end - row_begin) * m.cols));
    return;
  }
  const fitq::Code& code = fitq::kCodes[m.code];
  const char* streams = m.streams->bytes.data();
  if (!m.table) {
    // Tiles are stored input-major.
    const int words = fitq::TileWords(code);
    uint32_t tile[64];
    static_assert(6 * fitq::kTileValues / 32 <= 64);
    for (int64_t row = row_begin / 16; row < row_end / 16; ++row) {
      for (int64_t col = 0; col < m.cols / 16; ++col) {
        LoadWords(streams + (col * (m.rows / 16) + row) * words * 4, tile,
                  words);
        kTileDecoders[m.code](tile,
                              out + (row * 16 - row_begin) * m.cols + col * 16,
                              static_cast<size_t>(m.cols));
      }
    }
    return;
  }
  const int64_t row_words = TableRowWords(code, m.cols);
  std::vector<uint32_t> words(static_cast<size_t>(row_words));
  for (int64_t row = row_begin; row < row_end; ++row) {
    LoadWords(streams + row * row_words * 4, words.data(), row_words);
    const uint32_t* ring = words.data();
    for (int64_t left = m.cols; left > 0;) {
      const int values = static_cast<int>(std::min<int64_t>(left, 256));
      kRingDecoders[m.code](ring, values, out);
      ring += fitq::RingWords(code, values);
      out += values;
      left -= values;
    }
  }
}

namespace {

std::vector<float> RowScale(const std::string& dtype, std::string_view bytes) {
  if (dtype == "F32") return DecodeLE<float>(bytes.data(), bytes.size());
  std::vector<float> out;
  for (uint16_t h : DecodeLE<uint16_t>(bytes.data(), bytes.size())) {
    out.push_back(HalfToFloat(h));
  }
  return out;
}

}  // namespace

// The matrix as little-endian float32 in its original, unrotated basis.
std::string FitqCheckpoint::DecodeValues(const Matrix& m) {
  const std::vector<float> scale =
      RowScale(m.row_scale->dtype, m.row_scale->bytes);
  std::vector<float> sign_in, sign_out;
  if (m.sign_in) sign_in = Signs(m.sign_in->bytes, m.cols);
  if (m.sign_out) sign_out = Signs(m.sign_out->bytes, m.rows);

  // Whole tiles and whole output-rotation blocks at a time.
  const int64_t unit_rows = m.table ? 1 : std::max<int64_t>(16, m.rot_out);
  const int64_t chunk_rows = std::min(
      m.rows,
      std::max<int64_t>(1, kChunkWeights / m.cols / unit_rows) * unit_rows);
  const bool rotated = m.sign_in != nullptr || m.sign_out != nullptr;
  std::vector<uint8_t> codes(AllocationSize(chunk_rows, m.cols, 1));
  std::vector<double> wide(rotated ? codes.size() : 0);
  std::string out(AllocationSize(m.rows, m.cols, sizeof(float)), '\0');
  for (int64_t begin = 0; begin < m.rows; begin += chunk_rows) {
    const int64_t end = std::min(m.rows, begin + chunk_rows);
    DecodeCodes(m, begin, end, codes.data());
    for (int64_t r = begin; r < end; ++r) {
      const uint8_t* q = codes.data() + (r - begin) * m.cols;
      // Section 2 fixes this order of float32 operations.
      const auto value = [&](int64_t c) {
        float w = static_cast<float>(q[c]) - m.centre;
        w *= m.unit;
        w *= scale[r];
        return w;
      };
      if (!rotated) {
        char* to = &out[static_cast<size_t>(r * m.cols) * sizeof(float)];
        for (int64_t c = 0; c < m.cols; ++c) {
          StoreLE<float>(to + c * sizeof(float), value(c));
        }
        continue;
      }
      double* x = wide.data() + (r - begin) * m.cols;
      for (int64_t c = 0; c < m.cols; ++c) x[c] = value(c);
      if (m.sign_in != nullptr) {
        HadamardRow(x, m.cols, m.rot_in);
        for (int64_t c = 0; c < m.cols; ++c) x[c] *= sign_in[c];
      }
    }
    if (!rotated) continue;
    if (m.sign_out != nullptr) {
      HadamardColumns(wide.data(), end - begin, m.cols, m.rot_out);
    }
    for (int64_t r = begin; r < end; ++r) {
      const double sign = m.sign_out != nullptr ? sign_out[r] : 1.0;
      const double* x = wide.data() + (r - begin) * m.cols;
      char* to = &out[static_cast<size_t>(r * m.cols) * sizeof(float)];
      for (int64_t c = 0; c < m.cols; ++c) {
        StoreLE<float>(to + c * sizeof(float), static_cast<float>(x[c] * sign));
      }
    }
  }
  return out;
}

std::string FitqCheckpoint::ValueDtype(const std::string& weight) const {
  return IsExact(weight) ? Entry(weight, "data").dtype : "F32";
}

FitqTensor FitqCheckpoint::Describe(const std::string& weight,
                                    FitqPart part) const {
  using T = onnx::TensorProto;
  FitqTensor out;
  if (part == FitqPart::kValue && IsExact(weight)) {
    const Span& span = Entry(weight, "data");
    const auto dtype = FindDtype(span.dtype);
    if (!dtype) {
      throw FitqFormatError(Quoted(weight) + " has safetensors dtype " +
                            Quoted(span.dtype) +
                            ", which this reader cannot decode");
    }
    if (ByteSize(span.shape, dtype->size) != span.bytes.size()) {
      throw FitqFormatError(Quoted(weight) + ": " + span.dtype + " " +
                            ShapeText(span.shape) +
                            " does not match its size in the file");
    }
    out.data_type = dtype->onnx_type;
    out.dims = span.shape;
    return out;
  }
  const Matrix m = Layout(weight);
  out.data_type = T::FLOAT;
  switch (part) {
    case FitqPart::kValue:
      out.dims = {m.rows, m.cols};
      return out;
    case FitqPart::kStreams:
      if (m.streams == nullptr) break;
      out.data_type = T::UINT32;
      out.dims = m.streams->shape;
      return out;
    case FitqPart::kCodes:
      out.data_type = T::UINT8;
      out.dims = {m.rows, m.cols};
      return out;
    case FitqPart::kRowScale:
      out.dims = {m.rows};
      return out;
    case FitqPart::kSignIn:
      if (m.sign_in == nullptr) break;
      out.dims = {m.cols};
      return out;
    case FitqPart::kSignOut:
      if (m.sign_out == nullptr) break;
      out.dims = {m.rows};
      return out;
  }
  throw std::invalid_argument(Quoted(weight) + " has no such part");
}

FitqTensor FitqCheckpoint::Read(const std::string& weight,
                                FitqPart part) const {
  FitqTensor out = Describe(weight, part);
  Verify(weight);
  if (IsExact(weight)) {
    const Span& span = Entry(weight, "data");
    if (span.dtype != "BF16") {
      out.data = std::string(span.bytes);
      return out;
    }
    out.data.resize(span.bytes.size() * 2);
    for (size_t i = 0; i < span.bytes.size() / 2; ++i) {
      StoreLE<uint32_t>(&out.data[4 * i],
                        uint32_t{LoadLE<uint16_t>(&span.bytes[2 * i])} << 16);
    }
    return out;
  }
  const Matrix m = Layout(weight);
  if (m.sign_in != nullptr &&
      (part == FitqPart::kValue || part == FitqPart::kSignIn)) {
    Verify(m.sign_in_name);
  }
  switch (part) {
    case FitqPart::kValue:
      out.data = DecodeValues(m);
      break;
    case FitqPart::kStreams:
      out.data = std::string(m.streams->bytes);
      break;
    case FitqPart::kCodes:
      out.data.resize(AllocationSize(m.rows, m.cols, 1));
      DecodeCodes(m, 0, m.rows, reinterpret_cast<uint8_t*>(out.data.data()));
      break;
    case FitqPart::kRowScale:
      out.data = EncodeLE(RowScale(m.row_scale->dtype, m.row_scale->bytes));
      break;
    case FitqPart::kSignIn:
      out.data = EncodeLE(Signs(m.sign_in->bytes, m.cols));
      break;
    case FitqPart::kSignOut:
      out.data = EncodeLE(Signs(m.sign_out->bytes, m.rows));
      break;
  }
  return out;
}

// ---------------------------------------------------------------------------
// The ai.onnxsim.fitq function bodies

namespace {

using Ints = std::vector<int64_t>;

std::string ConstantText(const std::string& name, const std::string& dtype,
                         const Ints& dims,
                         const std::vector<std::string>& items) {
  std::string out = name + " = Constant <value = " + dtype + "[";
  for (size_t i = 0; i < dims.size(); ++i) {
    out += (i ? "," : "") + std::to_string(dims[i]);
  }
  out += "] {";
  for (size_t i = 0; i < items.size(); ++i) out += (i ? "," : "") + items[i];
  return out + "}> ()\n";
}

// An integer tensor constant in ONNX text form.
std::string Const(const std::string& name, const std::string& dtype,
                  const Ints& dims, const Ints& values) {
  std::vector<std::string> items;
  for (int64_t v : values) items.push_back(std::to_string(v));
  return ConstantText(name, dtype, dims, items);
}

// The bodies below must not end in a Reshape to a computed shape. If the model
// continues with another Reshape, onnxruntime's ReshapeFusion (seen in 1.29)
// can fail to load it: "Attempting to get index by a name which does not
// exist".
onnx::FunctionProto Function(const std::string& signature,
                             const std::string& body) {
  const std::string text = std::string("<domain: \"") + kDomain +
                           "\", opset_import: [\"\" : 17]>\n" + signature +
                           "\n{\n" + body + "}";
  onnx::FunctionProto function;
  const auto status = onnx::OnnxParser::Parse(function, text.c_str());
  if (!status.IsOK()) {
    throw std::logic_error("fitq: " + signature + ": " + status.ErrorMessage());
  }
  return function;
}

// f(t) for each step.
Ints PerStep(int steps, const std::function<int64_t(int)>& f) {
  Ints out;
  for (int t = 0; t < steps; ++t) out.push_back(f(t));
  return out;
}

// f(t) plus the bit offset of each of a word's four bytes.
Ints PerLane(int steps, const std::function<int64_t(int)>& f) {
  Ints out;
  for (int t = 0; t < steps; ++t) {
    for (int byte = 0; byte < 4; ++byte) out.push_back(f(t) + 8 * byte);
  }
  return out;
}

// Computes `fine`, each weight's extra bits. FITQ stores four weights' bits in
// the four bytes of a word (section 3).
std::string FineBody(const fitq::Code& code, int steps, int coarse_words) {
  const int bits = code.fine_bits;
  if (bits != 3) {
    const int per_word = 8 / bits;
    return Const("fine_at", "int64", {steps},
                 PerStep(steps,
                         [&](int t) { return coarse_words + t / per_word; })) +
           Const("fine_shift", "uint32", {steps, 4},
                 PerLane(steps, [&](int t) { return bits * (t % per_word); })) +
           "fine_mod = Constant <value = uint32 {" + std::to_string(1 << bits) +
           "}> ()\n"
           "fine_words = Gather <axis = 1> (words, fine_at)\n"
           "fine_lanes = Unsqueeze (fine_words, last)\n"
           "fine_shifted = BitShift <direction = \"RIGHT\"> (fine_lanes, "
           "fine_shift)\n"
           "fine = Mod (fine_shifted, fine_mod)\n";
  }
  // Three bits do not divide a byte, so in each group of eight steps the last
  // two are split over two words.
  struct Piece {
    int word, shift, modulus, factor;
  };
  static constexpr Piece kFirst[8] = {{0, 0, 8, 1}, {0, 3, 8, 1}, {1, 0, 8, 1},
                                      {1, 3, 8, 1}, {2, 0, 8, 1}, {2, 3, 8, 1},
                                      {0, 6, 4, 1}, {1, 7, 2, 1}};
  static constexpr Piece kSecond[8] = {{0, 0, 1, 0}, {0, 0, 1, 0}, {0, 0, 1, 0},
                                       {0, 0, 1, 0}, {0, 0, 1, 0}, {0, 0, 1, 0},
                                       {1, 6, 2, 4}, {2, 6, 4, 2}};
  std::string body;
  for (const auto& [n, table] :
       {std::pair<std::string, const Piece*>{"p", kFirst}, {"r", kSecond}}) {
    body +=
        Const(n + "_at", "int64", {steps},
              PerStep(steps,
                      [&](int t) {
                        return coarse_words + 3 * (t / 8) + table[t % 8].word;
                      })) +
        Const(n + "_shift", "uint32", {steps, 4},
              PerLane(steps, [&](int t) { return table[t % 8].shift; })) +
        Const(n + "_mod", "uint32", {steps, 1},
              PerStep(steps, [&](int t) { return table[t % 8].modulus; })) +
        Const(n + "_factor", "uint32", {steps, 1},
              PerStep(steps, [&](int t) { return table[t % 8].factor; })) +
        n + "_words = Gather <axis = 1> (words, " + n + "_at)\n" +  //
        n + "_lanes = Unsqueeze (" + n + "_words, last)\n" +        //
        n + "_shifted = BitShift <direction = \"RIGHT\"> (" + n + "_lanes, " +
        n + "_shift)\n" +                                         //
        n + "_bits = Mod (" + n + "_shifted, " + n + "_mod)\n" +  //
        n + "_value = Mul (" + n + "_bits, " + n + "_factor)\n";
  }
  return body + "fine = Add (p_value, r_value)\n";
}

// Section 2.1 one weight at a time: a weight's coarse value is the sum, over
// `terms`, of the hash's bits at that weight's shift modulo `modulus`.
struct CoarseSum {
  int modulus;
  std::vector<std::pair<std::string, Ints>> terms;
};

CoarseSum CoarseTerms(const fitq::Code& code) {
  const Ints low = {0, 8, 16, 24};
  const Ints high = {4, 12, 20, 28};
  const auto join = [](Ints a, const Ints& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
  };
  switch (code.family) {
    case fitq::Family::kV16Lin:
    case fitq::Family::kV16Tern: {
      const bool ternary = code.family == fitq::Family::kV16Tern;
      Ints shift, next;
      for (int q = 0; q < 4; ++q) {
        for (int64_t byte : low) {
          shift.push_back(byte + 2 * q);
          next.push_back(byte + 2 * q + 1);
        }
      }
      if (!ternary) return {4, {{"a", shift}}};
      return {2, {{"a", shift}, {"a", next}}};
    }
    case fitq::Family::kU4V8:
      return {16, {{"a", join(low, high)}}};
    case fitq::Family::kQ2:
      if (code.values_per_step == 8) {
        return {16, {{"ab", join(low, low)}, {"ab", join(high, high)}}};
      }
      return {16, {{"a", low}, {"a", high}}};
    case fitq::Family::kQ3:
      return {16, {{"a", low}, {"a", high}, {"b", low}}};
    case fitq::Family::kQ4:
      break;
  }
  return {16, {{"a", low}, {"a", high}, {"b", low}, {"b", high}}};
}

onnx::FunctionProto TrellisDecode(const fitq::Code& code) {
  static constexpr int64_t kK0[4] = {0xA4B0A0D3, 0x56A38BFB, 0x67BC822D,
                                     0xED744423};
  static constexpr int64_t kK1[4] = {0xCA260199, 0xE0A3BAE7, 0x30541CA5,
                                     0x6764AA37};
  const int steps = fitq::kTileValues / code.values_per_step;
  const int coarse_words = fitq::CoarseWords(code);
  const int ring_bits = 32 * coarse_words;
  const auto start = [&](int t) {
    return ((t + 1) * code.coarse_bits - code.window + ring_bits) % ring_bits;
  };

  std::string body =
      "last = Constant <value_ints = [-1]> ()\n"
      "tile_words = Constant <value_ints = [-1, " +
      std::to_string(fitq::TileWords(code)) +
      "]> ()\n"
      "by_row = Transpose <perm = [1, 0, 2]> (streams)\n"
      "words = Reshape (by_row, tile_words)\n" +
      // The state: `window` bits that may straddle two words of the ring.
      Const("high_at", "int64", {steps},
            PerStep(steps, [&](int t) { return start(t) / 32; })) +
      Const(
          "low_at", "int64", {steps},
          PerStep(steps,
                  [&](int t) { return (start(t) / 32 + 1) % coarse_words; })) +
      Const("state_shift", "uint64", {steps},
            PerStep(steps,
                    [&](int t) { return 64 - code.window - start(t) % 32; })) +
      "state_mod = Constant <value = uint64 {" +
      std::to_string(int64_t{1} << code.window) +
      "}> ()\n"
      "word_bits = Constant <value = uint64 {32}> ()\n"
      "wide = Cast <to = 13> (words)\n"
      "high = Gather <axis = 1> (wide, high_at)\n"
      "low = Gather <axis = 1> (wide, low_at)\n"
      "high_up = BitShift <direction = \"LEFT\"> (high, word_bits)\n"
      "pair = Add (high_up, low)\n"
      "pair_down = BitShift <direction = \"RIGHT\"> (pair, state_shift)\n"
      "state_wide = Mod (pair_down, state_mod)\n"
      "state_flat = Cast <to = 12> (state_wide)\n"
      "state = Unsqueeze (state_flat, last)\n" +
      // The two hashes: products modulo 2**32.
      Const("k0", "uint32", {steps, 1},
            PerStep(steps, [](int t) { return kK0[t % 4]; })) +
      Const("k1", "uint32", {steps, 1},
            PerStep(steps, [](int t) { return kK1[t % 4]; })) +
      "a = Mul (state, k0)\n"
      "b = Mul (state, k1)\n";
  const CoarseSum coarse = CoarseTerms(code);
  if (coarse.terms[0].first == "ab") {
    body +=
        "quad = Constant <value_ints = [1, 1, 4]> ()\n"
        "a4 = Tile (a, quad)\n"
        "b4 = Tile (b, quad)\n"
        "ab = Concat <axis = 2> (a4, b4)\n";
  }
  body += "coarse_mod = Constant <value = uint32 {" +
          std::to_string(coarse.modulus) + "}> ()\n";
  std::string value;
  for (size_t i = 0; i < coarse.terms.size(); ++i) {
    const auto& [source, shift] = coarse.terms[i];
    const std::string c = "c" + std::to_string(i);
    const std::string sum = "sum" + std::to_string(i);
    body += Const(c + "_shift", "uint32", {static_cast<int64_t>(shift.size())},
                  shift) +
            c + "_down = BitShift <direction = \"RIGHT\"> (" + source + ", " +
            c + "_shift)\n" + c + "_bits = Mod (" + c + "_down, coarse_mod)\n";
    body += i ? sum + " = Add (" + value + ", " + c + "_bits)\n"
              : sum + " = Identity (" + c + "_bits)\n";
    value = sum;
  }
  if (code.fine_bits) {
    body += FineBody(code, steps, coarse_words) +
            "scale = Constant <value = uint32 {" + std::to_string(code.scale) +
            "}> ()\n"
            "delta = Constant <value = uint32 {" +
            std::to_string(code.delta) +
            "}> ()\n"
            "scaled = Mul (" +
            value +
            ", scale)\n"
            "fine_scaled = Mul (fine, delta)\n"
            "value = Add (scaled, fine_scaled)\n";
    value = "value";
  }
  body += "codes = Cast <to = 2> (" + value +
          ")\n"
          // 16x16 row-major tiles to the matrix.
          "streams_shape = Shape (streams)\n"
          "zero = Constant <value_ints = [0]> ()\n"
          "one = Constant <value_ints = [1]> ()\n"
          "sixteen = Constant <value_ints = [16]> ()\n"
          "tile_cols = Gather (streams_shape, zero)\n"
          "tile_rows = Gather (streams_shape, one)\n"
          "tiled = Concat <axis = 0> (tile_rows, tile_cols, sixteen, sixteen)\n"
          "tiles = Reshape (codes, tiled)\n"
          "rows_first = Transpose <perm = [0, 2, 1, 3]> (tiles)\n"
          "cols = Mul (tile_cols, sixteen)\n"
          "matrix = Concat <axis = 0> (last, cols)\n"
          "q = Reshape (rows_first, matrix)\n";
  return Function(std::string(code.op_name) + " (streams) => (q)", body);
}

std::string HadamardConst(const std::string& name, int64_t n) {
  std::vector<std::string> items;
  for (int64_t r = 0; r < n; ++r) {
    for (int64_t c = 0; c < n; ++c) {
      bool negative = false;
      for (int64_t common = r & c; common; common &= common - 1) {
        negative = !negative;
      }
      items.push_back(negative ? "-1.0" : "1.0");
    }
  }
  return ConstantText(name, "float", {n, n}, items);
}

onnx::FunctionProto Hadamard(int64_t block) {
  // H_b is the Kronecker product of two smaller Hadamard matrices, so one small
  // product per factor replaces a b x b one.
  int log2 = 0;
  while (int64_t{1} << log2 < block) ++log2;
  const int64_t left = int64_t{1} << (log2 / 2);
  const int64_t right = int64_t{1} << (log2 - log2 / 2);
  return Function(
      "Hadamard_" + std::to_string(block) + " (x) => (y)",
      HadamardConst("left", left) + HadamardConst("right", right) +
          "norm = Constant <value = float {" +
          numeric_analysis::PyFloatRepr(std::sqrt(static_cast<double>(block))) +
          "}> ()\n"
          "grid = Constant <value_ints = [-1, " +
          std::to_string(left) + ", " + std::to_string(right) +
          "]> ()\n"
          "shape = Shape (x)\n"
          "blocks = Reshape (x, grid)\n"
          "half = MatMul (blocks, right)\n"
          "full = MatMul (left, half)\n"
          "unscaled = Reshape (full, shape)\n"
          "y = Div (unscaled, norm)\n");
}

constexpr const char* kMatMulA8Body = R"(
unit = Constant <value_float: float = @unit> ()
centre = Constant <value_float: float = @centre> ()
block = Constant <value_int: int = @block> ()
axis0 = Constant <value_ints = [0]> ()
last = Constant <value_ints = [-1]> ()
block_1d = Reshape (block, last)

rows = Shape <start = 0, end = 1> (q)
cols = Shape <start = 1, end = 2> (q)
n_blocks = Div (cols, block_1d)

x_grid = Concat <axis = 0> (last, n_blocks, block_1d)
x_blocks = Reshape (x, x_grid)
x_abs = Abs (x_blocks)
x_max = ReduceMax <axes = [-1], keepdims = 1> (x_abs)
floor = Constant <value = float {1e-8}> ()
amax = Max (x_max, floor)
c127 = Constant <value = float {127}> ()
minus127 = Constant <value = float {-127}> ()
inverse = Div (c127, amax)
stretched = Mul (x_blocks, inverse)
rounded = Round (stretched)
clipped = Clip (rounded, minus127, c127)
a_by_token = Cast <to = 3> (clipped)
scale_by_token = Div (amax, c127)

a = Transpose <perm = [1, 0, 2]> (a_by_token)
scale = Transpose <perm = [1, 0, 2]> (scale_by_token)
q_grid = Concat <axis = 0> (rows, n_blocks, block_1d)
q_blocks = Reshape (q, q_grid)
q_t = Transpose <perm = [1, 2, 0]> (q_blocks)
dots = MatMulInteger (a, q_t)

a_wide = Cast <to = 6> (a)
a_sum = ReduceSum <keepdims = 1> (a_wide, last)
dots_f = Cast <to = 1> (dots)
a_sum_f = Cast <to = 1> (a_sum)
offset = Mul (a_sum_f, centre)
centred = Sub (dots_f, offset)
per_block = Mul (centred, scale)
total = ReduceSum <keepdims = 0> (per_block, axis0)
batch = Shape <start = 0, end = -1> (x)
y_shape = Concat <axis = 0> (batch, rows)
unscaled = Reshape (total, y_shape)
row_scale = Mul (s_row, unit)
y = Mul (unscaled, row_scale)
)";

constexpr const char* kMatMulA16Body = R"(
unit = Constant <value_float: float = @unit> ()
centre = Constant <value_float: float = @centre> ()
q_t = Transpose <perm = [1, 0]> (q)
q_f = Cast <to = 1> (q_t)
centred = Sub (q_f, centre)
scaled = Mul (centred, unit)
w_t = Mul (scaled, s_row)
y = MatMul (x, w_t)
)";

constexpr const char* kGatherRowsBody = R"(
unit = Constant <value_float: float = @unit> ()
centre = Constant <value_float: float = @centre> ()
last = Constant <value_ints = [-1]> ()
rows = Gather <axis = 0> (q, indices)
row_scale = Gather <axis = 0> (scale, indices)
rows_f = Cast <to = 1> (rows)
centred = Sub (rows_f, centre)
scaled = Mul (centred, unit)
row_scale_1 = Unsqueeze (row_scale, last)
y = Mul (scaled, row_scale_1)
)";

onnx::FunctionProto BuildFunction(const std::string& op) {
  for (const auto& code : fitq::kCodes) {
    if (op == code.op_name) return TrellisDecode(code);
  }
  const std::string hadamard = "Hadamard_";
  if (op.compare(0, hadamard.size(), hadamard) == 0) {
    return Hadamard(std::stoll(op.substr(hadamard.size())));
  }
  if (op == "MatMulA8") {
    return Function("MatMulA8 <unit, centre, block> (x, q, s_row) => (y)",
                    kMatMulA8Body);
  }
  if (op == "MatMulA16") {
    return Function("MatMulA16 <unit, centre> (x, q, s_row) => (y)",
                    kMatMulA16Body);
  }
  return Function("GatherRows <unit, centre> (q, scale, indices) => (y)",
                  kGatherRowsBody);
}

}  // namespace

// ---------------------------------------------------------------------------
// UseFitqOps

class FitqRewriter {
 public:
  FitqRewriter(onnx::ModelProto& model, const FitqCheckpoint& checkpoint,
               bool a8)
      : model_(model), checkpoint_(checkpoint), a8_(a8) {}

  std::vector<FitqSource> Run(const std::vector<std::string>& weights,
                              std::vector<std::string>* left);

 private:
  using Matrix = FitqCheckpoint::Matrix;

  std::string Initializer(const std::string& name, const std::string& weight,
                          FitqPart part) {
    if (names_.insert(name).second) sources_.push_back({name, weight, part});
    return name;
  }

  onnx::NodeProto& Node(const std::string& op,
                        const std::vector<std::string>& inputs,
                        const std::string& output) {
    onnx::NodeProto& node = nodes_.emplace_back();
    for (const auto& input : inputs) node.add_input(input);
    node.add_output(output);
    node.set_name(output);
    node.set_op_type(op);
    return node;
  }

  // Appends one of this domain's operators.
  onnx::NodeProto& Op(const std::string& op,
                      const std::vector<std::string>& inputs,
                      const std::string& output) {
    if (std::find(used_.begin(), used_.end(), op) == used_.end()) {
      used_.push_back(op);
    }
    onnx::NodeProto& node = Node(op, inputs, output);
    node.set_domain(kDomain);
    return node;
  }

  static void SetFormula(onnx::NodeProto& node, const Matrix& m) {
    for (const auto& [name, value] :
         {std::pair{"centre", m.centre}, std::pair{"unit", m.unit}}) {
      auto* attribute = node.add_attribute();
      attribute->set_name(name);
      attribute->set_type(onnx::AttributeProto::FLOAT);
      attribute->set_f(value);
    }
  }

  void MatMul(const std::string& weight, const Matrix& m, std::string x,
              const std::string& output);

  onnx::ModelProto& model_;
  const FitqCheckpoint& checkpoint_;
  const bool a8_;
  std::vector<onnx::NodeProto> nodes_;
  std::vector<std::string> used_;
  std::unordered_set<std::string> names_;
  std::vector<FitqSource> sources_;
  // Projections that read the same activations usually share their input
  // rotation too (q/k/v, gate/up).
  std::map<std::tuple<std::string, std::string, int64_t>, std::string> rotated_;
};

void FitqRewriter::MatMul(const std::string& weight, const Matrix& m,
                          std::string x, const std::string& output) {
  std::string q = weight + ".q";
  if (m.streams != nullptr) {
    Op(fitq::kCodes[m.code].op_name,
       {Initializer(weight + ".streams", weight, FitqPart::kStreams)}, q);
  } else {
    Initializer(q, weight, FitqPart::kCodes);
  }
  if (m.sign_in != nullptr) {
    std::string& rotated = rotated_[{x, m.sign_in_name, m.rot_in}];
    if (rotated.empty()) {
      const std::string signed_x = weight + ".x_signed";
      rotated = weight + ".x_rot";
      Node("Mul",
           {x,
            Initializer(m.sign_in_name + ".signs", weight, FitqPart::kSignIn)},
           signed_x);
      Op("Hadamard_" + std::to_string(m.rot_in), {signed_x}, rotated);
    }
    x = rotated;
  }

  const std::string product =
      m.sign_out == nullptr ? output : weight + ".y_rot";
  const std::vector<std::string> inputs = {
      x, q, Initializer(weight + ".s_row", weight, FitqPart::kRowScale)};
  // FITQ leaves the activations of an unrotated matrix unquantized.
  const bool a8 = a8_ && m.rot_in > 1;
  onnx::NodeProto& node = Op(a8 ? "MatMulA8" : "MatMulA16", inputs, product);
  if (a8) {
    auto* block = node.add_attribute();
    block->set_name("block");
    block->set_type(onnx::AttributeProto::INT);
    block->set_i(checkpoint_.A8Block(m.cols));
  }
  SetFormula(node, m);

  if (m.sign_out != nullptr) {
    const std::string y = weight + ".y_unrot";
    Op("Hadamard_" + std::to_string(m.rot_out), {product}, y);
    Node("Mul",
         {y, Initializer(weight + ".out_signs", weight, FitqPart::kSignOut)},
         output);
  }
}

std::vector<FitqSource> FitqRewriter::Run(
    const std::vector<std::string>& weights, std::vector<std::string>* left) {
  onnx::GraphProto& graph = *model_.mutable_graph();
  const std::set<std::string> wanted(weights.begin(), weights.end());
  std::unordered_map<std::string, std::vector<const onnx::NodeProto*>> users;
  for (const auto& node : graph.node()) {
    for (const auto& name : node.input()) users[name].push_back(&node);
  }
  // Transposed weights that only feed one MatMul's right-hand side.
  std::unordered_map<std::string, std::string> transposed;
  for (const auto& name : weights) {
    const auto uses = users.find(name);
    if (uses == users.end() || uses->second.size() != 1 ||
        uses->second[0]->op_type() != "Transpose") {
      continue;
    }
    const std::string& output = uses->second[0]->output(0);
    const auto products = users.find(output);
    if (products != users.end() && products->second.size() == 1 &&
        products->second[0]->op_type() == "MatMul" &&
        products->second[0]->input(0) != output) {
      transposed[output] = name;
    }
  }

  std::unordered_set<std::string> done;
  for (const auto& node : graph.node()) {
    if (node.op_type() == "MatMul" && transposed.count(node.input(1))) {
      const std::string& name = transposed[node.input(1)];
      if (!checkpoint_.IsExact(name)) {
        const Matrix m = checkpoint_.Layout(name);
        if (!m.table) {
          MatMul(name, m, node.input(0), node.output(0));
          done.insert(name);
          continue;
        }
      }
    }
    if (node.op_type() == "Gather" && wanted.count(node.input(0)) &&
        users[node.input(0)].size() == 1 &&
        !checkpoint_.IsExact(node.input(0))) {
      const std::string& name = node.input(0);
      const Matrix m = checkpoint_.Layout(name);
      if (m.table) {
        SetFormula(Op("GatherRows",
                      {Initializer(name + ".q", name, FitqPart::kCodes),
                       Initializer(name + ".scales", name, FitqPart::kRowScale),
                       node.input(1)},
                      node.output(0)),
                   m);
        done.insert(name);
        continue;
      }
    }
    nodes_.push_back(node);
  }

  graph.clear_node();
  for (auto& node : nodes_) {
    if (node.op_type() == "Transpose") {
      const auto it = transposed.find(node.output(0));
      if (it != transposed.end() && done.count(it->second)) continue;
    }
    *graph.add_node() = std::move(node);
  }
  google::protobuf::RepeatedPtrField<onnx::TensorProto> kept;
  for (auto& tensor : *graph.mutable_initializer()) {
    if (!done.count(tensor.name())) *kept.Add() = std::move(tensor);
  }
  graph.mutable_initializer()->Swap(&kept);
  for (const auto& source : sources_) {
    const FitqTensor tensor = checkpoint_.Describe(source.weight, source.part);
    onnx::TensorProto& initializer = *graph.add_initializer();
    initializer.set_name(source.initializer);
    initializer.set_data_type(tensor.data_type);
    for (int64_t dim : tensor.dims) initializer.add_dims(dim);
  }
  if (!used_.empty()) {
    auto* opset = model_.add_opset_import();
    opset->set_domain(kDomain);
    opset->set_version(kDomainVersion);
    for (const auto& op : used_) *model_.add_functions() = BuildFunction(op);
  }
  if (left != nullptr) {
    left->clear();
    for (const auto& name : weights) {
      if (!done.count(name)) left->push_back(name);
    }
  }
  return std::move(sources_);
}

std::vector<FitqSource> UseFitqOps(onnx::ModelProto& model,
                                   const FitqCheckpoint& checkpoint,
                                   const std::vector<std::string>& weights,
                                   bool a8, std::vector<std::string>* left) {
  return FitqRewriter(model, checkpoint, a8).Run(weights, left);
}

// ---------------------------------------------------------------------------
// Passes

namespace {

// Fills in the initializers named by `sources`, one at a time. With a
// `data_path`, all but the small ones go to that file as external data.
void Hydrate(onnx::ModelProto& model, const FitqCheckpoint& checkpoint,
             const std::vector<FitqSource>& sources,
             const std::string& data_path) {
  // What onnx.save keeps in the model file.
  constexpr size_t kInlineBytes = 1024;
  constexpr uint64_t kAlignment = 4096;
  std::unordered_map<std::string, onnx::TensorProto*> initializers;
  for (auto& tensor : *model.mutable_graph()->mutable_initializer()) {
    initializers[tensor.name()] = &tensor;
  }

  std::ofstream file;
  std::string location;
  uint64_t offset = 0;
  if (data_path.empty()) {
    uint64_t total = model.ByteSizeLong();
    for (const auto& source : sources) {
      const FitqTensor t = checkpoint.Describe(source.weight, source.part);
      const uint64_t item = t.data_type == onnx::TensorProto::DOUBLE ||
                                    t.data_type == onnx::TensorProto::INT64 ||
                                    t.data_type == onnx::TensorProto::UINT64
                                ? 8
                            : t.data_type == onnx::TensorProto::FLOAT ||
                                    t.data_type == onnx::TensorProto::INT32 ||
                                    t.data_type == onnx::TensorProto::UINT32
                                ? 4
                            : t.data_type == onnx::TensorProto::FLOAT16 ||
                                    t.data_type == onnx::TensorProto::INT16 ||
                                    t.data_type == onnx::TensorProto::UINT16
                                ? 2
                                : 1;
      total += ByteSize(t.dims, item).value_or(uint64_t{1} << 62) + 16;
      if (total > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        throw std::invalid_argument(
            "the resulting model is larger than protobuf's 2 GiB limit; set "
            "the external_data_path option to write its weights to a file");
      }
    }
  } else {
    const std::filesystem::path path = Utf8Path(data_path);
    const std::u8string name = path.filename().u8string();
    location.assign(name.begin(), name.end());
    if (location.empty()) {
      throw std::invalid_argument("external_data_path names no file");
    }
    if (checkpoint.IsOwnFile(data_path)) {
      throw std::invalid_argument(
          "external_data_path is one of the checkpoint's own files");
    }
    file.open(path, std::ios::binary | std::ios::trunc);
    if (!file) {
      throw std::runtime_error("cannot write " + Quoted(data_path));
    }
  }

  for (const auto& source : sources) {
    FitqTensor tensor = checkpoint.Read(source.weight, source.part);
    onnx::TensorProto& out = *initializers.at(source.initializer);
    if (!file.is_open() || tensor.data.size() < kInlineBytes) {
      out.set_raw_data(std::move(tensor.data));
      continue;
    }
    const uint64_t padding = (kAlignment - offset % kAlignment) % kAlignment;
    file << std::string(padding, '\0');
    offset += padding;
    file.write(tensor.data.data(),
               static_cast<std::streamsize>(tensor.data.size()));
    out.set_data_location(onnx::TensorProto::EXTERNAL);
    for (const auto& [key, value] :
         {std::pair<std::string, std::string>{"location", location},
          {"offset", std::to_string(offset)},
          {"length", std::to_string(tensor.data.size())}}) {
      auto* entry = out.add_external_data();
      entry->set_key(key);
      entry->set_value(value);
    }
    offset += tensor.data.size();
  }
  if (file.is_open()) {
    file.close();
    if (!file) throw std::runtime_error("cannot write " + Quoted(data_path));
  }
}

// The checkpoint a pass was given: a directory, or a model whose initializers
// are its files.
FitqCheckpoint OpenInput(const PassArgs& args) {
  const std::string dir = args.GetString("checkpoint_dir");
  const auto& files = args.model(0).graph().initializer();
  if (!dir.empty()) {
    if (!files.empty()) {
      throw std::invalid_argument(
          "give the FITQ checkpoint either as the checkpoint_dir option or as "
          "the 'files' model's initializers, not both");
    }
    return FitqCheckpoint::Open(dir);
  }
  if (files.empty()) {
    throw std::invalid_argument(
        "no FITQ checkpoint: set checkpoint_dir, or pass its files as the "
        "'files' model's initializers");
  }
  std::map<std::string, FitqCheckpoint::Bytes> bytes;
  for (const auto& tensor : files) {
    if (tensor.data_type() != onnx::TensorProto::UINT8 ||
        tensor.data_location() == onnx::TensorProto::EXTERNAL) {
      throw std::invalid_argument(
          "'files' initializer " + Quoted(tensor.name()) +
          " must be UINT8 and hold the file's bytes inline");
    }
    auto& file = bytes[tensor.name()];
    if (tensor.has_raw_data() || tensor.int32_data().empty()) {
      // The pass's input models outlive the checkpoint.
      file.data = std::shared_ptr<const char[]>(tensor.raw_data().data(),
                                                [](const char*) {});
      file.size = tensor.raw_data().size();
    } else {
      auto text = std::make_shared<std::string>();
      for (int32_t byte : tensor.int32_data()) {
        text->push_back(static_cast<char>(byte));
      }
      file.data = std::shared_ptr<const char[]>(text, text->data());
      file.size = text->size();
    }
  }
  return FitqCheckpoint::FromFiles(std::move(bytes));
}

json::Value NameList(const std::vector<std::string>& names) {
  std::vector<json::Value> out;
  for (const auto& name : names) out.push_back(json::Value::String(name));
  return json::Value::Array(std::move(out));
}

PassResult Reconstruct(const PassArgs& args) {
  const std::string mode = args.GetString("mode");
  if (mode != "float" && mode != "a8" && mode != "a16") {
    throw std::invalid_argument("mode must be 'float', 'a8' or 'a16', not " +
                                Quoted(mode));
  }
  const FitqCheckpoint checkpoint = OpenInput(args);
  json::Value config = json::Parse(checkpoint.ReadConfigJson());
  config.AsObject("config.json");
  if (checkpoint.Has("lm_head.weight")) {
    // FITQ quantizes the output head separately from the embedding even when
    // the source model ties them (and leaves config.json's tie_word_embeddings
    // set), so use the head it stored.
    config.MutableObject()["tie_word_embeddings"] = json::Value::Bool(false);
  }
  onnx::ModelProto manifest;
  for (const auto& name : checkpoint.Names()) {
    auto& tensor = *manifest.mutable_graph()->add_initializer();
    tensor.set_name(name);
    const std::string dtype = checkpoint.ValueDtype(name);
    if (!FindDtype(dtype)) {
      tensor.set_data_type(onnx::TensorProto::UNDEFINED);
      tensor.set_doc_string(dtype);
      continue;
    }
    const FitqTensor value = checkpoint.Describe(name, FitqPart::kValue);
    tensor.set_data_type(value.data_type);
    for (int64_t dim : value.dims) tensor.add_dims(dim);
  }
  std::vector<std::string> weights;
  PassResult result;
  result.model = ReconstructHfLlamaFamily(config.Dump(), manifest,
                                          args.GetInt("batch_size"),
                                          args.GetInt("seq_len"), &weights);
  std::vector<std::string> left = weights;
  std::vector<FitqSource> sources;
  if (mode != "float") {
    sources =
        UseFitqOps(*result.model, checkpoint, weights, mode == "a8", &left);
  }
  for (const auto& name : left) {
    sources.push_back({name, name, FitqPart::kValue});
  }
  Hydrate(*result.model, checkpoint, sources,
          args.GetString("external_data_path"));
  result.info.MutableObject()["weights"] = NameList(weights);
  return result;
}

PassResult LoadWeights(const PassArgs& args) {
  const FitqCheckpoint checkpoint = OpenInput(args);
  const std::vector<std::string> names =
      args.Has("names") ? args.GetStringList("names") : checkpoint.Names();
  PassResult result;
  onnx::ModelProto& model = result.model.emplace();
  model.set_ir_version(8);
  model.add_opset_import()->set_version(17);
  model.mutable_graph()->set_name("fitq_weights");
  std::vector<FitqSource> sources;
  std::set<std::string> seen;
  for (const auto& name : names) {
    if (!checkpoint.Has(name)) {
      throw std::invalid_argument("not in the FITQ checkpoint: " +
                                  Quoted(name));
    }
    if (!seen.insert(name).second) continue;
    const FitqTensor value = checkpoint.Describe(name, FitqPart::kValue);
    auto& tensor = *model.mutable_graph()->add_initializer();
    tensor.set_name(name);
    tensor.set_data_type(value.data_type);
    for (int64_t dim : value.dims) tensor.add_dims(dim);
    sources.push_back({name, name, FitqPart::kValue});
  }
  Hydrate(model, checkpoint, sources, args.GetString("external_data_path"));
  return result;
}

const char* kInputDoc =
    " The checkpoint comes from the checkpoint_dir option or, when that is "
    "empty, from the 'files' model, whose graph holds one UINT8 initializer "
    "per "
    "checkpoint file, named after the file, with its bytes as raw_data (for "
    "bindings without a filesystem). A result over 2 GiB needs "
    "external_data_path.";

std::vector<PassOptionSpec> CommonOptions() {
  return {
      OptString("checkpoint_dir", "",
                "the checkpoint's directory (empty: read it from the 'files' "
                "model)"),
      OptString(
          "external_data_path", "",
          "write the weights to this file as ONNX external data; save the "
          "resulting model in the same directory (empty: keep them in the "
          "model)"),
  };
}

}  // namespace

void RegisterFitqPasses() {
  {
    PassInfo p;
    p.name = "fitq_reconstruct";
    p.category = "reconstruct";
    p.model_inputs = {"files"};
    p.description =
        std::string(
            "Builds a runnable ONNX model from a FITQ 2.0 trellis-quantized "
            "checkpoint of the Llama family (HuggingFace model_type llama / "
            "mistral / qwen2 / qwen3). Inputs input_ids / position_ids "
            "int64[batch_size, seq_len], output logits.") +
        kInputDoc +
        " info: {weights: [names of the weights used, in order]}. "
        "onnxsim.reconstruct_hf_graph does the same from Python.";
    p.options = CommonOptions();
    p.options.push_back(OptString(
        "mode", "float",
        "'float' decodes the weights to float32. The other two keep them "
        "packed "
        "in the model, using ai.onnxsim.fitq operators: 'a8' also quantizes "
        "activations to INT8 the way FITQ specifies, and 'a16' leaves them in "
        "floating point"));
    p.options.push_back(OptInt("batch_size", 1, "static batch dimension"));
    p.options.push_back(OptInt("seq_len", 8, "static sequence length"));
    p.run = Reconstruct;
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "fitq_load_weights";
    p.category = "reconstruct";
    p.model_inputs = {"files"};
    p.description =
        std::string(
            "Decodes the weights of a FITQ 2.0 trellis-quantized checkpoint of "
            "any architecture. The result is a model without nodes whose "
            "initializers are the weights: float32, or an unquantized tensor's "
            "own type (BF16 becoming float32).") +
        kInputDoc + " onnxsim.load_fitq_weights does the same from Python.";
    p.options = CommonOptions();
    p.options.push_back(Opt("names", PassOptionType::kStringList, "null",
                            "the weights to decode (absent: all of them)"));
    p.run = LoadWeights;
    RegisterPass(std::move(p));
  }
}

}  // namespace onnxsim
