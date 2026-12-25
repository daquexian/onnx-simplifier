// SPDX-License-Identifier: Apache-2.0
//
// Reads FITQ 2.0 (https://github.com/Morrowmake/fitq) checkpoints: 0.5-6 bit
// trellis-coded weights, stored as a HuggingFace-shaped directory plus a
// fitq_manifest.json that says how each weight is encoded in the *.safetensors
// shards. Written from the format specification, FORMAT.md (CC BY 4.0,
// Copyright 2026 Morrowmake), whose section numbers the comments refer to.
//
// Two passes make this available to every binding (pass_registry.h):
//
//   fitq_reconstruct   the checkpoint as a runnable ONNX model, its weights
//                      decoded to float32 or kept packed
//   fitq_load_weights  the decoded weights, as a model's initializers
//
// onnxsim/fitq.py, onnxsim/fitq_ops.py and hf_reconstruct.py use the classes
// below directly instead, so that a checkpoint larger than protobuf's 2 GiB
// limit crosses into Python one tensor at a time.
//
// Checkpoints are downloaded files, so nothing in them is trusted: every size
// and offset is checked before use, and every tensor against its SHA-256
// digest in the manifest.
//
// The ai.onnxsim.fitq operators
// -----------------------------
// FITQ itself defines no ONNX operators, so this domain is onnxsim's own. Every
// operator is a model-local function whose body uses standard ONNX operators
// only. A runtime that has a kernel for one can match it by name; any other
// runtime runs the body. The operators are:
//
// TrellisDecode_<code>(streams) -> q
//     The packed uint32[K/16, N/16, W] tiles of an N x K matrix to its
//     uint8[N, K] codes. One operator per code, because a FITQ code name stands
//     for one fixed formula forever (section 1.2). A model carries only the
//     ones it uses.
// Hadamard_<b>(x) -> y
//     Multiplies each length-b block of the last axis by the normalized
//     Sylvester Hadamard matrix.
// MatMulA8<unit, centre, block>(x, q, s_row) -> y
//     x times the transposed matrix (q - centre) * unit * s_row, with x
//     quantized on the fly to INT8, one scale per `block` values (section 4).
// MatMulA16<unit, centre>(x, q, s_row) -> y
//     The same product with x left in floating point.
// GatherRows<unit, centre>(q, scale, indices) -> y
//     Embedding lookup in an 8-bit table.
//
// A rotated FITQ matrix W = S_out H_out W~ H_in S_in therefore becomes
// x * s_in -> Hadamard -> MatMulA8 -> Hadamard -> * s_out.

#pragma once

#include <onnx/onnx_pb.h>

#include <cstdint>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "json_lite.h"

namespace onnxsim {

// The checkpoint is corrupt, incomplete, or uses something this reader does not
// implement.
class FitqFormatError : public std::invalid_argument {
 public:
  using std::invalid_argument::invalid_argument;
};

struct FitqTensor {
  int32_t data_type = 0;  // onnx::TensorProto::DataType
  std::vector<int64_t> dims;
  std::string data;  // little-endian, like TensorProto::raw_data
};

// Which form of a weight to read.
enum class FitqPart {
  kValue,     // the weight itself: float32, or an unquantized tensor's own type
  kStreams,   // trellis words, uint32[cols / 16, rows / 16, words per tile]
  kCodes,     // the 8-bit codes, uint8[rows, cols], decoded if need be
  kRowScale,  // float32[rows]
  kSignIn,    // the input rotation's signs, float32[cols]
  kSignOut,   // the output rotation's signs, float32[rows]
};

// An initializer whose data is still in the checkpoint.
struct FitqSource {
  std::string initializer;
  std::string weight;
  FitqPart part;
};

// An opened checkpoint. Opening checks the manifest against its own digests;
// each tensor's bytes are checked when that tensor is first read. Not
// thread-safe.
class FitqCheckpoint {
 public:
  struct Bytes {
    std::shared_ptr<const char[]> data;
    uint64_t size = 0;
  };

  // Opens the checkpoint in directory `dir`.
  static FitqCheckpoint Open(const std::string& dir);
  // Opens a checkpoint held in memory, as file name -> contents.
  static FitqCheckpoint FromFiles(std::map<std::string, Bytes> files);

  // The model's weights, sorted. Rotation sign vectors are part of the
  // encoding, not weights, so they are left out.
  std::vector<std::string> Names() const;
  bool Has(const std::string& weight) const;
  // Whether `path` is one of the files read by this checkpoint.
  bool IsOwnFile(const std::string& path) const;
  std::string ReadConfigJson() const;

  // The safetensors dtype name and shape of a weight's kValue form.
  std::string ValueDtype(const std::string& weight) const;
  // `part` of a weight with `data` left empty.
  FitqTensor Describe(const std::string& weight, FitqPart part) const;
  FitqTensor Read(const std::string& weight, FitqPart part) const;

 private:
  friend class FitqRewriter;

  struct Span {
    std::string dtype;  // safetensors name
    std::vector<int64_t> shape;
    std::string_view bytes;
  };

  // A quantized matrix (packed or plain8) or table (packedrow or int8row) as
  // stored. Exactly one of `streams` (code >= 0) and `codes` is set.
  struct Matrix {
    int64_t rows = 0;
    int64_t cols = 0;
    bool table = false;
    int code = -1;  // index into fitq::kCodes
    float unit = 1.0f;
    float centre = 128.0f;
    const Span* row_scale = nullptr;
    const Span* streams = nullptr;
    const Span* codes = nullptr;
    int64_t rot_in = 1;
    int64_t rot_out = 1;
    std::string sign_in_name;
    const Span* sign_in = nullptr;   // set if rot_in > 1
    const Span* sign_out = nullptr;  // set if rot_out > 1
  };

  FitqCheckpoint() = default;
  void Load(const std::string& manifest);
  Bytes ReadFile(const std::string& name) const;
  void IndexShard(const std::string& file);
  const json::Value& Record(const std::string& name) const;
  const Span& Entry(const std::string& name, const std::string& part) const;
  const Span& Part(const std::string& name, const std::string& part,
                   const std::vector<int64_t>& shape) const;
  void Verify(const std::string& name) const;
  bool IsExact(const std::string& weight) const;
  Matrix Layout(const std::string& weight) const;
  // How many consecutive activations share a scale, for a matrix with `cols`
  // inputs (section 4).
  int64_t A8Block(int64_t cols) const;
  static void DecodeCodes(const Matrix& m, int64_t row_begin, int64_t row_end,
                          uint8_t* out);
  static std::string DecodeValues(const Matrix& m);

  std::string dir_;  // empty when in memory
  std::map<std::string, Bytes> files_;
  json::Value meta_;
  json::Value tensors_;
  std::vector<std::map<std::string, Span>> shards_;
  mutable std::set<std::string> verified_;
};

// Replaces, in place, MatMul(x, Transpose(w)) and Gather(w, indices) on the
// named float initializers by ai.onnxsim.fitq operators on the checkpoint's
// stored form. `a8` also quantizes activations to INT8. The initializers this
// adds have no data; they are returned. `left` receives the weights still used
// as floats.
std::vector<FitqSource> UseFitqOps(onnx::ModelProto& model,
                                   const FitqCheckpoint& checkpoint,
                                   const std::vector<std::string>& weights,
                                   bool a8, std::vector<std::string>* left);

// Registers "fitq_reconstruct" and "fitq_load_weights".
void RegisterFitqPasses();

}  // namespace onnxsim
