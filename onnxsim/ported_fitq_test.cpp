/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Exercises ported_fitq.cpp through the pass registry on the checkpoint FITQ's
 * own converter wrote (tests/data/fitq_converter): decoded weights against that
 * package's digests, reading from a directory and from memory, external data,
 * and damaged files. tests/test_fitq.py covers the format in more depth and
 * runs the reconstructed models.
 *
 * Plain asserts and a failure counter, like the other *_test.cpp files here --
 * this repository vendors no gtest.
 */
#include "ported_fitq.h"

#include <onnx/onnx_pb.h>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <string>
#include <vector>

#include "json_lite.h"
#include "pass_registry.h"
#include "raw_data_le.h"
#include "tensor_pool_hash.h"

namespace {

int g_failures = 0;

void Check(bool condition, const std::string& what) {
  if (!condition) {
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    ++g_failures;
  }
}

void CheckThrows(const std::function<void()>& fn, const std::string& needle,
                 const std::string& what) {
  try {
    fn();
  } catch (const std::exception& e) {
    Check(std::string(e.what()).find(needle) != std::string::npos,
          what + " (message \"" + e.what() + "\" lacks \"" + needle + "\")");
    return;
  }
  Check(false, what + " (no exception)");
}

const std::string kDir = ONNXSIM_FITQ_TEST_DATA;

std::string ReadFile(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(file),
                     std::istreambuf_iterator<char>());
}

using Files = std::map<std::string, std::string>;

Files CheckpointFiles() {
  Files files;
  for (const char* name : {"fitq_manifest.json", "model.safetensors"}) {
    files[name] = ReadFile(kDir + "/" + name);
  }
  return files;
}

onnx::ModelProto Container(const Files& files) {
  onnx::ModelProto model;
  for (const auto& [name, bytes] : files) {
    auto* tensor = model.mutable_graph()->add_initializer();
    tensor->set_name(name);
    tensor->set_data_type(onnx::TensorProto::UINT8);
    tensor->add_dims(static_cast<int64_t>(bytes.size()));
    tensor->set_raw_data(bytes);
  }
  return model;
}

std::string DirOption() {
  return "{\"checkpoint_dir\": " + onnxsim::json::Quote(kDir);
}

onnx::ModelProto Load(const onnx::ModelProto& files,
                      const std::string& options) {
  return *onnxsim::RunPass("fitq_load_weights", {files}, options).model;
}

void TestWeightsMatchFitq() {
  const auto expected = onnxsim::json::Parse(ReadFile(kDir + "/expected.json"));
  const auto from_dir = Load({}, DirOption() + "}");
  const auto from_memory = Load(Container(CheckpointFiles()), "");
  Check(from_dir.SerializeAsString() == from_memory.SerializeAsString(),
        "a directory and its files in memory give the same model");
  Check(static_cast<size_t>(from_dir.graph().initializer_size()) ==
            expected.AsObject().size(),
        "every weight is loaded");
  for (const auto& tensor : from_dir.graph().initializer()) {
    const auto it = expected.AsObject().find(tensor.name());
    Check(it != expected.AsObject().end() &&
              it->second.AsString() ==
                  onnxsim::tensor_pool::ToHex(onnxsim::tensor_pool::RawDigest(
                      onnxsim::tensor_pool::HashAlgorithm::kSha256,
                      tensor.raw_data())),
          tensor.name() + " matches FITQ's reference reader");
  }

  const auto one = Load({}, DirOption() + ", \"names\": [\"table_3.weight\"]}");
  Check(one.graph().initializer_size() == 1 &&
            one.graph().initializer(0).name() == "table_3.weight",
        "names selects weights");
  CheckThrows([] { Load({}, DirOption() + ", \"names\": [\"nope\"]}"); },
              "nope", "an unknown name");
}

void TestExternalData() {
  const auto dir =
      std::filesystem::temp_directory_path() / "onnxsim_ported_fitq_test";
  std::filesystem::create_directories(dir);
  const std::string path = (dir / "weights.data").string();
  const auto inline_model = Load({}, DirOption() + "}");
  const auto model = Load({}, DirOption() + ", \"external_data_path\": " +
                                  onnxsim::json::Quote(path) + "}");
  const std::string data = ReadFile(path);
  int external = 0;
  for (int i = 0; i < model.graph().initializer_size(); ++i) {
    const auto& got = model.graph().initializer(i);
    const auto& want = inline_model.graph().initializer(i);
    std::string bytes = got.raw_data();
    if (got.data_location() == onnx::TensorProto::EXTERNAL) {
      ++external;
      std::map<std::string, std::string> entry;
      for (const auto& e : got.external_data()) entry[e.key()] = e.value();
      Check(entry["location"] == "weights.data", "a relative location");
      bytes = data.substr(std::stoull(entry["offset"]),
                          std::stoull(entry["length"]));
    }
    Check(got.name() == want.name() && bytes == want.raw_data(),
          got.name() + " is the same as external data");
  }
  Check(external > 20, "the large weights are external");
  std::filesystem::remove_all(dir);

  CheckThrows(
      [] {
        Load({}, DirOption() + ", \"external_data_path\": " +
                     onnxsim::json::Quote(kDir + "/model.safetensors") + "}");
      },
      "own files", "writing over the checkpoint");
}

void TestDamagedFiles() {
  const Files good = CheckpointFiles();
  const std::string& shard = good.at("model.safetensors");
  const auto check = [&](const std::string& name, std::string bytes,
                         const std::string& needle, const std::string& what) {
    Files files = good;
    files[name] = std::move(bytes);
    CheckThrows([&] { Load(Container(files), ""); }, needle, what);
  };
  // Every truncation has to be noticed, not read past.
  for (size_t size : {size_t{0}, size_t{7}, size_t{8}, size_t{100},
                      shard.size() / 2, shard.size() - 1}) {
    check("model.safetensors", shard.substr(0, size), "model.safetensors",
          "a shard of " + std::to_string(size) + " bytes");
  }
  std::string bytes = shard;
  onnxsim::StoreLE<uint64_t>(bytes.data(), ~uint64_t{0} - 3);
  check("model.safetensors", bytes, "not a safetensors file",
        "a huge header size");
  bytes = shard;
  // The first tensor's first byte; the file ends in padding no digest covers.
  bytes[8 + onnxsim::LoadLE<uint64_t>(bytes.data())] ^= 1;
  check("model.safetensors", bytes, "SHA-256", "a flipped bit");
  bytes = good.at("fitq_manifest.json");
  bytes[bytes.find("\"rot_in\":128") + 9] = '2';
  check("fitq_manifest.json", bytes, "signature", "an edited manifest");
  check("fitq_manifest.json", "{}", "malformed", "an empty manifest");
  Files files = good;
  files.erase("model.safetensors");
  CheckThrows([&] { Load(Container(files), ""); }, "model.safetensors",
              "a missing shard");
}

void TestInputs() {
  const auto files = Container(CheckpointFiles());
  CheckThrows([] { Load({}, ""); }, "checkpoint_dir", "no input");
  CheckThrows([&] { Load(files, DirOption() + "}"); }, "not both",
              "two inputs");
  CheckThrows(
      [&] {
        onnxsim::RunPass("fitq_reconstruct", {files}, "{\"mode\": \"int4\"}");
      },
      "mode must be", "an unknown mode");
  CheckThrows([&] { onnxsim::RunPass("fitq_reconstruct", {files}); },
              "config.json", "no config.json");
}

}  // namespace

int main() {
  TestWeightsMatchFitq();
  TestExternalData();
  TestDamagedFiles();
  TestInputs();
  if (g_failures) {
    std::fprintf(stderr, "%d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("ported_fitq_test: OK\n");
  return 0;
}
