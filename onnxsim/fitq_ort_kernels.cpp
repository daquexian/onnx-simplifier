// An ONNX Runtime custom-op library with native CPU kernels for the
// ai.onnxsim.fitq operators TrellisDecode_<code> (onnxsim/fitq_ops.py). Load it
// with SessionOptions::RegisterCustomOpsLibrary, or from Python with
// onnxsim.register_fitq_kernels(). ONNX Runtime prefers these kernels to the
// function bodies stored in the model.
//
// It talks to ONNX Runtime only through the C API table the runtime passes in,
// so it links against nothing and one build serves every runtime since the
// vendored header's version.

#include <array>
#include <cstdint>
#include <new>
#include <utility>

#include "fitq_decode.h"
#include "onnxruntime_c_api.h"

// ORT_EXPORT is empty outside Windows, and this project hides symbols by
// default.
#ifdef _WIN32
#define FITQ_EXPORT __declspec(dllexport)
#else
#define FITQ_EXPORT __attribute__((visibility("default")))
#endif

namespace {

using onnxsim::fitq::kCodes;

using DecodeFn = void (*)(const uint32_t*, int64_t, int64_t, uint8_t*);

struct DecodeOp : OrtCustomOp {
  const char* name;
  int64_t tile_words;
  DecodeFn decode;
};

struct Kernel {
  const OrtApi* api;
  const DecodeOp* op;
};

#define FITQ_RETURN_IF_ERROR(expr)                   \
  do {                                               \
    if (OrtStatusPtr status = (expr)) return status; \
  } while (0)

OrtStatusPtr ORT_API_CALL CreateKernel(const OrtCustomOp* op, const OrtApi* api,
                                       const OrtKernelInfo*, void** kernel) {
  *kernel = new (std::nothrow) Kernel{api, static_cast<const DecodeOp*>(op)};
  if (*kernel == nullptr) {
    return api->CreateStatus(ORT_FAIL, "out of memory");
  }
  return nullptr;
}

OrtStatusPtr ORT_API_CALL Compute(void* kernel, OrtKernelContext* context) {
  const auto& [api, op] = *static_cast<const Kernel*>(kernel);
  const OrtValue* streams = nullptr;
  FITQ_RETURN_IF_ERROR(api->KernelContext_GetInput(context, 0, &streams));

  OrtTensorTypeAndShapeInfo* info = nullptr;
  FITQ_RETURN_IF_ERROR(api->GetTensorTypeAndShape(streams, &info));
  size_t rank = 0;
  int64_t dims[3] = {0, 0, 0};
  OrtStatusPtr status = api->GetDimensionsCount(info, &rank);
  if (status == nullptr && rank == 3) {
    status = api->GetDimensions(info, dims, 3);
  }
  api->ReleaseTensorTypeAndShapeInfo(info);
  if (status != nullptr) return status;
  if (rank != 3 || dims[2] != op->tile_words) {
    return api->CreateStatus(
        ORT_INVALID_ARGUMENT,
        "FITQ streams must be [K/16, N/16, W], with W the code's words per "
        "tile");
  }

  const int64_t out_dims[2] = {dims[1] * onnxsim::fitq::kTileSide,
                               dims[0] * onnxsim::fitq::kTileSide};
  OrtValue* out = nullptr;
  FITQ_RETURN_IF_ERROR(
      api->KernelContext_GetOutput(context, 0, out_dims, 2, &out));
  void* in_data = nullptr;
  void* out_data = nullptr;
  // The C API has no const accessor; the input is only read.
  FITQ_RETURN_IF_ERROR(
      api->GetTensorMutableData(const_cast<OrtValue*>(streams), &in_data));
  FITQ_RETURN_IF_ERROR(api->GetTensorMutableData(out, &out_data));
  op->decode(static_cast<const uint32_t*>(in_data), dims[1], dims[0],
             static_cast<uint8_t*>(out_data));
  return nullptr;
}

template <size_t kIndex>
DecodeOp MakeOp() {
  DecodeOp op{};
  op.version = ORT_API_VERSION;
  op.name = kCodes[kIndex].op_name;
  op.tile_words = onnxsim::fitq::TileWords(kCodes[kIndex]);
  op.decode = onnxsim::fitq::DecodeMatrix<kIndex>;
  op.GetName = [](const OrtCustomOp* self) {
    return static_cast<const DecodeOp*>(self)->name;
  };
  // Null means the CPU execution provider.
  op.GetExecutionProviderType = [](const OrtCustomOp*) -> const char* {
    return nullptr;
  };
  op.GetInputTypeCount = [](const OrtCustomOp*) -> size_t { return 1; };
  op.GetInputType = [](const OrtCustomOp*, size_t) {
    return ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32;
  };
  op.GetInputCharacteristic = [](const OrtCustomOp*, size_t) {
    return INPUT_OUTPUT_REQUIRED;
  };
  op.GetInputMemoryType = [](const OrtCustomOp*, size_t) {
    return OrtMemTypeDefault;
  };
  op.GetOutputTypeCount = [](const OrtCustomOp*) -> size_t { return 1; };
  op.GetOutputType = [](const OrtCustomOp*, size_t) {
    return ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
  };
  op.GetOutputCharacteristic = [](const OrtCustomOp*, size_t) {
    return INPUT_OUTPUT_REQUIRED;
  };
  op.CreateKernelV2 = CreateKernel;
  op.KernelComputeV2 = Compute;
  op.KernelDestroy = [](void* kernel) { delete static_cast<Kernel*>(kernel); };
  return op;
}

template <size_t... kIndices>
std::array<DecodeOp, sizeof...(kIndices)> MakeOps(
    std::index_sequence<kIndices...>) {
  return {MakeOp<kIndices>()...};
}

struct Domain {
  OrtCustomOpDomain* domain = nullptr;
  OrtStatusPtr status = nullptr;
};

// Sessions refer to the domain and its operators for as long as they live, so
// both are made once and never released.
Domain MakeDomain(const OrtApi* api) {
  static const auto ops = MakeOps(std::make_index_sequence<kCodes.size()>());
  Domain result;
  result.status = api->CreateCustomOpDomain("ai.onnxsim.fitq", &result.domain);
  for (const DecodeOp& op : ops) {
    if (result.status != nullptr) break;
    result.status = api->CustomOpDomain_Add(result.domain, &op);
  }
  return result;
}

}  // namespace

extern "C" FITQ_EXPORT OrtStatusPtr ORT_API_CALL
RegisterCustomOps(OrtSessionOptions* options, const OrtApiBase* base) {
  const OrtApi* api = base->GetApi(ORT_API_VERSION);
  if (api == nullptr) {
    return base->GetApi(1)->CreateStatus(
        ORT_FAIL, "onnxsim's FITQ kernels need ONNX Runtime 1.16 or later");
  }
  static const Domain domain = MakeDomain(api);
  if (domain.status != nullptr) {
    // The caller releases the status it gets, so hand out a copy.
    return api->CreateStatus(api->GetErrorCode(domain.status),
                             api->GetErrorMessage(domain.status));
  }
  return api->AddCustomOpDomain(options, domain.domain);
}
