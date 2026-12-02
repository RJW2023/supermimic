// TensorRT 10 GPU inference wrapper with CUDA Graph capture for SuperMimic G1 deploy.
// Mirrors SONIC gear_sonic_deploy's PolicyEngine / EncoderEngine design:
//   - ONNX -> serialized TensorRT engine cached on disk (FP32 default, optional FP16)
//   - Pinned host memory + device buffers + dedicated CUDA stream
//   - CUDA Graph capture over enqueueV3 for deterministic sub-millisecond latency

#include <NvInfer.h>
#include <NvOnnxParser.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

namespace {

thread_local std::string g_last_error;

void set_error(const std::string& msg) {
  g_last_error = msg;
}

class QuietLogger final : public nvinfer1::ILogger {
 public:
  void log(Severity severity, const char* msg) noexcept override {
    if (severity == Severity::kERROR || severity == Severity::kINTERNAL_ERROR) {
      std::fprintf(stderr, "[SuperMimic TRT ERROR] %s\n", msg);
      set_error(msg);
    }
  }
};

QuietLogger g_logger;

struct TensorSlot {
  std::string name;
  size_t numel = 0;
  size_t nbytes = 0;
  void* d_ptr = nullptr;
  float* h_ptr = nullptr;
};

struct TrtHandle {
  std::unique_ptr<nvinfer1::IRuntime> runtime;
  std::unique_ptr<nvinfer1::ICudaEngine> engine;
  std::unique_ptr<nvinfer1::IExecutionContext> context;
  cudaStream_t stream = nullptr;
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t graph_exec = nullptr;
  bool graph_captured = false;
  std::vector<TensorSlot> inputs;
  TensorSlot output;

  ~TrtHandle() {
    if (graph_exec != nullptr) {
      cudaGraphExecDestroy(graph_exec);
    }
    if (graph != nullptr) {
      cudaGraphDestroy(graph);
    }
    if (stream != nullptr) {
      cudaStreamDestroy(stream);
    }
    for (auto& slot : inputs) {
      if (slot.d_ptr != nullptr) cudaFree(slot.d_ptr);
      if (slot.h_ptr != nullptr) cudaFreeHost(slot.h_ptr);
    }
    if (output.d_ptr != nullptr) cudaFree(output.d_ptr);
    if (output.h_ptr != nullptr) cudaFreeHost(output.h_ptr);
    context.reset();
    engine.reset();
    runtime.reset();
  }
};

bool allocate_slot(TensorSlot& slot) {
  if (slot.numel == 0) {
    set_error("Tensor '" + slot.name + "' has zero elements");
    return false;
  }
  slot.nbytes = slot.numel * sizeof(float);
  cudaError_t err = cudaMalloc(&slot.d_ptr, slot.nbytes);
  if (err != cudaSuccess) {
    set_error(std::string("cudaMalloc failed for '") + slot.name + "': " + cudaGetErrorString(err));
    return false;
  }
  err = cudaMallocHost(reinterpret_cast<void**>(&slot.h_ptr), slot.nbytes);
  if (err != cudaSuccess) {
    set_error(
        std::string("cudaMallocHost failed for '") + slot.name + "': " + cudaGetErrorString(err));
    return false;
  }
  std::memset(slot.h_ptr, 0, slot.nbytes);
  err = cudaMemset(slot.d_ptr, 0, slot.nbytes);
  if (err != cudaSuccess) {
    set_error(std::string("cudaMemset failed for '") + slot.name + "': " + cudaGetErrorString(err));
    return false;
  }
  return true;
}

bool compute_numel(const nvinfer1::Dims& dims, size_t& out_numel) {
  if (dims.nbDims <= 0) return false;
  size_t prod = 1;
  for (int32_t i = 0; i < dims.nbDims; ++i) {
    if (dims.d[i] <= 0) return false;
    prod *= static_cast<size_t>(dims.d[i]);
  }
  out_numel = prod;
  return true;
}

}  // namespace

extern "C" {

const char* sm_trt_last_error() {
  return g_last_error.c_str();
}

int sm_trt_gpu_info(char* buf, int buf_size) {
  g_last_error.clear();
  if (buf == nullptr || buf_size <= 0) {
    set_error("Invalid buffer");
    return -1;
  }
  int count = 0;
  cudaError_t err = cudaGetDeviceCount(&count);
  if (err != cudaSuccess || count <= 0) {
    set_error(err != cudaSuccess ? cudaGetErrorString(err) : "No CUDA device available");
    return -1;
  }
  cudaDeviceProp prop{};
  err = cudaGetDeviceProperties(&prop, 0);
  if (err != cudaSuccess) {
    set_error(cudaGetErrorString(err));
    return -1;
  }
  int written = std::snprintf(
      buf, static_cast<size_t>(buf_size), "%s|trt%d", prop.name, getInferLibVersion());
  if (written < 0 || written >= buf_size) {
    set_error("GPU info buffer truncated");
    return -1;
  }
  return 0;
}

int sm_trt_build_engine(const char* onnx_path, const char* engine_path, int use_fp16) {
  g_last_error.clear();
  if (onnx_path == nullptr || engine_path == nullptr) {
    set_error("Null path argument");
    return -1;
  }
  cudaError_t cuda_err = cudaSetDevice(0);
  if (cuda_err != cudaSuccess) {
    set_error(std::string("cudaSetDevice(0) failed: ") + cudaGetErrorString(cuda_err));
    return -1;
  }

  std::unique_ptr<nvinfer1::IBuilder> builder(nvinfer1::createInferBuilder(g_logger));
  if (!builder) {
    set_error("Failed to create TensorRT IBuilder");
    return -1;
  }

  std::unique_ptr<nvinfer1::INetworkDefinition> network(builder->createNetworkV2(0U));
  if (!network) {
    set_error("Failed to create TensorRT INetworkDefinition");
    return -1;
  }

  std::unique_ptr<nvonnxparser::IParser> parser(nvonnxparser::createParser(*network, g_logger));
  if (!parser) {
    set_error("Failed to create TensorRT ONNX parser");
    return -1;
  }

  if (!parser->parseFromFile(onnx_path, static_cast<int>(nvinfer1::ILogger::Severity::kWARNING))) {
    if (g_last_error.empty()) {
      set_error(std::string("Failed to parse ONNX model: ") + onnx_path);
    }
    return -1;
  }

  if (network->getNbInputs() < 1 || network->getNbOutputs() != 1) {
    set_error("Expected >= 1 input and exactly 1 output in ONNX model");
    return -1;
  }

  std::unique_ptr<nvinfer1::IBuilderConfig> config(builder->createBuilderConfig());
  if (!config) {
    set_error("Failed to create TensorRT IBuilderConfig");
    return -1;
  }
  config->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, 1ULL << 30);
  if (use_fp16 != 0 && builder->platformHasFastFp16()) {
    config->setFlag(nvinfer1::BuilderFlag::kFP16);
  }

  // Bind any dynamic axis (typically batch=-1) to 1, matching SONIC single-robot deploy.
  bool has_dynamic = false;
  for (int32_t i = 0; i < network->getNbInputs(); ++i) {
    auto dims = network->getInput(i)->getDimensions();
    for (int32_t d = 0; d < dims.nbDims; ++d) {
      if (dims.d[d] == -1) {
        has_dynamic = true;
      }
    }
  }
  if (has_dynamic) {
    auto* profile = builder->createOptimizationProfile();
    if (profile == nullptr) {
      set_error("Failed to create TensorRT optimization profile");
      return -1;
    }
    for (int32_t i = 0; i < network->getNbInputs(); ++i) {
      auto* tensor = network->getInput(i);
      auto dims = tensor->getDimensions();
      for (int32_t d = 0; d < dims.nbDims; ++d) {
        if (dims.d[d] == -1) {
          dims.d[d] = 1;
        }
      }
      const char* name = tensor->getName();
      profile->setDimensions(name, nvinfer1::OptProfileSelector::kMIN, dims);
      profile->setDimensions(name, nvinfer1::OptProfileSelector::kOPT, dims);
      profile->setDimensions(name, nvinfer1::OptProfileSelector::kMAX, dims);
    }
    config->addOptimizationProfile(profile);
  }

  std::unique_ptr<nvinfer1::IHostMemory> plan(builder->buildSerializedNetwork(*network, *config));
  if (!plan || plan->size() == 0) {
    if (g_last_error.empty()) {
      set_error("TensorRT buildSerializedNetwork returned empty plan");
    }
    return -1;
  }

  std::string tmp_path = std::string(engine_path) + ".tmp";
  {
    std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
    if (!out) {
      set_error("Failed to open temp engine path for writing: " + tmp_path);
      return -1;
    }
    out.write(static_cast<const char*>(plan->data()), static_cast<std::streamsize>(plan->size()));
    if (!out.good()) {
      set_error("Failed writing serialized TensorRT engine: " + tmp_path);
      return -1;
    }
  }
  if (std::rename(tmp_path.c_str(), engine_path) != 0) {
    std::remove(tmp_path.c_str());
    set_error(std::string("Failed renaming temp engine to ") + engine_path);
    return -1;
  }
  return 0;
}

void* sm_trt_create(const char* engine_path) {
  g_last_error.clear();
  if (engine_path == nullptr) {
    set_error("Null engine_path");
    return nullptr;
  }
  cudaError_t cuda_err = cudaSetDevice(0);
  if (cuda_err != cudaSuccess) {
    set_error(std::string("cudaSetDevice(0) failed: ") + cudaGetErrorString(cuda_err));
    return nullptr;
  }

  std::ifstream in(engine_path, std::ios::binary | std::ios::ate);
  if (!in) {
    set_error(std::string("Cannot open TensorRT engine file: ") + engine_path);
    return nullptr;
  }
  std::streamsize size = in.tellg();
  if (size <= 0) {
    set_error(std::string("Empty TensorRT engine file: ") + engine_path);
    return nullptr;
  }
  std::vector<char> bytes(static_cast<size_t>(size));
  in.seekg(0, std::ios::beg);
  if (!in.read(bytes.data(), size)) {
    set_error(std::string("Failed reading TensorRT engine file: ") + engine_path);
    return nullptr;
  }

  auto handle = std::make_unique<TrtHandle>();
  handle->runtime.reset(nvinfer1::createInferRuntime(g_logger));
  if (!handle->runtime) {
    set_error("Failed to create TensorRT IRuntime");
    return nullptr;
  }
  handle->engine.reset(handle->runtime->deserializeCudaEngine(bytes.data(), bytes.size()));
  if (!handle->engine) {
    if (g_last_error.empty()) {
      set_error("Failed to deserialize TensorRT engine");
    }
    return nullptr;
  }
  handle->context.reset(handle->engine->createExecutionContext());
  if (!handle->context) {
    set_error("Failed to create TensorRT IExecutionContext");
    return nullptr;
  }

  cuda_err = cudaStreamCreate(&handle->stream);
  if (cuda_err != cudaSuccess) {
    set_error(std::string("cudaStreamCreate failed: ") + cudaGetErrorString(cuda_err));
    return nullptr;
  }

  // First pass: resolve any dynamic input shapes to batch=1.
  const int32_t nb_io = handle->engine->getNbIOTensors();
  for (int32_t i = 0; i < nb_io; ++i) {
    const char* name = handle->engine->getIOTensorName(i);
    if (handle->engine->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT) {
      auto dims = handle->engine->getTensorShape(name);
      bool changed = false;
      for (int32_t d = 0; d < dims.nbDims; ++d) {
        if (dims.d[d] == -1) {
          dims.d[d] = 1;
          changed = true;
        }
      }
      if (changed && !handle->context->setInputShape(name, dims)) {
        set_error(std::string("setInputShape failed for '") + name + "'");
        return nullptr;
      }
    }
  }

  // Second pass: allocate buffers and bind tensor addresses.
  bool have_output = false;
  for (int32_t i = 0; i < nb_io; ++i) {
    const char* name = handle->engine->getIOTensorName(i);
    if (handle->engine->getTensorDataType(name) != nvinfer1::DataType::kFLOAT) {
      set_error(std::string("Tensor '") + name + "' is not float32");
      return nullptr;
    }
    auto dims = handle->context->getTensorShape(name);
    TensorSlot slot;
    slot.name = name;
    if (!compute_numel(dims, slot.numel)) {
      set_error(std::string("Invalid resolved shape for tensor '") + name + "'");
      return nullptr;
    }
    if (!allocate_slot(slot)) {
      return nullptr;
    }
    if (!handle->context->setTensorAddress(name, slot.d_ptr)) {
      set_error(std::string("setTensorAddress failed for '") + name + "'");
      return nullptr;
    }
    if (handle->engine->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT) {
      handle->inputs.push_back(std::move(slot));
    } else {
      if (have_output) {
        set_error("Expected exactly 1 output tensor in TensorRT engine");
        return nullptr;
      }
      handle->output = std::move(slot);
      have_output = true;
    }
  }

  if (handle->inputs.empty() || !have_output) {
    set_error("TensorRT engine missing inputs or output");
    return nullptr;
  }

  // Warmup once, then capture a CUDA Graph (matching SONIC PolicyEngine::CaptureGraph).
  if (!handle->context->enqueueV3(handle->stream)) {
    set_error("Warmup enqueueV3 failed");
    return nullptr;
  }
  cuda_err = cudaStreamSynchronize(handle->stream);
  if (cuda_err != cudaSuccess) {
    set_error(std::string("Warmup sync failed: ") + cudaGetErrorString(cuda_err));
    return nullptr;
  }

  if (cudaStreamBeginCapture(handle->stream, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
    bool ok = handle->context->enqueueV3(handle->stream);
    cudaError_t end_err = cudaStreamEndCapture(handle->stream, &handle->graph);
    if (ok && end_err == cudaSuccess && handle->graph != nullptr) {
      if (cudaGraphInstantiate(&handle->graph_exec, handle->graph, nullptr, nullptr, 0) ==
          cudaSuccess) {
        handle->graph_captured = true;
      } else {
        cudaGraphDestroy(handle->graph);
        handle->graph = nullptr;
      }
    } else if (handle->graph != nullptr) {
      cudaGraphDestroy(handle->graph);
      handle->graph = nullptr;
    }
  }

  return handle.release();
}

void sm_trt_destroy(void* raw_handle) {
  delete static_cast<TrtHandle*>(raw_handle);
}

int sm_trt_num_inputs(void* raw_handle) {
  auto* h = static_cast<TrtHandle*>(raw_handle);
  return h != nullptr ? static_cast<int>(h->inputs.size()) : -1;
}

const char* sm_trt_input_name(void* raw_handle, int idx) {
  auto* h = static_cast<TrtHandle*>(raw_handle);
  if (h == nullptr || idx < 0 || static_cast<size_t>(idx) >= h->inputs.size()) {
    return "";
  }
  return h->inputs[static_cast<size_t>(idx)].name.c_str();
}

size_t sm_trt_input_numel(void* raw_handle, int idx) {
  auto* h = static_cast<TrtHandle*>(raw_handle);
  if (h == nullptr || idx < 0 || static_cast<size_t>(idx) >= h->inputs.size()) {
    return 0;
  }
  return h->inputs[static_cast<size_t>(idx)].numel;
}

const char* sm_trt_output_name(void* raw_handle) {
  auto* h = static_cast<TrtHandle*>(raw_handle);
  return h != nullptr ? h->output.name.c_str() : "";
}

size_t sm_trt_output_numel(void* raw_handle) {
  auto* h = static_cast<TrtHandle*>(raw_handle);
  return h != nullptr ? h->output.numel : 0;
}

int sm_trt_graph_captured(void* raw_handle) {
  auto* h = static_cast<TrtHandle*>(raw_handle);
  return (h != nullptr && h->graph_captured) ? 1 : 0;
}

int sm_trt_infer(void* raw_handle, const float* const* inputs, int num_inputs, float* output) {
  auto* h = static_cast<TrtHandle*>(raw_handle);
  if (h == nullptr || inputs == nullptr || output == nullptr ||
      static_cast<size_t>(num_inputs) != h->inputs.size()) {
    set_error("Invalid arguments to sm_trt_infer");
    return -1;
  }

  for (size_t i = 0; i < h->inputs.size(); ++i) {
    auto& slot = h->inputs[i];
    if (inputs[i] == nullptr) {
      set_error("Null input pointer in sm_trt_infer");
      return -1;
    }
    std::memcpy(slot.h_ptr, inputs[i], slot.nbytes);
    cudaError_t err = cudaMemcpyAsync(
        slot.d_ptr, slot.h_ptr, slot.nbytes, cudaMemcpyHostToDevice, h->stream);
    if (err != cudaSuccess) {
      set_error(std::string("H2D cudaMemcpyAsync failed: ") + cudaGetErrorString(err));
      return -1;
    }
  }

  if (h->graph_captured && h->graph_exec != nullptr) {
    cudaError_t err = cudaGraphLaunch(h->graph_exec, h->stream);
    if (err != cudaSuccess) {
      set_error(std::string("cudaGraphLaunch failed: ") + cudaGetErrorString(err));
      return -1;
    }
  } else {
    if (!h->context->enqueueV3(h->stream)) {
      set_error("enqueueV3 failed");
      return -1;
    }
  }

  cudaError_t err = cudaMemcpyAsync(
      h->output.h_ptr, h->output.d_ptr, h->output.nbytes, cudaMemcpyDeviceToHost, h->stream);
  if (err != cudaSuccess) {
    set_error(std::string("D2H cudaMemcpyAsync failed: ") + cudaGetErrorString(err));
    return -1;
  }
  err = cudaStreamSynchronize(h->stream);
  if (err != cudaSuccess) {
    set_error(std::string("cudaStreamSynchronize failed: ") + cudaGetErrorString(err));
    return -1;
  }
  std::memcpy(output, h->output.h_ptr, h->output.nbytes);
  return 0;
}

}  // extern "C"
