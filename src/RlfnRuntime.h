#pragma once

#include <cstdint>
#include <cstddef>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <memory>
#include <string>
#include <vector>
#include <winrt/base.h>
#include <d3d11.h>
#include <d3d11_4.h>
#include <d3d12.h>
#include <windows.h>

#ifdef ARS1_HAS_ONNXRUNTIME
#include <onnxruntime_cxx_api.h>
#include <DirectML.h>
#endif

namespace ars1 {

// Quality-preserving CPU image conversions shared by the RLFN pipeline and selftests.
bool ConvertRlfnRgba8ToNchwFloat(
    const uint8_t* rgba, uint32_t width, uint32_t height, uint32_t rowPitch,
    std::vector<float>& output, std::string& error);
bool ConvertRlfnNchwToRgba8(
    const std::vector<float>& input, std::size_t pixelCount,
    std::vector<uint8_t>& output, std::string& error);

enum class RlfnExecutionProvider {
    Cpu,
    DirectML,
};

// Owns one serialized ONNX Runtime session. A session is deliberately not
// exposed to multiple concurrent Run callers because DirectML requires it.
class RlfnRuntime {
public:
    RlfnRuntime();
    ~RlfnRuntime();

    RlfnRuntime(const RlfnRuntime&) = delete;
    RlfnRuntime& operator=(const RlfnRuntime&) = delete;

    bool Initialize(
        const std::wstring& modelPath,
        RlfnExecutionProvider provider,
        ID3D11Device* d3d11Device = nullptr);

    void Shutdown();

    bool IsInitialized() const noexcept;
    const char* GetProviderName() const noexcept;
    uint32_t GetScale() const noexcept { return m_scale; }

    // Host tensors are NCHW RGB float32 in the ONNX adapter's 0..255 contract.
    // The exported graph normalizes to the official network's 0..1 range and
    // rescales output to 0..255. Spatial scale and ranges come from ONNX metadata.
    bool Run(
        const float* input,
        uint32_t width,
        uint32_t height,
        std::vector<float>& output,
        std::string& error);

    // Diagnostic DML path using caller-owned D3D12 tensor buffers.
    bool RunD3D12Buffers(
        const std::vector<float>& inputNchw,
        uint32_t width,
        uint32_t height,
        std::vector<float>& outputNchw,
        std::string& error);

#ifdef ARS1_HAS_ONNXRUNTIME
    ID3D12Device* GetD3D12Device() const noexcept { return m_d3d12Device.get(); }
    ID3D12CommandQueue* GetD3D12Queue() const noexcept { return m_d3d12Queue.get(); }
#endif

    // Runs inference directly on caller-owned D3D12 tensor buffers. The caller
    // must synchronize access and provide COMMON-state UAV-capable buffers
    // created on GetD3D12Device(); DML uses the runtime's shared compute queue.
    bool RunD3D12Resources(
        ID3D12Resource* inputResource,
        ID3D12Resource* outputResource,
        uint32_t width,
        uint32_t height,
        std::string& error);

    // Configures the shared D3D11-texture / D3D12-tensor bridge. The shared
    // textures and fence must stay alive until the worker has drained.
    bool ConfigureGpuInterop(
        ID3D11Texture2D* inputTexture,
        ID3D11Texture2D* outputTexture,
        ID3D11Fence* sharedFence,
        uint32_t width,
        uint32_t height,
        std::string& error);
    bool RunGpuInterop(
        uint32_t width,
        uint32_t height,
        uint64_t producerFenceValue,
        uint64_t completionFenceValue,
        std::string& error);
    bool IsGpuInteropConfigured() const noexcept;

private:
#ifdef ARS1_HAS_ONNXRUNTIME
    Ort::Env m_env;
    std::unique_ptr<Ort::Session> m_session;
    std::string m_inputName;
    std::string m_outputName;
    winrt::com_ptr<ID3D12Device> m_d3d12Device;
    winrt::com_ptr<ID3D12CommandQueue> m_d3d12Queue;
    winrt::com_ptr<IDMLDevice> m_dmlDevice;
    HMODULE m_dmlModule = nullptr;
    const void* m_dmlApi = nullptr;
    void* m_gpuInputDmlAllocation = nullptr;
    void* m_gpuOutputDmlAllocation = nullptr;
    void ReleaseGpuDmlAllocations() noexcept;

    // Reusable GPU-resident conversion bridge. D3D11 owns the shared RGBA8
    // textures/fence; D3D12 owns planar NCHW buffers and runs DirectML.
    winrt::com_ptr<ID3D12Resource> m_gpuSharedInputTexture;
    winrt::com_ptr<ID3D12Resource> m_gpuSharedOutputTexture;
    winrt::com_ptr<ID3D12Resource> m_gpuInputTensor;
    winrt::com_ptr<ID3D12Resource> m_gpuOutputTensor;
    winrt::com_ptr<ID3D12Fence> m_gpuSharedFence;
    winrt::com_ptr<ID3D12RootSignature> m_gpuRootSignature;
    winrt::com_ptr<ID3D12PipelineState> m_gpuRgbaToTensorPso;
    winrt::com_ptr<ID3D12PipelineState> m_gpuTensorToRgbaPso;
    winrt::com_ptr<ID3D12DescriptorHeap> m_gpuDescriptorHeap;
    UINT m_gpuDescriptorIncrement = 0;
    uint32_t m_gpuInteropWidth = 0;
    uint32_t m_gpuInteropHeight = 0;
    bool m_gpuInteropConfigured = false;
#endif
    RlfnExecutionProvider m_provider = RlfnExecutionProvider::Cpu;
    uint32_t m_scale = 4;
};


class RlfnWorker {
public:
    RlfnWorker() = default;
    ~RlfnWorker();

    RlfnWorker(const RlfnWorker&) = delete;
    RlfnWorker& operator=(const RlfnWorker&) = delete;

    bool Start(RlfnRuntime* runtime);
    void Stop();

    bool CanAcceptInput() const;
    bool HasOutput() const;
    bool Submit(
        const std::vector<float>& input,
        uint32_t width,
        uint32_t height,
        std::chrono::steady_clock::time_point capturedAt = std::chrono::steady_clock::now());
    // Transfers ownership of a prepared frame to avoid another full tensor copy.
    bool Submit(
        std::vector<float>&& input,
        uint32_t width,
        uint32_t height,
        std::chrono::steady_clock::time_point capturedAt = std::chrono::steady_clock::now());
    // GPU submissions reference the runtime's configured shared textures;
    // only dimensions, timestamp and fence value cross the worker boundary.
    bool SubmitGpu(
        uint32_t width,
        uint32_t height,
        uint64_t producerFenceValue,
        std::chrono::steady_clock::time_point capturedAt = std::chrono::steady_clock::now());

    // Returns true only when a new inference result (or error) is ready.
    // The original capture timestamp is returned so stale inference results
    // cannot be mistaken for live frames after a long model execution.
    // Optionally returns the consumed input allocation for reuse by the caller.
    bool TryTakeCompleted(
        std::vector<uint8_t>& outputRgba,
        uint32_t& inputWidth,
        uint32_t& inputHeight,
        std::string& error,
        double& workerMs,
        double& inferenceMs,
        double& outputConvertMs,
        std::chrono::steady_clock::time_point& capturedAt,
        std::vector<float>* recycledInputBuffer = nullptr);
    bool TryTakeCompletedGpu(
        uint32_t& inputWidth,
        uint32_t& inputHeight,
        std::string& error,
        double& workerMs,
        double& inferenceMs,
        std::chrono::steady_clock::time_point& capturedAt,
        uint64_t& completionFenceValue);

private:
    void ThreadMain();

    RlfnRuntime* m_runtime = nullptr;
    mutable std::mutex m_mutex;
    std::condition_variable m_cv;
    std::thread m_thread;
    bool m_stop = false;
    bool m_hasInput = false;
    bool m_busy = false;
    bool m_hasOutput = false;
    bool m_inputIsGpu = false;
    bool m_completedIsGpu = false;
    uint64_t m_inputFenceValue = 0;
    uint64_t m_completedFenceValue = 0;
    uint32_t m_inputWidth = 0;
    uint32_t m_inputHeight = 0;
    std::chrono::steady_clock::time_point m_inputCapturedAt{};
    std::chrono::steady_clock::time_point m_completedCapturedAt{};
    std::vector<float> m_input;
    // ONNX produces NCHW float32. The worker converts it to interleaved RGBA8
    // before publishing so the render thread never performs a full-frame CPU loop.
    std::vector<float> m_completedOutput;
    std::vector<uint8_t> m_completedRgba;
    std::string m_completedError;
    double m_completedMs = 0.0;
    double m_completedInferenceMs = 0.0;
    double m_completedOutputConvertMs = 0.0;
};

} // namespace ars1
