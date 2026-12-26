#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#ifdef ARS1_HAS_ONNXRUNTIME
#include <onnxruntime_cxx_api.h>
#endif

namespace ars1 {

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
        int deviceId = 0);

    void Shutdown();

    bool IsInitialized() const noexcept;
    const char* GetProviderName() const noexcept;

    // Input and output are NCHW RGB float32 in the model's 0..255 range.
    // RLFN is spatial x4; no temporal state is retained between calls.
    bool Run(
        const float* input,
        uint32_t width,
        uint32_t height,
        std::vector<float>& output,
        std::string& error);

private:
#ifdef ARS1_HAS_ONNXRUNTIME
    Ort::Env m_env;
    std::unique_ptr<Ort::Session> m_session;
    std::string m_inputName;
    std::string m_outputName;
#endif
    RlfnExecutionProvider m_provider = RlfnExecutionProvider::Cpu;
};

} // namespace ars1
