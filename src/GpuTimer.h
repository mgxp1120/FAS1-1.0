#pragma once

#include "Common.h"
#include <d3d11.h>
#include <winrt/base.h>
#include <array>
#include <cstdint>

namespace ars1 {

// Non-blocking D3D11 GPU timestamp timer using a ring buffer of disjoint/timestamp queries.
// Measures SMAA, EASU (or Bilinear in Performance mode), and RCAS passes in milliseconds
// without stalling the GPU pipeline.
class GpuTimer {
public:
    enum class Pass : uint32_t {
        Smaa = 0,
        Easu = 1,
        Rcas = 2,
        Count = 3
    };

    GpuTimer() = default;
    ~GpuTimer();

    GpuTimer(const GpuTimer&) = delete;
    GpuTimer& operator=(const GpuTimer&) = delete;

    bool Initialize(ID3D11Device* device);
    void Shutdown();

    void BeginFrame(ID3D11DeviceContext* context);
    void BeginPass(ID3D11DeviceContext* context, Pass pass);
    void EndPass(ID3D11DeviceContext* context, Pass pass);
    void EndFrame(ID3D11DeviceContext* context, FrameTimings& outTimings);

private:
    static constexpr uint32_t kFrameSlots = 3;
    static constexpr uint32_t kPassCount = static_cast<uint32_t>(Pass::Count);

    struct QuerySlot {
        winrt::com_ptr<ID3D11Query> disjoint;
        std::array<winrt::com_ptr<ID3D11Query>, kPassCount> start;
        std::array<winrt::com_ptr<ID3D11Query>, kPassCount> end;
        std::array<bool, kPassCount> passRecorded{};
        bool active = false;
    };

    void TryResolveSlot(ID3D11DeviceContext* context, uint32_t slotIndex, FrameTimings& outTimings);

    std::array<QuerySlot, kFrameSlots> m_slots{};
    uint32_t m_writeSlot = 0;
    uint64_t m_framesSubmitted = 0;
    bool m_initialized = false;

    std::array<double, kPassCount> m_lastMs{};
};

} // namespace ars1
