#include "GpuTimer.h"

namespace ars1 {

GpuTimer::~GpuTimer() {
    Shutdown();
}

bool GpuTimer::Initialize(ID3D11Device* device) {
    Shutdown();
    if (!device) {
        return false;
    }

    D3D11_QUERY_DESC disjointDesc{};
    disjointDesc.Query = D3D11_QUERY_TIMESTAMP_DISJOINT;

    D3D11_QUERY_DESC tsDesc{};
    tsDesc.Query = D3D11_QUERY_TIMESTAMP;

    for (auto& slot : m_slots) {
        HRESULT hr = device->CreateQuery(&disjointDesc, slot.disjoint.put());
        if (FAILED(hr)) {
            LogError("GpuTimer: CreateQuery(DISJOINT) failed: " + FormatHResult(hr));
            Shutdown();
            return false;
        }
        for (uint32_t p = 0; p < kPassCount; ++p) {
            hr = device->CreateQuery(&tsDesc, slot.start[p].put());
            if (FAILED(hr)) {
                LogError("GpuTimer: CreateQuery(TIMESTAMP start) failed: " + FormatHResult(hr));
                Shutdown();
                return false;
            }
            hr = device->CreateQuery(&tsDesc, slot.end[p].put());
            if (FAILED(hr)) {
                LogError("GpuTimer: CreateQuery(TIMESTAMP end) failed: " + FormatHResult(hr));
                Shutdown();
                return false;
            }
            slot.passRecorded[p] = false;
        }
        slot.active = false;
    }

    m_writeSlot = 0;
    m_framesSubmitted = 0;
    m_lastMs = {};
    m_initialized = true;
    return true;
}

void GpuTimer::Shutdown() {
    for (auto& slot : m_slots) {
        slot.disjoint = nullptr;
        for (uint32_t p = 0; p < kPassCount; ++p) {
            slot.start[p] = nullptr;
            slot.end[p] = nullptr;
            slot.passRecorded[p] = false;
        }
        slot.active = false;
    }
    m_writeSlot = 0;
    m_framesSubmitted = 0;
    m_lastMs = {};
    m_initialized = false;
}

void GpuTimer::BeginFrame(ID3D11DeviceContext* context) {
    if (!m_initialized || !context) {
        return;
    }
    auto& slot = m_slots[m_writeSlot];
    slot.passRecorded.fill(false);
    slot.active = true;
    context->Begin(slot.disjoint.get());
}

void GpuTimer::BeginPass(ID3D11DeviceContext* context, Pass pass) {
    if (!m_initialized || !context) {
        return;
    }
    const uint32_t idx = static_cast<uint32_t>(pass);
    if (idx >= kPassCount) {
        return;
    }
    auto& slot = m_slots[m_writeSlot];
    if (!slot.active) {
        return;
    }
    context->End(slot.start[idx].get());
}

void GpuTimer::EndPass(ID3D11DeviceContext* context, Pass pass) {
    if (!m_initialized || !context) {
        return;
    }
    const uint32_t idx = static_cast<uint32_t>(pass);
    if (idx >= kPassCount) {
        return;
    }
    auto& slot = m_slots[m_writeSlot];
    if (!slot.active) {
        return;
    }
    context->End(slot.end[idx].get());
    slot.passRecorded[idx] = true;
}

void GpuTimer::TryResolveSlot(ID3D11DeviceContext* context, uint32_t slotIndex, FrameTimings& outTimings) {
    auto& slot = m_slots[slotIndex];
    if (!slot.active) {
        return;
    }

    D3D11_QUERY_DATA_TIMESTAMP_DISJOINT disjointData{};
    const HRESULT hrDisjoint = context->GetData(
        slot.disjoint.get(),
        &disjointData,
        sizeof(disjointData),
        D3D11_ASYNC_GETDATA_DONOTFLUSH);

    if (hrDisjoint != S_OK) {
        // Not ready yet; keep last known timings without stalling.
        return;
    }

    if (!disjointData.Disjoint && disjointData.Frequency > 0) {
        const double invFreqMs = 1000.0 / static_cast<double>(disjointData.Frequency);
        for (uint32_t p = 0; p < kPassCount; ++p) {
            if (!slot.passRecorded[p]) {
                m_lastMs[p] = 0.0;
                continue;
            }
            UINT64 tStart = 0;
            UINT64 tEnd = 0;
            const HRESULT hrS = context->GetData(
                slot.start[p].get(), &tStart, sizeof(tStart), D3D11_ASYNC_GETDATA_DONOTFLUSH);
            const HRESULT hrE = context->GetData(
                slot.end[p].get(), &tEnd, sizeof(tEnd), D3D11_ASYNC_GETDATA_DONOTFLUSH);
            if (hrS == S_OK && hrE == S_OK && tEnd >= tStart) {
                const double ms = static_cast<double>(tEnd - tStart) * invFreqMs;
                // Mild EMA smoothing to make overlay numbers readable.
                m_lastMs[p] = (m_lastMs[p] <= 0.0) ? ms : (m_lastMs[p] * 0.8 + ms * 0.2);
            }
        }
    }

    slot.active = false;
    outTimings.smaaMs = m_lastMs[static_cast<uint32_t>(Pass::Smaa)];
    outTimings.easuMs = m_lastMs[static_cast<uint32_t>(Pass::Easu)];
    outTimings.rcasMs = m_lastMs[static_cast<uint32_t>(Pass::Rcas)];
    outTimings.totalGpuMs = outTimings.smaaMs + outTimings.easuMs + outTimings.rcasMs;
}

void GpuTimer::EndFrame(ID3D11DeviceContext* context, FrameTimings& outTimings) {
    if (!m_initialized || !context) {
        return;
    }

    auto& slot = m_slots[m_writeSlot];
    if (slot.active) {
        context->End(slot.disjoint.get());
    }

    ++m_framesSubmitted;
    m_writeSlot = (m_writeSlot + 1u) % kFrameSlots;

    // Resolve oldest slot once the ring buffer is full (non-blocking).
    if (m_framesSubmitted >= kFrameSlots) {
        TryResolveSlot(context, m_writeSlot, outTimings);
    } else {
        outTimings.smaaMs = m_lastMs[static_cast<uint32_t>(Pass::Smaa)];
        outTimings.easuMs = m_lastMs[static_cast<uint32_t>(Pass::Easu)];
        outTimings.rcasMs = m_lastMs[static_cast<uint32_t>(Pass::Rcas)];
        outTimings.totalGpuMs = outTimings.smaaMs + outTimings.easuMs + outTimings.rcasMs;
    }
}

} // namespace ars1
