#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>

namespace ars1 {

struct DynamicResolutionConfig {
    uint32_t targetFps = 60;
    uint32_t minScalePermille = 400;
    uint32_t maxScalePermille = 1000;
    uint32_t stepPermille = 50;
    uint32_t downscaleThresholdPermille = 920;
    uint32_t upscaleThresholdPermille = 980;
    uint32_t downscaleConfirmSamples = 2;
    uint32_t upscaleConfirmSamples = 5;
    uint32_t minimumActiveFps = 5;
    std::chrono::milliseconds changeCooldown{ 2500 };
};

// Uses game-capture FPS, not FAS1's presentation cadence. It deliberately
// changes one resolution step at a time and requires multiple consecutive
// samples in the same direction to avoid oscillation around the target.
class DynamicResolutionController {
public:
    bool Configure(
        const DynamicResolutionConfig& config,
        uint32_t initialScalePermille,
        std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now()) noexcept {
        if (config.targetFps < 20u || config.targetFps > 240u ||
            config.minScalePermille < 300u ||
            config.maxScalePermille > 1000u ||
            config.minScalePermille >= config.maxScalePermille ||
            config.stepPermille == 0u ||
            config.downscaleThresholdPermille < 800u ||
            config.downscaleThresholdPermille >= 1000u ||
            config.upscaleThresholdPermille <= config.downscaleThresholdPermille ||
            config.upscaleThresholdPermille > 1300u ||
            config.downscaleConfirmSamples == 0u ||
            config.upscaleConfirmSamples == 0u ||
            config.minimumActiveFps < 1u ||
            config.changeCooldown.count() < 0) {
            Disable();
            return false;
        }

        m_config = config;
        m_currentScalePermille = std::clamp(
            initialScalePermille, config.minScalePermille, config.maxScalePermille);
        m_lastChange = now - config.changeCooldown;
        m_hasChangeTime = true;
        m_belowTargetSamples = 0;
        m_aboveTargetSamples = 0;
        m_enabled = true;
        return true;
    }

    uint32_t Observe(
        double capturedFps,
        std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now()) noexcept {
        if (!m_enabled || !std::isfinite(capturedFps) ||
            capturedFps < static_cast<double>(m_config.minimumActiveFps)) {
            m_belowTargetSamples = 0;
            m_aboveTargetSamples = 0;
            return m_currentScalePermille;
        }

        const double target = static_cast<double>(m_config.targetFps);
        const double lowWatermark =
            target * static_cast<double>(m_config.downscaleThresholdPermille) / 1000.0;
        const double highWatermark =
            target * static_cast<double>(m_config.upscaleThresholdPermille) / 1000.0;

        if (capturedFps < lowWatermark) {
            ++m_belowTargetSamples;
            m_aboveTargetSamples = 0;
        } else if (capturedFps >= highWatermark) {
            ++m_aboveTargetSamples;
            m_belowTargetSamples = 0;
        } else {
            m_belowTargetSamples = 0;
            m_aboveTargetSamples = 0;
        }

        if (m_hasChangeTime && now >= m_lastChange &&
            now - m_lastChange < m_config.changeCooldown) {
            return m_currentScalePermille;
        }

        if (m_belowTargetSamples >= m_config.downscaleConfirmSamples &&
            m_currentScalePermille > m_config.minScalePermille) {
            return std::max(
                m_config.minScalePermille,
                m_currentScalePermille - std::min(
                    m_config.stepPermille,
                    m_currentScalePermille - m_config.minScalePermille));
        }

        if (m_aboveTargetSamples >= m_config.upscaleConfirmSamples &&
            m_currentScalePermille < m_config.maxScalePermille) {
            return std::min(
                m_config.maxScalePermille,
                m_currentScalePermille + std::min(
                    m_config.stepPermille,
                    m_config.maxScalePermille - m_currentScalePermille));
        }
        return m_currentScalePermille;
    }

    void Commit(
        uint32_t scalePermille,
        std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now()) noexcept {
        if (!m_enabled) return;
        m_currentScalePermille = std::clamp(
            scalePermille, m_config.minScalePermille, m_config.maxScalePermille);
        m_lastChange = now;
        m_hasChangeTime = true;
        m_belowTargetSamples = 0;
        m_aboveTargetSamples = 0;
    }

    void Disable() noexcept {
        m_enabled = false;
        m_belowTargetSamples = 0;
        m_aboveTargetSamples = 0;
    }

    bool IsEnabled() const noexcept { return m_enabled; }
    uint32_t GetCurrentScalePermille() const noexcept { return m_currentScalePermille; }
    uint32_t GetTargetFps() const noexcept { return m_config.targetFps; }
    uint32_t GetMinimumScalePermille() const noexcept { return m_config.minScalePermille; }

private:
    DynamicResolutionConfig m_config{};
    std::chrono::steady_clock::time_point m_lastChange{};
    uint32_t m_currentScalePermille = 0;
    uint32_t m_belowTargetSamples = 0;
    uint32_t m_aboveTargetSamples = 0;
    bool m_hasChangeTime = false;
    bool m_enabled = false;
};

inline bool ComputeDynamicResolutionSize(
    uint32_t outputWidth,
    uint32_t outputHeight,
    uint32_t scalePermille,
    uint32_t& width,
    uint32_t& height) noexcept {
    width = 0;
    height = 0;
    if (outputWidth < 320u || outputHeight < 200u ||
        scalePermille < 300u || scalePermille > 1000u) {
        return false;
    }

    const uint64_t scaledWidth =
        static_cast<uint64_t>(outputWidth) * scalePermille / 1000u;
    const uint64_t scaledHeight =
        static_cast<uint64_t>(outputHeight) * scalePermille / 1000u;
    if (scaledWidth > UINT32_MAX || scaledHeight > UINT32_MAX) {
        return false;
    }

    width = static_cast<uint32_t>(scaledWidth) & ~1u;
    height = static_cast<uint32_t>(scaledHeight) & ~1u;
    if (width < 320u || height < 200u) {
        width = 0;
        height = 0;
        return false;
    }
    return true;
}

} // namespace ars1
