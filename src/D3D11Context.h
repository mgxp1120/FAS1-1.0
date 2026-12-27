#pragma once

#include <unknwn.h>
#include <d3d11.h>
#include <dxgi1_5.h>
#include <winrt/base.h>
#include <winrt/Windows.Graphics.DirectX.Direct3D11.h>
#include <cstdint>

namespace ars1 {

class D3D11Context {
public:
    D3D11Context() = default;
    ~D3D11Context();

    D3D11Context(const D3D11Context&) = delete;
    D3D11Context& operator=(const D3D11Context&) = delete;

    // Initializes D3D11 device without a swap chain (used by --selftest and headless checks).
    bool InitializeDeviceOnly();

    // Initializes D3D11 device + flip-model swap chain for the given output window.
    bool Initialize(HWND outputHwnd, uint32_t width, uint32_t height);

    bool CreateSwapChain(HWND outputHwnd, uint32_t width, uint32_t height);
    bool ResizeSwapChain(uint32_t width, uint32_t height);
    void Shutdown();

    HRESULT Present(bool useVSync);
    HANDLE GetFrameLatencyWaitableObject() const { return m_frameLatencyWaitableObject; }
    IDXGIAdapter3* GetAdapter3() const { return m_dxgiAdapter3.get(); }

    ID3D11Device* GetDevice() const { return m_device.get(); }
    ID3D11DeviceContext* GetContext() const { return m_context.get(); }
    IDXGISwapChain1* GetSwapChain() const { return m_swapChain.get(); }
    ID3D11RenderTargetView* GetBackBufferRtv() const { return m_backBufferRtv.get(); }
    ID3D11SamplerState* GetLinearClampSampler() const { return m_linearClampSampler.get(); }
    winrt::Windows::Graphics::DirectX::Direct3D11::IDirect3DDevice GetWinRTDevice() const {
        return m_winrtDevice;
    }

    uint32_t GetSwapChainWidth() const { return m_swapWidth; }
    uint32_t GetSwapChainHeight() const { return m_swapHeight; }
    bool IsTearingSupported() const { return m_tearingSupported; }
    D3D_FEATURE_LEVEL GetFeatureLevel() const { return m_featureLevel; }

private:
    bool CreateBackBufferRtv();
    bool CreateCommonStates();
    bool CreateWinRTDevice();

    winrt::com_ptr<ID3D11Device> m_device;
    winrt::com_ptr<ID3D11DeviceContext> m_context;
    winrt::com_ptr<IDXGIFactory2> m_dxgiFactory;
    winrt::com_ptr<IDXGIAdapter3> m_dxgiAdapter3;
    winrt::com_ptr<IDXGISwapChain1> m_swapChain;
    HANDLE m_frameLatencyWaitableObject = nullptr; // Owned by DXGI; do not CloseHandle.
    UINT m_swapChainFlags = 0;
    winrt::com_ptr<ID3D11RenderTargetView> m_backBufferRtv;
    winrt::com_ptr<ID3D11SamplerState> m_linearClampSampler;
    winrt::Windows::Graphics::DirectX::Direct3D11::IDirect3DDevice m_winrtDevice{ nullptr };

    D3D_FEATURE_LEVEL m_featureLevel = D3D_FEATURE_LEVEL_11_0;
    uint32_t m_swapWidth = 0;
    uint32_t m_swapHeight = 0;
    bool m_tearingSupported = false;
};

} // namespace ars1
