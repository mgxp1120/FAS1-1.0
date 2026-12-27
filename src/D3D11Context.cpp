#include "D3D11Context.h"
#include "Common.h"

#include <windows.graphics.directx.direct3d11.interop.h>
#include <algorithm>

namespace ars1 {

D3D11Context::~D3D11Context() {
    Shutdown();
}

void D3D11Context::Shutdown() {
    m_backBufferRtv = nullptr;
    m_swapChain = nullptr;
    m_dxgiAdapter3 = nullptr;
    m_frameLatencyWaitableObject = nullptr;
    m_swapChainFlags = 0;
    m_linearClampSampler = nullptr;
    m_winrtDevice = nullptr;
    m_dxgiFactory = nullptr;
    if (m_context) {
        m_context->ClearState();
        m_context->Flush();
    }
    m_context = nullptr;
    m_device = nullptr;
    m_swapWidth = 0;
    m_swapHeight = 0;
    m_tearingSupported = false;
}

bool D3D11Context::InitializeDeviceOnly() {
    Shutdown();

    UINT createFlags = D3D11_CREATE_DEVICE_BGRA_SUPPORT;
#if defined(_DEBUG)
    // Optional debug layer only if installed on machine; fallback silently if missing.
    UINT debugFlags = createFlags | D3D11_CREATE_DEVICE_DEBUG;
#endif

    const D3D_FEATURE_LEVEL levels[] = {
        D3D_FEATURE_LEVEL_11_1,
        D3D_FEATURE_LEVEL_11_0,
    };

    HRESULT hr = E_FAIL;
#if defined(_DEBUG)
    hr = ::D3D11CreateDevice(
        nullptr,
        D3D_DRIVER_TYPE_HARDWARE,
        nullptr,
        debugFlags,
        levels,
        static_cast<UINT>(std::size(levels)),
        D3D11_SDK_VERSION,
        m_device.put(),
        &m_featureLevel,
        m_context.put());
    if (FAILED(hr)) {
        m_device = nullptr;
        m_context = nullptr;
    }
#endif

    if (FAILED(hr)) {
        hr = ::D3D11CreateDevice(
            nullptr,
            D3D_DRIVER_TYPE_HARDWARE,
            nullptr,
            createFlags,
            levels,
            static_cast<UINT>(std::size(levels)),
            D3D11_SDK_VERSION,
            m_device.put(),
            &m_featureLevel,
            m_context.put());
    }

    if (FAILED(hr)) {
        LogError("D3D11CreateDevice failed: " + FormatHResult(hr));
        return false;
    }

    winrt::com_ptr<IDXGIDevice1> dxgiDevice1;
    if (SUCCEEDED(m_device->QueryInterface(IID_PPV_ARGS(dxgiDevice1.put())))) {
        // Keep GPU queue bounded to 1 frame for minimal latency.
        dxgiDevice1->SetMaximumFrameLatency(1);

        winrt::com_ptr<IDXGIAdapter> adapter;
        if (SUCCEEDED(dxgiDevice1->GetAdapter(adapter.put()))) {
            winrt::com_ptr<IDXGIAdapter3> adapter3;
            if (SUCCEEDED(adapter->QueryInterface(IID_PPV_ARGS(adapter3.put())))) {
                m_dxgiAdapter3.copy_from(adapter3.get());
            }
            DXGI_ADAPTER_DESC desc{};
            if (SUCCEEDED(adapter->GetDesc(&desc))) {
                LogInfo("GPU: " + ToUtf8(desc.Description));
            }
            adapter->GetParent(IID_PPV_ARGS(m_dxgiFactory.put()));
        }
    }

    if (m_dxgiFactory) {
        winrt::com_ptr<IDXGIFactory5> factory5;
        if (SUCCEEDED(m_dxgiFactory->QueryInterface(IID_PPV_ARGS(factory5.put())))) {
            BOOL allowTearing = FALSE;
            if (SUCCEEDED(factory5->CheckFeatureSupport(
                    DXGI_FEATURE_PRESENT_ALLOW_TEARING,
                    &allowTearing,
                    sizeof(allowTearing)))) {
                m_tearingSupported = (allowTearing == TRUE);
            }
        }
    }

    if (!CreateCommonStates()) {
        return false;
    }

    return CreateWinRTDevice();
}

bool D3D11Context::Initialize(HWND outputHwnd, uint32_t width, uint32_t height) {
    if (!InitializeDeviceOnly()) {
        return false;
    }
    return CreateSwapChain(outputHwnd, width, height);
}

bool D3D11Context::CreateCommonStates() {
    D3D11_SAMPLER_DESC sampDesc{};
    sampDesc.Filter = D3D11_FILTER_MIN_MAG_LINEAR_MIP_POINT;
    sampDesc.AddressU = D3D11_TEXTURE_ADDRESS_CLAMP;
    sampDesc.AddressV = D3D11_TEXTURE_ADDRESS_CLAMP;
    sampDesc.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
    sampDesc.ComparisonFunc = D3D11_COMPARISON_NEVER;
    sampDesc.MinLOD = 0.0f;
    sampDesc.MaxLOD = D3D11_FLOAT32_MAX;

    const HRESULT hr = m_device->CreateSamplerState(&sampDesc, m_linearClampSampler.put());
    if (FAILED(hr)) {
        LogError("CreateSamplerState(linear clamp) failed: " + FormatHResult(hr));
        return false;
    }
    return true;
}

bool D3D11Context::CreateWinRTDevice() {
    winrt::com_ptr<IDXGIDevice> dxgiDevice;
    HRESULT hr = m_device->QueryInterface(IID_PPV_ARGS(dxgiDevice.put()));
    if (FAILED(hr)) {
        LogError("QueryInterface(IDXGIDevice) failed: " + FormatHResult(hr));
        return false;
    }

    winrt::com_ptr<::IInspectable> inspectable;
    hr = ::CreateDirect3D11DeviceFromDXGIDevice(dxgiDevice.get(), inspectable.put());
    if (FAILED(hr)) {
        LogError("CreateDirect3D11DeviceFromDXGIDevice failed: " + FormatHResult(hr));
        return false;
    }

    m_winrtDevice = inspectable.as<winrt::Windows::Graphics::DirectX::Direct3D11::IDirect3DDevice>();
    return static_cast<bool>(m_winrtDevice);
}

bool D3D11Context::CreateSwapChain(HWND outputHwnd, uint32_t width, uint32_t height) {
    if (!outputHwnd || !m_dxgiFactory) {
        LogError("CreateSwapChain called with invalid window or DXGI factory.");
        return false;
    }

    m_backBufferRtv = nullptr;
    m_swapChain = nullptr;

    m_swapWidth = std::max(width, 1u);
    m_swapHeight = std::max(height, 1u);

    DXGI_SWAP_CHAIN_DESC1 desc{};
    desc.Width = m_swapWidth;
    desc.Height = m_swapHeight;
    desc.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
    desc.Stereo = FALSE;
    desc.SampleDesc.Count = 1;
    desc.SampleDesc.Quality = 0;
    desc.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    desc.BufferCount = 2; // Minimal flip-model chain for low latency
    desc.Scaling = DXGI_SCALING_STRETCH;
    desc.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
    desc.AlphaMode = DXGI_ALPHA_MODE_IGNORE;
    // Flip-model waitable swap chain: cap queued frames at one and let the
    // render loop wait for a slot instead of building latency under load.
    m_swapChainFlags = DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT |
        (m_tearingSupported ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0u);
    desc.Flags = m_swapChainFlags;

    HRESULT hr = m_dxgiFactory->CreateSwapChainForHwnd(
        m_device.get(), outputHwnd, &desc, nullptr, nullptr, m_swapChain.put());
    if (FAILED(hr)) {
        // Older WDDM / driver combinations may reject the waitable-object flag.
        // Retry with the original flip-model path rather than failing startup.
        m_swapChainFlags &= ~DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT;
        desc.Flags = m_swapChainFlags;
        hr = m_dxgiFactory->CreateSwapChainForHwnd(
            m_device.get(), outputHwnd, &desc, nullptr, nullptr, m_swapChain.put());
        if (SUCCEEDED(hr)) {
            LogInfo("DXGI frame-latency waitable object unavailable; using standard flip-model pacing.");
        }
    }
    if (FAILED(hr)) {
        LogError("CreateSwapChainForHwnd failed: " + FormatHResult(hr));
        return false;
    }

    // Prefer a single queued frame. The returned handle is owned by DXGI and
    // remains valid until the swap chain is destroyed.
    winrt::com_ptr<IDXGISwapChain2> swapChain2;
    if (SUCCEEDED(m_swapChain->QueryInterface(IID_PPV_ARGS(swapChain2.put()))) &&
        (m_swapChainFlags & DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT) != 0u) {
        const HRESULT latencyHr = swapChain2->SetMaximumFrameLatency(1);
        if (SUCCEEDED(latencyHr)) {
            m_frameLatencyWaitableObject = swapChain2->GetFrameLatencyWaitableObject();
        }
        if (!m_frameLatencyWaitableObject) {
            LogInfo("DXGI frame-latency handle unavailable; standard VSync remains enabled.");
        }
    }

    // Disable Alt+Enter exclusive fullscreen hijacking.
    m_dxgiFactory->MakeWindowAssociation(outputHwnd, DXGI_MWA_NO_ALT_ENTER | DXGI_MWA_NO_WINDOW_CHANGES);

    return CreateBackBufferRtv();
}

bool D3D11Context::ResizeSwapChain(uint32_t width, uint32_t height) {
    if (!m_swapChain) {
        return false;
    }
    const uint32_t newW = std::max(width, 1u);
    const uint32_t newH = std::max(height, 1u);
    if (newW == m_swapWidth && newH == m_swapHeight) {
        return true;
    }

    m_backBufferRtv = nullptr;
    m_context->ClearState();
    m_context->Flush();

    const HRESULT hr = m_swapChain->ResizeBuffers(2, newW, newH, DXGI_FORMAT_B8G8R8A8_UNORM, m_swapChainFlags);
    if (FAILED(hr)) {
        LogError("ResizeBuffers failed: " + FormatHResult(hr));
        return false;
    }

    m_swapWidth = newW;
    m_swapHeight = newH;
    return CreateBackBufferRtv();
}

bool D3D11Context::CreateBackBufferRtv() {
    winrt::com_ptr<ID3D11Texture2D> backBuffer;
    HRESULT hr = m_swapChain->GetBuffer(0, IID_PPV_ARGS(backBuffer.put()));
    if (FAILED(hr)) {
        LogError("SwapChain::GetBuffer failed: " + FormatHResult(hr));
        return false;
    }

    hr = m_device->CreateRenderTargetView(backBuffer.get(), nullptr, m_backBufferRtv.put());
    if (FAILED(hr)) {
        LogError("CreateRenderTargetView(backBuffer) failed: " + FormatHResult(hr));
        return false;
    }
    return true;
}

HRESULT D3D11Context::Present(bool useVSync) {
    if (!m_swapChain) {
        return E_FAIL;
    }
    const UINT syncInterval = useVSync ? 1u : 0u;
    const UINT flags = (!useVSync && m_tearingSupported) ? DXGI_PRESENT_ALLOW_TEARING : 0u;
    return m_swapChain->Present(syncInterval, flags);
}

} // namespace ars1
