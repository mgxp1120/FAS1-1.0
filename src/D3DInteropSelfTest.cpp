#include "D3DInteropSelfTest.h"
#include "Common.h"
#include <winrt/base.h>

#include <d3d11_4.h>
#include <d3d12.h>
#include <dxgi1_2.h>

namespace ars1 {

bool RunD3DInteropSelfTest() {
    constexpr D3D_FEATURE_LEVEL featureLevels[] = {
        D3D_FEATURE_LEVEL_11_0
    };

    winrt::com_ptr<ID3D11Device> device11;
    winrt::com_ptr<ID3D11DeviceContext> context11;
    D3D_FEATURE_LEVEL selectedLevel{};
    HRESULT hr = ::D3D11CreateDevice(
        nullptr,
        D3D_DRIVER_TYPE_HARDWARE,
        nullptr,
        D3D11_CREATE_DEVICE_BGRA_SUPPORT,
        featureLevels,
        1u,
        D3D11_SDK_VERSION,
        device11.put(),
        &selectedLevel,
        context11.put());

    if (FAILED(hr)) {
        LogInfo("D3D11/D3D12 interop selftest SKIP: no hardware D3D11 device.");
        return true;
    }

    winrt::com_ptr<IDXGIDevice> dxgiDevice;
    hr = device11->QueryInterface(IID_PPV_ARGS(dxgiDevice.put()));
    if (FAILED(hr)) {
        LogInfo("D3D11/D3D12 interop selftest SKIP: DXGI device interface unavailable.");
        return true;
    }

    winrt::com_ptr<IDXGIAdapter> adapter;
    hr = dxgiDevice->GetAdapter(adapter.put());
    if (FAILED(hr)) {
        LogInfo("D3D11/D3D12 interop selftest SKIP: could not identify the D3D11 adapter.");
        return true;
    }

    winrt::com_ptr<ID3D12Device> device12;
    hr = ::D3D12CreateDevice(
        adapter.get(),
        D3D_FEATURE_LEVEL_11_0,
        IID_PPV_ARGS(device12.put()));
    if (FAILED(hr)) {
        LogInfo("D3D11/D3D12 interop selftest SKIP: matching adapter has no D3D12 device.");
        return true;
    }

    D3D11_TEXTURE2D_DESC textureDesc{};
    textureDesc.Width = 16;
    textureDesc.Height = 16;
    textureDesc.MipLevels = 1;
    textureDesc.ArraySize = 1;
    textureDesc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    textureDesc.SampleDesc.Count = 1;
    textureDesc.Usage = D3D11_USAGE_DEFAULT;
    textureDesc.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
    textureDesc.MiscFlags =
        D3D11_RESOURCE_MISC_SHARED_NTHANDLE |
        D3D11_RESOURCE_MISC_SHARED_KEYEDMUTEX;

    winrt::com_ptr<ID3D11Texture2D> texture11;
    hr = device11->CreateTexture2D(&textureDesc, nullptr, texture11.put());
    if (FAILED(hr)) {
        LogError("D3D11/D3D12 interop selftest failed to create a shared D3D11 texture: " +
                 FormatHResult(hr));
        return false;
    }

    winrt::com_ptr<IDXGIResource1> dxgiResource;
    hr = texture11->QueryInterface(IID_PPV_ARGS(dxgiResource.put()));
    if (FAILED(hr)) {
        LogError("D3D11/D3D12 interop selftest failed to query IDXGIResource1: " +
                 FormatHResult(hr));
        return false;
    }

    HANDLE textureHandle = nullptr;
    hr = dxgiResource->CreateSharedHandle(
        nullptr,
        DXGI_SHARED_RESOURCE_READ | DXGI_SHARED_RESOURCE_WRITE,
        nullptr,
        &textureHandle);
    if (FAILED(hr) || !textureHandle) {
        LogError("D3D11/D3D12 interop selftest failed to create a shared texture handle: " +
                 FormatHResult(hr));
        return false;
    }

    winrt::com_ptr<ID3D12Resource> texture12;
    hr = device12->OpenSharedHandle(textureHandle, IID_PPV_ARGS(texture12.put()));
    ::CloseHandle(textureHandle);
    if (FAILED(hr) || !texture12) {
        LogError("D3D11/D3D12 interop selftest failed to open the D3D11 texture in D3D12: " +
                 FormatHResult(hr));
        return false;
    }

    winrt::com_ptr<ID3D11Device5> device11_5;
    hr = device11->QueryInterface(IID_PPV_ARGS(device11_5.put()));
    if (FAILED(hr)) {
        LogInfo("D3D11/D3D12 interop selftest SKIP: ID3D11Device5 fences are unavailable.");
        return true;
    }

    winrt::com_ptr<ID3D11DeviceContext4> context11_4;
    hr = context11->QueryInterface(IID_PPV_ARGS(context11_4.put()));
    if (FAILED(hr)) {
        LogInfo("D3D11/D3D12 interop selftest SKIP: ID3D11DeviceContext4 is unavailable.");
        return true;
    }

    winrt::com_ptr<ID3D11Fence> fence11;
    hr = device11_5->CreateFence(
        0, D3D11_FENCE_FLAG_SHARED, IID_PPV_ARGS(fence11.put()));
    if (FAILED(hr)) {
        LogError("D3D11/D3D12 interop selftest failed to create a shared D3D11 fence: " +
                 FormatHResult(hr));
        return false;
    }

    HANDLE fenceHandle = nullptr;
    hr = fence11->CreateSharedHandle(nullptr, GENERIC_ALL, nullptr, &fenceHandle);
    if (FAILED(hr) || !fenceHandle) {
        LogError("D3D11/D3D12 interop selftest failed to create a shared fence handle: " +
                 FormatHResult(hr));
        return false;
    }

    winrt::com_ptr<ID3D12Fence> fence12;
    hr = device12->OpenSharedHandle(fenceHandle, IID_PPV_ARGS(fence12.put()));
    ::CloseHandle(fenceHandle);
    if (FAILED(hr) || !fence12) {
        LogError("D3D11/D3D12 interop selftest failed to open the shared fence in D3D12: " +
                 FormatHResult(hr));
        return false;
    }

    D3D12_COMMAND_QUEUE_DESC queueDesc{};
    queueDesc.Type = D3D12_COMMAND_LIST_TYPE_COMPUTE;
    winrt::com_ptr<ID3D12CommandQueue> queue12;
    hr = device12->CreateCommandQueue(&queueDesc, IID_PPV_ARGS(queue12.put()));
    if (FAILED(hr)) {
        LogError("D3D11/D3D12 interop selftest failed to create a D3D12 compute queue: " +
                 FormatHResult(hr));
        return false;
    }

    hr = context11_4->Signal(fence11.get(), 1);
    if (FAILED(hr)) {
        LogError("D3D11/D3D12 interop selftest failed to signal from D3D11: " +
                 FormatHResult(hr));
        return false;
    }
    context11->Flush();

    hr = queue12->Wait(fence12.get(), 1);
    if (FAILED(hr)) {
        LogError("D3D11/D3D12 interop selftest failed to wait from D3D12: " +
                 FormatHResult(hr));
        return false;
    }
    hr = queue12->Signal(fence12.get(), 2);
    if (FAILED(hr)) {
        LogError("D3D11/D3D12 interop selftest failed to signal from D3D12: " +
                 FormatHResult(hr));
        return false;
    }

    HANDLE completionEvent = ::CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (!completionEvent) {
        LogError("D3D11/D3D12 interop selftest could not create a fence completion event.");
        return false;
    }
    hr = fence11->SetEventOnCompletion(2, completionEvent);
    if (FAILED(hr)) {
        ::CloseHandle(completionEvent);
        LogError("D3D11/D3D12 interop selftest failed to register fence completion: " +
                 FormatHResult(hr));
        return false;
    }
    hr = context11_4->Wait(fence11.get(), 2);
    if (FAILED(hr)) {
        ::CloseHandle(completionEvent);
        LogError("D3D11/D3D12 interop selftest failed to wait from D3D11: " +
                 FormatHResult(hr));
        return false;
    }
    context11->Flush();

    const DWORD waitResult = ::WaitForSingleObject(completionEvent, 10000);
    ::CloseHandle(completionEvent);
    if (waitResult != WAIT_OBJECT_0 || fence11->GetCompletedValue() < 2) {
        LogError("D3D11/D3D12 interop selftest timed out waiting for the shared fence.");
        return false;
    }

    LogInfo("D3D11/D3D12 shared texture and fence selftest PASS.");
    return true;
}

} // namespace ars1
