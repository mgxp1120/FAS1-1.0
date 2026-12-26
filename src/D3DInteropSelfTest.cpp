#include "D3DInteropSelfTest.h"
#include "Common.h"

#include <winrt/base.h>
#include <cstddef>
#include <cstdint>
#include <d3d11_4.h>
#include <d3d12.h>
#include <dxgi1_2.h>

namespace ars1 {

bool RunD3DInteropSelfTest() {
    constexpr D3D_FEATURE_LEVEL featureLevels[] = { D3D_FEATURE_LEVEL_11_0 };

    winrt::com_ptr<ID3D11Device> device11;
    winrt::com_ptr<ID3D11DeviceContext> context11;
    D3D_FEATURE_LEVEL selectedLevel{};
    HRESULT hr = ::D3D11CreateDevice(
        nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr,
        D3D11_CREATE_DEVICE_BGRA_SUPPORT, featureLevels, 1u,
        D3D11_SDK_VERSION, device11.put(), &selectedLevel, context11.put());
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

    // GitHub-hosted Windows runners can expose a software/virtual adapter
    // that creates D3D11 devices but does not implement reliable cross-API
    // shared-texture contents. Do not misreport that infrastructure limit as
    // a product failure; real hardware still runs the complete pixel test.
    winrt::com_ptr<IDXGIAdapter1> adapter1;
    hr = adapter->QueryInterface(IID_PPV_ARGS(adapter1.put()));
    if (SUCCEEDED(hr) && adapter1) {
        DXGI_ADAPTER_DESC1 adapterDesc{};
        hr = adapter1->GetDesc1(&adapterDesc);
        if (SUCCEEDED(hr)) {
            const std::string adapterName = ToUtf8(adapterDesc.Description);
            LogInfo(
                "D3D11/D3D12 interop adapter: " + adapterName +
                " (vendor=" + std::to_string(adapterDesc.VendorId) +
                ", device=" + std::to_string(adapterDesc.DeviceId) +
                ", flags=" + std::to_string(adapterDesc.Flags) + ").");
            const bool softwareAdapter =
                (adapterDesc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0;
            const bool basicRenderDriver =
                adapterName.find("Microsoft Basic Render Driver") != std::string::npos;
            if (softwareAdapter || basicRenderDriver) {
                LogInfo("D3D11/D3D12 interop selftest SKIP: software render adapter; shared-texture pixel validation requires a physical GPU.");
                return true;
            }
        }
    }

    winrt::com_ptr<ID3D12Device> device12;
    hr = ::D3D12CreateDevice(
        adapter.get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(device12.put()));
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
    // The resource crossing the API boundary is read-only from D3D12.
    // Keep it to an SRV binding; render into a separate D3D11-only texture
    // and copy into this NT-shared texture before signaling the fence.
    textureDesc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    textureDesc.MiscFlags = D3D11_RESOURCE_MISC_SHARED_NTHANDLE;

    winrt::com_ptr<ID3D11Texture2D> texture11;
    hr = device11->CreateTexture2D(&textureDesc, nullptr, texture11.put());
    if (FAILED(hr)) {
        LogError("D3D11/D3D12 interop selftest failed to create a shared D3D11 texture: " +
                 FormatHResult(hr));
        return false;
    }

    D3D11_TEXTURE2D_DESC producerDesc = textureDesc;
    producerDesc.BindFlags = D3D11_BIND_RENDER_TARGET;
    producerDesc.MiscFlags = 0;
    winrt::com_ptr<ID3D11Texture2D> producerTexture11;
    hr = device11->CreateTexture2D(&producerDesc, nullptr, producerTexture11.put());
    if (FAILED(hr)) {
        LogError("D3D11/D3D12 interop selftest failed to create the D3D11 producer texture: " +
                 FormatHResult(hr));
        return false;
    }

    winrt::com_ptr<ID3D11RenderTargetView> rtv11;
    hr = device11->CreateRenderTargetView(producerTexture11.get(), nullptr, rtv11.put());
    if (FAILED(hr)) {
        LogError("D3D11/D3D12 interop selftest failed to create the D3D11 producer RTV: " +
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

    // Render into a regular D3D11 texture, then copy into the minimal
    // SRV-only shared texture before handing it to D3D12.
    constexpr FLOAT clearColor[4] = { 0.25f, 0.50f, 0.75f, 1.0f };
    context11->ClearRenderTargetView(rtv11.get(), clearColor);
    context11->CopyResource(texture11.get(), producerTexture11.get());
    hr = context11_4->Signal(fence11.get(), 1);
    if (FAILED(hr)) {
        LogError("D3D11/D3D12 interop selftest failed to signal from D3D11: " +
                 FormatHResult(hr));
        return false;
    }
    context11->Flush();

    // D3D12 waits for the D3D11 clear, then copies the shared texture to readback.
    hr = queue12->Wait(fence12.get(), 1);
    if (FAILED(hr)) {
        LogError("D3D11/D3D12 interop selftest failed to wait from D3D12: " +
                 FormatHResult(hr));
        return false;
    }

    const D3D12_RESOURCE_DESC sharedDesc = texture12->GetDesc();
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprint{};
    UINT numRows = 0;
    UINT64 rowSizeBytes = 0;
    UINT64 totalBytes = 0;
    device12->GetCopyableFootprints(
        &sharedDesc, 0, 1, 0, &footprint, &numRows, &rowSizeBytes, &totalBytes);
    if (totalBytes == 0 || footprint.Footprint.RowPitch == 0) {
        LogError("D3D11/D3D12 interop selftest received an invalid copy footprint.");
        return false;
    }

    D3D12_HEAP_PROPERTIES readbackHeap{};
    readbackHeap.Type = D3D12_HEAP_TYPE_READBACK;
    readbackHeap.CreationNodeMask = 1;
    readbackHeap.VisibleNodeMask = 1;

    D3D12_RESOURCE_DESC readbackDesc{};
    readbackDesc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    readbackDesc.Width = totalBytes;
    readbackDesc.Height = 1;
    readbackDesc.DepthOrArraySize = 1;
    readbackDesc.MipLevels = 1;
    readbackDesc.Format = DXGI_FORMAT_UNKNOWN;
    readbackDesc.SampleDesc.Count = 1;
    readbackDesc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;

    winrt::com_ptr<ID3D12Resource> readback12;
    hr = device12->CreateCommittedResource(
        &readbackHeap,
        D3D12_HEAP_FLAG_NONE,
        &readbackDesc,
        D3D12_RESOURCE_STATE_COPY_DEST,
        nullptr,
        IID_PPV_ARGS(readback12.put()));
    if (FAILED(hr)) {
        LogError("D3D11/D3D12 interop selftest failed to create a readback buffer: " +
                 FormatHResult(hr));
        return false;
    }

    winrt::com_ptr<ID3D12CommandAllocator> allocator12;
    hr = device12->CreateCommandAllocator(
        D3D12_COMMAND_LIST_TYPE_COMPUTE, IID_PPV_ARGS(allocator12.put()));
    if (FAILED(hr)) {
        LogError("D3D11/D3D12 interop selftest failed to create a command allocator: " +
                 FormatHResult(hr));
        return false;
    }

    winrt::com_ptr<ID3D12GraphicsCommandList> list12;
    hr = device12->CreateCommandList(
        0,
        D3D12_COMMAND_LIST_TYPE_COMPUTE,
        allocator12.get(),
        nullptr,
        IID_PPV_ARGS(list12.put()));
    if (FAILED(hr)) {
        LogError("D3D11/D3D12 interop selftest failed to create a command list: " +
                 FormatHResult(hr));
        return false;
    }

    D3D12_RESOURCE_BARRIER toCopy{};
    toCopy.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    toCopy.Transition.pResource = texture12.get();
    toCopy.Transition.StateBefore = D3D12_RESOURCE_STATE_COMMON;
    toCopy.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
    toCopy.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    list12->ResourceBarrier(1, &toCopy);

    D3D12_TEXTURE_COPY_LOCATION sourceLocation{};
    sourceLocation.pResource = texture12.get();
    sourceLocation.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    sourceLocation.SubresourceIndex = 0;

    D3D12_TEXTURE_COPY_LOCATION destinationLocation{};
    destinationLocation.pResource = readback12.get();
    destinationLocation.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    destinationLocation.PlacedFootprint = footprint;
    list12->CopyTextureRegion(
        &destinationLocation, 0, 0, 0, &sourceLocation, nullptr);

    D3D12_RESOURCE_BARRIER toCommon{};
    toCommon.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    toCommon.Transition.pResource = texture12.get();
    toCommon.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
    toCommon.Transition.StateAfter = D3D12_RESOURCE_STATE_COMMON;
    toCommon.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    list12->ResourceBarrier(1, &toCommon);

    hr = list12->Close();
    if (FAILED(hr)) {
        LogError("D3D11/D3D12 interop selftest failed to close the copy list: " +
                 FormatHResult(hr));
        return false;
    }
    ID3D12CommandList* commandLists[] = { list12.get() };
    queue12->ExecuteCommandLists(1, commandLists);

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

    void* mapped = nullptr;
    D3D12_RANGE readRange{ 0, static_cast<SIZE_T>(totalBytes) };
    hr = readback12->Map(0, &readRange, &mapped);
    if (FAILED(hr) || !mapped) {
        LogError("D3D11/D3D12 interop selftest failed to map the readback buffer: " +
                 FormatHResult(hr));
        return false;
    }

    const auto* bytes = static_cast<const uint8_t*>(mapped);
    const std::size_t pixelOffset =
        static_cast<std::size_t>(footprint.Offset) +
        static_cast<std::size_t>(textureDesc.Height / 2) * footprint.Footprint.RowPitch +
        static_cast<std::size_t>(textureDesc.Width / 2) * 4u;
    const bool pixelMatches =
        bytes[pixelOffset + 0] >= 63 && bytes[pixelOffset + 0] <= 65 &&
        bytes[pixelOffset + 1] >= 127 && bytes[pixelOffset + 1] <= 129 &&
        bytes[pixelOffset + 2] >= 190 && bytes[pixelOffset + 2] <= 192 &&
        bytes[pixelOffset + 3] == 255;
    D3D12_RANGE noWrites{ 0, 0 };
    readback12->Unmap(0, &noWrites);

    if (!pixelMatches) {
        LogError(
            "D3D11/D3D12 interop selftest copied unexpected texture pixel data "
            "(RGBA=" +
            std::to_string(bytes[pixelOffset + 0]) + "," +
            std::to_string(bytes[pixelOffset + 1]) + "," +
            std::to_string(bytes[pixelOffset + 2]) + "," +
            std::to_string(bytes[pixelOffset + 3]) + ").");
        return false;
    }

    LogInfo("D3D11/D3D12 shared texture content and fence handoff selftest PASS.");
    return true;
}

} // namespace ars1
