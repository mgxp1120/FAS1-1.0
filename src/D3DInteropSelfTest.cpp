#include "D3DInteropSelfTest.h"
#include "Common.h"

#include <winrt/base.h>
#include <cstddef>
#include <cstdint>
#include <d3d11_4.h>
#include <d3d12.h>
#include <d3dcompiler.h>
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

    D3D11_FEATURE_DATA_D3D11_OPTIONS d3d11Options{};
    hr = device11->CheckFeatureSupport(
        D3D11_FEATURE_D3D11_OPTIONS, &d3d11Options, sizeof(d3d11Options));
    if (FAILED(hr) || !d3d11Options.ExtendedResourceSharing) {
        LogInfo("D3D11/D3D12 interop selftest SKIP: adapter does not advertise ExtendedResourceSharing for shared UAV textures.");
        return true;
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
    // D3D11 produces the shared texture, then D3D12 compute writes it as
    // a UAV after the producer fence. D3D11 consumes it after the completion fence.
    textureDesc.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
    textureDesc.MiscFlags =
        D3D11_RESOURCE_MISC_SHARED | D3D11_RESOURCE_MISC_SHARED_NTHANDLE;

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

    winrt::com_ptr<ID3D12CommandAllocator> allocator12;
    hr = device12->CreateCommandAllocator(
        D3D12_COMMAND_LIST_TYPE_COMPUTE, IID_PPV_ARGS(allocator12.put()));
    if (FAILED(hr)) {
        LogError("D3D11/D3D12 interop selftest failed to create a D3D12 command allocator: " +
                 FormatHResult(hr));
        return false;
    }

    winrt::com_ptr<ID3D12GraphicsCommandList> list12;
    hr = device12->CreateCommandList(
        0, D3D12_COMMAND_LIST_TYPE_COMPUTE, allocator12.get(), nullptr,
        IID_PPV_ARGS(list12.put()));
    if (FAILED(hr) || !list12) {
        LogError("D3D11/D3D12 interop selftest failed to create a D3D12 compute command list: " +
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

    // Exercise the actual GPU-resident handoff: D3D12 compute writes the
    // D3D11-created shared texture as a UAV, then D3D11 waits on the shared
    // fence and reads the result without an intermediate CPU copy.
    static constexpr char computeShader[] = R"(
        RWTexture2D<float4> OutputTexture : register(u0);
        [numthreads(8, 8, 1)]
        void CSMain(uint3 tid : SV_DispatchThreadID) {
            if (tid.x < 16 && tid.y < 16) {
                OutputTexture[tid.xy] = float4(0.125, 0.375, 0.625, 1.0);
            }
        })";

    winrt::com_ptr<ID3DBlob> shaderBlob;
    winrt::com_ptr<ID3DBlob> shaderErrors;
    hr = ::D3DCompile(
        computeShader, sizeof(computeShader) - 1,
        "D3DInteropSelfTest.hlsl", nullptr, nullptr,
        "CSMain", "cs_5_1",
        D3DCOMPILE_ENABLE_STRICTNESS | D3DCOMPILE_OPTIMIZATION_LEVEL3,
        0, shaderBlob.put(), shaderErrors.put());
    if (FAILED(hr) || !shaderBlob) {
        const std::string detail = shaderErrors && shaderErrors->GetBufferSize()
            ? std::string(static_cast<const char*>(shaderErrors->GetBufferPointer()),
                          shaderErrors->GetBufferSize())
            : FormatHResult(hr);
        LogError("D3D11/D3D12 interop selftest could not compile its compute shader: " + detail);
        return false;
    }

    D3D12_DESCRIPTOR_RANGE uavRange{};
    uavRange.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
    uavRange.NumDescriptors = 1;
    uavRange.BaseShaderRegister = 0;
    uavRange.RegisterSpace = 0;
    uavRange.OffsetInDescriptorsFromTableStart = D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND;

    D3D12_ROOT_PARAMETER rootParameter{};
    rootParameter.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    rootParameter.DescriptorTable.NumDescriptorRanges = 1;
    rootParameter.DescriptorTable.pDescriptorRanges = &uavRange;
    rootParameter.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    D3D12_ROOT_SIGNATURE_DESC rootDesc{};
    rootDesc.NumParameters = 1;
    rootDesc.pParameters = &rootParameter;
    rootDesc.Flags = D3D12_ROOT_SIGNATURE_FLAG_NONE;

    winrt::com_ptr<ID3DBlob> rootBlob;
    winrt::com_ptr<ID3DBlob> rootErrors;
    hr = ::D3D12SerializeRootSignature(
        &rootDesc, D3D_ROOT_SIGNATURE_VERSION_1,
        rootBlob.put(), rootErrors.put());
    if (FAILED(hr) || !rootBlob) {
        LogError("D3D11/D3D12 interop selftest could not serialize its compute root signature: " +
                 FormatHResult(hr));
        return false;
    }

    winrt::com_ptr<ID3D12RootSignature> rootSignature;
    hr = device12->CreateRootSignature(
        0, rootBlob->GetBufferPointer(), rootBlob->GetBufferSize(),
        IID_PPV_ARGS(rootSignature.put()));
    if (FAILED(hr)) {
        LogError("D3D11/D3D12 interop selftest could not create its compute root signature: " +
                 FormatHResult(hr));
        return false;
    }

    D3D12_COMPUTE_PIPELINE_STATE_DESC pipelineDesc{};
    pipelineDesc.pRootSignature = rootSignature.get();
    pipelineDesc.CS.pShaderBytecode = shaderBlob->GetBufferPointer();
    pipelineDesc.CS.BytecodeLength = shaderBlob->GetBufferSize();
    winrt::com_ptr<ID3D12PipelineState> pipelineState;
    hr = device12->CreateComputePipelineState(
        &pipelineDesc, IID_PPV_ARGS(pipelineState.put()));
    if (FAILED(hr)) {
        LogError("D3D11/D3D12 interop selftest could not create its compute pipeline: " +
                 FormatHResult(hr));
        return false;
    }

    D3D12_DESCRIPTOR_HEAP_DESC heapDesc{};
    heapDesc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    heapDesc.NumDescriptors = 1;
    heapDesc.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    winrt::com_ptr<ID3D12DescriptorHeap> descriptorHeap;
    hr = device12->CreateDescriptorHeap(
        &heapDesc, IID_PPV_ARGS(descriptorHeap.put()));
    if (FAILED(hr)) {
        LogError("D3D11/D3D12 interop selftest could not create its UAV descriptor heap: " +
                 FormatHResult(hr));
        return false;
    }

    D3D12_UNORDERED_ACCESS_VIEW_DESC uavDesc{};
    uavDesc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    uavDesc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
    device12->CreateUnorderedAccessView(
        texture12.get(), nullptr, &uavDesc,
        descriptorHeap->GetCPUDescriptorHandleForHeapStart());

    D3D12_RESOURCE_BARRIER toUav{};
    toUav.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    toUav.Transition.pResource = texture12.get();
    toUav.Transition.StateBefore = D3D12_RESOURCE_STATE_COMMON;
    toUav.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    toUav.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    list12->ResourceBarrier(1, &toUav);
    ID3D12DescriptorHeap* heaps[] = { descriptorHeap.get() };
    list12->SetDescriptorHeaps(1, heaps);
    list12->SetComputeRootSignature(rootSignature.get());
    list12->SetPipelineState(pipelineState.get());
    list12->SetComputeRootDescriptorTable(
        0, descriptorHeap->GetGPUDescriptorHandleForHeapStart());
    list12->Dispatch(2, 2, 1);

    D3D12_RESOURCE_BARRIER uavBarrier{};
    uavBarrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    uavBarrier.UAV.pResource = texture12.get();
    list12->ResourceBarrier(1, &uavBarrier);

    D3D12_RESOURCE_BARRIER toCommon{};
    toCommon.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    toCommon.Transition.pResource = texture12.get();
    toCommon.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    toCommon.Transition.StateAfter = D3D12_RESOURCE_STATE_COMMON;
    toCommon.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    list12->ResourceBarrier(1, &toCommon);

    hr = list12->Close();
    if (FAILED(hr)) {
        LogError("D3D11/D3D12 interop selftest failed to close the compute list: " +
                 FormatHResult(hr));
        return false;
    }
    ID3D12CommandList* commandLists[] = { list12.get() };
    queue12->ExecuteCommandLists(1, commandLists);

    hr = queue12->Signal(fence12.get(), 2);
    if (FAILED(hr)) {
        LogError("D3D11/D3D12 interop selftest failed to signal compute completion: " +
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
        LogError("D3D11/D3D12 interop selftest failed to register compute completion: " +
                 FormatHResult(hr));
        return false;
    }
    hr = context11_4->Wait(fence11.get(), 2);
    if (FAILED(hr)) {
        ::CloseHandle(completionEvent);
        LogError("D3D11/D3D12 interop selftest failed to wait for D3D12 compute: " +
                 FormatHResult(hr));
        return false;
    }
    context11->Flush();

    const DWORD waitResult = ::WaitForSingleObject(completionEvent, 10000);
    ::CloseHandle(completionEvent);
    if (waitResult != WAIT_OBJECT_0 || fence11->GetCompletedValue() < 2) {
        LogError("D3D11/D3D12 interop selftest timed out waiting for shared compute completion.");
        return false;
    }

    D3D11_TEXTURE2D_DESC stagingDesc = textureDesc;
    stagingDesc.Usage = D3D11_USAGE_STAGING;
    stagingDesc.BindFlags = 0;
    stagingDesc.MiscFlags = 0;
    stagingDesc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    winrt::com_ptr<ID3D11Texture2D> stagingTexture;
    hr = device11->CreateTexture2D(&stagingDesc, nullptr, stagingTexture.put());
    if (FAILED(hr)) {
        LogError("D3D11/D3D12 interop selftest could not create a verification staging texture: " +
                 FormatHResult(hr));
        return false;
    }
    context11->CopyResource(stagingTexture.get(), texture11.get());

    D3D11_MAPPED_SUBRESOURCE mapped{};
    hr = context11->Map(stagingTexture.get(), 0, D3D11_MAP_READ, 0, &mapped);
    if (FAILED(hr) || !mapped.pData) {
        LogError("D3D11/D3D12 interop selftest could not map the compute result: " +
                 FormatHResult(hr));
        return false;
    }
    const auto* bytes = static_cast<const uint8_t*>(mapped.pData);
    const std::size_t pixelOffset =
        static_cast<std::size_t>(textureDesc.Height / 2) * mapped.RowPitch +
        static_cast<std::size_t>(textureDesc.Width / 2) * 4u;
    const uint8_t actualR = bytes[pixelOffset + 0];
    const uint8_t actualG = bytes[pixelOffset + 1];
    const uint8_t actualB = bytes[pixelOffset + 2];
    const uint8_t actualA = bytes[pixelOffset + 3];
    context11->Unmap(stagingTexture.get(), 0);

    const bool pixelMatches =
        actualR >= 31 && actualR <= 33 &&
        actualG >= 95 && actualG <= 97 &&
        actualB >= 158 && actualB <= 160 &&
        actualA == 255;
    if (!pixelMatches) {
        LogError(
            "D3D11/D3D12 interop compute shader wrote unexpected pixel data (RGBA=" +
            std::to_string(actualR) + "," + std::to_string(actualG) + "," +
            std::to_string(actualB) + "," + std::to_string(actualA) + ").");
        return false;
    }

    LogInfo("D3D11/D3D12 shared-texture compute write and bidirectional fence handoff selftest PASS.");
    return true;
}

} // namespace ars1
