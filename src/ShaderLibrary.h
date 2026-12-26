#pragma once

#include <d3d11.h>
#include <d3dcompiler.h>
#include <winrt/base.h>
#include <cstddef>

namespace ars1 {

struct ShaderBlobView {
    const void* data = nullptr;
    std::size_t size = 0;
    const char* sourceName = "";
};

class ShaderLibrary {
public:
    static ShaderBlobView GetPresentHlsl();
    static ShaderBlobView GetFsrEasuHlsl();
    static ShaderBlobView GetFsrRcasHlsl();
    static ShaderBlobView GetBilinearHlsl();
    static ShaderBlobView GetFfxAHeader();
    static ShaderBlobView GetFfxFsr1Header();
    static ShaderBlobView GetSmaaHlsl();

    static bool CompileShader(
        const ShaderBlobView& source,
        const char* entryPoint,
        const char* profile,
        const D3D_SHADER_MACRO* defines,
        winrt::com_ptr<ID3DBlob>& outBytecode);

    // Compiles all embedded shaders for --selftest (verifies zero HLSL errors).
    static bool RunSelfTest();
};

} // namespace ars1
