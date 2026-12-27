#include "ShaderLibrary.h"
#include "Common.h"

#include "EmbeddedPresentHlsl.h"
#include "EmbeddedFsrEasuHlsl.h"
#include "EmbeddedFsrRcasHlsl.h"
#include "EmbeddedBilinearHlsl.h"
#include "EmbeddedFfxAH.h"
#include "EmbeddedFfxFsr1H.h"
#include "EmbeddedSmaaHlsl.h"

#include <cstring>
#include <string>

namespace ars1 {

namespace {

// Resolves embedded #include directives ("ffx_a.h", "ffx_fsr1.h", "SMAA.hlsl")
// without requiring external files next to ARS1.exe.
class EmbeddedInclude final : public ID3DInclude {
public:
    STDMETHOD(Open)(
        D3D_INCLUDE_TYPE /*IncludeType*/,
        LPCSTR pFileName,
        LPCVOID /*pParentData*/,
        LPCVOID* ppData,
        UINT* pBytes) override {
        if (!pFileName || !ppData || !pBytes) {
            return E_INVALIDARG;
        }

        const char* baseName = pFileName;
        for (const char* p = pFileName; *p != '\0'; ++p) {
            if (*p == '/' || *p == '\\') {
                baseName = p + 1;
            }
        }

        if (::_stricmp(baseName, "ffx_a.h") == 0) {
            *ppData = embedded::FFX_A_H_DATA;
            *pBytes = static_cast<UINT>(embedded::FFX_A_H_SIZE);
            return S_OK;
        }
        if (::_stricmp(baseName, "ffx_fsr1.h") == 0) {
            *ppData = embedded::FFX_FSR1_H_DATA;
            *pBytes = static_cast<UINT>(embedded::FFX_FSR1_H_SIZE);
            return S_OK;
        }
        if (::_stricmp(baseName, "SMAA.hlsl") == 0) {
            *ppData = embedded::SMAA_HLSL_DATA;
            *pBytes = static_cast<UINT>(embedded::SMAA_HLSL_SIZE);
            return S_OK;
        }

        LogError(std::string("EmbeddedInclude: unknown include requested: ") + pFileName);
        return E_FAIL;
    }

    STDMETHOD(Close)(LPCVOID /*pData*/) override {
        return S_OK;
    }
};

} // namespace

ShaderBlobView ShaderLibrary::GetPresentHlsl() {
    return { embedded::PRESENT_HLSL_DATA, embedded::PRESENT_HLSL_SIZE, "Present.hlsl" };
}

ShaderBlobView ShaderLibrary::GetFsrEasuHlsl() {
    return { embedded::FSR_EASU_HLSL_DATA, embedded::FSR_EASU_HLSL_SIZE, "FsrEasu.hlsl" };
}

ShaderBlobView ShaderLibrary::GetFsrRcasHlsl() {
    return { embedded::FSR_RCAS_HLSL_DATA, embedded::FSR_RCAS_HLSL_SIZE, "FsrRcas.hlsl" };
}

ShaderBlobView ShaderLibrary::GetBilinearHlsl() {
    return { embedded::BILINEAR_HLSL_DATA, embedded::BILINEAR_HLSL_SIZE, "Bilinear.hlsl" };
}

ShaderBlobView ShaderLibrary::GetFfxAHeader() {
    return { embedded::FFX_A_H_DATA, embedded::FFX_A_H_SIZE, "ffx_a.h" };
}

ShaderBlobView ShaderLibrary::GetFfxFsr1Header() {
    return { embedded::FFX_FSR1_H_DATA, embedded::FFX_FSR1_H_SIZE, "ffx_fsr1.h" };
}

ShaderBlobView ShaderLibrary::GetSmaaHlsl() {
    return { embedded::SMAA_HLSL_DATA, embedded::SMAA_HLSL_SIZE, "SMAA.hlsl" };
}

bool ShaderLibrary::CompileShader(
    const ShaderBlobView& source,
    const char* entryPoint,
    const char* profile,
    const D3D_SHADER_MACRO* defines,
    winrt::com_ptr<ID3DBlob>& outBytecode) {
    outBytecode = nullptr;

    if (!source.data || source.size == 0) {
        LogError(std::string("Embedded shader source is empty: ") + source.sourceName);
        return false;
    }

    UINT flags = D3DCOMPILE_OPTIMIZATION_LEVEL3 | D3DCOMPILE_ENABLE_STRICTNESS;
#if defined(_DEBUG)
    flags = D3DCOMPILE_DEBUG | D3DCOMPILE_SKIP_OPTIMIZATION | D3DCOMPILE_ENABLE_STRICTNESS;
#endif

    EmbeddedInclude includeHandler;
    winrt::com_ptr<ID3DBlob> errorBlob;
    const HRESULT hr = ::D3DCompile(
        source.data,
        source.size,
        source.sourceName,
        defines,
        &includeHandler,
        entryPoint,
        profile,
        flags,
        0,
        outBytecode.put(),
        errorBlob.put());

    if (errorBlob && errorBlob->GetBufferSize() > 0) {
        std::string msg(
            static_cast<const char*>(errorBlob->GetBufferPointer()),
            errorBlob->GetBufferSize());
        if (FAILED(hr)) {
            LogError(std::string("Shader compile error [") + source.sourceName + " : " +
                     entryPoint + " (" + profile + ")]:\n" + msg);
        } else {
            LogInfo(std::string("Shader compile warning [") + source.sourceName + " : " +
                    entryPoint + " (" + profile + ")]:\n" + msg);
        }
    }

    if (FAILED(hr) || !outBytecode) {
        LogError(std::string("D3DCompile failed for ") + source.sourceName + ":" +
                 entryPoint + " (" + FormatHResult(hr) + ")");
        return false;
    }
    return true;
}

bool ShaderLibrary::RunSelfTest() {
    LogInfo("Running shader selftest (Stage 2)...");

    bool ok = true;

    auto checkBlob = [&](const ShaderBlobView& b) {
        if (!b.data || b.size == 0) {
            LogError(std::string("Embedded blob missing or empty: ") + b.sourceName);
            ok = false;
        } else {
            LogInfo(std::string("OK embedded ") + b.sourceName + " (" +
                    std::to_string(b.size) + " bytes)");
        }
    };

    checkBlob(GetPresentHlsl());
    checkBlob(GetFsrEasuHlsl());
    checkBlob(GetFsrRcasHlsl());
    checkBlob(GetBilinearHlsl());
    checkBlob(GetFfxAHeader());
    checkBlob(GetFfxFsr1Header());
    checkBlob(GetSmaaHlsl());

    auto checkCompile = [&](const ShaderBlobView& src, const char* entry, const char* profile) {
        winrt::com_ptr<ID3DBlob> blob;
        if (CompileShader(src, entry, profile, nullptr, blob)) {
            LogInfo(std::string("OK ") + src.sourceName + ":" + entry + " (" + profile + ", " +
                    std::to_string(blob->GetBufferSize()) + " bytes bytecode)");
        } else {
            ok = false;
        }
    };

    checkCompile(GetPresentHlsl(), "VSMain", "vs_5_0");
    checkCompile(GetPresentHlsl(), "PSMain", "ps_5_0");
    checkCompile(GetPresentHlsl(), "PSMainRcas", "ps_5_0");
    checkCompile(GetFsrEasuHlsl(), "CSMain", "cs_5_0");
    checkCompile(GetFsrRcasHlsl(), "CSMain", "cs_5_0");
    checkCompile(GetBilinearHlsl(), "CSMain", "cs_5_0");

    if (ok) {
        LogInfo("Selftest PASSED.");
    } else {
        LogError("Selftest FAILED.");
    }
    return ok;
}

} // namespace ars1
