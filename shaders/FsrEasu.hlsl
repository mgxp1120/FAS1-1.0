// ARS1 - Official AMD FSR 1 EASU pass (cs_5_0, FP32 / no FP16)
// Uses unmodified ffx_a.h and ffx_fsr1.h headers directly.

#define A_GPU 1
#define A_HLSL 1
#include "ffx_a.h"

#define FSR_EASU_F 1
#include "ffx_fsr1.h"

cbuffer EasuCB : register(b0) {
    uint4 const0;
    uint4 const1;
    uint4 const2;
    uint4 const3;
    uint4 outputSize; // xy = width, height
};

Texture2D<float4> InputTexture : register(t0);
RWTexture2D<float4> OutputTexture : register(u0);
SamplerState samLinearClamp : register(s0);

AF4 FsrEasuRF(AF2 p) { return InputTexture.GatherRed(samLinearClamp, p, int2(0, 0)); }
AF4 FsrEasuGF(AF2 p) { return InputTexture.GatherGreen(samLinearClamp, p, int2(0, 0)); }
AF4 FsrEasuBF(AF2 p) { return InputTexture.GatherBlue(samLinearClamp, p, int2(0, 0)); }

void CurrFilter(AU2 pos) {
    if (pos.x >= outputSize.x || pos.y >= outputSize.y) {
        return;
    }
    AF3 c;
    FsrEasuF(c, pos, const0, const1, const2, const3);
    OutputTexture[pos] = float4(c, 1.0f);
}

[numthreads(64, 1, 1)]
void CSMain(uint3 LocalThreadId : SV_GroupThreadID, uint3 WorkGroupId : SV_GroupID) {
    // Official AMD 16x16 tile swizzle (each thread processes 4 pixels).
    AU2 gxy = ARmp8x8(LocalThreadId.x) + AU2(WorkGroupId.x << 4u, WorkGroupId.y << 4u);
    CurrFilter(gxy);
    gxy.x += 8u;
    CurrFilter(gxy);
    gxy.y += 8u;
    CurrFilter(gxy);
    gxy.x -= 8u;
    CurrFilter(gxy);
}
