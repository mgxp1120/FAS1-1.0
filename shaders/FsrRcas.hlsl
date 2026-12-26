// ARS1 - Official AMD FSR 1 RCAS pass (cs_5_0, FP32 / no FP16)
// Uses unmodified ffx_a.h and ffx_fsr1.h headers directly.

#define A_GPU 1
#define A_HLSL 1
#include "ffx_a.h"

#define FSR_RCAS_F 1
#include "ffx_fsr1.h"

cbuffer RcasCB : register(b0) {
    uint4 const0;
    uint4 outputSize; // xy = width, height
};

Texture2D<float4> InputTexture : register(t0);
RWTexture2D<float4> OutputTexture : register(u0);

AF4 FsrRcasLoadF(ASU2 p) {
    ASU2 maxCoord = ASU2(outputSize.xy) - ASU2(1, 1);
    ASU2 clamped = clamp(p, ASU2(0, 0), maxCoord);
    return InputTexture.Load(int3(clamped, 0));
}

void FsrRcasInputF(inout AF1 r, inout AF1 g, inout AF1 b) {
    // Input is already gamma/sRGB-encoded [0, 1] from capture/EASU/bilinear.
}

void CurrFilter(AU2 pos) {
    if (pos.x >= outputSize.x || pos.y >= outputSize.y) {
        return;
    }
    AF1 r, g, b;
    FsrRcasF(r, g, b, pos, const0);
    OutputTexture[pos] = float4(r, g, b, 1.0f);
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
