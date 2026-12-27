// ARS1 - Fullscreen present shader with optional fused FSR1 RCAS.
// Fusing RCAS into presentation removes a full-resolution compute write/read.
#define A_GPU 1
#define A_HLSL 1
#include "ffx_a.h"
#define FSR_RCAS_F 1
#include "ffx_fsr1.h"

Texture2D<float4> gInput : register(t0);
SamplerState gLinearClamp : register(s0);

cbuffer RcasCB : register(b0) {
    uint4 rcasConstants;
    uint4 outputSize;   // xy = local viewport width/height
    uint4 viewportInfo; // xy = viewport origin in the backbuffer
};

struct VSOut {
    float4 position : SV_POSITION;
    float2 uv       : TEXCOORD0;
};

VSOut VSMain(uint vertexId : SV_VertexID) {
    VSOut o;
    float2 texcoord = float2((vertexId << 1) & 2, vertexId & 2);
    o.uv = texcoord;
    o.position = float4(texcoord * float2(2.0f, -2.0f) + float2(-1.0f, 1.0f), 0.0f, 1.0f);
    return o;
}

float4 PSMain(VSOut i) : SV_TARGET {
    float3 rgb = gInput.SampleLevel(gLinearClamp, i.uv, 0.0f).rgb;
    return float4(rgb, 1.0f);
}

AF4 FsrRcasLoadF(ASU2 p) {
    ASU2 maxCoord = ASU2(outputSize.xy) - ASU2(1, 1);
    ASU2 clamped = clamp(p, ASU2(0, 0), maxCoord);
    return gInput.Load(int3(clamped, 0));
}

void FsrRcasInputF(inout AF1 r, inout AF1 g, inout AF1 b) {
    // Same gamma-encoded input contract as the existing compute RCAS shader.
}

float4 PSMainRcas(VSOut i) : SV_TARGET {
    // SV_POSITION is relative to the backbuffer; RCAS coordinates are local
    // to the destination viewport, including letterbox/pillarbox layouts.
    AU2 pixel = AU2(i.position.xy - float2(viewportInfo.xy));
    AF1 r, g, b;
    FsrRcasF(r, g, b, pixel, rcasConstants);
    return float4(r, g, b, 1.0f);
}
