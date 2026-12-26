// ARS1 - Bilinear upscale pass for Performance mode (bilinear + RCAS)
// Compute shader cs_5_0 writing into the shared intermediate UAV before RCAS.

cbuffer BilinearCB : register(b0) {
    float2 invOutputSize;
    uint2 outputSize;
};

Texture2D<float4> InputTexture : register(t0);
RWTexture2D<float4> OutputTexture : register(u0);
SamplerState samLinearClamp : register(s0);

[numthreads(8, 8, 1)]
void CSMain(uint3 dispatchThreadId : SV_DispatchThreadID) {
    if (dispatchThreadId.x >= outputSize.x || dispatchThreadId.y >= outputSize.y) {
        return;
    }

    float2 uv = (float2(dispatchThreadId.xy) + 0.5f) * invOutputSize;
    float3 rgb = InputTexture.SampleLevel(samLinearClamp, uv, 0.0f).rgb;
    OutputTexture[dispatchThreadId.xy] = float4(rgb, 1.0f);
}
