// ARS1 - Fullscreen present shader (vs_5_0 / ps_5_0)
// Renders a fullscreen triangle without vertex buffers and forces opaque alpha
// because Windows.Graphics.Capture BGRA surfaces can carry arbitrary alpha values.

Texture2D<float4> gInput : register(t0);
SamplerState gLinearClamp : register(s0);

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
