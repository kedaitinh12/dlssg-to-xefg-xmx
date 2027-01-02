// SPDX-License-Identifier: GPL-3.0-or-later
// What this mod's own passes behind Frayxel's search have in common (Frayxel.cpp). None of it is Frayxel's.
cbuffer Settings : register(b0)
{
    uint2 size;
    uint fresh; // FrayxelStill: there is nothing of the pair before
    uint found; // FrayxelStill: the vectors are V Motion's
    float4 weights[31]; // as in midpoint.hlsl. [30].yz: how far the frame is from the older and from the newer picture, .w: 1 for scRGB, 2 for PQ
};
Texture2D<float4> Older : register(t0);
Texture2D<float4> Newer : register(t1);
Texture2D<float4> Vectors : register(t3); // one for 4 x 4 pixels. xy: from the older picture to the newer one, zw: the other way
SamplerState Linear : register(s0);
static const float kCut = 16384.0; // Frayxel::kCut

// Light of a half float picture isn't between 0 and 1
float3 Seen(float3 color) { return weights[30].w == 1.0 ? color / (0.75 + abs(color)) : color; }
float Most(float3 a, float3 b) { const float3 d = abs(a - b); return max(d.r, max(d.g, d.b)); }
bool Inside(float2 p) { return all(p >= 0.0) && all(p <= float2(size) - 1.0); }
float3 At(Texture2D<float4> picture, float2 p) { return picture.SampleLevel(Linear, (p + 0.5) / size, 0).rgb; }
float4 VectorAt(float2 p) { return Vectors.SampleLevel(Linear, (p + 0.5) / (4.0 * ((size + 3) / 4)), 0); }
