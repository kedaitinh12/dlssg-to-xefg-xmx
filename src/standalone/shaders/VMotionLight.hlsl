// SPDX-License-Identifier: GPL-3.0-or-later
// The picture at half its size: how bright it is, and its color in two parts. Evenly to the eye, so that a dark scene counts as much as a light one
#include "VMotion.hlsli"
Texture2D<float4> Picture : register(t3);
RWTexture2D<unorm float4> Light : register(u1);

float3 Even(float3 c)
{
    c = all(isfinite(c)) ? max(c, 0.0) : 0.0;
    if (encoding == 2) // PQ, as scRGB has it: light, of which 1 is 80 nits
    {
        const float3 e = pow(saturate(c), 32.0 / 2523.0);
        c = 125.0 * pow(max(e - 3424.0 / 4096.0, 0.0) / (2413.0 / 128.0 - 2392.0 / 128.0 * e), 16384.0 / 2610.0);
    }
    return saturate(encoding != 0 ? sqrt(c / (1.0 + c)) : c);
}

[numthreads(8, 8, 1)]
void main(uint2 id : SV_DispatchThreadID)
{
    if (any(id >= size))
        return;
    float3 c = 0.0;
    [unroll] for (uint i = 0; i < 4; ++i)
        c += 0.25 * Even(Picture.SampleLevel(Linear, (float2(id) + 0.5 + 0.35 * kCorner[i]) / float2(size), 0).rgb);
    Light[id] = float4(dot(c, float3(0.299, 0.587, 0.114)), 0.5 + 0.5 * (c.r - c.b), 0.5 + 0.5 * c.g - 0.25 * (c.r + c.b), 1.0);
}
