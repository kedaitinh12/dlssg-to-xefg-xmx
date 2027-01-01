// SPDX-License-Identifier: GPL-3.0-or-later
// What all of Frayxel's passes have in common (Frayxel.cpp). Its shader itself, third_party/frayxel/midpoint.hlsl, is as its author wrote it but for
// how the two pictures are read for a frame.
#define FX_AUTO_CUT 1
#define FX_PAN_SUPPORT 5u
#ifdef FX_FLOW_ONLY
#define XEMFG_SHARP 1
#define XEMFG_REFINED (weights[1].y != 0.0) // with the motion that was ranked and smoothed
#define FX_HDR_EDGES 1                      // what stands still, and the picture's edges, in HDR too
float3 sharpColor(float2 p, bool reverse);
#endif
#include "../../../third_party/frayxel/midpoint.hlsl"
#ifdef XEMFG_SHARP
// A picture between its pixels. Halfway between two of them the card's own mean of both leaves nothing of what is finest, and with a scene that goes by
// that comes and goes from frame to frame. Catmull-Rom in five of the card's reads, kept to what the four pixels around have
float3 sharpColor(float2 p, bool reverse)
{
    const float2 whole = floor(p), f = p - whole;
    [branch] if (weights[1].x == 0.0 || all(f == 0.0))
        return colorAt(p, reverse);
    const float2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f)), w1 = 1.0 + f * f * (-2.5 + 1.5 * f), w2 = f * (0.5 + f * (2.0 - 1.5 * f)), w3 = f * f * (-0.5 + 0.5 * f);
    const float2 w12 = w1 + w2, p0 = (whole - 0.5) / size, p3 = (whole + 2.5) / size, p12 = (whole + 0.5 + w2 / w12) / size;
    const float2 at[5] = { p12, float2(p12.x, p0.y), float2(p0.x, p12.y), float2(p3.x, p12.y), float2(p12.x, p3.y) };
    const float by[5] = { w12.x * w12.y, w12.x * w0.y, w0.x * w12.y, w3.x * w12.y, w12.x * w3.y };
    float4 sum = 0.0;
    float3 least = 1e9, most = -1e9;
    [unroll] for (uint i = 0; i < 5; ++i)
        sum += float4(reverse ? imageB.SampleLevel(linearClamp, at[i], 0).rgb : imageA.SampleLevel(linearClamp, at[i], 0).rgb, 1.0) * by[i];
    [unroll] for (uint j = 0; j < 4; ++j)
    {
        const int2 q = clamp(int2(whole) + int2(j & 1, j >> 1), 0, int2(size) - 1);
        const float3 one = reverse ? imageB[q].rgb : imageA[q].rgb;
        least = min(least, one);
        most = max(most, one);
    }
    const float3 color = clamp(sum.rgb / sum.a, least, most);
#ifdef FX_HDR
    return linearLight(color);
#else
    return color;
#endif
}
#endif
