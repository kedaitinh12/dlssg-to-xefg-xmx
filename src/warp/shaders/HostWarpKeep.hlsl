// SPDX-License-Identifier: GPL-3.0-or-later
// Frame Warp behind OptiScaler's XeFG output: one of the game's pictures goes into the scene by direction, for the edges of frames that turn back to where
// the view was a moment ago. What stands still on the screen, the interface or a weapon, is left out. A tile of 128 x 128 texels at a time.
#include "HostWarpSquare.hlsli"
#include "../../standalone/shaders/WarpTurn.hlsli"
Texture2D<float4> Picture : register(t0);
Texture2D<float> Wide : register(t1); // WarpHold.hlsl
SamplerState Linear : register(s0);
RWTexture2D<float4> Before : register(u0);
cbuffer Constants : register(b0)
{
    float2 size;
    float focal;
    float side;     // of the square, in texels
    float4 view[3]; // from the square's directions to the picture's, rows
    float3 rim;     // Rim in WarpPolicy.h: it is taken off, as it stays on the screen
    float stamp;    // 0: everything is let go of
    uint2 tile;     // its first texel
};

[numthreads(8, 8, 1)]
void main(uint2 id : SV_DispatchThreadID)
{
    if (stamp == 0.0)
    {
        Before[tile + id] = 0.0;
        return;
    }
    const float3 d = Direction((float2(tile + id) + 0.5) / side);
    const float3 v = float3(dot(view[0].xyz, d), dot(view[1].xyz, d), dot(view[2].xyz, d));
    if (v.z <= 0.05)
        return;
    const float2 p = v.xy / v.z * focal, at = p + size * 0.5;
    if (any(at < kRim + 0.5) || any(at > size - kRim - 0.5) || Wide.SampleLevel(Linear, at / size, 0) > 0.35)
        return;
    const float r = min(dot(p, p) * 4.0 / dot(size, size), 1.2), taken = clamp((rim.x + (rim.y + rim.z * r) * r) * r, -1.0, 1.0);
    Before[tile + id] = float4(Picture.SampleLevel(Linear, at / size, 0).rgb * exp(taken), stamp);
}
