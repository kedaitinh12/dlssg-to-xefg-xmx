// SPDX-License-Identifier: GPL-3.0-or-later
// The last pixels at each edge of a picture that aren't looked at: kRim in src/warp/WarpPolicy.h
static const float kRim = 2.0;

// Where the place p of a picture, from its middle, is for a view that is turned: Turned() in src/warp/WarpPolicy.h.
// turn: the sines to the right, down and over. None of them goes as far as a quarter of a circle
// way: what a camera that goes around something moves by, times how near the place is. Way in src/warp/WarpPolicy.h
float2 Turned(float2 p, float4 turn, float focal, float3 way)
{
    const float3 c = sqrt(saturate(1.0 - turn.xyz * turn.xyz));
    const float z = c.y * focal - turn.y * p.y, y = turn.y * focal + c.y * p.y;
    const float x = c.x * p.x + turn.x * z, ahead = c.x * z - turn.x * p.x;
    const float3 to = float3(c.z * x - turn.z * y, turn.z * x + c.z * y, ahead) + way * focal;
    return to.z > focal * 0.05 ? to.xy * (focal / to.z) : p;
}
float2 Turned(float2 p, float4 turn, float focal) { return Turned(p, turn, focal, float3(0.0, 0.0, 0.0)); }

// How much of what is at a depth is held for being near: half of it at the limit, none 15 % behind it. nearer: Nearer in src/warp/WarpPolicy.h
float Nearness(float depth, float2 nearer) { return smoothstep(0.87, 1.13, depth * nearer.x + nearer.y); }
