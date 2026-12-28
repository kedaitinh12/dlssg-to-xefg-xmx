// SPDX-License-Identifier: GPL-3.0-or-later
// How the camera is turned in the game's world, which its own normals are in: the turn that makes them agree best with those that the depth gives. So
// nothing has to be known of the game's camera, and what isn't a picture of normals after all shows in that they don't agree.
//
// The sum of depth's normal x game's normal over 4096 places has that turn in it (Wahba's problem): it is the nearest matrix that only turns.
#include "Ssgi.hlsli"
Texture2D<float> Far : register(t0);
Texture2D<float4> Facing : register(t1);
Texture2D<float4> Given : register(t2);
RWTexture2D<float4> Turned : register(u0); // 4 x 1: its rows, and then how well they agree (0 to 1) and how sure the turn is

groupshared float3x3 sums[64];
groupshared float counts[64];

float3x3 Cofactors(float3x3 m) { return float3x3(cross(m[1], m[2]), cross(m[2], m[0]), cross(m[0], m[1])); }
float Size(float3x3 m) { return sqrt(dot(m[0], m[0]) + dot(m[1], m[1]) + dot(m[2], m[2])); }

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID, uint index : SV_GroupIndex)
{
    float3x3 sum = (float3x3)0.0;
    float count = 0.0;
    [loop] for (uint i = 0; i < 64; ++i)
    {
        const uint2 at = min(uint2((float2(id.xy * 8 + uint2(i & 7, i >> 3)) + 0.5) / 64.0 * float2(size)), size - 1);
        const float3 theirs = Given.Load(int3(at, 0)).xyz * 2.0 - 1.0;
        const float length2 = dot(theirs, theirs);
        if (Far.Load(int3(at, 0)) >= kSky || length2 < 0.8 || length2 > 1.2) // a normal is as long as 1. It isn't where nothing was drawn
            continue;
        const float3 ours = Unpack(Facing.Load(int3(at, 0)).xyz);
        sum[0] += ours.x * theirs;
        sum[1] += ours.y * theirs;
        sum[2] += ours.z * theirs;
        count += 1.0;
    }
    sums[index] = sum;
    counts[index] = count;
    GroupMemoryBarrierWithGroupSync();
    if (index != 0)
        return;
    [loop] for (uint k = 1; k < 64; ++k)
    {
        sum += sums[k];
        count += counts[k];
    }
    float3x3 turn = (float3x3)0.0;
    float agree = 0.0, sure = 0.0;
    if (count > 200.0)
    {
        sum /= count;
        // Where all that is seen faces one way or two, nothing in the sum says which way round the rest is. Its cofactors do, together with that Unreal's
        // world is the mirror image of this camera's: x forward, y right and z up there, x right, y down and z forward here
        const float3x3 across = Cofactors(sum);
        const float whole = Size(sum), second = Size(across) / max(whole * whole, 1e-6);
        sure = saturate(second * 12.0 - 0.5); // of two ways or more. With one, a turn around it would change nothing
        turn = sum / max(whole, 1e-6) - across / max(Size(across), 1e-9) * max(second, 0.05);
        // Newton's steps to the nearest matrix that only turns: the middle of it and its inverse transposed
        [loop] for (uint step_ = 0; step_ < 12; ++step_)
        {
            const float3x3 c = Cofactors(turn);
            const float d = dot(turn[0], c[0]);
            if (abs(d) < 1e-9)
            {
                sure = 0.0;
                break;
            }
            const float scale = sqrt(Size(c) / (abs(d) * max(Size(turn), 1e-9)));
            turn = 0.5 * (turn * scale + c / (d * scale));
        }
        // The mean of depth's normal . turned normal
        agree = dot(sum[0], turn[0]) + dot(sum[1], turn[1]) + dot(sum[2], turn[2]);
        if (!all(isfinite(float4(turn[0], agree))) || !all(isfinite(turn[1])) || !all(isfinite(turn[2])))
        {
            turn = (float3x3)0.0;
            agree = sure = 0.0;
        }
    }
    Turned[uint2(0, 0)] = float4(turn[0], 0.0);
    Turned[uint2(1, 0)] = float4(turn[1], 0.0);
    Turned[uint2(2, 0)] = float4(turn[2], 0.0);
    Turned[uint2(3, 0)] = float4(agree, sure, count / 4096.0, 0.0);
}
