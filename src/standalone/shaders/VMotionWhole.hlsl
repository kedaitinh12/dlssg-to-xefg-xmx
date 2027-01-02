// SPDX-License-Identifier: GPL-3.0-or-later
// How most of the picture moves, fitted to the vectors of 32 x 18 places: what most of them agree with is the start, and each round has those that don't fit count for less.
// That the camera's motion is worth knowing where there's nothing to compare is from Optical F5Low and AeonSR, which fit one each in ways of their own.
// Written: a and the share of the places that go along with it, b, c (VMotionWhole.hlsli)
#include "VMotionWhole.hlsli"
static const uint kEach = 9, kPlaces = 64 * kEach; // for one thread
groupshared float2 gPlace[kPlaces], gWay[kPlaces];
groupshared float gSure[kPlaces], gSum[64 * 44], gModel[8], gVotes[64];

// What each of the eight numbers does across, and down
void Row(float2 x, out float a[8], out float b[8])
{
    a[0] = 1.0;
    a[1] = x.x;
    a[2] = x.y;
    a[3] = a[4] = a[5] = 0.0;
    a[6] = x.x * x.x;
    a[7] = x.x * x.y;
    b[0] = b[1] = b[2] = 0.0;
    b[3] = 1.0;
    b[4] = x.x;
    b[5] = x.y;
    b[6] = x.x * x.y;
    b[7] = x.y * x.y;
}
float2 Now(float2 x) { return ByWhole(float3(gModel[0], gModel[1], gModel[2]), float3(gModel[3], gModel[4], gModel[5]), float2(gModel[6], gModel[7]), x); }

[numthreads(64, 1, 1)]
void main(uint t : SV_GroupIndex)
{
    uint k, i, j;
    [unroll] for (k = 0; k < kEach; ++k)
    {
        const uint n = k * 64 + t;
        const float2 uv = (float2(n % 32, n / 32) + 0.5) / float2(32.0, 18.0);
        const float4 v = Vectors[min(uint2(uv * float2(parents)), parents - 1)];
        const bool good = all(isfinite(v));
        gPlace[n] = PlaceOf(uv);
        gWay[n] = good ? v.xy : 0.0;
        gSure[n] = good ? v.w : 0.0;
    }
    if (t < 8)
        gModel[t] = 0.0;
    GroupMemoryBarrierWithGroupSync();
    // The way that most of them agree with is where it starts from
    const uint mine = t * kEach + 4;
    float votes = 0.0;
    [loop] for (i = 0; i < kPlaces; i += 2)
    {
        const float2 off = gWay[i] - gWay[mine];
        votes += gSure[i] * saturate(2.0 - length(off) / (2.0 + 0.15 * length(gWay[mine])));
    }
    gVotes[t] = gSure[mine] > 0.2 ? votes : 0.0;
    GroupMemoryBarrierWithGroupSync();
    if (t == 0)
    {
        uint best = 0;
        [loop] for (i = 1; i < 64; ++i)
            if (gVotes[i] > gVotes[best])
                best = i;
        gModel[0] = gWay[best * kEach + 4].x;
        gModel[3] = gWay[best * kEach + 4].y;
    }
    GroupMemoryBarrierWithGroupSync();
    [loop] for (uint round = 0; round < 6; ++round)
    {
        const float wide = round == 0 ? 4.0 + 0.3 * length(float2(gModel[0], gModel[3])) : round == 1 ? 4.0 : round == 2 ? 2.0 : 1.0;
        float s[44];
        [unroll] for (i = 0; i < 44; ++i)
            s[i] = 0.0;
        [loop] for (k = 0; k < kEach; ++k)
        {
            const uint n = k * 64 + t;
            const float2 x = gPlace[n], r = gWay[n] - Now(x);
            const float e = dot(r, r) / (wide * wide), w = e < 9.0 ? gSure[n] / ((1.0 + e) * (1.0 + e)) : 0.0;
            float a[8], b[8];
            Row(x, a, b);
            uint at = 0;
            [loop] for (i = 0; i < 8; ++i)
                [loop] for (j = i; j < 8; ++j)
                {
                    s[at] += w * (a[i] * a[j] + b[i] * b[j]);
                    ++at;
                }
            [unroll] for (i = 0; i < 8; ++i)
                s[36 + i] += w * (a[i] * r.x + b[i] * r.y);
        }
        [unroll] for (i = 0; i < 44; ++i)
            gSum[t * 44 + i] = s[i];
        [unroll] for (uint by = 32; by > 0; by >>= 1)
        {
            GroupMemoryBarrierWithGroupSync();
            if (t < by)
                [unroll] for (i = 0; i < 44; ++i)
                    gSum[t * 44 + i] += gSum[(t + by) * 44 + i];
        }
        GroupMemoryBarrierWithGroupSync();
        if (t == 0)
        {
            float m[8][9];
            uint at = 0;
            [loop] for (i = 0; i < 8; ++i)
                [loop] for (j = i; j < 8; ++j)
                {
                    m[i][j] = gSum[at];
                    m[j][i] = gSum[at];
                    ++at;
                }
            [unroll] for (i = 0; i < 8; ++i)
            {
                m[i][8] = gSum[36 + i];
                m[i][i] += (i == 0 || i == 3 ? 0.001 : i < 6 ? 0.01 : 0.03) * (gSum[0] + 1.0); // what nothing speaks for stays as it is
            }
            [loop] for (uint p = 0; p < 8; ++p)
            {
                const float one = 1.0 / m[p][p];
                [unroll] for (j = 0; j < 9; ++j)
                    m[p][j] *= one;
                [unroll] for (i = 0; i < 8; ++i)
                {
                    const float f = m[i][p];
                    if (i != p)
                        [unroll] for (j = 0; j < 9; ++j)
                            m[i][j] -= f * m[p][j];
                }
            }
            [unroll] for (i = 0; i < 8; ++i)
                gModel[i] += m[i][8];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    float2 share = 0.0;
    [loop] for (k = 0; k < kEach; ++k)
    {
        const uint n = k * 64 + t;
        share += gSure[n] * float2(length(gWay[n] - Now(gPlace[n])) < 1.5 ? 1.0 : 0.0, 1.0);
    }
    gSum[t * 2] = share.x;
    gSum[t * 2 + 1] = share.y;
    GroupMemoryBarrierWithGroupSync();
    if (t != 0)
        return;
    float2 all = 0.0;
    [loop] for (i = 0; i < 64; ++i)
        all += float2(gSum[i * 2], gSum[i * 2 + 1]);
    bool fits = all.y > 4.0;
    [unroll] for (i = 0; i < 8; ++i)
        fits = fits && (asuint(gModel[i]) & 0x7F800000u) != 0x7F800000u;
    Found[uint2(0, 0)] = float4(gModel[0], gModel[1], gModel[2], fits ? all.x / all.y : 0.0);
    Found[uint2(1, 0)] = float4(gModel[3], gModel[4], gModel[5], all.y);
    Found[uint2(2, 0)] = float4(gModel[6], gModel[7], 0.0, 0.0);
}
