// Copyright 2026 NVIDIA Corporation
// Portions Copyright 2026 Intel Corporation (Open Image Denoise), modified by NVIDIA
// SPDX-License-Identifier: Apache-2.0
//
// What is around the integer network (KpuNet.hlsl) in the temporal viewport filter of Open Image Denoise 3.0, after vk_oidn's port of it
// (shaders/kptemporal.slang, kpunet.slang and common.slang, https://github.com/nvpro-samples/vk_oidn, Apache-2.0). Changed for this mod: HLSL, pictures
// in textures, the picture before may have been drawn in another size, and the constants.
//
// The network doesn't give a picture. For each pixel it gives the weights of small filters, which then go over the game's own noisy picture.
//
// STAGE
//   0 bins      the mean brightness of parts of the picture
//   1 expose    the exposure that the network sees the picture with
//   2 guide     where each pixel was, whether the same surface was there, and how steep the depth is
//   3 embed     the picture before at its place now, and the network's input as codes
//   4 color     the finest level: the noisy picture in the output's size, with the picture before, and the network's own memory
//   5 shrink    a coarser level
//   6 filter    a level by its weights. BLEND: with the coarser one. OUTPUT: into the game's texture
// and this mod's own:
//   7 take      from what a game gives to DLSS Ray Reconstruction to what the filter takes
//   8 plain     the noisy picture in the output's size, for as long as the driver is at the network's kernels

#if STAGE != 7
cbuffer Frame : register(b0)
{
    int2 inSize;        // that the game draws
    int2 outSize;
    int2 padded;        // the network's, with something behind the picture's right and lower edges
    int2 wasSize;       // that the picture before was drawn in
    float2 inverse;     // inSize / outSize
    float2 upscale;     // outSize / inSize
    float2 jitter;
    float2 jitterDelta; // the one before - this one
    float motionScale;  // 0 in the first picture
    float threshold;    // of the relative difference of the depth, 0 in the first picture
    float accumulate;   // how much of the picture before is kept at most, 0 in the first picture
    float normScale;    // of the transfer function
    int2 bins;
    uint exposed;       // bit 0: there is an exposure of the picture before. Bit 1: what was behind something keeps nothing of it (see stage 4)
    float outScale;     // what the game wants its picture multiplied by
    int2 outBase;       // where the game's output begins in its texture
};
#endif
cbuffer Pass : register(b1)
{
    int2 size;          // of the level that is written
    int2 sizeFrom;      // of the one that is read
    uint features;      // where the level's features are
    uint stride;        // their bytes in each pixel
};

static const float kMax = 3.402823466e+38;

// To the nearest number that a texture of half floats can hold. What it does by itself is up to the driver, and in a picture that goes from frame to
// frame that would add up
float toHalf(float v)
{
    const uint u = asuint(v), size_ = u & 0x7FFFFFFFu;
    if (size_ < 0x38800000u) // below 2^-14 the steps are all 2^-24
        return round(v * 16777216.0) * (1.0 / 16777216.0);
    const uint near_ = (size_ + 0xFFFu + (size_ >> 13 & 1u)) & 0xFFFFE000u; // to the nearest even one
    return asfloat(min(near_, 0x477FE000u) | (u & 0x80000000u));
}
float2 toHalf(float2 v) { return float2(toHalf(v.x), toHalf(v.y)); }
float3 toHalf(float3 v) { return float3(toHalf(v.x), toHalf(v.y), toHalf(v.z)); }
float4 toHalf(float4 v) { return float4(toHalf(v.x), toHalf(v.y), toHalf(v.z), toHalf(v.w)); }

float decode(uint code) // sign, 3 bits of exponent, 4 of mantissa, in steps of 1/32
{
    const uint e = code >> 4 & 7u, m = code & 15u;
    const float v = float(e > 0u ? (16u + m) << (e - 1u) : m) * (1.0 / 32.0);
    return (code & 128u) != 0u ? -v : v;
}
float sigmoid(float x) { return 1.0 / (1.0 + exp(-x)); }

#if STAGE == 0
Texture2D<float4> Color : register(t0);
RWTexture2D<float> Bins : register(u0);
[numthreads(8, 8, 1)]
void main(uint2 id : SV_DispatchThreadID)
{
    if (any(int2(id) >= bins))
        return;
    const int2 from = int2(id) * inSize / bins, to = (int2(id) + 1) * inSize / bins;
    float sum = 0.0;
    [loop] for (int y = from.y; y < to.y; ++y)
        [loop] for (int x = from.x; x < to.x; ++x)
            sum += dot(clamp(Color.Load(int3(x, y, 0)).rgb, 0.0, kMax), float3(0.212671, 0.715160, 0.072169));
    Bins[id] = sum / float((to.x - from.x) * (to.y - from.y));
}

#elif STAGE == 1
Texture2D<float> Bins : register(t0);
RWTexture2D<float> Exposure : register(u0);
groupshared float2 sums[64];
[numthreads(64, 1, 1)]
void main(uint index : SV_GroupIndex)
{
    float2 sum = float2(0.0, 0.0);
    [loop] for (uint i = index; i < uint(bins.x * bins.y); i += 64u)
    {
        const float v = Bins.Load(int3(i % uint(bins.x), i / uint(bins.x), 0));
        if (v > 1e-8)
            sum += float2(log2(v), 1.0);
    }
    sums[index] = sum;
    GroupMemoryBarrierWithGroupSync();
    if (index != 0u)
        return;
    [loop] for (uint k = 1u; k < 64u; ++k)
        sum += sums[k];
    const float before = Exposure[uint2(0, 0)];
    float now = sum.y > 0.0 ? 0.18 / exp2(sum.x / sum.y) : 0.0;
    if (!(now > 0.0) || !(now < kMax))
        now = (exposed & 1u) != 0u ? before : 1.0;
    Exposure[uint2(0, 0)] = (exposed & 1u) != 0u ? 1.0 / (0.05 / now + 0.95 / before) : now;
}

#elif STAGE == 2
Texture2D<float> Depth : register(t0); // linear, 0 or less: the sky
Texture2D<float4> Motion : register(t1); // where it was - where it is, in pixels of the input, and how much farther away it was
Texture2D<float> Before : register(t2);
RWTexture2D<float4> Guide : register(u0);
RWTexture2D<float> Dilated : register(u1);

float depthAt(int2 at)
{
    const float z = Depth.Load(int3(at, 0));
    return z > 0.0 && z < kMax ? z : kMax;
}
// (a - b) / c, also where 1 / c is taken for 0
float relative(float a, float b, float c)
{
    const float s = c > 1e30 ? 1e-10 : 1.0;
    return (a * s - b * s) / (c * s);
}

[numthreads(8, 8, 1)]
void main(uint2 id : SV_DispatchThreadID)
{
    const int2 at = int2(id);
    if (any(at >= inSize))
        return;
    // The motion of the nearest of 3 x 3 pixels, the middle first, and the least distance as it was
    static const int2 kAround[9] = { int2(0, 0), int2(-1, -1), int2(0, -1), int2(1, -1), int2(-1, 0), int2(1, 0), int2(-1, 1), int2(0, 1), int2(1, 1) };
    float middle = 0.0, nearest = 0.0, was = 0.0;
    float2 moved = float2(0.0, 0.0);
    [unroll] for (int i = 0; i < 9; ++i)
    {
        const int2 q = clamp(at + kAround[i], int2(0, 0), inSize - 1);
        const float z = depthAt(q);
        const float3 m = Motion.Load(int3(q, 0)).xyz;
        const float before = z + m.z;
        if (i == 0)
        {
            middle = nearest = z;
            was = before;
            moved = m.xy;
        }
        else
        {
            if (z < nearest)
            {
                nearest = z;
                moved = m.xy;
            }
            was = min(was, before);
        }
    }
    was = min(was, kMax);
    moved *= motionScale;
    const float slope = relative(middle, nearest, middle);

    // The picture before counts where the depth was the same: each of the four pixels around is compared, and what comes of that mixed
    precise float2 place = float2(at) + (moved + jitterDelta);
    if (any(wasSize != inSize))
        place = (place + 0.5) * float2(wasSize) / float2(inSize) - 0.5;
    const float2 corner = floor(place), part = place - corner;
    float valid = 0.0;
    [unroll] for (int k = 0; k < 4; ++k)
    {
        const int2 o = int2(k & 1, k >> 1), q = int2(corner) + o;
        if (any(q < 0) || any(q >= wasSize))
            continue;
        const float d = Before.Load(int3(q, 0));
        if (abs(relative(was, d, max(d, 1e-7))) < threshold)
            valid += (o.x != 0 ? part.x : 1.0 - part.x) * (o.y != 0 ? part.y : 1.0 - part.y);
    }
    Guide[id] = toHalf(float4(moved, valid, slope));
    Dilated[id] = nearest;
}

#elif STAGE == 3
Texture2D<float4> Color : register(t0);
Texture2D<float4> Diffuse : register(t1);
Texture2D<float4> Specular : register(t2);
Texture2D<float4> Normal : register(t3); // -1 to 1, and how rough it is
Texture2D<float4> Motion : register(t4);
Texture2D<float4> Guide : register(t5);
Texture2D<float4> History : register(t6);
Texture2D<float4> Hidden : register(t7);
Texture2D<float> Exposure : register(t8);
RWTexture2D<float4> Warped : register(u0);
RWTexture2D<float4> WarpedHidden : register(u1);
RWByteAddressBuffer codes : register(u8); // [4 blocks][H / 2 + 2][W / 2 + 2][32 channels], as KpuNet.hlsl has them
cbuffer Weights : register(b2)
{
    row_major float4x4 first[16][7];  // for 4 of the 64 between, of 4 inputs each. The last 2 inputs of 28 are always 0
    row_major float4x4 second[16][8]; // for 4 of the 32 outputs, of 4 between
    float4 firstBias[16];
    float4 secondBias[8];
};

float transfer(float y)
{
    if (y <= 1.57945760e-06)
        return 1.41283765e+03 * y;
    if (y <= 3.22087631e-02)
        return 1.64593172e+00 * pow(y, 4.31384981e-01) - 2.94139609e-03;
    return 1.92653254e-01 * log(y + 6.26026094e-03) + 9.98620152e-01;
}
float3 encode(float3 c)
{
    c = clamp(c * Exposure.Load(int3(0, 0, 0)), 0.0, kMax);
    return float3(transfer(c.x), transfer(c.y), transfer(c.z)) * normScale;
}
float4 catmullRom(float t)
{
    return float4(t * (-0.5 + t * (1.0 - 0.5 * t)), 1.0 + t * t * (-2.5 + 1.5 * t), t * (0.5 + t * (2.0 - 1.5 * t)), t * t * (-0.5 + 0.5 * t));
}

// The network's 26 inputs of a pixel of the output. None behind the picture's edges
void inputs(int2 at, out float4 x[7])
{
    [unroll] for (int i = 0; i < 7; ++i)
        x[i] = float4(0.0, 0.0, 0.0, 0.0);
    if (any(at >= outSize))
        return;
    precise float2 place = (float2(at) + 0.5) * inverse;
    place = place + jitter;
    const float2 corner = floor(place);
    const int3 from = int3(clamp(int2(corner), int2(0, 0), inSize - 1), 0);
    const float4 guide = Guide.Load(from), normal = Normal.Load(from);
    const float speed = length(clamp(Motion.Load(from).xy * motionScale, -65504.0, 65504.0) * upscale);

    // The picture before where this was, by 4 x 4 pixels and within what the nearest 2 x 2 have. Nothing is outside of it
    precise float2 was = guide.xy * upscale;
    was = float2(at) + was;
    const float2 base = floor(was);
    const float4 wx = catmullRom(was.x - base.x), wy = catmullRom(was.y - base.y);
    const int2 q0 = int2(clamp(base, -8.0, 65536.0)) - 1;
    float4 sum[2] = { float4(0.0, 0.0, 0.0, 0.0), float4(0.0, 0.0, 0.0, 0.0) };
    float4 low[2] = { float4(kMax, kMax, kMax, kMax), float4(kMax, kMax, kMax, kMax) };
    float4 high[2] = { -float4(kMax, kMax, kMax, kMax), -float4(kMax, kMax, kMax, kMax) };
    [unroll] for (int j = 0; j < 4; ++j)
        [unroll] for (int k = 0; k < 4; ++k)
        {
            const int2 q = q0 + int2(k, j);
            float4 tap[2] = { float4(0.0, 0.0, 0.0, 0.0), float4(0.0, 0.0, 0.0, 0.0) };
            if (accumulate > 0.0 && all(q >= 0) && all(q < outSize)) // there is none before the first
            {
                tap[0] = History.Load(int3(q, 0));
                tap[1] = Hidden.Load(int3(q, 0));
            }
            [unroll] for (int n = 0; n < 2; ++n)
            {
                sum[n] += tap[n] * (wx[k] * wy[j]);
                if ((k == 1 || k == 2) && (j == 1 || j == 2))
                {
                    low[n] = min(low[n], tap[n]);
                    high[n] = max(high[n], tap[n]);
                }
            }
        }
    const float4 warped = toHalf(min(max(sum[0], low[0]), high[0])), hidden = toHalf(min(max(sum[1], low[1]), high[1]));
    Warped[at] = warped;
    WarpedHidden[at] = hidden;

    const float3 c = toHalf(encode(Color.Load(from).rgb)), before = toHalf(encode(min(max(sum[0], low[0]), high[0]).rgb));
    const float3 diffuse = toHalf(saturate(Diffuse.Load(from).rgb)), specular = toHalf(saturate(Specular.Load(from).rgb)), facing = toHalf(clamp(normal.xyz, -1.0, 1.0) * 0.5 + 0.5);
    const float2 part = toHalf(place - corner);
    x[0] = float4(c, diffuse.x);
    x[1] = float4(diffuse.yz, specular.xy);
    x[2] = float4(specular.z, facing);
    x[3] = float4(toHalf(saturate(normal.w)), guide.zw, part.x);
    x[4] = float4(part.y, toHalf(saturate(speed)), toHalf(saturate(speed * (1.0 / 64.0))), before.x);
    x[5] = float4(before.yz, hidden.xy);
    x[6] = float4(hidden.zw, 0.0, 0.0);
}

[numthreads(8, 8, 1)]
void main(uint2 id : SV_DispatchThreadID)
{
    const uint2 half_ = uint2(padded) / 2u;
    if (any(id >= half_))
        return;
    // Four pixels of the output, whose 32 codes go beside each other: 0 0 0 0 1 1 1 1 ...
    uint4 all_[8];
    [unroll] for (uint c = 0u; c < 8u; ++c)
        all_[c] = uint4(0u, 0u, 0u, 0u);
    // Loops, and not all of it one after the other: a driver would take minutes with that
    [loop] for (uint s = 0u; s < 4u; ++s)
    {
        float4 x[7], sums[8];
        inputs(int2(id * 2u + uint2(s & 1u, s >> 1u)), x);
        [unroll] for (uint c = 0u; c < 8u; ++c)
            sums[c] = secondBias[c];
        [loop] for (uint m = 0u; m < 16u; ++m)
        {
            float4 between = firstBias[m];
            [unroll] for (uint i = 0u; i < 7u; ++i)
                between += mul(first[m][i], x[i]);
            between = toHalf(max(between, 0.0));
            [unroll] for (uint n = 0u; n < 8u; ++n)
                sums[n] += mul(second[m][n], between);
        }
        [unroll] for (uint n = 0u; n < 8u; ++n)
            all_[n] |= uint4(clamp(round(sums[n]), 0.0, 255.0)) << (s * 8u);
    }
    [unroll] for (uint b = 0u; b < 4u; ++b)
    {
        const uint to = ((b * (half_.y + 2u) + id.y + 1u) * (half_.x + 2u) + id.x + 1u) * 32u;
        codes.Store4(to, all_[b * 2u] ^ 0x80808080u);
        codes.Store4(to + 16u, all_[b * 2u + 1u] ^ 0x80808080u);
    }
}

#elif STAGE == 4
Texture2D<float4> Color : register(t0);
Texture2D<float4> Warped : register(t1);
Texture2D<float4> WarpedHidden : register(t2);
Texture2D<float4> Guide : register(t3);
RWTexture2D<float4> Finest : register(u0);
RWTexture2D<float4> Hidden : register(u1);
RWByteAddressBuffer codes : register(u8); // the features' second 16 bytes: 0-3 the memory, 4 how much of the memory before stays, 5 and 15 the same of the
                                          // picture before, 6-14 the filter over 3 x 3 pixels
[numthreads(8, 8, 1)]
void main(uint2 id : SV_DispatchThreadID)
{
    if (any(int2(id) >= padded))
        return;
    const int2 at = min(int2(id), outSize - 1); // the edge goes on behind it
    const uint4 is = codes.Load4(features + uint(at.y * padded.x + at.x) * stride);
    float v[16];
    [unroll] for (uint i = 0u; i < 16u; ++i)
        v[i] = decode(is[i >> 2u] >> ((i & 3u) * 8u) & 255u);
    precise float2 place = (float2(at) + 0.5) * inverse;
    place = place + jitter;
    const int2 from = int2(floor(place));
    // Where something was in front in the picture before, the network is told that nothing there counts, and still keeps a little of it: a bright thing
    // leaves its color behind. This mod's own: nothing is kept there. The network's own input stays, without it the place gets noisier
    float keep = 1.0;
    if ((exposed & 2u) != 0u)
        keep = saturate(Guide.Load(int3(clamp(from, int2(0, 0), inSize - 1), 0)).z * 2.0);
    const float held = sigmoid(v[5]) * (accumulate * keep);
    if (all(at == int2(id)))
    {
        const float4 now = float4(sigmoid(v[0]), sigmoid(v[1]), sigmoid(v[2]), sigmoid(v[3])), before = WarpedHidden.Load(int3(at, 0));
        Hidden[id] = toHalf(now + sigmoid(v[4]) * held * (before - now));
    }
    float most = v[6];
    [unroll] for (uint m = 1u; m < 9u; ++m)
        most = max(most, v[6u + m]);
    float3 sum = float3(0.0, 0.0, 0.0);
    float weights = 0.0;
    [unroll] for (int k = 0; k < 9; ++k)
    {
        const float w = exp(v[6 + k] - most);
        sum += clamp(Color.Load(int3(clamp(from + int2(k % 3, k / 3) - 1, int2(0, 0), inSize - 1), 0)).rgb, 0.0, 65504.0) * w;
        weights += w;
    }
    float3 c = sum / weights;
    c += sigmoid(v[15]) * held * (Warped.Load(int3(at, 0)).rgb - c);
    Finest[id] = float4(toHalf(c), 0.0);
}

#elif STAGE == 5
Texture2D<float4> Finer : register(t0);
RWTexture2D<float4> Coarser : register(u0);
[numthreads(8, 8, 1)]
void main(uint2 id : SV_DispatchThreadID)
{
    if (any(int2(id) >= size))
        return;
    const int2 at = int2(id) * 2;
    const float3 sum = Finer.Load(int3(at, 0)).rgb + Finer.Load(int3(at + int2(1, 0), 0)).rgb + Finer.Load(int3(at + int2(0, 1), 0)).rgb + Finer.Load(int3(at + int2(1, 1), 0)).rgb;
    Coarser[id] = float4(toHalf(sum * 0.25), 0.0);
}

#elif STAGE == 6
Texture2D<float4> Level : register(t0);
Texture2D<float4> Coarser : register(t1); // filtered already
Texture2D<float4> Alpha : register(t2);   // OUTPUT: the game's picture, for what is behind its color
RWTexture2D<float4> Filtered : register(u0);
RWTexture2D<float4> Out : register(u1);
RWByteAddressBuffer codes : register(u8);

[numthreads(8, 8, 1)]
void main(uint2 id : SV_DispatchThreadID)
{
#ifdef OUTPUT
    if (any(int2(id) >= outSize))
        return;
#endif
    if (any(int2(id) >= size))
        return;
    const uint4 is = codes.Load4(features + (id.y * uint(size.x) + id.x) * stride);
    float v[14];
    [unroll] for (uint i = 0u; i < 14u; ++i)
        v[i] = decode(is[i >> 2u] >> ((i & 3u) * 8u) & 255u);
    float most = v[0];
    [unroll] for (uint m = 1u; m < 9u; ++m)
        most = max(most, v[m]);
    float3 sum = float3(0.0, 0.0, 0.0);
    float weights = 0.0;
    [unroll] for (int k = 0; k < 9; ++k)
    {
        const float w = exp(v[k] - most);
        sum += Level.Load(int3(clamp(int2(id) + int2(k % 3, k / 3) - 1, int2(0, 0), size - 1), 0)).rgb * w;
        weights += w;
    }
    float3 c = sum / weights;
#ifdef BLEND
    const float4 up = float4(v[9], v[10], v[11], v[12]);
    float4 of = exp(up - max(max(up.x, up.y), max(up.z, up.w)));
    of /= dot(of, float4(1.0, 1.0, 1.0, 1.0));
    const int2 corner = (int2(id) - 1) >> 1; // rounded down
    float3 coarse = float3(0.0, 0.0, 0.0);
    [unroll] for (int n = 0; n < 4; ++n)
        coarse += Coarser.Load(int3(clamp(corner + int2(n & 1, n >> 1), int2(0, 0), size / 2 - 1), 0)).rgb * of[n];
    c += sigmoid(v[13]) * (coarse - c);
#endif
    c = toHalf(c);
    Filtered[id] = float4(c, 0.0); // OUTPUT: for the next picture
#ifdef OUTPUT
    const int2 from = clamp(int2((float2(id) + 0.5) * inverse), int2(0, 0), inSize - 1);
    Out[int2(id) + outBase] = float4(max(c, 0.0) * outScale, Alpha.Load(int3(from, 0)).a);
#endif
}

#elif STAGE == 7
cbuffer Game : register(b0)
{
    row_major float4x4 clipToView;  // of the game's camera
    float4 previousDepth;           // a place in the camera's view times this: its depth as the camera before saw it
    int2 inSize;
    int2 motionSize;                // of the game's motion vectors: that of its picture, or that of the output
    float2 motionScale;             // to pixels of the picture
    float2 motionOffset;
    float exposure;                 // that the game's picture was multiplied by
    float side;                     // of the view's z that the camera looks to
    uint flags;
    uint colorBase;                 // where its part begins in each texture: x, y << 16
    uint depthBase;
    uint motionBase;
    uint normalBase;
    uint roughnessBase;
    uint diffuseBase;
    uint specularBase;
};
static const uint kHardwareDepth = 1u, kInverted = 2u, kCamera = 4u, kNormalUnorm = 8u, kRoughnessInNormals = 16u, kRoughness = 32u;
Texture2D<float4> Color : register(t0);
Texture2D<float> Depth : register(t1);
Texture2D<float2> Motion : register(t2);
Texture2D<float4> Normal : register(t3);
Texture2D<float> Roughness : register(t4);
Texture2D<float4> Diffuse : register(t5);
Texture2D<float4> Specular : register(t6);
RWTexture2D<float4> OutColor : register(u0);
RWTexture2D<float4> OutDiffuse : register(u1);
RWTexture2D<float4> OutSpecular : register(u2);
RWTexture2D<float4> OutNormal : register(u3);
RWTexture2D<float> OutDepth : register(u4);
RWTexture2D<float4> OutMotion : register(u5);

int3 from(uint base, int2 p) { return int3(p + int2(base & 0xFFFFu, base >> 16), 0); }
// Not a number, or without an end. By its bits: the compiler may take it that there is no such thing
bool broken(float3 v) { return any((asuint(v) & 0x7F800000u) == 0x7F800000u); }
float3 zeroed(float3 v) { return broken(v) ? float3(0.0, 0.0, 0.0) : v; }

[numthreads(8, 8, 1)]
void main(uint2 id : SV_DispatchThreadID)
{
    const int2 at = int2(id);
    if (any(at >= inSize))
        return;
    // A broken point has the mean of the sound ones beside it. In the picture before it would spread
    const float4 is = Color.Load(from(colorBase, at));
    float3 color = is.rgb;
    if (broken(color))
    {
        float3 sum = float3(0.0, 0.0, 0.0);
        float sound = 0.0;
        [unroll] for (int k = 0; k < 9; ++k)
        {
            const float3 v = Color.Load(from(colorBase, clamp(at + int2(k % 3, k / 3) - 1, int2(0, 0), inSize - 1))).rgb;
            if (!broken(v))
            {
                sum += v;
                sound += 1.0;
            }
        }
        color = sum / max(sound, 1.0);
    }
    OutColor[id] = float4(clamp(color / exposure, 0.0, 65504.0), is.a);
    OutDiffuse[id] = float4(saturate(zeroed(Diffuse.Load(from(diffuseBase, at)).rgb)), 1.0);
    OutSpecular[id] = float4(saturate(zeroed(Specular.Load(from(specularBase, at)).rgb)), 1.0);

    const float4 normal = Normal.Load(from(normalBase, at));
    const float3 facing = zeroed((flags & kNormalUnorm) != 0u ? normal.xyz * 2.0 - 1.0 : normal.xyz);
    const float lengthOf = length(facing);
    const float rough = (flags & kRoughness) != 0u ? Roughness.Load(from(roughnessBase, at)) : (flags & kRoughnessInNormals) != 0u ? normal.w : 1.0;
    OutNormal[id] = float4(lengthOf > 1e-4 ? facing / lengthOf : float3(0.0, 0.0, 0.0), broken(rough.xxx) ? 1.0 : saturate(rough));

    // The distance along the view. Of a hardware depth without the camera's matrix it is that of the usual matrix without a far plane, in units of the
    // near plane: the filter only compares depths with each other
    const float depth = Depth.Load(from(depthBase, at));
    const float2 uv = (float2(at) + 0.5) / float2(inSize), ndc = float2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    float3 place = float3(0.0, 0.0, 0.0);
    float z = 0.0;
    if ((flags & kCamera) != 0u)
    {
        const float4 v = mul(float4(ndc, (flags & kHardwareDepth) != 0u ? depth : 0.5, 1.0), clipToView);
        place = v.xyz / v.w;
        if ((flags & kHardwareDepth) == 0u)
            place *= depth * side / place.z;
        z = place.z * side;
    }
    else
        z = (flags & kHardwareDepth) == 0u ? depth : 1.0 / ((flags & kInverted) != 0u ? depth : 1.0 - depth);
    const bool sky = !(z > 0.0) || broken(z.xxx) || ((flags & kHardwareDepth) != 0u && depth == ((flags & kInverted) != 0u ? 0.0 : 1.0));
    OutDepth[id] = sky ? 0.0 : z;

    // Of twice the size, the middle of a pixel is on the edge between two: in whole numbers it's always the same one of them
    const float2 way = Motion.Load(from(motionBase, int2((id * 2u + 1u) * uint2(motionSize) / (uint2(inSize) * 2u))));
    float farther = 0.0;
    if ((flags & kCamera) != 0u && !sky)
        farther = dot(float4(place, 1.0), previousDepth) * side - z;
    OutMotion[id] = float4(clamp((broken(way.xyx) ? float2(0.0, 0.0) : way) * motionScale + motionOffset, -65504.0, 65504.0), broken(farther.xxx) ? 0.0 : clamp(farther, -65504.0, 65504.0), 0.0);
}

#elif STAGE == 8
Texture2D<float4> Color : register(t0);
RWTexture2D<float4> Out : register(u0);
[numthreads(8, 8, 1)]
void main(uint2 id : SV_DispatchThreadID)
{
    if (any(int2(id) >= outSize))
        return;
    const float2 place = (float2(id) + 0.5) * inverse + jitter - 0.5, corner = floor(place), part = place - corner;
    float4 sum = float4(0.0, 0.0, 0.0, 0.0);
    [unroll] for (int k = 0; k < 4; ++k)
        sum += Color.Load(int3(clamp(int2(corner) + int2(k & 1, k >> 1), int2(0, 0), inSize - 1), 0)) * (((k & 1) != 0 ? part.x : 1.0 - part.x) * ((k >> 1) != 0 ? part.y : 1.0 - part.y));
    Out[int2(id) + outBase] = float4(sum.rgb * outScale, sum.a);
}
#endif
