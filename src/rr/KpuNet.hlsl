// Copyright 2026 NVIDIA Corporation
// Portions Copyright 2026 Intel Corporation (Open Image Denoise), modified by NVIDIA
// SPDX-License-Identifier: Apache-2.0
//
// The integer network of the temporal viewport filter of Open Image Denoise 3.0 (KPU-Net), after vk_oidn's port of it (shaders/kpunet.slang,
// https://github.com/nvpro-samples/vk_oidn, Apache-2.0), for D3D12 cards without matrix cores: by 4 x 8-bit dot products (SM 6.4).
// Changed for this mod: HLSL, the layout of the weights, the kernels themselves and what is stored between them.
//
// A code c of the network, 0 to 255, is kept as the signed byte c - 128 (its bits ^ 0x80), since the products are of two signed bytes. What that
// takes from a sum, 128 x the sum of the weights, is in the sum's start (offset). Codes of 0 outside the image are bytes of 0x80, which the
// tensors have around them, one pixel wide.
//
// Tensors:
//   codes     [C / 32][H + 2][W + 2][32 channels]
//   features  [H][W][16 bytes per 16 features], E3M4 codes, without a border
//   weights   [N / 32][K / 32][tap][32 outputs][32 inputs] s8, then per 32 outputs: scale, bias (f32) and offset (s32)
//
// Kernels, by KERNEL:
//   0 conv    3 x 3
//   1 mlp     1 x 1 to twice the channels, and 1 x 1 back with a residual. POOL: the largest of 2 x 2 pixels
//   2 last    1 x 1 to twice the channels, and 1 x 1 to the features of the finest level
//   3 head    1 x 1 to the features of 2 x 2 pixels
//   4 add     the coarser level, each pixel for 2 x 2, and the skip connection
//   5 around  the bytes of 0x80 around a tensor of codes
//
// The tensors lie in one buffer, where one that isn't needed any more makes room for another. So all of them are written and read as the same kind.

RWByteAddressBuffer result : register(u0);
RWByteAddressBuffer source : register(u1);
RWByteAddressBuffer other : register(u2); // add: the skip connection
ByteAddressBuffer weights : register(t0);

cbuffer Sizes : register(b0)
{
    uint2 size;       // of the pixels that are gone through
    uint inBlocks;    // of 32 channels
    uint outBlocks;
    uint firstTable;  // of scale, bias and offset, in bytes
    uint second;      // the second convolution's weights
    uint secondTable;
    float residual;
};

#ifdef WAVE
#define WAVES [WaveSize(WAVE)]
#else
#define WAVES
#endif
#ifndef CHANNELS
#define CHANNELS 96
#endif

uint codesAt(uint2 of, uint block, int2 at)
{
    return ((block * (of.y + 2u) + uint(at.y + 1)) * (of.x + 2u) + uint(at.x + 1)) * 32u;
}

int dot16(uint4 a, uint4 b, int sum)
{
    return dot4add_i8packed(a.w, b.w, dot4add_i8packed(a.z, b.z, dot4add_i8packed(a.y, b.y, dot4add_i8packed(a.x, b.x, sum))));
}

float scaled(int sum, float scale, float bias)
{
    precise float v = float(sum) * scale;
    v = v + bias;
    return v;
}

uint codeOf(float v)
{
    return uint(clamp(round(v), 0.0f, 255.0f)); // to the nearest even one, and the ReLU
}

// A value as 1 bit of sign, 3 of exponent and 4 of mantissa, in steps of 1/32 below 1
uint featureOf(float v)
{
    const float size = min(abs(v), 1984.0f);
    const uint shift = max(asuint(size) >> 23, 131u) - 131u;
    return shift * 16u + uint(round(size * asfloat((127u - shift) << 23))) + ((asuint(v) >> 31) << 7);
}

uint most(uint a, uint b)
{
    return max(a & 0xFFu, b & 0xFFu) | max(a & 0xFF00u, b & 0xFF00u) | max(a & 0xFF0000u, b & 0xFF0000u) | max(a & 0xFF000000u, b & 0xFF000000u);
}

#if KERNEL == 0
WAVES [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID, uint3 group : SV_GroupID)
{
    if (any(id.xy >= size))
        return;
    const uint table = firstTable + group.z * 384u;
    int sums[32];
    {
        [unroll] for (uint i = 0u; i < 8u; ++i)
        {
            const int4 start = asint(weights.Load4(table + 256u + i * 16u));
            sums[i * 4u] = start.x; sums[i * 4u + 1u] = start.y; sums[i * 4u + 2u] = start.z; sums[i * 4u + 3u] = start.w;
        }
    }
    uint at = group.z * inBlocks * 9u * 1024u;
    [loop] for (uint k = 0u; k < inBlocks; ++k)
        [loop] for (uint t = 0u; t < 9u; ++t)
        {
            const uint from = codesAt(size, k, int2(id.xy) + int2(int(t % 3u) - 1, int(t / 3u) - 1));
            const uint4 a = source.Load4(from), b = source.Load4(from + 16u);
            [unroll] for (uint o = 0u; o < 32u; ++o)
                sums[o] = dot16(b, weights.Load4(at + o * 32u + 16u), dot16(a, weights.Load4(at + o * 32u), sums[o]));
            at += 1024u;
        }
    uint codes[8];
    [unroll] for (uint i = 0u; i < 8u; ++i)
    {
        const float4 scale = asfloat(weights.Load4(table + i * 16u)), bias = asfloat(weights.Load4(table + 128u + i * 16u));
        codes[i] = 0u;
        [unroll] for (uint j = 0u; j < 4u; ++j)
            codes[i] |= codeOf(scaled(sums[i * 4u + j], scale[j], bias[j])) << (j * 8u);
        codes[i] ^= 0x80808080u;
    }
    const uint to = codesAt(size, group.z, id.xy);
    result.Store4(to, uint4(codes[0], codes[1], codes[2], codes[3]));
    result.Store4(to + 16u, uint4(codes[4], codes[5], codes[6], codes[7]));
}

#elif KERNEL == 1 || KERNEL == 2
#if KERNEL == 2
#define OUTPUTS 128
#else
#define OUTPUTS CHANNELS
#endif
#ifdef POOL
groupshared uint pooled[64][OUTPUTS / 4];
#endif
WAVES [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID, uint index : SV_GroupIndex)
{
    uint codes[OUTPUTS / 4];
    const bool inside = all(id.xy < size);
    [branch] if (inside)
    {
        uint4 has[CHANNELS / 16];
        {
            [unroll] for (uint i = 0u; i < CHANNELS / 16; ++i)
                has[i] = source.Load4(codesAt(size, i / 2u, id.xy) + (i & 1u) * 16u);
        }
        int sums[OUTPUTS];
        {
            [unroll] for (uint o = 0u; o < OUTPUTS; ++o)
                sums[o] = asint(weights.Load(secondTable + o / 32u * 384u + 256u + o % 32u * 4u));
        }
        // 32 of the channels in between at a time: they aren't stored
        [loop] for (uint k = 0u; k < CHANNELS / 16; ++k)
        {
            const uint table = firstTable + k * 384u, first = k * (CHANNELS / 32) * 1024u, next = second + k * 1024u;
            uint between[8];
            {
                [unroll] for (uint o = 0u; o < 32u; ++o)
                {
                    int sum = asint(weights.Load(table + 256u + o * 4u));
                    [unroll] for (uint i = 0u; i < CHANNELS / 16; ++i)
                        sum = dot16(has[i], weights.Load4(first + i / 2u * 1024u + o * 32u + (i & 1u) * 16u), sum);
                    const uint code = codeOf(scaled(sum, asfloat(weights.Load(table + o * 4u)), asfloat(weights.Load(table + 128u + o * 4u))));
                    between[o / 4u] = (o % 4u == 0u ? 0u : between[o / 4u]) | code << (o % 4u * 8u);
                }
            }
            {
                [unroll] for (uint i = 0u; i < 8u; ++i)
                    between[i] ^= 0x80808080u;
            }
            const uint4 a = uint4(between[0], between[1], between[2], between[3]), b = uint4(between[4], between[5], between[6], between[7]);
            [unroll] for (uint o = 0u; o < OUTPUTS; ++o)
            {
                const uint from = next + o / 32u * (CHANNELS / 16) * 1024u + o % 32u * 32u;
                sums[o] = dot16(b, weights.Load4(from + 16u), dot16(a, weights.Load4(from), sums[o]));
            }
        }
        [unroll] for (uint o = 0u; o < OUTPUTS; ++o)
        {
            const uint table = secondTable + o / 32u * 384u + o % 32u * 4u;
            precise float v = scaled(sums[o], asfloat(weights.Load(table)), asfloat(weights.Load(table + 128u)));
#if KERNEL == 2
            const uint code = featureOf(v);
#else
            v = v + float((has[o / 16u][o / 4u % 4u] ^ 0x80808080u) >> (o % 4u * 8u) & 0xFFu) * residual;
            const uint code = codeOf(v);
#endif
            codes[o / 4u] = (o % 4u == 0u ? 0u : codes[o / 4u]) | code << (o % 4u * 8u);
        }
    }
    else
    {
        [unroll] for (uint i = 0u; i < OUTPUTS / 4; ++i)
            codes[i] = 0u;
    }
#ifdef POOL
    {
        [unroll] for (uint i = 0u; i < OUTPUTS / 4; ++i)
            pooled[index][i] = codes[i];
    }
    GroupMemoryBarrierWithGroupSync();
    if (!inside || any(id.xy & 1u))
        return;
    [unroll] for (uint i = 0u; i < OUTPUTS / 16; ++i)
    {
        uint4 c;
        [unroll] for (uint j = 0u; j < 4u; ++j)
        {
            const uint n = i * 4u + j;
            c[j] = most(most(pooled[index][n], pooled[index + 1u][n]), most(pooled[index + 8u][n], pooled[index + 9u][n]));
        }
        result.Store4(codesAt(size / 2u, i / 2u, id.xy / 2u) + (i & 1u) * 16u, c ^ 0x80808080u);
    }
#elif KERNEL == 2
    // Output 4 c + 2 y + x is feature c of pixel (x, y) of the 2 x 2
    if (!inside)
        return;
    [unroll] for (uint p = 0u; p < 4u; ++p)
    {
        const uint to = ((id.y * 2u + (p >> 1u)) * size.x * 2u + id.x * 2u + (p & 1u)) * 32u;
        [unroll] for (uint half_ = 0u; half_ < 2u; ++half_)
        {
            uint4 f = 0u;
            [unroll] for (uint c = 0u; c < 16u; ++c)
                f[c / 4u] |= (codes[half_ * 16u + c] >> (p * 8u) & 0xFFu) << (c % 4u * 8u);
            result.Store4(to + half_ * 16u, f);
        }
    }
#else
    if (!inside)
        return;
    [unroll] for (uint i = 0u; i < OUTPUTS / 16; ++i)
        result.Store4(codesAt(size, i / 2u, id.xy) + (i & 1u) * 16u, uint4(codes[i * 4u], codes[i * 4u + 1u], codes[i * 4u + 2u], codes[i * 4u + 3u]) ^ 0x80808080u);
#endif
}

#elif KERNEL == 3
WAVES [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= size))
        return;
    int sums[64];
    {
        [unroll] for (uint o = 0u; o < 64u; ++o)
            sums[o] = asint(weights.Load(firstTable + o / 32u * 384u + 256u + o % 32u * 4u));
    }
    [loop] for (uint k = 0u; k < inBlocks; ++k)
    {
        const uint from = codesAt(size, k, id.xy);
        const uint4 a = source.Load4(from), b = source.Load4(from + 16u);
        [unroll] for (uint o = 0u; o < 64u; ++o)
        {
            const uint at = (o / 32u * inBlocks + k) * 1024u + o % 32u * 32u;
            sums[o] = dot16(b, weights.Load4(at + 16u), dot16(a, weights.Load4(at), sums[o]));
        }
    }
    [unroll] for (uint p = 0u; p < 4u; ++p)
    {
        uint4 f = 0u;
        [unroll] for (uint c = 0u; c < 16u; ++c)
        {
            const uint o = c * 4u + p, table = firstTable + o / 32u * 384u + o % 32u * 4u;
            f[c / 4u] |= featureOf(scaled(sums[o], asfloat(weights.Load(table)), asfloat(weights.Load(table + 128u)))) << (c % 4u * 8u);
        }
        result.Store4(((id.y * 2u + (p >> 1u)) * size.x * 2u + id.x * 2u + (p & 1u)) * 16u, f);
    }
}

#elif KERNEL == 4
// Sums of bytes, none above 255
uint4 added(uint4 a, uint4 b)
{
    uint4 low = (a & 0x00FF00FFu) + (b & 0x00FF00FFu), high = (a >> 8 & 0x00FF00FFu) + (b >> 8 & 0x00FF00FFu);
    const uint4 overLow = low & 0x01000100u, overHigh = high & 0x01000100u;
    low = (low | overLow - (overLow >> 8)) & 0x00FF00FFu;
    high = (high | overHigh - (overHigh >> 8)) & 0x00FF00FFu;
    return low | high << 8;
}

WAVES [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= size))
        return;
    const uint coarse = codesAt(size / 2u, id.z, id.xy / 2u), at = codesAt(size, id.z, id.xy);
    [unroll] for (uint i = 0u; i < 2u; ++i)
        result.Store4(at + i * 16u, added(source.Load4(coarse + i * 16u) ^ 0x80808080u, other.Load4(at + i * 16u) ^ 0x80808080u) ^ 0x80808080u);
}

#elif KERNEL == 5
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    const uint wide = size.x + 2u, high = size.y + 2u;
    if (id.x >= 2u * wide + 2u * high)
        return;
    const int2 at = id.x < 2u * wide ? int2(int(id.x % wide) - 1, id.x < wide ? -1 : int(size.y)) : int2(id.x - 2u * wide < high ? -1 : int(size.x), int((id.x - 2u * wide) % high) - 1);
    const uint to = codesAt(size, id.y, at);
    result.Store4(to, 0x80808080u);
    result.Store4(to + 16u, 0x80808080u);
}
#endif
