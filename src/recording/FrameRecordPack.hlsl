// SPDX-License-Identifier: GPL-3.0-or-later
//
// One of the textures that a game gives frame generation, packed without loss (Recording.h). A tile is 8 by 8 texels, a group takes 32 tiles beside each
// other. A texel is kept as what differs from what the texels to its left and above it let expect, or from the same texel of another texture, and every
// tile's channel with as many bits as its largest difference needs. Written by the description of the files, tools/ReadRecording.py reads them.

cbuffer Of : register(b0)
{
	uint2 size;    // in texels
	uint channels;
	uint kinds;    // a byte for each channel. The upper three bits: 0 a number from 0 to 1, 1 a half, 2 a float. The others: how many bits it has
	uint tables;   // in words from the frame's start: where each group's words are and how many
	uint begins;   // where the words of the groups begin
	uint room;     // how many words the frame can have
	uint against;  // 1: only what differs from the other texture is kept
	uint light;    // 1: the texture holds sRGB, the view gives light
};
Texture2D<float4> From : register(t0);
Texture2D<float4> Other : register(t1);
RWByteAddressBuffer Kept : register(u0); // the first word counts what the groups have taken

groupshared uint width[128];
groupshared uint place;

uint BitsOf(uint channel)
{
	const uint kind = kinds >> (8u * channel) & 255u;
	return kind >> 5 == 2u ? 32u : kind >> 5 == 1u ? 16u : kind & 31u;
}

// A whole number for a value, in the order of the values: small steps stay small
uint Code(float v, uint channel)
{
	const uint kind = (kinds >> (8u * channel) & 255u) >> 5;
	if (kind == 2u)
		return (asuint(v) & 0x80000000u) ? ~asuint(v) : asuint(v) | 0x80000000u;
	if (kind == 1u)
	{
		const uint raw = f32tof16(v);
		return (raw & 0x8000u) ? raw ^ 0xFFFFu : raw | 0x8000u;
	}
	if (light && channel < 3u)
		v = v <= 0.0031308f ? v * 12.92f : 1.055f * pow(abs(v), 1.0f / 2.4f) - 0.055f;
	return uint(saturate(v) * float((1u << BitsOf(channel)) - 1u) + 0.5f);
}

// Past the edge there is more of the last texel, before the first there is nothing
uint Value(int2 at, uint channel)
{
	return at.x < 0 ? 0u : Code(From.Load(int3(min(at, int2(size) - 1), 0))[channel], channel);
}

uint Difference(int2 at, uint channel)
{
	uint d = Value(at, channel);
	if (against)
		d -= Code(Other.Load(int3(min(at, int2(size) - 1), 0))[channel], channel);
	else
	{
		d -= Value(at - int2(1, 0), channel);
		if (at.y & 7)
			d -= Value(at - int2(0, 1), channel) - Value(at - int2(1, 1), channel);
	}
	const uint above = 32u - BitsOf(channel);
	const int s = asint(d << above) >> above;
	return asuint((s << 1) ^ (s >> 31));
}

#define ROOT "RootConstants(num32BitConstants = 9, b0), DescriptorTable(SRV(t0, numDescriptors = 2)), UAV(u0)"
[RootSignature(ROOT)]
[numthreads(128, 1, 1)]
void main(uint3 group : SV_GroupID, uint i : SV_GroupIndex)
{
	const uint2 tiles = (size + 7u) / 8u;
	const uint first = group.x * 32u, entries = min(32u, tiles.x - first) * channels, channel = i % channels;
	const int2 corner = int2((first + i / channels) * 8u, group.y * 8u);
	uint n, most = 0u;
	if (i < entries)
		[loop] for (n = 0u; n < 64u; ++n)
			most |= Difference(corner + int2(n & 7u, n >> 3), channel);
	width[i] = most ? firstbithigh(most) + 1u : 0u;
	GroupMemoryBarrierWithGroupSync();

	uint before = 0u, words = 0u;
	[loop] for (n = 0u; n < 128u; ++n)
	{
		if (n == i) before = words;
		words += width[n] * 2u;
	}
	const uint heads = (entries + 3u) / 4u, all = heads + words;
	if (i == 0u)
	{
		uint was;
		Kept.InterlockedAdd(0u, all, was);
		place = was;
	}
	GroupMemoryBarrierWithGroupSync();

	uint at = begins + place;
	if (at + all > room)
		return; // the count tells of it
	if (i == 0u)
		Kept.Store2((tables + 2u * (group.y * ((tiles.x + 31u) / 32u) + group.x)) * 4u, uint2(at, all));
	if (i < heads)
		Kept.Store((at + i) * 4u, width[i * 4u] | width[i * 4u + 1u] << 8 | width[i * 4u + 2u] << 16 | width[i * 4u + 3u] << 24);

	const uint bits = width[i];
	if (bits == 0u)
		return;
	at += heads + before;
	uint word = 0u, used = 0u;
	[loop] for (n = 0u; n < 64u; ++n)
	{
		const uint d = Difference(corner + int2(n & 7u, n >> 3), channel);
		word |= d << used;
		used += bits;
		if (used >= 32u)
		{
			Kept.Store(at++ * 4u, word);
			used -= 32u;
			word = used ? d >> (bits - used) : 0u;
		}
	}
}
