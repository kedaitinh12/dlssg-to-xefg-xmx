// Cleaner UI, once per pair: the middle of the game's two images without interface (FrameGenerator's copies of it, as they are in the
// texture) for the blend (SharpBlend.hlsl's CENTRE), and where the real frames differ from them
//
// Three passes, by PASS. 0: that, by pixels. By tiles, 1: how much of a tile's interface is in its place in both frames, and how much
// there is again with the screen turned by 180 degrees, 2: from that whether it moves

#ifndef PASS
#define PASS 0
#endif

cbuffer Constants : register(b0)
{
	uint2 size;
	uint2 centreFrom;
	uint centreSide;
	uint format; // 0: 8 bits red first, 1: 8 bits blue first, 2: 10 bits
};

#if PASS == 0
ByteAddressBuffer olderBare : register(t0);
ByteAddressBuffer newerBare : register(t1);
Texture2D<float4> previous : register(t2);
Texture2D<float4> next : register(t3);
#endif
RWByteAddressBuffer still : register(u0);

#include "XeFGCentre.hlsli"

#if PASS == 0
groupshared uint count;
groupshared uint marks[4]; // the previous frame's two words, the next one's
groupshared uint4 texels[64]; // the previous frame and its image without interface, then the next one.s, and in bit 30 of x whether they differ

float3 Read(ByteAddressBuffer bare, uint2 p)
{
	const uint word = bare.Load((p.y * centreSide + p.x) << 2);
	if (format == 2)
		return Unpacked10(word);
	const float3 color = float3(word & 255, word >> 8 & 255, word >> 16 & 255) / 255.0;
	return format == 1 ? color.bgr : color;
}

uint Packed10(float3 color)
{
	const uint3 v = uint3(round(saturate(color) * 1023.0));
	return v.x | v.y << 10 | v.z << 20;
}

// How far the marked pixels stand out of the tile's others in the image without interface, against how they do in the real frame: the
// squared difference in parts of the latter's square, the larger one of the two frames. 0: as much, so what is there is in both.
// About 1 where it's really without. changes: how much the image without interface does from one frame to the other under them
float StandsOut(out float changes)
{
	float3 marked[4], others[4];
	changes = 0.0;
	uint i, k;
	[unroll] for (k = 0; k < 4; k++)
		marked[k] = others[k] = 0.0;
	[loop] for (i = 0; i < 64; i++)
	{
		const bool own = texels[i].x >> 30 & 1;
		[unroll] for (k = 0; k < 4; k++)
		{
			const float3 color = Unpacked10(texels[i][k]);
			marked[k] += own ? color : 0.0;
			others[k] += own ? 0.0 : color;
		}
		changes += own ? Largest(abs(Unpacked10(texels[i].y) - Unpacked10(texels[i].w))) / float(count) : 0.0;
	}

	float2 result;
	[unroll] for (k = 0; k < 2; k++)
	{
		const float3 shown = marked[k * 2] / float(count) - others[k * 2] / max(float(64 - count), 1.0);
		const float3 off = marked[k * 2 + 1] / float(count) - others[k * 2 + 1] / max(float(64 - count), 1.0) - shown;
		result[k] = dot(off, off) / max(dot(shown, shown), 1e-6);
	}
	return max(result.x, result.y);
}

[RootSignature("RootConstants(num32BitConstants=6, b0), DescriptorTable(SRV(t2)), DescriptorTable(SRV(t3)), SRV(t0), SRV(t1), UAV(u0)")]
[numthreads(8, 8, 1)]
void main(uint3 group : SV_GroupID, uint3 id : SV_DispatchThreadID, uint thread : SV_GroupIndex)
{
	if (thread == 0)
	{
		count = 0;
		marks[0] = marks[1] = marks[2] = marks[3] = 0;
	}
	GroupMemoryBarrierWithGroupSync();

	const float3 bare0 = Read(olderBare, id.xy), bare1 = Read(newerBare, id.xy);
	const int3 at = int3(centreFrom + id.xy, 0);
	const float3 shown0 = previous.Load(at).rgb, shown1 = next.Load(at).rgb;
	const bool differs0 = Largest(abs(shown0 - bare0)) > Apart, differs1 = Largest(abs(shown1 - bare1)) > Apart, differs = differs0 || differs1;
	if (differs)
		InterlockedAdd(count, 1);
	if (differs0)
		InterlockedOr(marks[thread >> 5], 1u << (thread & 31));
	if (differs1)
		InterlockedOr(marks[2 + (thread >> 5)], 1u << (thread & 31));
	texels[thread] = uint4(Packed10(shown0) | (differs ? 1u << 30 : 0), Packed10(bare0), Packed10(shown1), Packed10(bare1));

	const uint pixel = id.y * centreSide + id.x;
	still.Store((BareAt(0) + pixel) << 2, Packed10(bare0));
	still.Store((BareAt(1) + pixel) << 2, Packed10(bare1));
	GroupMemoryBarrierWithGroupSync();

	if (thread != 0)
		return;

	const uint index = group.y * (centreSide >> 3) + group.x, tile = (TilesAt() + index) << 2;
	still.Store4((MarksAt() + index * 4) << 2, uint4(marks[0], marks[1], marks[2], marks[3]));
	uint word = count;
	[branch] if (count != 0)
	{
		const uint pairs = still.Load(tile) >> 8 & 15, kept = pairs == Pairs ? Pairs : 0;
		float changes;
		const float off = StandsOut(changes);
		// All of it differs: nothing to tell by, as before. Interface in that image stays there, too
		word |= (changes >= 40.0 / 255.0 ? 0 : count == 64 ? kept : off < 0.25 ? min(pairs + 1, Pairs) : off < 0.5 ? kept : 0) << 8;
	}
	still.Store(tile, word);
}
#else
[RootSignature("RootConstants(num32BitConstants=6, b0), UAV(u0)")]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
	const int side = int(centreSide >> 3);
	if (any(int2(id.xy) >= side))
		return;

	const uint index = id.y * side + id.x;
	uint i;
#if PASS == 1
	const uint4 own = still.Load4((MarksAt() + index * 4) << 2);
	uint turned = 0;
	[branch] if (any(own != 0))
	{
		// The tile on the other side of the middle and those around it. The square is in the middle but for a pixel
		uint4 around[9];
		[unroll] for (i = 0; i < 9; i++)
		{
			const int2 at = side - 1 - int2(id.xy) + int2(i % 3, i / 3) - 1;
			around[i] = all(at >= 0) && all(at < side) ? still.Load4((MarksAt() + (at.y * side + at.x) * 4) << 2) : 0;
		}

		[unroll] for (uint frame = 0; frame < 2; frame++)
		{
			// Its eight rows and two more above and below, with two bits more to each side, each pixel grown by two
			uint rows[12];
			[unroll] for (i = 0; i < 12; i++)
			{
				const uint c = i < 2 ? 0 : i > 9 ? 6 : 3, y = (i + 6) & 7, word = frame * 2 + (y >> 2), shift = (y & 3) * 8;
				const uint row = (around[c][word] >> shift & 255) >> 6 | (around[c + 1][word] >> shift & 255) << 2 | (around[c + 2][word] >> shift & 3) << 10;
				rows[i] = row | row << 1 | row << 2 | row >> 1 | row >> 2;
			}

			uint2 grown = 0;
			[unroll] for (i = 0; i < 8; i++)
				grown[i >> 2] |= ((rows[i] | rows[i + 1] | rows[i + 2] | rows[i + 3] | rows[i + 4]) >> 2 & 255) << ((i & 3) * 8);
			// Turned by 180 degrees: its bits the other way around
			turned += countbits(own[frame * 2] & reversebits(grown.y)) + countbits(own[frame * 2 + 1] & reversebits(grown.x));
		}
	}

	const uint all4 = countbits(own.x) + countbits(own.y) + countbits(own.z) + countbits(own.w);
	still.Store((SumsAt() + index) << 2, all4 | (countbits(own.x & own.z) + countbits(own.y & own.w)) << 8 | turned << 16);
#else
	const uint tile = (TilesAt() + index) << 2, word = still.Load(tile);
	uint k;
	[branch] if (word & Count)
	{
		// With the tiles around it
		uint has = 0, stays = 0, turned = 0;
		[unroll] for (i = 0; i < 9; i++)
		{
			const int2 at = int2(id.xy) + int2(i % 3, i / 3) - 1;
			const uint sums = all(at >= 0) && all(at < side) ? still.Load((SumsAt() + at.y * side + at.x) << 2) : 0;
			has += sums & 255;
			stays += sums >> 8 & 255;
			turned += sums >> 16;
		}
		// Of both frames' pixels less than three of four are in both, and less than half are there again turned
		[branch] if (stays * 8 < has * 3 && turned * 2 < has)
		{
			// Not within two tiles of a crosshair or a hit marker: the tips of those aren't the same on both sides
			bool spared = false;
			[loop] for (k = 0; k < 25; k++)
			{
				const int2 at = int2(id.xy) + int2(k % 5, k / 5) - 2;
				const uint sums = all(at >= 0) && all(at < side) ? still.Load((SumsAt() + at.y * side + at.x) << 2) : 0;
				spared = spared || ((sums & 255) >= 8 && (sums >> 16) * 2 >= (sums & 255));
			}
			if (!spared)
				still.Store(tile, word | Moves);
		}
	}
#endif
}
#endif
