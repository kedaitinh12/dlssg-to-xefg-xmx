// Cleaner UI: finds the interface in the real frames, without any help of the game's. The interface has no motion vectors of its
// own, the game's are those of the scene behind it. So where it is a pixel is the same in both frames of a pair in its place, and
// another one where the vector says it was and will be. Only what stays in its place is found: whatever moves, a marker or a name
// over a car, is the network's as ever and gets its place in between.
//
// A plain or a repeating part of the scene can look like that too, but hardly has detail that stays, or twice in a row. So a quad
// of pixels has to show it in two pairs, with detail or next to what is known already, and is then known for as long as it stays
// the same. That also keeps what a slow scene or one of the same color doesn't tell.
//
// Three passes, once per pair, by PASS. All go by cells of 16x16 pixels, a bit for each of their 8x8 quads:
// 0: what the pair shows, for every second cell, as on a chessboard. The others have their turn with the next pair. That costs half,
//    which every second quad wouldn't: the pass waits for memory
// 1: what is known, from that and what was known before. The state goes from one plane to another, cells read their neighbours'
// 2: with a quad around it for the hlsli, whose warps are samples between pixels

#ifndef PASS
#define PASS 0
#endif
#ifndef VOTE
#define VOTE 2
#endif

RWByteAddressBuffer still : register(u0);

// Its planes, in words for each cell: the hlsli's 4, the state's twice 4 (known, shown by the last pair that moved), pass 0's 8
uint CellCount(uint2 cells) { return cells.x * cells.y; }
uint StateAt(uint2 cells, uint turn, uint cell) { return (CellCount(cells) * (4 + 4 * turn) + cell * 4) << 2; }
uint SeenAt(uint2 cells, uint cell) { return (CellCount(cells) * 12 + cell * 8) << 2; }

#if PASS == 0
#include "XeFGStemConstants.hlsli"

Texture2D<float4> previous : register(t2);
Texture2D<float4> next : register(t3);
Texture2D<float2> vectors : register(t4);
SamplerState linearClamp : register(s0);

static const float Moves = 1.5;         // pixels from one real frame to the next from which on the scene moves
static const float Differs = 0.06;      // along the motion, from which on it isn't the same
static const float Clearly = 3.0;       // how many times more than in its place
static const float Same = 4.0 / 255.0;  // in its place, up to which it stays
static const float Detail = 0.04;       // from a quad to the next one

// Bits of a quad: it shows interface, that has detail, it stays, it moves
static const uint Shows = 1, Detailed = 2, Stays = 4, Moving = 8;
groupshared uint seen[64], words[8]; // by quad, and 64 bits for each of those

// The mean of the quad around position
float3 Mean(Texture2D<float4> frame, float2 position, uint2 base, float2 frameTexel)
{
	return frame.SampleLevel(linearClamp, (position + float2(base)) * frameTexel, 0).rgb;
}

float Apart(float3 a, float3 b)
{
	const float3 differs = abs(a - b);
	return max(max(differs.x, differs.y), differs.z);
}

// From the next frame to the previous one, by the game's vector at position
float2 WayAt(float2 position)
{
	const int2 cell = clamp(int2(floor(texel * position * float2(vectorSize) + cellOffset)), 0, vectorSize - 1);
	return vectors.Load(int3(vectorBase + cell, 0)) * vectorScale * toOutput / (1.0 - time);
}

// Whether what is at position goes about along with way. A road in perspective does with a good part less
bool Along(float2 position, float2 way)
{
	const float2 differs = WayAt(position) - way;
	return dot(differs, differs) < 0.64 * dot(way, way);
}

bool Inside(float2 position) { return all(position >= 1.0) && all(position <= float2(size) - 1.0); }

[RootSignature("RootConstants(num32BitConstants=51, b6), DescriptorTable(SRV(t2)), DescriptorTable(SRV(t3)), DescriptorTable(SRV(t4)), "
	"UAV(u0), StaticSampler(s0, filter=FILTER_MIN_MAG_MIP_LINEAR, addressU=TEXTURE_ADDRESS_CLAMP, addressV=TEXTURE_ADDRESS_CLAMP, "
	"addressW=TEXTURE_ADDRESS_CLAMP)")]
[numthreads(8, 8, 1)]
void main(uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID, uint thread : SV_GroupIndex)
{
	const uint2 own = uint2(group.x * 2 + ((group.y + (sameSize >> 17)) & 1), group.y), id = own * 8 + local.xy;
	uint bits = 0, i;

	[branch] if (all(id * 2 < size))
	{
		const float2 at = float2(id * 2) + 1.0;
		const float2 way = WayAt(at);

		const float3 a = Mean(previous, at, previousBase, previousTexel), b = Mean(next, at, nextBase, nextTexel);
		const float here = Apart(a, b);
		// The tab's strength: over 100% it takes less to be interface
		const float more = max(float(sameSize >> 8 & 255) / 100.0, 1.0);
		bits = here < Same * more ? Stays : 0;

		[branch] if (dot(way, way) > Moves * Moves)
		{
			const float3 was = Mean(previous, at + way, previousBase, previousTexel), goes = Mean(next, at - way, nextBase, nextTexel);
			const bool wasInside = Inside(at + way), goesInside = Inside(at - way);
			const float back = wasInside ? Apart(b, was) : 1.0;
			// Along both ways, or a pixel of the scene whose vector ends on interface would look like it
			const float along = wasInside || goesInside ? min(back, goesInside ? Apart(a, goes) : 1.0) : 0.0;

			// What goes with the scene doesn't stay
			bits = Moving | (here > 1.5 / 255.0 && back < 0.5 * here ? 0 : bits);

			// Where a vector ends on something that moves otherwise, that hides the scene: what is behind a car differs along it too
			[branch] if (along * more > max(Differs, Clearly * here) &&
				(!wasInside || Along(at + way, way)) && (!goesInside || Along(at - way, way)))
			{
				const float3 right = Mean(next, at + float2(2, 0), nextBase, nextTexel), below = Mean(next, at + float2(0, 2), nextBase, nextTexel);
				bits |= Shows | Stays | (max(Apart(b, right), Apart(b, below)) * more > max(Detail, 4.0 * here) ? Detailed : 0);
			}
		}
	}

	seen[thread] = bits;
	GroupMemoryBarrierWithGroupSync();

	// A word by each of eight threads
	if (thread < 8)
	{
		uint word = 0;
		[unroll] for (i = 0; i < 32; i++)
			word |= (seen[(thread & 1) * 32 + i] >> (thread >> 1) & 1) << i;
		words[thread] = word;
	}
	GroupMemoryBarrierWithGroupSync();

	const uint2 cells = (size + 15) >> 4;
	if (thread != 0 || own.x >= cells.x)
		return;

	const uint to = SeenAt(cells, cells.x * own.y + own.x);
	still.Store4(to, uint4(words[0], words[1], words[2], words[3]));
	still.Store4(to + 16, uint4(words[4], words[5], words[6], words[7]));
}
#else
cbuffer Constants : register(b0)
{
	uint2 size;
	uint turn; // the state's plane that is written, 0 or 1
};

// The known quads of a cell and one more around them. Not those with less than two others next to them: interface comes in
// strokes and areas, single ones are the scene's
uint2 Grown(uint2 cells, uint plane, int2 id)
{
	uint2 known[9];
	uint rows[12], some[12], two[12], three[12], kept[12], i;

	[unroll] for (i = 0; i < 9; i++)
	{
		const int2 cell = id + int2(i % 3, i / 3) - 1;
		known[i] = all(cell >= 0) && all(cell < int2(cells)) ? still.Load2(StateAt(cells, plane, cells.x * max(cell.y, 0) + max(cell.x, 0))) : 0;
	}

	// The cell's eight rows and two more above and below, with two bits more to each side
	[unroll] for (i = 0; i < 12; i++)
	{
		const uint c = i < 2 ? 0 : i > 9 ? 6 : 3, y = (i + 6) & 7, shift = (y & 3) * 8;
		const uint left = known[c][y >> 2] >> shift & 255, own = known[c + 1][y >> 2] >> shift & 255, right = known[c + 2][y >> 2] >> shift & 255;
		const uint row = left >> 6 | own << 2 | (right & 3) << 10, before = row << 1, after = row >> 1;
		rows[i] = row;
		// Where at least so many of three side by side are
		some[i] = row | before | after;
		two[i] = (row & before) | (row & after) | (before & after);
		three[i] = row & before & after;
	}

	kept[0] = kept[11] = 0;
	[unroll] for (i = 1; i < 11; i++)
	{
		const uint a = some[i - 1], b = some[i], c = some[i + 1];
		const uint kept3 = rows[i] & (three[i - 1] | three[i] | three[i + 1] | (a & b & c) | (two[i - 1] & (b | c)) | (two[i] & (a | c)) | (two[i + 1] & (a | b)));
		kept[i] = kept3 | kept3 << 1 | kept3 >> 1;
	}

	uint2 result = 0;
	[unroll] for (i = 0; i < 8; i++)
		result[i >> 2] |= ((kept[i + 1] | kept[i + 2] | kept[i + 3]) >> 2 & 255) << ((i & 3) * 8);
	return result;
}

[RootSignature("RootConstants(num32BitConstants=3, b0), UAV(u0)")]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
	const uint2 cells = (size + 15) >> 4;
	if (any(id.xy >= cells))
		return;

	const uint cell = cells.x * id.y + id.x;
#if PASS == 1
	const uint4 before = still.Load4(StateAt(cells, turn ^ 1, cell));
	// Not its turn: it goes on to the other plane as it is
	[branch] if ((id.x ^ id.y ^ turn) & 1)
	{
		still.Store4(StateAt(cells, turn, cell), before);
		return;
	}
	const uint4 seen = still.Load4(SeenAt(cells, cell)), more = still.Load4(SeenAt(cells, cell) + 16);
	const uint2 shows = seen.xy & (seen.zw | Grown(cells, turn ^ 1, int2(id.xy)));
	// What doesn't move says nothing: as the pair before
	still.Store4(StateAt(cells, turn, cell), uint4((shows & before.zw) | (before.xy & more.xy), (shows & more.zw) | (before.zw & ~more.zw)));
#else
	still.Store2(cell << 4, Grown(cells, turn, int2(id.xy)));
#endif
}
#endif
