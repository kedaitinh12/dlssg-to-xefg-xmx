// Cleaner UI: learns the interface that the scene shows through, a map's or a dial's panel, from the real frames alone. What is
// shown there is through * scene + color, the same through and color in every frame. The scene is known: it is what the game's
// vector says was somewhere else in the frame before, where that had no interface, or one that is known and can be taken off. So
// from frame to frame both follow by least squares, over running means, for each cell of 4x4 pixels.
//
// Most of the scene fits as well, with a through of 1 and no color. Something is only a panel where the fit is good over a scene
// that changes, far better than the scene as it is, and takes a good part of it. What a car hides or an explosion lights up
// doesn't fit at all.
//
// Two passes, once per pair, by PASS. Each for every second group of 8x8 cells, as on a chessboard, the others with the next pair:
// 0: the means, and what follows from them
// 1: with the cells around: single ones don't count, holes are filled. For XeFGStillUi.hlsli

#ifndef PASS
#define PASS 0
#endif

RWByteAddressBuffer still : register(u0);

#if PASS == 0
#include "XeFGStemConstants.hlsli"
#else
cbuffer Constants : register(b0)
{
	uint2 size;
	uint turn;
};
#endif

// In words, behind XeFGStillUi.hlsl's: the hlsli's one for each cell, five of means and two from pass 0 to pass 1
uint Cells() { return ((size.x + 3) >> 2) * ((size.y + 3) >> 2); }
uint First() { return ((size.x + 15) >> 4) * ((size.y + 15) >> 4) * 20; }
uint PanelAt(uint cell) { return (First() + cell) << 2; }
uint MeansAt(uint cell) { return (First() + Cells() + cell * 5) << 2; }
uint FoundAt(uint cell) { return (First() + Cells() * 6 + cell * 2) << 2; }
uint Cell(uint2 id) { return ((size.x + 3) >> 2) * id.y + id.x; }

// Bits of pass 0's second word, over through in 16 bits
static const uint Good = 1 << 16, Stays = 1 << 17, Fills = 1 << 18, Holds = 1 << 19, Unsure = 1 << 20, Kept = 1 << 21;

#if PASS == 0
Texture2D<float4> previous : register(t2);
Texture2D<float4> next : register(t3);
Texture2D<float2> vectors : register(t4);
SamplerState linearClamp : register(s0);

static const float Moves = 4.0;               // pixels from which on the scene that comes says something
static const float Rate = 0.12;               // of a pair in the means
static const uint Needed = 6;                 // pairs
static const float Changes = 0.035 * 0.035;   // variance of the scene
static const float Left = 0.015 * 0.015, LeftOf = 0.04; // what the fit may leave, and as a part of the scene's variance
static const float Most = 0.75;               // through
static const float Apart = 0.05 * 0.05, Better = 16.0; // what the scene as it is has to leave, and how much more than the fit

float2 WayAt(float2 position)
{
	const int2 cell = clamp(int2(floor(texel * position * float2(vectorSize) + cellOffset)), 0, vectorSize - 1);
	return vectors.Load(int3(vectorBase + cell, 0)) * vectorScale * toOutput / (1.0 - time);
}

// The mean of 4x4 pixels around position
float3 Mean(Texture2D<float4> frame, float2 position, uint2 base, float2 frameTexel)
{
	const float2 at = (position + float2(base)) * frameTexel;
	return (frame.SampleLevel(linearClamp, at + float2(-1, -1) * frameTexel, 0).rgb + frame.SampleLevel(linearClamp, at + float2(1, -1) * frameTexel, 0).rgb +
		frame.SampleLevel(linearClamp, at + float2(-1, 1) * frameTexel, 0).rgb + frame.SampleLevel(linearClamp, at + float2(1, 1) * frameTexel, 0).rgb) * 0.25;
}

float Third(float3 v) { return dot(v, 1.0 / 3.0); }
float Largest(float3 v) { return max(max(v.x, v.y), v.z); }
uint Halves(float a, float b) { return f32tof16(a) | f32tof16(b) << 16; }

[RootSignature("RootConstants(num32BitConstants=51, b6), DescriptorTable(SRV(t2)), DescriptorTable(SRV(t3)), DescriptorTable(SRV(t4)), "
	"UAV(u0), StaticSampler(s0, filter=FILTER_MIN_MAG_MIP_LINEAR, addressU=TEXTURE_ADDRESS_CLAMP, addressV=TEXTURE_ADDRESS_CLAMP, "
	"addressW=TEXTURE_ADDRESS_CLAMP)")]
[numthreads(8, 8, 1)]
void main(uint3 group : SV_GroupID, uint3 thread : SV_GroupThreadID)
{
	const uint2 id = uint2((group.x * 2 + ((group.y + (sameSize >> 17)) & 1)) * 8 + thread.x, group.y * 8 + thread.y);
	if (any(id >= (size + 3) >> 2))
		return;

	const uint cell = Cell(id);
	const float2 at = float2(id * 4) + 2.0, way = WayAt(at), from = at + way;
	const float3 shown = Mean(next, at, nextBase, nextTexel);
	const uint own = still.Load(PanelAt(cell));
	const float more = max(float(sameSize >> 8 & 255) / 100.0, 1.0); // the tab's strength

	// The scene that comes here, without what it had over it
	bool comes = dot(way, way) > Moves * Moves && all(from >= 2.0) && all(from <= float2(size) - 2.0);
	float3 scene = 0;
	[branch] if (comes)
	{
		// Not from what moves otherwise and hides it
		const float2 differs = WayAt(from) - way;
		comes = dot(differs, differs) < 0.64 * dot(way, way);
		scene = Mean(previous, from, previousBase, previousTexel);

		const uint2 low = uint2(from - 1.9) >> 2, high = min(uint2(from + 1.9), size - 1) >> 2, middle = uint2(from) >> 2;
		const uint4 around = uint4(still.Load(PanelAt(Cell(low))), still.Load(PanelAt(Cell(uint2(high.x, low.y)))),
			still.Load(PanelAt(Cell(uint2(low.x, high.y)))), still.Load(PanelAt(Cell(high))));
		const uint4 through = around >> 24 & 127;
		// Hardly anything shows through some of it
		comes = comes && !any(and(through != 0, through < 33));

		const uint there = still.Load(PanelAt(Cell(middle))), much = there >> 24 & 127;
		if (much >= 33)
			scene = saturate((scene - float3(uint3(there, there >> 8, there >> 16) & 255) / 255.0) / ((float(much) - 1.0) / 126.0));
	}

	const uint means = MeansAt(cell);
	const uint4 words = still.Load4(means);
	const uint last = still.Load(means + 16);
	uint pairs = words.x & 65535;
	float ofScene = f16tof32(words.x >> 16), ofBoth = f16tof32(words.y), ofShown = f16tof32(words.y >> 16);
	float3 meanScene = float3(f16tof32(words.z), f16tof32(words.z >> 16), f16tof32(words.w));
	float3 meanShown = float3(f16tof32(words.w >> 16), f16tof32(last), f16tof32(last >> 16));

	[branch] if (comes)
	{
		const float share = max(Rate, 1.0 / float(pairs + 1));
		const float3 a = scene - meanScene, b = shown - meanShown;
		pairs = min(pairs + 1, 255);
		meanScene += share * a;
		meanShown += share * b;
		ofScene = (1.0 - share) * (ofScene + share * Third(a * a));
		ofBoth = (1.0 - share) * (ofBoth + share * Third(a * b));
		ofShown = (1.0 - share) * (ofShown + share * Third(b * b));
		still.Store4(means, uint4(pairs | f32tof16(ofScene) << 16, Halves(ofBoth, ofShown), Halves(meanScene.x, meanScene.y), Halves(meanScene.z, meanShown.x)));
		still.Store(means + 16, Halves(meanShown.y, meanShown.z));
	}

	const float through = saturate(ofBoth / max(ofScene, 1e-5));
	const float3 color = saturate(meanShown - through * meanScene), offset = meanShown - meanScene;
	const float left = max(ofShown - ofBoth * ofBoth / max(ofScene, 1e-5), 0.0), limit = max(Left, LeftOf * ofScene) * more;
	const float plain = ofShown - 2.0 * ofBoth + ofScene + Third(offset * offset);
	const bool known = (own >> 24 & 127) != 0, seen = pairs >= Needed;

	uint found = f32tof16(through);
	found |= seen && ofScene > Changes && left < limit && through < Most && plain > Apart && plain > Better * left ? Good : 0;
	found |= known && left < 4.0 * limit && through < Most + 0.05 && plain > 0.5 * Apart ? Stays : 0;
	found |= seen && left < 9.0 * limit && plain > 0.5 * Apart ? Fills : 0;

	// Whether what is shown now can be some scene behind it, or something else came there
	// Remembered longer than it is used: while the fit is worse, in smoke or a flash, it would only be put back in pieces
	found |= Largest(max(color - shown, shown - color - through)) < 0.06 && left < limit ? Holds : 0;
	// The scene as it is doesn't explain it either: left to XeFG, as what moves on a panel
	found |= seen && through < 0.85 && plain > 0.5 * Apart ? Unsure : 0;

	const uint3 bytes = uint3(color * 255.0 + 0.5);
	uint word = bytes.x | bytes.y << 8 | bytes.z << 16;
	// A hole that was filled hands on what it was filled with
	if (known && (found & Unsure) && !(found & (Good | Stays)))
	{
		word = own & 0xFFFFFF;
		found = (found & ~65535) | f32tof16((float(own >> 24 & 127) - 1.0) / 126.0) | Kept;
	}
	still.Store2(FoundAt(cell), uint2(word, found));
}
#else
// A cell's word, and the bit that says there's one
void Put(uint2 id, uint before, uint word)
{
	still.Store(PanelAt(Cell(id)), word);

	if ((before != 0) != (word != 0))
	{
		const uint at = ((((size.x + 15) >> 4) * (id.y >> 2) + (id.x >> 2)) << 4) + 8, bit = 1u << ((id.y & 3) * 4 + (id.x & 3));
		uint old;
		if (word)
			still.InterlockedOr(at, bit, old);
		else
			still.InterlockedAnd(at, ~bit, old);
	}
}

// Whether interface that stays is known close by (XeFGStillUi.hlsl's state of the pair before): a panel has lines or letters on it
// or around it. A lit wall or a road that fits as well has none
bool Anchored(uint2 id)
{
	const int2 cells = int2((size + 15) >> 4), at = int2(id >> 2);
	uint known = 0;
	for (int y = max(at.y - 2, 0); y <= min(at.y + 2, cells.y - 1); y++)
		for (int x = max(at.x - 2, 0); x <= min(at.x + 2, cells.x - 1); x++)
		{
			const uint2 quads = still.Load2((cells.x * cells.y * (4 + 4 * (turn ^ 1)) + (cells.x * y + x) * 4) << 2);
			known += countbits(quads.x) + countbits(quads.y);
		}
	return known >= 8;
}

[RootSignature("RootConstants(num32BitConstants=3, b0), UAV(u0)")]
[numthreads(8, 8, 1)]
void main(uint3 group : SV_GroupID, uint3 thread : SV_GroupThreadID)
{
	const uint2 id = uint2((group.x * 2 + ((group.y + turn) & 1)) * 8 + thread.x, group.y * 8 + thread.y);
	const uint2 cells = (size + 3) >> 2;
	if (any(id >= cells))
		return;

	const uint cell = Cell(id);
	const uint2 own = still.Load2(FoundAt(cell));
	const uint before = still.Load(PanelAt(cell));
	// Nearly everywhere: the scene
	if (before == 0 && !(own.y & (Good | Stays | Fills | Unsure | Kept)))
		return;

	[branch] if (!Anchored(id))
	{
		Put(id, before, 0);
		return;
	}

	const float through = f16tof32(own.y);
	uint good = 0, known = 0, beside8 = 0, panels = 0, hold = 0;
	float sum = 0, sum8 = 0;
	float3 color8 = 0;
	// The cells around that are the same panel, whose noise goes with the mean
	const float3 ownColor = float3(uint3(own.x, own.x >> 8, own.x >> 16) & 255) / 255.0;
	float4 alike = 0;
	float alikes = 0;

	[unroll] for (uint i = 0; i < 9; i++)
	{
		const int2 beside = int2(id) + int2(i % 3, i / 3) - 1;
		const uint2 words = all(beside >= 0) && all(beside < int2(cells)) ? still.Load2(FoundAt(Cell(uint2(max(beside, 0))))) : 0;
		const uint found = words.y;
		good += found & Good ? 1 : 0;
		known += found & (Good | Stays) ? 1 : 0;
		sum += found & (Good | Stays) ? f16tof32(found) : 0.0;
		panels += found & (Good | Stays | Kept) ? 1 : 0;
		hold += (found & (Good | Stays | Kept)) && (found & Holds) ? 1 : 0;

		const float4 there = float4(float3(uint3(words.x, words.x >> 8, words.x >> 16) & 255) / 255.0, f16tof32(found));
		const float4 differs = abs(there - float4(ownColor, through));
		if ((found & (Good | Stays | Kept)) && max(max(differs.x, differs.y), differs.z) < 0.05 && differs.w < 0.12)
		{
			alike += there;
			alikes++;
		}
		if (i != 4 && (found & (Good | Stays | Kept)) && there.w >= 0.26)
		{
			beside8++;
			sum8 += there.w;
			color8 += there.rgb;
		}
	}

	const bool is = ((own.y & Good) && good >= 5) || (own.y & Stays) ||
		((own.y & Fills) && known >= 4 && abs(sum / float(max(known, 1)) - through) < 0.15);
	// Whether it holds they say together, or it would come and go from cell to cell
	const bool together = hold * 4 >= panels * 3 && panels >= 4;

	// A hole in a panel, where something moved over it: as what is around. Five of eight, so that it doesn't grow outwards
	if (!is && (own.y & Unsure) && beside8 >= 5)
	{
		const uint3 bytes = uint3(color8 / float(beside8) * 255.0 + 0.5);
		Put(id, before, bytes.x | bytes.y << 8 | bytes.z << 16 | uint(1.5 + sum8 / float(beside8) * 126.0) << 24 | (together ? 1u << 31 : 0));
		return;
	}

	// Both of the pair's frames: the last pair said it for the first
	const bool holds = together && (before >> 31 || (before >> 24 & 127) == 0);
	// What hardly lets the scene through is only remembered, as what hides the scene. XeFGStillUi.hlsl finds it, by its detail
	const float4 mean = alikes > 0.0 ? alike / alikes : float4(ownColor, through);
	const uint3 rounded = uint3(mean.rgb * 255.0 + 0.5);
	const uint word = is ? rounded.x | rounded.y << 8 | rounded.z << 16 | uint(1.5 + saturate(mean.w) * 126.0) << 24 : 0;
	const bool clear = is && holds && mean.w >= 0.26;
	Put(id, before, clear ? word | 1u << 31 : is && mean.w >= 0.26 ? word : !is && (own.y & Unsure) ? 1u << 31 : word);
}
#endif
