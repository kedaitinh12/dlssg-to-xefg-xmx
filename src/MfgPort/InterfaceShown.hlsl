// SPDX-License-Identifier: GPL-3.0-or-later
//
// What Cleaner UI takes for interface, in colors over the generated frame, for a screenshot in a bug report. Green: interface that stays as it is. Yellow:
// interface that changes or moves. Violet: what the game draws over the scene in both of its pictures, as the lines of a scope. All other pixels stay.
// After xefg-FakeMichau-tuned-by-Valarck's (v24 beta 2, commit 6bb4edb: src/shaders/tuned/TunedHudShow.comp, GPL-3.0), written anew for this mod's buffers:
// it runs with the root signature and the bindings of DeltaCompositionQuads.hlsl's compositions.
cbuffer ComposeQuadsParams : register(b0)
{
	uint4 unused0;
	uint4 source;    // origin of the two shown frames in zw
	uint4 origin;    // of the image
	uint4 limit;     // its size
	uint4 unused1;
	float4 unused2[8];
	uint barePitch;  // word 52, DeltaHudApart.hlsli
	uint bareFormat; // word 53
	uint unused3;
	uint by;         // word 55. 1: the mask, 2: pictures without the interface, of the game's or made
	uint4 unused4[2];
};
RWTexture2D<unorm float4> image : register(u0);
Texture2D<float4> shownA : register(t20); // of the older real frame
Texture2D<float4> shownB : register(t21);
ByteAddressBuffer listsRead : register(t32);
RWByteAddressBuffer hudMask : register(u13); // with 1
RWByteAddressBuffer bareA : register(u16);   // with 2
RWByteAddressBuffer bareB : register(u17);

#include "../../third_party/delta_fg/DeltaHudLists.hlsli"
#define BARE_LISTS listsRead
#include "../../third_party/delta_fg/DeltaHudApart.hlsli"

[numthreads(8, 8, 1)]
void main(uint2 p : SV_DispatchThreadID)
{
	if (any(p >= limit.xy))
		return;
	const float3 a = shownA.Load(int3(p + source.zw, 0)).xyz, b = shownB.Load(int3(p + source.zw, 0)).xyz;
	const float3 off = abs(a - b);
	bool stays = max(max(off.x, off.y), off.z) < 0.02f, interface_, drawn = false;
	if (by == 1u)
		interface_ = sampleUnorm2Bilinear(hudMask, (float2(p) + 0.5f) / float2(limit.xy), int2(limit.xy / 2u)).x > 0.3f;
	else
	{
		const float3 behindA = bareAt(bareA, int2(p)), behindB = bareAt(bareB, int2(p));
		const bool inA = apart(a, behindA), inB = apart(b, behindB);
		interface_ = inA || inB;
		stays = inA && inB && (stays || sameOver(b, behindB, a, behindA));
		const uint squares = listsRead.Load(drawnAt(int2(p / 16u)) * 4u), square = p.y / 4u % 4u * 4u + p.x / 4u % 4u;
		drawn = (squares >> (2u * square) & 3u) == 3u;
	}
	if (interface_ || drawn) // darker than white: in HDR10 that would be ten thousand nits
		image[origin.xy + p] = float4(lerp(b, interface_ ? stays ? float3(0.0f, 0.6f, 0.1f) : float3(0.65f, 0.55f, 0.0f) : float3(0.5f, 0.0f, 0.6f), 0.6f), 1.0f);
}
