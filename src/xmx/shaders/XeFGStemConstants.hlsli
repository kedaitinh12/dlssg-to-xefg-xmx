// SPDX-License-Identifier: GPL-3.0-or-later
// From dlssg-to-xefg (src/shaders/XeFGStemConstants.hlsli, commit 39dcd73, FakeMichau, GPL-3.0), see NOTICE.md.
// The root constants of XeFG's stem
cbuffer Constants : register(b6)
{
	uint2 previousBase, previousSize; // the two real frames in their textures
	uint2 nextBase, nextSize;
	uint2 size; // of the output
	float2 texel;
	int2 vectorSize;
	uint2 pad0;
	int2 splatSize;
	float2 vectorRatio; // the output's pixels to the motion vectors'
	float2 vectorScale, cellOffset;
	float2 pad1, toOutput; // the splat's vectors to output pixels
	uint2 clearFrom, clearTo; // half size pixels of the network's padding
	int2 vectorBase, depthBase;
	uint2 flowSize, flowOutput;
	float2 pad2, previousTexel;
	float2 nextTexel;
	uint flowWidth;
	float flowScale;
	uint pq; // the colors are HDR10's
	uint sameSize;
	float time;
};
