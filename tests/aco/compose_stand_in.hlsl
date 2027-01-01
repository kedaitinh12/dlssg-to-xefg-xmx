// SPDX-License-Identifier: GPL-3.0-or-later
//
// For aco_compose_test.cpp: in place of the U-Net's last step (STEP), of the composition after it (COMPOSITION) and of the kernel of aco_unet.bin that does both
// (BOTH), as sums of whole numbers for Windows' software renderer. What counts is that each reads what the real one reads: the network's buffer, the texture that
// the last step adds and the two frames. FILL is what comes before, with other numbers for each picture.

cbuffer Constants : register(b0) { uint4 K[12]; }; // of AcoUNetPolicy.h's LastPass, or ComposePass
RWByteAddressBuffer In : register(u8);

uint4 Net(uint2 p, uint4 skip, uint padded) { return (In.Load4(((p.y / 2 + 1) * padded + p.x / 2 + 1) * 16) + skip) & 1023; }
float4 Mix(uint4 net, float4 older, float4 newer) { return float4(((net + uint4(older * 1023 + 0.5) + uint4(newer * 1023 + 0.5)) & 1023).xyz / 1023.0, 1); }

#if defined(FILL)

[numthreads(64, 1, 1)]
void main(uint id : SV_DispatchThreadID)
{
	uint4 v = (id * 4 + uint4(0, 1, 2, 3) + K[0].x * 7919) * 2654435761u;
	In.Store4(id * 16, v ^ v >> 15);
}

#elif defined(STEP)

Texture2D<uint4> Skip : register(t0);
RWTexture2D<uint4> Made : register(u0);

[numthreads(8, 8, 1)]
void main(uint2 p : SV_DispatchThreadID)
{
	if (all(p < K[0].xy))
		Made[p] = Net(p, Skip[p], K[0].z);
}

#elif defined(COMPOSITION)

Texture2D<uint4> Made : register(t0);
Texture2D<float4> Older : register(t1);
Texture2D<float4> Newer : register(t2);
RWTexture2D<unorm float4> Picture : register(u0);

[numthreads(8, 8, 1)]
void main(uint2 p : SV_DispatchThreadID)
{
	Picture[p] = Mix(Made[p / 2], Older[p], Newer[p]);
}

#else // BOTH. K[11].w, 1: one pixel of 64 is another one, 2: it writes nothing

Texture2D<uint4> Skip : register(t0);
Texture2D<float4> Older : register(t1);
Texture2D<float4> Newer : register(t2);
RWTexture2D<unorm float4> Picture : register(u0);

[numthreads(8, 8, 1)]
void main(uint2 p : SV_DispatchThreadID)
{
	if (any(p >= K[2].zw) || K[11].w == 2)
		return;
	const float4 made = Mix(Net(p / 2, Skip[p / 2], K[1].z), Older[p], Newer[p]);
	Picture[p] = K[11].w == 1 && all(p % 8 == 0) ? 1 - made : made;
}

#endif
