// SPDX-License-Identifier: GPL-3.0-or-later
// Ported from upstream dlssg-to-xefg (https://github.com/FakeMichau/dlssg-to-xefg, GPL-3.0), see NOTICE.md.
// The game's 16-bit HDR colors (scRGB: linear, BT.709's primaries, 1 is 80 nits, negative outside of those primaries) in
// HDR10's encoding (BT.2020's primaries, PQ's curve, 10 bits), and back. XeFG takes no 16-bit colors: it gets HDR10 ones
// and the frames it generates come back through this. Real frames never do.
//
// PQ's 10 bits end at 10000 nits and at BT.2020's primaries, what is outside goes to the nearest value inside, and what
// isn't a number to 0. A code is just about visible in dark gradients, so the codes are dithered: by a pattern that
// stays where it is, and never by more than what lies between two codes, so a value that is a code keeps it.

#define RS "RootConstants(num32BitConstants=5, b0), DescriptorTable(SRV(t0), UAV(u0))"

cbuffer Constants : register(b0)
{
	uint2 size;
	uint2 base; // the frame's top left in its texture: the pattern starts there, the same in every input of a frame
	uint toPq;  // 0: from HDR10 to scRGB. 2: to HDR10 with the alpha kept, in its two bits, for UiBare.hlsl
};

Texture2D<float4> source : register(t0);
RWTexture2D<float4> target : register(u0);

static const float3x3 To2020 = {
	0.627403896, 0.329283038, 0.043313066,
	0.069097289, 0.919540395, 0.011362316,
	0.016391439, 0.088013308, 0.895595253 };
static const float3x3 To709 = {
	1.660491002, -0.587641139, -0.072849863,
	-0.124550475, 1.132899897, -0.008349422,
	-0.018150763, -0.100578898, 1.118729661 };

static const float PeakScRgb = 10000.0 / 80.0; // PQ's 1
static const float M1 = 0.1593017578125, M2 = 78.84375, C1 = 0.8359375, C2 = 18.8515625, C3 = 18.6875;

// saturate is also what turns NaN into 0
float3 ToPq(float3 color)
{
	const float3 v = pow(saturate(mul(To2020, color) / PeakScRgb), M1);
	return pow((C1 + C2 * v) / (1.0 + C3 * v), M2);
}

float3 FromPq(float3 pq)
{
	const float3 v = pow(pq, 1.0 / M2);
	return mul(To709, pow(max(v - C1, 0.0) / (C2 - C3 * v), 1.0 / M1)) * PeakScRgb;
}

// Interleaved gradient noise (Jimenez), 0 to 1
float Noise(uint2 pixel)
{
	return frac(52.9829189 * frac(dot(float2(pixel), float2(0.06711056, 0.00583715))));
}

[RootSignature(RS)]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
	if (any(id.xy >= size))
		return;

	const float4 texel = source.Load(int3(id.xy, 0));
	const float3 color = texel.rgb;

	// Not quite 0 to 1 of a code: rounding must not take black, or any other code, to the next one
	if (toPq)
		target[id.xy] = float4(floor(ToPq(color) * 1023.0 + lerp(0.005, 0.995, Noise(id.xy - base))) / 1023.0,
			toPq == 2 ? saturate(texel.a) : 1.0);
	else
		target[id.xy] = float4(FromPq(color), 1.0);
}
