// SPDX-License-Identifier: GPL-3.0-or-later
// From dlssg-to-xefg (src/shaders/XeFGFlowScale.hlsl, commit 39dcd73, FakeMichau, GPL-3.0), see NOTICE.md.
// Scales the flows XeFG's last flow upsample wrote, in place, from the middle frame's to those of the generated frame's
// time: what XeFGFlowUp.hlsl does as part of the upsample, for the network whose upsample is a CM kernel (model 17).
// flow.xy goes to the previous frame, flow.zw to the next one

#define RS "RootConstants(num32BitConstants=5, b0), UAV(u0)"

cbuffer Constants : register(b0)
{
	uint2 size;
	uint stride; // pixels
	float toPrevious;
	float toNext;
};

RWByteAddressBuffer flows : register(u0); // 4 halves per pixel

[RootSignature(RS)]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
	if (id.x >= size.x || id.y >= size.y)
		return;

	const uint at = (stride * id.y + id.x) << 3;
	const uint2 packed = flows.Load2(at);
	const float4 flow = float4(f16tof32(packed.x), f16tof32(packed.x >> 16), f16tof32(packed.y), f16tof32(packed.y >> 16)) *
		float4(toPrevious.xx, toNext.xx);
	const uint4 halves = f32tof16(flow);
	flows.Store2(at, uint2(halves.x | halves.y << 16, halves.z | halves.w << 16));
}
