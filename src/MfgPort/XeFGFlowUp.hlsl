// XeFG's last flow upsample (its 3892 byte shader), with the two flows it writes scaled.
//
// XeFG's flow nets give, for every 1/4 resolution pixel of the generated frame, the flow to the previous frame and the
// flow to the next one. This pass adds the refinement net's int8 residual, upsampled 2x, to the coarse net's flows.
// The nets take the frame's time as an input, but are only accurate at the times XeFG's own 2X to 4X use. Run at 0.5
// they give both flows of the middle frame, and motion that is linear between the two frames makes the flows of time
// t those times 2t and 2(1 - t).
//
// Same bindings and constants as XeFG's shader. Words 1 and 5 hold sizes it doesn't read, the scales go there: as
// floats XeFG's own values are denormals, which leave the flows as they are.

#ifdef __spirv__
// Vulkan (xvk): the 13 words are push constants, which DXC only takes on a global struct variable
struct Constants
{
	uint inStride;
	float toPrevious;
	uint2 inSize;
	uint outStride;
	float toNext;
	uint2 outSize;
	float2 coordScale;
	float2 upScale;
	uint flowStride;
};
[[vk::push_constant]] Constants constants;
#define inStride constants.inStride
#define toPrevious constants.toPrevious
#define inSize constants.inSize
#define outStride constants.outStride
#define toNext constants.toNext
#define outSize constants.outSize
#define coordScale constants.coordScale
#define upScale constants.upScale
#define flowStride constants.flowStride
#else
cbuffer Constants : register(b0)
{
	uint inStride;
	float toPrevious;
	uint2 inSize;
	uint outStride;
	float toNext;
	uint2 outSize;
	float2 coordScale;
	float2 upScale;
	uint flowStride;
};
#endif

ByteAddressBuffer residuals : register(t0); // 4 int8 per pixel
ByteAddressBuffer coarse : register(t1);    // 4 halves per pixel in 16 bytes, one row of padding above
RWByteAddressBuffer flows : register(u0);   // 4 halves per pixel

// int8 steps of the residual in flow units
static const float ResidualStep = 0.02735121175646782;

float4 Residual(int2 pixel)
{
	const uint2 p = min(uint2(max(pixel, 0)), inSize - 1);
	const uint packed = residuals.Load((inStride * p.y + p.x) << 2);
	return float4(int4(packed << 24, packed << 16, packed << 8, packed) >> 24);
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
	if (id.x >= outSize.x || id.y >= outSize.y)
		return;

	const float2 position = max(coordScale * (float2(id.xy) - (upScale - 1.0) * 0.5), 0.0);
	const float2 corner = floor(position);
	const float2 weight = position - corner;
	const int2 p = int2(corner);

	const float4 residual = lerp(lerp(Residual(p), Residual(p + int2(1, 0)), weight.x),
		lerp(Residual(p + int2(0, 1)), Residual(p + int2(1, 1)), weight.x), weight.y);

	const uint2 packed = coarse.Load2((flowStride * (id.y + 1) + id.x) << 4);
	float4 flow = float4(f16tof32(packed.x), f16tof32(packed.x >> 16), f16tof32(packed.y), f16tof32(packed.y >> 16)) +
		residual * ResidualStep;

	flow.xy *= toPrevious > 1e-6 ? toPrevious : 1.0;
	flow.zw *= toNext > 1e-6 ? toNext : 1.0;

	const uint4 halves = f32tof16(flow);
	flows.Store2((outStride * id.y + id.x) << 3, uint2(halves.x | halves.y << 16, halves.z | halves.w << 16));
}
