// SPDX-License-Identifier: GPL-3.0-or-later
// From dlssg-to-xefg (src/shaders/SharpBlend.hlsl, commit 39dcd73, FakeMichau, GPL-3.0), see NOTICE.md.
// XeFG's last pass (its 6032 byte shader) with the detail of moving textures kept: "Sharper motion" in the tab.
//
// XeFG's generated frame is a per pixel blend, with weights from its network, of the two real frames warped along its
// optical flow, the same two warped along the game's motion vectors, and the two as they are. Textures in motion lose
// detail there for three reasons:
// - each warp is one bilinear sample, which at half a pixel removes the finest detail altogether;
// - with motion vectors smaller than the output XeFG takes the vector of a diagonal neighbour where that is nearer to
//   the camera. On a road seen from a car that is every pixel, and in perspective the neighbour's motion is another
//   one: the two frames are moved apart by a good part of a pixel and then averaged;
// - on fine noise like asphalt the optical flow is more than a pixel off, and the network still gives it a share.
//
// Here the two warps along the motion vectors are sampled again, with Catmull-Rom's sharpness and the vector of the
// pixel that really lands here. Where they fit each other better than the other pairs do, and show the same picture but
// for the detail, they take over the others' shares. The network's weights and flows stay what they are.
//
// They don't where the network all but refuses the vectors' or the two frames show something else: that is a HUD's letters,
// a light or an edge over what moves behind it, and taking over left specks there (both from Valarck's fork).
//
// It runs in place of XeFG's pass and has to stay cheap:
// - a thread is a 2x2 quad, with one vector, one comparison and one read of the features (which are half size);
// - Catmull-Rom is a bilinear sample b plus f(1 - f) times what it differs from the mean of its neighbours a pixel to
//   each side, per axis. With one vector the quad's pixels share those: 12 samples instead of 20. They are also what
//   the two frames are compared by;
// - the vectors' colors come first and are blended to one per pixel, then the flow's and the unwarped go into that: few
//   registers, so many threads at once;
// - what the network gives no share isn't read, and quads that don't move, or have something next to them that moves
//   differently, are blended from XeFG's own warps: its choice of vectors is made for edges.
//
// HALF 1: colors in 16-bit floats, cheaper
// MAP 1: XeFG's own warps aren't in textures (XeFGStemMap.hlsl), it takes the ones it reads from the two frames, along the
// flow and the vectors of the motion map (XeFGMotionMap.hlsl)
// WHOLE 1: MAP, and the two frames are all of their textures: the sampler clamps
// CLEAN 1: "Cleaner UI", MAP and WHOLE, a second pass over the blend's output for games that give an image without interface
// (the HUD-less color) while the interface is interpolated with the scene. previous and next are those images: where there's
// interface in reach the scene is blended again without it, so that none is carried along, and the interface that is the same
// in both real frames goes over it in its place. What changes in its place, as a number, is as in the nearer real frame, since
// both would make another number (XeFGUiMask.hlsl's Stays). What moves stays as the network made it. The idea and how the
// interface is taken off what shows through it are from Valarck's fork.
// COUNT 1: CLEAN that writes no picture but counts the quads with interface in reach, for the tab's test
// GROUPED 1: see XeFGWarps.hlsli
// BUFFER 1: for model 17, whose blend is a CM kernel that also has the network's last layer in it: that is a pass before this one
// (XeFGLastLayer.hlsl), whose features are in a buffer. The head's weights are laid out for the CM kernel, and like the flows
// have views HLSL can't read them by, so all of them come by their addresses. Only for an interpolated interface, UI mode 0

#ifndef MAP
#define MAP 0
#endif
#ifndef WHOLE
#define WHOLE 0
#endif
#ifndef CLEAN
#define CLEAN 0
#endif
#ifndef COUNT
#define COUNT 0
#endif
#ifndef BUFFER
#define BUFFER 0
#endif

#if HALF
#define real half
#define real2 half2
#define real3 half3
#else
#define real float
#define real2 float2
#define real3 float3
#endif

cbuffer Constants : register(b0)
{
	uint2 size; // of the output
	int2 outBase;
	int2 previousBase, nextBase; // the two real frames in their textures
	int2 previousSize, nextSize;
	float2 previousTexel, nextTexel; // 1 / their textures' sizes
	int2 vectorSize, vectorBase;
	uint splatWidth, splatHeight;
	float2 vectorScale; // the game's vectors to splat cells, for the way from the generated frame to the next
	float2 cellSize;    // of the splat, in output pixels
	float2 cellOffset;
	float toPrevious;   // the way to the previous frame / the way to the next
	uint sameSize;      // the motion vectors have the output's size
#if BUFFER
	uint2 tile;         // XeFGCmWeights.hlsli's
	uint featureRow;    // of the features' buffer, in half size pixels: the picture can be smaller than the network's
	uint pad0;
	uint2 pad1;
	uint pad2;
#else
	int2 backBase, uiBase;
	int2 hudlessBase;
	uint uiMode;
#endif
#if MAP
	uint flowWidth;     // in this order none of the pairs lies across two of the buffer's vectors, where HLSL would pad
	uint2 flowSize, flowOutput;
	float2 texel;       // 1 / the output's size, XeFG's
	float flowScale;
	float time;
#else
	uint separate;      // next along the vectors is in warped3 (10-bit outputs), not in the others' alphas
#endif
};

SamplerState linearClamp : register(s0);
Texture2D<float4> previous : register(t0);
Texture2D<float4> next : register(t1);
Texture2D<float2> vectors : register(t2);
Texture2D<float> dither : register(t3);
#if BUFFER
RWByteAddressBuffer features : register(u3);
#else
Texture2D<uint4> features : register(t5);
#endif
#if MAP
ByteAddressBuffer flows : register(t6); // to the previous frame and to the next, half floats
RWByteAddressBuffer map : register(u1);
#else
ByteAddressBuffer splat : register(t4); // XeFG's: the vector that lands on a cell, x of all cells and then y, 0: none
Texture2D<float4> warped0 : register(t6);     // previous along the flow, alpha: red of next along the vectors
Texture2D<float4> warped1 : register(t7);     // next along the flow, alpha: green
Texture2D<float4> warped2 : register(t8);     // previous along the vectors, alpha: blue
Texture2D<float4> warped3 : register(t15);
#endif
#if BUFFER
ByteAddressBuffer weights : register(t9);
ByteAddressBuffer scales : register(t10);
ByteAddressBuffer biases : register(t11);
#include "XeFGCmWeights.hlsli"
#else
StructuredBuffer<uint4> weights : register(t9);
StructuredBuffer<float4> scales : register(t10);
StructuredBuffer<float4> biases : register(t11);
#endif
#if CLEAN
Texture2D<float4> shown0 : register(t12); // the two real frames as they are shown
Texture2D<float4> shown1 : register(t13);
RWByteAddressBuffer mask : register(u2);  // XeFGUiMask.hlsl's
#elif !BUFFER
Texture2D<float4> hudless : register(t12);
Texture2D<float4> ui : register(t13);
Texture2D<float4> back : register(t14);
#endif
RWTexture2D<float4> output : register(u0);
#if COUNT
RWByteAddressBuffer counts : register(u3); // since ever: quads, and with interface in reach
#define OUTPUT "UAV(u3), "
#else
#define OUTPUT "DescriptorTable(UAV(u0)), "
#endif

#define TABLE(r) "DescriptorTable(SRV(" #r ")), "
#define SAMPLER "StaticSampler(s0, filter=FILTER_MIN_MAG_MIP_LINEAR, addressU=TEXTURE_ADDRESS_CLAMP, " \
	"addressV=TEXTURE_ADDRESS_CLAMP, addressW=TEXTURE_ADDRESS_CLAMP)"
#if CLEAN
#define RS "RootConstants(num32BitConstants=46, b0), " TABLE(t0) TABLE(t1) TABLE(t2) TABLE(t3) TABLE(t5) TABLE(t6) \
	TABLE(t9) TABLE(t10) TABLE(t11) TABLE(t12) TABLE(t13) OUTPUT "UAV(u1), UAV(u2), " SAMPLER
#elif BUFFER
#define HEAD "UAV(u3), SRV(t9), SRV(t10), SRV(t11), " TABLE(t0) TABLE(t1) TABLE(t2) TABLE(t3) "DescriptorTable(UAV(u0)), "
#if MAP
#define RS "RootConstants(num32BitConstants=46, b0), " HEAD "SRV(t6), UAV(u1), " SAMPLER
#else
#define RS "RootConstants(num32BitConstants=38, b0), " HEAD TABLE(t4) TABLE(t6) TABLE(t7) TABLE(t8) TABLE(t15) SAMPLER
#endif
#elif MAP
#define RS "RootConstants(num32BitConstants=46, b0), " TABLE(t0) TABLE(t1) TABLE(t2) TABLE(t3) TABLE(t5) TABLE(t6) \
	TABLE(t9) TABLE(t10) TABLE(t11) TABLE(t12) TABLE(t13) TABLE(t14) "DescriptorTable(UAV(u0)), UAV(u1), " SAMPLER
#else
#define RS "RootConstants(num32BitConstants=38, b0), " TABLE(t0) TABLE(t1) TABLE(t2) TABLE(t3) TABLE(t4) TABLE(t5) \
	TABLE(t6) TABLE(t7) TABLE(t8) TABLE(t9) TABLE(t10) TABLE(t11) TABLE(t12) TABLE(t13) TABLE(t14) TABLE(t15) \
	"DescriptorTable(UAV(u0)), " SAMPLER
#endif

// The blend's weights, in the order of XeFG's: previous among the vectors' warps, the vectors' among all warps, previous
// among the flow's, previous among the unwarped, the warps among everything
enum { VectorsPrevious, Vectors, FlowPrevious, StillPrevious, Warps };

static const float Sharpness = 1.5;        // times f(1 - f), 1 is Catmull-Rom
static const float Still = 0.25;           // output pixels between the real frames up to which nothing moves
static const real Used = 0.95;             // a share from which on the rest isn't read
static const float Noise = 12.0 / 65025.0; // squared difference of two pixels that are the same
static const float Coarse = 16.0 / 255.0;  // difference of two pairs' means up to which only their detail differs
static const float RefusedLow = 0.05, RefusedHigh = 0.2; // the vectors' share from and by which they can take over
static const float ApartLow = 0.15, ApartHigh = 0.3;     // the frames' largest difference up to which they do
static const float3 Luma = float3(0.299, 0.587, 0.114);

#include "Alike.hlsli"

#if MAP
#define toOutput cellSize
#include "XeFGWarps.hlsli"
#else
// XeFG's textures: previous (0) and next (1) along the flow, and along the vectors
void AlongFlow(uint2 corner, out float3 flow0[4], out float3 flow1[4])
{
	[unroll] for (uint i = 0; i < 4; i++)
	{
		const int3 p = int3(corner | uint2(i & 1, i >> 1), 0);
		flow0[i] = warped0.Load(p).rgb;
		flow1[i] = warped1.Load(p).rgb;
	}
}

void AlongVectors(uint2 corner, out float3 moved0[4], out float3 moved1[4])
{
	[unroll] for (uint i = 0; i < 4; i++)
	{
		const int3 p = int3(corner | uint2(i & 1, i >> 1), 0);
		const float4 c = warped2.Load(p);
		moved0[i] = c.rgb;

		[branch] if (separate)
			moved1[i] = warped3.Load(p).rgb;
		else
			moved1[i] = float3(warped0.Load(p).a, warped1.Load(p).a, c.a);
	}
}

float2 Cell(uint x, uint y) { return float2(f16tof32(x), f16tof32(y)); }
#endif

// The quad's motion to the next frame in splat cells. edge: something that moves differently is next to it, or nothing
// lands here
float2 Motion(int2 corner, out bool edge)
{
#if !MAP
	const float2 texel = 1.0 / float2(size);
#endif
	const float2 middle = float2(corner) + 1.0;
	const float2 position = middle * texel * float2(vectorSize) + cellOffset;
	const int2 cell = clamp(int2(floor(position)), 0, vectorSize - 1);
#if MAP
	const uint own = map.Load((MapPlane() + MapAt(cell)) << 2);
	edge = own == Edge;

	// Its pixels go by the vectors XeFG picks
	[branch] if (edge)
		return 0;

	float2 motion = Unpacked(own);
	bool hole = false;
#else
	const uint plane = splatWidth * splatHeight;
	uint x, y;

	[branch] if (sameSize)
	{
		const uint at = splatWidth * corner.y + corner.x;
		const uint4 xs = uint4(splat.Load2(at << 2), splat.Load2((at + splatWidth) << 2));
		const uint4 ys = uint4(splat.Load2((at + plane) << 2), splat.Load2((at + plane + splatWidth) << 2));
		const float4 dx = f16tof32(xs) - f16tof32(xs.x), dy = f16tof32(ys) - f16tof32(ys.x);
		const float limit = Alike(Cell(xs.x, ys.x) * cellSize);
		edge = any(dx * dx + dy * dy > limit * limit) || any(xs == 0);
		x = xs.x;
		y = ys.x;
	}
	else
	{
		const uint at = splatWidth * cell.y + cell.x;
		x = splat.Load(at << 2);
		y = splat.Load((at + plane) << 2);
		// The cells XeFG picks from
		const uint4 around = splatWidth * uint4(max(cell.yy - 1, 0), min(cell.yy + 1, vectorSize.yy - 1)) +
			uint4(max(cell.x - 1, 0), min(cell.x + 1, vectorSize.x - 1), max(cell.x - 1, 0), min(cell.x + 1, vectorSize.x - 1));
		const uint4 xs = uint4(splat.Load(around.x << 2), splat.Load(around.y << 2), splat.Load(around.z << 2),
			splat.Load(around.w << 2));
		const uint4 ys = uint4(splat.Load((around.x + plane) << 2), splat.Load((around.y + plane) << 2),
			splat.Load((around.z + plane) << 2), splat.Load((around.w + plane) << 2));
		edge = x == 0 || any(xs == 0) || Unlike(xs, ys, Cell(x, y), cellSize);
	}

	float2 motion = Cell(x, y);
	bool hole = x == 0;
#endif

	if (!hole)
	{
		// Towards the frame's border XeFG goes from the splat to the cell's own vector, dithered
		const float2 landing = abs((middle - cellSize * motion) * 2.0 * texel - 1.0);
		const float border = max(landing.x, landing.y);

		[branch] if (border > 0.9)
		{
			const float2 here = abs(middle * 2.0 * texel - 1.0);
			const float fade = saturate((max(here.x, here.y) - 0.8) * 5.0 + 0.25) * 0.099;
			hole = 1.0 - saturate((border - 0.9 - fade) / (0.1 - fade)) < dither.Load(int3(corner & 30, 0));
		}
	}

	if (hole)
		motion = vectors.Load(int3(vectorBase + cell, 0)) * vectorScale;

	// The splat's vector is that of a pixel that lands near here. The one that lands exactly here started at
	// position - motion: the vectors there, of the texels that move about the same, so nothing comes from across an edge
	uint2 texels;
	vectors.GetDimensions(texels.x, texels.y);
	const float2 start = position - motion - 0.5, f = frac(start);
	const float2 at = (clamp(floor(start), 0.0, float2(vectorSize - 2)) + float2(vectorBase) + 1.0) / float2(texels);
	const float4 x4 = vectors.GatherRed(linearClamp, at) * vectorScale.x;
	const float4 y4 = vectors.GatherGreen(linearClamp, at) * vectorScale.y;
	const float4 dx = (x4 - motion.x) * cellSize.x, dy = (y4 - motion.y) * cellSize.y;
	const float limit = Alike(motion * cellSize);
	const float4 share = float4(1 - f.x, f.x, f.x, 1 - f.x) * float4(f.y, f.y, 1 - f.y, 1 - f.y) *
		(dx * dx + dy * dy < limit * limit);
	const float total = dot(share, 1.0);

	edge = edge || total < 0.999;
	return total > 0.05 ? float2(dot(x4, share), dot(y4, share)) / total : motion;
}

// The samples of a moved quad and the ones next to it: 4x4 without the corners
struct Quad
{
	real3 samples[4][4];
	real2 sharpen;
};

bool Corner(uint x, uint y) { return (x == 0 || x == 3) && (y == 0 || y == 3); }

Quad Warp(Texture2D<float4> frame, float2 position, int2 base, int2 extent, float2 texel)
{
	const float2 low = (float2(base) + 0.5001) * texel, high = (float2(base + extent) - 0.5001) * texel;
	const float2 uv = position * texel, f = frac(position - 0.5);
	float4 x = uv.x + float4(-1, 0, 1, 2) * texel.x, y = uv.y + float4(-1, 0, 1, 2) * texel.y;
#if !WHOLE
	x = clamp(x, low.x, high.x);
	y = clamp(y, low.y, high.y);
#endif

	Quad quad;
	quad.sharpen = real2(Sharpness * f * (1.0 - f));

	[unroll] for (uint j = 0; j < 4; j++)
		[unroll] for (uint i = 0; i < 4; i++)
			quad.samples[j][i] = Corner(i, j) ? real3(0, 0, 0)
				: real3(frame.SampleLevel(linearClamp, float2(x[i], y[j]), 0).rgb);

	return quad;
}

// Pixel (x, y) of the quad, sharpened as far as its neighbours' range and a quarter more. mean: with its neighbours
real3 Sharp(Quad quad, uint x, uint y, out real3 mean)
{
	const real3 c = quad.samples[y + 1][x + 1];
	const real3 l = quad.samples[y + 1][x], r = quad.samples[y + 1][x + 2];
	const real3 u = quad.samples[y][x + 1], d = quad.samples[y + 2][x + 1];
	const real3 row = l + r, column = u + d;
	const real3 low = min(c, min(min(l, r), min(u, d))), high = max(c, max(max(l, r), max(u, d)));
	const real3 margin = real(0.25) * (high - low);

	mean = (c + row + column) * real(0.2);
	return clamp(c + quad.sharpen.x * (c - real(0.5) * row) + quad.sharpen.y * (c - real(0.5) * column), low - margin,
		high + margin);
}

// The network's last layer: weight k of the quad's pixel i
real Weight(uint4 feature, uint i, uint k)
{
#if BUFFER
	const uint block = k >> 2, o = k & 3;
	const uint4 g = uint4(weights.Load4(Offset(block, 0, o, tile))[i], weights.Load4(Offset(block, 1, o, tile))[i],
		weights.Load4(Offset(block, 2, o, tile))[i], weights.Load4(Offset(block, 3, o, tile))[i]);
#else
	const uint4 g = weights[i + 4 * k];
#endif
	const int sum = dot4add_i8packed(feature.w, g.w, dot4add_i8packed(feature.z, g.z,
		dot4add_i8packed(feature.y, g.y, dot4add_i8packed(feature.x, g.x, 0))));
#if BUFFER
	return real(1.0 / (1.0 + exp(-(float(sum) * asfloat(scales.Load4(k << 4))[i] + asfloat(biases.Load4(k << 4))[i]))));
#else
	return real(1.0 / (1.0 + exp(-(float(sum) * scales[k][i] + biases[k][i]))));
#endif
}

float Smooth(float x) { x = saturate(x); return x * x * (3.0 - 2.0 * x); }

#if CLEAN
#include "UiApart.hlsli"

float Most(float3 v) { return max(max(v.x, v.y), v.z); }
float Least(float3 v) { return min(min(v.x, v.y), v.z); }
float Linear(float from, float to, float x) { return saturate((x - from) / (to - from)); }

// The bits of the cells within 8 pixels of position, a word
uint UiNear(float2 position)
{
	const uint2 cells = (size + 7) / 8, cell = uint2(clamp(int2(position), 0, int2(size) - 1)) / 8;
	return mask.Load((cells.x * (cells.y + cell.y) + cell.x) << 2);
}

static const uint Stays = 8;  // XeFGUiMask.hlsl's: what differs changes in its place

// Whether what a warp finds in a frame at position is interface that goes along with the scene, a name over a car: the other
// frame has none there. bit: the other frame's
bool Follows(Texture2D<float4> shown, Texture2D<float4> bare, float2 position, float2 frameTexel, uint bit)
{
	// Clearly, or what hardly differs would come and go from quad to quad
	return Most(abs(shown.SampleLevel(linearClamp, position * frameTexel, 0).rgb - bare.SampleLevel(linearClamp, position * frameTexel, 0).rgb)) > 0.05 &&
		!(UiNear(position) & (bit | Stays));
}

// The most of the scene that can show through the interface: what it adds is neither less than nothing nor more than it hides
float Through(float3 shown, float3 bare)
{
	return min(Least(shown / max(bare, 0.002)), Least((1.0 - shown) / max(1.0 - bare, 0.002)));
}

// Interface that both frames have at a pixel over the scene of the generated one, through: how much of what is behind shows.
// alike: how far it's the same in both
float3 Over(float3 shownA, float3 bareA, float3 shownB, float3 bareB, float3 scene, float through, out float alike)
{
	const float3 overA = shownA - through * bareA, overB = shownB - through * bareB;
	const float off = lerp(0.15, 1.0, Linear(0.0, 0.06, Most(abs(bareB - bareA))));
	alike = Linear(0.12 * off, 0.04 * off, Most(abs(overA - overB)));
	// As it is in the frame whose scene is more like this one there
	const float3 farA = scene - bareA, farB = scene - bareB;
	const float a = dot(farA, farA) + 1e-5, b = dot(farB, farB) + 1e-5;
	return saturate(lerp(overA, overB, a / (a + b)) + through * scene);
}

// How much of what is behind shows through the interface of one frame, by the detail of a quad: how much of what changes from a
// pixel to the next does so in the shown frame too
float ThroughOne(float3 shown[4], float3 bare[4], float top)
{
	const float3 meanShown = (shown[0] + shown[1] + shown[2] + shown[3]) / 4.0, meanBare = (bare[0] + bare[1] + bare[2] + bare[3]) / 4.0;
	float product = 0, square = 0;
	[unroll] for (uint i = 0; i < 4; i++)
	{
		product += dot(shown[i] - meanShown, bare[i] - meanBare);
		square += dot(bare[i] - meanBare, bare[i] - meanBare);
	}
	return clamp((top * 0.0004 + product) / (0.0004 + square), 0.0, top);
}
#endif

#if !CLEAN && !BUFFER
// XeFG's UI modes
float3 WithUi(float3 color, int2 p)
{
	if (uiMode == 2)
		return lerp(color, back.Load(int3(p + backBase, 0)).rgb, Smooth(ui.Load(int3(p + uiBase, 0)).a * 10.0));

	if (uiMode == 3)
	{
		const float4 over = ui.Load(int3(p + uiBase, 0));
		return color * (1.0 - over.a) + over.rgb;
	}

	if (uiMode == 4 || uiMode == 5)
	{
		float3 scene = hudless.Load(int3(p + hudlessBase, 0)).rgb;
		const float3 shown = back.Load(int3(p + backBase, 0)).rgb;

		if (uiMode == 5)
		{
			const float4 over = ui.Load(int3(p + uiBase, 0));
			scene = scene * (1.0 - over.a) + over.rgb;
			color = color * (1.0 - over.a) + over.rgb;
		}

		return shown + (1.0 - Smooth(length(scene - shown) * 20.0)) * (color - scene);
	}

	return color;
}
#endif

[RootSignature(RS)]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
	const int2 corner = id.xy * 2;

	if (any(uint2(corner) >= size))
		return;

#if CLEAN
	// Most quads have no interface in reach of what the blend took
	// by its middle's motion and the nearest texel of the flow
	const float2 at = float2(corner) + 1.0;
	const uint cell = MapAt(clamp(int2(floor(texel * at * float2(vectorSize) + cellOffset)), -1, vectorSize));
	const uint code = map.Load(cell << 2);
	float2 picked = Unpacked(code);

	[branch] if (int(code) >= int(Hole))
	{
		const uint2 more = map.Load2((2 * (MapPlane() + cell)) << 2);
		picked = code == Hole ? asfloat(more) : Unpacked(more.x);
	}

	const uint2 texelOf = min(uint2(float2(flowSize - 1) / float2(flowOutput - 1) * at), flowSize - 1);
	const float4 took = float4(at + toPrevious * picked * toOutput, at - picked * toOutput);
	const float4 tookFlow = at.xyxy + flowScale * Flow(texelOf.x, texelOf.y);

#if COUNT
	const uint2 quads = (size + 1) / 2;
	if (all(id.xy == 0))
		counts.InterlockedAdd(0, quads.x * quads.y);
#endif
	[branch] if (!(UiNear(at) | UiNear(took.xy) | UiNear(took.zw) | UiNear(tookFlow.xy) | UiNear(tookFlow.zw)))
		return;
#if COUNT
	counts.InterlockedAdd(4, 1);
	return;
#endif
#endif
	bool edge;
	const float2 motion = Motion(corner, edge) * cellSize;
	// Whether to warp again
	const bool moves = dot(motion, motion) * (1.0 + toPrevious) * (1.0 + toPrevious) > Still * Still && !edge;

#if BUFFER
	const uint4 feature = features.Load4((featureRow * id.y + id.x) << 4);
#else
	const uint4 feature = features.Load(int3(id.xy, 0));
#endif
	real w[4][3]; // VectorsPrevious, Vectors, Warps
	uint i, k;

	[unroll] for (i = 0; i < 4; i++)
	{
		w[i][0] = Weight(feature, i, VectorsPrevious);
		w[i][1] = Weight(feature, i, Vectors);
		w[i][2] = Weight(feature, i, Warps);
	}

	const bool flowUsed = !moves || min(min(w[0][1], w[1][1]), min(w[2][1], w[3][1])) < Used;
	const bool stillUsed = !moves || min(min(w[0][2], w[1][2]), min(w[2][2], w[3][2])) < Used;

	// The pixels' colors, first of the vectors' warps alone
	real3 color[4];
	float3 movedMean = 0;
	// The difference between the vectors' two, mean of the squares and the largest
	float movedError = 0, largest = 0;

	[branch] if (!moves)
	{
		float3 moved0[4], moved1[4];
#if MAP
		float2 motions[4];
		Picked(corner, motions);
		AlongVectors(corner, motions, moved0, moved1);
#else
		AlongVectors(corner, moved0, moved1);
#endif
		[unroll] for (i = 0; i < 4; i++)
		{
			color[i] = lerp(real3(moved1[i]), real3(moved0[i]), w[i][0]);
#if CLEAN
			movedError += dot(moved0[i] - moved1[i], moved0[i] - moved1[i]) / 4.0;
#endif
		}
	}
	else
	{
		const Quad quad0 = Warp(previous, float2(corner + previousBase) + 0.5 + motion * toPrevious, previousBase,
			previousSize, previousTexel);
		const Quad quad1 = Warp(next, float2(corner + nextBase) + 0.5 - motion, nextBase, nextSize, nextTexel);
		// In 32 bits, the sums of squares are small
		float sum0 = 0, sum1 = 0, square0 = 0, square1 = 0, product = 0;

		[unroll] for (i = 0; i < 4; i++)
			[unroll] for (k = 0; k < 4; k++)
				if (!Corner(k, i))
				{
					const real luma0 = dot(quad0.samples[i][k], real3(Luma)), luma1 = dot(quad1.samples[i][k], real3(Luma));
					sum0 += luma0;
					sum1 += luma1;
					square0 += luma0 * luma0;
					square1 += luma1 * luma1;
					product += luma0 * luma1;
				}

		[branch] if (flowUsed || stillUsed)
			[unroll] for (i = 0; i < 4; i++)
				[unroll] for (k = 0; k < 4; k++)
					if (!Corner(k, i))
					{
						const real3 difference = quad0.samples[i][k] - quad1.samples[i][k];
						movedError += dot(difference, difference) / 12.0;
						largest = max(largest, abs(dot(difference, real3(Luma))));
					}

		// Detail comes from the frame that has more of it, where both have the same: a surface that comes closer is
		// sharper in the next one
		const float variance0 = max(square0 - sum0 * sum0 / 12.0, 0.0), variance1 = max(square1 - sum1 * sum1 / 12.0, 0.0);
		const float sharper = variance0 * variance0 / (variance0 * variance0 + variance1 * variance1 + 1e-10);
		const float alike = smoothstep(0.4, 0.7, (product - sum0 * sum1 / 12.0) / sqrt(variance0 * variance1 + 1e-9));

		[unroll] for (i = 0; i < 4; i++)
		{
			real3 mean0, mean1;
			const real3 a = Sharp(quad0, i & 1, i >> 1, mean0), b = Sharp(quad1, i & 1, i >> 1, mean1);
			movedMean += lerp(mean1, mean0, w[i][0]) / 4.0;
			// Not against the network where it wants one of the two: the other has something in it that isn't there, like a
			// HUD that moved along with the scene
			const float undecided = saturate(4.0 * min(w[i][0], 1.0 - w[i][0]));
			color[i] = lerp(b, a, w[i][0]) + real(alike * undecided * (sharper - w[i][0])) * ((a - mean0) - (b - mean1));
		}
	}

	[branch] if (flowUsed)
	{
		float3 flow0[4], flow1[4];
		AlongFlow(corner, flow0, flow1);
		real3 flow[4];
		float error = 0;
		float3 mean = 0;

		[unroll] for (i = 0; i < 4; i++)
		{
			const real3 difference = real3(flow0[i]) - real3(flow1[i]);
			error += dot(difference, difference) / 4.0;
			flow[i] = lerp(real3(flow1[i]), real3(flow0[i]), Weight(feature, i, FlowPrevious));
			mean += flow[i] / 4.0;
		}

		// How far the vectors' take over the flow's share: they fit better, and show the same but for the detail
		const float3 apart = mean - movedMean;
		const float toVectors = !moves ? 0.0 : smoothstep(1.0, 1.6, (error + Noise) / (movedError + Noise)) *
			(1.0 - smoothstep(Coarse * Coarse, 4.0 * Coarse * Coarse, dot(apart, apart) / 3.0)) *
			(1.0 - smoothstep(ApartLow, ApartHigh, largest));

		[unroll] for (i = 0; i < 4; i++)
			color[i] = lerp(flow[i], color[i], real(lerp(w[i][1], 1.0, toVectors * smoothstep(RefusedLow, RefusedHigh, w[i][1]))));
	}

	[branch] if (stillUsed)
	{
		real3 still0[4], still1[4];
		float error = 0;

		[unroll] for (i = 0; i < 4; i++)
		{
			const int2 p = corner + int2(i & 1, i >> 1);
			still0[i] = real3(previous.Load(int3(p + previousBase, 0)).rgb);
			still1[i] = real3(next.Load(int3(p + nextBase, 0)).rgb);
		}

		[unroll] for (i = 0; i < 4; i++)
		{
			const real3 difference = still0[i] - still1[i];
			error += dot(difference, difference) / 4.0;
		}

#if CLEAN
		// The network saw the interface, which doesn't move, and gives the unwarped frames a large share under and next to it.
		// They only get it where the scene doesn't move either: they fit much better, by more than a surface's grain
		const float unmoved = Linear(1.0, 0.5, (sqrt(error) + 0.03) / (sqrt(movedError) + 0.03));

		[unroll] for (i = 0; i < 4; i++)
			color[i] = lerp(color[i], lerp(still1[i], still0[i], Weight(feature, i, StillPrevious)), real(unmoved * (1.0 - w[i][2])));
#else
		// And the warps the unwarped frames'
		const float toWarps = !moves ? 0.0 : smoothstep(1.0, 1.6, (error + Noise) / (movedError + Noise));

		[unroll] for (i = 0; i < 4; i++)
			color[i] = lerp(lerp(still1[i], still0[i], Weight(feature, i, StillPrevious)), color[i],
				real(lerp(w[i][2], 1.0, toWarps * smoothstep(0.3, 0.7, w[i][2]))));
#endif
	}

#if CLEAN
	const bool follows = Follows(shown0, previous, took.xy, previousTexel, 2) || Follows(shown1, next, took.zw, nextTexel, 1) ||
		(flowUsed && (Follows(shown0, previous, tookFlow.xy, previousTexel, 2) || Follows(shown1, next, tookFlow.zw, nextTexel, 1)));

	// How much shows through the interface: by what the shown pixels change and what the scene behind them does, over the quad.
	// If that hardly changes, the most that can
	float3 bareA[4], bareB[4], shownA[4], shownB[4];
	bool hasA[4], hasB[4];
	float top[4], products = 0, squares = 0, tops = 0, both = 0;

	[unroll] for (i = 0; i < 4; i++)
	{
		const int3 p = int3(min(corner + int2(i & 1, i >> 1), int2(size) - 1), 0);
		bareA[i] = previous.Load(p).rgb;
		bareB[i] = next.Load(p).rgb;
		shownA[i] = shown0.Load(p).rgb;
		shownB[i] = shown1.Load(p).rgb;
	}

	[unroll] for (i = 0; i < 4; i++)
	{
		hasA[i] = Apart(shownA[i], bareA[i]);
		hasB[i] = Apart(shownB[i], bareB[i]);
		top[i] = saturate(min(Through(shownA[i], bareA[i]), Through(shownB[i], bareB[i])));

		if (hasA[i] && hasB[i])
		{
			const float3 changes = bareB[i] - bareA[i];
			products += dot(shownB[i] - shownA[i], changes);
			squares += dot(changes, changes);
			tops += top[i];
			both++;
		}
	}

	const float through = (tops * 0.0004 + products) / (both * 0.0004 + squares + 1e-9);
	const uint word = mask.Load((uint(corner.y) / 8 * ((size.x + 7) / 8) + uint(corner.x) / 8) << 2);
	const bool stays = (word & Stays) != 0;

	[unroll] for (i = 0; i < 4; i++)
	{
		const int2 p = corner + int2(i & 1, i >> 1);
		if (any(uint2(p) >= size))
			continue;

		// The scene again, without what went along
		if (!hasA[i] && !hasB[i])
		{
			if (!follows)
				output[p + outBase] = float4(color[i], 1.0);
			continue;
		}

		float alike = 0;
		float3 over = 0;
		if (hasA[i] && hasB[i])
			over = Over(shownA[i], bareA[i], shownB[i], bareB[i], color[i], clamp(through, 0.0, top[i]), alike);

		[branch] if (stays && alike < 1.0)
		{
			// The scene with each frame's interface. What hardly differs goes from one to the other, as what fades
			const float throughA = ThroughOne(shownA, bareA, saturate(Through(shownA[i], bareA[i])));
			const float throughB = ThroughOne(shownB, bareB, saturate(Through(shownB[i], bareB[i])));
			const float3 withA = hasA[i] ? saturate(shownA[i] + throughA * (color[i] - bareA[i])) : float3(color[i]);
			const float3 withB = hasB[i] ? saturate(shownB[i] + throughB * (color[i] - bareB[i])) : float3(color[i]);
			const float nearer = lerp(time, step(0.5, time), Linear(0.1, 0.25, Most(abs(withB - withA))));
			output[p + outBase] = float4(lerp(lerp(withA, withB, nearer), over, alike), 1.0);
		}
		else if (alike > 0.0)
			output[p + outBase] = float4(over, 1.0);
	}
#else
	[unroll] for (i = 0; i < 4; i++)
	{
		const int2 p = corner + int2(i & 1, i >> 1);

		if (all(uint2(p) < size))
#if BUFFER
			output[p + outBase] = float4(color[i], 1.0);
#else
			output[p + outBase] = float4(WithUi(color[i], p), 1.0);
#endif
	}
#endif
}
