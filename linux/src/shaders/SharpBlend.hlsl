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
// STILL 1: "Cleaner UI", MAP. Where the two real frames have interface that stays in its place (XeFGStillUi.hlsl) it is kept as
// it is, and no warp takes it along: one that would is left out for the other frame's. All that moves is the network's as ever
// CENTRE 1: "Cleaner UI", MAP and WHOLE. After the one with STILL, only the middle of the screen and there only where interface is
// near: the same blend of the game's images without interface, and the two frames' interface over it (XeFGCentre.hlsl)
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
#ifndef STILL
#define STILL 0
#endif
#ifndef CENTRE
#define CENTRE 0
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
#if !STILL && !CENTRE
	uint splatWidth, splatHeight;
#endif
	float2 vectorScale; // the game's vectors to splat cells, for the way from the generated frame to the next
	float2 cellSize;    // of the splat, in output pixels
	float2 cellOffset;
	float toPrevious;   // the way to the previous frame / the way to the next
	uint sameSize;      // bit 0: the motion vectors have the output's size, bits 1 and 2: see XeFGWarps.hlsli. STILL: the tab's strength in %
	                    // from bit 8 on, bit 16 its overlay
#if BUFFER
	uint2 tile;         // XeFGCmWeights.hlsli's
	uint featureRow;    // of the features' buffer, in half size pixels: the picture can be smaller than the network's
	uint pad0;
	uint2 pad1;
	uint pad2;
#else
#if CENTRE
	uint2 centreFrom; // the square's first pixel, its side. No UI mode has a use for these with Cleaner UI
	uint centreSide, pad0;
	uint2 pad1;
	uint pad2;
#else
	int2 backBase, uiBase;
	int2 hudlessBase;
	uint uiMode;
#endif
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

#if STILL || CENTRE
// MAP only runs where they are the same. With them the root signature had 63 of 64 words, too many for addons that add some of
// their own, like RenoDX: it couldn't be created
static const uint splatWidth = vectorSize.x, splatHeight = vectorSize.y;
#endif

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
#if !BUFFER
Texture2D<float4> hudless : register(t12);
Texture2D<float4> ui : register(t13);
Texture2D<float4> back : register(t14);
#endif
RWTexture2D<float4> output : register(u0);

#define TABLE(r) "DescriptorTable(SRV(" #r ")), "
#if STILL || CENTRE
#define STILL_UAV "UAV(u2), "
#define MAP_CONSTANTS "44"
#else
#define STILL_UAV
#define MAP_CONSTANTS "46"
#endif
#define SAMPLER "StaticSampler(s0, filter=FILTER_MIN_MAG_MIP_LINEAR, addressU=TEXTURE_ADDRESS_CLAMP, " \
	"addressV=TEXTURE_ADDRESS_CLAMP, addressW=TEXTURE_ADDRESS_CLAMP)"
#if BUFFER
#define HEAD "UAV(u3), SRV(t9), SRV(t10), SRV(t11), " TABLE(t0) TABLE(t1) TABLE(t2) TABLE(t3) "DescriptorTable(UAV(u0)), "
#if MAP
#define RS "RootConstants(num32BitConstants=46, b0), " HEAD "SRV(t6), UAV(u1), " SAMPLER
#else
#define RS "RootConstants(num32BitConstants=38, b0), " HEAD TABLE(t4) TABLE(t6) TABLE(t7) TABLE(t8) TABLE(t15) SAMPLER
#endif
#elif MAP
#define RS "RootConstants(num32BitConstants=" MAP_CONSTANTS ", b0), " TABLE(t0) TABLE(t1) TABLE(t2) TABLE(t3) TABLE(t5) TABLE(t6) \
	TABLE(t9) TABLE(t10) TABLE(t11) TABLE(t12) TABLE(t13) TABLE(t14) "DescriptorTable(UAV(u0)), UAV(u1), " STILL_UAV SAMPLER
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

#if CENTRE
RWByteAddressBuffer still : register(u2);
#include "XeFGCentre.hlsli"

groupshared uint outer;

float3 BareTexel(uint frame, uint2 p) { return Unpacked10(still.Load((BareAt(frame) + p.y * centreSide + p.x) << 2)); }

// One of the two frames (0 the previous) without interface, between its pixels as the sampler does it. Outside of the square as it is
float3 Bare(uint frame, float2 position)
{
	const float2 at = position - 0.5 - float2(centreFrom), f = frac(at);
	[branch] if (any(at < 0.0) || any(at >= float(centreSide) - 1.0))
	{
		if (frame)
			return next.SampleLevel(linearClamp, position * nextTexel, 0).rgb;
		return previous.SampleLevel(linearClamp, position * previousTexel, 0).rgb;
	}

	const uint2 p = uint2(at);
	const uint first = (BareAt(frame) + p.y * centreSide + p.x) << 2;
	const uint2 above = still.Load2(first), below = still.Load2(first + (centreSide << 2));
	return lerp(lerp(Unpacked10(above.x), Unpacked10(above.y), f.x), lerp(Unpacked10(below.x), Unpacked10(below.y), f.x), f.y);
}

uint Tile(int2 tile)
{
	const int side = int(centreSide >> 3);
	return all(tile >= 0) && all(tile < side) ? still.Load((TilesAt() + tile.y * side + tile.x) << 2) : 0;
}

// The words of the tiles within a few pixels of position, with Count: there is interface
uint Near(float2 position)
{
	const int2 low = int2(floor((position - 5.0 - float2(centreFrom)) / 8.0)), high = int2(floor((position + 5.0 - float2(centreFrom)) / 8.0));
	return Tile(low) | Tile(int2(high.x, low.y)) | Tile(int2(low.x, high.y)) | Tile(high);
}

// Not more than this of the square's border has interface, or the game's image is another one than the frame without interface
bool Usable(uint thread)
{
	if (thread == 0)
		outer = 0;
	GroupMemoryBarrierWithGroupSync();

	const uint side = centreSide >> 3, last = side - 1;
	for (uint i = thread; i < 4 * last; i += 64)
	{
		const uint at = i % last, edge = i / last;
		InterlockedAdd(outer, Tile(edge == 0 ? int2(at, 0) : edge == 1 ? int2(last, at) : edge == 2 ? int2(last - at, last) : int2(0, last - at)) & Count);
	}
	GroupMemoryBarrierWithGroupSync();
	return outer < 4 * last * 64 / 5;
}

// The most of the scene that can show through the interface: what it adds is neither less than nothing nor more than it hides
float MostThrough(float3 shown, float3 bare)
{
	const float3 low = shown / max(bare, 0.002), high = (1.0 - shown) / max(1.0 - bare, 0.002);
	return saturate(min(min(min(low.x, low.y), low.z), min(min(high.x, high.y), high.z)));
}

float Has(float3 shown, float3 bare) { return smoothstep(2.0 / 255.0, Apart, Largest(abs(shown - bare))); }

// The interface of both frames at a pixel over the scene of the generated one, each as much as the time is near to its frame
float3 Over(float3 shown0, float3 bare0, float3 shown1, float3 bare1, float3 scene)
{
	const float has0 = Has(shown0, bare0), has1 = Has(shown1, bare1);
	float2 through = float2(MostThrough(shown0, bare0), MostThrough(shown1, bare1));

	// Both have some: how much of what is behind it shows is told by how it goes along with that from one frame to the other
	const float3 behind = bare1 - bare0;
	const float told = (0.001 * min(through.x, through.y) + max(dot(shown1 - shown0, behind), 0.0)) / (0.001 + dot(behind, behind));
	through = lerp(through, min(through, told), min(has0, has1));

	const float3 over0 = lerp(scene, saturate(shown0 + through.x * (scene - bare0)), has0);
	const float3 over1 = lerp(scene, saturate(shown1 + through.y * (scene - bare1)), has1);
	return lerp(over0, over1, time);
}
#endif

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

#if MAP
		// XeFGWarps.hlsli's Dropped
		if (sameSize & 4)
			hole = border > 1.0;
		else
#endif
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

#if CENTRE
Quad Warp(uint frame, float2 position)
{
	const float2 f = frac(position - 0.5);
	Quad quad;
	quad.sharpen = real2(Sharpness * f * (1.0 - f));

	[unroll] for (uint j = 0; j < 4; j++)
		[unroll] for (uint i = 0; i < 4; i++)
			quad.samples[j][i] = Corner(i, j) ? real3(0, 0, 0) : real3(Bare(frame, position + float2(i, j) - 1.0));

	return quad;
}
#endif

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

#if STILL
#include "XeFGStillUi.hlsli"

// The previous one's share in a pair of warps by Take. Where the network all but refuses the one to go by, something else is wrong
// with it, as with what is hidden in that frame
// How far what take goes by belongs where the quad is, by the two frames in its place: next to a see-through panel's lines the
// other frame's warp may be from outside of the panel, without its tint. from: the warps' places in the previous frame and the next
float Fits(int take, float2 middle, uint here, float2 atPrevious, float2 atNext, uint panel0, uint panel1)
{
	const float3 a = Behind(here, FromPrevious(middle)), b = Behind(here, FromNext(middle));
	const float3 other = take ? Behind(panel0, FromPrevious(atPrevious)) : Behind(panel1, FromNext(atNext));
	const float3 off = max(min(a, b) - other, other - max(a, b));
	return 1.0 - smoothstep(0.04, 0.12, max(max(off.x, off.y), off.z));
}

// What to take off a warp. Where it isn't clear what is here nothing, and on a panel what isn't clear there is taken for the same
// panel, or it would be put on twice
uint Settle(uint here, uint there)
{
	return Unsure(here) ? 0 : On(there) ? there : On(here) && Unsure(there) ? here : 0;
}

// The mean of the panels' cell around position, in the two frames
void Means(float2 position, out float3 mean0, out float3 mean1)
{
	const float2 at = floor(position / 4.0) * 4.0 + 2.0;
	mean0 = (FromPrevious(at + float2(-1, -1)) + FromPrevious(at + float2(1, -1)) + FromPrevious(at + float2(-1, 1)) + FromPrevious(at + float2(1, 1))) * 0.25;
	mean1 = (FromNext(at + float2(-1, -1)) + FromNext(at + float2(1, -1)) + FromNext(at + float2(-1, 1)) + FromNext(at + float2(1, 1))) * 0.25;
}

real Towards(int take, real share, float strength)
{
	const real push = real(1.0 + 4.0 * strength);
	return take == Both ? share : take ? saturate(share * push) : real(1.0) - saturate((real(1.0) - share) * push);
}
#endif

#if !BUFFER && !CENTRE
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
#if CENTRE
void main(uint3 thread : SV_DispatchThreadID, uint index : SV_GroupIndex)
{
	const uint2 id = thread.xy + centreFrom / 2;
	const bool usable = Usable(index);
	if (!usable)
		return;
#else
void main(uint3 id : SV_DispatchThreadID)
{
#endif
	const int2 corner = id.xy * 2;

	if (any(uint2(corner) >= size))
		return;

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

#if CENTRE
	const float2 middle = float2(corner) + 1.0;
	float2 motions[4] = { motion, motion, motion, motion };

	[branch] if (!moves)
		Picked(corner, motions);

	const float2 way = moves ? motion : motions[0] * toOutput;
	const uint2 texelOf = min(uint2(float2(flowSize - 1) / float2(flowOutput - 1) * float2(corner)), flowSize - 1);
	const float4 along = middle.xyxy + flowScale * Flow(texelOf.x, texelOf.y);
	// Without interface near what goes into it the other blend's is right, and with some that the game's image has too or that moves
	const uint near = Near(middle) | Near(middle + toPrevious * way) | Near(middle - way) | Near(along.xy) | Near(along.zw);
	if (!(near & Count) || (near & (Kept | Moves)))
		return;

	float3 shown0[4], shown1[4], bare0[4], bare1[4];
	[unroll] for (i = 0; i < 4; i++)
	{
		const uint2 p = corner + int2(i & 1, i >> 1);
		shown0[i] = previous.Load(int3(p, 0)).rgb;
		shown1[i] = next.Load(int3(p, 0)).rgb;
		bare0[i] = BareTexel(0, p - centreFrom);
		bare1[i] = BareTexel(1, p - centreFrom);
		// The network saw interface that stays and took the unwarped frames for it. The scene behind it moves
		w[i][2] = max(w[i][2], real(max(Has(shown0[i], bare0[i]), Has(shown1[i], bare1[i]))));
	}
#endif

#if STILL
	// Interface here, and where the warps along the vectors come from, by the quad's first pixel
	const float2 middle = float2(corner) + 1.0;
	const uint2 place = PlaceAt(middle);
	const uint own = place.x;
	const float strength = float(sameSize >> 8 & 255) / 100.0;
	float2 motions[4] = { motion, motion, motion, motion };

	[branch] if (!moves)
		Picked(corner, motions);

	const float2 way = moves ? motion : motions[0] * toOutput;
	const float2 from0 = middle + toPrevious * way, from1 = middle - way;
	// Panels: the warps go without theirs, and here it goes over the scene again
	uint here = place.y;
	// Something on it that isn't the panel's: as the network has it, or held if it stays
	[branch] if (On(here))
		here = max(Foreign(here, FromPrevious(middle)), Foreign(here, FromNext(middle))) > 0.5 ? 1u << 31 : here;
	const uint2 place0 = PlaceAt(from0), place1 = PlaceAt(from1);
	const uint blocked0 = Blocked(place0), blocked1 = Blocked(place1);
	const uint panel0 = Settle(here, place0.y), panel1 = Settle(here, place1.y);
	const int take = Take(blocked0, blocked1);
	const bool lifted = (panel0 | panel1) != 0;
	float swap = strength;
	// A panel is known: the frame without it is right
	[branch] if (take != Both && !(take ? panel1 : panel0))
		swap *= Fits(take, middle, here, from0, from1, panel0, panel1);

	[unroll] for (i = 0; i < 4; i++)
		w[i][0] = Towards(take, w[i][0], swap);

	bool spared = lifted || (take != Both && swap > 0.5 * strength);
#endif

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
#if !STILL && !CENTRE
		float2 motions[4];
		Picked(corner, motions);
#endif
		AlongVectors(corner, motions, moved0, moved1);
#if STILL
		[branch] if (lifted)
			[unroll] for (i = 0; i < 4; i++)
			{
				moved0[i] = Behind(panel0, moved0[i]);
				moved1[i] = Behind(panel1, moved1[i]);
			}
#endif
#else
		AlongVectors(corner, moved0, moved1);
#endif
		[unroll] for (i = 0; i < 4; i++)
		{
			color[i] = lerp(real3(moved1[i]), real3(moved0[i]), w[i][0]);
		}
	}
	else
	{
#if CENTRE
		const Quad quad0 = Warp(0, float2(corner) + 0.5 + motion * toPrevious), quad1 = Warp(1, float2(corner) + 0.5 - motion);
#else
		const Quad quad0 = Warp(previous, float2(corner + previousBase) + 0.5 + motion * toPrevious, previousBase,
			previousSize, previousTexel);
		const Quad quad1 = Warp(next, float2(corner + nextBase) + 0.5 - motion, nextBase, nextSize, nextTexel);
#endif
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

#if STILL
		// One of them has interface in it and is left out
		if (take != Both)
		{
			movedError *= 1.0 - min(swap, 1.0);
			largest *= 1.0 - min(swap, 1.0);
		}
		else if (lifted)
			movedError = largest = 0;
#endif

		// Detail comes from the frame that has more of it, where both have the same: a surface that comes closer is
		// sharper in the next one
		const float variance0 = max(square0 - sum0 * sum0 / 12.0, 0.0), variance1 = max(square1 - sum1 * sum1 / 12.0, 0.0);
		const float sharper = variance0 * variance0 / (variance0 * variance0 + variance1 * variance1 + 1e-10);
		const float alike = smoothstep(0.4, 0.7, (product - sum0 * sum1 / 12.0) / sqrt(variance0 * variance1 + 1e-9));

		[unroll] for (i = 0; i < 4; i++)
		{
			real3 mean0, mean1;
			real3 a = Sharp(quad0, i & 1, i >> 1, mean0), b = Sharp(quad1, i & 1, i >> 1, mean1);
#if STILL
			[branch] if (lifted)
			{
				a = real3(Behind(panel0, a));
				mean0 = real3(Behind(panel0, mean0));
				b = real3(Behind(panel1, b));
				mean1 = real3(Behind(panel1, mean1));
			}
#endif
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
#if STILL
		const uint2 texelOf = min(uint2(float2(flowSize - 1) / float2(flowOutput - 1) * float2(corner)), flowSize - 1);
		const float4 along = middle.xyxy + flowScale * Flow(texelOf.x, texelOf.y);
		const uint2 placeFlow0 = PlaceAt(along.xy), placeFlow1 = PlaceAt(along.zw);
		const int takeFlow = Take(Blocked(placeFlow0), Blocked(placeFlow1));
		const uint panelFlow0 = Settle(here, placeFlow0.y), panelFlow1 = Settle(here, placeFlow1.y);
		float swapFlow = strength;
		[branch] if (takeFlow != Both && !(takeFlow ? panelFlow1 : panelFlow0))
			swapFlow *= Fits(takeFlow, middle, here, along.xy, along.zw, panelFlow0, panelFlow1);
		spared = spared || (takeFlow != Both && swapFlow > 0.5 * strength);

		[branch] if (panelFlow0 | panelFlow1)
			[unroll] for (i = 0; i < 4; i++)
			{
				flow0[i] = Behind(panelFlow0, flow0[i]);
				flow1[i] = Behind(panelFlow1, flow1[i]);
			}
#endif
		float error = 0;
		float3 mean = 0;

		[unroll] for (i = 0; i < 4; i++)
		{
			const real3 difference = real3(flow0[i]) - real3(flow1[i]);
			error += dot(difference, difference) / 4.0;
			real previousShare = Weight(feature, i, FlowPrevious);
#if STILL
			previousShare = Towards(takeFlow, previousShare, swapFlow);
#endif
			flow[i] = lerp(real3(flow1[i]), real3(flow0[i]), previousShare);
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

#if STILL
	const real3 scene[4] = { color[0], color[1], color[2], color[3] };
#endif

	[branch] if (stillUsed)
	{
		real3 still0[4], still1[4];
		float error = 0;

		[unroll] for (i = 0; i < 4; i++)
		{
			const int2 p = corner + int2(i & 1, i >> 1);
#if CENTRE
			still0[i] = real3(bare0[i]);
			still1[i] = real3(bare1[i]);
#else
			still0[i] = real3(previous.Load(int3(p + previousBase, 0)).rgb);
			still1[i] = real3(next.Load(int3(p + nextBase, 0)).rgb);
#endif
		}

		[unroll] for (i = 0; i < 4; i++)
		{
			const real3 difference = still0[i] - still1[i];
			error += dot(difference, difference) / 4.0;
		}

		// And the warps the unwarped frames'
		const float toWarps = !moves ? 0.0 : smoothstep(1.0, 1.6, (error + Noise) / (movedError + Noise));

		[unroll] for (i = 0; i < 4; i++)
			color[i] = lerp(lerp(still1[i], still0[i], Weight(feature, i, StillPrevious)), color[i],
				real(lerp(w[i][2], 1.0, toWarps * smoothstep(0.3, 0.7, w[i][2]))));
	}

#if STILL
	// Interface stays in its place, on both sides of it the network mixed some of the scene in
	float held[4] = { 0, 0, 0, 0 };

	[branch] if (On(here))
	{
		// The scene without the unwarped frames, which have the panel, then it over that, and what both frames have finer than its cells
		float3 mean0, mean1;
		Means(middle, mean0, mean1);

		[unroll] for (i = 0; i < 4; i++)
		{
			const int2 p = corner + int2(i & 1, i >> 1);
			const float3 a = previous.Load(int3(p + previousBase, 0)).rgb - mean0, b = next.Load(int3(p + nextBase, 0)).rgb - mean1;
			const float3 detail = select(a * b > 0.0, sign(a) * min(abs(a), abs(b)), 0.0);
			const float3 whole = saturate(Color(here) + Through(here) * float3(scene[i]) + detail);
			// Text on it, and all else that is the same in both frames, stays as it is. What changed and isn't the panel's is as
			// the network has it: it may move
			const float3 shown0 = a + mean0, shown1 = b + mean1, kept = lerp(shown0, shown1, time), sharp = abs(detail), off = abs(whole - kept);
			const float foreign = max(Foreign(here, shown0), Foreign(here, shown1));
			const float solid = Held(shown0, shown1, strength) * max(own ? foreign : 0.0, max(smoothstep(0.03, 0.1, max(max(sharp.x, sharp.y), sharp.z)),
				1.0 - smoothstep(0.04, 0.12, max(max(off.x, off.y), off.z))));
			color[i] = lerp(color[i], real3(lerp(whole, kept, max(solid, foreign))), real(min(strength, 1.0)));
		}
	}
	else if (own)
		[unroll] for (i = 0; i < 4; i++)
		{
			const int2 p = corner + int2(i & 1, i >> 1);
			const float3 a = previous.Load(int3(p + previousBase, 0)).rgb, b = next.Load(int3(p + nextBase, 0)).rgb;
			held[i] = Held(a, b, strength);
			color[i] = lerp(color[i], real3(lerp(a, b, time)), real(held[i]));
		}

	[branch] if ((sameSize >> 16 & 1) && (own || spared || On(here)))
		[unroll] for (i = 0; i < 4; i++)
			color[i] = lerp(color[i], real3(On(here) ? PanelColor : own ? lerp(MarkedColor, HeldColor, saturate(held[i])) : SparedColor), real(0.55));
#endif

#if CENTRE
	[unroll] for (i = 0; i < 4; i++)
	{
		color[i] = real3(Over(shown0[i], bare0[i], shown1[i], bare1[i], float3(color[i])));
		// The overlay, in the hlsli's color for what is held
		if (sameSize >> 16 & 1)
			color[i] = lerp(color[i], real3(0.0, 0.6, 0.1), real(0.55 * max(Has(shown0[i], bare0[i]), Has(shown1[i], bare1[i]))));
	}
#endif

	[unroll] for (i = 0; i < 4; i++)
	{
		const int2 p = corner + int2(i & 1, i >> 1);

		if (all(uint2(p) < size))
#if BUFFER || CENTRE
			output[p + outBase] = float4(color[i], 1.0);
#else
			output[p + outBase] = float4(WithUi(color[i], p), 1.0);
#endif
	}
}
