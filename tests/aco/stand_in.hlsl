// SPDX-License-Identifier: GPL-3.0-or-later
//
// For aco_chain_test.cpp: what a kernel of aco_unet.bin does, as plain sums for Windows' software renderer, which can't run AMD's machine code. It is given
// the same constants, but for the buffers, which the test binds by the addresses that it finds in there. STEP, CIN, COUT and LO are the U-Net's layer.
// With SELF_TEST it stands in for WaveMatrixSelfTest.hlsl.

#ifdef SELF_TEST

ByteAddressBuffer In : register(t0);
RWByteAddressBuffer Out : register(u0);
RWByteAddressBuffer Unused : register(u0, space2147420894);

int S8(uint i) { return int(In.Load(i / 4 * 4) << (24 - 8 * (i % 4))) >> 24; }

[RootSignature("SRV(t0), UAV(u0), UAV(u0, space=2147420894)")]
[numthreads(1, 1, 1)]
void main()
{
	for (uint i = 0; i < 256; i++)
	{
		int sum = int(In.Load(512 + i * 4));
		for (uint k = 0; k < 16; k++)
			sum += S8(i / 16 * 16 + k) * S8(256 + i % 16 * 16 + k);
		Out.Store(i * 4, uint(sum));
	}
}

#else

cbuffer Constants : register(b0) { uint4 K[12]; };
Texture2D<uint4> Texture : register(t0); // step 0's input, step 11's skip
RWTexture2D<uint4> Picture : register(u0);
ByteAddressBuffer Weights : register(t8);
ByteAddressBuffer Params : register(t9);
RWByteAddressBuffer Out : register(u8);
RWByteAddressBuffer In : register(u9);
RWByteAddressBuffer Skip : register(u10);

#define POOL (STEP < 4)
#define UP (STEP == 5 || STEP == 7 || STEP == 9 || STEP == 11)
#if STEP == 11
#define IN_PADDED K[0].z
#define IN_ROWS 0
#else
#define IN_PADDED K[1].z
#define IN_ROWS K[1].w
#endif
#define WRONG K[11].w // 1: it writes nothing, 2: one byte wrong, 3: a pixel more than it has to

int4 Bytes(uint word) { return int4(word << 24, word << 16, word << 8, word) >> 24; }

// Pixels are counted from the zeros on
uint4 Load(uint block, uint x, uint y)
{
#if STEP == 0
	return Texture[uint2(x - 1, y - 1)] + 0x80808080;
#else
	return In.Load4(((block * IN_ROWS + y) * IN_PADDED + x) * 16);
#endif
}

uint4 Input(uint block, uint x, uint y)
{
#if UP
	if (x == 0 || y == 0 || x > K[0].x || y > K[0].y)
		return 0;
	const uint px = x - 1, py = y - 1, nx = px / 2 + 1, ny = py / 2 + 1, fx = px & 1 ? nx + 1 : nx - 1, fy = py & 1 ? ny + 1 : ny - 1;
	const uint4 near = Load(block, nx, ny), far = Load(block, fx, fy), a = Load(block, nx, fy), b = Load(block, fx, ny);
#if STEP == 11
	const uint4 other = Texture[uint2(px, py)];
#else
	const uint4 other = Skip.Load4(((block * K[2].y + y) * K[2].x + x) * 16);
#endif
	uint4 made;
	for (uint i = 0; i < 4; i++)
	{
		const int4 s = clamp(Bytes(other[i]) + (9 * Bytes(near[i]) + Bytes(far[i]) + 3 * (Bytes(a[i]) + Bytes(b[i]))) / 16, 0, 127);
		made[i] = uint(s.x | s.y << 8 | s.z << 16 | s.w << 24);
	}
	return made;
#else
	return Load(block, x, y);
#endif
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
	const uint w = K[0].x, h = K[0].y;
	if (WRONG == 1 || id.x >= w || id.y >= h)
		return;
	int best[16];
	uint oc;
	for (oc = 0; oc < 16; oc++)
		best[oc] = -2147483647;
	for (uint part = 0; part < (POOL ? 4 : 1); part++)
	{
		int sums[16];
		for (oc = 0; oc < 16; oc++)
			sums[oc] = 0;
		const uint2 at = POOL ? id.xy * 2 + uint2(part % 2, part / 2) : id.xy;
		for (uint tap = 0; tap < 9; tap++)
			for (uint block = 0; block < CIN / 16; block++)
			{
				const uint4 a = Input(block, at.x + tap % 3, at.y + tap / 3);
				const int4 a0 = Bytes(a.x), a1 = Bytes(a.y), a2 = Bytes(a.z), a3 = Bytes(a.w);
				for (oc = 0; oc < 16; oc++)
				{
					const uint4 b = Weights.Load4(((id.z * 9 + tap) * (CIN / 16) + block) * 256 + oc * 16);
					sums[oc] += dot(a0, Bytes(b.x)) + dot(a1, Bytes(b.y)) + dot(a2, Bytes(b.z)) + dot(a3, Bytes(b.w));
				}
			}
		for (oc = 0; oc < 16; oc++)
			best[oc] = max(best[oc], sums[oc]);
	}
	uint4 made = 0;
	for (oc = 0; oc < 16; oc++)
	{
		const uint c = id.z * 16 + oc;
		const int v = clamp(int(float(best[oc]) * asfloat(Params.Load(c * 4)) + asfloat(Params.Load((COUT + c) * 4))), LO, 127);
		made[oc / 4] |= (uint(v) & 0xFF) << (8 * (oc % 4));
	}
	if (WRONG == 2 && id.x == w - 1 && id.y == h - 1 && id.z == 0)
		made.y ^= 0x4000;
#if STEP == 11
	Picture[id.xy] = made;
#else
	const uint to = ((id.z * K[0].w + id.y + 1) * K[0].z + id.x + 1) * 16;
	Out.Store4(to, made);
	if (WRONG == 3 && id.x == w - 1 && id.y == 0)
		Out.Store4(to + 16, made | 1);
#endif
}

#endif
