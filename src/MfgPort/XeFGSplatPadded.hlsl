// SPDX-License-Identifier: GPL-3.0-or-later
// Ported from upstream dlssg-to-xefg (https://github.com/Michau/dlssg-to-xefg, GPL-3.0), see NOTICE.md.
// XeFG's motion vector splat (its 4000 byte shader) for depth and motion vectors smaller than the output, an
// upscaler's or the dll's half-size ones, with the edges of what it splats padded into the holes around them.
//
// The splat moves every pixel's motion vector to where the pixel is at the generated frame's time: per cell of a buffer
// the vector of the nearest pixel that lands there, as an atomic maximum of depth priority and vector, x and y in two
// planes. Cells nothing lands on stay 0: background that was hidden behind something. XeFG's stem takes a cell for
// such a hole when one of its four diagonal neighbours is one, so an object loses a cell along every edge that
// uncovers background, and XeFG's own splat makes up for it to the right and below by writing each pixel to 2x2
// cells. A cell is one output pixel with inputs of the output's size and two with half-size ones, where the loss
// and that one-sided cover both show.
//
// Here a pixel is written to the one cell it lands on, and where a neighbour of it lands somewhere else than beside
// it (an edge between two motions, or motion that spreads out) also to the eight cells around, at the lowest
// priority: those only stay where nothing else lands, and take the place of the hole next to the pixel.
//
// Same bindings, constants and buffer layout as XeFG's shader, used with its root signature. Its networks have different
// ones, and each has a second one for inverted depth:
// CONSTANTS, SPLAT: the registers, b0 and u0 by default
// ROWS: the thread group's height, 8 by default. XeFG's dispatch goes by its own shader's
// INVERTED 1: depth 1 is near

#ifndef CONSTANTS
#define CONSTANTS b0
#define SPLAT u0
#endif
#ifndef ROWS
#define ROWS 8
#endif

cbuffer Constants : register(CONSTANTS)
{
	uint2 inSize;
	uint2 outSize;
	float2 scale; // of the vectors: to cells, and to the part of the way to the generated frame
	int2 vectorBase;
	int2 depthBase;
};

Texture2D<float2> vectors : register(t0);
Texture2D<float> depths : register(t1);
RWByteAddressBuffer splat : register(SPLAT); // outSize uints of x, then outSize uints of y

// Half of v in the low 16 bits, rounded like XeFG does
uint Half(float v)
{
	const uint u = asuint(v) + 4096;
	const uint exponent = (u >> 23) & 255;
	const uint mantissa = u & 0x7FFFFF;
	const uint sign = (u >> 16) & 0x8000;
	const uint normal = exponent > 112 ? ((((u >> 23) << 10) + 16384) & 31744) | (mantissa >> 13) : 0;
	const uint denormal = exponent - 102 < 11 ? (((mantissa + 8384512) >> ((125 - (u >> 23)) & 31)) + 1) >> 1 : 0;
	const uint infinite = exponent > 143 ? 32767 : 0;
	return sign | infinite | normal | denormal;
}

// The cell the pixel at id lands on with its scaled vector, as XeFG places it
int2 Landing(int2 id, float2 vector)
{
	if (all(inSize == outSize))
		return int2(floor(vector + 0.5)) + id;

	return int2(round((float2(id) + 0.5 + vector) * float2(outSize) / float2(inSize)));
}

void Put(int2 cell, uint x, uint y)
{
	if (cell.x < 0 || cell.y < 0 || uint(cell.x) >= outSize.x || uint(cell.y) >= outSize.y)
		return;

	splat.InterlockedMax((cell.y * outSize.x + cell.x) << 2, x);
	splat.InterlockedMax(((cell.y + outSize.y) * outSize.x + cell.x) << 2, y);
}

// x and y at the lowest priority in the cells around one, where nothing has landed yet. Nearly every cell has something
// in a game: with motion that changes a little from pixel to pixel most pixels have a neighbour that lands apart, and
// the maxima of all their paddings were most of this pass. Reading first is safe, the cells only ever grow
void Pad(int2 cell, uint x, uint y)
{
	const uint plane = (outSize.y * outSize.x) << 2;

	// Away from the buffer's border they are three rows of three
	if (all(cell >= 1) && all(cell < int2(outSize) - 1))
	{
		[unroll] for (int row = -1; row <= 1; row++)
		{
			const uint at = ((cell.y + row) * outSize.x + cell.x - 1) << 2;
			const uint3 priorities = splat.Load3(at) & 0x7FFF0000;

			[unroll] for (uint i = 0; i < 3; i++)
			{
				if (priorities[i] == 0 && (row != 0 || i != 1))
				{
					splat.InterlockedMax(at + 4 * i, x);
					splat.InterlockedMax(at + 4 * i + plane, y);
				}
			}
		}

		return;
	}

	for (uint k = 0; k < 9; k++)
	{
		if (k != 4)
			Put(cell + int2(k % 3, k / 3) - 1, x, y);
	}
}

[numthreads(8, ROWS, 1)]
void main(uint3 thread : SV_DispatchThreadID)
{
	const int2 id = thread.xy;

	if (thread.x >= inSize.x || thread.y >= inSize.y)
		return;

	float2 vector = vectors.Load(int3(id + vectorBase, 0));

	if (!all(isfinite(vector)))
		return;

	vector *= scale;
	float depth = depths.Load(int3(id + depthBase, 0));
#if INVERTED
	depth = 1.0 - depth;
#endif
	const int2 landing = Landing(id, vector);

	// Bit 31 marks a written cell, the 15 bits below it are the priority, nearer is higher
	const uint priority = min(uint((1.0 - depth) * 32767.0), 32767u) << 16;
	const uint x = Half(vector.x) | 0x80000000, y = Half(vector.y) | 0x80000000;
	Put(landing, x | priority, y | priority);

	bool apart = false;

	for (uint n = 0; n < 4; n++)
	{
		const int2 step = int2(n == 0 ? -1 : n == 1 ? 1 : 0, n == 2 ? -1 : n == 3 ? 1 : 0);
		const int2 neighbour = id + step;

		if (neighbour.x < 0 || neighbour.y < 0 || uint(neighbour.x) >= inSize.x || uint(neighbour.y) >= inSize.y)
			continue;

		const float2 other = vectors.Load(int3(neighbour + vectorBase, 0));
		apart = apart || !all(isfinite(other)) || any(Landing(neighbour, other * scale) != landing + step);
	}

	if (apart)
		Pad(landing, x, y);
}
