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
// Here a pixel is written to the one cell it lands on, and:
// - where the next pixel of the same surface lands further off than beside it, to the cells between the two as well, with
//   its own priority. What is behind a surface that comes nearer or turns would show through the gaps otherwise;
// - where something else is next to it, also to the eight cells around, at the lowest priority: those only stay where
//   nothing lands, and take the place of the hole next to the pixel. Only what is in front does that, or what is behind
//   something wide. The background next to a thin object would fill all of the hole behind it, which is what tells the
//   network that the background there is hidden in one of the two frames: it would show the object a second time.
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
#ifndef INVERTED
#define INVERTED 0
#endif
// QUARTERS 1: the depth's lowest four bits are HalfInputs.hlsl's, the quarters of a pixel that are not of its surface. The
// priority's lowest four bits then say which quarters of a cell the pixel that landed there covers, each quarter landing on
// its own, and 11 bits are left for the nearness, by its root
#ifndef QUARTERS
#define QUARTERS 0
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

// x and y at the lowest priority in the cells around one, where nothing has landed yet. Most have something already, and
// reading first is safe, the cells only ever grow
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

// How near a pixel is, 0 at the far plane and in most games about 1 / distance
float Nearness(int2 id)
{
	const float depth = depths.Load(int3(id + depthBase, 0));
	return INVERTED ? depth : 1.0 - depth;
}

bool Inside(int2 id) { return all(id >= 0) && all(uint2(id) < inSize); }

// Whether two pixels can be of one surface
bool Alike(float a, float b) { return abs(a - b) <= 0.1 * max(a, b); }

[numthreads(8, ROWS, 1)]
void main(uint3 thread : SV_DispatchThreadID)
{
	const int2 id = thread.xy;

	if (!Inside(id))
		return;

	float2 vector = vectors.Load(int3(id + vectorBase, 0));

	if (!all(isfinite(vector)))
		return;

	vector *= scale;
	const float near = Nearness(id);
	const int2 landing = Landing(id, vector);

	// Bit 31 marks a written cell, the 15 bits below it are the priority, nearer is higher. 0 is the padding's
#if QUARTERS
	const uint uncovered = asuint(depths.Load(int3(id + depthBase, 0))) & 15;
	const uint steps = clamp(uint(sqrt(near) * 2047.0), 1u, 2047u) << 4;
	const uint priority = (steps | 15) << 16;
#else
	const uint priority = clamp(uint(near * 32767.0), 1u, 32767u) << 16;
#endif
	const uint x = Half(vector.x) | 0x80000000, y = Half(vector.y) | 0x80000000;

	static const int Gap = 2;  // cells a pixel of the same surface can land off its place next to this one
	static const int Wide = 4; // pixels something in front has to go on for
	int2 low = 0, high = 0;
	bool pads = false;

	for (uint n = 0; n < 4; n++)
	{
		const int2 step = int2(n == 0 ? -1 : n == 1 ? 1 : 0, n == 2 ? -1 : n == 3 ? 1 : 0);
		const int2 neighbour = id + step;

		if (!Inside(neighbour))
			continue;

		const float2 other = vectors.Load(int3(neighbour + vectorBase, 0));

		if (!all(isfinite(other)))
		{
			pads = true;
			continue;
		}

		const int2 off = Landing(neighbour, other * scale) - landing - step;

		if (all(off == 0))
			continue;

		const float beside = Nearness(neighbour);

		if (all(abs(off) <= Gap) && Alike(near, beside))
		{
			// The gaps to the left and above are those pixels' own, and one that lands nearer leaves none
			if (n & 1)
			{
				const int2 gap = max(off, n == 1 ? int2(0, -Gap) : int2(-Gap, 0));
				low = min(low, gap);
				high = max(high, gap);
			}
		}
		else if (beside <= near)
			pads = true;
		else
		{
			const int2 beyond = id + step * Wide;
			pads = pads || (Inside(beyond) && Alike(Nearness(beyond), beside));
		}
	}

	for (int row = low.y; row <= high.y; row++)
	{
		for (int column = low.x; column <= high.x; column++)
		{
#if QUARTERS
			if (uncovered != 0 && row == 0 && column == 0)
				continue;
#endif
			Put(landing + int2(column, row), x | priority, y | priority);
		}
	}

#if QUARTERS
	if (uncovered != 0)
	{
		// Its covered quarters, each to the half cell it lands on
		const int2 first = 2 * id + int2(floor(2.0 * vector + 0.5)), base = first >> 1;
		uint masks[4] = { 0, 0, 0, 0 };
		uint q;

		for (q = 0; q < 4; q++)
		{
			if (!((uncovered >> q) & 1))
			{
				const int2 quarter = first + int2(q & 1, q >> 1), cell = (quarter >> 1) - base;
				masks[cell.x + 2 * cell.y] |= 1u << ((quarter.x & 1) + 2 * (quarter.y & 1));
			}
		}

		for (q = 0; q < 4; q++)
		{
			if (masks[q])
				Put(base + int2(q & 1, q >> 1), x | (steps | masks[q]) << 16, y | (steps | masks[q]) << 16);
		}
	}
#endif

	if (pads)
		Pad(landing, x, y);
}
