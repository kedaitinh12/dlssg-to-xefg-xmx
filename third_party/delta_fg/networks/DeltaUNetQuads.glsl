// Delta FG, build 59: how a fused up layer of the fusion U-Net makes its input (skip + the low-res tensor upsampled), in
// place of the pixel at a time of upstream's PortUNetConvDot.comp. build_networks.py puts the two parts below into it.
//
// The upsampling's weights are 9, 3, 3 and 1, and the four pixels of a quad that starts at odd coordinates take the same
// four low-res pixels: read once for the four, half of the sums shared, and two channels to an operation in 16 bits, which
// RDNA does since its first generation. About a quarter of the instructions and 8 reads for 4 pixels instead of 20, the
// same bytes.

// === functions
#define QUADS_X (SW / 2)
#define QUADS (QUADS_X * (SH / 2))

// A dword's bytes 0 and 2, or 1 and 3, signed
i16vec2 Even(uint v) { return unpack16(int(v << 8)) >> int16_t(8); }
i16vec2 Odd(uint v) { return unpack16(int(v)) >> int16_t(8); }

// skip + sum / 16, clamped. The division rounds toward 0 (C's, XeFG's): the sum is within -2048 .. 2032, so the top 4 bits
// of a negative one are the 15 to add to it
i16vec2 Add(i16vec2 skip, i16vec2 sum)
{
	return clamp(skip + ((sum + i16vec2(u16vec2(sum) >> uint16_t(12))) >> int16_t(4)), int16_t(0), int16_t(127));
}

// === main
	// The tile's input pixels, rows ty0 - 1 .. ty0 + TILE_H, columns tx0 - 1 .. tx0 + TILE_W, 0 outside
	const bool border = tx0 == 0 || ty0 == 0 || tx0 + TILE_W >= W || ty0 + TILE_H >= H;
	for (uint i = tid; i < CB * QUADS; i += THREADS)
	{
		const uint cb = i / QUADS, quad = i % QUADS, sx = quad % QUADS_X * 2, sy = quad / QUADS_X * 2;
		// The rows past the image aren't used: the clamp only keeps their reads inside the buffers
		const ivec2 first = ivec2(tx0 + sx, ty0 + sy) - 1, at = ivec2(first.x, min(first.y, int(H)));
		const uint low = (cb * inHB + uint((at.y >> 1) + 1)) * inWP + uint((at.x >> 1) + 1);
		const uvec4 a = In[low], b = In[low + 1], c = In[low + inWP], d = In[low + inWP + 1];
		uvec4 skip[4], o[4];
		[[unroll]] for (uint p = 0; p < 4; p++)
#if SKIP_TEX
			skip[p] = texelFetch(InTex, at + ivec2(p & 1, p >> 1), 0);
#else
			skip[p] = Skip[(cb * skipHB + uint(at.y + 1) + (p >> 1)) * skipWP + uint(at.x + 1) + (p & 1)];
#endif
		[[unroll]] for (uint k = 0; k < 4; k++)
		{
			i16vec2 even[4];
			[[unroll]] for (uint l = 0; l < 2; l++)
			{
				const i16vec2 A = l == 0 ? Even(a[k]) : Odd(a[k]), B = l == 0 ? Even(b[k]) : Odd(b[k]);
				const i16vec2 C = l == 0 ? Even(c[k]) : Odd(c[k]), D = l == 0 ? Even(d[k]) : Odd(d[k]);
				const int16_t w = int16_t(3);
				const i16vec2 ab = A * w + B, ba = B * w + A, cd = C * w + D, dc = D * w + C;
				const i16vec2 sums[4] = { ab * w + cd, ba * w + dc, cd * w + ab, dc * w + ba };
				[[unroll]] for (uint p = 0; p < 4; p++)
					if (l == 0)
						even[p] = Add(Even(skip[p][k]), sums[p]);
					else
						o[p][k] = uint(pack32(even[p])) | uint(pack32(Add(Odd(skip[p][k]), sums[p]))) << 8;
			}
		}
		if (border)
			[[unroll]] for (uint p = 0; p < 4; p++)
			{
				const ivec2 pixel = first + ivec2(p & 1, p >> 1);
				if (any(lessThan(pixel, ivec2(0))) || any(greaterThanEqual(pixel, ivec2(W, H))))
					o[p] = uvec4(0);
			}
		[[unroll]] for (uint p = 0; p < 4; p++)
			Stage[(cb * SH + sy + (p >> 1)) * SW + sx + (p & 1)] = o[p];
	}
