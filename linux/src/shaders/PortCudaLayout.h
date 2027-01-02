#pragma once
// The host side of PortCuda.cu's kernels: where channels sit in the tensors they write, the sizes of what they read
// and their launch arguments. Used by the network port and, to check both against a plain reference on the CPU, by
// dev/cuda (host/emu_test.cpp). Portable, no OS or GPU.
#include <cstdint>
#include <string_view>

namespace PortCuda
{
	// A conv kernel PortCuda.cu can be built as (PortCudaVariants.inc): ND blocks of output channels and XT tiles of 8
	// pixels a warp's unit, see there
	struct Variant
	{
		const char* kernel;
		int cin, cout, stride, pool, rq, nd, xt;
	};
	inline constexpr Variant Variants[] = {
#define VARIANT(name, CIN, COUT, STRIDE, POOL, RQ, ND, XT) { #name, CIN, COUT, STRIDE, POOL, RQ, ND, XT },
#include "PortCudaVariants.inc"
#undef VARIANT
	};

	constexpr const Variant* Find(std::string_view kernel)
	{
		for (const Variant& v : Variants)
			if (kernel == v.kernel)
				return &v;
		return nullptr;
	}

	// Where channel ch of a C-channel tensor a conv or the up kernel wrote is stored within its pixel: a lane of the
	// conv kernels holds channels g, g + 8, 16 + g, 24 + g of a 32-channel block (g, g + 8 of a 16-channel tensor),
	// which it stores as one dword (word). Other channel counts aren't written by them and keep their order
	constexpr int StoragePos(int channels, int ch)
	{
		if (channels == 16)
			return 2 * (ch % 8) + ch / 8;
		if (channels % 32)
			return ch;
		const int c = ch % 32;
		return ch - c + 4 * (c % 8) + c / 8;
	}

	// The kernels of a GPU: m8n8k16 below compute capability 8.0 (sm 75), m16n8k32 from there. kb: bytes of K a step,
	// oct: output channels of an A tile, ocb: of a block, tpb: tiles of a block, spr: K steps of a kernel row
	struct Geometry
	{
		int kb, oct, ocb, tpb, spr, ks, fragBytes;
		uint64_t stepBytes;
	};

	constexpr Geometry GeometryOf(int cin, int cout, int sm)
	{
		Geometry g{};
		g.kb = sm >= 80 ? 32 : 16;
		g.oct = sm >= 80 ? 16 : 8;
		g.fragBytes = sm >= 80 ? 16 : 4;
		g.ocb = cout == 16 ? 16 : 32;
		g.tpb = g.ocb / g.oct;
		g.spr = (3 * cin + g.kb - 1) / g.kb;
		g.ks = 3 * g.spr;
		g.stepBytes = uint64_t(g.tpb) * 32 * g.fragBytes;
		return g;
	}

	// A conv's repacked weights: [block][K step][tile][lane] fragments, and one more step the kernels may point at
	constexpr uint64_t WeightBytes(int cin, int cout, int sm)
	{
		const Geometry g = GeometryOf(cin, cout, sm);
		return (uint64_t(cout / g.ocb) * g.ks + 1) * g.stepBytes;
	}

	// A PM tensor of rows x padded pixels (halo of 1 left and top, at least 2 right and 3 below the image), with a tail
	// for the reads of a unit's columns past the image's last row
	constexpr uint64_t TensorBytes(uint32_t padded, uint32_t rows, uint32_t channels)
	{
		return uint64_t(padded) * rows * channels + 131072;
	}

	struct Launch
	{
		uint32_t gridX = 0, gridY = 1;
		uint32_t count = 0;   // of args
		uint64_t args[9]{};
	};

	// A conv's requantization: the flow nets' (posScale, shifts, clampV) or the U-Net's lower bound
	struct Numbers
	{
		uint32_t posScale = 0, shifts = 0;
		int32_t clampV = 0;
		int32_t lo = 0;
	};

	// outW x outH: the pixels the conv stores (a pooled or strided layer's output size); inWP, outWP: the tensors'
	// pixels per row; warps: of a block (the kernel is created with 32 * warps threads), pl: units a warp makes
	constexpr Launch Conv(const Variant& v, uint32_t outW, uint32_t outH, uint32_t inWP, uint32_t outWP, uint64_t in,
		uint64_t weights, uint64_t params, uint64_t out, uint32_t warps, uint32_t pl, const Numbers& n)
	{
		const uint32_t perUnit = (v.pool ? 4 : 8) * v.xt;   // output pixels of a unit's row
		const uint32_t unitsX = (outW + perUnit - 1) / perUnit, unitsY = outH;
		const uint64_t units = uint64_t(unitsX) * unitsY;
		const uint32_t blocks = v.cout / (v.cout == 16 ? 16 : 32);
		Launch launch;
		launch.gridX = uint32_t((units + uint64_t(warps) * pl - 1) / (uint64_t(warps) * pl));
		launch.gridY = (blocks + v.nd - 1) / v.nd;
		launch.count = 9;
		launch.args[0] = in; launch.args[1] = weights; launch.args[2] = params; launch.args[3] = out;
		launch.args[4] = uint64_t(outW) | uint64_t(outH) << 32;
		launch.args[5] = uint64_t(inWP) | uint64_t(outWP) << 32;
		launch.args[6] = uint64_t(unitsX) | uint64_t(unitsY) << 32;
		launch.args[7] = v.rq ? uint64_t(uint32_t(n.lo)) : uint64_t(n.posScale) | uint64_t(n.shifts) << 32;
		launch.args[8] = uint64_t(uint32_t(n.clampV)) | uint64_t(pl) << 32;
		return launch;
	}

	// Grids of the kernels with a thread per dword of a row: x over the row's dwords, y the rows
	constexpr uint32_t RowGrid(uint32_t w, uint32_t c, uint32_t warps) { return (w * (c / 4) + warps * 32 - 1) / (warps * 32); }

	// The up layers' input, w x h pixels of c channels; mode 1: skip is the first conv's copy of XeFG's input texture.
	// A thread makes a dword of the four pixels over a low-res one
	constexpr Launch Up(uint32_t w, uint32_t h, uint32_t c, uint32_t mode, uint32_t lowWP, uint32_t skipWP, uint32_t outWP,
		uint64_t low, uint64_t skip, uint64_t out, uint32_t warps)
	{
		Launch launch{ RowGrid((w + 1) / 2, c, warps), (h + 1) / 2, 7 };
		launch.args[0] = low; launch.args[1] = skip; launch.args[2] = out;
		launch.args[3] = uint64_t(w) | uint64_t(h) << 32;
		launch.args[4] = uint64_t(lowWP) | uint64_t(outWP) << 32;
		launch.args[5] = uint64_t(c) | uint64_t(mode) << 32;
		launch.args[6] = skipWP;
		return launch;
	}

	// One of the port's tensors ([c / 16][portRows][portWP][16]) into a PM one, or (back) a PM one into it
	constexpr Launch Convert(bool back, uint32_t w, uint32_t h, uint32_t c, uint32_t portWP, uint32_t portRows, uint32_t pmWP,
		uint64_t src, uint64_t dst, uint32_t warps)
	{
		Launch launch{ RowGrid(w, c, warps), h, 5 };
		launch.args[0] = src; launch.args[1] = dst;
		launch.args[2] = uint64_t(w) | uint64_t(h) << 32;
		launch.args[3] = back ? uint64_t(pmWP) | uint64_t(portWP) << 32 : uint64_t(portWP) | uint64_t(pmWP) << 32;
		launch.args[4] = uint64_t(portRows) | uint64_t(c) << 32;
		return launch;
	}

	// The port's weight tiles into a conv's fragments; ordered: the conv's input is a tensor in storage order
	constexpr Launch RepackWeights(int cin, int cout, bool ordered, int sm, uint64_t src, uint64_t dst, uint32_t warps)
	{
		const Geometry g = GeometryOf(cin, cout, sm);
		const uint64_t dwords = uint64_t(cout / g.ocb) * g.ks * g.stepBytes / 4;
		Launch launch{ uint32_t((dwords + warps * 32 - 1) / (warps * 32)), 1, 4 };
		launch.args[0] = src; launch.args[1] = dst;
		launch.args[2] = uint64_t(uint32_t(cin)) | uint64_t(uint32_t(cout)) << 32;
		launch.args[3] = ordered;
		return launch;
	}

	// split: the source is cout scales, then cout biases (the U-Net's); else (bias, negative scale) pairs
	constexpr Launch RepackParams(uint32_t cout, bool split, uint64_t src, uint64_t dst, uint32_t warps)
	{
		Launch launch{ (cout + warps * 32 - 1) / (warps * 32), 1, 3 };
		launch.args[0] = src; launch.args[1] = dst;
		launch.args[2] = uint64_t(cout) | uint64_t(split) << 32;
		return launch;
	}

	// The self-test (selftest_fill, selftest): 32 lanes x 64 bytes of fragments, 130 words of answer
	constexpr uint32_t SelfTestDataBytes = 32 * 64, SelfTestWords = 130;
	constexpr uint32_t TestWord(uint32_t lane, uint32_t i)
	{
		return (lane * 0x9E3779B9u + i * 0x85EBCA6Bu + 0x7F4A7C15u) * 0xC2B2AE35u;
	}

	// Whether selftest's answer is the product of the fragments selftest_fill wrote, with the multiply's registers
	// where NVIDIA documents them for mma.sync (m16n8k32, or m8n8k16 for the kernels of sm 75): groupID = lane >> 2,
	// threadID_in_group = lane % 4, elements from a register's low byte up. sm: what the kernels were built for
	inline bool SelfTestPasses(const uint32_t* answer, uint32_t& sm)
	{
		if (answer[128] >> 16 != 0xC0DA || (answer[129] != 32 && answer[129] != 16))
			return false;
		sm = answer[128] & 0xFFFF;
		const bool wide = answer[129] == 32;
		int8_t a[16][32]{}, b[32][8]{};
		const auto byteOf = [](uint32_t lane, uint32_t first, uint32_t i)
			{ return int8_t(TestWord(lane, first + i / 4) >> (8 * (i % 4))); };
		for (uint32_t lane = 0; lane < 32; lane++)
		{
			const uint32_t g = lane >> 2, t = lane & 3;
			if (wide)
			{
				for (uint32_t i = 0; i < 16; i++)
					a[(i < 4 || (i >= 8 && i < 12)) ? g : g + 8][t * 4 + (i & 3) + (i >= 8 ? 16 : 0)] = byteOf(lane, 0, i);
				for (uint32_t i = 0; i < 8; i++)
					b[t * 4 + (i & 3) + (i >= 4 ? 16 : 0)][g] = byteOf(lane, 4, i);
			}
			else
				for (uint32_t i = 0; i < 4; i++)
				{
					a[g][t * 4 + i] = byteOf(lane, 0, i);
					b[t * 4 + i][g] = byteOf(lane, 4, i);
				}
		}
		for (uint32_t lane = 0; lane < 32; lane++)
			for (uint32_t i = 0; i < 4; i++)
			{
				uint32_t expected = 0;
				if (i < (wide ? 4u : 2u))
				{
					const uint32_t row = (lane >> 2) + (wide && i >= 2 ? 8 : 0), column = (lane & 3) * 2 + (i & 1);
					expected = TestWord(lane, 8 + i);
					for (uint32_t k = 0; k < (wide ? 32u : 16u); k++)
						expected += uint32_t(int32_t(a[row][k]) * int32_t(b[k][column]));
				}
				if (answer[lane * 4 + i] != expected)
					return false;
			}
		return true;
	}
} // namespace PortCuda
