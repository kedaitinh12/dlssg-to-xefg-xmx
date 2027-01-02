// From Valarck's fork (https://github.com/Valarck82/xefg-FakeMichau-tuned-by-Valarck, src/TunedProducts.h, GPL-3.0)
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <span>
#include <unordered_map>
#include <vector>

// The fusion U-Net's convs with fewer products (PortUNetProducts.comp): from XeFG's weights, which the dll only has once XeFG runs,
// the products that each layer takes, and its kernels with them written in the code. Nothing here is the GPU's
namespace Products
{
	// In a template: a made up weight, this and the product's number, and a 0 that has to be there for a sum's first product to be added to
	constexpr uint32_t Mark = 0x5E000000, Zero = 0x5D000000;

	// The weights that a template's product takes, 4 int8 per dword: none, one, or up to three that add up to what doesn't fit in one
	using Weights = std::array<uint32_t, 3>;

	struct Lists
	{
		// [16 outputs (the slice)][16 inputs][row][sum][dword of the inputs][output of the slice], as the templates number them
		std::vector<Weights> products;
		std::vector<int32_t> start; // what the sums S and D of each output start at
	};

	// weights: the port's, [16 outputs][3 rows x 3 columns][16 inputs][output][input]. first: layer 0, whose input takes 128 less.
	// Two conv positions' sums, x their four columns: P0 = (x0 - x2) g0, P1 = (x1 - x3) g2, S = (x1 + x2) (g0 + g1 + g2) and
	// D = (x2 - x1) (g0 - g1 + g2) give twice each: S + D + 2 P0 and S - D - 2 P1. The inputs' sums go to the shader's products with
	// 1 or 128 less, so that they fit in a byte: start gives it back. Empty: a sum doesn't fit in three weights
	inline Lists MakeLists(const int8_t* weights, uint32_t cin, uint32_t cout, bool first)
	{
		const uint32_t blocks = cin / 16;
		Lists lists{ std::vector<Weights>(size_t(cout / 16) * blocks * 3 * 4 * 4 * 16), std::vector<int32_t>(cout * 2) };
		size_t at = 0;
		for (uint32_t slice = 0; slice < cout / 16; slice++)
			for (uint32_t b = 0; b < blocks; b++)
				for (uint32_t row = 0; row < 3; row++, at += 4 * 4 * 16)
					for (uint32_t i = 0; i < 16 * 16; i++)
					{
						const uint32_t output = i / 16, input = i % 16;
						const auto g = [&](uint32_t column) -> int
							{ return weights[(((slice * 9 + row * 3 + column) * blocks + b) * 16 + output) * 16 + input]; };
						const int sums[4] = { g(0), g(2), g(0) + g(1) + g(2), g(0) - g(1) + g(2) };
						for (uint32_t m = 0; m < 4; m++)
						{
							int rest = sums[m];
							for (uint32_t& dword : lists.products[at + (m * 4 + input / 4) * 16 + output])
							{
								const int part = std::clamp(rest, -128, 127);
								dword |= uint32_t(part & 0xFF) << (input % 4 * 8);
								rest -= part;
							}
							if (rest)
								return {}; // only a weight of -128 between two of 127 gets here
						}
						int32_t* start = &lists.start[(slice * 16 + output) * 2];
						start[0] += sums[0] - sums[1] + (first ? -128 : 128) * sums[2];
						start[1] += sums[0] + sums[1] + sums[3];
					}
		return lists;
	}

	// A layer's kernel for a slice: its template with each product repeated for the weights it takes, one after another. products: the
	// slice's. Empty: the template isn't as expected
	inline std::vector<uint32_t> Fill(std::span<const uint32_t> code, uint32_t slice, std::span<const Weights> products)
	{
		constexpr uint32_t OpConstant = 43, OpSpecConstant = 50, OpCopyObject = 83, OpIAdd = 128, OpSDot = 4450;
		std::vector<uint32_t> out(code.begin(), code.begin() + 5);
		out.reserve(code.size() * 3 / 2); // out[3]: the first id that's free
		std::unordered_map<uint32_t, std::array<uint32_t, 3>> constants; // by a made up weight's id, the ones of its real weights or 0
		std::unordered_map<uint32_t, const uint32_t*> dots;              // the products left for the sum that they go to
		const auto put = [&](std::initializer_list<uint32_t> words) { out.insert(out.end(), words); };
		size_t added = 0;

		for (size_t i = 5; i < code.size(); i += code[i] >> 16)
		{
			const uint32_t* in = &code[i];
			const uint32_t op = in[0] & 0xFFFF, words = in[0] >> 16;
			if (!words || i + words > code.size())
				return {};

			if (op == OpConstant && words == 4 && in[3] >= Mark && in[3] - Mark < products.size())
			{
				auto& ids = constants[in[2]] = {};
				for (uint32_t k = 0; k < 3; k++)
					if (const uint32_t weights = products[in[3] - Mark][k])
						put({ in[0], in[1], ids[k] = k ? out[3]++ : in[2], weights });
			}
			else if (op == OpConstant && words == 4 && in[3] == Zero)
				put({ in[0], in[1], in[2], 0 });
			else if (op == OpSpecConstant)
				put({ in[0], in[1], in[2], slice });
			else if (op == OpSDot && constants.contains(in[4]))
				dots[in[2]] = in;
			else if (const auto dot = op == OpIAdd ? dots.find(in[words - 1]) : dots.end(); dot != dots.end())
			{
				uint32_t sum = in[3];
				const uint32_t* product = dot->second;
				for (const uint32_t weights : constants[product[4]])
					if (weights)
					{
						const uint32_t id = out[3]++, to = out[3]++;
						put({ product[0], product[1], id, product[3], weights, product[5] });
						put({ in[0], in[1], to, sum, id });
						sum = to;
					}
				put({ 4 << 16 | OpCopyObject, in[1], in[2], sum });
				added++;
			}
			else
				out.insert(out.end(), in, in + words);
		}
		return added == products.size() ? out : std::vector<uint32_t>{};
	}
}
