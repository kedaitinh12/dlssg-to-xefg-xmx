#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// The fusion U-Net's layers with fewer products (Dp4aShaders/src/PortUNetProducts.comp): from XeFG's weights, what the shader's products take,
// and the shader with them in it. After TunedProducts.h of Valarck's dlssg-to-xefg (v20.1, commit 4c0aca3, GPL-3.0). Nothing of Windows here:
// the tests build it on Linux.

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <span>
#include <unordered_map>
#include <vector>

namespace xefg_unet_products
{

// In a template: a made up weight, which is this and the product's number, and the 0 that a sum begins with. The build script's PRODUCT_MARK and
// PRODUCT_ZERO
constexpr uint32_t kMark = 0x5E000000u, kZero = 0x5D000000u;

// The weights that a template's product takes, 4 of int8 in a dword: none, one, or up to three that add up to what doesn't fit in one
using Weights = std::array<uint32_t, 3>;

struct Lists
{
	std::vector<Weights> products; // [slice][block of 16 inputs][row][sum][dword of the inputs][output of the slice], as the templates count them
	std::vector<int32_t> start;    // of each output, what its sums S and D start at
};

constexpr size_t WeightBytes(uint32_t cin, uint32_t cout) noexcept { return size_t{ cin } * cout * 9u; }
constexpr size_t ProductsPerSlice(uint32_t cin) noexcept { return size_t{ cin } / 16u * 3u * 4u * 4u * 16u; }

// weights: as the port has them (PortRepackUNet), [slice][row][column][block of 16 inputs][output][input].
//
// Two conv positions beside each other share their inputs' columns x0 .. x3. With a row's weights g0, g1, g2:
//   P0 = (x0 - x2) g0, P1 = (x1 - x3) g2, S = (x1 + x2) (g0 + g1 + g2), D = (x2 - x1) (g0 - g1 + g2)
// and twice their sums are S + D + 2 P0 and S - D - 2 P1. The shader's differences are 1 less and its sums 128 less, so that they fit in a
// byte: start gives that back. first: layer 0, whose inputs are 128 less than what is read.
// Empty: a sum doesn't fit in three weights
inline Lists MakeLists(std::span<const int8_t> weights, uint32_t cin, uint32_t cout, bool first)
{
	if (cin % 16u != 0u || cout % 16u != 0u || weights.size() != WeightBytes(cin, cout))
		return {};
	const uint32_t blocks = cin / 16u;
	Lists lists{ std::vector<Weights>(ProductsPerSlice(cin) * (cout / 16u)), std::vector<int32_t>(size_t{ cout } * 2u) };
	Weights* group = lists.products.data(); // of a block and a row: [sum][dword][output]
	for (uint32_t slice = 0; slice < cout / 16u; ++slice)
		for (uint32_t block = 0; block < blocks; ++block)
			for (uint32_t row = 0; row < 3u; ++row, group += 4u * 4u * 16u)
				for (uint32_t output = 0; output < 16u; ++output)
					for (uint32_t input = 0; input < 16u; ++input)
					{
						int g[3];
						for (uint32_t column = 0; column < 3u; ++column)
							g[column] = weights[(((slice * 9u + row * 3u + column) * blocks + block) * 16u + output) * 16u + input];
						const int sums[4] = { g[0], g[2], g[0] + g[1] + g[2], g[0] - g[1] + g[2] };
						for (uint32_t m = 0; m < 4u; ++m)
						{
							int rest = sums[m];
							for (uint32_t& dword : group[(m * 4u + input / 4u) * 16u + output])
							{
								const int part = std::clamp(rest, -128, 127);
								dword |= static_cast<uint32_t>(part & 0xFF) << (input % 4u * 8u);
								rest -= part;
							}
							if (rest != 0) // only -128 between two of 127 gets here
								return {};
						}
						int32_t* const start = &lists.start[(size_t{ slice } * 16u + output) * 2u];
						start[0] += sums[0] - sums[1] + (first ? -128 : 128) * sums[2];
						start[1] += sums[0] + sums[1] + sums[3];
					}
	return lists;
}

// What bindings 3 and 4 read, one after the other: half the scale and the bias of each output, then start. scales: the port's params, the
// scale of each output, then the bias of each
inline std::vector<uint32_t> MakeParams(std::span<const float> scales, const Lists& lists)
{
	const size_t cout = scales.size() / 2u;
	std::vector<uint32_t> params;
	params.reserve(cout * 4u);
	for (size_t i = 0; i < cout; ++i)
	{
		params.push_back(std::bit_cast<uint32_t>(scales[i] * 0.5f));
		params.push_back(std::bit_cast<uint32_t>(scales[cout + i]));
	}
	for (const int32_t value : lists.start)
		params.push_back(static_cast<uint32_t>(value));
	return params;
}

// A layer's kernel for a slice of 16 outputs: its template with each product as often as it takes weights, one after another. products: the
// slice's. Empty: the template isn't as it should be
inline std::vector<uint32_t> Fill(std::span<const uint32_t> code, uint32_t slice, std::span<const Weights> products)
{
	constexpr uint32_t kOpConstant = 43u, kOpSpecConstant = 50u, kOpCopyObject = 83u, kOpIAdd = 128u, kOpSDot = 4450u;
	if (code.size() < 5u || products.empty())
		return {};
	std::vector<uint32_t> out(code.begin(), code.begin() + 5);
	out.reserve(code.size() * 3u / 2u);
	const auto newId = [&out] { return out[3]++; }; // the module's bound
	const auto put = [&out](std::initializer_list<uint32_t> words) { out.insert(out.end(), words); };
	std::unordered_map<uint32_t, std::array<uint32_t, 3>> constants; // by a made up weight's id, the ids of its real ones, 0: none
	std::unordered_map<uint32_t, const uint32_t*> dots;              // by its id, a product that hasn't been added to its sum yet
	size_t added = 0;

	for (size_t i = 5; i < code.size(); i += code[i] >> 16u)
	{
		const uint32_t* const in = &code[i];
		const uint32_t op = in[0] & 0xFFFFu, words = in[0] >> 16u;
		if (words == 0u || i + words > code.size())
			return {};

		if (op == kOpConstant && words == 4u && in[3] >= kMark && in[3] - kMark < products.size())
		{
			auto& ids = constants[in[2]] = {};
			for (uint32_t k = 0; k < 3u; ++k)
				if (const uint32_t weights = products[in[3] - kMark][k])
				{
					ids[k] = k == 0u ? in[2] : newId();
					put({ in[0], in[1], ids[k], weights });
				}
		}
		else if (op == kOpConstant && words == 4u && in[3] == kZero)
			put({ in[0], in[1], in[2], 0u });
		else if (op == kOpSpecConstant && words == 4u)
			put({ in[0], in[1], in[2], slice });
		else if (op == kOpSDot && words >= 6u && constants.contains(in[4]))
			dots[in[2]] = in;
		else if (const auto dot = op == kOpIAdd ? dots.find(in[4]) : dots.end(); dot != dots.end())
		{
			const uint32_t* const product = dot->second;
			uint32_t sum = in[3];
			for (const uint32_t weights : constants[product[4]])
				if (weights != 0u)
				{
					const uint32_t id = newId(), to = newId();
					put({ product[0], product[1], id, product[3], weights, product[5] });
					put({ in[0], in[1], to, sum, id });
					sum = to;
				}
			put({ 4u << 16u | kOpCopyObject, in[1], in[2], sum });
			++added;
		}
		else
			out.insert(out.end(), in, in + words);
	}
	return added == products.size() ? out : std::vector<uint32_t>{};
}

} // namespace xefg_unet_products
