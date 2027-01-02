// The numbers of XeFG's default network (model 18), read out of a libxess_fg.dll as a file: its int8 weights, biases and scales and
// the pattern the stem dithers with. None of the dll's code runs for it, and nothing of the numbers is in this dll: it knows the
// layers' sizes and a hash of each block, so another network or another way to store it is refused, never misread.
#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace Weights
{
	// In the order they run
	enum Layer : uint32_t
	{
		CoarseIn, CoarseDown, Coarse1, Coarse2, Coarse3, Coarse4, Coarse5, Coarse6, CoarseHead,
		RefineIn, RefineDown, Refine1, Refine2, Refine3, Refine4, Refine5, Refine6, RefineHead,
		Stem,
		UNet0, UNet1, UNet2, UNet3, UNet4, UNet5, UNet6, UNet7, UNet8, UNet9, UNet10, UNet11,
		Blend,
		LayerCount
	};

	struct Numbers
	{
		uint32_t inputs = 0;  // channels
		uint32_t outputs = 0;
		uint32_t taps = 0;    // 9 for 3x3
		std::vector<int8_t> weights; // [output][tap][input]
		// Of each output. The flow nets' are integers and the scale is the one for negative sums (0 in the heads), all others' are floats
		std::vector<uint32_t> scales;
		std::vector<uint32_t> biases;
		// The flow nets' only: the scale for positive sums, and what the scaled sums are divided by, as a power of two
		int32_t positive = 0;
		int32_t shift = 0;
	};

	struct Network
	{
		std::array<Numbers, LayerCount> layers;
		std::array<uint8_t, 32 * 32> dither{};
	};

	// Nothing where error then says what is missing in the file
	std::optional<Network> Read(std::span<const uint8_t> file, std::string& error);
} // namespace Weights
