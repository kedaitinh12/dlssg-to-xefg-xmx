#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Delta-FG's faster kernels for seven layers of model 18's networks on DX12 (Valarck82/Delta-FG Build 59, as DXIL since Build 73,
// GPL-3.0). A thread does more channels or pixels at once, which suits RDNA 2 in waves of 32. They write the same bytes as upstream's
// kernels, which go on running the other layers. No Windows types here: tools/D3D12ComposeCompare.cpp and the tests use this too.

#include "Dp4aPerformancePolicy.h"
#include "Dp4aShaders/PortDot.h"

#include <cstddef>
#include <cstdint>

namespace xefg_dp4a_fast
{

inline constexpr uint32_t kUNetLayers = 12u;

// As upstream's tables have them: how each kernel splits its work, which is how tools/BuildDeltaWarp.py compiles it. The blobs are
// filled in when the files are read. A U-Net layer without LANES has no faster kernel
struct Kernels
{
	PortDotConv coarseDown{ nullptr, 0u, 32u, 1u, 32u, 6u, 3u };
	PortDotConv coarseConv{}; // Delta-FG has none
	PortDotConv refineDown{ nullptr, 0u, 32u, 1u, 32u, 1u, 1u };
	PortDotConv refineConv{ nullptr, 0u, 16u, 1u, 32u, 8u, 4u };
	PortUNetDotVariant unet[kUNetLayers]{
		{ nullptr, 0u, 16u, 1u, 32u, 4u, 1u, 1u, 0u, true, false }, {}, {}, {}, {}, {}, {},
		{ nullptr, 0u, 16u, 2u, 32u, 4u, 1u, 1u, 16u, true, true }, {},
		{ nullptr, 0u, 16u, 2u, 32u, 4u, 1u, 1u, 16u, true, true }, {},
		{ nullptr, 0u, 16u, 2u, 32u, 4u, 1u, 1u, 16u, true, true },
	};
	PortUNetDotVariant up{}; // the pass that enlarges what the U-Net's layer 5 reads. Only ACO's
	bool scaled = false; // its U-Net's first and last layers are those of a smaller U-Net, which have buffers where the others have XeFG's textures
};

struct Item
{
	const char* name;    // In manifest.json; the file is <name>.dxil
	uint32_t part;       // kDotPortPart*: a part runs either all of its fast kernels or none
	uint32_t unetLayer;  // Only with kDotPortPartUNet
};

inline constexpr Item kItems[] = {
	{ "D12NetCoarseDown", xefg_dp4a_perf::kDotPortPartCoarse, 0u },
	{ "D12NetRefineDown", xefg_dp4a_perf::kDotPortPartRefine, 0u },
	{ "D12NetRefineConv", xefg_dp4a_perf::kDotPortPartRefine, 0u },
	{ "D12NetUNet0", xefg_dp4a_perf::kDotPortPartUNet, 0u },
	{ "D12NetUNet7", xefg_dp4a_perf::kDotPortPartUNet, 7u },
	{ "D12NetUNet9", xefg_dp4a_perf::kDotPortPartUNet, 9u },
	{ "D12NetUNet11", xefg_dp4a_perf::kDotPortPartUNet, 11u },
};
inline constexpr uint32_t kItemCount = static_cast<uint32_t>(sizeof(kItems) / sizeof(kItems[0]));
inline constexpr uint8_t kAllParts = 7u;

// The three of the motion networks once more, with their loop over the taps left a loop: less than half the instructions on an RX 6000, whose instruction cache
// has 32 KB. They split their work as the ones above do, so the numbers of Kernels are theirs as well. By ConvOf's item
inline constexpr const char* kLoopItems[] = { "D12NetLoopsCoarseDown", "D12NetLoopsRefineDown", "D12NetLoopsRefineConv" };
inline constexpr uint32_t kLoopItemCount = static_cast<uint32_t>(sizeof(kLoopItems) / sizeof(kLoopItems[0]));

inline constexpr PortDotConv& ConvOf(Kernels& k, uint32_t item) noexcept
{
	return item == 0u ? k.coarseDown : item == 1u ? k.refineDown : k.refineConv;
}

// Kernels for the motion networks alone: upstream's run the whole U-Net
inline constexpr Kernels WithoutUNet() noexcept
{
	Kernels k;
	for (PortUNetDotVariant& layer : k.unet)
		layer = {};
	return k;
}

inline constexpr void SetBlob(Kernels& k, uint32_t item, const uint8_t* data, size_t size) noexcept
{
	if (item >= kItemCount)
		return;
	if (kItems[item].part == xefg_dp4a_perf::kDotPortPartUNet)
	{
		k.unet[kItems[item].unetLayer].blob = data;
		k.unet[kItems[item].unetLayer].size = size;
		return;
	}
	PortDotConv& c = ConvOf(k, item);
	c.blob = data;
	c.size = size;
}

} // namespace xefg_dp4a_fast
