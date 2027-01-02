#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Made by tools/aco/BuildAcoRdna2.py: the kernels of aco_rdna2.bin in their order. The names are those that the same kernels have on Vulkan.

#include <cstdint>

namespace xefg_aco
{

struct AcoRdna2Kernel
{
	const char* name;
	enum What : uint8_t { Motion, UNet, Up } what; // a layer of the motion networks, one of the U-Net, the pass that enlarges what its layer 5 reads
	uint32_t layer, threads;                       // of the U-Net, and of a group
	uint32_t LANES, WAVES, OC, PX, KSPLIT, OSPLIT, BSPLIT, TW;
	bool patch, channelsFirst;
};

inline constexpr AcoRdna2Kernel kAcoRdna2Kernels[]{
	{ "AcoCoarseSmall", AcoRdna2Kernel::Motion, 0u, 96u, 32u, 3u, 16u, 1u, 3u, 1u, 1u, 0u, false, false },
	{ "AcoRefine", AcoRdna2Kernel::Motion, 0u, 64u, 32u, 2u, 16u, 1u, 1u, 1u, 1u, 0u, false, false },
	{ "AcoUNet3_o8w4P", AcoRdna2Kernel::UNet, 3u, 128u, 32u, 4u, 8u, 1u, 1u, 1u, 1u, 0u, true, false },
	{ "AcoUNet4_o8p2w4B2P", AcoRdna2Kernel::UNet, 4u, 128u, 32u, 4u, 8u, 2u, 1u, 1u, 2u, 0u, true, false },
	{ "AcoUNet5_o16w4O2P", AcoRdna2Kernel::UNet, 5u, 128u, 32u, 4u, 16u, 1u, 1u, 2u, 1u, 0u, true, false },
	{ "AcoUNet6_o16w2B2P", AcoRdna2Kernel::UNet, 6u, 64u, 32u, 2u, 16u, 1u, 1u, 1u, 2u, 0u, true, false },
	{ "AcoUNet8_o16w2P", AcoRdna2Kernel::UNet, 8u, 64u, 32u, 2u, 16u, 1u, 1u, 1u, 1u, 0u, true, false },
	{ "AcoCoarseMedium", AcoRdna2Kernel::Motion, 0u, 96u, 32u, 3u, 8u, 1u, 3u, 1u, 1u, 0u, false, true },
	{ "AcoUNet4_o8w4O2P", AcoRdna2Kernel::UNet, 4u, 128u, 32u, 4u, 8u, 1u, 1u, 2u, 1u, 0u, true, false },
	{ "AcoUNet6_o16w4O2P", AcoRdna2Kernel::UNet, 6u, 128u, 32u, 4u, 16u, 1u, 1u, 2u, 1u, 0u, true, false },
	{ "AcoUNet8_o16p4w4P", AcoRdna2Kernel::UNet, 8u, 128u, 32u, 4u, 16u, 4u, 1u, 1u, 1u, 0u, true, false },
	{ "AcoCoarseLarge", AcoRdna2Kernel::Motion, 0u, 192u, 32u, 6u, 16u, 1u, 3u, 1u, 1u, 0u, false, false },
	{ "AcoUNet3_o8w4O2P", AcoRdna2Kernel::UNet, 3u, 128u, 32u, 4u, 8u, 1u, 1u, 2u, 1u, 0u, true, false },
	{ "AcoUNet5_o16w1P", AcoRdna2Kernel::UNet, 5u, 32u, 32u, 1u, 16u, 1u, 1u, 1u, 1u, 0u, true, false },
	{ "AcoUNet6_o8p2w4P", AcoRdna2Kernel::UNet, 6u, 128u, 32u, 4u, 8u, 2u, 1u, 1u, 1u, 0u, true, false },
	{ "AcoUNet8_o16p2w4P", AcoRdna2Kernel::UNet, 8u, 128u, 32u, 4u, 16u, 2u, 1u, 1u, 1u, 0u, true, false },
	{ "AcoUNetUp", AcoRdna2Kernel::Up, 0u, 64u, 32u, 2u, 16u, 1u, 1u, 1u, 1u, 0u, false, false },
	{ "AcoUNet1_o16w4O2P", AcoRdna2Kernel::UNet, 1u, 128u, 32u, 4u, 16u, 1u, 1u, 2u, 1u, 0u, true, false },
	{ "AcoUNet2_o16w2P", AcoRdna2Kernel::UNet, 2u, 64u, 32u, 2u, 16u, 1u, 1u, 1u, 1u, 0u, true, false },
	{ "AcoUNet10_o16p4w4P", AcoRdna2Kernel::UNet, 10u, 128u, 32u, 4u, 16u, 4u, 1u, 1u, 1u, 0u, true, false },
	{ "AcoUNet1_o8w2P", AcoRdna2Kernel::UNet, 1u, 64u, 32u, 2u, 8u, 1u, 1u, 1u, 1u, 0u, true, false },
	{ "AcoUNet2_o16w4O2P", AcoRdna2Kernel::UNet, 2u, 128u, 32u, 4u, 16u, 1u, 1u, 2u, 1u, 0u, true, false },
	{ "AcoUNet10_o16p2w2", AcoRdna2Kernel::UNet, 10u, 64u, 32u, 2u, 16u, 2u, 1u, 1u, 1u, 0u, false, false },
	{ "AcoUNet1_o16w4P", AcoRdna2Kernel::UNet, 1u, 128u, 32u, 4u, 16u, 1u, 1u, 1u, 1u, 0u, true, false },
	{ "AcoUNet10_o16p2w2P", AcoRdna2Kernel::UNet, 10u, 64u, 32u, 2u, 16u, 2u, 1u, 1u, 1u, 0u, true, false },
	{ "DeltaCoarseStride2", AcoRdna2Kernel::Motion, 0u, 192u, 32u, 6u, 32u, 1u, 3u, 1u, 1u, 0u, false, false },
	{ "DeltaRefineStride2", AcoRdna2Kernel::Motion, 0u, 32u, 32u, 1u, 32u, 1u, 1u, 1u, 1u, 0u, false, false },
	{ "DeltaUNetLayer7", AcoRdna2Kernel::UNet, 7u, 128u, 32u, 4u, 16u, 2u, 1u, 1u, 1u, 16u, true, false },
	{ "DeltaUNetLayer9", AcoRdna2Kernel::UNet, 9u, 128u, 32u, 4u, 16u, 2u, 1u, 1u, 1u, 16u, true, false },
};

// Which of them runs where, for a small picture, a medium one and a large one. -1: the layer has XeFG's textures, and none
struct AcoRdna2Size
{
	int8_t coarse, unet[12];
};
inline constexpr AcoRdna2Size kAcoRdna2Sizes[]{
	{ 0, { -1, 17, 18, 2, 3, 4, 5, 27, 6, 28, 19, -1 } },
	{ 7, { -1, 20, 21, 2, 8, 4, 9, 27, 10, 28, 22, -1 } },
	{ 11, { -1, 23, 18, 12, 8, 13, 14, 27, 15, 28, 24, -1 } },
};
inline constexpr int8_t kAcoRdna2CoarseDown = 25, kAcoRdna2Refine = 1, kAcoRdna2RefineDown = 26, kAcoRdna2Up = 16;

} // namespace xefg_aco
