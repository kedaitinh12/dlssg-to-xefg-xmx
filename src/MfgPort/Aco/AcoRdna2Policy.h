#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// ACO's kernels for RDNA 2 (RX 6000, and the graphics of some processors), which has no matrix cores: the layers of the motion networks and of the U-Net on dot
// products, for both of XeFG's models that run on them. AcoUNetPolicy.h has the file, the descriptors and the rest that is the same as on RDNA 3 and 4. No Windows
// and no Direct3D here.
//
// The kernels are the ones that the mod has for these cards on Vulkan under the same names (tools/aco/BuildAcoRdna2.py). What is in their push constants and at
// which binding each buffer is stays the same, too: the constants come first among the 48, and the buffer of binding n is the n-th descriptor behind them.

#include "AcoRdna2Kernels.h"
#include "AcoUNetPolicy.h"

#include <iterator>
#include <string_view>

namespace xefg_aco
{

inline constexpr size_t kRdna2Kernels = std::size(kAcoRdna2Kernels);

// Only by the card's own number, never by its name. Which number is which chip: pci.ids and Mesa
constexpr Chip Rdna2ChipOf(uint32_t vendor, uint32_t device) noexcept
{
	if (vendor != 0x1002u)
		return {};
	switch (device)
	{
	case 0x163fu: case 0x1435u: return { 0x39u, Family::Rdna2, "gfx1033" }; // Steam Deck
	case 0x1681u: case 0x164du: return { 0x3du, Family::Rdna2, "gfx1035" }; // Rembrandt: 660M, 680M
	case 0x164eu: case 0x1506u: case 0x13c0u: return { 0x45u, Family::Rdna2, "gfx1036" }; // Raphael, Mendocino, Granite Ridge
	default: break;
	}
	if (device >= 0x73a0u && device <= 0x73bfu)
		return { 0x36u, Family::Rdna2, "gfx1030" }; // RX 6800 to 6950
	if (device >= 0x73c0u && device <= 0x73dfu)
		return { 0x37u, Family::Rdna2, "gfx1031" }; // RX 6700
	if (device >= 0x73e0u && device <= 0x73ffu && device != 0x73f0u)
		return { 0x38u, Family::Rdna2, "gfx1032" }; // RX 6600. 0x73f0 is an RX 7600M
	if (device >= 0x7420u && device <= 0x743fu)
		return { 0x3eu, Family::Rdna2, "gfx1034" }; // RX 6400 and 6500
	return {};
}

// The kernel of that name, and its place in the file. Null: there is none
constexpr const AcoRdna2Kernel* Rdna2KernelOf(std::string_view name) noexcept
{
	for (const AcoRdna2Kernel& k : kAcoRdna2Kernels)
		if (name == k.name)
			return &k;
	return nullptr;
}

// The 48 root constants of a dispatch
struct Rdna2Words
{
	uint32_t words[48]{};
	uint32_t used = 16u;
	bool valid = true;

	void Constants(std::span<const uint32_t> from) noexcept
	{
		valid = valid && from.size() <= 16u;
		for (size_t i = 0u; i < from.size() && i < 16u; ++i)
			words[i] = from[i];
	}
	void Buffer(uint32_t binding, const Chip& chip, const Memory& m) noexcept
	{
		Pass pass; // checks the address
		pass.Buffer(binding, chip, m);
		valid = valid && pass.valid;
		if (!valid)
			return;
		for (uint32_t i = 16u + 4u * binding; i < 20u + 4u * binding; ++i)
			words[i] = pass.words[i];
		used = (std::max)(used, 20u + 4u * binding);
	}
};

} // namespace xefg_aco
