#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// fsr4-shader-performance-overrides has an archive for each kind of graphics card. The full package has all four in XeMFG-SR\fsr4, and this says which one is for
// this card, by its author's list. Every one of them runs on every card that it names at all, the right one is the quickest.

#include <cstdint>
#include <string_view>

namespace xemfg_standalone
{

// rdna: 2, 3 or 4 for a Radeon of that generation, 0 for another card. Null: FSR 4 isn't for this card, or AMD's own file is the one for it
inline constexpr const wchar_t* Fsr4Folder(uint32_t vendor, uint32_t rdna, std::string_view name) noexcept
{
	if (vendor == 0x1002u && (rdna == 0u || rdna == 4u)) // older ones only get a black picture from it, and an RX 9000 has another FSR 4
		return nullptr;
	const bool own = name.find("RX 6") != std::string_view::npos || name.find("RX 7") != std::string_view::npos || name.find("PRO W") != std::string_view::npos; // not built into a processor
	if (rdna == 2u)
		return own ? L"fsr4\\rx6000\\" : L"fsr4\\igpu-rdna2\\";
	return rdna == 3u && own ? L"fsr4\\rx7000\\" : L"fsr4\\igpu-rdna3\\"; // the second one is also the one for every other maker's
}

} // namespace xemfg_standalone
