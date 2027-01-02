#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// fsr4-shader-performance-overrides has an archive for each kind of graphics card. The package has all four in XeMFG-SR\fsr4, and this says which one is for
// this card, by its author's list. Every one of them runs on every card that it names at all, the right one is the quickest.

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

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

// The upscalers with FSR 4 that are tried one after the other, below XeMFG-SR: what somebody has put there, the one for the matrix units of Intel's Arc graphics
// (it is made for OptiScaler and has the name that it has there), and the one for this card.
// matrixUnits: an Intel card that has them. On one without, that file shows magenta in place of the picture. known: whose card it is
inline std::vector<std::wstring> Fsr4Files(uint32_t vendor, uint32_t rdna, std::string_view name, bool lossy, bool matrixUnits = false, bool known = true)
{
	const std::wstring file = L"amd_fidelityfx_upscaler_dx12.dll", kind = lossy ? L"lossy\\" : L"exact\\";
	std::vector<std::wstring> all{ kind + file };
	if (matrixUnits)
	{
		all.push_back(L"arc\\" + file);
		all.push_back(L"arc\\nvngx.dll");
	}
	if (const wchar_t* const folder = known ? Fsr4Folder(vendor, rdna, name) : nullptr)
		all.push_back(folder + kind + file);
	return all;
}

} // namespace xemfg_standalone
