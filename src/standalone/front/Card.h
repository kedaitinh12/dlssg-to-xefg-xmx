#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Which graphics card a game's Direct3D 12 device is on, for the upscalers that are for some cards only.

#include "../../WineCompat.h"
#include "../../vulkan/VulkanPolicy.h"

#include <d3d12.h>
#include <dxgi1_4.h>
#include <wrl/client.h>

#include <cstdint>

namespace xemfg_standalone
{

// The graphics card of this device. All 0: Windows doesn't say
struct Card
{
	uint32_t vendor = 0u, device = 0u; // as PCI counts them
	char name[160]{};
};
inline Card CardOf(ID3D12Device* device) noexcept
{
	const HMODULE dxgi = GetModuleHandleW(L"dxgi.dll"); // the front doesn't import it
	const auto make = reinterpret_cast<HRESULT(WINAPI*)(REFIID, void**)>(dxgi ? GetProcAddress(dxgi, "CreateDXGIFactory1") : nullptr);
	Microsoft::WRL::ComPtr<IDXGIFactory4> factory;
	Microsoft::WRL::ComPtr<IDXGIAdapter> adapter;
	DXGI_ADAPTER_DESC d{};
	Card card;
	if (!make || FAILED(make(IID_PPV_ARGS(&factory))) || FAILED(factory->EnumAdapterByLuid(device->GetAdapterLuid(), IID_PPV_ARGS(&adapter))) || FAILED(adapter->GetDesc(&d)))
		return card;
	card.vendor = d.VendorId;
	card.device = d.DeviceId;
	WideCharToMultiByte(CP_UTF8, 0, d.Description, -1, card.name, static_cast<int>(sizeof(card.name) - 1u), nullptr, nullptr);
	return card;
}

// Intel's with matrix units (XMX): the Arc cards, and the graphics of some processors
inline bool HasMatrixUnits(const Card& card) noexcept { return VulkanPolicy::HasMatrixUnits(VulkanPolicy::ClassifyIntelArch(card.vendor, card.device, card.name)); }

// Whether the file for those can run. In a Direct3D game it needs a part of Intel's driver for Windows, igdext64.dll. Wine and Proton have none, and the picture would be magenta
inline bool RunsArcFile(const Card& card) noexcept
{
	return HasMatrixUnits(card) && (!WineCompat::IsWineOrProton() || SearchPathW(nullptr, L"igdext64.dll", nullptr, 0u, nullptr, nullptr) != 0u);
}

// Before a file for those is loaded: it asks by a message box where it thinks that there are none, and nobody sees that one behind a game
inline void NoMessageBoxes() noexcept
{
	if (!GetEnvironmentVariableW(L"FSR4_XMX_NO_DIALOG", nullptr, 0u))
		SetEnvironmentVariableW(L"FSR4_XMX_NO_DIALOG", L"1");
}

} // namespace xemfg_standalone
