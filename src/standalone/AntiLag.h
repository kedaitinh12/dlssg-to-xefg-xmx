#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Tells a Radeon's driver that frames are generated. Its Anti-Lag, where the player has turned it on, waits in Present for the graphics card to reach
// one of the last presents, up to 200 ms, when it takes every present for one of the game's. OpenNR-OptiScaler (GPL-3.0-or-later, OpenFG_Pacer.cpp,
// FrameGenDeclaration) found that with four presents and more for a picture of the game, and what ends it: before a present the driver hears of a
// generated frame, then of a real one. Nothing is turned on or off by that.
// The interface is of AMD's Anti-Lag 2 SDK (ffx_antilag2_dx12.h, MIT, Copyright (c) 2024 Advanced Micro Devices, Inc.).

#include <d3d12.h>
#include <wrl/client.h>

#include <cstdint>

namespace xemfg_standalone
{

struct DECLSPEC_UUID("44085fbe-e839-40c5-bf38-0ebc5ab4d0a6") RadeonAntiLag : public IUnknown
{
	virtual HRESULT STDMETHODCALLTYPE UpdateAntiLagState(void* data) = 0;
};

class AntiLagNotice
{
public:
	static constexpr uint32_t kLeastFrames = 4u; // for a picture of the game

	// Before a present, with how many of them there are for a picture of the game. True: this is the first time that the driver was told
	bool Tell(ID3D12Device* device, uint32_t frames) noexcept
	{
		if (frames < kLeastFrames || refused_)
			return false;
		const bool first = !driver_;
		if (first)
		{
			using Make = HRESULT(__cdecl*)(IUnknown*, REFIID, void**);
			const HMODULE module = GetModuleHandleW(sizeof(void*) == 8u ? L"amdxc64.dll" : L"amdxc32.dll");
			const auto make = module ? reinterpret_cast<Make>(GetProcAddress(module, "AmdExtD3DCreateInterface")) : nullptr;
			if (!make || FAILED(make(device, __uuidof(RadeonAntiLag), reinterpret_cast<void**>(driver_.ReleaseAndGetAddressOf()))) || !driver_)
			{
				refused_ = true;
				return false;
			}
		}
		Data data{ sizeof(Data), 2u, kSaysWhich | kGenerated, 0u, {} };
		if (FAILED(driver_->UpdateAntiLagState(&data)))
		{
			refused_ = true;
			return false;
		}
		data.flags = kSaysWhich;
		(void)driver_->UpdateAntiLagState(&data);
		return first;
	}
	bool Refused() const noexcept { return refused_; }

private:
	enum : uint32_t { kSaysWhich = 4u, kGenerated = 8u };
	struct Data // APIData_v2
	{
		uint32_t size, version, flags;
		uint64_t frame;
		uint64_t reserved[19];
	};
	static_assert(sizeof(Data) == 176u);

	Microsoft::WRL::ComPtr<RadeonAntiLag> driver_;
	bool refused_ = false;
};

} // namespace xemfg_standalone
