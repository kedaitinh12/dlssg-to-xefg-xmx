#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Ray reconstruction for Radeon (experimental, off by default): a game's DLSS Ray Reconstruction is done by AMD's FSR Ray Regeneration, and FSR
// upscales the picture then. An OptiScaler with plugin API 3 lists it among its ray reconstruction upscalers. DX12, and AMD offers the denoiser for
// the RX 9000 series only.
//
// AMD's dlls aren't in the package: amd_fidelityfx_denoiser_dx12.dll and amd_fidelityfx_upscaler_dx12.dll of the FidelityFX SDK go beside this mod's
// dll, or beside OptiScaler's.

#include "../NGX.h"

#include <atomic>
#include <cstdint>
#include <string>

struct ID3D12Device;
struct ID3D12GraphicsCommandList;

namespace rr
{

inline constexpr char kName[] = "FSR Ray Regeneration"; // in OptiScaler's list

struct Options
{
	static constexpr int kStability = 50;     // with AMD's own, which is 100, signs that move and light that changes lag behind
	std::atomic<int> stability{ kStability }; // 0 .. 100 %: how much the denoiser holds on to what was there before. Less than 0: AMD's own
	std::atomic<int> detail{ 0 };     // 0 .. 50 %: how much of the light goes round the denoiser
	std::atomic<int> marked{ 0 };     // 0 .. 100 %: how much of what the game marks (rain, sparks) goes round it
	std::atomic<int> diffuse{ 0 }, reflections{ 0 }, particles{ 0 }; // what of the game's is used (RrSwitches.h)
};
inline Options options;

struct Status
{
	std::string denoiser, upscaler; // their versions, once they run
	std::string why;                // the picture is only upscaled, or nothing happens
	uint32_t width = 0u, height = 0u, outWidth = 0u, outHeight = 0u;
	uint64_t denoised = 0u, plain = 0u; // pictures
	uint64_t mended = 0u, resets = 0u;  // points that the denoiser broke, and how often its history was emptied for it
	std::string guides;                 // what of the game's is used, and what it gives but isn't
};
Status GetStatus();
void TryAgain() noexcept; // the player picked it, so it may although it ended a game (ChoiceTrial.h)

// NVSDK_NGX_D3D12_* for OptiScaler's RegisterProvider, nullptr for those that it can do without
void* GetProc(void*, const char* name) noexcept;

NGXResult Create(ID3D12GraphicsCommandList* list, const NGXParameter& parameters, NGXHandle** handle);
NGXResult Evaluate(ID3D12GraphicsCommandList* list, const NGXHandle* handle, const NGXParameter& parameters);
NGXResult Release(NGXHandle* handle);

} // namespace rr
