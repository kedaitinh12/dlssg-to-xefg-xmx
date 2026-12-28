#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// The mod's own ray reconstruction (experimental, off by default): the temporal viewport filter of Intel's Open Image Denoise 3.0 (KpuFilter.h), which
// takes the noise out and upscales. An OptiScaler with plugin API 3 lists it among its ray reconstruction upscalers. It needs no dll of the player's and
// no matrix cores: any card with 4 x 8-bit dot products. DX12 only.
//
// Its shaders and the network's weights (Apache-2.0) are in the package, in xefg_mfg_programs\own_rr (tools/BuildOwnRr.ps1).

#include "../NGX.h"

#include <cstdint>
#include <string>

namespace own_rr
{

inline constexpr char kName[] = "Open Image Denoise (dlssg-to-xefg)"; // in OptiScaler's list

struct Status
{
	std::string why;    // it can't do this game's pictures
	std::string waves;  // which kernels were the fastest, once that is known
	float ms = 0.0f;    // on the graphics card, of a picture
	uint32_t width = 0u, height = 0u, outWidth = 0u, outHeight = 0u, megabytes = 0u;
	uint64_t done = 0u; // pictures that the network made
	bool ready = false; // the driver has the network's kernels
};
Status GetStatus();

// NVSDK_NGX_D3D12_* for OptiScaler's RegisterProvider, nullptr for those that it can do without
void* GetProc(void*, const char* name) noexcept;

} // namespace own_rr
