#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// OpenSR (github.com/OpenNeuralRendering/OpenSR, GPL-3.0-or-later): the networks K, L and M of NVIDIA's DLSS on Radeon graphics cards, with
// kernels of its own. OpenSrRuntime.dll is the player's to get, like the nvngx_dlss.dll that it reads the networks from. By itself here for
// the test, which has functions of its own.

#include "Upscaler.h"

#define OPENSR_STATIC // nothing is linked: the dll is asked for its functions
#include "../../../third_party/opensr/opensr_api.h"

namespace xemfg_standalone
{

// The maker of the graphics card, as PCI counts them. 0: Windows doesn't say
uint32_t VendorOf(ID3D12Device* device) noexcept;

// preset: as NVIDIA counts them, 11 to 13. Another one, or 0: K
std::unique_ptr<SrBackend> MakeOpenSr(ID3D12Device* device, const OptiUpscale& first, const OsrApi& api, const std::wstring& folder, uint32_t preset, std::string& why);
// null and no why: it isn't there, or not for this graphics card
std::unique_ptr<SrBackend> MakeOpenSr(ID3D12Device* device, const OptiUpscale& first, const std::wstring& folder, uint32_t preset, std::string& why);

} // namespace xemfg_standalone
