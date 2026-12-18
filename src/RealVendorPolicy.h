#pragma once

#include <cstdint>

namespace RealVendorPolicy
{
	inline constexpr int32_t kDp4aModel = 18;
	inline constexpr uint32_t kAmdVendorId = 0x1002u;

	// Expose the real AMD VendorId (0x1002) to libxess_fg.dll during context creation/init only when:
	//  - running the DP4a fallback model (18); model 16 (XMX Port / WMMA) never enables it
	//  - the real physical GPU (probed outside DXGI via AdapterIdentity) is AMD (0x1002)
	//  - DXGI is reporting a different (spoofed) VendorId; unspoofed AMD needs no hook
	//  - not explicitly disabled via XEFG_REAL_VENDOR=0 or DLSSG_TO_XEFG_REAL_VENDOR=0
	constexpr bool ShouldShowRealVendorToXeFG(int32_t model, uint32_t realVendorId,
		uint32_t dxgiVendorId, bool envOff) noexcept
	{
		if (envOff)
			return false;
		if (model != kDp4aModel)
			return false;
		if (realVendorId != kAmdVendorId)
			return false;
		if (dxgiVendorId == kAmdVendorId)
			return false;
		return true;
	}

	// Determine whether to emit the AMD RTSS overlay warning based on the active adapter's
	// VendorId (0x1002 = AMD) rather than mere DLL presence (which false-triggers on hybrid
	// Ryzen iGPU + NVIDIA dGPU systems where amdxc64.dll is loaded). Falls back to
	// amdDriverDllLoaded only when adapterVendorId is unknown (0).
	constexpr bool ShouldWarnRtssOnAmd(uint32_t adapterVendorId, bool amdDriverDllLoaded) noexcept
	{
		if (adapterVendorId != 0u)
			return adapterVendorId == kAmdVendorId;
		return amdDriverDllLoaded;
	}
} // namespace RealVendorPolicy
