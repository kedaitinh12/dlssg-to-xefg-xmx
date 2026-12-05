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
} // namespace RealVendorPolicy
