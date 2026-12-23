#pragma once

#include <cstdint>

namespace RealVendorPolicy
{
	inline constexpr int32_t kDp4aModel = 18;
	inline constexpr uint32_t kAmdVendorId = 0x1002u;
	inline constexpr uint32_t kIntelVendorId = 0x8086u;

	// Expose the GPU's real VendorId to libxess_fg.dll during context creation/init only when:
	//  - AMD: running the DP4a fallback model (18); model 16 (XMX Port / WMMA) never enables it
	//  - Intel: whatever the model, and while XeFG is asked for its own pick. XeFG only looks for Intel's driver extension, which its XMX
	//    network needs, on an adapter that reads as Intel's (upstream dlssg-to-xefg after build 25)
	//  - the real physical GPU (probed outside DXGI via AdapterIdentity) is one of the two
	//  - DXGI is reporting a different (spoofed) VendorId; an unspoofed one needs no hook
	//  - not explicitly disabled via XEFG_REAL_VENDOR=0 or DLSSG_TO_XEFG_REAL_VENDOR=0
	constexpr bool ShouldShowRealVendorToXeFG(int32_t model, uint32_t realVendorId,
		uint32_t dxgiVendorId, bool envOff) noexcept
	{
		if (envOff || dxgiVendorId == realVendorId)
			return false;
		return realVendorId == kIntelVendorId || (realVendorId == kAmdVendorId && model == kDp4aModel);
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
