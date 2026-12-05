#pragma once
// Ported from upstream dlssg-to-xefg (src/RealVendor.h, GPLv3).

#include <d3d12.h>
#include <cstdint>

// XeFG picks its DP4a flow-network shader set by the DXGI adapter's VendorId: AMD's set (6468/16432) when it reads
// 0x1002, and a slower generic set (7004/18264) for any other vendor. Adapter spoofers (e.g. OptiScaler SpoofDxgi so
// games offer DLSS) make an AMD GPU read as NVIDIA.
// While an active Scope is alive on the creating thread, adapter descriptions read by libxess_fg.dll report 0x1002
// (without modifying DeviceId). The game, OptiScaler, and our own AdapterIdentity probe still see the original values.
// XEFG_REAL_VENDOR=0 (or DLSSG_TO_XEFG_REAL_VENDOR=0) disables it permanently.
namespace RealVendor
{
	bool IsDisabledByEnv() noexcept;

	// Around XeFG's context creation and init, on the creating thread. Installs adapter hooks on first active use.
	class Scope
	{
	public:
		Scope(ID3D12Device* device, bool enabled, uint32_t dxgiVendorId = 0);
		~Scope();
		Scope(const Scope&) = delete;
		Scope& operator=(const Scope&) = delete;

		bool Active() const noexcept { return active; }

	private:
		bool active = false;
	};
} // namespace RealVendor
