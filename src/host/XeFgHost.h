#pragma once

// DX12 XeFG output host interface (OptiScaler [Libraries] XeFGPath=<mod dll>).
// Exports xefgSwapChain* directly from our DLL and forwards to Intel's real libxess_fg.dll while
// installing MfgKernels (model 16), ExecuteGuard, transactional frame-count unlock, and WMMA gating
// before original XeFG Init.

#include <cstdint>
#include <string>

namespace XeFgHost
{
struct StatusSnapshot
{
	bool attached = false;
	bool poisoned = false;
	uint32_t activeContexts = 0;
	uint32_t vendorId = 0;
	int32_t activeModel = 0;
	uint32_t unlockedMax = 0;
	std::string state;       // "inactive", "attached", "intel_native", "disabled", "yielded", "poisoned", "error"
	std::string version;     // e.g. "1.3.1.78"
	std::string unlockState; // "ok", "skipped", "rejected", "rolled_back", "poisoned", "none"
	std::string execRoute;   // "cuda", "wmma", "dxil", "dp4a", "dp4a_share_flows", "intel_native", ""
};

StatusSnapshot GetStatusSnapshot() noexcept;
uint64_t GetHostExecuteCount() noexcept;
} // namespace XeFgHost
