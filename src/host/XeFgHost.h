#pragma once

// DX12 XeFG output host interface.
// Supports both:
//   1. Automatic EAT detour on Intel's libxess_fg.dll when OptiScaler uses FGOutput=XeFG (XeFGPath=auto),
//   2. Legacy proxy mode when OptiScaler [Libraries] XeFGPath points to this DLL.
// Installs MfgKernels (model 16), ExecuteGuard, transactional frame-count unlock, and CUDA/WMMA gating
// before original XeFG Init without modifying OptiScaler.

#include <cstdint>
#include <string>

namespace XeFgHost
{
struct StatusSnapshot
{
	bool attached = false;   // true when actively serving FGOutput=XeFG (auto or proxy) or intel_native
	bool armed = false;      // true when EAT auto-detour is installed and awaiting CreateContext
	bool active = false;     // true when serving FGOutput=XeFG (auto_detour or proxy)
	bool poisoned = false;
	uint32_t activeContexts = 0;
	uint32_t vendorId = 0;
	int32_t activeModel = 0;
	uint32_t unlockedMax = 0;
	std::string state;       // "inactive", "armed", "active", "intel_native", "off", "skipped", "late", "rolled_back", "poisoned", "error"
	std::string attachMode;  // "auto", "proxy", "off", "skipped", "late", "rolled_back", ""
	std::string attachReason;
	std::string version;     // e.g. "1.3.1.78"
	std::string unlockState; // "ok", "skipped", "rejected", "rolled_back", "poisoned", "none"
	std::string execRoute;   // "cuda", "wmma", "dxil", "dp4a", "dp4a_share_flows", "intel_native", ""
	double shownEach = 0.0;  // frames that Intel's swap chain showed for a picture of the game's, by its own count, over the last shownOf pictures (0: not yet)
	uint32_t shownAlone = 0u, shownOf = 0u; // of those pictures the ones without a generated frame
};

// Registers LdrRegisterDllNotification for libxess_fg.dll and checks for an already-loaded copy.
// Safe to call multiple times (idempotent); NEVER call from DllMain.
void StartAutoAttach(const char* caller) noexcept;

// Flushes any deferred xefg_host attach log recorded under loader lock. Safe to call outside loader lock.
void FlushPendingAttachLog() noexcept;

StatusSnapshot GetStatusSnapshot() noexcept;
uint64_t GetHostExecuteCount() noexcept;
} // namespace XeFgHost
