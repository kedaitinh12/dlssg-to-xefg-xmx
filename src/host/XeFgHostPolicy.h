#pragma once

// Pure decision & byte-pattern policy for the DX12 XeFG output host route (OptiScaler FGOutput=XeFG).
// Zero Win32 dependencies so every route decision, unlock byte table, and 1.3.4.95 vendor-gate scan
// is directly unit-testable under ASan/UBSan.
//
// Unlock sites cross-checked against:
//   - Coldwood1026/OptiScaler @70676c5 (XeFGUnlock.h, GPL-3.0)
//   - Magpie Experimental 0.7.1 (XeSSFGCompatibility.h, GPL-3.0)
//   - MFG-Unlocker 1.7.3 (host_unlock.h, MIT)
// Explicitly omits 0x1A5DE4 ("keep 2x model") so XeFG runs ported model 16 for MFG.

#include "XeFgPatchTransaction.h"

#include <array>
#include <cstdint>
#include <cstring>
#include <span>
#include <string_view>
#include <vector>

namespace XeFgHost
{
inline constexpr uint32_t kVendorNvidia = 0x10DEu;
inline constexpr uint32_t kVendorAmd    = 0x1002u;
inline constexpr uint32_t kVendorIntel  = 0x8086u;

inline constexpr uint8_t kMinUnlockGenerated = 2u;
inline constexpr uint8_t kMaxUnlockGenerated = 5u;
inline constexpr uint8_t kStockMaxGenerated  = 3u;

// Reference RVAs in libxess_fg.dll 1.3.1.78 (mapped dynamically via RuntimeLayout for 1.3.4.95).
inline constexpr uint32_t kRefVendorGate13178   = 0x20DA4Fu;
inline constexpr uint32_t kRefOverrideClamp     = 0x1A45C2u;
inline constexpr uint32_t kRefDefaultCeiling    = 0x1A517Du;
inline constexpr uint32_t kRefReportedMax       = 0x20973Bu;
inline constexpr uint32_t kRefKeep2xModel       = 0x1A5DE4u; // NEVER patched: keeps model 16 active
inline constexpr uint32_t kRefLiveCountNoReinit = 0x21B86Bu;
inline constexpr uint32_t kRefLlGate            = 0x00D1C9u;

enum class HostMode : int32_t
{
	Auto = 0,
	On   = 1,
	Off  = 2,
};

struct HostRouteInput
{
	HostMode userMode = HostMode::Auto;
	bool envForceOff = false;
	bool envForceOn = false;
	uint32_t vendorId = 0;
	bool hasForeignMod = false;
	bool versionSupported = false;
	bool fgOutputIsXeFg = true;
	bool poisoned = false;
};

struct HostRouteDecision
{
	bool active = false;
	bool applyMfgPort = false;
	bool applyUnlock = false;
	const char* reason = "unknown";
};

inline constexpr HostRouteDecision SelectHostRoute(const HostRouteInput& in) noexcept
{
	if (!in.fgOutputIsXeFg)
		return { false, false, false, "not_host" };

	if (in.poisoned)
		return { false, false, false, "poisoned" };

	if (in.envForceOff)
		return { false, false, false, "env_disabled" };

	if (!in.envForceOn && in.userMode == HostMode::Off)
		return { false, false, false, "user_disabled" };

	if (in.hasForeignMod)
		return { false, false, false, "foreign_mod" };

	if (in.vendorId == kVendorIntel)
		return { true, false, false, "intel_native" };

	if (!in.versionSupported)
		return { true, false, false, "unsupported_version" };

	return { true, true, true, "ok" };
}

// Critical v17r58s / v17r59b invariant:
// xefg_wmma::SetEnabled(...) MUST be set before original XeFG Init, and MUST be false for model 18
// (DP4a fallback) so RDNA 3/4 root-signature overrides stay off (rs_override "applied":0) and ghosting
// never regresses.
inline constexpr bool ShouldEnableWmmaForHostModel(int32_t model, bool wmmaReady, bool wmmaRequested) noexcept
{
	return model == 16 && wmmaReady && wmmaRequested;
}

inline constexpr bool ShouldEnableCudaForHostModel(int32_t model, bool cudaReady, bool cudaRequested) noexcept
{
	return model == 16 && cudaReady && cudaRequested;
}

// Intel XeSS-FG SDK sentinel: initialize with maximum supported interpolated frames.
inline constexpr uint32_t kUseMaxSupportedInterpolatedFrames = 0xFFFFFFFFu;

enum class HostPathPreference : uint8_t
{
	Auto = 0,
	XmxPort = 1,
	Cuda = 2,
	Fallback = 3,
	XmxNative = 4,
	Wmma = 5,
	Dp4aPerformance = 6,
};

struct HostInitModelInput
{
	bool hostAttached = false;
	bool intelNative = false;
	bool mfgPortInstalled = false;
	bool unlockSucceeded = false;
	uint32_t unlockedMax = 0;
	uint32_t requestedMaxInterpolated = 1;
	HostPathPreference effectivePath = HostPathPreference::Auto;
	bool cudaReady = false;
	bool wmmaReady = false;
};

struct HostInitModelDecision
{
	int32_t model = 18;
	bool overrideToDp4a = false;
	bool useCuda = false;
	bool useWmma = false;
	uint32_t effectiveMaxInterpolated = 1;
	const char* reason = "dp4a_default";
	int32_t overrideModel = 0;
};

// How many frames XeFG is to be told to make after Init, 0: nothing to say. Intel's library makes as many as Init's maxInterpolatedFrames, but on
// a card that isn't Intel's it puts its own number in place of that: 1, and with the unlock the largest one. So a host that asks for 1 in Init and
// never calls SetNumInterpolatedFrames had 3 or more frames between two of its own instead of one, made by the network for one.
inline constexpr uint32_t CountAfterInit(uint32_t requestedMaxInterpolated, bool unlockSucceeded, uint32_t unlockedMax, bool intelNative) noexcept
{
	if (!unlockSucceeded || intelNative || requestedMaxInterpolated == kUseMaxSupportedInterpolatedFrames || requestedMaxInterpolated >= unlockedMax)
		return 0u;
	return requestedMaxInterpolated > 0u ? requestedMaxInterpolated : 1u;
}

// v17r59d/v17r59g: Selects the host context model and hardware route strictly from Init's maxInterpolatedFrames
// (and unlock/path state). When maxInterpolatedFrames == 1 (2x init), libxess_fg.dll picks the 2x DP4a
// model (18) rather than model 16, so CUDA and WMMA MUST stay off (preserving rs_override "applied":0).
// For all mfg16 branches (CUDA, WMMA, DXIL) on non-Intel GPUs, force OverrideModel(16) before Init so libxess_fg does not swap to 18.
inline constexpr HostInitModelDecision SelectHostInitModel(const HostInitModelInput& in) noexcept
{
	const uint32_t cap = in.unlockSucceeded ? (in.unlockedMax > 1u ? in.unlockedMax : 1u) : 1u;
	uint32_t effectiveMax = 1u;
	if (in.intelNative)
	{
		effectiveMax = (in.requestedMaxInterpolated == kUseMaxSupportedInterpolatedFrames)
			? kStockMaxGenerated
			: (in.requestedMaxInterpolated > 0u ? in.requestedMaxInterpolated : 1u);
		return { 17, false, false, false, effectiveMax, "intel_native", 0 };
	}
	if (!in.hostAttached)
		return { 18, false, false, false, 1u, "host_inactive", 0 };

	if (in.requestedMaxInterpolated == kUseMaxSupportedInterpolatedFrames)
		effectiveMax = cap;
	else if (in.requestedMaxInterpolated == 0u)
		effectiveMax = 1u;
	else
		effectiveMax = (in.requestedMaxInterpolated < cap) ? in.requestedMaxInterpolated : cap;

	if (effectiveMax <= 1u)
		return { 18, false, false, false, 1u, "init_2x_dp4a", 0 };

	if (in.effectivePath == HostPathPreference::Fallback)
		return { 18, true, false, false, effectiveMax, "user_fallback", 18 };
	if (in.effectivePath == HostPathPreference::Dp4aPerformance)
		return { 18, true, false, false, effectiveMax, "user_dp4a_performance", 18 };

	if (!in.mfgPortInstalled)
		return { 18, false, false, false, effectiveMax, "no_mfg_port", 0 };

	const bool useCuda = ShouldEnableCudaForHostModel(16, in.cudaReady, in.effectivePath == HostPathPreference::Cuda);
	const bool useWmma = !useCuda &&
		ShouldEnableWmmaForHostModel(16, in.wmmaReady, in.effectivePath == HostPathPreference::Wmma);
	const char* reason = useCuda ? "mfg16_cuda" : (useWmma ? "mfg16_wmma" : "mfg16_dxil");
	return { 16, false, useCuda, useWmma, effectiveMax, reason, 16 };
}

enum class HostExecuteKind : uint8_t
{
	None = 0,
	AdoptCuda = 1,
	WmmaD3D12 = 2,
	ShareFlows = 3,
};

struct HostExecuteInput
{
	bool hostAttached = false;
	bool yielded = false;
	int32_t model = 0;
	bool cudaEnabled = false;
	bool wmmaEnabled = false;
	bool wmmaUsesD3D12Override = false;
	bool shareFlowsEnabled = false;
	uint32_t numInterpolatedFrames = 0;
	uint32_t firstFrameIndex = 0;
	uint32_t paramFrameCount = 0;
};

struct HostExecuteAction
{
	HostExecuteKind kind = HostExecuteKind::None;
	bool perBatch = false;
	uint32_t frameIndex = 0; // 1-based for FallbackFlowScale / BeginDot4
	uint32_t frameCount = 0; // total interpolated frames in the real-frame pair
};

// v17r59d: Pure dispatch policy invoked by ExecuteGuard when libxess_fg.dll calls xefgD3D12Execute
// internally on the DX12 host route. Automatically detects PerBatch (frameCount==0 or >=2) vs PerFrame
// (frameCount==1) execution for ShareFlows on DP4a model 18.
inline constexpr HostExecuteAction SelectHostExecuteAction(const HostExecuteInput& in) noexcept
{
	if (!in.hostAttached || in.yielded)
		return {};

	const uint32_t totalFrames = in.numInterpolatedFrames;
	const uint32_t remaining = (totalFrames > in.firstFrameIndex) ? (totalFrames - in.firstFrameIndex) : 0u;
	const uint32_t callFrames = (in.paramFrameCount == 0u) ? remaining : in.paramFrameCount;
	const bool isPerBatch = (callFrames >= 2u);
	const uint32_t frameIndex1Based = in.firstFrameIndex + 1u;

	if (in.model == 16)
	{
		if (in.cudaEnabled)
			return { HostExecuteKind::AdoptCuda, isPerBatch, isPerBatch ? 1u : frameIndex1Based, totalFrames };
		if (in.wmmaEnabled && in.wmmaUsesD3D12Override)
			return { HostExecuteKind::WmmaD3D12, isPerBatch, isPerBatch ? 1u : frameIndex1Based, totalFrames };
		return {};
	}

	if (in.model == 18)
	{
		if (!in.shareFlowsEnabled || totalFrames < kMinUnlockGenerated)
			return {};
		if (isPerBatch)
			return { HostExecuteKind::ShareFlows, true, 1u, totalFrames };
		if (callFrames == 1u && frameIndex1Based >= 1u && frameIndex1Based <= totalFrames)
			return { HostExecuteKind::ShareFlows, false, frameIndex1Based, totalFrames };
		return {};
	}

	return {};
}

// v17r76: Resolves effective output dimensions for host-mode splat-pad evaluation.
// Prefers backBuffer.size when non-zero; falls back to outputResolution[].
struct HostOutputDimensions
{
	uint32_t width = 0;
	uint32_t height = 0;
};

inline constexpr HostOutputDimensions ResolveHostOutputDimensions(
	uint32_t backBufferW, uint32_t backBufferH,
	float outputResX, float outputResY) noexcept
{
	if (backBufferW > 0u && backBufferH > 0u)
		return { backBufferW, backBufferH };
	const uint32_t w = (outputResX > 0.0f) ? static_cast<uint32_t>(outputResX) : 0u;
	const uint32_t h = (outputResY > 0.0f) ? static_cast<uint32_t>(outputResY) : 0u;
	return { w, h };
}

// v17r76: Determines whether host-mode ExecuteGuard should enable padded splat for a given action kind.
// ShareFlows never pads (matches DLSSG !wantShared); yielded calls never run; AdoptCuda, WmmaD3D12,
// and None (padSplat-only fallback recording) follow policyPadSplat.
inline constexpr bool ShouldApplyHostPadSplat(HostExecuteKind kind, bool policyPadSplat, bool yielded) noexcept
{
	if (yielded || !policyPadSplat)
		return false;
	return kind != HostExecuteKind::ShareFlows;
}

struct VendorGateMatch
{
	bool found = false;
	bool ambiguous = false;
	uint32_t patchRva = 0;
	int32_t branchDisp = 0;
	std::array<uint8_t, 6> original{};
	std::array<uint8_t, 6> replacement{};
};

// Scans an executable code section for the non-Intel MFG vendor gate:
//   E8 ?? ?? ?? ??        call <is_intel_gpu>
//   84 C0                 test al, al
//   0F 85 <dispA:4>       jne  <exit>          <-- patch site (+7, 6 bytes)
//   83 FB 01              cmp  ebx, 1
//   0F 86 <dispB:4>       jbe  <exit>          <-- anchor: must converge to the exact same <exit>
//
// Replacement at +7:
//   E9 <dispA+1:4> 90     jmp  <exit>; nop
// On libxess_fg 1.3.1.78, patchRva == 0x20DA4F and dispA == 0xCC (0F 85 CC 00 00 00 -> E9 CD 00 00 00 90).
inline VendorGateMatch FindVendorGateSite(std::span<const uint8_t> code, uint32_t sectionRva) noexcept
{
	constexpr size_t kPatternLen = 22u;
	VendorGateMatch result{};
	if (code.size() < kPatternLen)
		return result;

	auto readI32 = [](const uint8_t* p) noexcept -> int32_t {
		int32_t v = 0;
		std::memcpy(&v, p, sizeof(v));
		return v;
	};

	for (size_t i = 0; i + kPatternLen <= code.size(); ++i)
	{
		if (code[i] != 0xE8u ||
			code[i + 5] != 0x84u || code[i + 6] != 0xC0u ||
			code[i + 7] != 0x0Fu || code[i + 8] != 0x85u ||
			code[i + 13] != 0x83u || code[i + 14] != 0xFBu || code[i + 15] != 0x01u ||
			code[i + 16] != 0x0Fu || code[i + 17] != 0x86u)
			continue;

		const int32_t dispA = readI32(code.data() + i + 9);
		const int32_t dispB = readI32(code.data() + i + 18);
		const int64_t exitA = static_cast<int64_t>(i) + 13 + static_cast<int64_t>(dispA);
		const int64_t exitB = static_cast<int64_t>(i) + 22 + static_cast<int64_t>(dispB);
		if (exitA != exitB || dispA == INT32_MAX)
			continue;

		if (result.found)
		{
			result.found = false;
			result.ambiguous = true;
			return result;
		}

		result.found = true;
		result.patchRva = sectionRva + static_cast<uint32_t>(i + 7u);
		result.branchDisp = dispA;
		std::memcpy(result.original.data(), code.data() + i + 7u, 6u);

		const int32_t jmpDisp = dispA + 1;
		result.replacement[0] = 0xE9u;
		std::memcpy(result.replacement.data() + 1u, &jmpDisp, 4u);
		result.replacement[5] = 0x90u;
	}

	return result;
}

struct UnlockRvas
{
	uint32_t overrideClamp = 0;
	uint32_t defaultCeiling = 0;
	uint32_t reportedMax = 0;
	uint32_t liveCountNoReinit = 0;
	uint32_t llGate = 0;
};

// Builds the verified transactional patch list for libxess_fg.dll (and optionally libxell.dll when > 4x).
// Returns false if inputs are out of range or required sites are missing.
inline bool BuildXeFgUnlockPatches(
	uint8_t maxGenerated,
	uint32_t overrideCountFieldOffset,
	const UnlockRvas& rvas,
	const VendorGateMatch& vendorGate,
	bool includeLlGate,
	std::vector<Patch>& fgOut,
	std::vector<Patch>& llOut)
{
	fgOut.clear();
	llOut.clear();

	if (maxGenerated < kMinUnlockGenerated || maxGenerated > kMaxUnlockGenerated)
		return false;
	if (!vendorGate.found || vendorGate.ambiguous)
		return false;
	if (rvas.overrideClamp == 0 || rvas.defaultCeiling == 0 || rvas.reportedMax == 0)
		return false;
	if (overrideCountFieldOffset > 0xFFFFu)
		return false;

	const uint8_t offLo = static_cast<uint8_t>(overrideCountFieldOffset & 0xFFu);
	const uint8_t offHi = static_cast<uint8_t>((overrideCountFieldOffset >> 8u) & 0xFFu);

	// 1. Non-Intel MFG vendor gate (0x20DA4F on 1.3.1.78, byte-scanned on 1.3.4.95)
	{
		Patch p{};
		p.rva = vendorGate.patchRva;
		p.size = 6u;
		std::memcpy(p.original.data(), vendorGate.original.data(), 6u);
		std::memcpy(p.replacement.data(), vendorGate.replacement.data(), 6u);
		p.name = "fg_vendor_gate";
		fgOut.push_back(p);
	}

	// 2. Default interpolation ceiling (0x1A517D): mov ebx, 3 -> mov ebx, maxGenerated
	{
		Patch p{};
		p.rva = rvas.defaultCeiling;
		p.size = 5u;
		p.original = { 0xBB, 0x03, 0x00, 0x00, 0x00 };
		p.replacement = { 0xBB, maxGenerated, 0x00, 0x00, 0x00 };
		p.name = "fg_default_ceiling";
		fgOut.push_back(p);
	}

	// 3. Override clamp (0x1A45C2): mov dword ptr [rdi+off], 1 -> maxGenerated (0x16C on 1.3.1.78, 0x18C on 1.3.4.95)
	{
		Patch p{};
		p.rva = rvas.overrideClamp;
		p.size = 10u;
		p.original = { 0xC7, 0x87, offLo, offHi, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00 };
		p.replacement = { 0xC7, 0x87, offLo, offHi, 0x00, 0x00, maxGenerated, 0x00, 0x00, 0x00 };
		p.name = "fg_override_clamp";
		fgOut.push_back(p);
	}

	// 4. Reported maximum (0x20973B): mov eax, 1 -> mov eax, maxGenerated
	{
		Patch p{};
		p.rva = rvas.reportedMax;
		p.size = 5u;
		p.original = { 0xB8, 0x01, 0x00, 0x00, 0x00 };
		p.replacement = { 0xB8, maxGenerated, 0x00, 0x00, 0x00 };
		p.name = "fg_reported_maximum";
		fgOut.push_back(p);
	}

	// 5. Dynamic MFG live count no-reinit (0x21B86B, from host_unlock.h):
	//    cmp eax, 1 / je +0F / cmp edx, 1 / je +0A -> compare against 0 so switching to/from 1
	//    does not rebuild the whole pipeline for 100-350 ms on the caller's thread.
	if (rvas.liveCountNoReinit != 0)
	{
		Patch p{};
		p.rva = rvas.liveCountNoReinit;
		p.size = 10u;
		p.original = { 0x83, 0xF8, 0x01, 0x74, 0x0F, 0x83, 0xFA, 0x01, 0x74, 0x0A };
		p.replacement = { 0x83, 0xF8, 0x00, 0x74, 0x0F, 0x83, 0xFA, 0x00, 0x74, 0x0A };
		p.name = "fg_live_count_no_reinit";
		fgOut.push_back(p);
	}

	// 6. Optional libxell.dll count gate (0xD1C9): only needed when unlocking above 4x (maxGenerated > 3).
	if (includeLlGate && maxGenerated > kStockMaxGenerated && rvas.llGate != 0)
	{
		Patch p{};
		p.rva = rvas.llGate;
		p.size = 5u;
		p.original = { 0x83, 0xFB, 0x03, 0x76, 0x07 };
		p.replacement = { 0x83, 0xFB, maxGenerated, 0x76, 0x07 };
		p.name = "ll_generated_frames_gate";
		llOut.push_back(p);
	}

	return true;
}

// ---- v17r75: Auto-attach EAT detour policy, stub-page selection & transaction ----

enum class AutoAttachOutcome : uint8_t
{
	AttachAutoDetour = 0,
	Skip = 1,
};

struct HostAutoAttachInput
{
	HostMode userMode = HostMode::Auto;
	bool envForceOff = false;
	bool envForceOn = false;
	bool allAdaptersIntel = false; // true ONLY when every hardware GPU adapter is Intel
	bool hasForeignMod = false;
	bool isProxyMode = false;      // OptiScaler loaded our DLL via [Libraries] XeFGPath
	bool alreadyAttached = false;
	bool knownBuild = false;
	bool isIgxessFg = false;       // driver-shipped igxess_fg.dll must never be attached
	bool poisoned = false;
};

struct HostAutoAttachDecision
{
	AutoAttachOutcome outcome = AutoAttachOutcome::Skip;
	const char* attach = "skipped"; // "auto_detour" | "proxy" | "skipped"
	const char* reason = "unknown";
};

inline constexpr HostAutoAttachDecision SelectAutoAttachDecision(const HostAutoAttachInput& in) noexcept
{
	if (in.poisoned)
		return { AutoAttachOutcome::Skip, "skipped", "poisoned" };

	if (in.isProxyMode)
		return { AutoAttachOutcome::Skip, "proxy", "proxy_active" };

	if (in.alreadyAttached)
		return { AutoAttachOutcome::Skip, "skipped", "already_attached" };

	if (in.envForceOff)
		return { AutoAttachOutcome::Skip, "skipped", "env_disabled" };

	if (!in.envForceOn && in.userMode == HostMode::Off)
		return { AutoAttachOutcome::Skip, "skipped", "user_disabled" };

	if (in.isIgxessFg)
		return { AutoAttachOutcome::Skip, "skipped", "igxess_fg" };

	if (!in.knownBuild)
		return { AutoAttachOutcome::Skip, "skipped", "unknown_build" };

	if (in.hasForeignMod)
		return { AutoAttachOutcome::Skip, "skipped", "foreign_mod" };

	if (in.allAdaptersIntel)
		return { AutoAttachOutcome::Skip, "skipped", "intel_only" };

	return { AutoAttachOutcome::AttachAutoDetour, "auto_detour", "ok" };
}

inline constexpr uint64_t kEatStubAllocGranularity = 0x10000ull; // 64 KiB Windows VirtualAlloc granularity
inline constexpr uint64_t kMaxUint32Rva            = 0xFFFFFFFFull;
inline constexpr size_t   kEatStubEntrySize        = 16u;        // FF 25 00 00 00 00 + imm64 + CC CC

inline constexpr uint64_t AlignUp64(uint64_t value, uint64_t align) noexcept
{
	if (align == 0u)
		return value;
	const uint64_t rem = value % align;
	if (rem == 0u)
		return value;
	const uint64_t add = align - rem;
	if (value > UINT64_MAX - add)
		return 0u;
	return value + add;
}

// Validates that [candidate, candidate + stubPageSize) lies strictly above [moduleBase, moduleBase + sizeOfImage),
// is 64 KiB aligned, and every byte's 32-bit RVA from moduleBase fits without uint32_t overflow.
inline constexpr bool IsValidEatStubPageAddress(
	uint64_t moduleBase,
	uint32_t sizeOfImage,
	uint64_t candidate,
	uint32_t stubPageSize) noexcept
{
	if (moduleBase == 0u || sizeOfImage == 0u || stubPageSize == 0u)
		return false;
	if (candidate <= moduleBase)
		return false;
	if ((candidate % kEatStubAllocGranularity) != 0u)
		return false;
	if (moduleBase > UINT64_MAX - static_cast<uint64_t>(sizeOfImage))
		return false;
	const uint64_t imageEnd = moduleBase + static_cast<uint64_t>(sizeOfImage);
	if (candidate < imageEnd)
		return false;
	const uint64_t rva = candidate - moduleBase;
	if (rva > kMaxUint32Rva)
		return false;
	if (static_cast<uint64_t>(stubPageSize) > (kMaxUint32Rva - rva))
		return false;
	return true;
}

inline constexpr uint64_t FirstEatStubCandidate(
	uint64_t moduleBase,
	uint32_t sizeOfImage,
	uint32_t stubPageSize) noexcept
{
	if (moduleBase == 0u || sizeOfImage == 0u || stubPageSize == 0u)
		return 0u;
	if (moduleBase > UINT64_MAX - static_cast<uint64_t>(sizeOfImage))
		return 0u;
	const uint64_t cand = AlignUp64(moduleBase + static_cast<uint64_t>(sizeOfImage), kEatStubAllocGranularity);
	return IsValidEatStubPageAddress(moduleBase, sizeOfImage, cand, stubPageSize) ? cand : 0u;
}

inline constexpr uint64_t NextEatStubCandidate(
	uint64_t moduleBase,
	uint32_t sizeOfImage,
	uint64_t currentCandidate,
	uint32_t stubPageSize) noexcept
{
	if (currentCandidate == 0u)
		return FirstEatStubCandidate(moduleBase, sizeOfImage, stubPageSize);
	if (currentCandidate > UINT64_MAX - kEatStubAllocGranularity)
		return 0u;
	const uint64_t next = AlignUp64(currentCandidate + kEatStubAllocGranularity, kEatStubAllocGranularity);
	return IsValidEatStubPageAddress(moduleBase, sizeOfImage, next, stubPageSize) ? next : 0u;
}

// Scans upward from AlignUp64(moduleBase + sizeOfImage, 64 KiB) within +4 GiB until tryAlloc(cand) succeeds.
template <class TryAllocFn>
uint64_t SelectEatStubPageAddress(
	uint64_t moduleBase,
	uint32_t sizeOfImage,
	uint32_t stubPageSize,
	TryAllocFn&& tryAlloc,
	uint32_t maxProbes = 65536u) noexcept
{
	uint64_t cand = FirstEatStubCandidate(moduleBase, sizeOfImage, stubPageSize);
	for (uint32_t i = 0; i < maxProbes && cand != 0u; ++i)
	{
		if (tryAlloc(cand))
			return cand;
		cand = NextEatStubCandidate(moduleBase, sizeOfImage, cand, stubPageSize);
	}
	return 0u;
}

// Builds a 16-byte x64 absolute indirect jump stub: FF 25 00 00 00 00 <targetAddr:8> CC CC.
inline std::array<uint8_t, kEatStubEntrySize> BuildAbsJmpStub(uint64_t targetAddr) noexcept
{
	std::array<uint8_t, kEatStubEntrySize> out{};
	out[0] = 0xFFu;
	out[1] = 0x25u;
	out[2] = 0x00u;
	out[3] = 0x00u;
	out[4] = 0x00u;
	out[5] = 0x00u;
	std::memcpy(out.data() + 6u, &targetAddr, sizeof(targetAddr));
	out[14] = 0xCCu;
	out[15] = 0xCCu;
	return out;
}

// An EAT RVA pointing inside [exportDirRva, exportDirRva + exportDirSize) is a PE forwarder string, not code.
inline constexpr bool IsExportRvaForwarder(uint32_t rva, uint32_t exportDirRva, uint32_t exportDirSize) noexcept
{
	return exportDirSize != 0u && rva >= exportDirRva && (rva - exportDirRva) < exportDirSize;
}

struct EatTargetCheck
{
	const char* name = nullptr;
	bool found = false;
	uint32_t slotIndex = 0;
	uint32_t rva = 0;
};

struct EatValidationResult
{
	bool ok = false;
	const char* reason = "unknown";
	const char* failedExport = nullptr;
};

inline constexpr EatValidationResult ValidateEatTargets(
	std::span<const EatTargetCheck> targets,
	uint32_t exportDirRva,
	uint32_t exportDirSize,
	uint32_t sizeOfImage) noexcept
{
	if (targets.empty())
		return { false, "empty_targets", nullptr };
	if (sizeOfImage == 0u || exportDirRva == 0u || exportDirSize == 0u)
		return { false, "invalid_export_dir", nullptr };

	for (const auto& t : targets)
	{
		if (!t.found || t.rva == 0u)
			return { false, "missing_export", t.name };
		if (IsExportRvaForwarder(t.rva, exportDirRva, exportDirSize))
			return { false, "forwarder_export", t.name };
		if (t.rva >= sizeOfImage)
			return { false, "rva_out_of_image", t.name };
	}
	return { true, "ok", nullptr };
}

struct EatRvaPatch
{
	uint32_t slotIndex = 0;
	uint32_t originalRva = 0;
	uint32_t replacementRva = 0;
	const char* name = nullptr;
};

// All-or-nothing EAT RVA transaction: writes every replacementRva in order; if entry k fails,
// restores entries k..0 in reverse order back to originalRva.
template <class Backend>
PatchResult ApplyEatTransaction(std::span<const EatRvaPatch> patches, Backend& backend) noexcept
{
	if (patches.empty())
		return PatchResult::Rejected;
	for (size_t i = 0; i < patches.size(); ++i)
	{
		if (backend.WriteRva(patches[i].slotIndex, patches[i].replacementRva))
			continue;
		bool restored = true;
		for (size_t j = i + 1u; j > 0u; --j)
			restored &= backend.WriteRva(patches[j - 1u].slotIndex, patches[j - 1u].originalRva);
		return restored ? PatchResult::RolledBack : PatchResult::Poisoned;
	}
	return PatchResult::Success;
}

// ============================================================================
// Inline host attach policy (v17r80, ported from MFG Unlocker, MIT)
// ============================================================================

inline constexpr bool IsPathInOptiScalerDir(std::wstring_view fullPath) noexcept
{
	if (fullPath.size() < 12u)
		return false;
	constexpr std::wstring_view kNeedle = L"optiscaler";
	for (size_t i = 0; i + kNeedle.size() + 2u <= fullPath.size(); ++i)
	{
		const wchar_t prev = fullPath[i];
		if (prev != L'\\' && prev != L'/')
			continue;
		bool match = true;
		for (size_t j = 0; j < kNeedle.size(); ++j)
		{
			wchar_t c = fullPath[i + 1u + j];
			if (c >= L'A' && c <= L'Z')
				c = static_cast<wchar_t>(c + (L'a' - L'A'));
			if (c != kNeedle[j])
			{
				match = false;
				break;
			}
		}
		if (!match)
			continue;
		const wchar_t after = fullPath[i + 1u + kNeedle.size()];
		if (after == L'\\' || after == L'/')
			return true;
	}
	return false;
}

struct HostModuleCandidate
{
	uint64_t handle = 0;
	bool isSelf = false;
	bool isIgxessFg = false;
	bool isLibxessFg = false;
	bool inOptiScalerDir = false;
	bool knownBuild = false;
};

// PreferHostCopy: selects the best loaded libxess_fg.dll candidate.
// Priority: inOptiScalerDir && knownBuild > inOptiScalerDir > knownBuild > first valid libxess_fg.dll.
inline int32_t SelectPreferredHostModule(std::span<const HostModuleCandidate> candidates) noexcept
{
	int32_t bestIdx = -1;
	int bestScore = -1;
	for (size_t i = 0; i < candidates.size(); ++i)
	{
		const auto& c = candidates[i];
		if (c.handle == 0u || c.isSelf || c.isIgxessFg || !c.isLibxessFg)
			continue;
		const int score = (c.inOptiScalerDir ? 2 : 0) + (c.knownBuild ? 1 : 0);
		if (score > bestScore)
		{
			bestScore = score;
			bestIdx = static_cast<int32_t>(i);
		}
	}
	return bestIdx;
}

struct DecodedEntryJump
{
	bool isJump = false;
	bool isRipIndirect = false;
	uint64_t directTarget = 0;
	uint64_t indirectSlotAddr = 0;
};

inline uint32_t ReadLe32(std::span<const uint8_t> bytes, size_t offset) noexcept
{
	return static_cast<uint32_t>(bytes[offset]) |
		(static_cast<uint32_t>(bytes[offset + 1u]) << 8) |
		(static_cast<uint32_t>(bytes[offset + 2u]) << 16) |
		(static_cast<uint32_t>(bytes[offset + 3u]) << 24);
}

inline uint64_t ReadLe64(std::span<const uint8_t> bytes, size_t offset) noexcept
{
	uint64_t v = 0;
	for (size_t i = 0; i < 8u; ++i)
		v |= static_cast<uint64_t>(bytes[offset + i]) << (i * 8u);
	return v;
}

inline DecodedEntryJump DecodeEntryJump(std::span<const uint8_t> bytes, uint64_t entryAddr) noexcept
{
	DecodedEntryJump out{};
	if (bytes.empty() || entryAddr == 0u)
		return out;

	// E9 rel32 (jmp near)
	if (bytes[0] == 0xE9u && bytes.size() >= 5u)
	{
		const int64_t rel = static_cast<int32_t>(ReadLe32(bytes, 1u));
		out.isJump = true;
		out.directTarget = static_cast<uint64_t>(static_cast<int64_t>(entryAddr + 5u) + rel);
		return out;
	}

	// EB rel8 (jmp short)
	if (bytes[0] == 0xEBu && bytes.size() >= 2u)
	{
		const int64_t rel = static_cast<int8_t>(bytes[1]);
		out.isJump = true;
		out.directTarget = static_cast<uint64_t>(static_cast<int64_t>(entryAddr + 2u) + rel);
		return out;
	}

	// FF 25 disp32 (jmp qword ptr [rip + disp32])
	if (bytes.size() >= 6u && bytes[0] == 0xFFu && bytes[1] == 0x25u)
	{
		const int64_t disp = static_cast<int32_t>(ReadLe32(bytes, 2u));
		out.isJump = true;
		out.isRipIndirect = true;
		out.indirectSlotAddr = static_cast<uint64_t>(static_cast<int64_t>(entryAddr + 6u) + disp);
		return out;
	}

	// 48 B8 imm64 FF E0 (mov rax, imm64; jmp rax)
	if (bytes.size() >= 12u && bytes[0] == 0x48u && bytes[1] == 0xB8u &&
		bytes[10] == 0xFFu && bytes[11] == 0xE0u)
	{
		out.isJump = true;
		out.directTarget = ReadLe64(bytes, 2u);
		return out;
	}

	// 49 BB imm64 41 FF E3 (mov r11, imm64; jmp r11)
	if (bytes.size() >= 13u && bytes[0] == 0x49u && bytes[1] == 0xBBu &&
		bytes[10] == 0x41u && bytes[11] == 0xFFu && bytes[12] == 0xE3u)
	{
		out.isJump = true;
		out.directTarget = ReadLe64(bytes, 2u);
		return out;
	}

	return out;
}

inline constexpr bool IsAddressInModuleRange(uint64_t addr, uint64_t modBase, uint32_t modSize) noexcept
{
	if (addr == 0u || modBase == 0u || modSize == 0u)
		return false;
	if (modBase > UINT64_MAX - static_cast<uint64_t>(modSize))
		return false;
	return addr >= modBase && addr < (modBase + static_cast<uint64_t>(modSize));
}

// HostRedirectedEntry (ported from MFG Unlocker, MIT): returns true if entry starts with a
// jump whose resolved target lies within the host (OptiScaler) module image.
inline bool IsHostRedirectedEntry(
	std::span<const uint8_t> bytes,
	uint64_t entryAddr,
	uint64_t indirectTarget,
	bool hasIndirectTarget,
	uint64_t optiBase,
	uint32_t optiSize) noexcept
{
	const DecodedEntryJump dec = DecodeEntryJump(bytes, entryAddr);
	if (!dec.isJump)
		return false;
	const uint64_t target = dec.isRipIndirect ? (hasIndirectTarget ? indirectTarget : 0u) : dec.directTarget;
	return IsAddressInModuleRange(target, optiBase, optiSize);
}

enum class InlineAttachOutcome : uint8_t
{
	InlineActive,
	FallbackUnlock,
	Skipped,
};

struct InlineAttachInput
{
	bool mhInitOk = false;
	uint32_t hookedCount = 0;
	uint32_t redirectedCount = 0;
	uint32_t failedCount = 0;
	bool applyQueuedOk = false;
	bool fallbackUnlockOk = false;
};

struct InlineAttachDecision
{
	InlineAttachOutcome outcome = InlineAttachOutcome::Skipped;
	const char* attach = "skipped";
	const char* reason = "unknown";
};

inline constexpr InlineAttachDecision SelectInlineAttachDecision(const InlineAttachInput& in) noexcept
{
	if (in.mhInitOk && in.applyQueuedOk && in.hookedCount > 0u && in.failedCount == 0u)
		return { InlineAttachOutcome::InlineActive, "inline", "ok" };

	const char* failReason = !in.mhInitOk ? "mh_init_failed"
		: (in.failedCount > 0u ? "mh_create_failed" : (in.hookedCount == 0u ? "no_hooks" : "mh_apply_failed"));

	if (in.fallbackUnlockOk)
		return { InlineAttachOutcome::FallbackUnlock, "fallback_unlock", failReason };

	return { InlineAttachOutcome::Skipped, "skipped", failReason };
}

enum class SwapChainCaptureVia : uint8_t
{
	None = 0,
	Hwnd = 1,
	Legacy = 2,
};

inline constexpr const char* SwapChainCaptureViaTag(SwapChainCaptureVia via) noexcept
{
	switch (via)
	{
	case SwapChainCaptureVia::Hwnd: return "hwnd";
	case SwapChainCaptureVia::Legacy: return "legacy";
	default: return "none";
	}
}

enum class SwapChainProbeOutcome : uint8_t
{
	NotCaptured = 0,
	ProxyCollision = 1,
	NoSwapChain3 = 2,
	CapturedReal = 3,
	AppInputReal = 4,
};

struct SwapChainProbeInput
{
	SwapChainCaptureVia capturedVia = SwapChainCaptureVia::None;
	bool hasAppInput = false;
	bool sameAsXeFgProxy = false;
	bool hasSwapChain3 = false;
};

struct SwapChainProbeDecision
{
	SwapChainProbeOutcome outcome = SwapChainProbeOutcome::NotCaptured;
	const char* verdict = "not_captured";
	const char* source = "none";
};

inline constexpr SwapChainProbeDecision ClassifySwapChainProbe(const SwapChainProbeInput& in) noexcept
{
	const bool fromHook = in.capturedVia != SwapChainCaptureVia::None;
	if (!fromHook && !in.hasAppInput)
		return { SwapChainProbeOutcome::NotCaptured, "not_captured", "none" };
	const char* src = fromHook ? "dxgi_hook" : "app_input";
	if (in.sameAsXeFgProxy)
		return { SwapChainProbeOutcome::ProxyCollision, "proxy_collision", src };
	if (!in.hasSwapChain3)
		return { SwapChainProbeOutcome::NoSwapChain3, "no_sc3", src };
	return fromHook
		? SwapChainProbeDecision{ SwapChainProbeOutcome::CapturedReal, "captured_real", src }
		: SwapChainProbeDecision{ SwapChainProbeOutcome::AppInputReal, "app_real", src };
}

struct HostHudResourceInput
{
	bool hasBackbuffer = false;
	uint32_t bbTexWidth = 0;
	uint32_t bbTexHeight = 0;
	uint32_t bbBaseX = 0;
	uint32_t bbBaseY = 0;
	uint32_t bbSizeX = 0;
	uint32_t bbSizeY = 0;
	uint32_t bbFormat = 0;
	uint32_t bbSampleCount = 1;
	bool bbIsTex2D = true;

	bool hasHudless = false;
	bool hudlessAliasedToBackbuffer = false;
	uint32_t hlTexWidth = 0;
	uint32_t hlTexHeight = 0;
	uint32_t hlBaseX = 0;
	uint32_t hlBaseY = 0;
	uint32_t hlSizeX = 0;
	uint32_t hlSizeY = 0;
	uint32_t hlFormat = 0;
	uint32_t hlSampleCount = 1;
	bool hlIsTex2D = true;

	bool hideHudless = false;
};

struct HostHudResourceAssessment
{
	bool backbufferFullTexture = false;
	bool hasGameHudless = false;
	bool hudlessStructurallyValid = false;
	bool hudlessFormatMismatch = false;
	bool canSubstituteBackbuffer = false;
};

inline constexpr HostHudResourceAssessment AssessHostHudResources(const HostHudResourceInput& in) noexcept
{
	HostHudResourceAssessment out{};
	out.backbufferFullTexture =
		in.hasBackbuffer && in.bbIsTex2D && in.bbSampleCount == 1u &&
		in.bbTexWidth > 0u && in.bbTexHeight > 0u &&
		in.bbBaseX == 0u && in.bbBaseY == 0u &&
		in.bbSizeX == in.bbTexWidth && in.bbSizeY == in.bbTexHeight;

	if (!out.backbufferFullTexture)
		return out;

	out.hasGameHudless = in.hasHudless && !in.hideHudless;
	if (!out.hasGameHudless || in.hudlessAliasedToBackbuffer)
		return out;

	const bool hlFullTex =
		in.hlIsTex2D && in.hlSampleCount == 1u &&
		in.hlTexWidth == in.bbTexWidth && in.hlTexHeight == in.bbTexHeight &&
		in.hlBaseX == 0u && in.hlBaseY == 0u &&
		in.hlSizeX == in.bbTexWidth && in.hlSizeY == in.bbTexHeight;

	if (!hlFullTex)
		return out;

	if (in.hlFormat == in.bbFormat)
	{
		out.hudlessStructurallyValid = true;
		out.canSubstituteBackbuffer = true;
	}
	else
	{
		out.hudlessFormatMismatch = true;
	}
	return out;
}

struct HostHudPlanInput
{
	bool yielded = false;
	bool modeOff = false;
	bool splitCompare = false;
	bool backbufferFullTexture = false;
	bool hasPrevBackbuffer = false;
	bool hudComputeReady = false;
	bool hasOutputs = false;
	uint8_t numInterpolatedFrames = 0;
	uint32_t firstFrameIndex = 0;
	uint32_t paramFrameCount = 0;
	bool uiCompositionEnabled = false;
	bool canSubstituteBackbuffer = false;
	bool canUseHudlessAsScene = false;
	bool hasCompositeHudless = false;

	bool useXeFgNativeUi = false;
	bool useHudlessAsSceneSource = false;
	bool substituteBackbufferForHudless = false;
	bool runToneMapMatch = false;
	bool runHudDiffGuard = false;
	bool runStaticHudUpdate = false;
	bool runHudDiffComposite = false;
	bool runStaticHudComposite = false;
};

struct HostHudExecutePlan
{
	bool eligible = false;
	bool isPairStart = false;
	uint32_t outFirst = 0;
	uint32_t outCount = 0;
	bool patchDisableNativeUi = false;
	bool patchSubstituteBackbufferForHudless = false;
	bool patchUseHudlessAsScene = false;
	bool runToneMapMatch = false;
	bool runHudDiffGuard = false;
	bool runStaticHudUpdate = false;
	bool runHudDiffComposite = false;
	bool runStaticHudComposite = false;
	bool runSplitCompare = false;
};

inline constexpr HostHudExecutePlan PlanHostHudExecute(const HostHudPlanInput& in) noexcept
{
	HostHudExecutePlan plan{};
	if (in.yielded || !in.backbufferFullTexture || !in.hasPrevBackbuffer)
		return plan;
	if (in.modeOff && !in.splitCompare)
		return plan;
	if (in.numInterpolatedFrames == 0u || in.firstFrameIndex >= in.numInterpolatedFrames)
		return plan;

	const uint32_t remaining = static_cast<uint32_t>(in.numInterpolatedFrames) - in.firstFrameIndex;
	const uint32_t count = (in.paramFrameCount == 0u || in.paramFrameCount > remaining)
		? remaining
		: in.paramFrameCount;
	if (count == 0u)
		return plan;

	plan.eligible = true;
	plan.isPairStart = (in.firstFrameIndex == 0u);
	plan.outFirst = in.firstFrameIndex;
	plan.outCount = count;

	if (!in.modeOff)
	{
		if (in.useHudlessAsSceneSource && in.canUseHudlessAsScene)
		{
			plan.patchUseHudlessAsScene = true;
			plan.patchDisableNativeUi = in.uiCompositionEnabled;
		}
		else if (!in.useXeFgNativeUi && in.uiCompositionEnabled)
		{
			plan.patchDisableNativeUi = true;
		}
		else if (in.substituteBackbufferForHudless && in.canSubstituteBackbuffer && in.uiCompositionEnabled)
		{
			plan.patchSubstituteBackbufferForHudless = true;
		}

		if (in.hudComputeReady)
		{
			if (plan.isPairStart)
			{
				plan.runToneMapMatch = in.runToneMapMatch;
				plan.runHudDiffGuard = in.runHudDiffGuard;
				plan.runStaticHudUpdate = in.runStaticHudUpdate;
			}
			if (in.hasOutputs)
			{
				plan.runHudDiffComposite = in.runHudDiffComposite && in.hasCompositeHudless;
				plan.runStaticHudComposite = in.runStaticHudComposite;
			}
		}
	}

	if (in.splitCompare && in.hudComputeReady && in.hasOutputs)
		plan.runSplitCompare = true;

	return plan;
}

} // namespace XeFgHost
