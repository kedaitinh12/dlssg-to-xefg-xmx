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
	Off  = 1,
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
} // namespace XeFgHost
