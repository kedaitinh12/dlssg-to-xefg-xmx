#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Pure cross-platform backend selection policy for Model 18 NetworkPort (v17r101, B5).
// Kept free of Windows / D3D12 headers so unit tests compile and run on Linux.
//
// Scope: 3-path backend selection (None / DotProduct / LinAlg) and LinAlg shape selection
// (None / K16 / K32 / K32Emu). RDNA 3/4 matrix backends (AGS WMMA, Vulkan coopmat) are
// intentionally excluded because Model 16 WMMA handles those GPUs.

#include "Dp4aPerformancePolicy.h"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace xefg_network_port
{

enum class NetworkPortBackend : uint8_t
{
	None = 0,
	DotProduct = 1,
	LinAlg = 2,
};

enum class NetworkPortBackendPref : int32_t
{
	Auto = 0,
	Dot = 1,
	LinAlg = 2,
	Off = 3,
};

enum class LinAlgShape : uint8_t
{
	None = 0,
	K16 = 1,    // 16x16x16 INT8->INT32 Wave32
	K32 = 2,    // 16x32x8  INT8->INT32 Wave32
	K32Emu = 3, // 16x16x16 emulated K32 (explicit opt-in ONLY, never auto-selected)
};

enum class LinAlgShapePref : uint8_t
{
	Auto = 0,
	K16 = 1,
	K32 = 2,
	K32Emu = 3,
};

namespace detail
{
	inline char ToLowerAscii(char c) noexcept
	{
		return (c >= 'A' && c <= 'Z') ? static_cast<char>(c + ('a' - 'A')) : c;
	}

	inline std::string_view TrimAscii(std::string_view s) noexcept
	{
		while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' || s.front() == '\n'))
			s.remove_prefix(1);
		while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n'))
			s.remove_suffix(1);
		return s;
	}

	inline bool EqualsIgnoreCaseAscii(std::string_view a, std::string_view b) noexcept
	{
		if (a.size() != b.size())
			return false;
		for (size_t i = 0; i < a.size(); ++i)
		{
			if (ToLowerAscii(a[i]) != ToLowerAscii(b[i]))
				return false;
		}
		return true;
	}
} // namespace detail

inline const char* BackendName(NetworkPortBackend backend) noexcept
{
	switch (backend)
	{
	case NetworkPortBackend::None: return "none";
	case NetworkPortBackend::DotProduct: return "dot";
	case NetworkPortBackend::LinAlg: return "linalg";
	}
	return "none";
}

inline const char* BackendPrefName(NetworkPortBackendPref pref) noexcept
{
	switch (pref)
	{
	case NetworkPortBackendPref::Auto: return "auto";
	case NetworkPortBackendPref::Dot: return "dot";
	case NetworkPortBackendPref::LinAlg: return "linalg";
	case NetworkPortBackendPref::Off: return "off";
	}
	return "auto";
}

inline const char* LinAlgShapeName(LinAlgShape shape) noexcept
{
	switch (shape)
	{
	case LinAlgShape::None: return "none";
	case LinAlgShape::K16: return "k16";
	case LinAlgShape::K32: return "k32";
	case LinAlgShape::K32Emu: return "k32emu";
	}
	return "none";
}

inline const char* LinAlgShapePrefName(LinAlgShapePref pref) noexcept
{
	switch (pref)
	{
	case LinAlgShapePref::Auto: return "auto";
	case LinAlgShapePref::K16: return "k16";
	case LinAlgShapePref::K32: return "k32";
	case LinAlgShapePref::K32Emu: return "k32emu";
	}
	return "auto";
}

inline NetworkPortBackendPref ClampBackendPref(int32_t raw) noexcept
{
	if (raw >= static_cast<int32_t>(NetworkPortBackendPref::Auto) &&
		raw <= static_cast<int32_t>(NetworkPortBackendPref::Off))
	{
		return static_cast<NetworkPortBackendPref>(raw);
	}
	return NetworkPortBackendPref::Auto;
}

// Parses XEFG_NETWORK_PORT_BACKEND:
//   - empty / whitespace-only        -> nullopt (invalid = false)
//   - "auto" | "0"                   -> Auto
//   - "dot"  | "dotproduct" | "1"    -> Dot
//   - "linalg" | "2"                 -> LinAlg
//   - "off"  | "none" | "3"          -> Off
//   - anything else                  -> nullopt (invalid = true)
inline std::optional<NetworkPortBackendPref> ParseNetworkPortBackendEnv(
	std::string_view raw, bool* invalid = nullptr) noexcept
{
	if (invalid)
		*invalid = false;
	const std::string_view v = detail::TrimAscii(raw);
	if (v.empty())
		return std::nullopt;

	if (detail::EqualsIgnoreCaseAscii(v, "auto") || v == "0")
		return NetworkPortBackendPref::Auto;
	if (detail::EqualsIgnoreCaseAscii(v, "dot") || detail::EqualsIgnoreCaseAscii(v, "dotproduct") || v == "1")
		return NetworkPortBackendPref::Dot;
	if (detail::EqualsIgnoreCaseAscii(v, "linalg") || v == "2")
		return NetworkPortBackendPref::LinAlg;
	if (detail::EqualsIgnoreCaseAscii(v, "off") || detail::EqualsIgnoreCaseAscii(v, "none") || v == "3")
		return NetworkPortBackendPref::Off;

	if (invalid)
		*invalid = true;
	return std::nullopt;
}

// Parses XEFG_LINALG_SHAPE / DLSSG_TO_XEFG_LINALG_SHAPE:
//   - empty / whitespace-only        -> nullopt (invalid = false)
//   - "auto"                         -> Auto
//   - "k16" | "16" | "16x16x16"      -> K16
//   - "k32" | "32" | "16x32x8"       -> K32
//   - "k32emu" | "emu"               -> K32Emu (explicit opt-in only)
//   - anything else                  -> nullopt (invalid = true)
inline std::optional<LinAlgShapePref> ParseLinAlgShapeEnv(
	std::string_view raw, bool* invalid = nullptr) noexcept
{
	if (invalid)
		*invalid = false;
	const std::string_view v = detail::TrimAscii(raw);
	if (v.empty())
		return std::nullopt;

	if (detail::EqualsIgnoreCaseAscii(v, "auto"))
		return LinAlgShapePref::Auto;
	if (detail::EqualsIgnoreCaseAscii(v, "k16") || v == "16" || detail::EqualsIgnoreCaseAscii(v, "16x16x16"))
		return LinAlgShapePref::K16;
	if (detail::EqualsIgnoreCaseAscii(v, "k32") || v == "32" || detail::EqualsIgnoreCaseAscii(v, "16x32x8"))
		return LinAlgShapePref::K32;
	if (detail::EqualsIgnoreCaseAscii(v, "k32emu") || detail::EqualsIgnoreCaseAscii(v, "emu"))
		return LinAlgShapePref::K32Emu;

	if (invalid)
		*invalid = true;
	return std::nullopt;
}

struct AliasedLinAlgShapeResolution
{
	LinAlgShapePref value = LinAlgShapePref::Auto;
	bool usedAlias = false;
	bool invalid = false;
};

// Precedence: primary (XEFG_LINALG_SHAPE) > alias (DLSSG_TO_XEFG_LINALG_SHAPE) > Auto.
// Empty/whitespace primary is treated as unset. Invalid primary blocks alias.
inline AliasedLinAlgShapeResolution ResolveAliasedLinAlgShapeEnv(
	std::optional<std::string_view> primaryRaw,
	std::optional<std::string_view> aliasRaw) noexcept
{
	AliasedLinAlgShapeResolution out{};
	if (primaryRaw.has_value())
	{
		const std::string_view trimmed = detail::TrimAscii(*primaryRaw);
		if (!trimmed.empty())
		{
			bool inv = false;
			if (const auto parsed = ParseLinAlgShapeEnv(trimmed, &inv); parsed.has_value())
			{
				out.value = *parsed;
				return out;
			}
			out.invalid = inv;
			return out;
		}
	}
	if (aliasRaw.has_value())
	{
		const std::string_view trimmed = detail::TrimAscii(*aliasRaw);
		if (!trimmed.empty())
		{
			bool inv = false;
			if (const auto parsed = ParseLinAlgShapeEnv(trimmed, &inv); parsed.has_value())
			{
				out.value = *parsed;
				out.usedAlias = true;
				return out;
			}
			out.invalid = inv;
			return out;
		}
	}
	return out;
}

struct LinAlgShapeInputs
{
	bool sm610 = false;
	bool selfTestK16Passed = false;
	bool selfTestK32Passed = false;
	LinAlgShapePref pref = LinAlgShapePref::Auto;
};

struct LinAlgShapeDecision
{
	LinAlgShape shape = LinAlgShape::None;
	const char* reason = "linalg_no_sm610";
};

// Resolves the active LinAlg shape from hardware/self-test results and user shape preference.
// K32Emu is NEVER selected in Auto mode; it requires an explicit K32Emu preference and passing K16 self-test.
inline LinAlgShapeDecision ResolveLinAlgShape(const LinAlgShapeInputs& in) noexcept
{
	LinAlgShapeDecision out{};
	if (!in.sm610)
	{
		out.shape = LinAlgShape::None;
		out.reason = "linalg_no_sm610";
		return out;
	}

	switch (in.pref)
	{
	case LinAlgShapePref::K32Emu:
		if (in.selfTestK16Passed)
		{
			out.shape = LinAlgShape::K32Emu;
			out.reason = "linalg_k32emu_explicit";
		}
		else
		{
			out.shape = LinAlgShape::None;
			out.reason = "linalg_selftest_failed";
		}
		return out;

	case LinAlgShapePref::K32:
		if (in.selfTestK32Passed)
		{
			out.shape = LinAlgShape::K32;
			out.reason = "linalg_k32_explicit";
		}
		else
		{
			out.shape = LinAlgShape::None;
			out.reason = "linalg_selftest_failed";
		}
		return out;

	case LinAlgShapePref::K16:
		if (in.selfTestK16Passed)
		{
			out.shape = LinAlgShape::K16;
			out.reason = "linalg_k16_explicit";
		}
		else
		{
			out.shape = LinAlgShape::None;
			out.reason = "linalg_selftest_failed";
		}
		return out;

	case LinAlgShapePref::Auto:
	default:
		if (in.selfTestK32Passed)
		{
			out.shape = LinAlgShape::K32;
			out.reason = "linalg_k32_auto";
		}
		else if (in.selfTestK16Passed)
		{
			out.shape = LinAlgShape::K16;
			out.reason = "linalg_k16_auto";
		}
		else
		{
			out.shape = LinAlgShape::None;
			out.reason = "linalg_selftest_failed";
		}
		return out;
	}
}

// Model 16's fusion U-Net runs the same eleven programs as model 18's, in the same order, with other weights, and its flow networks the same
// kinds of layers, two more of them and other heads. So this port can run it, too
inline constexpr int32_t kPortedXmxModel = 16;

struct NetworkPortInputs
{
	int32_t runtimePath = 0; // 5 == Plugin::Path::Dp4aPerformance
	int32_t model = 0;       // 18 == MfgKernels::Dp4aModel
	bool isD3D12 = false;    // true on native D3D12 (not vkd3dInterop)
	bool degradedToFallback = false;
	bool dp4aEnvDisabled = false;  // XEFG_DP4A_PERF=0
	bool portEnvDisabled = false;  // XEFG_DP4A_PORT=0 or DLSSG_TO_XEFG_PORT=0
	NetworkPortBackendPref pref = NetworkPortBackendPref::Auto; // env > INI > Auto
	xefg_dp4a_perf::DotSupportLevel dotLevel = xefg_dp4a_perf::DotSupportLevel::None;
	uint32_t dotWaveSize = 32u;
	bool sm610 = false;
	bool selfTestK16Passed = false;
	bool selfTestK32Passed = false;
	LinAlgShapePref shapePref = LinAlgShapePref::Auto;
	bool linAlgRtx50 = false;
	bool model16UNet = false;     // the setting for kPortedXmxModel
	bool amdMatrixCores = false;  // RDNA 3 and 4 have a chain of their own for that (Wmma/MfgUNetChainRuntime.h), and here it runs: not on RDNA 3's integrated graphics
};

struct NetworkPortDecision
{
	NetworkPortBackend backend = NetworkPortBackend::None;
	LinAlgShape linAlgShape = LinAlgShape::None;
	bool linAlgRtx50 = false;
	uint32_t dotWaveSize = 32u;
	const char* reason = "other_path";
};

// LinAlg 3x3 conv dispatch tile config (matches upstream build.py k32_convs / linAlg configs).
// kind: 0=In224, 1=Stride2In112, 2=In64, 3=Stride2In32; sizeClass: 0=Small, 1=Medium, 2=Large.
struct LinAlgConvConfig
{
	uint32_t MT = 1u;
	uint32_t NT = 1u;
	uint32_t WAVES = 2u;
	uint32_t KSPLIT = 1u;
};

constexpr bool IsLinAlgK32Shape(LinAlgShape shape) noexcept
{
	return shape == LinAlgShape::K32 || shape == LinAlgShape::K32Emu;
}

constexpr LinAlgConvConfig ResolveLinAlgConvConfig(
	LinAlgShape shape, bool rtx50, uint32_t kind, int sizeClass) noexcept
{
	const uint32_t k = (kind < 4u) ? kind : 0u;
	const int sc = (sizeClass >= 0 && sizeClass < 3) ? sizeClass : 0;
	if (IsLinAlgK32Shape(shape))
	{
		// [tuning: 0=Rtx30, 1=Rtx50][In224, Stride2In112, In64, Stride2In32][Small, Medium, Large]
		constexpr LinAlgConvConfig k32[2][4][3] = {
			{
				{ { 2, 2, 6, 3 }, { 1, 2, 8, 1 }, { 4, 2, 2, 1 } },
				{ { 2, 2, 6, 3 }, { 1, 2, 4, 1 }, { 4, 2, 2, 1 } },
				{ { 4, 2, 2, 1 }, { 2, 2, 4, 1 }, { 2, 4, 1, 1 } },
				{ { 2, 2, 1, 1 }, { 2, 2, 1, 1 }, { 2, 2, 1, 1 } }
			},
			{
				{ { 2, 2, 3, 3 }, { 2, 2, 6, 3 }, { 2, 2, 3, 3 } },
				{ { 2, 2, 3, 3 }, { 1, 2, 6, 3 }, { 2, 2, 3, 3 } },
				{ { 2, 1, 8, 1 }, { 2, 2, 1, 1 }, { 4, 2, 1, 1 } },
				{ { 1, 2, 4, 1 }, { 1, 2, 1, 1 }, { 2, 4, 1, 1 } }
			}
		};
		return k32[rtx50 ? 1 : 0][k][sc];
	}
	if (k == 0u || k == 1u)
	{
		constexpr LinAlgConvConfig configs[3] = { { 2, 2, 6, 3 }, { 1, 2, 4, 1 }, { 2, 2, 2, 1 } };
		return configs[sc];
	}
	if (k == 2u)
	{
		constexpr LinAlgConvConfig in64[3] = { { 2, 1, 2, 1 }, { 1, 2, 4, 1 }, { 1, 2, 2, 1 } };
		return in64[sc];
	}
	constexpr LinAlgConvConfig stride2In32[3] = { { 1, 2, 2, 1 }, { 2, 2, 2, 1 }, { 1, 2, 2, 1 } };
	return stride2In32[sc];
}

// Thread groups of the dot product kernels, for a config of any of the tables (PortDot.h's structs, Dp4aFastKernels.h, VulkanDp4aPolicy.h).
struct DotGroups
{
	uint32_t x = 0u;
	uint32_t y = 0u;
};

// PortConvDot: pixels of the row-major image and OC output channels per group
template <typename ConfigT>
constexpr DotGroups ConvDotGroups(const ConfigT& c, uint32_t width, uint32_t height, uint32_t channels) noexcept
{
	const uint32_t pixels = c.LANES * c.WAVES / c.KSPLIT * c.PX;
	return { (width * height + pixels - 1u) / pixels, channels / c.OC };
}

// A side of the fusion U-Net at a part of its size, as Delta-FG has it (Valarck82, GPL-3.0): 0 whole, 1 three quarters, 2 half. Even, so that layer 0's pooling
// reads no further than its tensor's halo
constexpr uint32_t ScaledUNetSize(uint32_t whole, int32_t scale) noexcept
{
	const uint32_t part = scale == 1 ? (whole * 3u / 4u + 1u) / 2u * 2u : scale == 2 ? (whole / 2u + 1u) / 2u * 2u : whole;
	return part < 2u ? whole : part;
}

// The picture's side in it. Model 16 pads its input (512 x 192 for 320 x 180), and only the input is ScaledUNetSize's
constexpr uint32_t ScaledUNetPicture(uint32_t picture, uint32_t whole, uint32_t part) noexcept
{
	return static_cast<uint32_t>((uint64_t{ picture } * part + whole - 1u) / whole);
}

// Whether the i-th of the count generated frames of a pair, from 1 on, is a side one: at 4x and up those further from the pair's middle than the one or two
// in it, at 3x, where both are as far from it, the second. None at 2x. After Delta-FG's SideFrame (Valarck82, GPL-3.0)
constexpr bool IsSideFrame(uint32_t i, uint32_t count) noexcept
{
	if (i < 1u || i > count || count < 2u)
		return false;
	if (count == 2u)
		return i == 2u;
	const uint32_t n = count + 1u, away = 2u * i > n ? 2u * i - n : n - 2u * i; // from the middle, in halves of a step
	return away > n % 2u;
}

// PortUNetConvDot, for outW x outH output pixels (its header comment)
template <typename ConfigT>
constexpr DotGroups UNetDotGroups(const ConfigT& v, uint32_t outW, uint32_t outH, uint32_t channels) noexcept
{
	const auto up = [](uint32_t a, uint32_t b) noexcept { return (a + b - 1u) / b; };
	const uint32_t threads = v.LANES * v.WAVES / (v.OSPLIT * v.BSPLIT), y = channels / (v.OC * v.OSPLIT);
	if (v.TW)
	{
		const uint32_t tileW = v.patch ? v.TW * v.PX : v.TW;
		const uint32_t tileH = v.patch ? threads / v.TW : threads * v.PX / v.TW;
		return { up(outW, tileW) * up(outH, tileH), y };
	}
	return { v.patch ? up(up(outW, v.PX) * outH, threads) : up(outW * outH, threads * v.PX), y };
}

// Pure decision gate for Model 18 NetworkPort backend selection.
// Precedence:
//   0. Model 16 with its setting: any path, only for its U-Net, not with AMD's matrix cores ("amd_unet_chain")
//   1. Non-Dp4aPerformance path (including Fallback) -> ALWAYS None ("other_path")
//   2. Degraded to Fallback / XEFG_DP4A_PERF=0 / XEFG_DP4A_PORT=0 / non-D3D12 / non-Model-18 -> None
//   3. pref == Off    -> None ("backend_off")
//   4. pref == Dot    -> DotProduct whenever dotLevel >= Usable (Preferred or Usable), else None ("dot_unavailable")
//   5. pref == LinAlg -> LinAlg when sm610 + self-test passes, else None ("linalg_no_sm610" | "linalg_selftest_failed")
//   6. pref == Auto   -> LinAlg (K32 > K16, never K32Emu) -> DotProduct (Preferred only, model 16 Usable, too) -> None
inline NetworkPortDecision ResolveNetworkPortBackend(const NetworkPortInputs& in) noexcept
{
	NetworkPortDecision out{};
	out.dotWaveSize = (in.dotWaveSize == 64u) ? 64u : 32u;

	const bool model16 = in.model == kPortedXmxModel && in.model16UNet;
	if (model16 && in.amdMatrixCores)
	{
		out.reason = "amd_unet_chain";
		return out;
	}
	if (!model16 && in.runtimePath != xefg_dp4a_perf::kPathDp4aPerformance)
	{
		out.reason = "other_path";
		return out;
	}
	if (in.degradedToFallback)
	{
		out.reason = "degraded_to_fallback";
		return out;
	}
	if (in.dp4aEnvDisabled)
	{
		out.reason = "dp4a_env_disabled";
		return out;
	}
	if (in.portEnvDisabled)
	{
		out.reason = "port_env_disabled";
		return out;
	}
	if (!in.isD3D12)
	{
		out.reason = "not_d3d12";
		return out;
	}
	if (!model16 && in.model != xefg_dp4a_perf::kDp4aModel)
	{
		out.reason = "wrong_model";
		return out;
	}

	switch (in.pref)
	{
	case NetworkPortBackendPref::Off:
		out.reason = "backend_off";
		return out;

	case NetworkPortBackendPref::Dot:
		if (in.dotLevel == xefg_dp4a_perf::DotSupportLevel::Preferred)
		{
			out.backend = NetworkPortBackend::DotProduct;
			out.reason = "dot_preferred";
		}
		else if (in.dotLevel == xefg_dp4a_perf::DotSupportLevel::Usable)
		{
			out.backend = NetworkPortBackend::DotProduct;
			out.reason = "dot_forced";
		}
		else
		{
			out.reason = "dot_unavailable";
		}
		return out;

	case NetworkPortBackendPref::LinAlg:
	{
		const auto shapeDec = ResolveLinAlgShape({
			in.sm610,
			in.selfTestK16Passed,
			in.selfTestK32Passed,
			in.shapePref
		});
		if (shapeDec.shape != LinAlgShape::None)
		{
			out.backend = NetworkPortBackend::LinAlg;
			out.linAlgShape = shapeDec.shape;
			out.linAlgRtx50 = in.linAlgRtx50 && IsLinAlgK32Shape(shapeDec.shape);
		}
		out.reason = shapeDec.reason;
		return out;
	}

	case NetworkPortBackendPref::Auto:
	default:
	{
		const auto shapeDec = ResolveLinAlgShape({
			in.sm610,
			in.selfTestK16Passed,
			in.selfTestK32Passed,
			in.shapePref
		});
		if (shapeDec.shape != LinAlgShape::None)
		{
			out.backend = NetworkPortBackend::LinAlg;
			out.linAlgShape = shapeDec.shape;
			out.linAlgRtx50 = in.linAlgRtx50 && IsLinAlgK32Shape(shapeDec.shape);
			out.reason = shapeDec.reason;
			return out;
		}
		if (in.dotLevel == xefg_dp4a_perf::DotSupportLevel::Preferred)
		{
			out.backend = NetworkPortBackend::DotProduct;
			out.reason = "dot_preferred";
			return out;
		}
		// Its setting asks for the port, which stays only where it's quicker on this very card (Dp4aNetworkPort.cpp times it)
		if (model16 && in.dotLevel == xefg_dp4a_perf::DotSupportLevel::Usable)
		{
			out.backend = NetworkPortBackend::DotProduct;
			out.reason = "dot_usable_timed";
			return out;
		}
		out.reason = (in.dotLevel == xefg_dp4a_perf::DotSupportLevel::Usable)
			? "dot_usable_not_preferred"
			: "no_backend_available";
		return out;
	}
	}
}

inline std::string FormatNetworkPortLog(
	const NetworkPortDecision& d, NetworkPortBackendPref pref)
{
	std::string out;
	out.reserve(128);
	out += "\"backend\":\"";
	out += BackendName(d.backend);
	out += "\",\"linalg_shape\":\"";
	out += LinAlgShapeName(d.linAlgShape);
	if (d.backend == NetworkPortBackend::LinAlg && IsLinAlgK32Shape(d.linAlgShape))
	{
		out += "\",\"linalg_tuning\":\"";
		out += d.linAlgRtx50 ? "rtx50" : "rtx30";
	}
	out += "\",\"pref\":\"";
	out += BackendPrefName(pref);
	out += "\",\"reason\":\"";
	out += (d.reason ? d.reason : "unknown");
	out += "\"";
	return out;
}

} // namespace xefg_network_port
