#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Pure cross-platform per-(arch, layer, resolution-class) shader variant selection policy (v17r54).
// Zero Win32/D3D12 dependencies so Linux CI unit tests exercise the exact production logic.
//
// The production table (kDefaultVariantTable) starts empty so existing behavior is preserved until
// populated from real-shape ABBA benchmark data (layer_bench_<arch>.tsv, requiring EXACT + >=3% speedup).

#include "../../vulkan/VulkanPolicy.h"

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace xefg_wmma_variant
{

// Matches the 3 resolution classes used by the U-Net chain (<=1080p, <=1440p, >1440p).
enum class ResClass : uint8_t
{
	Le1080p = 0,
	Le1440p = 1,
	Gt1440p = 2,
};

inline constexpr ResClass ClassifyResolution(uint32_t width, uint32_t height) noexcept
{
	const uint64_t pixels = static_cast<uint64_t>(width) * static_cast<uint64_t>(height);
	if (pixels <= 1920ull * 1080ull)
		return ResClass::Le1080p;
	if (pixels <= 2560ull * 1440ull)
		return ResClass::Le1440p;
	return ResClass::Gt1440p;
}

inline constexpr const char* ResClassName(ResClass rc) noexcept
{
	switch (rc)
	{
	case ResClass::Le1080p: return "le1080p";
	case ResClass::Le1440p: return "le1440p";
	case ResClass::Gt1440p: return "gt1440p";
	default: return "unknown";
	}
}

enum class LayerVariant : uint8_t
{
	Default = 0,   // Keep active route's default backend/shader
	Dot4,          // Stock/baseline D3D12 dot4
	Dot4Wave64,    // D3D12 dot4 forced Wave64
	Dot4V17r36,    // D3D12 dot4 v17r36 variant
	AmdExt,        // RDNA 4 AMD driver ext WaveMatrix
	AmdExtRdna3,   // RDNA 3 AMD driver ext WaveMatrix
	LinAlg,        // SM 6.10 Linear Algebra Wave64
};

inline constexpr const char* LayerVariantName(LayerVariant v) noexcept
{
	switch (v)
	{
	case LayerVariant::Default:     return "default";
	case LayerVariant::Dot4:        return "dot4";
	case LayerVariant::Dot4Wave64:  return "dot4_w64";
	case LayerVariant::Dot4V17r36:  return "dot4_v17r36";
	case LayerVariant::AmdExt:      return "amd_ext";
	case LayerVariant::AmdExtRdna3: return "amd_ext_rdna3";
	case LayerVariant::LinAlg:      return "linalg";
	default: return "unknown";
	}
}

struct VariantOverrideEntry
{
	VulkanPolicy::AmdArch arch{ VulkanPolicy::AmdArch::Unknown };
	std::string_view program{};
	ResClass resClass{ ResClass::Le1080p };
	LayerVariant variant{ LayerVariant::Default };
};

// Minimum median ABBA speedup required before overriding a layer away from Default (3%).
inline constexpr double kMinOverrideSpeedupRatio = 1.03;

inline constexpr bool ShouldAdoptOverrideVariant(bool exact, double medianSpeedupVsDefault) noexcept
{
	return exact && medianSpeedupVsDefault >= kMinOverrideSpeedupRatio;
}

inline constexpr LayerVariant SelectVariantFromTable(
	const VariantOverrideEntry* entries,
	size_t count,
	VulkanPolicy::AmdArch arch,
	std::string_view layerProgram,
	ResClass resClass) noexcept
{
	if (!entries || count == 0u || layerProgram.empty())
		return LayerVariant::Default;
	for (size_t i = 0; i < count; ++i)
	{
		const auto& e = entries[i];
		if (e.arch == arch && e.resClass == resClass && e.program == layerProgram)
			return e.variant;
	}
	return LayerVariant::Default;
}

// Production table: intentionally empty in v17r54 until populated from real-shape layer_bench_<arch>.tsv.
inline constexpr size_t kDefaultVariantTableCount = 0u;
inline constexpr const VariantOverrideEntry* kDefaultVariantTable = nullptr;

inline constexpr LayerVariant SelectVariant(
	VulkanPolicy::AmdArch arch,
	std::string_view layerProgram,
	ResClass resClass) noexcept
{
	return SelectVariantFromTable(kDefaultVariantTable, kDefaultVariantTableCount, arch, layerProgram, resClass);
}

} // namespace xefg_wmma_variant
