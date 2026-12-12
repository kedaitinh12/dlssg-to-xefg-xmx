#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Pure cross-platform policy for DP4A Performance (model 18, Port/dot4 only, NO matrix cores).
// Zero Win32 dependencies so every hard matrix-off guard, shader classification, and tile-size
// decision is directly unit-testable under ASan/UBSan.
//
// Model-18 shader size/FNV-1a table derived from upstream dlssg-to-xefg NetworkPort.cpp (GPL-3.0),
// intentionally excluding WaveMatrix / AMD intrinsics / LinAlg / CooperativeMatrix backends.

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace xefg_dp4a_perf
{

// Matches Plugin::Path integer values: 0=XmxPort, 1=Cuda, 2=Fallback, 3=XmxNative, 4=Wmma, 5=Dp4aPerformance.
inline constexpr int32_t kPathFallback = 2;
inline constexpr int32_t kPathWmma = 4;
inline constexpr int32_t kPathDp4aPerformance = 5;
inline constexpr int32_t kDp4aModel = 18;
inline constexpr uint32_t kVendorAmd = 0x1002u;

enum class MatrixBackend : uint8_t
{
	None = 0,
	AmdDriverExt = 1,
	DirectXLinAlg = 2,
	VulkanCoopMat = 3,
	CudaTensor = 4,
};

inline constexpr const char* MatrixBackendName(MatrixBackend b) noexcept
{
	switch (b)
	{
	case MatrixBackend::AmdDriverExt:  return "amd_ext";
	case MatrixBackend::DirectXLinAlg: return "linalg";
	case MatrixBackend::VulkanCoopMat: return "coopmat";
	case MatrixBackend::CudaTensor:    return "cuda";
	case MatrixBackend::None:
	default:                           return "none";
	}
}

// Hard matrix-off guard: when effectivePath is Dp4aPerformance (or Fallback), NO matrix backend
// (amd_ext, linalg, coopmat, cuda) may ever be selected — even on RDNA 3/4 or RTX GPUs.
inline constexpr MatrixBackend GuardMatrixBackend(int32_t effectivePath, MatrixBackend candidate) noexcept
{
	if (effectivePath == kPathDp4aPerformance || effectivePath == kPathFallback)
		return MatrixBackend::None;
	return candidate;
}

struct RouteInput
{
	int32_t requestedPath = 0;
	uint32_t vendorId = 0;
	bool isRdna2 = false;
	bool isRdna3 = false;
	bool isRdna4 = false;
	bool hasAmdExt = false;
	bool hasLinAlg = false;
	bool hasCoopMat = false;
	bool hasCuda = false;
	bool envDisabled = false;
	bool shaderPackReady = false;
};

struct RouteDecision
{
	bool active = false;
	bool matrixAllowed = true;
	MatrixBackend matrixBackend = MatrixBackend::None;
	bool usePortDot4 = false;
	int32_t model = kDp4aModel;
	const char* reason = "inactive";
};

inline constexpr RouteDecision ResolveRoute(const RouteInput& in) noexcept
{
	if (in.requestedPath != kPathDp4aPerformance)
		return { false, true, MatrixBackend::None, false, 0, "other_path" };

	// Hard guard: DP4A Performance NEVER permits any matrix core backend on any architecture.
	if (in.envDisabled)
		return { false, false, MatrixBackend::None, false, kDp4aModel, "env_disabled" };

	if (!in.shaderPackReady)
		return { true, false, MatrixBackend::None, false, kDp4aModel, "port_dot4_passthrough_no_pack" };

	return { true, false, MatrixBackend::None, true, kDp4aModel, "port_dot4_ready" };
}

// Auto-selection gate: only AMD RDNA 2 without WMMA when the DP4A Performance shader pack is present.
// Never overrides RDNA 3/4 (WMMA), NVIDIA (CUDA), or Intel (XMX).
inline constexpr bool ShouldAutoSelectDp4aPerformance(
	uint32_t vendorId, bool isRdna2, bool wmmaReady, bool dp4aPerfPackReady) noexcept
{
	return vendorId == kVendorAmd && isRdna2 && !wmmaReady && dp4aPerfPackReady;
}

// XeFG model-18 (1.3.4) shader classification for the 3 ported parts (CoarseFlow, RefineFlow, FusionUNet) + FlowUp.
enum class Model18Layer : uint8_t
{
	CoarseIn = 0,
	CoarseDown,
	CoarseConv,
	CoarseHead,
	RefineIn,
	RefineDown,
	RefineConv,
	RefineHead,
	UNet0,
	UNet1,
	UNet2,
	UNet3,
	UNet4,
	UNet5,
	UNet6,
	UNet7,
	UNet8,
	UNet9,
	UNet10,
	FlowUp,
	Unknown = 0xFF,
};

enum class PortPart : uint8_t
{
	CoarseFlow = 0,
	RefineFlow = 1,
	FusionUNet = 2,
	None = 0xFF,
};

inline constexpr uint32_t kPortPartCount = 3u;

inline constexpr PortPart PartOf(Model18Layer layer) noexcept
{
	switch (layer)
	{
	case Model18Layer::CoarseIn:
	case Model18Layer::CoarseDown:
	case Model18Layer::CoarseConv:
	case Model18Layer::CoarseHead:
		return PortPart::CoarseFlow;
	case Model18Layer::RefineIn:
	case Model18Layer::RefineDown:
	case Model18Layer::RefineConv:
	case Model18Layer::RefineHead:
		return PortPart::RefineFlow;
	case Model18Layer::UNet0:
	case Model18Layer::UNet1:
	case Model18Layer::UNet2:
	case Model18Layer::UNet3:
	case Model18Layer::UNet4:
	case Model18Layer::UNet5:
	case Model18Layer::UNet6:
	case Model18Layer::UNet7:
	case Model18Layer::UNet8:
	case Model18Layer::UNet9:
	case Model18Layer::UNet10:
		return PortPart::FusionUNet;
	default:
		return PortPart::None;
	}
}

inline constexpr uint32_t ExpectedPartDispatches(PortPart part) noexcept
{
	switch (part)
	{
	case PortPart::CoarseFlow: return 9u;  // In, Down, Conv x6, Head
	case PortPart::RefineFlow: return 9u;  // In, Down, Conv x6, Head
	case PortPart::FusionUNet: return 12u; // UNet0..UNet9, UNet10, UNet9
	default:                   return 0u;
	}
}

inline constexpr const char* PartName(PortPart part) noexcept
{
	switch (part)
	{
	case PortPart::CoarseFlow: return "coarse_flow";
	case PortPart::RefineFlow: return "refine_flow";
	case PortPart::FusionUNet: return "fusion_unet";
	default:                   return "none";
	}
}

struct KnownModel18Shader
{
	size_t size;
	uint64_t hash;
	Model18Layer layer;
	uint32_t clamp;
};

inline constexpr std::array<KnownModel18Shader, 30> kKnownModel18Shaders = {{
	// AMD flow set
	{  6468u, 0x021b07c6f988f1b3ULL, Model18Layer::CoarseIn,   65536u },
	{ 11764u, 0xd4442f2667a7866cULL, Model18Layer::CoarseDown, 131072u },
	{ 12068u, 0x1f938761d8d596fbULL, Model18Layer::CoarseConv, 65536u },
	{ 12068u, 0xff2addc12427364cULL, Model18Layer::CoarseConv, 131072u },
	{  6972u, 0x230a9c2c11eaaf3eULL, Model18Layer::CoarseHead, 131072u },
	{ 16432u, 0x060fddff6d47a1b9ULL, Model18Layer::RefineIn,   131072u },
	{ 20336u, 0x84c9f8bc7a65a6e8ULL, Model18Layer::RefineDown, 131072u },
	{ 20832u, 0x8fa295ed29c0e8feULL, Model18Layer::RefineConv, 65536u },
	{ 20832u, 0x4716f16ed792e49fULL, Model18Layer::RefineConv, 131072u },
	{  5860u, 0x70ecb216a19116adULL, Model18Layer::RefineHead, 131072u },
	// Non-AMD flow set
	{  7004u, 0xba22b3367bf2b905ULL, Model18Layer::CoarseIn,   65536u },
	{ 13592u, 0x2c92381e99dfe77dULL, Model18Layer::CoarseDown, 131072u },
	{ 13704u, 0x11e9e499a6cc469eULL, Model18Layer::CoarseConv, 65536u },
	{ 13704u, 0xf751af3965a7e809ULL, Model18Layer::CoarseConv, 131072u },
	{ 18264u, 0x39a241b9b28c52e6ULL, Model18Layer::RefineIn,   131072u },
	{ 23508u, 0xce3d0c05362738f7ULL, Model18Layer::RefineDown, 131072u },
	{ 23912u, 0xadd67a1f7bdd508aULL, Model18Layer::RefineConv, 65536u },
	{ 23912u, 0xacdcb7bf292678d8ULL, Model18Layer::RefineConv, 131072u },
	// Shared fusion U-Net
	{ 47728u, 0xe1baf9b34c7b55d1ULL, Model18Layer::UNet0,      0u },
	{ 53304u, 0xc186d009be4ccbd1ULL, Model18Layer::UNet1,      0u },
	{ 54196u, 0x10c80c9b41dc5a1fULL, Model18Layer::UNet2,      0u },
	{ 54224u, 0x4aad591e03412844ULL, Model18Layer::UNet3,      0u },
	{ 56256u, 0x48ee9d2890e51bd3ULL, Model18Layer::UNet4,      0u },
	{ 57376u, 0x7f5d33a6c12587b0ULL, Model18Layer::UNet5,      0u },
	{ 56280u, 0xa363875501e17d22ULL, Model18Layer::UNet6,      0u },
	{ 57372u, 0x82deeaebb53c1497ULL, Model18Layer::UNet7,      0u },
	{ 35316u, 0xcab87d4c156b9173ULL, Model18Layer::UNet8,      0u },
	{ 35852u, 0x1f9af5ebb3b64e33ULL, Model18Layer::UNet9,      0u },
	{ 28764u, 0xb162cac2c4a02dadULL, Model18Layer::UNet10,     0u },
	// Shared flow upsample
	{  3892u, 0x0b7ec63a601e6fc4ULL, Model18Layer::FlowUp,     0u },
}};

inline constexpr bool IsKnownModel18ShaderSize(size_t size) noexcept
{
	for (const auto& k : kKnownModel18Shaders)
	{
		if (k.size == size)
			return true;
	}
	return false;
}

inline uint64_t Fnv1a64(const void* data, size_t size) noexcept
{
	if (!data || size == 0u)
		return 0u;
	uint64_t hash = 0xCBF29CE484222325ULL;
	const auto* bytes = static_cast<const uint8_t*>(data);
	for (size_t i = 0; i < size; ++i)
		hash = (hash ^ bytes[i]) * 0x100000001B3ULL;
	return hash;
}

inline constexpr const KnownModel18Shader* ClassifyModel18Shader(size_t size, uint64_t hash) noexcept
{
	for (const auto& k : kKnownModel18Shaders)
	{
		if (k.size == size && k.hash == hash)
			return &k;
	}
	return nullptr;
}

// Resolution bucket for v17r66 dot4 tile selection (1080p / 1440p / 4K).
enum class TileSizeClass : uint8_t
{
	Small = 0,  // <= 1080p (<= 2.2M px)
	Medium = 1, // <= 1440p (<= 4.2M px)
	Large = 2,  // >  1440p (4K+)
};

inline constexpr TileSizeClass SelectTileSizeClass(uint32_t width, uint32_t height) noexcept
{
	const uint64_t pixels = static_cast<uint64_t>(width) * static_cast<uint64_t>(height);
	if (pixels <= 2200000ULL)
		return TileSizeClass::Small;
	if (pixels <= 4200000ULL)
		return TileSizeClass::Medium;
	return TileSizeClass::Large;
}

inline std::string FormatRouteLogFields(const RouteDecision& d, uint32_t partsReadyMask, uint32_t partsSeenMask)
{
	std::string out;
	out.reserve(160u);
	out += "\"state\":\"";
	out += d.active ? "active" : "inactive";
	out += "\",\"matrix\":\"";
	out += d.matrixAllowed ? MatrixBackendName(d.matrixBackend) : "off";
	out += "\",\"mode\":\"port_dot4\",\"model\":";
	out += std::to_string(d.model);
	out += ",\"pack_ready\":";
	out += d.usePortDot4 ? "true" : "false";
	out += ",\"parts_ready\":";
	out += std::to_string(partsReadyMask);
	out += ",\"parts_seen\":";
	out += std::to_string(partsSeenMask);
	out += ",\"reason\":\"";
	out += (d.reason ? d.reason : "unknown");
	out += "\"";
	return out;
}

} // namespace xefg_dp4a_perf
