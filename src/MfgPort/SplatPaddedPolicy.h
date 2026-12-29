#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Pure policy helpers for v17r61:
// - XeFG motion-vector splat shader recognition (4000B Model 18 native, 4008B/4012B Model 16 motion-aware)
// - Padded splat & HalfInputs activation gating (HalfInputs requires an active padded splat on the route)
// - OptiScaler tab-driven HUD GPU profiler idle gating (Timing::Wanted)

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <string_view>

namespace xefg_splat_policy
{
	inline constexpr size_t kNativeSplatModel18Bytes = 4000u;
	inline constexpr size_t kLogOnlySplatModel18Bytes = 4004u; // model 18's for inverted depth. The shader port only logs it
	inline constexpr uint64_t kSplatModel18InvertedFnv = 0x93ba36c35641a467ull; // FNV-1a 64 of it (upstream dlssg-to-xefg)
	inline constexpr size_t kNativeSplatStandardBytes = 4008u;
	inline constexpr size_t kNativeSplatInvertedBytes = 4012u;

	inline constexpr std::string_view kNativeSplatStandardSha256 =
		"3f3f91d2ecd4345042f0519f7455776314be9e7730453a3fcb42c57f0acb49b5";
	inline constexpr std::string_view kNativeSplatInvertedSha256 =
		"c3649191906bdd300462dbafe6add8f82b09e8e10c41e92784a209d99513224b";

	enum class SplatKind : uint8_t
	{
		None = 0,
		Native4000 = 1,          // Upstream 4000-byte XeFG splat -> XeFGSplatPadded
		MotionAwareStandard = 2, // 4008-byte native / splat_motion_aware -> splat_motion_aware_padded
		MotionAwareInverted = 3, // 4012-byte native / splat_motion_aware_inverted -> splat_motion_aware_inverted_padded
		Native4004 = 4,          // Model 18 with inverted depth -> XeFGSplatPaddedInverted
	};

	inline constexpr int32_t kModelPorted16 = 16;
	inline constexpr int32_t kModelDp4a18 = 18;

	inline constexpr uint32_t SplatKindBit(SplatKind kind) noexcept
	{
		return (kind == SplatKind::None) ? 0u : (1u << static_cast<uint32_t>(kind));
	}

	inline constexpr uint32_t SplatKindMaskForModel(int32_t model) noexcept
	{
		if (model == kModelDp4a18)
			return SplatKindBit(SplatKind::Native4000) | SplatKindBit(SplatKind::Native4004);
		return SplatKindBit(SplatKind::MotionAwareStandard) | SplatKindBit(SplatKind::MotionAwareInverted);
	}

	inline constexpr bool PaddedSplatReadyForModel(uint32_t readyMask, int32_t model) noexcept
	{
		return (readyMask & SplatKindMaskForModel(model)) != 0u;
	}

	// P3 (upstream FakeMichau NetworkPort::Release(device)):
	// A tracked padded-splat pair belongs to targetDevice when either its recorded creation device
	// or its GetDevice() owner matches targetDevice (or targetDevice == 0 for full teardown).
	inline constexpr bool ShouldReleasePaddedSplatEntry(uintptr_t entryDevice,
		uintptr_t queriedOwnerDevice, uintptr_t targetDevice) noexcept
	{
		if (targetDevice == 0u)
			return true;
		return (entryDevice != 0u && entryDevice == targetDevice) ||
		       (queriedOwnerDevice != 0u && queriedOwnerDevice == targetDevice);
	}

	inline constexpr bool ShouldResetPaddedSplatFailedMask(size_t remainingCount, size_t releasedCount) noexcept
	{
		return releasedCount > 0u && remainingCount == 0u;
	}

	enum class SplatPadOverride : int8_t
	{
		Auto = -1,
		ForceOff = 0,
		ForceOn = 1,
	};

	inline constexpr bool IsKnownSplatByteSize(size_t bytes) noexcept
	{
		return bytes == kNativeSplatModel18Bytes ||
			bytes == kNativeSplatStandardBytes ||
			bytes == kNativeSplatInvertedBytes;
	}

	// v17r116b: log-only 4004B Model 18 splat discovery (do NOT include in IsKnownSplatByteSize or SplatKind).
	inline constexpr bool IsLogOnlySplatByteSize(size_t bytes) noexcept
	{
		return bytes == kLogOnlySplatModel18Bytes;
	}

	inline constexpr SplatKind ClassifyNativeSplat(size_t bytes, std::string_view sha256) noexcept
	{
		if (bytes == kNativeSplatModel18Bytes)
			return SplatKind::Native4000;
		if (bytes == kNativeSplatStandardBytes && sha256 == kNativeSplatStandardSha256)
			return SplatKind::MotionAwareStandard;
		if (bytes == kNativeSplatInvertedBytes && sha256 == kNativeSplatInvertedSha256)
			return SplatKind::MotionAwareInverted;
		return SplatKind::None;
	}

	inline constexpr bool IsModel18InvertedSplat(const uint8_t* bytes, size_t size) noexcept
	{
		if (!bytes || size != kLogOnlySplatModel18Bytes)
			return false;
		uint64_t hash = 0xcbf29ce484222325ull;
		for (size_t i = 0; i < size; ++i)
			hash = (hash ^ bytes[i]) * 0x100000001b3ull;
		return hash == kSplatModel18InvertedFnv;
	}

	inline constexpr const char* SplatKindName(SplatKind kind) noexcept
	{
		switch (kind)
		{
		case SplatKind::Native4000: return "native_4000";
		case SplatKind::Native4004: return "native_4004";
		case SplatKind::MotionAwareStandard: return "splat_motion_aware";
		case SplatKind::MotionAwareInverted: return "splat_motion_aware_inverted";
		default: return "none";
		}
	}

	inline constexpr SplatPadOverride ParseSplatPadOverride(std::string_view value) noexcept
	{
		if (value == "0" || value == "off" || value == "OFF" || value == "false" || value == "FALSE")
			return SplatPadOverride::ForceOff;
		if (value == "1" || value == "on" || value == "ON" || value == "true" || value == "TRUE")
			return SplatPadOverride::ForceOn;
		return SplatPadOverride::Auto;
	}

	// XEFG_SPLAT_PAD, read once (Wmma/wmma_route.cpp)
	SplatPadOverride ReadSplatPadOverride() noexcept;

	struct HalfInputsDecision
	{
		bool smallInputs{ false };         // MVs already smaller than output (e.g. upscaler)
		bool halfUsable{ false };          // Depth & MVs of the output's size, or up to 1.9x smaller: HalfInputs can take them
		bool runHalfInputs{ false };       // Execute HalfInputs compute pass this frame
		bool padSplat{ false };            // Swap splat PSO to padded variant this frame
		bool deniedNoPaddedSplat{ false }; // User requested HalfInputs but padded splat is unavailable/disabled
	};

	// One side of an input HalfInputs.hlsl can lower to half the output's: a block of the result has one or two of its pixels
	inline constexpr bool CanHalve(uint32_t input, uint32_t output) noexcept
	{
		return input <= output && static_cast<uint64_t>(output) * 10u <= static_cast<uint64_t>(input) * 19u;
	}

	// One side of what depth and motion vectors of different sizes are given both, since XeFG turns those down: the smaller one, but at least
	// half of the depth's, which is as far as HalfInputs.hlsl goes (Delta-FG Build 79)
	inline constexpr uint32_t SharedInputSide(uint32_t depth, uint32_t vectors) noexcept
	{
		const uint32_t smaller = depth < vectors ? depth : vectors, half = depth / 2u + depth % 2u;
		return smaller > half ? smaller : half;
	}

	// The camera's jitter for XeFG, which adds it to a pixel's place in cells of the depth it is given. The game's is in pixels of its own depth,
	// so it goes with the size when the depth is given in another one (FakeMichau/dlssg-to-xefg Build 30)
	inline constexpr float JitterInCells(float jitter, uint32_t gameSide, uint32_t givenSide) noexcept
	{
		return gameSide == 0u || givenSide == 0u || gameSide == givenSide ? jitter
			: jitter * static_cast<float>(givenSide) / static_cast<float>(gameSide);
	}

	inline constexpr HalfInputsDecision ResolveHalfInputsAndPadSplat(
		uint32_t outW, uint32_t outH,
		uint32_t depthW, uint32_t depthH,
		uint32_t mvW, uint32_t mvH,
		bool halfInputsRequested,
		bool paddedSplatReady,
		SplatPadOverride padOverride) noexcept
	{
		HalfInputsDecision d{};
		d.smallInputs = (mvW > 0u && mvH > 0u && mvW < outW && mvH < outH);
		d.halfUsable = (outW >= 2u && outH >= 2u &&
			CanHalve(depthW, outW) && CanHalve(depthH, outH) &&
			CanHalve(mvW, outW) && CanHalve(mvH, outH));

		const bool padAllowed = paddedSplatReady && (padOverride != SplatPadOverride::ForceOff);
		if (!padAllowed)
		{
			if (halfInputsRequested && d.halfUsable)
				d.deniedNoPaddedSplat = true;
			d.runHalfInputs = false;
			d.padSplat = false;
			return d;
		}

		d.runHalfInputs = d.halfUsable && halfInputsRequested;
		if (padOverride == SplatPadOverride::ForceOn)
			d.padSplat = true;
		else
			d.padSplat = d.runHalfInputs || d.smallInputs;
		return d;
	}

	inline constexpr const char* HalfInputsSummaryTag(const HalfInputsDecision& d) noexcept
	{
		if (d.runHalfInputs)
			return "1";
		if (d.deniedNoPaddedSplat)
			return "no_padded_splat";
		return "0";
	}

	inline constexpr uint64_t kHudTimingIdleWindowMs = 2000ull;

	// Returns true only while the OptiScaler menu tab was drawn recently (used exclusively for HUD GPU profiler).
	// Never used to gate coopmat_layer_us, A/B benchmark profiler, or CSV/TSV timing logs.
	inline constexpr bool HudTimingWanted(uint64_t nowTickMs, uint64_t lastTabDrawnTickMs,
		uint64_t idleWindowMs = kHudTimingIdleWindowMs) noexcept
	{
		return lastTabDrawnTickMs != 0ull &&
			nowTickMs >= lastTabDrawnTickMs &&
			(nowTickMs - lastTabDrawnTickMs) < idleWindowMs;
	}

	// Thread-safe registry mapping ShaderPort-replaced splat DXIL SHA-256 -> original native SplatKind,
	// so CreateComputePipelineState hooks can identify replaced 4008B/4012B splat PSOs without including ShaderPort.h.
	inline std::mutex& ReplacedSplatRegistryMutex()
	{
		static std::mutex m;
		return m;
	}

	inline std::map<std::string, SplatKind, std::less<>>& ReplacedSplatRegistryMap()
	{
		static std::map<std::string, SplatKind, std::less<>> reg;
		return reg;
	}

	inline void RegisterReplacedSplatSha256(std::string_view sha256, SplatKind kind)
	{
		if (sha256.empty() || kind == SplatKind::None)
			return;
		std::scoped_lock lock(ReplacedSplatRegistryMutex());
		ReplacedSplatRegistryMap().insert_or_assign(std::string(sha256), kind);
	}

	inline SplatKind ReplacedSplatKindForSha256(std::string_view sha256)
	{
		if (sha256.empty())
			return SplatKind::None;
		std::scoped_lock lock(ReplacedSplatRegistryMutex());
		const auto& reg = ReplacedSplatRegistryMap();
		const auto it = reg.find(sha256);
		return (it != reg.end()) ? it->second : SplatKind::None;
	}
} // namespace xefg_splat_policy
