// Pure policy helpers for the D3D12 CUDA tensor-core route (v17r64):
// 1. XEFG_CUDA_LAYER_OFF per-layer disable mask parsing (matches xefg_wmma_mask token grammar).
// 2. Cross-session CUDA crash-latch keyed by (build, device_id, driver_version), with XEFG_CUDA_FORCE=1 override.
#pragma once

#include "../CrashLatchPolicy.h"
#include "../Wmma/WmmaLayerMaskPolicy.h"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace xefg_cuda_policy
{
	// Reuses the canonical 17-layer token grammar (program hex, L_kernel, 0..16 index, flow/pool/decoder/all).
	using LayerMaskParseResult = xefg_wmma_mask::ParseResult;

	inline LayerMaskParseResult ParseCudaLayerOffDetailed(std::string_view text)
	{
		return xefg_wmma_mask::ParseWmmaLayerOffDetailed(text);
	}

	inline uint32_t ParseCudaLayerOff(std::string_view text)
	{
		return xefg_wmma_mask::ParseWmmaLayerOff(text);
	}

	inline std::string FormatCudaLayerOffJson(uint32_t offMask, std::string_view source,
		const std::vector<std::string>& unknownTokens = {})
	{
		return xefg_wmma_mask::FormatWmmaLayerOffJson(offMask, source, unknownTokens);
	}

	// ---- Cross-session CUDA crash-latch (re-exported from CrashLatchPolicy.h) ----------------------------
	using xefg_crash_latch::kStableLaunchesThreshold;
	using xefg_crash_latch::CrashLatchKey;
	using xefg_crash_latch::CrashLatchRecord;
	using xefg_crash_latch::CrashLatchDecision;
	using xefg_crash_latch::TrimAscii;
	using xefg_crash_latch::IsForceOverrideEnvValue;
	using xefg_crash_latch::FormatDriverVersion;
	using xefg_crash_latch::FormatCrashLatchRecord;
	using xefg_crash_latch::ParseCrashLatchRecord;
	using xefg_crash_latch::EvaluateCrashLatch;
} // namespace xefg_cuda_policy
