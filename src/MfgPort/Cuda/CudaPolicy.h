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

	// ---- v17r105: HookCreateComputePipelineState diagnostic counters & JSON formatter --------------------
	inline constexpr uint32_t kPsoHookMaxOtherCallers = 3u;
	inline constexpr uint32_t kPsoHookMaxOriginProbes = 64u;

	struct PsoHookDiagnosticFields
	{
		uint64_t calls{0};
		uint64_t providerStrict{0};
		uint64_t providerLayered{0};
		uint64_t other{0};
		std::vector<std::string> otherCallers;
		uint64_t originProviderHits{0};
		int32_t maxOriginFrames{-1};
		uint64_t dp4aCoarse{0};
		uint64_t dp4aRefine{0};
		uint64_t dp4aUnet{0};
		uint64_t dot4Tagged{0};
		uint64_t streamCalls{0};
		uint64_t streamCompute{0};
		uint64_t streamProvider{0};
		uint64_t streamRefused{0};
	};

	inline std::string_view ExtractWhereModuleKey(std::string_view whereStr) noexcept
	{
		const size_t plus = whereStr.find('+');
		return plus == std::string_view::npos ? whereStr : whereStr.substr(0, plus);
	}

	inline bool AppendDistinctOtherCaller(std::vector<std::string>& callers, std::string_view whereStr,
		size_t maxCount = kPsoHookMaxOtherCallers)
	{
		if (callers.size() >= maxCount || whereStr.empty())
			return false;
		const std::string_view key = ExtractWhereModuleKey(whereStr);
		for (const auto& existing : callers)
		{
			if (ExtractWhereModuleKey(existing) == key)
				return false;
		}
		callers.emplace_back(whereStr);
		return true;
	}

	inline std::string SanitizeJsonStringValue(std::string_view text)
	{
		std::string out;
		out.reserve(text.size());
		for (const unsigned char ch : text)
		{
			if (ch >= 0x20u && ch < 0x7Fu && ch != '"' && ch != '\\')
				out.push_back(static_cast<char>(ch));
			else
				out.push_back('?');
		}
		return out;
	}

	inline std::string FormatPsoHookLogJson(const PsoHookDiagnosticFields& f)
	{
		std::string out;
		out.reserve(320u);
		out += "{\"calls\":";
		out += std::to_string(f.calls);
		out += ",\"provider_strict\":";
		out += std::to_string(f.providerStrict);
		out += ",\"provider_layered\":";
		out += std::to_string(f.providerLayered);
		out += ",\"other\":";
		out += std::to_string(f.other);
		out += ",\"other_callers\":[";
		for (size_t i = 0; i < f.otherCallers.size(); ++i)
		{
			if (i > 0)
				out += ',';
			out += '"';
			out += SanitizeJsonStringValue(f.otherCallers[i]);
			out += '"';
		}
		out += "],\"origin_provider_hits\":";
		out += std::to_string(f.originProviderHits);
		out += ",\"max_origin_frames\":";
		out += std::to_string(f.maxOriginFrames);
		out += ",\"dp4a_coarse\":";
		out += std::to_string(f.dp4aCoarse);
		out += ",\"dp4a_refine\":";
		out += std::to_string(f.dp4aRefine);
		out += ",\"dp4a_unet\":";
		out += std::to_string(f.dp4aUnet);
		out += ",\"dot4_tagged\":";
		out += std::to_string(f.dot4Tagged);
		out += ",\"stream_calls\":";
		out += std::to_string(f.streamCalls);
		out += ",\"stream_compute\":";
		out += std::to_string(f.streamCompute);
		out += ",\"stream_provider\":";
		out += std::to_string(f.streamProvider);
		out += ",\"stream_refused\":";
		out += std::to_string(f.streamRefused);
		out += '}';
		return out;
	}

	// v17r109: XEFG_PSO_STREAM_ROUTE toggle (default on; 0/false/off/no disables stream-to-compute routing).
	struct PsoStreamRouteParseResult
	{
		bool enabled = true;
		bool valid = true;
	};

	inline PsoStreamRouteParseResult ParsePsoStreamRouteEnabled(std::string_view raw)
	{
		while (!raw.empty() && (raw.front() == ' ' || raw.front() == '\t' || raw.front() == '\r' || raw.front() == '\n'))
			raw.remove_prefix(1u);
		while (!raw.empty() && (raw.back() == ' ' || raw.back() == '\t' || raw.back() == '\r' || raw.back() == '\n'))
			raw.remove_suffix(1u);

		if (raw.empty())
			return { true, true };

		std::string lower;
		lower.reserve(raw.size());
		for (const unsigned char ch : raw)
			lower.push_back((ch >= 'A' && ch <= 'Z') ? static_cast<char>(ch - 'A' + 'a') : static_cast<char>(ch));

		if (lower == "1" || lower == "true" || lower == "on" || lower == "yes")
			return { true, true };
		if (lower == "0" || lower == "false" || lower == "off" || lower == "no")
			return { false, true };
		return { true, false };
	}

	// v17r106: XEFG_RESIDENCY_PRIORITY policy (keep | normal | skip) and diagnostic formatter.
	enum class ResidencyPriorityMode : uint8_t
	{
		Keep = 0,
		Normal = 1,
		Skip = 2
	};

	inline constexpr uint32_t kResidencyPriorityNormal = 0x78000000u;
	inline constexpr uint32_t kResidencyPriorityHigh = 0xA0010000u;

	struct ResidencyPriorityParseResult
	{
		ResidencyPriorityMode mode = ResidencyPriorityMode::Keep;
		bool valid = true;
	};

	inline const char* ResidencyPriorityModeName(ResidencyPriorityMode mode) noexcept
	{
		switch (mode)
		{
		case ResidencyPriorityMode::Normal: return "normal";
		case ResidencyPriorityMode::Skip: return "skip";
		case ResidencyPriorityMode::Keep:
		default: return "keep";
		}
	}

	inline ResidencyPriorityParseResult ParseResidencyPriorityMode(std::string_view raw)
	{
		while (!raw.empty() && (raw.front() == ' ' || raw.front() == '\t' || raw.front() == '\r' || raw.front() == '\n'))
			raw.remove_prefix(1u);
		while (!raw.empty() && (raw.back() == ' ' || raw.back() == '\t' || raw.back() == '\r' || raw.back() == '\n'))
			raw.remove_suffix(1u);

		if (raw.empty())
			return { ResidencyPriorityMode::Keep, true };

		std::string lower;
		lower.reserve(raw.size());
		for (const unsigned char ch : raw)
			lower.push_back((ch >= 'A' && ch <= 'Z') ? static_cast<char>(ch - 'A' + 'a') : static_cast<char>(ch));

		if (lower == "keep")
			return { ResidencyPriorityMode::Keep, true };
		if (lower == "normal")
			return { ResidencyPriorityMode::Normal, true };
		if (lower == "skip")
			return { ResidencyPriorityMode::Skip, true };
		return { ResidencyPriorityMode::Keep, false };
	}

	struct ResidencyPriorityDiagnosticFields
	{
		ResidencyPriorityMode mode = ResidencyPriorityMode::Keep;
		uint64_t calls = 0u;
		uint64_t objects = 0u;
		uint64_t high = 0u;
		uint32_t maxRequested = 0u;
	};

	inline std::string FormatHexU32(uint32_t value)
	{
		static constexpr char kHex[] = "0123456789abcdef";
		if (value == 0u)
			return "0x0";
		std::string digits;
		while (value != 0u)
		{
			digits.push_back(kHex[value & 0xFu]);
			value >>= 4u;
		}
		std::string out = "0x";
		for (size_t i = digits.size(); i > 0u; --i)
			out.push_back(digits[i - 1u]);
		return out;
	}

	inline std::string FormatResidencyPriorityLogJson(const ResidencyPriorityDiagnosticFields& f)
	{
		std::string out;
		out.reserve(128u);
		out += "{\"mode\":\"";
		out += ResidencyPriorityModeName(f.mode);
		out += "\",\"calls\":";
		out += std::to_string(f.calls);
		out += ",\"objects\":";
		out += std::to_string(f.objects);
		out += ",\"high\":";
		out += std::to_string(f.high);
		out += ",\"max_requested\":\"";
		out += FormatHexU32(f.maxRequested);
		out += "\"}";
		return out;
	}
} // namespace xefg_cuda_policy
