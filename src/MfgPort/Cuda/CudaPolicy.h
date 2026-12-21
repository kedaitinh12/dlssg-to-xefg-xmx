// Pure policy helpers for the D3D12 CUDA tensor-core route (v17r64):
// 1. XEFG_CUDA_LAYER_OFF per-layer disable mask parsing (matches xefg_wmma_mask token grammar).
// 2. Cross-session CUDA crash-latch keyed by (build, device_id, driver_version), with XEFG_CUDA_FORCE=1 override.
#pragma once

#include "../CrashLatchPolicy.h"
#include "../Wmma/WmmaLayerMaskPolicy.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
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
		uint64_t outsideInit{0};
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
		if (f.outsideInit > 0u)
		{
			out += ",\"outside_init\":";
			out += std::to_string(f.outsideInit);
		}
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

	// v17r110 (X0): log-only mapping from AbPolicy compute pass name (cs_<bytes>_<hash> or kLayers program)
	// to the most recent ShaderPort key, 3-digit family, and source (supplied / replaced / miss) on the same thread.
	enum class ShaderPortKeySource : uint8_t
	{
		None = 0u,
		Supplied = 1u,
		Replaced = 2u,
		Miss = 3u,
	};

	inline constexpr const char* ShaderPortKeySourceName(ShaderPortKeySource source) noexcept
	{
		switch (source)
		{
		case ShaderPortKeySource::Supplied: return "supplied";
		case ShaderPortKeySource::Replaced: return "replaced";
		case ShaderPortKeySource::Miss:     return "miss";
		case ShaderPortKeySource::None:
		default:                            return "none";
		}
	}

	struct ShaderPortBytecodeKey
	{
		std::string key;
		ShaderPortKeySource source = ShaderPortKeySource::None;
		uint32_t bytes = 0u;

		bool HasValue() const noexcept
		{
			return !key.empty() && source != ShaderPortKeySource::None;
		}
	};

	// v17r116b: cross-thread FNV-1a 64-bit bytecode -> ShaderPort key map (replaces thread_local handoff).
	class ShaderPortKeyMap
	{
	public:
		static constexpr size_t kMaxEntries = 512u;

		void Record(uint64_t fnv64, std::string_view key, ShaderPortKeySource source, uint32_t bytes)
		{
			std::lock_guard<std::mutex> lock(mutex_);
			if (entries_.find(fnv64) == entries_.end() && entries_.size() >= kMaxEntries)
				entries_.clear();
			ShaderPortBytecodeKey val{};
			val.key.assign(key.data(), key.size());
			val.source = source;
			val.bytes = bytes;
			entries_[fnv64] = std::move(val);
		}

		bool Lookup(uint64_t fnv64, ShaderPortBytecodeKey& out) const
		{
			std::lock_guard<std::mutex> lock(mutex_);
			const auto it = entries_.find(fnv64);
			if (it == entries_.end())
			{
				out = {};
				return false;
			}
			out = it->second;
			return true;
		}

		size_t Size() const
		{
			std::lock_guard<std::mutex> lock(mutex_);
			return entries_.size();
		}

		void Clear()
		{
			std::lock_guard<std::mutex> lock(mutex_);
			entries_.clear();
		}

	private:
		mutable std::mutex mutex_{};
		std::unordered_map<uint64_t, ShaderPortBytecodeKey> entries_{};
	};

	inline ShaderPortKeyMap& GlobalShaderPortKeyMap() noexcept
	{
		// Leaked intentionally to avoid static destruction order issues during DLL unload.
		static auto& map = *new ShaderPortKeyMap();
		return map;
	}

	// Byte-identical FNV-1a 64-bit hash to FallbackFlowScale::Fnv1a64 and AbPolicy::PassNameTable::Intern.
	inline uint64_t ComputeShaderFnv1a64(const void* data, size_t size) noexcept
	{
		uint64_t hash = 0xCBF29CE484222325ull;
		if (!data || size == 0u)
			return hash;
		const auto* bytes = static_cast<const uint8_t*>(data);
		for (size_t i = 0u; i < size; ++i)
			hash = (hash ^ bytes[i]) * 0x100000001B3ull;
		return hash;
	}

	inline std::string FormatComputePassName(uint64_t hash64, uint32_t byteSize, const char* preferredName = nullptr)
	{
		if (preferredName && preferredName[0] != '\0')
			return std::string(preferredName);
		const uint32_t h32 = static_cast<uint32_t>((hash64 >> 32) ^ (hash64 & 0xFFFFFFFFull));
		char buf[32]{};
		std::snprintf(buf, sizeof(buf), "cs_%u_%08x", byteSize, h32);
		return std::string(buf);
	}

	inline int32_t ParseShaderPortKeyFamily(std::string_view key) noexcept
	{
		if (key.size() < 3u)
			return -1;
		for (size_t i = 0u; i < 3u; ++i)
		{
			if (key[i] < '0' || key[i] > '9')
				return -1;
		}
		return static_cast<int32_t>((key[0] - '0') * 100 + (key[1] - '0') * 10 + (key[2] - '0'));
	}

	struct PsoRoleLogFields
	{
		std::string pass;
		std::string key;
		int32_t family = -1;
		ShaderPortKeySource source = ShaderPortKeySource::None;
		bool matched = false;
		uint32_t bytes = 0u;
		std::string layer;
		std::string layerFamily;
	};

	inline std::string FormatPsoRoleLogJson(const PsoRoleLogFields& f)
	{
		std::string out;
		out.reserve(176u);
		out += "{\"pass\":\"";
		out += f.pass;
		out += "\",\"key\":\"";
		out += f.key;
		out += "\",\"family\":";
		out += std::to_string(f.family);
		out += ",\"source\":\"";
		out += ShaderPortKeySourceName(f.source);
		out += "\",\"match\":\"";
		out += (f.matched ? "fnv" : "none");
		out += "\",\"bytes\":";
		out += std::to_string(f.bytes);
		if (!f.layer.empty())
		{
			out += ",\"layer\":\"";
			out += f.layer;
			out += "\"";
			if (!f.layerFamily.empty())
			{
				out += ",\"layer_family\":\"";
				out += f.layerFamily;
				out += "\"";
			}
		}
		out += "}";
		return out;
	}

	// v17r116b: XEFG_DUMP_PSO_BYTES comma-separated byte-size filter (up to 8 sizes, max 16 dumped files).
	inline constexpr size_t kMaxDumpPsoByteSizes = 8u;
	inline constexpr size_t kMaxDumpPsoFiles = 16u;

	struct DumpPsoBytesConfig
	{
		std::array<uint32_t, kMaxDumpPsoByteSizes> sizes{};
		size_t count = 0u;

		bool Contains(size_t bytes) const noexcept
		{
			if (bytes == 0u || bytes > 0xFFFFFFFFu)
				return false;
			const uint32_t target = static_cast<uint32_t>(bytes);
			for (size_t i = 0u; i < count; ++i)
			{
				if (sizes[i] == target)
					return true;
			}
			return false;
		}
	};

	inline DumpPsoBytesConfig ParseDumpPsoBytesEnv(std::string_view raw) noexcept
	{
		DumpPsoBytesConfig cfg{};
		size_t pos = 0u;
		while (pos < raw.size() && cfg.count < kMaxDumpPsoByteSizes)
		{
			size_t comma = raw.find(',', pos);
			if (comma == std::string_view::npos)
				comma = raw.size();
			std::string_view tok = raw.substr(pos, comma - pos);
			pos = (comma < raw.size()) ? (comma + 1u) : raw.size();

			size_t b = 0u;
			while (b < tok.size() && (tok[b] == ' ' || tok[b] == '\t' || tok[b] == '\r' || tok[b] == '\n'))
				++b;
			size_t e = tok.size();
			while (e > b && (tok[e - 1u] == ' ' || tok[e - 1u] == '\t' || tok[e - 1u] == '\r' || tok[e - 1u] == '\n'))
				--e;
			tok = tok.substr(b, e - b);
			if (tok.empty())
				continue;

			uint64_t val = 0u;
			bool valid = true;
			for (char c : tok)
			{
				if (c < '0' || c > '9')
				{
					valid = false;
					break;
				}
				val = val * 10u + static_cast<uint64_t>(c - '0');
				if (val > 0xFFFFFFFFull)
				{
					valid = false;
					break;
				}
			}
			if (!valid || val == 0u)
				continue;

			const uint32_t sz = static_cast<uint32_t>(val);
			if (!cfg.Contains(sz))
				cfg.sizes[cfg.count++] = sz;
		}
		return cfg;
	}

	inline std::string FormatPsoFnv16(uint64_t fnv64)
	{
		char buf[20]{};
		std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(fnv64));
		return std::string(buf);
	}

	inline std::string FormatPsoDumpFilename(uint32_t byteSize, uint64_t fnv64)
	{
		return "xefg_pso_" + std::to_string(byteSize) + "_" + FormatPsoFnv16(fnv64) + ".dxil";
	}

	inline std::string FormatPsoDumpLogJson(uint32_t byteSize, uint64_t fnv64, std::string_view file)
	{
		std::string out;
		out.reserve(96u);
		out += "{\"bytes\":";
		out += std::to_string(byteSize);
		out += ",\"fnv\":\"";
		out += FormatPsoFnv16(fnv64);
		out += "\",\"file\":\"";
		out += file;
		out += "\"}";
		return out;
	}

	// ---- P1 (cde463f): 32-frame provider caller classification for PSO & RootSignature hooks ------------
	enum class ProviderCallerKind : uint8_t
	{
		Other = 0,
		ProviderStrict = 1,
		ProviderLayered = 2,
	};

	inline constexpr size_t kProviderStackWalkDepth = 32u;

	inline constexpr bool AddressInRange(uintptr_t addr, uintptr_t begin, uintptr_t end) noexcept
	{
		return begin != 0u && addr >= begin && addr < end;
	}

	inline ProviderCallerKind ClassifyProviderStack(
		uintptr_t caller,
		const uintptr_t* frames,
		size_t frameCount,
		uintptr_t providerBegin,
		uintptr_t providerEnd,
		uintptr_t wrapperBegin,
		uintptr_t wrapperEnd,
		bool calledFromFallback = false) noexcept
	{
		if (AddressInRange(caller, providerBegin, providerEnd))
			return ProviderCallerKind::ProviderStrict;
		const size_t n = (frames != nullptr)
			? ((frameCount < kProviderStackWalkDepth) ? frameCount : kProviderStackWalkDepth)
			: 0u;
		if (AddressInRange(caller, wrapperBegin, wrapperEnd))
		{
			size_t i = 0u;
			while (i < n && !AddressInRange(frames[i], wrapperBegin, wrapperEnd))
				++i;
			while (i < n && AddressInRange(frames[i], wrapperBegin, wrapperEnd))
				++i;
			if (i < n && AddressInRange(frames[i], providerBegin, providerEnd))
				return ProviderCallerKind::ProviderStrict;
		}
		for (size_t i = 0u; i < n; ++i)
		{
			if (AddressInRange(frames[i], providerBegin, providerEnd))
				return ProviderCallerKind::ProviderLayered;
		}
		if (calledFromFallback)
			return ProviderCallerKind::ProviderLayered;
		return ProviderCallerKind::Other;
	}

	// ---- P2 (7b98268): process-wide XeFG Init window gating for PSO recognition -------------------------
	inline constexpr uint32_t kPsoOutsideInitMaxLogs = 4u;

	inline constexpr bool ShouldRecognizePsoInInitWindow(uint32_t activeInitDepth) noexcept
	{
		return activeInitDepth > 0u;
	}

	inline constexpr uint32_t NextInitDepthOnEnter(uint32_t currentDepth) noexcept
	{
		return (currentDepth < 0xFFFFFFFFu) ? (currentDepth + 1u) : currentDepth;
	}

	inline constexpr uint32_t NextInitDepthOnExit(uint32_t currentDepth) noexcept
	{
		return (currentDepth > 0u) ? (currentDepth - 1u) : 0u;
	}

	inline constexpr bool ShouldOpenHostInitWindow(bool hostAttached, bool eatBindOk) noexcept
	{
		return hostAttached && eatBindOk;
	}

	inline std::string FormatPsoOutsideInitLogFields(
		std::string_view api,
		uint64_t bytes,
		bool layerSized,
		bool secondXeFgModule,
		std::string_view caller)
	{
		std::string out;
		out.reserve(160u);
		out += "\"reason\":\"outside_init\",\"api\":\"";
		out += SanitizeJsonStringValue(api);
		out += "\",\"bytes\":";
		out += std::to_string(bytes);
		out += ",\"layer_sized\":";
		out += layerSized ? "true" : "false";
		out += ",\"second_xefg_module\":";
		out += secondXeFgModule ? "true" : "false";
		out += ",\"caller\":\"";
		out += SanitizeJsonStringValue(caller);
		out += '"';
		return out;
	}

} // namespace xefg_cuda_policy
