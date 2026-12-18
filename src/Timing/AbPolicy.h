#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Pure cross-platform in-game A/B configuration parser, ABBA pair-boundary state machine,
// 16-real-frame timestamp ring indexing + WriteBufferImmediate stamp verification, and
// CSV output formatters (v17r56a). Zero Win32/D3D12 dependencies so Linux CI exercises it directly.

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace xefg_ab
{

// ---- Ring timestamp geometry (16 real frames x up to 5 executes/frame (6x) x 128 passes/execute) ----
// 16 * 5 * (2 + 2 * 128) = 20,640 timestamp queries (~165 KB readback buffer).
enum class StageSpan : uint8_t
{
	OutputRealCopy = 0,
	Capture = 1,
	Hud = 2,
	GeneratedCopy = 3,
	Count = 4,
};

inline constexpr uint32_t kRingRealFrames = 16u;
inline constexpr uint32_t kMaxExecsPerRealFrame = 5u;
inline constexpr uint32_t kMaxPassesPerExec = 128u;
inline constexpr uint32_t kStageSpansPerExec = static_cast<uint32_t>(StageSpan::Count);
inline constexpr uint32_t kQueriesPerExec = 2u + 2u * kMaxPassesPerExec + 2u * kStageSpansPerExec; // [0,1]=exec, [2..2+2p-1]=passes, [tail]=stages
inline constexpr uint32_t kQueriesPerRealFrame = kMaxExecsPerRealFrame * kQueriesPerExec;
inline constexpr uint32_t kTotalRingQueries = kRingRealFrames * kQueriesPerRealFrame;
inline constexpr uint32_t kTotalRingStamps = kRingRealFrames * kMaxExecsPerRealFrame;

inline constexpr uint32_t SlotIndex(uint64_t realFrameId, uint32_t execIdx, int32_t passIdx, bool isEnd,
                                    uint32_t maxPasses = kMaxPassesPerExec) noexcept
{
	const uint32_t ringSlot = static_cast<uint32_t>(realFrameId % kRingRealFrames);
	const uint32_t queriesPerExec = 2u + 2u * maxPasses + 2u * kStageSpansPerExec;
	const uint32_t queriesPerFrame = kMaxExecsPerRealFrame * queriesPerExec;
	const uint32_t base = ringSlot * queriesPerFrame + execIdx * queriesPerExec;
	if (passIdx < 0)
		return base + (isEnd ? 1u : 0u);
	return base + 2u + static_cast<uint32_t>(passIdx) * 2u + (isEnd ? 1u : 0u);
}

inline constexpr uint32_t StageSlotIndex(uint64_t realFrameId, uint32_t execIdx, StageSpan stage, bool isEnd,
                                         uint32_t maxPasses = kMaxPassesPerExec) noexcept
{
	const uint32_t ringSlot = static_cast<uint32_t>(realFrameId % kRingRealFrames);
	const uint32_t queriesPerExec = 2u + 2u * maxPasses + 2u * kStageSpansPerExec;
	const uint32_t queriesPerFrame = kMaxExecsPerRealFrame * queriesPerExec;
	const uint32_t base = ringSlot * queriesPerFrame + execIdx * queriesPerExec + 2u + 2u * maxPasses;
	return base + static_cast<uint32_t>(stage) * 2u + (isEnd ? 1u : 0u);
}

inline constexpr uint32_t StampIndex(uint64_t realFrameId, uint32_t execIdx) noexcept
{
	const uint32_t ringSlot = static_cast<uint32_t>(realFrameId % kRingRealFrames);
	return ringSlot * kMaxExecsPerRealFrame + execIdx;
}

enum class StampCheckResult : uint8_t
{
	Empty = 0, // Slot was never written
	Ready = 1, // GPU completed and wrote the matching frame stamp (or ring distance elapsed in fallback)
	Stale = 2, // GPU has not yet written the expected stamp -> drop sample and increment stale counter
};

// Validates whether a ring readback slot is safe to consume:
// - With ID3D12GraphicsCommandList2::WriteBufferImmediate: checks exact 32-bit low stamp match against expectedRealFrameId.
// - Fallback (no CommandList2): requires currentRealFrameId >= expectedRealFrameId + kRingRealFrames.
inline constexpr StampCheckResult VerifyRingSlotStamp(
	uint32_t observedStamp,
	uint64_t expectedRealFrameId,
	bool hasWriteBufferImmediate,
	uint64_t currentRealFrameId) noexcept
{
	if (expectedRealFrameId == 0u)
		return StampCheckResult::Empty;
	if (hasWriteBufferImmediate)
	{
		const uint32_t expectedLow = static_cast<uint32_t>(expectedRealFrameId & 0xFFFFFFFFull);
		return (observedStamp == expectedLow) ? StampCheckResult::Ready : StampCheckResult::Stale;
	}
	return (currentRealFrameId >= expectedRealFrameId + kRingRealFrames)
		? StampCheckResult::Ready
		: StampCheckResult::Stale;
}

// ---- A/B configuration & route enum ----
enum class AbRoute : uint8_t
{
	Stock = 0,  // Stock XeFG D3D12 DXIL (no WMMA/dot4 override)
	Dot4 = 1,   // D3D12 DP4a / dot4 override
	Native = 2, // D3D12 native WMMA (amd_driver_ext)
	Bridge = 3, // D3D12->Vulkan bridge (restart-only, cannot hot-swap)
	Hybrid = 4, // Per-layer RDNA 2 hybrid (stock / w32 / w64 via bitmasks)
	Cuda = 5,   // NVIDIA D3D12 CUDA tensor-core route (NvAPI LaunchCubinShader)
};

inline constexpr const char* AbRouteName(AbRoute r) noexcept
{
	switch (r)
	{
	case AbRoute::Stock:  return "stock";
	case AbRoute::Dot4:   return "dot4";
	case AbRoute::Native: return "native";
	case AbRoute::Bridge: return "bridge";
	case AbRoute::Hybrid: return "hybrid";
	case AbRoute::Cuda:   return "cuda";
	default: return "unknown";
	}
}

// v17r58k: Per-layer variant selection for RDNA 2 hybrid route (and A/B route=hybrid).
enum class HybridLayerVariant : uint8_t
{
	Stock = 0,
	W32   = 1,
	W64   = 2,
};

// Exact 17 program names matching xefg_cuda::kLayers (1-based index 1..17, bit = 1u << (idx - 1)).
inline constexpr std::array<std::string_view, 17> kHybridLayerPrograms = {
	"aa016078", "198d6bf8", "dcd8becf", "efbe3788", "50f0c205", "a3c3caa1",
	"9481d452", "06e97933", "3ed03daf", "748b0baf", "cb391582", "fc1b8a04",
	"3459485",  "3452733",  "55e5d6b9", "34517926", "3453044",
};

inline constexpr uint32_t FindHybridLayerIndex(std::string_view program) noexcept
{
	for (size_t i = 0; i < kHybridLayerPrograms.size(); ++i)
	{
		if (kHybridLayerPrograms[i] == program)
			return static_cast<uint32_t>(i + 1u);
	}
	return 0u;
}

// Pure per-layer variant resolver for HookDispatch (v17r58k).
inline constexpr HybridLayerVariant ResolveLayerVariant(
	AbRoute route,
	uint32_t layerIdx,
	uint32_t w32Mask,
	uint32_t w64Mask,
	bool hasW32Pso,
	bool hasW64Pso) noexcept
{
	if (route == AbRoute::Stock)
		return HybridLayerVariant::Stock;
	if (route == AbRoute::Dot4)
		return hasW32Pso ? HybridLayerVariant::W32 : HybridLayerVariant::Stock;
	if (route == AbRoute::Hybrid)
	{
		if (layerIdx < 1u || layerIdx > kHybridLayerPrograms.size())
			return HybridLayerVariant::Stock;
		const uint32_t bit = 1u << (layerIdx - 1u);
		if ((w64Mask & bit) != 0u && hasW64Pso)
			return HybridLayerVariant::W64;
		if ((w32Mask & bit) != 0u && hasW32Pso)
			return HybridLayerVariant::W32;
		return HybridLayerVariant::Stock;
	}
	return HybridLayerVariant::Stock;
}

struct AbSet
{
	std::string name;
	AbRoute route{ AbRoute::Native };
	bool chain{ false };
	// Requires matching flow PSOs. The measured Model 16 graph reuses flow across
	// a batch and did not expose the Dp4aModel retiming shader set.
	bool flowTime{ false };
	bool restartOnly{ false };
	uint32_t w32Mask{ 0u };
	uint32_t w64Mask{ 0u };
};

struct AbConfig
{
	uint32_t frames{ 120u };
	uint32_t warmup{ 24u };
	uint32_t delay{ 60u };
	bool passes{ false };
	std::vector<AbSet> hotSets;
	std::vector<std::string> skippedRestartOnly;
	std::vector<std::string> warnings;
	uint32_t parseErrors{ 0u };
	bool valid{ false };
};

inline std::string TrimAscii(std::string_view sv)
{
	size_t b = 0;
	while (b < sv.size() && (sv[b] == ' ' || sv[b] == '\t' || sv[b] == '\r' || sv[b] == '\n'))
		++b;
	size_t e = sv.size();
	while (e > b && (sv[e - 1] == ' ' || sv[e - 1] == '\t' || sv[e - 1] == '\r' || sv[e - 1] == '\n'))
		--e;
	return std::string(sv.substr(b, e - b));
}

inline bool ParseBool01(std::string_view v, bool& out) noexcept
{
	if (v == "1" || v == "true" || v == "on") { out = true; return true; }
	if (v == "0" || v == "false" || v == "off") { out = false; return true; }
	return false;
}

inline bool ParseU32Strict(std::string_view v, uint32_t& out) noexcept
{
	if (v.empty()) return false;
	uint64_t acc = 0;
	for (char c : v)
	{
		if (c < '0' || c > '9') return false;
		acc = acc * 10u + static_cast<uint64_t>(c - '0');
		if (acc > 0xFFFFFFFFull) return false;
	}
	out = static_cast<uint32_t>(acc);
	return true;
}

// Parses "prog1:w32,prog2:w64,..." into 32-bit layer masks (bit = 1u << (layerIdx - 1)).
// Rejects empty list, unknown layer names, or variants other than w32/w64.
inline bool ParseHybridLayerList(std::string_view text, uint32_t& w32Mask, uint32_t& w64Mask, std::string& errorOut)
{
	w32Mask = 0u;
	w64Mask = 0u;
	errorOut.clear();
	const std::string trimmed = TrimAscii(text);
	if (trimmed.empty())
	{
		errorOut = "empty hybrid layer list";
		return false;
	}
	size_t pos = 0;
	while (pos <= trimmed.size())
	{
		const size_t comma = trimmed.find(',', pos);
		const std::string tok = TrimAscii(comma == std::string::npos
			? std::string_view(trimmed).substr(pos)
			: std::string_view(trimmed).substr(pos, comma - pos));
		if (tok.empty())
		{
			errorOut = "empty entry in hybrid layer list";
			return false;
		}
		const size_t colon = tok.find(':');
		if (colon == std::string::npos || colon == 0u || colon + 1u >= tok.size() || tok.find(':', colon + 1u) != std::string::npos)
		{
			errorOut = "malformed hybrid layer entry '" + tok + "' (expected <program>:<w32|w64>)";
			return false;
		}
		const std::string prog = TrimAscii(std::string_view(tok).substr(0, colon));
		const std::string var = TrimAscii(std::string_view(tok).substr(colon + 1u));
		const uint32_t layerIdx = FindHybridLayerIndex(prog);
		if (layerIdx == 0u)
		{
			errorOut = "unknown layer '" + prog + "' in hybrid layer list";
			return false;
		}
		const uint32_t bit = 1u << (layerIdx - 1u);
		if (var == "w32")
		{
			w32Mask |= bit;
			w64Mask &= ~bit;
		}
		else if (var == "w64")
		{
			w64Mask |= bit;
			w32Mask &= ~bit;
		}
		else
		{
			errorOut = "invalid variant '" + var + "' for layer '" + prog + "' (expected w32 or w64)";
			return false;
		}
		if (comma == std::string::npos)
			break;
		pos = comma + 1u;
	}
	if (w32Mask == 0u && w64Mask == 0u)
	{
		errorOut = "empty hybrid layer list";
		return false;
	}
	return true;
}

inline AbConfig ParseAbConfig(std::string_view text)
{
	AbConfig cfg{};
	std::istringstream iss{ std::string(text) };
	std::string rawLine;
	uint32_t lineNo = 0;

	while (std::getline(iss, rawLine))
	{
		++lineNo;
		// Strip '#' comment
		const size_t hashPos = rawLine.find('#');
		const std::string line = TrimAscii(hashPos == std::string::npos ? std::string_view(rawLine) : std::string_view(rawLine).substr(0, hashPos));
		if (line.empty())
			continue;

		const size_t colon = line.find(':');
		if (colon == std::string::npos)
		{
			// Directive line: space-separated key=value tokens
			std::istringstream tokens(line);
			std::string tok;
			while (tokens >> tok)
			{
				const size_t eq = tok.find('=');
				if (eq == std::string::npos || eq == 0 || eq + 1 >= tok.size())
				{
					++cfg.parseErrors;
					cfg.warnings.push_back("line " + std::to_string(lineNo) + ": malformed directive '" + tok + "'");
					continue;
				}
				const std::string k = tok.substr(0, eq);
				const std::string v = tok.substr(eq + 1);
				uint32_t u = 0;
				bool b = false;
				if (k == "frames" && ParseU32Strict(v, u) && u > 0u) cfg.frames = u;
				else if (k == "warmup" && ParseU32Strict(v, u)) cfg.warmup = u;
				else if (k == "delay" && ParseU32Strict(v, u)) cfg.delay = u;
				else if (k == "passes" && ParseBool01(v, b)) cfg.passes = b;
				else
				{
					++cfg.parseErrors;
					cfg.warnings.push_back("line " + std::to_string(lineNo) + ": unknown or invalid directive '" + tok + "'");
				}
			}
			continue;
		}

		// Set line: "name: key=val,key=val"
		const std::string setName = TrimAscii(std::string_view(line).substr(0, colon));
		const std::string rest = TrimAscii(std::string_view(line).substr(colon + 1));
		if (setName.empty() || rest.empty())
		{
			++cfg.parseErrors;
			cfg.warnings.push_back("line " + std::to_string(lineNo) + ": empty set name or body");
			continue;
		}

		AbSet s{};
		s.name = setName;
		bool setBad = false;
		bool hasLayers = false;
		bool inLayers = false;
		std::string layersSpec;
		size_t pos = 0;
		while (pos <= rest.size())
		{
			const size_t comma = rest.find(',', pos);
			const std::string kv = TrimAscii(comma == std::string::npos
				? std::string_view(rest).substr(pos)
				: std::string_view(rest).substr(pos, comma - pos));
			if (!kv.empty())
			{
				const size_t eq = kv.find('=');
				if (inLayers && eq == std::string::npos)
				{
					if (!layersSpec.empty())
						layersSpec.push_back(',');
					layersSpec += kv;
				}
				else if (eq == std::string::npos || eq == 0)
				{
					inLayers = false;
					setBad = true;
					++cfg.parseErrors;
					cfg.warnings.push_back("line " + std::to_string(lineNo) + ": malformed token '" + kv + "'");
				}
				else
				{
					const std::string k = TrimAscii(std::string_view(kv).substr(0, eq));
					const std::string v = TrimAscii(std::string_view(kv).substr(eq + 1));
					inLayers = false;
					if (k == "layers")
					{
						hasLayers = true;
						inLayers = true;
						layersSpec = v;
					}
					else if (v.empty())
					{
						setBad = true;
						++cfg.parseErrors;
						cfg.warnings.push_back("line " + std::to_string(lineNo) + ": malformed token '" + kv + "'");
					}
					else
					{
						bool b = false;
						if (k == "route")
						{
							if (v == "stock") s.route = AbRoute::Stock;
							else if (v == "dot4") s.route = AbRoute::Dot4;
							else if (v == "native") s.route = AbRoute::Native;
							else if (v == "bridge") { s.route = AbRoute::Bridge; s.restartOnly = true; }
							else if (v == "hybrid") s.route = AbRoute::Hybrid;
							else if (v == "cuda") s.route = AbRoute::Cuda;
							else
							{
								setBad = true;
								++cfg.parseErrors;
								cfg.warnings.push_back("line " + std::to_string(lineNo) + ": unknown route '" + v + "'");
							}
						}
						else if (k == "chain" && ParseBool01(v, b)) s.chain = b;
						else if (k == "flowtime" && ParseBool01(v, b)) s.flowTime = b;
						else
						{
							setBad = true;
							++cfg.parseErrors;
							cfg.warnings.push_back("line " + std::to_string(lineNo) + ": unknown or invalid key '" + kv + "'");
						}
					}
				}
			}
			if (comma == std::string::npos) break;
			pos = comma + 1;
		}

		if (!setBad && s.route == AbRoute::Hybrid)
		{
			if (!hasLayers)
			{
				setBad = true;
				++cfg.parseErrors;
				cfg.warnings.push_back("line " + std::to_string(lineNo) + ": set '" + s.name + "' uses route=hybrid without layers=...");
			}
			else
			{
				std::string err;
				if (!ParseHybridLayerList(layersSpec, s.w32Mask, s.w64Mask, err))
				{
					setBad = true;
					++cfg.parseErrors;
					cfg.warnings.push_back("line " + std::to_string(lineNo) + ": set '" + s.name + "' invalid layers: " + err);
				}
			}
		}
		else if (!setBad && hasLayers)
		{
			setBad = true;
			++cfg.parseErrors;
			cfg.warnings.push_back("line " + std::to_string(lineNo) + ": set '" + s.name + "' specifies layers=... without route=hybrid");
		}

		if (!setBad && s.chain && (s.route == AbRoute::Dot4 || s.route == AbRoute::Stock || s.route == AbRoute::Hybrid || s.route == AbRoute::Cuda))
		{
			setBad = true;
			++cfg.parseErrors;
			cfg.warnings.push_back("line " + std::to_string(lineNo) + ": set '" + s.name + "' has chain=1 with route=" + AbRouteName(s.route) + " (requires route=native)");
		}
		if (setBad)
			continue;
		if (s.restartOnly)
		{
			cfg.skippedRestartOnly.push_back(s.name);
			cfg.warnings.push_back("set '" + s.name + "' uses route=bridge (restart-only); skipped from hot A/B");
			continue;
		}
		cfg.hotSets.push_back(std::move(s));
	}

	cfg.valid = (cfg.hotSets.size() >= 2u && cfg.frames >= 1u);
	return cfg;
}

// Builds mirrored ABBA schedule for a round: [0, 1, ..., M-1, M-1, ..., 1, 0].
inline std::vector<uint32_t> BuildAbbaOrder(size_t setCount)
{
	std::vector<uint32_t> order;
	if (setCount == 0u) return order;
	order.reserve(setCount * 2u);
	for (size_t i = 0; i < setCount; ++i)
		order.push_back(static_cast<uint32_t>(i));
	for (size_t i = setCount; i > 0; --i)
		order.push_back(static_cast<uint32_t>(i - 1u));
	return order;
}

struct AbState
{
	uint32_t delayRemaining{ 0u };
	uint32_t warmupRemaining{ 0u };
	uint32_t measuredInSlot{ 0u };
	uint32_t notReadyInSlot{ 0u };
	uint32_t schedulePos{ 0u };
	uint32_t roundIndex{ 0u };
	uint32_t activeSetIndex{ 0u };
	bool counting{ false };
	bool flushCsv{ false };
	std::vector<uint32_t> schedule;

	void Init(const AbConfig& cfg)
	{
		delayRemaining = cfg.delay;
		warmupRemaining = cfg.warmup;
		measuredInSlot = 0u;
		notReadyInSlot = 0u;
		schedulePos = 0u;
		roundIndex = 0u;
		schedule = BuildAbbaOrder(cfg.hotSets.size());
		activeSetIndex = schedule.empty() ? 0u : schedule[0];
		counting = false;
		flushCsv = false;
	}

	// Resets A/B schedule to a fresh round and drops in-progress counts when the XeFG context is recreated
	// (resolution change or MFG frame-count change) so CSV never mixes mismatched configurations.
	void OnContextReset(const AbConfig& cfg)
	{
		Init(cfg);
	}
};

struct AbStepResult
{
	uint32_t activeSetIndex{ 0u };
	bool counting{ false };
	bool flushCsv{ false };
	bool setNotReady{ false };
};

// Advances the A/B state machine strictly on pair boundaries (isPairStart == true, i.e. frame 1 of a pair).
// Frames 2..N of the same pair keep the exact latched activeSetIndex and counting decision.
inline AbStepResult NextState(AbState& st, const AbConfig& cfg, bool isPairStart, bool activeSetReady = true) noexcept
{
	AbStepResult res{};
	if (!cfg.valid || st.schedule.empty())
		return res;

	if (!isPairStart)
	{
		res.activeSetIndex = st.activeSetIndex;
		res.counting = st.counting;
		res.flushCsv = false;
		return res;
	}

	st.flushCsv = false;
	st.activeSetIndex = st.schedule[st.schedulePos];

	if (st.delayRemaining > 0u)
	{
		--st.delayRemaining;
		st.counting = false;
		res.activeSetIndex = st.activeSetIndex;
		res.counting = false;
		return res;
	}

	if (st.warmupRemaining > 0u)
	{
		--st.warmupRemaining;
		st.counting = false;
		res.activeSetIndex = st.activeSetIndex;
		res.counting = false;
		return res;
	}

	auto advanceSlot = [&]() {
		st.measuredInSlot = 0u;
		st.notReadyInSlot = 0u;
		st.warmupRemaining = cfg.warmup;
		++st.schedulePos;
		if (st.schedulePos >= st.schedule.size())
		{
			st.schedulePos = 0u;
			++st.roundIndex;
			st.flushCsv = true;
		}
	};

	if (!activeSetReady)
	{
		st.counting = false;
		res.activeSetIndex = st.activeSetIndex;
		res.counting = false;
		res.setNotReady = true;
		++st.notReadyInSlot;
		if (st.notReadyInSlot >= cfg.frames)
			advanceSlot();
		res.flushCsv = st.flushCsv;
		return res;
	}

	st.counting = true;
	res.activeSetIndex = st.activeSetIndex;
	res.counting = true;
	++st.measuredInSlot;
	if (st.measuredInSlot >= cfg.frames)
		advanceSlot();
	res.flushCsv = st.flushCsv;
	return res;
}

// ---- Static PSO pass-name intern table (v17r57c) ----
// Written only at CreateComputePipelineState (under caller mutex); read lock-free on render thread
// as stable const char* pointers so HarvestSlot remains strictly zero-allocation.
struct PassNameTable
{
	static constexpr uint32_t kCapacity = 256u;
	static constexpr uint32_t kNameBytes = 32u;
	static constexpr uint16_t kInvalidIndex = 0xFFFFu;

	std::array<uint64_t, kCapacity> hashes{};
	std::array<uint32_t, kCapacity> sizes{};
	std::array<std::array<char, kNameBytes>, kCapacity> names{};
	std::atomic<uint32_t> count{ 0u };

	void Reset() noexcept
	{
		count.store(0u, std::memory_order_release);
		hashes.fill(0u);
		sizes.fill(0u);
	}

	// Caller must serialize concurrent Intern calls with a mutex.
	// Returns a stable index in [0, kCapacity), or kInvalidIndex when full.
	uint16_t Intern(uint64_t hash64, uint32_t byteSize, const char* preferredName = nullptr) noexcept
	{
		const uint32_t cur = count.load(std::memory_order_relaxed);
		for (uint32_t i = 0u; i < cur; ++i)
		{
			if (hashes[i] == hash64 && sizes[i] == byteSize)
				return static_cast<uint16_t>(i);
		}
		if (cur >= kCapacity)
			return kInvalidIndex;
		hashes[cur] = hash64;
		sizes[cur] = byteSize;
		auto& dst = names[cur];
		dst.fill('\0');
		if (preferredName && preferredName[0] != '\0')
		{
			std::snprintf(dst.data(), dst.size(), "%s", preferredName);
		}
		else
		{
			const uint32_t h32 = static_cast<uint32_t>((hash64 >> 32) ^ (hash64 & 0xFFFFFFFFull));
			std::snprintf(dst.data(), dst.size(), "cs_%u_%08x", byteSize, h32);
		}
		count.store(cur + 1u, std::memory_order_release);
		return static_cast<uint16_t>(cur);
	}

	// Lock-free on render thread: names[idx] is immutable once count > idx.
	const char* NameAt(uint16_t idx) const noexcept
	{
		if (idx >= kCapacity || idx >= count.load(std::memory_order_acquire))
			return nullptr;
		return names[idx].data();
	}
};

// ---- Statistics & CSV formatters ----
struct AbSetStats
{
	std::string name;
	std::vector<double> realFrameMs;
	std::vector<double> genFrameMs;
	bool unavailable{ false };
	bool notReady{ false };
	uint64_t passOverflow{ 0u };
};

struct AbPassStats
{
	std::string setName;
	uint32_t frameIndex{ 1u }; // 1-based generated frame index within real-frame pair (1..N)
	std::string passName;
	double sumMs{ 0.0 };
	uint64_t calls{ 0u };
};

inline double PercentileMs(std::vector<double> v, double q)
{
	if (v.empty()) return 0.0;
	std::sort(v.begin(), v.end());
	if (q <= 0.0) return v.front();
	if (q >= 1.0) return v.back();
	const double pos = q * static_cast<double>(v.size() - 1u);
	const size_t lo = static_cast<size_t>(pos);
	const size_t hi = std::min(lo + 1u, v.size() - 1u);
	return v[lo] + (v[hi] - v[lo]) * (pos - static_cast<double>(lo));
}

inline std::string FormatAbSummaryCsv(const std::vector<AbSetStats>& sets)
{
	std::string out = "set,frames,median_ms,mean_ms,min_ms,p90_ms,gen_median_ms,pass_overflow,status\n";
	for (const auto& s : sets)
	{
		if (s.realFrameMs.empty())
		{
			const char* status = s.unavailable ? "unavailable" : (s.notReady ? "not_ready" : "empty");
			out += s.name + ",0,0.000,0.000,0.000,0.000,0.000," + std::to_string(s.passOverflow) + "," + status + "\n";
			continue;
		}
		double sum = 0.0;
		double mn = s.realFrameMs[0];
		for (double x : s.realFrameMs)
		{
			sum += x;
			if (x < mn) mn = x;
		}
		const double mean = sum / static_cast<double>(s.realFrameMs.size());
		const double med = PercentileMs(s.realFrameMs, 0.50);
		const double p90 = PercentileMs(s.realFrameMs, 0.90);
		const double genMed = PercentileMs(s.genFrameMs, 0.50);
		char buf[256]{};
		std::snprintf(buf, sizeof(buf), "%s,%zu,%.3f,%.3f,%.3f,%.3f,%.3f,%llu,ok\n",
			s.name.c_str(), s.realFrameMs.size(), med, mean, mn, p90, genMed,
			static_cast<unsigned long long>(s.passOverflow));
		out += buf;
	}
	return out;
}

inline std::string FormatAbPassesCsv(const std::vector<AbPassStats>& passes)
{
	std::vector<const AbPassStats*> sorted;
	sorted.reserve(passes.size());
	for (const auto& p : passes)
		sorted.push_back(&p);
	std::sort(sorted.begin(), sorted.end(), [](const AbPassStats* a, const AbPassStats* b) {
		if (a->sumMs != b->sumMs) return a->sumMs > b->sumMs;
		if (a->setName != b->setName) return a->setName < b->setName;
		if (a->frameIndex != b->frameIndex) return a->frameIndex < b->frameIndex;
		return a->passName < b->passName;
	});
	std::string out = "set,frame_index,pass,calls,total_ms,mean_ms\n";
	for (const AbPassStats* p : sorted)
	{
		const double mean = (p->calls > 0u) ? (p->sumMs / static_cast<double>(p->calls)) : 0.0;
		char buf[256]{};
		std::snprintf(buf, sizeof(buf), "%s,%u,%s,%llu,%.4f,%.4f\n",
			p->setName.c_str(), p->frameIndex, p->passName.c_str(),
			static_cast<unsigned long long>(p->calls), p->sumMs, mean);
		out += buf;
	}
	return out;
}

} // namespace xefg_ab
