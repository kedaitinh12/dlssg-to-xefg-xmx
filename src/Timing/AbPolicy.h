#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Pure cross-platform in-game A/B configuration parser, ABBA pair-boundary state machine,
// 16-real-frame timestamp ring indexing + WriteBufferImmediate stamp verification, and
// CSV output formatters (v17r56a). Zero Win32/D3D12 dependencies so Linux CI exercises it directly.

#include "CadencePolicy.h"
#include "CardPolicy.h"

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

// ---- M1: Per-feature in-game A/B measurement (CPU real-frame interval + optional GPU ms) ----
// Derived in concept from Delta-FG "Measure and save frames" / "Measure the FG overlap" (GPL-3.0).
// Reuses AbState, NextState, and BuildAbbaOrder with 2 sets (0=off, 1=on), frames=16, warmup=4.

inline constexpr uint32_t kFeatureMeasureWarmupFrames = 4u;
inline constexpr uint32_t kFeatureMeasureBlockFrames = 16u;
inline constexpr uint32_t kFeatureMeasureTargetPairs = 16u;
inline constexpr uint32_t kFeatureMeasureMaxPairRetries = 4u;
inline constexpr uint32_t kFeatureMeasureMaxDroppedPerBlock = 4u;
inline constexpr uint32_t kFeatureMeasureGpuDrainFrames = 16u;
inline constexpr double kFeatureMeasureOutlierMaxMs = 250.0;
inline constexpr double kFeatureMeasureOutlierMedianFactor = 3.0;
inline constexpr uint32_t kFeatureMeasureDefaultDelaySec = 20u;
inline constexpr uint32_t kFeatureMeasureMaxDelaySec = 600u;

inline constexpr double kFeatureMeasureMinPacePoints = 2.0; // Percentage points of uneven that a change has to pass to be called one
inline constexpr size_t kFeatureMeasureMaxPresentsPerBlock = 512u;

inline constexpr std::array<std::string_view, 21> kKnownMeasureFeatures = {
	"overlap",
	"overlap_pacing",
	"optical_compose",
	"rewritten_warp",
	"skip_waits",
	"fast_networks",
	"column_splat",
	"column_splat_d3d12",
	"sharp_motion",
	"cleaner_ui",
	"compose_wave32",
	"fast_networks_d3d12",
	"fine_flow",
	"curved_frames",
	"still_shadows",
	"cuda_chain",
	"aco_unet",
	"aco_compose",
	"model16_unet",
	"unet_scale",
	"compose_into_output",
};

inline bool IsKnownMeasureFeature(std::string_view name) noexcept
{
	for (std::string_view k : kKnownMeasureFeatures)
	{
		if (k == name)
			return true;
	}
	return false;
}

struct FeatureMeasureConfig
{
	std::vector<std::string> features;
	std::vector<std::string> unknownFeatures;
	uint32_t delaySec{ kFeatureMeasureDefaultDelaySec };
	bool delayClamped{ false };
	bool valid{ false };

	bool HasFeature(std::string_view name) const noexcept
	{
		for (const auto& f : features)
		{
			if (f == name)
				return true;
		}
		return false;
	}
};

inline FeatureMeasureConfig ParseFeatureMeasureConfig(std::string_view text)
{
	FeatureMeasureConfig cfg{};
	auto addFeature = [&](std::string_view raw) {
		std::string name = TrimAscii(raw);
		for (char& c : name)
		{
			if (c >= 'A' && c <= 'Z')
				c = static_cast<char>(c - 'A' + 'a');
		}
		if (name.empty())
			return;
		if (name == "all")
		{
			for (std::string_view known : kKnownMeasureFeatures)
			{
				if (!cfg.HasFeature(known))
					cfg.features.emplace_back(known);
			}
			return;
		}
		if (!IsKnownMeasureFeature(name))
		{
			cfg.unknownFeatures.push_back(std::move(name));
			return;
		}
		if (!cfg.HasFeature(name))
			cfg.features.push_back(std::move(name));
	};

	size_t pos = 0u;
	while (pos < text.size())
	{
		size_t nl = text.find('\n', pos);
		if (nl == std::string_view::npos)
			nl = text.size();
		std::string line = TrimAscii(text.substr(pos, nl - pos));
		pos = (nl < text.size()) ? (nl + 1u) : text.size();
		if (line.empty() || line[0] == '#' || line[0] == ';')
			continue;

		const size_t eq = line.find('=');
		if (eq == std::string::npos)
			continue;
		std::string key = TrimAscii(std::string_view(line).substr(0, eq));
		for (char& c : key)
		{
			if (c >= 'A' && c <= 'Z')
				c = static_cast<char>(c - 'A' + 'a');
		}
		const std::string val = TrimAscii(std::string_view(line).substr(eq + 1u));
		if (key == "features")
		{
			size_t start = 0u;
			while (start <= val.size())
			{
				size_t comma = val.find(',', start);
				if (comma == std::string::npos)
					comma = val.size();
				addFeature(std::string_view(val).substr(start, comma - start));
				if (comma >= val.size())
					break;
				start = comma + 1u;
			}
		}
		else if (key == "delay")
		{
			if (!val.empty() && val[0] == '-')
			{
				cfg.delaySec = 0u;
				cfg.delayClamped = true;
			}
			else
			{
				uint32_t parsed = 0u;
				if (ParseU32Strict(val, parsed))
				{
					if (parsed > kFeatureMeasureMaxDelaySec)
					{
						cfg.delaySec = kFeatureMeasureMaxDelaySec;
						cfg.delayClamped = true;
					}
					else
					{
						cfg.delaySec = parsed;
					}
				}
				else
				{
					cfg.delaySec = kFeatureMeasureDefaultDelaySec;
					cfg.delayClamped = true;
				}
			}
		}
	}

	cfg.valid = !cfg.features.empty();
	return cfg;
}

struct FeatureBlock
{
	bool on{ false };
	double intervalMs{ 0.0 };
	double gpuMs{ 0.0 };
	bool hasGpu{ false };
	uint32_t samples{ 0u };
	uint32_t dropped{ 0u };
};

struct FeatureResult
{
	std::string name;
	double offMs{ 0.0 };
	double onMs{ 0.0 };
	double deltaMs{ 0.0 };
	double stderrMs{ 0.0 };
	double gpuOffMs{ 0.0 };
	double gpuOnMs{ 0.0 };
	double gpuDeltaMs{ 0.0 };
	double gpuStderrMs{ 0.0 };
	bool hasGpu{ false };
	uint32_t pairs{ 0u };
	bool possibleFpsCap{ false };
	std::string status; // "ok", "skipped", "became_unavailable", "aborted"
	std::string reason;
	std::string note;

	// M1-C, how evenly the frames came out (CadencePolicy.h). outState: "ok", "metered" (the driver spaces them, the times mean
	// nothing), "not_observed" (this route sees no Present), or empty before the end
	std::string outState;
	uint32_t outPairs{ 0u };
	double unevenOff{ 0.0 };
	double unevenOn{ 0.0 };
	double unevenDelta{ 0.0 };
	double unevenStderr{ 0.0 };
	std::array<double, 3> outOffMs{}; // p50, p95, p99 of every interval of the off blocks
	std::array<double, 3> outOnMs{};
	std::vector<double> phaseOff;
	std::vector<double> phaseOn;

	// What the graphics card did meanwhile (CardPolicy.h). At another clock the times can't be compared
	xefg_card::Side cardOff;
	xefg_card::Side cardOn;
	xefg_card::Clocks Clocks() const noexcept { return xefg_card::Compare(cardOff, cardOn); }
};

struct FeatureFrameInfo
{
	uint64_t realFrameId{ 0u };
	uint32_t mult{ 0u };
	uint32_t width{ 0u };
	uint32_t height{ 0u };
	bool resetHistory{ false };
	bool fgActive{ true };
	bool featureStillAvailable{ true };
	std::string unavailableReason;
};

struct FeatureMeasureStep
{
	bool running{ false };
	bool inDelay{ false };
	bool suspendActiveFeature{ false };
	std::string activeFeature;
	bool featureCompleted{ false };
	bool allCompleted{ false };
	double progress01{ 0.0 };
	double delayRemainingSec{ 0.0 };
};

inline const char* FeatureVerdict(const FeatureResult& r) noexcept
{
	if (r.status != "ok" || r.pairs < 2u)
		return "no measurable change";
	if (r.Clocks() == xefg_card::Clocks::Differ)
		return "not sure, the graphics card's clock changed";
	if (std::fabs(r.deltaMs) > 2.0 * r.stderrMs)
		return (r.deltaMs < 0.0) ? "faster" : "slower";
	return "no measurable change";
}

inline const char* FeatureVerdictToken(const FeatureResult& r) noexcept
{
	if (r.status != "ok" || r.pairs < 2u)
		return "no_measurable_change";
	if (r.Clocks() == xefg_card::Clocks::Differ)
		return "not_sure";
	if (std::fabs(r.deltaMs) > 2.0 * r.stderrMs)
		return (r.deltaMs < 0.0) ? "faster" : "slower";
	return "no_measurable_change";
}

// Whether the frames come out more evenly: apart from faster or slower, since the FPS can go up while they get rougher. nullptr if the
// Presents weren't seen.
inline const char* FeaturePaceToken(const FeatureResult& r) noexcept
{
	if (r.status != "ok" || r.outState != "ok" || r.outPairs < 2u)
		return nullptr;
	if (std::fabs(r.unevenDelta) > 2.0 * r.unevenStderr && std::fabs(r.unevenDelta) > kFeatureMeasureMinPacePoints)
		return r.unevenDelta < 0.0 ? "smoother" : "rougher";
	return "no_measurable_change";
}

// For the menu, after the verdict. Empty when there is nothing to say.
inline const char* FeaturePaceText(const FeatureResult& r) noexcept
{
	const char* pace = FeaturePaceToken(r);
	if (!pace || std::string_view(pace) == "no_measurable_change")
		return "";
	const bool rougher = std::string_view(pace) == "rougher";
	const bool faster = std::string_view(FeatureVerdict(r)) == "faster";
	if (rougher)
		return faster ? ", higher FPS but less even frames" : ", less even frames";
	return ", more even frames";
}

inline std::string SanitizeMeasureToken(std::string_view s)
{
	std::string out;
	out.reserve(s.size());
	for (char c : s)
	{
		if (c == '\r' || c == '\n' || c == '\t')
			out.push_back(' ');
		else if (c == ' ')
			out.push_back('_');
		else
			out.push_back(c);
	}
	return out.empty() ? std::string("unknown") : out;
}

inline std::string FormatFeatureMeasureHeader(
	std::string_view build, std::string_view gpu, std::string_view driver,
	std::string_view route, uint32_t mult, uint32_t width, uint32_t height)
{
	char buf[512]{};
	std::snprintf(buf, sizeof(buf),
		"build=%s gpu=%s driver=%s route=%s mult=%ux size=%ux%u\n",
		SanitizeMeasureToken(build).c_str(),
		SanitizeMeasureToken(gpu).c_str(),
		SanitizeMeasureToken(driver).c_str(),
		SanitizeMeasureToken(route).c_str(),
		mult, width, height);
	return std::string(buf);
}

inline std::string FormatFeatureResultLine(const FeatureResult& r)
{
	std::string out = "feature=" + SanitizeMeasureToken(r.name) + " status=" + SanitizeMeasureToken(r.status);
	if (r.status == "ok")
	{
		char buf[384]{};
		std::snprintf(buf, sizeof(buf),
			" pairs=%u off_ms=%.3f on_ms=%.3f delta_ms=%+.3f stderr_ms=%.3f verdict=%s fps_cap=%u",
			r.pairs, r.offMs, r.onMs, r.deltaMs, r.stderrMs,
			FeatureVerdictToken(r), r.possibleFpsCap ? 1u : 0u);
		out += buf;
		if (r.hasGpu)
		{
			char gbuf[256]{};
			std::snprintf(gbuf, sizeof(gbuf),
				" gpu_off_ms=%.3f gpu_on_ms=%.3f gpu_delta_ms=%+.3f gpu_stderr_ms=%.3f",
				r.gpuOffMs, r.gpuOnMs, r.gpuDeltaMs, r.gpuStderrMs);
			out += gbuf;
		}
		if (!r.note.empty())
			out += " note=" + SanitizeMeasureToken(r.note);
		if (!r.outState.empty())
			out += " out=" + SanitizeMeasureToken(r.outState);
		if (r.outState == "ok")
		{
			char obuf[384]{};
			std::snprintf(obuf, sizeof(obuf),
				" uneven_off=%.1f uneven_on=%.1f uneven_stderr=%.1f p50_off=%.3f p50_on=%.3f p95_off=%.3f p95_on=%.3f p99_off=%.3f p99_on=%.3f",
				r.unevenOff, r.unevenOn, r.unevenStderr, r.outOffMs[0], r.outOnMs[0], r.outOffMs[1], r.outOnMs[1], r.outOffMs[2], r.outOnMs[2]);
			out += obuf;
			const auto phase = [&out](const char* name, const std::vector<double>& v) {
				if (v.empty())
					return;
				out += name;
				for (size_t i = 0; i < v.size(); ++i)
				{
					char p[32]{};
					std::snprintf(p, sizeof(p), "%s%.2f", i == 0 ? "" : "/", v[i]);
					out += p;
				}
			};
			phase(" phase_off=", r.phaseOff);
			phase(" phase_on=", r.phaseOn);
			if (const char* pace = FeaturePaceToken(r))
				out += std::string(" pace=") + pace;
		}
	}
	else
	{
		if (!r.reason.empty())
			out += " reason=" + SanitizeMeasureToken(r.reason);
		if (!r.note.empty())
			out += " note=" + SanitizeMeasureToken(r.note);
	}
	out.push_back('\n');
	return out;
}

// All of it in one line to paste in a message: what it was measured on, each feature with how sure that is, and what makes the times
// doubtful. Empty while nothing has been measured
inline std::string FormatFeatureShareLine(
	std::string_view build, std::string_view gpu, std::string_view driver,
	std::string_view route, uint32_t mult, uint32_t width, uint32_t height, const std::vector<FeatureResult>& results)
{
	std::string measured, others;
	double frameMs = 0.0, inRamMB = 0.0;
	uint32_t count = 0u;
	bool capped = false;
	for (const FeatureResult& r : results)
	{
		if (r.status != "ok")
		{
			others += (others.empty() ? "" : ", ") + r.name;
			continue;
		}
		char buf[160]{};
		std::snprintf(buf, sizeof(buf), " %+.2f ms (+/- %.2f", r.deltaMs, r.stderrMs);
		measured += " | " + r.name + buf;
		if (r.hasGpu)
		{
			std::snprintf(buf, sizeof(buf), ", GPU %+.2f", r.gpuDeltaMs);
			measured += buf;
		}
		measured += std::string(") ") + FeatureVerdict(r) + FeaturePaceText(r);
		frameMs += r.onMs;
		++count;
		capped = capped || r.possibleFpsCap;
		inRamMB = (std::max)({ inRamMB, r.cardOff.inRamMB, r.cardOn.inRamMB });
	}
	if (count == 0u)
		return {};
	const auto known = [](std::string_view s) { return s.empty() ? std::string("unknown") : std::string(s); };
	char head[160]{};
	std::snprintf(head, sizeof(head), " %ux%u %ux, %.1f ms a real frame", width, height, mult, frameMs / count);
	std::string out = "dlssg-to-xefg-xmx " + known(build) + " | " + known(gpu) + ", driver " + known(driver) + " | " + known(route) + head + measured;
	if (!others.empty())
		out += " | not measured: " + others;
	if (capped)
		out += " | possible FPS cap";
	if (xefg_card::Spills(inRamMB))
		out += " | the card's memory was full";
	for (char& c : out)
		if (static_cast<unsigned char>(c) < 0x20u)
			c = ' ';
	return out;
}

// Under it: what the graphics card did on both sides, "unknown" for what it doesn't say. Empty when nothing was compared
inline std::string FormatFeatureCardLine(const FeatureResult& r)
{
	if (r.status != "ok")
		return {};
	std::string out = "card_of=" + SanitizeMeasureToken(r.name);
	const auto card = [&out](const char* name, double off, double on, const char* format) {
		out += std::string(" ") + name + "_off=" + xefg_card::Number(off, format) + " " + name + "_on=" + xefg_card::Number(on, format);
	};
	out += std::string(" clocks=") + xefg_card::ClocksToken(r.Clocks());
	card("clock_mhz", r.cardOff.clock.Now(), r.cardOn.clock.Now(), "%.0f");
	card("power_pct", r.cardOff.power.Now(), r.cardOn.power.Now(), "%.1f");
	card("temp_c", r.cardOff.heat.Now(), r.cardOn.heat.Now(), "%.1f");
	card("in_ram_mb", r.cardOff.inRamMB, r.cardOn.inRamMB, "%.0f");
	return out + " held_back_off=" + xefg_card::SlowedText(r.cardOff.slowed, "+") + " held_back_on=" + xefg_card::SlowedText(r.cardOn.slowed, "+") + "\n";
}

class FeatureMeasure
{
public:
	struct FeatureQueueItem
	{
		std::string name;
		bool skipped{ false };
		std::string skipReason;
		std::string note;
	};

	void Reset()
	{
		running_ = false;
		inDelay_ = false;
		delayStartNs_ = 0u;
		delaySec_ = 0u;
		queue_.clear();
		results_.clear();
		currentIdx_ = 0u;
		abCfg_ = {};
		abState_ = {};
		activePairs_.clear();
		pendingFirstBlock_ = {};
		hasPendingFirstBlock_ = false;
		currentBlock_ = {};
		currentBlockToken_ = 0u;
		pairRetries_ = 0u;
		drainingGpu_ = false;
		gpuDrainRemaining_ = 0u;
		hasPrevFrame_ = false;
		prevFrameQpcNs_ = 0u;
		prevFrameCounting_ = false;
		prevFrameBlockToken_ = 0u;
		hasRefGeom_ = false;
		refMult_ = 0u;
		refWidth_ = 0u;
		refHeight_ = 0u;
		frameIdToBlock_.clear();
	}

	void Start(std::vector<FeatureQueueItem> items, uint32_t delaySec = 0u, bool expectGpuDrain = true)
	{
		Reset();
		queue_ = std::move(items);
		delaySec_ = delaySec;
		expectGpuDrain_ = expectGpuDrain;
		if (queue_.empty())
			return;

		// Build 2-set ABBA AbConfig reusing AbState / NextState / BuildAbbaOrder.
		abCfg_ = {};
		abCfg_.valid = true;
		abCfg_.frames = kFeatureMeasureBlockFrames;
		abCfg_.warmup = kFeatureMeasureWarmupFrames;
		abCfg_.delay = 0u;
		abCfg_.passes = false;
		AbSet sOff{};
		sOff.name = "off";
		AbSet sOn{};
		sOn.name = "on";
		abCfg_.hotSets.push_back(std::move(sOff));
		abCfg_.hotSets.push_back(std::move(sOn));

		running_ = true;
		inDelay_ = (delaySec_ > 0u);
		AdvancePastSkipped();
		if (currentIdx_ >= queue_.size())
		{
			running_ = false;
			inDelay_ = false;
			return;
		}
		InitCurrentFeature();
	}

	bool IsRunning() const noexcept { return running_; }
	const std::vector<FeatureResult>& Results() const noexcept { return results_; }

	FeatureMeasureStep OnRealFrame(uint64_t qpcNs, const FeatureFrameInfo& info)
	{
		FeatureMeasureStep step{};
		if (!running_ || currentIdx_ >= queue_.size())
			return step;

		step.running = true;
		step.activeFeature = queue_[currentIdx_].name;

		// Handle initial delay countdown from first real frame.
		if (inDelay_)
		{
			if (delayStartNs_ == 0u)
				delayStartNs_ = qpcNs;
			const uint64_t elapsedNs = (qpcNs >= delayStartNs_) ? (qpcNs - delayStartNs_) : 0u;
			const uint64_t targetNs = static_cast<uint64_t>(delaySec_) * 1000000000ull;
			if (elapsedNs < targetNs)
			{
				step.inDelay = true;
				step.suspendActiveFeature = false;
				step.delayRemainingSec = static_cast<double>(targetNs - elapsedNs) / 1e9;
				step.progress01 = ComputeProgress();
				return step;
			}
			inDelay_ = false;
		}

		// Check if feature became unavailable mid-run.
		if (!drainingGpu_ && !info.featureStillAvailable)
		{
			FeatureResult r{};
			r.name = queue_[currentIdx_].name;
			r.status = "became_unavailable";
			r.reason = info.unavailableReason.empty() ? "unavailable" : info.unavailableReason;
			r.note = queue_[currentIdx_].note;
			results_.push_back(std::move(r));
			step.featureCompleted = true;
			step.suspendActiveFeature = false;
			MoveToNextFeature(step);
			step.progress01 = ComputeProgress();
			return step;
		}

		// Handle GPU drain phase after final block of current feature.
		if (drainingGpu_)
		{
			// Still close the very last frame's CPU interval if it was pending.
			if (hasPrevFrame_ && prevFrameCounting_ && prevFrameBlockToken_ == currentBlock_.token &&
				!IsDisruption(info))
			{
				const double dtMs = (qpcNs >= prevFrameQpcNs_)
					? (static_cast<double>(qpcNs - prevFrameQpcNs_) / 1e6)
					: 0.0;
				currentBlock_.rawIntervals.push_back(dtMs);
				FinishCurrentBlock();
			}
			hasPrevFrame_ = false;
			prevFrameCounting_ = false;

			if (gpuDrainRemaining_ > 0u)
				--gpuDrainRemaining_;

			if (gpuDrainRemaining_ == 0u)
			{
				FinalizeCurrentFeatureOk();
				step.featureCompleted = true;
				step.suspendActiveFeature = false;
				MoveToNextFeature(step);
				step.progress01 = ComputeProgress();
				return step;
			}

			step.suspendActiveFeature = false;
			step.progress01 = ComputeProgress();
			return step;
		}

		// Check disruptive events: resetHistory, MFG mult/res change, FG inactive.
		if (IsDisruption(info))
		{
			if (info.fgActive && info.mult > 0u && info.width > 0u && info.height > 0u)
			{
				hasRefGeom_ = true;
				refMult_ = info.mult;
				refWidth_ = info.width;
				refHeight_ = info.height;
			}
			DiscardCurrentBlockAndRetry();
			hasPrevFrame_ = false;
			prevFrameCounting_ = false;
			step.suspendActiveFeature = (abState_.schedule[abState_.schedulePos] == 0u);
			step.progress01 = ComputeProgress();
			return step;
		}

		if (!hasRefGeom_ && info.mult > 0u && info.width > 0u && info.height > 0u)
		{
			hasRefGeom_ = true;
			refMult_ = info.mult;
			refWidth_ = info.width;
			refHeight_ = info.height;
		}

		// Attribute interval (prev -> now) to previous real frame.
		if (hasPrevFrame_ && prevFrameCounting_ && prevFrameBlockToken_ == currentBlock_.token)
		{
			const double dtMs = (qpcNs >= prevFrameQpcNs_)
				? (static_cast<double>(qpcNs - prevFrameQpcNs_) / 1e6)
				: 0.0;
			currentBlock_.rawIntervals.push_back(dtMs);
			if (currentBlock_.rawIntervals.size() >= kFeatureMeasureBlockFrames)
			{
				FinishCurrentBlock();
				if (pairRetries_ > kFeatureMeasureMaxPairRetries)
				{
					FeatureResult r{};
					r.name = queue_[currentIdx_].name;
					r.status = "aborted";
					r.reason = "retest_limit";
					r.note = queue_[currentIdx_].note;
					results_.push_back(std::move(r));
					step.featureCompleted = true;
					step.suspendActiveFeature = false;
					MoveToNextFeature(step);
					step.progress01 = ComputeProgress();
					return step;
				}
				if (activePairs_.size() >= kFeatureMeasureTargetPairs)
				{
					if (expectGpuDrain_ && kFeatureMeasureGpuDrainFrames > 0u)
					{
						drainingGpu_ = true;
						gpuDrainRemaining_ = kFeatureMeasureGpuDrainFrames;
						hasPrevFrame_ = false;
						prevFrameCounting_ = false;
						step.suspendActiveFeature = false;
						step.progress01 = ComputeProgress();
						return step;
					}
					FinalizeCurrentFeatureOk();
					step.featureCompleted = true;
					step.suspendActiveFeature = false;
					MoveToNextFeature(step);
					step.progress01 = ComputeProgress();
					return step;
				}
			}
		}

		// Advance ABBA state machine for this real frame.
		const AbStepResult ab = NextState(abState_, abCfg_, /*isPairStart=*/true, /*activeSetReady=*/true);
		const bool isOn = (ab.activeSetIndex == 1u);
		if (ab.counting)
		{
			if (!currentBlock_.active)
			{
				currentBlock_ = {};
				currentBlock_.active = true;
				currentBlock_.on = isOn;
				currentBlock_.token = ++currentBlockToken_;
			}
			if (info.realFrameId != 0u)
				RecordFrameToken(info.realFrameId, currentBlock_.token);
		}

		hasPrevFrame_ = true;
		prevFrameQpcNs_ = qpcNs;
		prevFrameCounting_ = ab.counting;
		prevFrameBlockToken_ = ab.counting ? currentBlock_.token : 0u;

		step.suspendActiveFeature = !isOn;
		step.progress01 = ComputeProgress();
		return step;
	}

	void OnGpuSample(uint64_t realFrameId, double ms)
	{
		if (!running_ || realFrameId == 0u || !(ms > 0.0 && ms <= kFeatureMeasureOutlierMaxMs))
			return;
		uint64_t token = 0u;
		for (auto it = frameIdToBlock_.rbegin(); it != frameIdToBlock_.rend(); ++it)
		{
			if (it->first == realFrameId)
			{
				token = it->second;
				break;
			}
		}
		if (token == 0u)
			return;

		if (currentBlock_.active && currentBlock_.token == token)
		{
			currentBlock_.gpuSamples.push_back(ms);
			return;
		}
		if (hasPendingFirstBlock_ && pendingFirstBlock_.token == token)
		{
			pendingFirstBlock_.gpuSamples.push_back(ms);
			return;
		}
		for (auto& p : activePairs_)
		{
			if (p.off.token == token)
			{
				p.off.gpuSamples.push_back(ms);
				return;
			}
			if (p.on.token == token)
			{
				p.on.gpuSamples.push_back(ms);
				return;
			}
		}
	}

	// A Present of the route that is measured, in order. It counts for the block that is open at that moment: what comes out then was
	// made a frame or two before, which the warm-up at the start of each block covers.
	void OnPresent(const xefg_cadence::Present& p)
	{
		if (running_ && currentBlock_.active && currentBlock_.presents.size() < kFeatureMeasureMaxPresentsPerBlock)
			currentBlock_.presents.push_back(p);
	}

	// What the graphics card does right now. It counts for the block that is open, as a Present does
	void OnCard(const xefg_card::Reading& now)
	{
		if (running_ && currentBlock_.active)
			currentBlock_.card.Add(now);
	}

	void Abort(std::string_view reason)
	{
		if (!running_)
			return;
		if (currentIdx_ < queue_.size())
		{
			FeatureResult r{};
			r.name = queue_[currentIdx_].name;
			r.status = "aborted";
			r.reason = reason.empty() ? "aborted" : std::string(reason);
			r.note = queue_[currentIdx_].note;
			results_.push_back(std::move(r));
		}
		running_ = false;
		inDelay_ = false;
		drainingGpu_ = false;
	}

private:
	struct InternalBlock
	{
		bool active{ false };
		bool on{ false };
		uint64_t token{ 0u };
		std::vector<double> rawIntervals;
		std::vector<double> keptIntervals;
		std::vector<double> gpuSamples;
		std::vector<xefg_cadence::Present> presents;
		xefg_card::Side card;
		FeatureBlock summary{};
		bool valid{ false };
	};

	struct InternalPair
	{
		InternalBlock off;
		InternalBlock on;
	};

	static double ComputeMedian(std::vector<double> v)
	{
		if (v.empty())
			return 0.0;
		std::sort(v.begin(), v.end());
		const size_t n = v.size();
		if ((n & 1u) != 0u)
			return v[n / 2u];
		return 0.5 * (v[n / 2u - 1u] + v[n / 2u]);
	}

	static double ComputeMean(const std::vector<double>& v)
	{
		if (v.empty())
			return 0.0;
		double s = 0.0;
		for (double x : v) s += x;
		return s / static_cast<double>(v.size());
	}

	static double ComputeSampleStdDev(const std::vector<double>& v, double mean)
	{
		if (v.size() < 2u)
			return 0.0;
		double ss = 0.0;
		for (double x : v)
		{
			const double d = x - mean;
			ss += d * d;
		}
		return std::sqrt(ss / static_cast<double>(v.size() - 1u));
	}

	bool IsDisruption(const FeatureFrameInfo& info) const noexcept
	{
		if (info.resetHistory || !info.fgActive)
			return true;
		if (hasRefGeom_ && (info.mult != refMult_ || info.width != refWidth_ || info.height != refHeight_))
			return true;
		return false;
	}

	void RecordFrameToken(uint64_t realFrameId, uint64_t token)
	{
		if (frameIdToBlock_.size() >= 2048u)
			frameIdToBlock_.erase(frameIdToBlock_.begin(), frameIdToBlock_.begin() + 512u);
		frameIdToBlock_.emplace_back(realFrameId, token);
	}

	void AdvancePastSkipped()
	{
		while (currentIdx_ < queue_.size() && queue_[currentIdx_].skipped)
		{
			FeatureResult r{};
			r.name = queue_[currentIdx_].name;
			r.status = "skipped";
			r.reason = queue_[currentIdx_].skipReason.empty() ? "unavailable" : queue_[currentIdx_].skipReason;
			r.note = queue_[currentIdx_].note;
			results_.push_back(std::move(r));
			++currentIdx_;
		}
	}

	void InitCurrentFeature()
	{
		abState_.Init(abCfg_);
		activePairs_.clear();
		pendingFirstBlock_ = {};
		hasPendingFirstBlock_ = false;
		currentBlock_ = {};
		pairRetries_ = 0u;
		drainingGpu_ = false;
		gpuDrainRemaining_ = 0u;
		hasPrevFrame_ = false;
		prevFrameCounting_ = false;
		hasRefGeom_ = false;
		frameIdToBlock_.clear();
	}

	void DiscardCurrentBlockAndRetry()
	{
		// The block's 16th frame has already moved the schedule on, while its last interval is still open: go back to its slot,
		// or the pair would get two blocks of the same kind from here on
		if (currentBlock_.active && abState_.measuredInSlot == 0u && !abState_.schedule.empty())
		{
			const size_t sz = abState_.schedule.size();
			abState_.schedulePos = static_cast<uint32_t>((abState_.schedulePos + sz - 1u) % sz);
		}
		currentBlock_ = {};
		abState_.measuredInSlot = 0u;
		abState_.notReadyInSlot = 0u;
		abState_.warmupRemaining = abCfg_.warmup;
		abState_.counting = false;
	}

	void FinishCurrentBlock()
	{
		InternalBlock b = std::move(currentBlock_);
		currentBlock_ = {};
		b.active = false;

		// Filter outliers: > 250ms or > 3 * median of block.
		std::vector<double> underMax;
		underMax.reserve(b.rawIntervals.size());
		for (double dt : b.rawIntervals)
		{
			if (dt > 0.0 && dt <= kFeatureMeasureOutlierMaxMs)
				underMax.push_back(dt);
		}
		const double med = ComputeMedian(underMax);
		uint32_t dropped = 0u;
		b.keptIntervals.clear();
		b.keptIntervals.reserve(b.rawIntervals.size());
		for (double dt : b.rawIntervals)
		{
			if (!(dt > 0.0 && dt <= kFeatureMeasureOutlierMaxMs) ||
				(med > 0.0 && dt > kFeatureMeasureOutlierMedianFactor * med))
			{
				++dropped;
			}
			else
			{
				b.keptIntervals.push_back(dt);
			}
		}

		b.summary.on = b.on;
		b.summary.samples = static_cast<uint32_t>(b.keptIntervals.size());
		b.summary.dropped = dropped;
		b.summary.intervalMs = ComputeMean(b.keptIntervals);
		b.valid = (dropped <= kFeatureMeasureMaxDroppedPerBlock && !b.keptIntervals.empty());

		if (!hasPendingFirstBlock_)
		{
			pendingFirstBlock_ = std::move(b);
			hasPendingFirstBlock_ = true;
			return;
		}

		InternalBlock first = std::move(pendingFirstBlock_);
		pendingFirstBlock_ = {};
		hasPendingFirstBlock_ = false;

		if (!first.valid || !b.valid || first.on == b.on)
		{
			++pairRetries_;
			// Rewind ABBA schedulePos by 2 slots to re-measure the same pair polarity
			// (preserves balanced [off,on] and [on,off] drift cancellation).
			if (abState_.schedule.size() >= 2u)
			{
				const size_t sz = abState_.schedule.size();
				abState_.schedulePos = static_cast<uint32_t>((abState_.schedulePos + sz - 2u) % sz);
				abState_.warmupRemaining = abCfg_.warmup;
				abState_.measuredInSlot = 0u;
			}
			return;
		}

		InternalPair pair{};
		if (!first.on)
		{
			pair.off = std::move(first);
			pair.on = std::move(b);
		}
		else
		{
			pair.on = std::move(first);
			pair.off = std::move(b);
		}
		activePairs_.push_back(std::move(pair));
	}

	void FinalizeCurrentFeatureOk()
	{
		FeatureResult r{};
		r.name = queue_[currentIdx_].name;
		r.status = "ok";
		r.note = queue_[currentIdx_].note;
		r.pairs = static_cast<uint32_t>(activePairs_.size());

		std::vector<double> pairOff, pairOn, pairDelta;
		std::vector<double> allOff, allOn;
		std::vector<double> gpuOff, gpuOn, gpuDelta;
		pairOff.reserve(activePairs_.size());
		pairOn.reserve(activePairs_.size());
		pairDelta.reserve(activePairs_.size());

		for (const auto& p : activePairs_)
		{
			pairOff.push_back(p.off.summary.intervalMs);
			pairOn.push_back(p.on.summary.intervalMs);
			pairDelta.push_back(p.on.summary.intervalMs - p.off.summary.intervalMs);
			allOff.insert(allOff.end(), p.off.keptIntervals.begin(), p.off.keptIntervals.end());
			allOn.insert(allOn.end(), p.on.keptIntervals.begin(), p.on.keptIntervals.end());
			r.cardOff.Add(p.off.card);
			r.cardOn.Add(p.on.card);

			if (!p.off.gpuSamples.empty() && !p.on.gpuSamples.empty())
			{
				const double gOff = ComputeMean(p.off.gpuSamples);
				const double gOn = ComputeMean(p.on.gpuSamples);
				gpuOff.push_back(gOff);
				gpuOn.push_back(gOn);
				gpuDelta.push_back(gOn - gOff);
			}
		}

		r.offMs = ComputeMean(pairOff);
		r.onMs = ComputeMean(pairOn);
		r.deltaMs = ComputeMean(pairDelta);
		if (pairDelta.size() >= 2u)
		{
			const double sd = ComputeSampleStdDev(pairDelta, r.deltaMs);
			r.stderrMs = sd / std::sqrt(static_cast<double>(pairDelta.size()));
		}

		if (!gpuDelta.empty())
		{
			r.hasGpu = true;
			r.gpuOffMs = ComputeMean(gpuOff);
			r.gpuOnMs = ComputeMean(gpuOn);
			r.gpuDeltaMs = ComputeMean(gpuDelta);
			if (gpuDelta.size() >= 2u)
			{
				const double gsd = ComputeSampleStdDev(gpuDelta, r.gpuDeltaMs);
				r.gpuStderrMs = gsd / std::sqrt(static_cast<double>(gpuDelta.size()));
			}
		}

		FinalizeCadence(r);

		// FPS cap detection: median diff < 0.5% AND relative stddev < 1% in both states.
		if (allOff.size() >= 2u && allOn.size() >= 2u)
		{
			const double medOff = ComputeMedian(allOff);
			const double medOn = ComputeMedian(allOn);
			const double meanOff = ComputeMean(allOff);
			const double meanOn = ComputeMean(allOn);
			const double sdOff = ComputeSampleStdDev(allOff, meanOff);
			const double sdOn = ComputeSampleStdDev(allOn, meanOn);
			const double maxMed = (medOff > medOn) ? medOff : medOn;
			if (maxMed > 0.0 && meanOff > 0.0 && meanOn > 0.0)
			{
				const double medDiffRel = std::fabs(medOn - medOff) / maxMed;
				const double cvOff = sdOff / meanOff;
				const double cvOn = sdOn / meanOn;
				if (medDiffRel < 0.005 && cvOff < 0.01 && cvOn < 0.01)
					r.possibleFpsCap = true;
			}
		}

		results_.push_back(std::move(r));
	}

	// False when the block's Presents can't be measured. They can if there is one multiplier and enough of them.
	static bool BlockCadence(const InternalBlock& b, xefg_cadence::Cadence& out, bool& metered)
	{
		if (b.presents.empty())
			return false;
		const uint32_t mult = b.presents.front().mult;
		for (const auto& p : b.presents)
		{
			metered = metered || p.metered;
			if (p.mult != mult)
				return false;
		}
		if (mult < 2u)
			return false;
		out = xefg_cadence::Measure(b.presents, mult);
		return out.used > 0u;
	}

	void FinalizeCadence(FeatureResult& r) const
	{
		std::vector<double> off, on, delta;
		std::vector<double> offMs, onMs;
		std::vector<std::vector<double>> phaseOff, phaseOn;
		bool metered = false;
		for (const auto& p : activePairs_)
		{
			xefg_cadence::Cadence a{};
			xefg_cadence::Cadence b{};
			const bool okOff = BlockCadence(p.off, a, metered);
			const bool okOn = BlockCadence(p.on, b, metered);
			if (!okOff || !okOn)
				continue;
			off.push_back(a.unevenPct);
			on.push_back(b.unevenPct);
			delta.push_back(b.unevenPct - a.unevenPct);
			offMs.insert(offMs.end(), a.ms.begin(), a.ms.end());
			onMs.insert(onMs.end(), b.ms.begin(), b.ms.end());
			if (!a.phase.empty())
				phaseOff.push_back(std::move(a.phase));
			if (!b.phase.empty())
				phaseOn.push_back(std::move(b.phase));
		}
		r.outState = metered ? "metered" : (delta.empty() ? "not_observed" : "ok");
		if (r.outState != "ok")
			return;
		r.outPairs = static_cast<uint32_t>(delta.size());
		r.unevenOff = ComputeMean(off);
		r.unevenOn = ComputeMean(on);
		r.unevenDelta = ComputeMean(delta);
		if (delta.size() >= 2u)
			r.unevenStderr = ComputeSampleStdDev(delta, r.unevenDelta) / std::sqrt(static_cast<double>(delta.size()));
		constexpr std::array<double, 3> kQuantiles{ 0.50, 0.95, 0.99 };
		for (size_t i = 0; i < kQuantiles.size(); ++i)
		{
			r.outOffMs[i] = PercentileMs(offMs, kQuantiles[i]);
			r.outOnMs[i] = PercentileMs(onMs, kQuantiles[i]);
		}
		const auto meanPhase = [&](const std::vector<std::vector<double>>& blocks) {
			std::vector<double> mean;
			if (blocks.size() != delta.size())
				return mean;
			for (const auto& b : blocks)
			{
				if (mean.empty())
					mean.assign(b.size(), 0.0);
				if (b.size() != mean.size())
					return std::vector<double>{};
				for (size_t i = 0; i < b.size(); ++i)
					mean[i] += b[i] / static_cast<double>(blocks.size());
			}
			return mean;
		};
		r.phaseOff = meanPhase(phaseOff);
		r.phaseOn = meanPhase(phaseOn);
	}

	void MoveToNextFeature(FeatureMeasureStep& step)
	{
		++currentIdx_;
		AdvancePastSkipped();
		if (currentIdx_ >= queue_.size())
		{
			running_ = false;
			step.running = false;
			step.allCompleted = true;
			step.activeFeature.clear();
			return;
		}
		InitCurrentFeature();
		step.activeFeature = queue_[currentIdx_].name;
	}

	double ComputeProgress() const noexcept
	{
		uint32_t activeTotal = 0u;
		uint32_t activeDone = 0u;
		for (size_t i = 0; i < queue_.size(); ++i)
		{
			if (queue_[i].skipped)
				continue;
			++activeTotal;
			if (i < currentIdx_)
				++activeDone;
		}
		if (activeTotal == 0u)
			return 1.0;
		double curFrac = 0.0;
		if (currentIdx_ < queue_.size() && !queue_[currentIdx_].skipped && !inDelay_)
		{
			const double blocksDone = static_cast<double>(activePairs_.size() * 2u + (hasPendingFirstBlock_ ? 1u : 0u));
			const double totalBlocks = static_cast<double>(kFeatureMeasureTargetPairs * 2u);
			curFrac = std::min(1.0, blocksDone / totalBlocks);
		}
		return std::min(1.0, (static_cast<double>(activeDone) + curFrac) / static_cast<double>(activeTotal));
	}

	bool running_{ false };
	bool inDelay_{ false };
	bool expectGpuDrain_{ true };
	uint64_t delayStartNs_{ 0u };
	uint32_t delaySec_{ 0u };
	std::vector<FeatureQueueItem> queue_;
	std::vector<FeatureResult> results_;
	size_t currentIdx_{ 0u };
	AbConfig abCfg_{};
	AbState abState_{};
	std::vector<InternalPair> activePairs_;
	InternalBlock pendingFirstBlock_{};
	bool hasPendingFirstBlock_{ false };
	InternalBlock currentBlock_{};
	uint64_t currentBlockToken_{ 0u };
	uint32_t pairRetries_{ 0u };
	bool drainingGpu_{ false };
	uint32_t gpuDrainRemaining_{ 0u };
	bool hasPrevFrame_{ false };
	uint64_t prevFrameQpcNs_{ 0u };
	bool prevFrameCounting_{ false };
	uint64_t prevFrameBlockToken_{ 0u };
	bool hasRefGeom_{ false };
	uint32_t refMult_{ 0u };
	uint32_t refWidth_{ 0u };
	uint32_t refHeight_{ 0u };
	std::vector<std::pair<uint64_t, uint64_t>> frameIdToBlock_;
};

} // namespace xefg_ab
