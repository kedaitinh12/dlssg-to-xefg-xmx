#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

namespace QueueProbePolicy
{
	inline constexpr uint32_t kDefaultWarmupRealFrames = 120u;
	inline constexpr uint32_t kDefaultProbeRealFrames = 10u;
	inline constexpr uint32_t kMaxProbeRealFrames = 60u;
	inline constexpr uint32_t kMaxProbeLines = 5000u;

	enum class QueueType : uint8_t
	{
		Unknown = 0,
		Direct = 1,
		Compute = 2,
		Copy = 3,
		Cpu = 4,
	};

	enum class EventKind : uint8_t
	{
		Exec = 0,
		Signal = 1,
		Wait = 2,
		CpuSignal = 3,
		CpuWait = 4,
		EvalStart = 5,
		EvalEnd = 6,
		Present = 7,
	};

	enum class Pattern : uint8_t
	{
		Unknown = 0,
		ABSerial = 1,
		Other = 2,
		ABPerEvalSerial = 3,
	};

	inline constexpr const char* QueueTypeName(QueueType qt) noexcept
	{
		switch (qt)
		{
		case QueueType::Direct: return "DIRECT";
		case QueueType::Compute: return "COMPUTE";
		case QueueType::Copy: return "COPY";
		case QueueType::Cpu: return "CPU";
		default: return "UNKNOWN";
		}
	}

	inline constexpr const char* PatternName(Pattern p) noexcept
	{
		switch (p)
		{
		case Pattern::ABSerial: return "a_b_serial";
		case Pattern::ABPerEvalSerial: return "a_b_per_eval_serial";
		case Pattern::Other: return "other";
		default: return "unknown";
		}
	}

	inline constexpr const char* EventKindName(EventKind k) noexcept
	{
		switch (k)
		{
		case EventKind::Exec: return "exec";
		case EventKind::Signal: return "signal";
		case EventKind::Wait: return "wait";
		case EventKind::CpuSignal: return "cpu_signal";
		case EventKind::CpuWait: return "cpu_wait";
		case EventKind::EvalStart:
		case EventKind::EvalEnd: return "eval";
		case EventKind::Present: return "present";
		default: return "unknown";
		}
	}

	inline QueueType QueueTypeFromD3D12(int d3d12Type) noexcept
	{
		// D3D12_COMMAND_LIST_TYPE: DIRECT=0, BUNDLE=1, COMPUTE=2, COPY=3
		switch (d3d12Type)
		{
		case 0: return QueueType::Direct;
		case 2: return QueueType::Compute;
		case 3: return QueueType::Copy;
		default: return QueueType::Unknown;
		}
	}

	inline bool ParseProbeEnabledEnv(std::string_view raw) noexcept
	{
		size_t b = 0;
		size_t e = raw.size();
		while (b < e && std::isspace(static_cast<unsigned char>(raw[b]))) ++b;
		while (e > b && std::isspace(static_cast<unsigned char>(raw[e - 1]))) --e;
		if (b >= e)
			return false;
		const std::string_view s = raw.substr(b, e - b);
		auto ieq = [&](const char* lit) noexcept {
			const size_t n = std::strlen(lit);
			if (s.size() != n)
				return false;
			for (size_t i = 0; i < n; ++i)
			{
				if (std::tolower(static_cast<unsigned char>(s[i])) != static_cast<unsigned char>(lit[i]))
					return false;
			}
			return true;
		};
		return ieq("1") || ieq("true") || ieq("on") || ieq("yes");
	}

	inline bool ParseProbeEnabledEnv(std::wstring_view raw) noexcept
	{
		char buf[32]{};
		size_t n = 0;
		for (wchar_t ch : raw)
		{
			if (ch < 0 || ch > 127)
				return false;
			if (n + 1 >= sizeof(buf))
				break;
			buf[n++] = static_cast<char>(ch);
		}
		return ParseProbeEnabledEnv(std::string_view(buf, n));
	}

	inline uint32_t ParseProbeFramesEnv(std::string_view raw) noexcept
	{
		size_t b = 0;
		size_t e = raw.size();
		while (b < e && std::isspace(static_cast<unsigned char>(raw[b]))) ++b;
		while (e > b && std::isspace(static_cast<unsigned char>(raw[e - 1]))) --e;
		if (b >= e)
			return kDefaultProbeRealFrames;
		uint64_t val = 0;
		for (size_t i = b; i < e; ++i)
		{
			const unsigned char c = static_cast<unsigned char>(raw[i]);
			if (c < '0' || c > '9')
				return kDefaultProbeRealFrames;
			val = val * 10u + static_cast<uint64_t>(c - '0');
			if (val > kMaxProbeRealFrames)
				return kMaxProbeRealFrames;
		}
		if (val == 0)
			return kDefaultProbeRealFrames;
		return static_cast<uint32_t>(std::clamp<uint64_t>(val, 1u, kMaxProbeRealFrames));
	}

	inline uint32_t ParseProbeFramesEnv(std::wstring_view raw) noexcept
	{
		char buf[32]{};
		size_t n = 0;
		for (wchar_t ch : raw)
		{
			if (ch < 0 || ch > 127)
				return kDefaultProbeRealFrames;
			if (n + 1 >= sizeof(buf))
				break;
			buf[n++] = static_cast<char>(ch);
		}
		return ParseProbeFramesEnv(std::string_view(buf, n));
	}

	struct ProbeEvent
	{
		uint64_t tUs = 0;
		EventKind kind = EventKind::Exec;
		uint64_t queue = 0;
		QueueType queueType = QueueType::Unknown;
		uint64_t fence = 0;
		uint64_t value = 0;
		uint64_t completedValue = 0;
		uint32_t listCount = 0;
		uint32_t evalIndex = 0;
		uint32_t evalCount = 0;
		QueueType cmdListType = QueueType::Unknown;
		uint8_t fgIndexCount = 0;
		std::array<uint32_t, 8> fgIndices{};
		uint32_t tid = 0;                // Exec: the submitting thread
		std::array<char, 24> module{};   // Exec: the module that called, without its folder
	};

	struct WindowState
	{
		uint32_t warmupTarget = kDefaultWarmupRealFrames;
		uint32_t captureFrames = kDefaultProbeRealFrames;
		uint32_t maxLines = kMaxProbeLines;
		uint32_t warmupSeen = 0;
		uint32_t capturedFrames = 0;
		uint32_t linesEmitted = 0;
		bool active = false;
		bool done = false;

		// Another window of the same length
		void Restart() noexcept
		{
			warmupSeen = capturedFrames = linesEmitted = 0;
			active = done = false;
		}

		enum class Transition : uint8_t
		{
			None = 0,
			Started = 1,
			Finished = 2,
		};

		void Configure(uint32_t targetFrames,
			uint32_t warmup = kDefaultWarmupRealFrames,
			uint32_t lineCap = kMaxProbeLines) noexcept
		{
			warmupTarget = warmup;
			captureFrames = std::clamp(targetFrames, 1u, kMaxProbeRealFrames);
			maxLines = (lineCap == 0u) ? kMaxProbeLines : lineCap;
		}

		// Called once at the beginning of each real frame (e.g. frameIndex == 1).
		Transition OnRealFrameStart() noexcept
		{
			if (done)
				return Transition::None;
			if (!active)
			{
				if (warmupSeen < warmupTarget)
				{
					++warmupSeen;
					return Transition::None;
				}
				active = true;
				capturedFrames = 1u;
				return Transition::Started;
			}
			if (capturedFrames >= captureFrames)
			{
				active = false;
				done = true;
				return Transition::Finished;
			}
			++capturedFrames;
			return Transition::None;
		}

		// Consumes one output line if active and under the cap.
		// Sets outHitCap=true on the transition that reaches maxLines.
		bool TryConsumeLine(bool& outHitCap) noexcept
		{
			outHitCap = false;
			if (!active || done)
				return false;
			if (linesEmitted >= maxLines)
			{
				active = false;
				done = true;
				outHitCap = true;
				return false;
			}
			++linesEmitted;
			if (linesEmitted >= maxLines)
			{
				active = false;
				done = true;
				outHitCap = true;
			}
			return true;
		}
	};

	struct Summary
	{
		Pattern pattern = Pattern::Unknown;
		uint64_t gameQ = 0;
		uint64_t fgQ = 0;
		uint64_t fenceA = 0;
		uint64_t fenceB = 0;
		bool bAfterLastEval = false;
		bool bPerEval = false;
		bool gameWaitsB = false;
		bool sameQueue = false;
		uint32_t frames = 0;
		uint32_t fgEvalExecs = 0;
		uint32_t bSignalsPerEval = 0;
		uint32_t bGameWaitsPerEval = 0;
		uint32_t bCpuWaitsPerEval = 0;
		bool isHost = false;
		bool hasPresent = false;
		// The queue the host says the game renders on, 0 if nobody said. gameQ and fgQ above go by what a queue does: fgQ runs the
		// frame generation, gameQ waits for it. When the frame generation runs on the game's own queue, gameQ is another one, the one
		// that presents.
		uint64_t knownGameQ = 0;

		bool FgOnGameQueue() const noexcept { return knownGameQ != 0 && knownGameQ == fgQ; }
	};

	inline Summary Classify(const ProbeEvent* events, size_t count,
		uint32_t frames, bool isHost, bool hasPresent) noexcept
	{
		Summary out{};
		out.frames = frames;
		out.isHost = isHost;
		out.hasPresent = hasPresent;

		if (!events || count == 0)
			return out;

		struct QueueStats
		{
			uint64_t q = 0;
			QueueType qt = QueueType::Unknown;
			uint32_t fgExecs = 0;
			uint32_t nonFgExecs = 0;
			uint32_t totalEvents = 0;
		};
		std::array<QueueStats, 16> queues{};
		size_t numQueues = 0;

		auto findOrAddQueue = [&](uint64_t q, QueueType qt) noexcept -> QueueStats* {
			if (q == 0)
				return nullptr;
			for (size_t i = 0; i < numQueues; ++i)
			{
				if (queues[i].q == q)
				{
					if (queues[i].qt == QueueType::Unknown && qt != QueueType::Unknown)
						queues[i].qt = qt;
					return &queues[i];
				}
			}
			if (numQueues < queues.size())
			{
				queues[numQueues] = { q, qt, 0, 0, 0 };
				return &queues[numQueues++];
			}
			return nullptr;
		};

		for (size_t i = 0; i < count; ++i)
		{
			const auto& e = events[i];
			if (e.queue == 0)
				continue;
			QueueStats* qs = findOrAddQueue(e.queue, e.queueType);
			if (!qs)
				continue;
			++qs->totalEvents;
			if (e.kind == EventKind::Exec)
			{
				if (e.fgIndexCount > 0)
					++qs->fgExecs;
				else
					++qs->nonFgExecs;
			}
		}

		// 1. Identify fg_q: queue executing the most FG-tagged command lists.
		uint32_t bestFgExecs = 0;
		for (size_t i = 0; i < numQueues; ++i)
		{
			if (queues[i].fgExecs > bestFgExecs)
			{
				bestFgExecs = queues[i].fgExecs;
				out.fgQ = queues[i].q;
			}
		}
		if (out.fgQ == 0)
		{
			out.pattern = Pattern::Unknown;
			return out;
		}

		// 2. Identify game_q: prefer another queue that signals a fence waited on by fg_q,
		//    otherwise another queue (preferring DIRECT) with activity; if none, same_queue.
		struct FencePairScore
		{
			uint64_t otherQ = 0;
			uint64_t fence = 0;
			uint32_t matches = 0;
		};
		std::array<FencePairScore, 32> aScores{};
		size_t numAScores = 0;

		auto bumpAScore = [&](uint64_t otherQ, uint64_t fence) noexcept {
			for (size_t i = 0; i < numAScores; ++i)
			{
				if (aScores[i].otherQ == otherQ && aScores[i].fence == fence)
				{
					++aScores[i].matches;
					return;
				}
			}
			if (numAScores < aScores.size())
				aScores[numAScores++] = { otherQ, fence, 1u };
		};

		for (size_t i = 0; i < count; ++i)
		{
			const auto& sig = events[i];
			if (sig.kind != EventKind::Signal || sig.queue == 0 || sig.queue == out.fgQ || sig.fence == 0)
				continue;
			for (size_t j = i + 1; j < count; ++j)
			{
				const auto& wt = events[j];
				if (wt.kind == EventKind::Wait && wt.queue == out.fgQ && wt.fence == sig.fence && wt.value == sig.value)
				{
					bumpAScore(sig.queue, sig.fence);
					break;
				}
			}
		}

		uint32_t bestAScore = 0;
		for (size_t i = 0; i < numAScores; ++i)
		{
			if (aScores[i].matches > bestAScore)
			{
				bestAScore = aScores[i].matches;
				out.gameQ = aScores[i].otherQ;
				out.fenceA = aScores[i].fence;
			}
		}

		if (out.gameQ == 0)
		{
			// Fallback: another queue with non-FG execs or events (preferring DIRECT).
			int bestRank = -1;
			uint32_t bestEvents = 0;
			for (size_t i = 0; i < numQueues; ++i)
			{
				if (queues[i].q == out.fgQ)
					continue;
				const int rank = (queues[i].qt == QueueType::Direct) ? 3
					: (queues[i].qt == QueueType::Compute) ? 2 : 1;
				if (rank > bestRank || (rank == bestRank && queues[i].totalEvents > bestEvents))
				{
					bestRank = rank;
					bestEvents = queues[i].totalEvents;
					out.gameQ = queues[i].q;
				}
			}
		}

		if (out.gameQ == 0)
		{
			// Only fg_q was observed: game and FG share the same queue.
			out.gameQ = out.fgQ;
			out.sameQueue = true;
			out.pattern = Pattern::Other;
			return out;
		}

		// 3. Identify fence_b (fg_q signals after an fg exec) and whether game_q waits on it.
		struct FenceBScore
		{
			uint64_t fence = 0;
			uint32_t fgSignals = 0;
			uint32_t gameWaits = 0;
		};
		std::array<FenceBScore, 16> bScores{};
		size_t numBScores = 0;

		auto findOrAddB = [&](uint64_t fence) noexcept -> FenceBScore* {
			for (size_t i = 0; i < numBScores; ++i)
			{
				if (bScores[i].fence == fence)
					return &bScores[i];
			}
			if (numBScores < bScores.size())
			{
				bScores[numBScores] = { fence, 0, 0 };
				return &bScores[numBScores++];
			}
			return nullptr;
		};

		bool seenAnyFgExec = false;
		for (size_t i = 0; i < count; ++i)
		{
			const auto& e = events[i];
			if (e.kind == EventKind::Exec && e.queue == out.fgQ && e.fgIndexCount > 0)
			{
				seenAnyFgExec = true;
				continue;
			}
			if (!seenAnyFgExec)
				continue;
			if (e.kind == EventKind::Signal && e.queue == out.fgQ && e.fence != 0)
			{
				FenceBScore* bs = findOrAddB(e.fence);
				if (!bs)
					continue;
				++bs->fgSignals;
				for (size_t j = i + 1; j < count; ++j)
				{
					const auto& wt = events[j];
					if (wt.kind == EventKind::Wait && wt.queue == out.gameQ && wt.fence == e.fence && wt.value == e.value)
					{
						++bs->gameWaits;
						break;
					}
				}
			}
		}

		uint32_t bestBWaits = 0;
		uint32_t bestBSignals = 0;
		for (size_t i = 0; i < numBScores; ++i)
		{
			if (bScores[i].gameWaits > bestBWaits ||
				(bScores[i].gameWaits == bestBWaits && bScores[i].fgSignals > bestBSignals))
			{
				bestBWaits = bScores[i].gameWaits;
				bestBSignals = bScores[i].fgSignals;
				out.fenceB = bScores[i].fence;
				out.gameWaitsB = (bScores[i].gameWaits > 0);
			}
		}

		// 4. Determine b_after_last_eval and per-eval fence_b telemetry across FG bursts.
		//    A burst starts when fg_q waits on fence_a OR executes an fg list containing frameIndex == 1
		//    after the previous burst already had an fg exec.
		if (out.fenceB != 0)
		{
			uint32_t burstsWithB = 0;
			uint32_t burstsBAfterLast = 0;
			uint32_t burstsBEarly = 0;
			uint32_t burstsMultiEval = 0;
			uint32_t burstsPerEvalSerial = 0;

			auto hasIndex1 = [](const ProbeEvent& e) noexcept {
				for (uint8_t k = 0; k < e.fgIndexCount && k < e.fgIndices.size(); ++k)
				{
					if (e.fgIndices[k] == 1u)
						return true;
				}
				return false;
			};

			// Each FG exec owns only the events before the next exec or burst boundary.
			uint32_t burstEvalCount = 0;
			uint32_t matchedGameWaits = 0;
			uint64_t sigBVal = 0;
			bool hasSigB = false;
			bool sawGameWait = false;
			bool sawCpuWait = false;

			size_t firstFgPos = count;
			size_t lastFgPos = count;
			size_t firstSigBPos = count;

			auto flushBurst = [&]() noexcept {
				if (firstFgPos < count && firstSigBPos < count)
				{
					++burstsWithB;
					if (firstSigBPos > lastFgPos)
						++burstsBAfterLast;
					else
						++burstsBEarly;
				}
				if (burstEvalCount >= 2u)
				{
					++burstsMultiEval;
					if (matchedGameWaits == burstEvalCount)
						++burstsPerEvalSerial;
				}
				burstEvalCount = 0;
				matchedGameWaits = 0;
				hasSigB = false;
				firstFgPos = count;
				lastFgPos = count;
				firstSigBPos = count;
			};

			for (size_t i = 0; i < count; ++i)
			{
				const auto& e = events[i];
				if (out.fenceA != 0 && e.kind == EventKind::Wait && e.queue == out.fgQ && e.fence == out.fenceA)
				{
					if (firstFgPos < count)
						flushBurst();
					continue;
				}
				if (e.kind == EventKind::Exec && e.queue == out.fgQ && e.fgIndexCount > 0)
				{
					if (firstFgPos < count && hasIndex1(e))
						flushBurst();
					if (firstFgPos == count)
						firstFgPos = i;
					lastFgPos = i;
					++burstEvalCount;
					++out.fgEvalExecs;
					hasSigB = false;
					sawGameWait = false;
					sawCpuWait = false;
					continue;
				}
				if (firstFgPos == count || e.fence != out.fenceB)
					continue;
				if (e.kind == EventKind::Signal && e.queue == out.fgQ && !hasSigB)
				{
					if (firstSigBPos == count)
						firstSigBPos = i;
					sigBVal = e.value;
					hasSigB = true;
					++out.bSignalsPerEval;
				}
				if (!hasSigB || e.value != sigBVal)
					continue;
				if (e.kind == EventKind::Wait && e.queue == out.gameQ && !sawGameWait)
				{
					sawGameWait = true;
					++matchedGameWaits;
					++out.bGameWaitsPerEval;
				}
				if (e.kind == EventKind::CpuWait && !sawCpuWait)
				{
					sawCpuWait = true;
					++out.bCpuWaitsPerEval;
				}
			}
			flushBurst();

			out.bAfterLastEval = (burstsWithB > 0 && burstsBAfterLast > 0 && burstsBEarly == 0);
			out.bPerEval = (burstsMultiEval > 0 && burstsPerEvalSerial == burstsMultiEval);
		}

		// 5. Final pattern classification.
		if (out.fenceA != 0 && out.fenceB != 0 && out.gameWaitsB && out.bAfterLastEval)
			out.pattern = Pattern::ABSerial;
		else if (out.fenceA != 0 && out.fenceB != 0 && out.gameWaitsB && out.bPerEval)
			out.pattern = Pattern::ABPerEvalSerial;
		else if (out.fenceA == 0 && out.fenceB == 0)
			out.pattern = Pattern::Unknown;
		else
			out.pattern = Pattern::Other;

		return out;
	}

	inline std::string FormatQueueDescJson(
		uint64_t tUs, uint64_t q, QueueType qt, int32_t priority, uint32_t nodeMask, bool isGame)
	{
		char buf[320]{};
		std::snprintf(buf, sizeof(buf),
			"queue_probe {\"t_us\":%" PRIu64 ",\"ev\":\"queue_desc\",\"q\":\"0x%" PRIx64
			"\",\"qt\":\"%s\",\"priority\":%d,\"node_mask\":%u,\"game_q\":%s}",
			tUs, q, QueueTypeName(qt), priority, nodeMask, isGame ? "true" : "false");
		return std::string(buf);
	}

	inline std::string FormatEventJson(const ProbeEvent& e)
	{
		char buf[384]{};
		switch (e.kind)
		{
		case EventKind::Exec:
		{
			int pos = std::snprintf(buf, sizeof(buf),
				"queue_probe {\"t_us\":%" PRIu64 ",\"ev\":\"exec\",\"q\":\"0x%" PRIx64
				"\",\"qt\":\"%s\",\"n\":%u",
				e.tUs, e.queue, QueueTypeName(e.queueType), e.listCount);
			if (pos > 0 && static_cast<size_t>(pos) < sizeof(buf) && e.fgIndexCount > 0)
			{
				pos += std::snprintf(buf + pos, sizeof(buf) - static_cast<size_t>(pos), ",\"fg\":[");
				const uint8_t n = static_cast<uint8_t>(std::min<size_t>(e.fgIndexCount, e.fgIndices.size()));
				for (uint8_t i = 0; i < n && pos > 0 && static_cast<size_t>(pos) < sizeof(buf); ++i)
				{
					pos += std::snprintf(buf + pos, sizeof(buf) - static_cast<size_t>(pos),
						"%s%u", i == 0 ? "" : ",", e.fgIndices[i]);
				}
				if (pos > 0 && static_cast<size_t>(pos) < sizeof(buf))
					pos += std::snprintf(buf + pos, sizeof(buf) - static_cast<size_t>(pos), "]");
			}
			if (pos > 0 && static_cast<size_t>(pos) < sizeof(buf) && e.tid != 0u)
				pos += std::snprintf(buf + pos, sizeof(buf) - static_cast<size_t>(pos), ",\"tid\":%u,\"mod\":\"%s\"", e.tid, e.module.data());
			if (pos > 0 && static_cast<size_t>(pos) < sizeof(buf))
				std::snprintf(buf + pos, sizeof(buf) - static_cast<size_t>(pos), "}");
			return std::string(buf);
		}
		case EventKind::Signal:
		case EventKind::Wait:
		case EventKind::CpuSignal:
			std::snprintf(buf, sizeof(buf),
				"queue_probe {\"t_us\":%" PRIu64 ",\"ev\":\"%s\",\"q\":\"0x%" PRIx64
				"\",\"qt\":\"%s\",\"f\":\"0x%" PRIx64 "\",\"v\":%" PRIu64 "}",
				e.tUs, EventKindName(e.kind), e.queue, QueueTypeName(e.queueType), e.fence, e.value);
			return std::string(buf);
		case EventKind::CpuWait:
			std::snprintf(buf, sizeof(buf),
				"queue_probe {\"t_us\":%" PRIu64 ",\"ev\":\"cpu_wait\",\"q\":\"0x%" PRIx64
				"\",\"qt\":\"%s\",\"f\":\"0x%" PRIx64 "\",\"v\":%" PRIu64 ",\"done\":%" PRIu64 "}",
				e.tUs, e.queue, QueueTypeName(e.queueType), e.fence, e.value, e.completedValue);
			return std::string(buf);
		case EventKind::EvalStart:
		case EventKind::EvalEnd:
			std::snprintf(buf, sizeof(buf),
				"queue_probe {\"t_us\":%" PRIu64 ",\"ev\":\"eval\",\"phase\":\"%s\",\"q\":\"0x%" PRIx64
				"\",\"qt\":\"%s\",\"i\":%u,\"n\":%u,\"cl_type\":\"%s\"}",
				e.tUs, (e.kind == EventKind::EvalEnd) ? "end" : "start",
				e.queue, QueueTypeName(e.queueType), e.evalIndex, e.evalCount, QueueTypeName(e.cmdListType));
			return std::string(buf);
		case EventKind::Present:
			std::snprintf(buf, sizeof(buf),
				"queue_probe {\"t_us\":%" PRIu64 ",\"ev\":\"present\",\"q\":\"0x%" PRIx64
				"\",\"qt\":\"%s\"}",
				e.tUs, e.queue, QueueTypeName(e.queueType));
			return std::string(buf);
		default:
			return {};
		}
	}

	inline std::string FormatDoneJson(uint32_t lines)
	{
		char buf[128]{};
		std::snprintf(buf, sizeof(buf), "queue_probe {\"state\":\"done\",\"lines\":%u}", lines);
		return std::string(buf);
	}

	inline std::string FormatInstallingJson(bool unwrappedNative)
	{
		return unwrappedNative
			? std::string("queue_probe {\"state\":\"installing\",\"device\":\"native\"}")
			: std::string("queue_probe {\"state\":\"installing\",\"device\":\"wrapped\"}");
	}

	template <typename DeviceT>
	struct ProbeInstallTarget
	{
		DeviceT* device = nullptr;
		bool unwrappedNative = false;
	};

	// Unwrap first and select only the unwrapped native device when available so CreateCommandQueue is
	// never invoked on a hooked/wrapped device wrapper (e.g. Streamline/OptiScaler).
	template <typename DeviceT, typename UnwrapFn>
	inline ProbeInstallTarget<DeviceT> ResolveProbeInstallTarget(
		DeviceT* inputDevice, UnwrapFn&& unwrapFn) noexcept
	{
		if (!inputDevice)
			return {};
		DeviceT* const nativeDev = unwrapFn(inputDevice);
		if (nativeDev && nativeDev != inputDevice)
			return { nativeDev, true };
		return { inputDevice, false };
	}

	// Orchestrates unwrap -> installing log -> single-target patch (never double-patching wrapped + native).
	template <typename DeviceT, typename UnwrapFn, typename OnInstallingFn, typename PatchDeviceFn>
	inline bool RunProbeDeviceInstall(
		DeviceT* inputDevice,
		UnwrapFn&& unwrapFn,
		OnInstallingFn&& onInstalling,
		PatchDeviceFn&& patchDevice) noexcept
	{
		const ProbeInstallTarget<DeviceT> target = ResolveProbeInstallTarget(inputDevice, unwrapFn);
		if (!target.device)
			return false;
		onInstalling(target.unwrappedNative);
		return patchDevice(target.device);
	}

	inline std::string FormatSummaryJson(const Summary& s, const char* hostTagValidityJson = nullptr)
	{
		char buf[768]{};
		int pos = std::snprintf(buf, sizeof(buf),
			"queue_probe_summary {\"pattern\":\"%s\",\"game_q\":\"0x%" PRIx64
			"\",\"fg_q\":\"0x%" PRIx64 "\",\"fence_a\":\"0x%" PRIx64 "\",\"fence_b\":\"0x%" PRIx64
			"\",\"b_after_last_eval\":%s,\"b_per_eval\":%s,\"game_waits_b\":%s,\"same_queue\":%s,\"frames\":%u",
			PatternName(s.pattern), s.gameQ, s.fgQ, s.fenceA, s.fenceB,
			s.bAfterLastEval ? "true" : "false",
			s.bPerEval ? "true" : "false",
			s.gameWaitsB ? "true" : "false",
			s.sameQueue ? "true" : "false",
			s.frames);
		if (s.fgEvalExecs > 0 && pos > 0 && static_cast<size_t>(pos) < sizeof(buf))
		{
			pos += std::snprintf(buf + pos, sizeof(buf) - static_cast<size_t>(pos),
				",\"eval_sync\":{\"execs\":%u,\"sig_b\":%u,\"wait_b\":%u,\"cpu_wait_b\":%u}",
				s.fgEvalExecs, s.bSignalsPerEval, s.bGameWaitsPerEval, s.bCpuWaitsPerEval);
		}
		if (s.knownGameQ != 0 && pos > 0 && static_cast<size_t>(pos) < sizeof(buf))
			pos += std::snprintf(buf + pos, sizeof(buf) - static_cast<size_t>(pos), ",\"known_game_q\":\"0x%" PRIx64 "\",\"fg_on_game_queue\":%s",
				s.knownGameQ, s.FgOnGameQueue() ? "true" : "false");
		if (s.isHost && pos > 0 && static_cast<size_t>(pos) < sizeof(buf))
			pos += std::snprintf(buf + pos, sizeof(buf) - static_cast<size_t>(pos), ",\"host\":true");
		if (!s.hasPresent && pos > 0 && static_cast<size_t>(pos) < sizeof(buf))
			pos += std::snprintf(buf + pos, sizeof(buf) - static_cast<size_t>(pos), ",\"present\":\"n/a\"");
		if (s.isHost && hostTagValidityJson && hostTagValidityJson[0] != '\0' &&
			pos > 0 && static_cast<size_t>(pos) < sizeof(buf))
			pos += std::snprintf(buf + pos, sizeof(buf) - static_cast<size_t>(pos), ",\"tag_validity\":%s", hostTagValidityJson);
		if (pos > 0 && static_cast<size_t>(pos) < sizeof(buf))
			std::snprintf(buf + pos, sizeof(buf) - static_cast<size_t>(pos), "}");
		return std::string(buf);
	}
} // namespace QueueProbePolicy
