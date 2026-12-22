// SPDX-License-Identifier: GPL-3.0-or-later
//
// P1-B (W3): Unit & 100,000-sequence fuzz test for xvk_waits::BarrierSkipper.

#include "PerfOptions.h"
#include "vulkan/BarrierSkipper.h"

#include <cstdio>
#include <random>
#include <vector>

namespace
{
int gChecks = 0;
int gFailures = 0;

void Check(bool ok, const char* msg)
{
	++gChecks;
	if (!ok)
	{
		++gFailures;
		if (gFailures <= 10)
			std::fprintf(stderr, "FAIL: %s\n", msg);
	}
}
} // namespace

int main()
{
	using xvk_waits::BarrierSkipper;
	using xvk_waits::Memory;

	const int kHeapA = 1;
	const int kHeapB = 2;

	// 1. Fuzz 100,000 random pass/barrier/unknown sequences including overlapping heap aliases.
	{
		std::mt19937 rng(0x57330001u);
		uint32_t totalDeferred = 0u;
		uint32_t totalSkipped = 0u;

		for (uint32_t seq = 0; seq < 100000u; ++seq)
		{
			BarrierSkipper sk;
			sk.Begin(true);

			// Reference tracker: barrierEpoch increments when a barrier is requested;
			// emittedEpoch increments when a barrier is actually emitted.
			uint32_t reqEpoch = 0u;
			uint32_t emitEpoch = 0u;

			struct HistoryEntry
			{
				Memory mem;
				uint32_t lastReqEpoch;
				uint32_t lastEmitEpoch;
			};
			std::vector<HistoryEntry> history;

			const uint32_t steps = 4u + (rng() % 16u);
			for (uint32_t s = 0; s < steps; ++s)
			{
				const uint32_t op = rng() % 10u;
				if (op < 3u)
				{
					// Request a deferrable barrier.
					++reqEpoch;
					if (!sk.Defer())
					{
						emitEpoch = reqEpoch;
						sk.Recorded();
					}
				}
				else if (op == 3u)
				{
					// Unknown op (copy/clear/external): settle + emit + Unknown().
					if (sk.pending)
					{
						emitEpoch = reqEpoch;
						sk.Recorded();
					}
					sk.Unknown();
					history.clear();
				}
				else
				{
					// Dispatch touching 1..4 random resources (dedicated or overlapping heap).
					const uint32_t n = 1u + (rng() % 4u);
					std::vector<Memory> pass;
					pass.reserve(n);
					for (uint32_t i = 0; i < n; ++i)
					{
						Memory m{};
						const bool placed = (rng() % 3u) == 0u;
						if (placed)
						{
							m.handle = 100u + (rng() % 8u);
							m.heap = (rng() % 2u) ? static_cast<const void*>(&kHeapA) : static_cast<const void*>(&kHeapB);
							m.offset = (rng() % 4u) * 256u;
							m.size = (1u + (rng() % 2u)) * 256u;
						}
						else
						{
							m.handle = 1u + (rng() % 10u);
						}
						m.write = (rng() % 2u) != 0u;
						pass.push_back(m);
					}

					if (sk.Needed(pass))
					{
						emitEpoch = reqEpoch;
						sk.Recorded();
					}

					// Every conflicting prior pass that had a barrier requested after it
					// MUST also have had a barrier emitted before this pass.
					for (const auto& h : history)
					{
						for (const auto& cur : pass)
						{
							if (BarrierSkipper::Shares(h.mem, cur) && h.lastReqEpoch < reqEpoch)
							{
								Check(h.lastEmitEpoch < emitEpoch, "missing barrier between conflicting passes");
							}
						}
					}

					sk.Add(pass);
					for (const auto& cur : pass)
						history.push_back({ cur, reqEpoch, emitEpoch });
				}
			}

			// Close() must settle any pending barrier.
			if (sk.pending)
			{
				emitEpoch = reqEpoch;
				sk.Recorded();
			}
			Check(!sk.pending, "pending barrier remained after Close()");
			totalDeferred += sk.asked;
			totalSkipped += sk.skipped;
		}
		Check(totalDeferred > 0u, "fuzz actually deferred barriers");
		Check(totalSkipped > 0u, "fuzz actually skipped waits for independent passes");
	}

	// 2. P1-B §2.3: Barrier mask widening preserves original bits and adds compute/transfer + storage/sampled/uniform.
	{
		xvk_waits::BarrierMasks narrow{};
		narrow.srcStage = xvk_waits::kWidenStageAllTransfer;
		narrow.dstStage = xvk_waits::kWidenStageCompute;
		narrow.srcAccess = xvk_waits::kWidenAccessTransferWrite;
		narrow.dstAccess = xvk_waits::kWidenAccessShaderSampledRead;
		const auto wide = xvk_waits::WidenBarrierMasks(narrow);
		// Literal values from vulkan_core.h: comparing the constants with themselves would hide a wrong bit.
		Check(wide.srcStage == 0x1800ull && wide.dstStage == 0x1800ull, "stage bits are the Vulkan ones");
		Check(wide.srcAccess == 0x400001000ull, "srcAccess is STORAGE_WRITE | TRANSFER_WRITE");
		Check(wide.dstAccess == 0x700001808ull, "dstAccess is SAMPLED/STORAGE/UNIFORM/TRANSFER");
		Check((wide.srcStage & xvk_waits::kWidenStageCompute) != 0, "widened srcStage has COMPUTE");
		Check((wide.srcStage & xvk_waits::kWidenStageAllTransfer) != 0, "widened srcStage has ALL_TRANSFER");
		Check((wide.dstStage & xvk_waits::kWidenStageCompute) != 0, "widened dstStage has COMPUTE");
		Check((wide.dstStage & xvk_waits::kWidenStageAllTransfer) != 0, "widened dstStage has ALL_TRANSFER");
		Check((wide.srcAccess & xvk_waits::kWidenAccessShaderStorageWrite) != 0, "widened srcAccess has SHADER_STORAGE_WRITE");
		Check((wide.srcAccess & xvk_waits::kWidenAccessTransferWrite) != 0, "widened srcAccess has TRANSFER_WRITE");
		Check((wide.dstAccess & xvk_waits::kWidenAccessShaderStorageRead) != 0, "widened dstAccess has SHADER_STORAGE_READ");
		Check((wide.dstAccess & xvk_waits::kWidenAccessShaderStorageWrite) != 0, "widened dstAccess has SHADER_STORAGE_WRITE");
		Check((wide.dstAccess & xvk_waits::kWidenAccessShaderSampledRead) != 0, "widened dstAccess has SHADER_SAMPLED_READ");
		Check((wide.dstAccess & xvk_waits::kWidenAccessUniformRead) != 0, "widened dstAccess has UNIFORM_READ");
		Check((wide.dstAccess & xvk_waits::kWidenAccessTransferRead) != 0, "widened dstAccess has TRANSFER_READ");
		Check((wide.dstAccess & xvk_waits::kWidenAccessTransferWrite) != 0, "widened dstAccess has TRANSFER_WRITE");
	}

	// 3. Close() with a pending barrier settles cleanly and clears pending flag.
	{
		BarrierSkipper sk;
		sk.Begin(true);
		sk.Recorded();
		std::vector<Memory> p1 = { { 1u, nullptr, 0u, 0u, true } };
		sk.Add(p1);
		Check(sk.Defer(), "barrier deferred after known write");
		Check(sk.pending, "pending is true before Close()");
		if (sk.pending)
			sk.Recorded();
		Check(!sk.pending, "pending cleared by Close() settle");
	}

	// 4. Recommended settings and the environment switches.
	{
		xefg_perf::PerfOptions o{ 0, false, false, false, false, false, false };
		xefg_perf::ApplyRecommended(o);
		Check(o == xefg_perf::PerfOptions{ 2, true, true, true, false, true, true }, "Recommended turns on all but the DX12 composition");
		Check(!o.columnSplat, "Recommended does not enable columnSplat");
		Check(xefg_perf::ParseSwitch(L"0") == 0 && xefg_perf::ParseSwitch(L"off") == 0, "switch off");
		Check(xefg_perf::ParseSwitch(L"1") == 1 && xefg_perf::ParseSwitch(L"true") == 1, "switch on");
		Check(xefg_perf::ParseSwitch(L"") == -1 && xefg_perf::ParseSwitch(L"2") == -1, "switch not understood");
	}

	std::printf("barrier_skipper_test: %d checks, %d failed\n", gChecks, gFailures);
	return gFailures ? 1 : 0;
}
