// SPDX-License-Identifier: GPL-3.0-or-later
//
// P1-B (W3): Unit & 100,000-sequence fuzz test for xvk_waits::BarrierSkipper.

#include "PerfOptions.h"
#include "vulkan/BarrierSkipper.h"

#include <cstdio>
#include <cstring>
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

	// 4. What the menu's three buttons set, and the environment switches.
	{
		using xefg_perf::Preset;
		const auto of = [](const char* key, Preset p) { const auto* s = xefg_perf::Find(key); return s ? s->For(p) : -7; };
		const auto normal = [&](const char* key) { return of(key, Preset::Default); };
		Check(normal("Overlap") == 2 && normal("RewrittenWarp") == 1 && normal("RewrittenWarpD3D12") == 1 && normal("OpticalCompose") == 1 &&
			normal("SkipWaits") == 1 && normal("FastNetworks") == 1, "Default Settings turns on what the recommended settings did");
		Check(normal("OpticalComposeD3D12") == 0, "but not the DX12 composition");
		Check(normal("ColumnSplat") == 0 && normal("ColumnSplatD3D12") == 0, "nor the faster splat, which changes the picture");
		for (const xefg_perf::Setting& s : xefg_perf::kSettings)
		{
			Check(xefg_perf::Find(s.key) == &s, "each setting is there once");
			// Nothing is on in Default and off in another one: those two only add
			for (const Preset p : { Preset::Performance, Preset::Quality })
				Check(s.For(p) == xefg_perf::kKeep || s.For(p) >= s.normal, "the other two only add to Default Settings");
			Check(s.normal >= s.own, "Default Settings turns nothing off that is on by itself");
			Check(s.speed == nullptr || std::strncmp(s.speed, "Performance: ", 13) == 0, "the line about the frame rate");
		}
		// What one needs comes with it
		for (const Preset p : { Preset::Default, Preset::Performance, Preset::Quality })
		{
			Check(of("ColumnSplatD3D12", p) == 0 || of("OpticalComposeD3D12", p) == 1, "the faster splat needs the composition");
			Check(of("ColumnSplat", p) == 0 || (of("OpticalCompose", p) == 1 && of("RewrittenWarp", p) == 1), "on Vulkan too");
			// The curve is in Default Settings, too: Cleaner UI turns the composition on for itself there, and without either it does nothing
			Check(of("SharpMotion", p) == 0 || of("OpticalComposeD3D12", p) == 1, "Sharper motion, too");
			Check(of("CurvedFrames", p) == 1 && (of("OpticalComposeD3D12", p) == 1 || (of("HudTierMode", p) == 0 && of("HudTier4Auto", p) == 1)), "and the curve, which is in all three");
			Check(of("UNetScale", p) == 0 || (of("Model16UNet", p) == 1 && of("CudaChain", p) == 1), "the smaller U-Net for model 16");
			Check(of("Model16UNet", p) == 1, "the same picture in less time");
			Check(of("StillShadows", p) == 0 || (of("SharpMotion", p) == 1 && of("CleanTrails", p) == 1), "shadows that stand still are worse without both of these");
			Check(of("ColumnSplatD3D12", p) == 0 || of("SharpMotion", p) == 0, "either the faster splat or the finer one");
			for (const char* key : { "FineFlow", "GhostClamp", "GhostBuster", "UiTransitionCooldown", "HudPanels", "MvEdgeFixMode", "OverlapPacing" })
				Check(of(key, p) == 0, "what is in none of the three");
		}
		Check(of("UNetScale", Preset::Performance) == 1, "3/4, not 1/2");
		for (const Preset p : { Preset::Default, Preset::Performance, Preset::Quality })
			Check(of("ComposeIntoOutput", p) == 1 && of("MfgDirectOutput", p) == 0, "the mod writes the game's picture itself, XeFG doesn't");
		Check(xefg_perf::WaitsForStart("SharpMotion", true) && !xefg_perf::WaitsForStart("SharpMotion", false) && xefg_perf::WaitsForStart("NvDlss", false) &&
			!xefg_perf::WaitsForStart("HudPanels", true), "what waits for the game's next start");
		Check(xefg_perf::ParseSwitch(L"0") == 0 && xefg_perf::ParseSwitch(L"off") == 0, "switch off");
		Check(xefg_perf::ParseSwitch(L"1") == 1 && xefg_perf::ParseSwitch(L"true") == 1, "switch on");
		Check(xefg_perf::ParseSwitch(L"") == -1 && xefg_perf::ParseSwitch(L"2") == -1, "switch not understood");
	}

	// 5. A barrier asked for with nothing recorded since the last one is left out (Settled). By places in the command buffer: between two passes that
	// share memory, with a barrier asked for in between, there is one that was recorded.
	{
		std::mt19937 rng(0x57330005u);
		uint32_t leftOut = 0u;
		for (uint32_t seq = 0; seq < 100000u; ++seq)
		{
			struct Pass { std::vector<Memory> uses; uint32_t at; };
			std::vector<Pass> passes;
			std::vector<uint32_t> asked, recorded;
			BarrierSkipper sk;
			sk.Begin(true);
			const auto settle = [&](uint32_t at) { if (sk.pending) { recorded.push_back(at); sk.Recorded(); } };
			const auto between = [](const std::vector<uint32_t>& all, uint32_t from, uint32_t to) {
				for (uint32_t at : all)
					if (at > from && at < to)
						return true;
				return false;
			};
			const uint32_t steps = 6u + (rng() % 18u);
			for (uint32_t s = 1u; s <= steps; ++s)
			{
				const uint32_t at = s * 2u, op = rng() % 10u; // what has to be settled before a pass is recorded at at - 1
				if (op < 5u)
				{
					asked.push_back(at);
					if (sk.Settled())
						++leftOut;
					else if (!sk.Defer())
					{
						recorded.push_back(at);
						sk.Recorded();
					}
					continue;
				}
				Pass pass{ {}, at };
				for (uint32_t i = 0u, n = 1u + rng() % 3u; i < n; ++i)
					pass.uses.push_back({ 1u + rng() % 6u, nullptr, 0u, 0u, (rng() % 2u) != 0u });
				const bool launch = op == 5u; // a kernel, whose memory the skipper isn't told
				if (launch || sk.Needed(pass.uses))
					settle(at - 1u);
				for (const Pass& before : passes)
					for (const Memory& a : before.uses)
						for (const Memory& b : pass.uses)
							if (BarrierSkipper::Shares(a, b) && between(asked, before.at, at))
								Check(between(recorded, before.at, at), "a barrier that was needed is left out");
				if (launch)
					sk.Unknown();
				else
					sk.Add(pass.uses);
				passes.push_back(std::move(pass));
			}
		}
		Check(leftOut > 0u, "some barriers had nothing to wait for");

		BarrierSkipper sk;
		sk.Begin(true);
		Check(!sk.Settled(), "at the start of a list nothing is known");
		sk.Recorded();
		Check(sk.Settled(), "behind a barrier there is nothing to wait for");
		sk.Add({ { 1u, nullptr, 0u, 0u, true } });
		Check(!sk.Settled(), "behind a pass there is");
		sk.Recorded();
		sk.Unknown();
		Check(!sk.Settled(), "and behind a launch");
		sk.Begin(false);
		sk.Recorded();
		Check(!sk.Settled(), "turned off, it leaves none out");
	}

	std::printf("barrier_skipper_test: %d checks, %d failed\n", gChecks, gFailures);
	return gFailures ? 1 : 0;
}
