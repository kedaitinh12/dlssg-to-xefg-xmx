// SPDX-License-Identifier: GPL-3.0-or-later
//
// Linux unit tests for src/Timing/AbPolicy.h (v17r56a):
//   - dlssg_to_xefg_ab.txt parsing (directives, malformed lines, unknown keys, route=bridge restart-only, <2 sets)
//   - ABBA round ordering
//   - Pair-boundary discipline (never switches mid-pair across frames 1..N)
//   - Delay, warmup, not_ready handling, and end-of-round CSV flush
//   - 16-real-frame ring SlotIndex / StampIndex bounds & collision freedom
//   - WriteBufferImmediate stamp verification vs ring-distance fallback
//   - Summary & passes CSV formatting

#include "Timing/AbPolicy.h"

#include <cstdio>
#include <set>
#include <string>
#include <vector>

static int gChecks = 0;
static int gFailures = 0;

#define CHECK(expr) do { \
	++gChecks; \
	if (!(expr)) { \
		++gFailures; \
		std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr); \
	} \
} while (0)

int main()
{
	using namespace xefg_ab;

	// 1. Valid config with directives, comments, hot sets, and a restart-only bridge set
	{
		const std::string txt =
			"# comment line\n"
			"frames=120 warmup=24 passes=0 delay=60\n"
			"stock: route=stock,chain=0\n"
			"native_chain: route=native,chain=1\n"
			"dot4: route=dot4,chain=0\n"
			"vk_bridge: route=bridge,chain=0\n";
		const auto cfg = ParseAbConfig(txt);
		CHECK(cfg.valid);
		CHECK(cfg.frames == 120u);
		CHECK(cfg.warmup == 24u);
		CHECK(cfg.delay == 60u);
		CHECK(!cfg.passes);
		CHECK(cfg.parseErrors == 0u);
		CHECK(cfg.hotSets.size() == 3u);
		CHECK(cfg.hotSets[0].name == "stock" && cfg.hotSets[0].route == AbRoute::Stock && !cfg.hotSets[0].chain);
		CHECK(cfg.hotSets[1].name == "native_chain" && cfg.hotSets[1].route == AbRoute::Native && cfg.hotSets[1].chain);
		CHECK(cfg.hotSets[2].name == "dot4" && cfg.hotSets[2].route == AbRoute::Dot4 && !cfg.hotSets[2].chain);
		CHECK(cfg.skippedRestartOnly.size() == 1u && cfg.skippedRestartOnly[0] == "vk_bridge");
	}

	// 2. Parse errors, unknown keys, malformed lines, and <2 hot sets -> invalid
	{
		const std::string badTxt =
			"frames=10 bogus_dir=5 badtoken\n"
			"only_one: route=native,chain=1\n"
			"bad_key: route=dot4,mystery=1\n"
			"bad_route: route=magic\n"
			"empty_body:\n"
			"bridge_only: route=bridge\n";
		const auto cfg = ParseAbConfig(badTxt);
		CHECK(!cfg.valid);
		CHECK(cfg.hotSets.size() == 1u);
		CHECK(cfg.skippedRestartOnly.size() == 1u);
		CHECK(cfg.parseErrors >= 5u);
		CHECK(!cfg.warnings.empty());
	}

	// 3. ABBA ordering
	{
		const auto o2 = BuildAbbaOrder(2u);
		CHECK(o2.size() == 4u && o2[0] == 0u && o2[1] == 1u && o2[2] == 1u && o2[3] == 0u);
		const auto o3 = BuildAbbaOrder(3u);
		CHECK(o3.size() == 6u && o3[0] == 0u && o3[1] == 1u && o3[2] == 2u && o3[3] == 2u && o3[4] == 1u && o3[5] == 0u);
	}

	// 4. Pair-boundary discipline, delay, warmup, ABBA round progression, and flushCsv
	{
		const auto cfg = ParseAbConfig(
			"frames=3 warmup=2 delay=2\n"
			"a: route=stock,chain=0\n"
			"b: route=native,chain=1\n");
		CHECK(cfg.valid);
		AbState st{};
		st.Init(cfg);

		// Delay: 2 real frames (not counting)
		for (int i = 0; i < 2; ++i)
		{
			const auto r1 = NextState(st, cfg, /*isPairStart=*/true, true);
			CHECK(!r1.counting && !r1.flushCsv && r1.activeSetIndex == 0u);
			// Mid-pair frames 2 and 3 must NOT advance state or change set
			const auto r2 = NextState(st, cfg, /*isPairStart=*/false, true);
			const auto r3 = NextState(st, cfg, /*isPairStart=*/false, true);
			CHECK(r2.activeSetIndex == r1.activeSetIndex && r2.counting == r1.counting);
			CHECK(r3.activeSetIndex == r1.activeSetIndex && r3.counting == r1.counting);
		}
		CHECK(st.delayRemaining == 0u);

		// 4 slots in ABBA round [0, 1, 1, 0], each has 2 warmup + 3 measured real frames
		const uint32_t expectedSets[4] = { 0u, 1u, 1u, 0u };
		for (int slot = 0; slot < 4; ++slot)
		{
			for (int w = 0; w < 2; ++w)
			{
				const auto rw = NextState(st, cfg, true, true);
				CHECK(!rw.counting && rw.activeSetIndex == expectedSets[slot] && !rw.flushCsv);
				// Mid-pair stays identical
				const auto rm = NextState(st, cfg, false, true);
				CHECK(!rm.counting && rm.activeSetIndex == expectedSets[slot]);
			}
			for (int m = 0; m < 3; ++m)
			{
				const auto rm = NextState(st, cfg, true, true);
				CHECK(rm.counting && rm.activeSetIndex == expectedSets[slot]);
				const bool expectFlush = (slot == 3 && m == 2);
				CHECK(rm.flushCsv == expectFlush);
				// Mid-pair frames 2..3 stay on the exact same set even after slot advanced on frame 1!
				const auto rMid = NextState(st, cfg, false, true);
				CHECK(rMid.activeSetIndex == expectedSets[slot] && rMid.counting);
			}
		}
		CHECK(st.roundIndex == 1u);
		CHECK(st.schedulePos == 0u);
	}

	// 5. Not-ready set handling (e.g. chain still compiling -> not counted, advances after cfg.frames)
	{
		const auto cfg = ParseAbConfig(
			"frames=2 warmup=0 delay=0\n"
			"stock: route=stock,chain=0\n"
			"chain: route=native,chain=1\n");
		AbState st{};
		st.Init(cfg);
		// Slot 0 (set 0) ready: 2 frames
		CHECK(NextState(st, cfg, true, true).counting);
		CHECK(NextState(st, cfg, true, true).counting);
		// Slot 1 (set 1) NOT ready: 2 frames -> never counted, setNotReady=true, then advances to slot 2
		const auto nr1 = NextState(st, cfg, true, false);
		CHECK(!nr1.counting && nr1.setNotReady && nr1.activeSetIndex == 1u);
		const auto nr2 = NextState(st, cfg, true, false);
		CHECK(!nr2.counting && nr2.setNotReady && nr2.activeSetIndex == 1u);
		CHECK(st.schedulePos == 2u);
	}

	// 6. Ring SlotIndex & StampIndex bounds and collision freedom
	{
		std::set<uint32_t> seenQueries;
		std::set<uint32_t> seenStamps;
		for (uint64_t f = 0; f < kRingRealFrames; ++f)
		{
			for (uint32_t e = 0; e < kMaxExecsPerRealFrame; ++e)
			{
				const uint32_t stIdx = StampIndex(f, e);
				CHECK(stIdx < kTotalRingStamps);
				CHECK(seenStamps.insert(stIdx).second);

				const uint32_t q0 = SlotIndex(f, e, -1, false);
				const uint32_t q1 = SlotIndex(f, e, -1, true);
				CHECK(q0 < kTotalRingQueries && q1 == q0 + 1u);
				CHECK(seenQueries.insert(q0).second && seenQueries.insert(q1).second);

				for (uint32_t p = 0; p < kMaxPassesPerExec; ++p)
				{
					const uint32_t pq0 = SlotIndex(f, e, static_cast<int32_t>(p), false);
					const uint32_t pq1 = SlotIndex(f, e, static_cast<int32_t>(p), true);
					CHECK(pq0 < kTotalRingQueries && pq1 == pq0 + 1u);
					CHECK(seenQueries.insert(pq0).second && seenQueries.insert(pq1).second);
				}
				for (uint32_t st = 0; st < kStageSpansPerExec; ++st)
				{
					const uint32_t sq0 = StageSlotIndex(f, e, static_cast<StageSpan>(st), false);
					const uint32_t sq1 = StageSlotIndex(f, e, static_cast<StageSpan>(st), true);
					CHECK(sq0 < kTotalRingQueries && sq1 == sq0 + 1u);
					CHECK(seenQueries.insert(sq0).second && seenQueries.insert(sq1).second);
				}
			}
		}
		CHECK(seenQueries.size() == kTotalRingQueries);
		CHECK(seenStamps.size() == kTotalRingStamps);
		// Wrap-around matches frame % kRingRealFrames
		CHECK(SlotIndex(17u, 2u, 4, true) == SlotIndex(1u, 2u, 4, true));
		CHECK(StampIndex(19u, 3u) == StampIndex(3u, 3u));
	}

	// 7. WriteBufferImmediate stamp verification vs ring-age fallback
	{
		CHECK(VerifyRingSlotStamp(0u, 0u, true, 100u) == StampCheckResult::Empty);
		CHECK(VerifyRingSlotStamp(42u, 42u, true, 58u) == StampCheckResult::Ready);
		CHECK(VerifyRingSlotStamp(26u, 42u, true, 58u) == StampCheckResult::Stale);
		CHECK(VerifyRingSlotStamp(0u, 42u, true, 58u) == StampCheckResult::Stale);
		// Fallback without WriteBufferImmediate uses kRingRealFrames distance
		CHECK(VerifyRingSlotStamp(0u, 10u, false, 25u) == StampCheckResult::Stale);
		CHECK(VerifyRingSlotStamp(0u, 10u, false, 26u) == StampCheckResult::Ready);
	}

	// 8. CSV formatters
	{
		std::vector<AbSetStats> stats;
		stats.push_back({ "stock", { 2.0, 2.2, 2.4, 2.6, 2.8 }, { 1.0, 1.1, 1.2 }, false, false, 3u });
		stats.push_back({ "native_chain", {}, {}, false, true, 0u });
		stats.push_back({ "native_unavail", {}, {}, true, false, 0u });
		const std::string csv = FormatAbSummaryCsv(stats);
		CHECK(csv.find("set,frames,median_ms,mean_ms,min_ms,p90_ms,gen_median_ms,pass_overflow,status\n") == 0u);
		CHECK(csv.find("stock,5,2.400,2.400,2.000,2.720,1.100,3,ok\n") != std::string::npos);
		CHECK(csv.find("native_chain,0,0.000,0.000,0.000,0.000,0.000,0,not_ready\n") != std::string::npos);
		CHECK(csv.find("native_unavail,0,0.000,0.000,0.000,0.000,0.000,0,unavailable\n") != std::string::npos);

		const std::string pcsv = FormatAbPassesCsv({
			{ "stock", 2u, "cs_4096_deadbeef", 0.4, 2u },
			{ "stock", 1u, "aa016078", 1.5, 3u },
			{ "stock", 1u, "unet_chain", 2.4, 4u },
		});
		const std::string expectedPcsv =
			"set,frame_index,pass,calls,total_ms,mean_ms\n"
			"stock,1,unet_chain,4,2.4000,0.6000\n"
			"stock,1,aa016078,3,1.5000,0.5000\n"
			"stock,2,cs_4096_deadbeef,2,0.4000,0.2000\n";
		CHECK(pcsv == expectedPcsv);
	}

	// 9. v17r56b: parser rejects chain=1 with route=dot4 or route=stock
	{
		const auto cfg = ParseAbConfig(
			"frames=10 warmup=2 delay=0\n"
			"stock: route=stock,chain=0\n"
			"bad_dot4_chain: route=dot4,chain=1\n"
			"bad_stock_chain: route=stock,chain=1\n"
			"good_native_chain: route=native,chain=1\n");
		CHECK(cfg.valid);
		CHECK(cfg.hotSets.size() == 2u);
		CHECK(cfg.hotSets[0].name == "stock");
		CHECK(cfg.hotSets[1].name == "good_native_chain");
		CHECK(cfg.parseErrors == 2u);
	}

	// 10. v17r56b: OnContextReset resets schedule to a fresh round & drops partial slot counts
	{
		const auto cfg = ParseAbConfig(
			"frames=4 warmup=2 delay=3\n"
			"s0: route=stock,chain=0\n"
			"s1: route=native,chain=1\n");
		AbState st{};
		st.Init(cfg);
		for (int i = 0; i < 7; ++i)
			NextState(st, cfg, true, true);
		CHECK(st.delayRemaining == 0u && st.measuredInSlot == 2u);
		st.OnContextReset(cfg);
		CHECK(st.delayRemaining == 3u && st.warmupRemaining == 2u);
		CHECK(st.measuredInSlot == 0u && st.schedulePos == 0u && st.roundIndex == 0u && !st.counting);
	}

	// 11. v17r56b: abRoute / activeSetIndex never changes mid-pair (frames 2..N) even on slot boundary or readiness flip
	{
		const auto cfg = ParseAbConfig(
			"frames=1 warmup=0 delay=0\n"
			"s0: route=stock,chain=0\n"
			"s1: route=native,chain=1\n");
		AbState st{};
		st.Init(cfg);
		// Pair 1 frame 1: selects s0 and advances schedulePos to 1 (s1) for NEXT pair
		const auto p1f1 = NextState(st, cfg, true, true);
		CHECK(p1f1.activeSetIndex == 0u && p1f1.counting && st.schedulePos == 1u);
		// Pair 1 frames 2..5 MUST keep s0 (never switch to s1 mid-pair, even if activeSetReady=false!)
		for (int fi = 2; fi <= 5; ++fi)
		{
			const auto mid = NextState(st, cfg, false, false);
			CHECK(mid.activeSetIndex == 0u && mid.counting && !mid.flushCsv);
		}
		// Pair 2 frame 1: now transitions cleanly to s1
		const auto p2f1 = NextState(st, cfg, true, true);
		CHECK(p2f1.activeSetIndex == 1u && p2f1.counting);
	}

	// 11. v17r57a: flowtime=0|1 parsing on all hot routes & invalid value rejection
	{
		const auto cfg = ParseAbConfig(
			"frames=60 warmup=12 delay=30\n"
			"base: route=native,chain=1,flowtime=0\n"
			"ft_chain: route=native,chain=1,flowtime=1\n"
			"ft_dot4: route=dot4,flowtime=1\n"
			"ft_stock: route=stock,flowtime=1\n"
			"bad_ft: route=native,flowtime=2\n");
		CHECK(cfg.valid);
		CHECK(cfg.parseErrors == 1u);
		CHECK(cfg.hotSets.size() == 4u);
		CHECK(!cfg.hotSets[0].flowTime);
		CHECK(cfg.hotSets[1].flowTime && cfg.hotSets[1].chain);
		CHECK(cfg.hotSets[2].flowTime && cfg.hotSets[2].route == AbRoute::Dot4);
		CHECK(cfg.hotSets[3].flowTime && cfg.hotSets[3].route == AbRoute::Stock);
	}

	// 12. v17r57c + v17r112: kMaxPassesPerExec == 128 + 4 stage spans geometry (21,280 queries) & PassNameTable interning + capacity cap
	{
		CHECK(kMaxPassesPerExec == 128u);
		CHECK(kStageSpansPerExec == 4u);
		CHECK(kTotalRingQueries == 21280u);
		PassNameTable tbl{};
		const uint16_t i0 = tbl.Intern(0x1122334455667788ull, 47728u, "aa016078");
		const uint16_t i0Dup = tbl.Intern(0x1122334455667788ull, 47728u, "ignored_dup");
		const uint16_t i1 = tbl.Intern(0x0000000100000002ull, 4096u, nullptr);
		const uint16_t i1Dup = tbl.Intern(0x0000000100000002ull, 4096u, nullptr);
		CHECK(i0 == 0u && i0Dup == 0u);
		CHECK(std::string(tbl.NameAt(i0)) == "aa016078");
		CHECK(i1 == 1u && i1Dup == 1u);
		CHECK(std::string(tbl.NameAt(i1)) == "cs_4096_00000003");
		// Fill to capacity (256) and verify overflow returns kInvalidIndex without corrupting existing names
		for (uint32_t k = 2u; k < PassNameTable::kCapacity; ++k)
		{
			const uint16_t idx = tbl.Intern(0xABCDEF0000000000ull + k, 1024u + k, nullptr);
			CHECK(idx == static_cast<uint16_t>(k));
		}
		CHECK(tbl.Intern(0x9999999999999999ull, 9999u, nullptr) == PassNameTable::kInvalidIndex);
		CHECK(tbl.NameAt(PassNameTable::kInvalidIndex) == nullptr);
		CHECK(std::string(tbl.NameAt(0u)) == "aa016078");
		// Simulated passOverflow counting for >128 passes in one Execute
		uint32_t recorded = 0u;
		uint32_t overflow = 0u;
		for (uint32_t d = 0u; d < 140u; ++d)
		{
			if (recorded < kMaxPassesPerExec) ++recorded;
			else ++overflow;
		}
		CHECK(recorded == 128u && overflow == 12u);
	}

	// v17r58k: RDNA 2 hybrid route parser, ResolveLayerVariant, and pair-boundary mask latching.
	{
		// Valid 4-set RDNA 2 A/B config with hyb4 (w32+w64) and hyb3 (w32 only)
		const char* cfgTxt =
			"frames=120 warmup=24 delay=60 passes=0\n"
			"stock: route=stock\n"
			"hyb4: route=hybrid,layers=50f0c205:w32,cb391582:w32,a3c3caa1:w32,748b0baf:w64\n"
			"hyb3: route=hybrid,layers=50f0c205:w32,cb391582:w32,a3c3caa1:w32\n"
			"dot4: route=dot4\n";
		const auto cfg = ParseAbConfig(cfgTxt);
		CHECK(cfg.valid && cfg.parseErrors == 0u);
		CHECK(cfg.hotSets.size() == 4u);
		CHECK(cfg.hotSets[1].name == "hyb4" && cfg.hotSets[1].route == AbRoute::Hybrid);
		const uint32_t idx50 = FindHybridLayerIndex("50f0c205");
		const uint32_t idxCb = FindHybridLayerIndex("cb391582");
		const uint32_t idxA3 = FindHybridLayerIndex("a3c3caa1");
		const uint32_t idx74 = FindHybridLayerIndex("748b0baf");
		const uint32_t idxAa = FindHybridLayerIndex("aa016078");
		CHECK(idx50 == 5u && idxA3 == 6u && idx74 == 10u && idxCb == 11u && idxAa == 1u);
		const uint32_t expectW32 = (1u << (idx50 - 1u)) | (1u << (idxCb - 1u)) | (1u << (idxA3 - 1u));
		const uint32_t expectW64 = (1u << (idx74 - 1u));
		CHECK(cfg.hotSets[1].w32Mask == expectW32 && cfg.hotSets[1].w64Mask == expectW64);
		CHECK(cfg.hotSets[2].w32Mask == expectW32 && cfg.hotSets[2].w64Mask == 0u);

		// Parser error cases: unknown layer, invalid variant, empty list, missing layers=, layers on non-hybrid, chain=1
		uint32_t m32 = 0u, m64 = 0u;
		std::string err;
		CHECK(!ParseHybridLayerList("", m32, m64, err));
		CHECK(!ParseHybridLayerList("   ", m32, m64, err));
		CHECK(!ParseHybridLayerList("deadbeef:w32", m32, m64, err));
		CHECK(!ParseHybridLayerList("50f0c205:w16", m32, m64, err));
		CHECK(!ParseHybridLayerList("50f0c205", m32, m64, err));
		CHECK(!ParseHybridLayerList("50f0c205:w32,", m32, m64, err));
		const auto badCfg = ParseAbConfig(
			"stock: route=stock\n"
			"bad1: route=hybrid\n"
			"bad2: route=hybrid,layers=\n"
			"bad3: route=hybrid,layers=badname:w32\n"
			"bad4: route=hybrid,layers=50f0c205:native\n"
			"bad5: route=dot4,layers=50f0c205:w32\n"
			"bad6: route=hybrid,chain=1,layers=50f0c205:w32\n");
		CHECK(!badCfg.valid);
		CHECK(badCfg.hotSets.size() == 1u);
		CHECK(badCfg.parseErrors >= 6u);

		// ResolveLayerVariant pure tests
		CHECK(ResolveLayerVariant(AbRoute::Stock, idx50, expectW32, expectW64, true, true) == HybridLayerVariant::Stock);
		CHECK(ResolveLayerVariant(AbRoute::Dot4, idxAa, 0u, 0u, true, false) == HybridLayerVariant::W32);
		CHECK(ResolveLayerVariant(AbRoute::Dot4, idxAa, 0u, 0u, false, true) == HybridLayerVariant::Stock);
		CHECK(ResolveLayerVariant(AbRoute::Hybrid, idx50, expectW32, expectW64, true, true) == HybridLayerVariant::W32);
		CHECK(ResolveLayerVariant(AbRoute::Hybrid, idx74, expectW32, expectW64, true, true) == HybridLayerVariant::W64);
		CHECK(ResolveLayerVariant(AbRoute::Hybrid, idx74, expectW32, expectW64, true, false) == HybridLayerVariant::Stock);
		CHECK(ResolveLayerVariant(AbRoute::Hybrid, idxAa, expectW32, expectW64, true, true) == HybridLayerVariant::Stock);
		CHECK(ResolveLayerVariant(AbRoute::Hybrid, 0u, expectW32, expectW64, true, true) == HybridLayerVariant::Stock);
		CHECK(ResolveLayerVariant(AbRoute::Hybrid, 18u, expectW32, expectW64, true, true) == HybridLayerVariant::Stock);

		// Pair-boundary latching: masks only change on isPairStart=true, stay constant across gen frames 2..N
		AbConfig latchCfg = ParseAbConfig(
			"frames=2 warmup=0 delay=0 passes=0\n"
			"stock: route=stock\n"
			"hyb4: route=hybrid,layers=50f0c205:w32,748b0baf:w64\n");
		CHECK(latchCfg.valid);
		AbState st{};
		st.Init(latchCfg);
		uint32_t latchedW32 = 0xFFFFFFFFu, latchedW64 = 0xFFFFFFFFu;
		// First 2 real frames -> stock (masks 0, 0)
		for (int f = 0; f < 2; ++f)
		{
			const auto s1 = NextState(st, latchCfg, true, true);
			latchedW32 = latchCfg.hotSets[s1.activeSetIndex].w32Mask;
			latchedW64 = latchCfg.hotSets[s1.activeSetIndex].w64Mask;
			CHECK(latchedW32 == 0u && latchedW64 == 0u);
			// Gen frame 2 (isPairStart=false) keeps same set/masks
			const auto s2 = NextState(st, latchCfg, false, true);
			CHECK(s2.activeSetIndex == s1.activeSetIndex);
		}
		// Next real frame switches to hyb4 at pair boundary
		const auto sHyb = NextState(st, latchCfg, true, true);
		latchedW32 = latchCfg.hotSets[sHyb.activeSetIndex].w32Mask;
		latchedW64 = latchCfg.hotSets[sHyb.activeSetIndex].w64Mask;
		CHECK(latchedW32 == (1u << (idx50 - 1u)) && latchedW64 == (1u << (idx74 - 1u)));
		const auto sHybGen2 = NextState(st, latchCfg, false, true);
		CHECK(sHybGen2.activeSetIndex == sHyb.activeSetIndex);
	}

	// 9. X0-CUDA (v17r113): AbRoute::Cuda parsing, validation, and pair-boundary latching
	{
		CHECK(std::string(AbRouteName(AbRoute::Cuda)) == "cuda");

		const AbConfig cfg = ParseAbConfig(
			"frames=60 warmup=12 delay=30 passes=1\n"
			"cuda: route=cuda\n"
			"stock: route=stock\n");
		CHECK(cfg.valid);
		CHECK(cfg.passes);
		CHECK(cfg.parseErrors == 0u);
		CHECK(cfg.hotSets.size() == 2u);
		CHECK(cfg.hotSets[0].name == "cuda" && cfg.hotSets[0].route == AbRoute::Cuda && !cfg.hotSets[0].chain);
		CHECK(cfg.hotSets[1].name == "stock" && cfg.hotSets[1].route == AbRoute::Stock && !cfg.hotSets[1].chain);

		// Reject chain=1 and layers=... with route=cuda
		const AbConfig badChain = ParseAbConfig(
			"frames=10\n"
			"cuda_bad: route=cuda,chain=1\n"
			"stock: route=stock\n");
		CHECK(!badChain.valid);
		CHECK(badChain.parseErrors >= 1u);

		const AbConfig badLayers = ParseAbConfig(
			"frames=10\n"
			"cuda_bad: route=cuda,layers=50f0c205:w32\n"
			"stock: route=stock\n");
		CHECK(!badLayers.valid);
		CHECK(badLayers.parseErrors >= 1u);

		// Pair-boundary latching: cuda vs stock switches only on isPairStart=true
		AbConfig latchCfg = ParseAbConfig(
			"frames=2 warmup=0 delay=0 passes=1\n"
			"cuda: route=cuda\n"
			"stock: route=stock\n");
		CHECK(latchCfg.valid);
		AbState st{};
		st.Init(latchCfg);
		for (int f = 0; f < 2; ++f)
		{
			const auto s1 = NextState(st, latchCfg, true, true);
			CHECK(latchCfg.hotSets[s1.activeSetIndex].route == AbRoute::Cuda);
			const auto s2 = NextState(st, latchCfg, false, true);
			CHECK(s2.activeSetIndex == s1.activeSetIndex);
		}
		const auto sStock = NextState(st, latchCfg, true, true);
		CHECK(latchCfg.hotSets[sStock.activeSetIndex].route == AbRoute::Stock);
		const auto sStockGen2 = NextState(st, latchCfg, false, true);
		CHECK(sStockGen2.activeSetIndex == sStock.activeSetIndex);
	}

	std::printf("ab_policy_test: %d checks, %d failed\n", gChecks, gFailures);
	return gFailures ? 1 : 0;
}
