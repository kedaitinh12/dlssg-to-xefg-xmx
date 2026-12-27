// SPDX-License-Identifier: GPL-3.0-or-later
// Unit + 100,000-sequence fuzz + mutation tests for DX-B (D3d12ColumnPolicy.h & 11-triplet SlotRing).
// Build: g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -Isrc tests/vulkan_runtime/d3d12_column_policy_test.cpp -o /tmp/d3d12_column_policy_test

#include "MfgPort/D3d12ColumnPolicy.h"
#include "MfgPort/OpticalD3d12Policy.h"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using namespace D3d12ColumnPolicy;
using namespace OpticalD3d12Policy;

namespace
{
	int g_failures = 0;

#define EXPECT(cond)                                                                                     \
	do                                                                                                   \
	{                                                                                                    \
		if (!(cond))                                                                                     \
		{                                                                                                \
			std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                         \
			++g_failures;                                                                                \
		}                                                                                                \
	} while (0)

#define EXPECT_STREQ(a, b)                                                                               \
	do                                                                                                   \
	{                                                                                                    \
		const char* _a = (a);                                                                            \
		const char* _b = (b);                                                                            \
		if (!_a || !_b || std::strcmp(_a, _b) != 0)                                                      \
		{                                                                                                \
			std::fprintf(stderr, "FAIL %s:%d: %s (\"%s\") != \"%s\"\n", __FILE__, __LINE__, #a,          \
				_a ? _a : "(null)", _b ? _b : "(null)");                                                 \
			++g_failures;                                                                                \
		}                                                                                                \
	} while (0)

	void PushU32(std::vector<uint8_t>& buf, uint32_t v)
	{
		const size_t pos = buf.size();
		buf.resize(pos + 4u);
		std::memcpy(buf.data() + pos, &v, 4u);
	}

	std::vector<uint8_t> WrapDxbcRts0(const std::vector<uint8_t>& rts0)
	{
		std::vector<uint8_t> out;
		out.insert(out.end(), {'D', 'X', 'B', 'C'});
		for (int i = 0; i < 4; ++i) PushU32(out, 0u); // digest
		PushU32(out, 1u); // version
		PushU32(out, static_cast<uint32_t>(36u + 8u + rts0.size())); // total size
		PushU32(out, 1u); // chunk count
		PushU32(out, 36u); // chunk 0 offset
		out.insert(out.end(), {'R', 'T', 'S', '0'});
		PushU32(out, static_cast<uint32_t>(rts0.size()));
		out.insert(out.end(), rts0.begin(), rts0.end());
		return out;
	}

	void TestRts0Parser()
	{
		// Synthetic RTS0 v1.1 with 2 params: param 0 = table (t0, t8, u0), param 1 = CBV b0
		std::vector<uint8_t> rts;
		PushU32(rts, 2u);  // version 1.1
		PushU32(rts, 2u);  // numParams
		PushU32(rts, 24u); // paramsOff
		PushU32(rts, 0u);  // numSamplers
		PushU32(rts, 0u);  // samplersOff
		PushU32(rts, 0u);  // flags
		// param 0 (offset 24): table at offset 48
		PushU32(rts, 0u); PushU32(rts, 0u); PushU32(rts, 48u);
		// param 1 (offset 36): CBV at offset 128
		PushU32(rts, 2u); PushU32(rts, 0u); PushU32(rts, 128u);
		// table 0 header (offset 48): 3 ranges at offset 56
		PushU32(rts, 3u); PushU32(rts, 56u);
		// range 0: SRV t0 count=1 offset=APPEND
		PushU32(rts, 0u); PushU32(rts, 1u); PushU32(rts, 0u); PushU32(rts, 0u); PushU32(rts, 2u); PushU32(rts, 0xFFFFFFFFu);
		// range 1: SRV t8 count=1 offset=APPEND
		PushU32(rts, 0u); PushU32(rts, 1u); PushU32(rts, 8u); PushU32(rts, 0u); PushU32(rts, 2u); PushU32(rts, 0xFFFFFFFFu);
		// range 2: UAV u0 count=2 offset=5
		PushU32(rts, 1u); PushU32(rts, 2u); PushU32(rts, 0u); PushU32(rts, 0u); PushU32(rts, 0u); PushU32(rts, 5u);
		// CBV desc (offset 128)
		PushU32(rts, 0u); PushU32(rts, 0u); PushU32(rts, 0u);

		const auto dxbc = WrapDxbcRts0(rts);
		const Rts0TableLayout layout = ParseDxbcRts0Tables(dxbc.data(), dxbc.size());
		EXPECT(layout.valid);
		EXPECT(!layout.hasUnboundedOrOverflow);
		EXPECT(layout.paramCount == 2u);
		EXPECT(layout.rangeCount == 3u);
		EXPECT(layout.ranges[0].paramIndex == 0u && layout.ranges[0].rangeType == 0u && layout.ranges[0].baseRegister == 0u && layout.ranges[0].offsetInTable == 0u);
		EXPECT(layout.ranges[1].paramIndex == 0u && layout.ranges[1].rangeType == 0u && layout.ranges[1].baseRegister == 8u && layout.ranges[1].offsetInTable == 1u);
		EXPECT(layout.ranges[2].paramIndex == 0u && layout.ranges[2].rangeType == 1u && layout.ranges[2].numDescriptors == 2u && layout.ranges[2].offsetInTable == 5u);

		// Unbounded descriptor range must set hasUnboundedOrOverflow
		std::vector<uint8_t> rtsUnb = rts;
		const uint32_t unb = 0xFFFFFFFFu;
		std::memcpy(rtsUnb.data() + 56u + 4u, &unb, 4u);
		const auto dxbcUnb = WrapDxbcRts0(rtsUnb);
		const Rts0TableLayout lUnb = ParseDxbcRts0Tables(dxbcUnb.data(), dxbcUnb.size());
		EXPECT(lUnb.hasUnboundedOrOverflow);

		// Parse real committed W1d DXIL (D12MotionMap.dxil) if present in cwd
		std::ifstream ifs("third_party/delta_fg/D12MotionMap.dxil", std::ios::binary);
		if (ifs)
		{
			std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
			const Rts0TableLayout realL = ParseDxbcRts0Tables(bytes.data(), bytes.size());
			EXPECT(realL.valid);
			EXPECT(!realL.hasUnboundedOrOverflow);
			EXPECT(realL.paramCount == 9u);
			// Warp layout has 8 SRV/UAV ranges across tables 0..5 (t0, t8, u0, t2, t3, t4, t5, t6)
			EXPECT(realL.rangeCount == 8u);
		}
	}

	void TestCbvAndSlotRing()
	{
		// PackD3d12ComposeMapCbv words 18..19 and 62..63
		uint32_t c[18]{};
		uint32_t w[51]{};
		c[12] = 1920u; c[13] = 1080u; c[14] = 3u; c[15] = 1u; // size, HUD mode, debug
		w[12] = 960u; w[13] = 540u;
		w[16] = 960u; w[17] = 540u;
		uint32_t out64[64]{};
		PackD3d12ComposeMapCbv(c, w, out64);
		EXPECT(out64[18] == 961u);
		EXPECT(out64[19] == 540u);
		EXPECT(out64[60] == OpticalMapStride(960u));
		EXPECT(out64[61] == OpticalMapRows(540u));
		EXPECT(out64[62] == 120u); // ceil(1920/16)
		EXPECT(out64[63] == 68u);  // ceil(1080/16)

		// PackD3d12SplatClearConstants for 4K (> 65535 groups must use 2D gy > 1)
		uint32_t gx = 0, gy = 0, c12[12]{};
		PackD3d12SplatClearConstants(3840ull * 2160ull * 8ull, gx, gy, c12);
		EXPECT(gx == 32768u);
		EXPECT(gy == 2u);
		EXPECT(uint64_t(gx) * gy * 1024ull >= 3840ull * 2160ull * 8ull);
		EXPECT(c12[0] == (3840u * 2160u * 8u)); // bytes, as DeltaSplatClear.hlsl reads it
		EXPECT(c12[1] == 32768u);

		// SlotRing 12-triplet invariants
		static_assert(kSlotTripletCount == 12u && kSlotArgsBytes == 144u);
		SlotRing ring;
		uint32_t slot = 0;
		EXPECT(ring.Acquire(0, slot));
		EXPECT(!ring.SlotHasValidForm(slot)); // empty inUse slot is invalid
		ring.WriteClearInitial(slot, {10, 1, 1});
		EXPECT(ring.SlotHasValidForm(slot)); // clear-only stock slot valid
		ring.WriteSplatInitial(slot, {4, 4, 1});
		EXPECT(ring.SlotHasValidForm(slot)); // clear+splat stock valid
		ring.WriteInitial(slot, {8, 8, 1});
		EXPECT(ring.SlotHasValidForm(slot)); // clear+splat+warpOld valid
		ring.CommitNew(slot, {4, 4, 1}, {8, 8, 1});
		EXPECT(ring.SlotHasValidForm(slot)); // warp new, clear/splat still stock (allowed before columns commit)
		ring.CommitColumns(slot, {11, 1, 1}, {4, 4, 1});
		EXPECT(ring.SlotHasValidForm(slot)); // all new side valid
		ring.SetColumnsBoth(slot, {10, 1, 1}, {11, 1, 1}, {4, 4, 1}, {4, 4, 1});
		EXPECT(ring.SlotHasValidForm(slot)); // bothMode valid
	}

	void TestCheckSplatPriorityOrder()
	{
		ColumnSplatTracker tr;
		SlotRing ring;
		const SplatBufferKey k{0x1000ull, 0ull};
		const uint32_t W = 640u, H = 360u;
		uint32_t expGx = 0, expGy = 0;
		StockSplatDispatchGroups(W, H, expGx, expGy);
		EXPECT(expGx == 80u && expGy == 45u);

		SplatCheckInputs in{};
		in.featureEnabled = true;
		in.suspended = false;
		in.opticalActive = true;
		in.programsReady = true;
		in.paddedSplatActive = false;
		in.pushWordCount = 10u;
		in.inW = W; in.inH = H;
		in.outW = W; in.outH = H;
		in.key = k;
		in.groupX = expGx; in.groupY = expGy; in.groupZ = 1u;
		in.ringHasSlot = true;

		// 1. off
		in.featureEnabled = false;
		EXPECT_STREQ(tr.CheckSplat(in).reason, "off");
		in.featureEnabled = true;
		// 2. suspended
		in.suspended = true;
		EXPECT_STREQ(tr.CheckSplat(in).reason, "suspended");
		in.suspended = false;
		// 3. no_optical
		in.opticalActive = false;
		EXPECT_STREQ(tr.CheckSplat(in).reason, "no_optical");
		in.opticalActive = true;
		// 4. no_program
		in.programsReady = false;
		EXPECT_STREQ(tr.CheckSplat(in).reason, "no_program");
		in.programsReady = true;
		// 5. learning
		EXPECT_STREQ(tr.CheckSplat(in).reason, "learning");

		// Train 8 clean executes
		for (uint32_t e = 0; e < kLearnExecutes; ++e)
		{
			tr.BeginExecute(false);
			tr.OnClearUavUint(k, true, 0u, 0ull, StockSplatBytes(W, H), true, true, true, ring, e);
			tr.OnSplatDispatch(in, ring);
			tr.OnOtherDispatch(false, false, ring);
			tr.OnWarp(k, W, H);
			tr.EndExecute();
		}
		EXPECT(tr.GetLearnState() == LearnState::Learned);

		// 7. padded_splat
		in.paddedSplatActive = true;
		EXPECT_STREQ(tr.CheckSplat(in).reason, "padded_splat");
		in.paddedSplatActive = false;
		// 8. push_size
		in.pushWordCount = 6u;
		EXPECT_STREQ(tr.CheckSplat(in).reason, "push_size");
		in.pushWordCount = 10u;
		// 9. grid_scale
		in.inW = 320u;
		EXPECT_STREQ(tr.CheckSplat(in).reason, "grid_scale");
		in.inW = W;
		// 10. not_learned
		in.key = {0x2000ull, 0ull};
		EXPECT_STREQ(tr.CheckSplat(in).reason, "not_learned");
		in.key = k;
		// 11. not_cleared
		tr.BeginExecute(false);
		EXPECT_STREQ(tr.CheckSplat(in).reason, "not_cleared");
		// Now clear
		auto cAct = tr.OnClearUavUint(k, true, 0u, 0ull, StockSplatBytes(W, H), true, true, true, ring, 10);
		EXPECT(cAct.replace);
		// 12. groups
		in.groupX = expGx - 1u;
		EXPECT_STREQ(tr.CheckSplat(in).reason, "groups");
		in.groupX = expGx;
		// 13. ring_full
		in.ringHasSlot = false;
		EXPECT_STREQ(tr.CheckSplat(in).reason, "ring_full");
		in.ringHasSlot = true;
		// 14. ok
		EXPECT(tr.CheckSplat(in).ok);
		EXPECT_STREQ(tr.CheckSplat(in).reason, "ok");
		// XeFG's own keeps its groups, the one by columns gets those of 16x8
		const auto sAct = tr.OnSplatDispatch(in, ring);
		EXPECT(sAct.replace && sAct.splatStockArgs.x == 80u && sAct.splatStockArgs.y == 45u && sAct.splatStockArgs.z == 1u);
		EXPECT(sAct.splatColsArgs.x == 40u && sAct.splatColsArgs.y == 45u && sAct.splatColsArgs.z == 1u);
		tr.EndExecute();
	}

	struct FuzzMutation
	{
		bool dropOtherReader = false;
		bool dropStaleSplat = false;
		bool commitClearWithoutSplat = false;
		bool usePreviousExecCols = false;
	};

	// Simulates 100,000 random Execute sequences and checks buffer content oracle on every read.
	// Returns number of oracle/invariant violations.
	uint64_t RunFuzzSimulation(uint32_t numExecs, uint32_t seed, FuzzMutation mut)
	{
		uint64_t violations = 0;
		uint32_t rng = seed;
		auto nextU32 = [&]() -> uint32_t {
			rng ^= rng << 13;
			rng ^= rng >> 17;
			rng ^= rng << 5;
			return rng;
		};

		ColumnSplatTracker tr;
		SlotRing ring;
		const SplatBufferKey keyA{0xAAAA0000ull, 0ull};
		const SplatBufferKey keyB{0xBBBB0000ull, 0ull};
		uint32_t W = 640u, H = 360u;
		SplatBufferKey curKey = keyA;

		// Oracle state of GPU buffers at Execute submission time
		uint64_t genCounter = 1ull;
		uint64_t stockGen = 0ull;
		uint64_t colsGen = 0ull;
		uint64_t expectedGenForCurrentFrame = 0ull;

		uint32_t ctxAge = 0u;
		for (uint32_t ex = 1u; ex <= numExecs; ++ex)
		{
			const uint32_t r = nextU32();
			// Occasional context change or resolution change
			if (ex > 1u && (ex % 400u) == 0u)
			{
				tr.ResetAll();
				ring.Reset();
				curKey = (nextU32() & 1u) ? keyA : keyB;
				W = (nextU32() & 1u) ? 640u : 960u;
				H = (W == 640u) ? 360u : 540u;
				stockGen = 0ull;
				colsGen = 0ull;
				expectedGenForCurrentFrame = 0ull;
				ctxAge = 0u;
			}
			else if (ex > 1u && (r % 200u) == 0u)
			{
				tr.OnContextChanged();
				curKey = (nextU32() & 1u) ? keyA : keyB;
				W = (nextU32() & 1u) ? 640u : 960u;
				H = (W == 640u) ? 360u : 540u;
				stockGen = 0ull;
				colsGen = 0ull;
				expectedGenForCurrentFrame = 0ull;
				ctxAge = 0u;
			}
			++ctxAge;
			const bool inWarmup = (ctxAge <= 10u);

			const bool suspended = !inWarmup && ((r % 29u) == 0u);
			const bool paddedSplat = !inWarmup && ((r % 41u) == 0u);
			const bool reusePriorSplat = !inWarmup && ((r % 61u) == 0u);
			const bool doClear = inWarmup || (!reusePriorSplat && ((r % 19u) != 0u));
			const bool doSplat = inWarmup || (!reusePriorSplat && ((r % 23u) != 0u));
			const bool doBarrierRewrite = !inWarmup && ((r % 37u) == 0u);
			const bool doOtherReader = !inWarmup && ((r % 31u) == 0u);
			const bool doWarp = inWarmup || reusePriorSplat || ((r % 17u) != 0u);
			const bool doComposeCommit = inWarmup || (doWarp && ((r % 13u) != 0u));
			const bool doListReset = !inWarmup && ((r % 53u) == 0u);

			tr.BeginExecute(suspended);
			const uint64_t frameGen = ++genCounter;
			if (doClear) expectedGenForCurrentFrame = 0ull;
			if (doSplat) expectedGenForCurrentFrame = frameGen;

			bool recordedClearIndirect = false;
			bool recordedSplatIndirect = false;
			uint32_t slot = ~0u;

			if (doClear)
			{
				auto cAct = tr.OnClearUavUint(
					curKey, true, 0u, 0ull, StockSplatBytes(W, H),
					true, true, true, ring, ex > 4u ? ex - 4u : 0u);
				if (cAct.replace)
				{
					recordedClearIndirect = true;
					slot = cAct.slot;
				}
			}

			if (doSplat)
			{
				uint32_t gx = 0, gy = 0;
				StockSplatDispatchGroups(W, H, gx, gy);
				SplatCheckInputs sin{};
				sin.featureEnabled = true;
				sin.suspended = suspended;
				sin.opticalActive = true;
				sin.programsReady = true;
				sin.paddedSplatActive = paddedSplat;
				sin.pushWordCount = 10u;
				sin.inW = W; sin.inH = H;
				sin.outW = W; sin.outH = H;
				sin.key = curKey;
				sin.groupX = gx; sin.groupY = gy; sin.groupZ = 1u;
				sin.ringHasSlot = true;
				auto sAct = tr.OnSplatDispatch(sin, ring);
				if (sAct.replace)
				{
					recordedSplatIndirect = true;
					slot = sAct.slot;
				}
			}

			if (doBarrierRewrite)
				tr.OnBarrierAfterSplat(curKey.resource, false, true, false);

			if (doListReset)
				tr.OnOpticalAbandon();

			bool warpUsesCols = false;
			bool warpTrippedStale = false;
			if (doWarp && !doListReset)
			{
				auto wAct = tr.OnWarp(curKey, W, H);
				warpUsesCols = wAct.useColumnsMotionMap;
				warpTrippedStale = wAct.staleSplatTripped;
				if (mut.usePreviousExecCols && !doSplat && tr.GetLearnState() == LearnState::Learned)
					warpUsesCols = true;

				if (slot < SlotRing::kSlots)
					ring.WriteInitial(slot, {8, 8, 1});
			}

			if (doComposeCommit && !doListReset)
			{
				if (slot < SlotRing::kSlots)
					ring.CommitNew(slot, {4, 4, 1}, {8, 8, 1});
				if (mut.commitClearWithoutSplat && recordedClearIndirect && !recordedSplatIndirect)
				{
					// Deliberate bug: commit clearCols while splat ran stock!
					ring.CommitColumns(slot, {10, 1, 1}, {0, 0, 0});
				}
				else
				{
					tr.OnOpticalCommit(ring);
				}
			}
			else
			{
				tr.OnOpticalAbandon();
			}

			if (doOtherReader && !doListReset && !mut.dropOtherReader)
			{
				tr.OnOtherDispatch(true, false, ring);
			}

			// Verify ring slot invariant before GPU execution
			if (slot < SlotRing::kSlots && !ring.SlotHasValidForm(slot))
				++violations;

			// --- GPU Execution Oracle ---
			// Evaluate what actually executes on GPU for this Execute!
			const SlotState st = (slot < SlotRing::kSlots) ? ring.Slot(slot) : SlotState{};
			const bool gpuStockClear = doClear && (!recordedClearIndirect || !st.clearStock.IsZero());
			const bool gpuColsClear  = doClear && (recordedClearIndirect && !st.clearCols.IsZero());
			const bool gpuStockSplat = doSplat && (!recordedSplatIndirect || !st.splatStock.IsZero());
			const bool gpuColsSplat  = doSplat && (recordedSplatIndirect && !st.splatCols.IsZero());

			// Stock splat requires stock clear if doClear happened
			if (doClear && gpuStockSplat && !gpuStockClear)
				++violations;
			// Cols splat requires cols clear if doClear happened
			if (doClear && gpuColsSplat && !gpuColsClear)
				++violations;

			if (gpuStockClear) stockGen = 0ull;
			if (gpuColsClear)  colsGen = 0ull;
			if (gpuStockSplat) stockGen = frameGen;
			if (gpuColsSplat)  colsGen = frameGen;

			if (doWarp && !doListReset)
			{
				const bool gpuWarpUsesCols = (warpUsesCols && slot < SlotRing::kSlots && !st.map.IsZero()) ||
					(mut.usePreviousExecCols && !doSplat && tr.GetLearnState() == LearnState::Learned);
				if (gpuWarpUsesCols)
				{
					if (colsGen != expectedGenForCurrentFrame)
						++violations;
				}
				else
				{
					// Stock warp reads stock buffer; unless stale_splat tripped (which disables session on this anomaly)
					const bool staleExpected = !doSplat && stockGen != expectedGenForCurrentFrame;
					if (staleExpected && (mut.dropStaleSplat || !warpTrippedStale))
						++violations;
					if (doSplat && stockGen != expectedGenForCurrentFrame)
						++violations;
				}
			}

			if (doOtherReader && !doListReset && doSplat)
			{
				// Other reader always reads stock buffer; must see current frameGen!
				if (stockGen != frameGen)
					++violations;
			}

			tr.EndExecute();
			ring.AssignFenceToPending(ex);
		}
		return violations;
	}

	void TestFuzzAndMutations()
	{
		// Clean 100,000-sequence fuzz must have 0 violations
		const uint64_t cleanViol = RunFuzzSimulation(100000u, 0xC0151234u, FuzzMutation{});
		EXPECT(cleanViol == 0u);

		// Required mutation #1: dropping other_reader must be caught
		FuzzMutation m1{}; m1.dropOtherReader = true;
		EXPECT(RunFuzzSimulation(5000u, 0xC0151234u, m1) > 0u);

		// Required mutation #2: dropping stale_splat must be caught
		FuzzMutation m2{}; m2.dropStaleSplat = true;
		EXPECT(RunFuzzSimulation(5000u, 0xC0151234u, m2) > 0u);

		// Required mutation #3: committing clear without splat must be caught
		FuzzMutation m3{}; m3.commitClearWithoutSplat = true;
		EXPECT(RunFuzzSimulation(5000u, 0xC0151234u, m3) > 0u);

		// Required mutation #4: reading stale cols from previous Execute must be caught
		FuzzMutation m4{}; m4.usePreviousExecCols = true;
		EXPECT(RunFuzzSimulation(5000u, 0xC0151234u, m4) > 0u);
	}
} // namespace

int main()
{
	TestRts0Parser();
	TestCbvAndSlotRing();
	TestCheckSplatPriorityOrder();
	TestFuzzAndMutations();

	if (g_failures != 0)
	{
		std::fprintf(stderr, "d3d12_column_policy_test: FAILED (%d failures)\n", g_failures);
		return 1;
	}
	std::printf("PASS: d3d12_column_policy_test (RTS0, 11-triplet SlotRing, CheckSplat, 100k fuzz + 4 mutations)\n");
	return 0;
}
