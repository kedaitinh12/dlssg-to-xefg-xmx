// SPDX-License-Identifier: GPL-3.0-or-later
// W1d-C: Unit & 100,000-sequence fuzz test for OpticalD3d12Policy (device gate,
// 128-slot fence-retired ring, 51-word RootConstWordTracker, odd MV map sizing,
// and OpticalD3d12StateMachine invariants).

#include "MfgPort/OpticalD3d12Policy.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string_view>

namespace
{
	uint64_t gChecks = 0;
	uint64_t gFailed = 0;

	void Check(bool cond, const char* expr, int line)
	{
		++gChecks;
		if (!cond)
		{
			++gFailed;
			if (gFailed <= 20)
				std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
		}
	}

#define CHECK(x) Check((x), #x, __LINE__)

	struct Rng
	{
		uint64_t s = 0xD12A11CE5EED1234ull;
		uint64_t Next() noexcept
		{
			uint64_t x = s;
			x ^= x << 13;
			x ^= x >> 7;
			x ^= x << 17;
			s = x;
			return x;
		}
		uint32_t Range(uint32_t n) noexcept { return static_cast<uint32_t>(Next() % n); }
	};

	VulkanPolicy::OpticalResourceDesc MakeTex(uint64_t handle, uint32_t w, uint32_t h, uint32_t dxgiFmt, bool external = false)
	{
		OpticalD3d12Policy::D3d12DescriptorInfo d{};
		d.resource = handle;
		d.viewFormat = dxgiFmt;
		d.viewDim = 4u; // Texture2D
		d.width = w;
		d.height = h;
		d.defaultMapping = true;
		d.isBuffer = false;
		d.createdByProvider = !external;
		return OpticalD3d12Policy::ToOpticalResourceDesc(d);
	}

	VulkanPolicy::OpticalResourceDesc MakeBuf(uint64_t handle, uint64_t bytes)
	{
		OpticalD3d12Policy::D3d12DescriptorInfo d{};
		d.resource = handle;
		d.viewDim = 1u; // Buffer
		d.isBuffer = true;
		d.firstElement = 0;
		d.bytes = bytes;
		d.defaultMapping = true;
		d.createdByProvider = true;
		return OpticalD3d12Policy::ToOpticalResourceDesc(d);
	}

	struct ValidFixture
	{
		std::array<uint32_t, 51> wWords{};
		std::array<uint32_t, 18> cWords{};
		VulkanPolicy::OpticalWarpInputs warpIn{};
		VulkanPolicy::OpticalMotionMapInputs mapIn{};
		VulkanPolicy::OpticalComposeInputs compIn{};

		void Init(uint32_t outW, uint32_t outH, uint32_t mvW, uint32_t mvH, uint32_t hdrFlag)
		{
			wWords.fill(0u);
			cWords.fill(0u);

			auto f2u = [](float v) noexcept {
				uint32_t u = 0;
				std::memcpy(&u, &v, sizeof(u));
				return u;
			};
			const float invW = 1.0f / static_cast<float>(outW);
			const float invH = 1.0f / static_cast<float>(outH);
			wWords[2] = outW;
			wWords[3] = outH;
			wWords[6] = outW;
			wWords[7] = outH;
			wWords[8] = outW;
			wWords[9] = outH;
			wWords[10] = f2u(invW);
			wWords[11] = f2u(invH);
			wWords[12] = mvW;
			wWords[13] = mvH;
			wWords[16] = mvW;
			wWords[17] = mvH;
			wWords[28] = outW / 2u;
			wWords[29] = outH / 2u;
			wWords[30] = outW / 2u;
			wWords[31] = outH / 2u;
			wWords[36] = outW / 2u;
			wWords[37] = outH / 2u;
			wWords[38] = outW;
			wWords[39] = outH;
			wWords[42] = f2u(invW);
			wWords[43] = f2u(invH);
			wWords[44] = f2u(invW);
			wWords[45] = f2u(invH);
			wWords[46] = outW / 2u;
			wWords[48] = hdrFlag;
			wWords[50] = f2u(0.5f);

			warpIn = {};
			warpIn.w = wWords.data();
			warpIn.pushWords = 51u;
			warpIn.x = (wWords[28] + 7u) / 8u;
			warpIn.y = (wWords[29] + 15u) / 16u;
			warpIn.z = 1u;
			warpIn.flow = MakeBuf(0x1001, static_cast<uint64_t>(wWords[37]) * wWords[46] * 8ull + 1024ull);
			warpIn.frameA = MakeTex(0x1002, outW, outH, OpticalD3d12Policy::kDxgiFormatR10G10B10A2Unorm, true);
			warpIn.frameB = MakeTex(0x1003, outW, outH, OpticalD3d12Policy::kDxgiFormatR10G10B10A2Unorm, true);
			warpIn.u0 = MakeTex(0x2000, outW / 2u, outH / 2u, 0u, false);
			for (int i = 0; i < 4; ++i)
				warpIn.u[i] = MakeTex(0x2001 + i, outW, outH, OpticalD3d12Policy::kDxgiFormatR10G10B10A2Unorm, false);

			mapIn = {};
			mapIn.w = wWords.data();
			mapIn.pushWords = 51u;
			mapIn.pipelinesReady = true;
			mapIn.mapImagesReady = true;
			mapIn.motion = MakeTex(0x1004, mvW, mvH, 0u, false);
			mapIn.depth = MakeTex(0x1005, mvW, mvH, 0u, false);
			mapIn.noise = MakeTex(0x1006, mvW, mvH, 0u, false);
			mapIn.proj = MakeTex(0x1007, mvW, mvH, 0u, false);

			cWords[12] = outW;
			cWords[13] = outH;
			cWords[14] = 0u;
			cWords[15] = 0u;

			compIn = {};
			compIn.c = cWords.data();
			compIn.pushWords = 18u;
			compIn.warpW = outW;
			compIn.warpH = outH;
			compIn.x = (outW + 7u) / 8u;
			compIn.y = (outH + 7u) / 8u;
			compIn.z = 1u;
			for (int i = 0; i < 4; ++i)
			{
				compIn.warpU[i] = warpIn.u[i];
				compIn.compT[i] = warpIn.u[i];
			}
			compIn.outU0 = MakeTex(0x4001, outW, outH, OpticalD3d12Policy::kDxgiFormatR10G10B10A2Unorm, true);
			compIn.flow = warpIn.flow;
			compIn.frameA = warpIn.frameA;
			compIn.frameB = warpIn.frameB;
			compIn.motion = mapIn.motion;
			compIn.noise = mapIn.noise;
			compIn.map0 = MakeBuf(0x5001, OpticalD3d12Policy::OpticalMap0Bytes(mvW, mvH));
			compIn.map1 = MakeBuf(0x5002, OpticalD3d12Policy::OpticalMap1Bytes(mvW, mvH));
			compIn.useMap = true;
			compIn.otherBindingsValid = true;
		}
	};

	void TestGatePriorityOrder()
	{
		using namespace OpticalD3d12Policy;
		OpticalD3d12GateInputs g{};
		g.envOverride = -1;
		g.iniEnabled = true;
		g.isVulkanRoute = false;
		g.isXmxPort = false;
		g.vendorId = kOpticalD3d12VendorAmd;
		g.shaderModel = kOpticalD3d12MinShaderModel;
		g.waveLaneMin = 32;
		g.waveLaneMax = 64;
		g.crashLatched = false;
		g.programsValid = true;
		g.dispatchDumpEnabled = false;
		g.d3d12OpticalVerified = true;

		{
			const auto d = EvaluateOpticalD3d12Gate(g);
			CHECK(d.enabled);
			CHECK(std::string_view(d.reason) == "ok");
		}
		{
			auto t = g;
			t.d3d12OpticalVerified = false;
			const auto d = EvaluateOpticalD3d12Gate(t);
			CHECK(d.enabled);
			CHECK(std::string_view(d.reason) == "on_unverified");
		}
		{
			auto t = g;
			t.iniEnabled = false;
			t.envOverride = 1;
			const auto d = EvaluateOpticalD3d12Gate(t);
			CHECK(d.enabled);
			t.vendorId = 0x10DEu;
			const auto d2 = EvaluateOpticalD3d12Gate(t);
			CHECK(!d2.enabled);
			CHECK(std::string_view(d2.reason) == "not_amd");
		}
		{
			OpticalD3d12GateInputs allBad{};
			allBad.envOverride = 0;
			allBad.iniEnabled = false;
			allBad.isVulkanRoute = true;
			allBad.isXmxPort = true;
			allBad.vendorId = 0x8086u;
			allBad.shaderModel = 0x62u;
			allBad.waveLaneMin = 64u;
			allBad.waveLaneMax = 64u;
			allBad.crashLatched = true;
			allBad.programsValid = false;
			allBad.dispatchDumpEnabled = true;

			CHECK(std::string_view(EvaluateOpticalD3d12Gate(allBad).reason) == "env_off");
			allBad.envOverride = -1;
			CHECK(std::string_view(EvaluateOpticalD3d12Gate(allBad).reason) == "off_in_menu");
			allBad.iniEnabled = true;
			CHECK(std::string_view(EvaluateOpticalD3d12Gate(allBad).reason) == "vulkan_route");
			allBad.isVulkanRoute = false;
			CHECK(std::string_view(EvaluateOpticalD3d12Gate(allBad).reason) == "xmx_port");
			allBad.isXmxPort = false;
			CHECK(std::string_view(EvaluateOpticalD3d12Gate(allBad).reason) == "not_amd");
			allBad.vendorId = kOpticalD3d12VendorAmd;
			CHECK(std::string_view(EvaluateOpticalD3d12Gate(allBad).reason) == "sm");
			allBad.shaderModel = kOpticalD3d12MinShaderModel;
			CHECK(std::string_view(EvaluateOpticalD3d12Gate(allBad).reason) == "wave");
			allBad.waveLaneMin = 32u;
			CHECK(std::string_view(EvaluateOpticalD3d12Gate(allBad).reason) == "latched");
			allBad.crashLatched = false;
			CHECK(std::string_view(EvaluateOpticalD3d12Gate(allBad).reason) == "no_program");
			allBad.programsValid = true;
			CHECK(std::string_view(EvaluateOpticalD3d12Gate(allBad).reason) == "dispatch_dump");
			allBad.dispatchDumpEnabled = false;
			CHECK(EvaluateOpticalD3d12Gate(allBad).enabled);
		}
	}

	void Test51WordRootConstantsAndMapSizing()
	{
		using namespace OpticalD3d12Policy;

		RootConstWordTracker tr;
		uint32_t partA[32]{};
		uint32_t partB[18]{};
		for (uint32_t i = 0; i < 32; ++i) partA[i] = 0xA000u + i;
		for (uint32_t i = 0; i < 18; ++i) partB[i] = 0xB000u + i;
		tr.SetConstants(32, partA, 0);
		CHECK(!tr.HasAllWords(51));
		tr.SetConstants(18, partB, 32);
		CHECK(!tr.HasAllWords(51));
		tr.SetConstant(0xCAFE0050u, 50);
		CHECK(tr.HasAllWords(51));
		CHECK(tr.words[0] == 0xA000u);
		CHECK(tr.words[31] == 0xA01Fu);
		CHECK(tr.words[32] == 0xB000u);
		CHECK(tr.words[49] == 0xB011u);
		CHECK(tr.words[50] == 0xCAFE0050u);

		// Odd MV dimensions must round up to even stride and rows
		CHECK(OpticalMapStride(65u) == 68u);
		CHECK(OpticalMapRows(37u) == 40u);
		CHECK((OpticalMapStride(65u) & 1u) == 0u);
		CHECK((OpticalMapRows(37u) & 1u) == 0u);
		CHECK(OpticalMap0Bytes(65u, 37u) == 68ull * 40ull * 4ull);
		CHECK(OpticalMap1Bytes(65u, 37u) == 68ull * 40ull * 8ull);

		CHECK(OpticalMapStride(1920u / 2u) == 962u);
		CHECK(OpticalMapRows(1080u / 2u) == 542u);

		// Only DXGI_FORMAT_R10G10B10A2_UNORM (24) maps to kOpticalVkFormatRgb10A2
		CHECK(DxgiToOpticalVkFormat(24u) == VulkanPolicy::kOpticalVkFormatRgb10A2);
		CHECK(DxgiToOpticalVkFormat(28u) == 0u);
		CHECK(DxgiToOpticalVkFormat(10u) == 0u);
	}

	void TestRingRetirementAndExhaustion()
	{
		using namespace OpticalD3d12Policy;
		SlotRing ring;
		ring.Reset();

		for (uint32_t i = 0; i < SlotRing::kSlots; ++i)
		{
			uint32_t slot = 999;
			CHECK(ring.Acquire(0, slot));
			CHECK(slot == i);
			ring.WriteInitial(slot, {240, 135, 1});
			CHECK(ring.SlotHasValidForm(slot));
		}
		ring.AssignFenceToPending(10);

		{
			uint32_t slot = 999;
			CHECK(!ring.Acquire(9, slot));
		}
		{
			uint32_t slot = 999;
			CHECK(ring.Acquire(10, slot));
			CHECK(slot == 0);
			ring.WriteInitial(slot, {320, 180, 1});
			CHECK(ring.SlotHasValidForm(slot));
		}
	}

	void TestStateMachine100kFuzz()
	{
		using namespace OpticalD3d12Policy;
		OpticalD3d12StateMachine sm;
		sm.ResetAll();

		Rng rng;
		uint64_t nextFence = 1;
		uint64_t completedFence = 0;
		std::array<uint64_t, SlotRing::kSlots> shadowRetireFence{};
		std::array<bool, SlotRing::kSlots> shadowInFlight{};

		ValidFixture fx;
		fx.Init(1920, 1080, 960, 540, 0);

		uint64_t totalCommits = 0;
		uint64_t totalAbandons = 0;
		uint64_t totalRingFull = 0;

		constexpr uint32_t kTotalExecutes = 20000;
		uint32_t totalEvents = 0;

		for (uint32_t exec = 0; exec < kTotalExecutes; ++exec)
		{
			if (rng.Range(3) != 0 && completedFence + 1 < nextFence)
				completedFence += 1 + rng.Range(static_cast<uint32_t>(std::min<uint64_t>(4, nextFence - completedFence - 1)));

			if (sm.IsSessionDisabled() || sm.IsContextDisabled() || sm.IsNeverMatched())
			{
				sm.ResetAll();
				shadowRetireFence.fill(0);
				shadowInFlight.fill(false);
				completedFence = nextFence;
			}

			const bool suspended = (rng.Range(20) == 0);
			const uint64_t initHeap = 0x5000 + rng.Range(2);
			sm.BeginExecute(suspended, initHeap);
			++totalEvents;

			const uint32_t opsInExec = 3 + rng.Range(5);
			uint32_t armedSlot = SlotRing::kSlots;
			bool hasArmed = false;

			for (uint32_t op = 0; op < opsInExec; ++op)
			{
				++totalEvents;
				const uint32_t kind = rng.Range(12);
				if (kind <= 2)
				{
					auto wWords = fx.wWords;
					wWords[48] = rng.Range(2);
					auto w = fx.warpIn;
					w.w = wWords.data();
					auto m = fx.mapIn;
					m.w = wWords.data();
					if (rng.Range(15) == 0)
						w.frameA.vkFormat = 0;
					const bool compiling = (rng.Range(25) == 0);
					const bool aliased = (rng.Range(100) == 0);

					const auto act = sm.OnWarp(w, m, completedFence, compiling, aliased);
					if (act.emitIndirect)
					{
						// Invariant 2: acquired slot must NOT be in-flight (completedFence >= retireFence)
						CHECK(!shadowInFlight[act.slot] || shadowRetireFence[act.slot] <= completedFence);
						shadowInFlight[act.slot] = true;
						shadowRetireFence[act.slot] = UINT64_MAX;

						// Invariant 1 (initial): warpOld > 0, map == 0, warpNew == 0
						const auto& s = sm.Ring().Slot(act.slot);
						CHECK(!s.warpOld.IsZero());
						CHECK(s.map.IsZero());
						CHECK(s.warpNew.IsZero());
						CHECK(sm.Ring().SlotHasValidForm(act.slot));

						armedSlot = act.slot;
						hasArmed = true;
					}
					else
					{
						if (std::string_view(act.skipReason) == "ring_full")
							++totalRingFull;
						if (std::string_view(act.skipReason) == "second_warp")
						{
							CHECK(hasArmed);
							if (hasArmed)
							{
								const auto& s = sm.Ring().Slot(armedSlot);
								CHECK(!s.warpOld.IsZero() && s.map.IsZero() && s.warpNew.IsZero());
							}
							hasArmed = false;
							++totalAbandons;
						}
					}
				}
				else if (kind <= 5)
				{
					auto c = fx.compIn;
					if (rng.Range(6) == 0)
						c.outU0.vkFormat = 0;
					else if (rng.Range(6) == 0)
						c.compT[2].handle = 0xDEAD;

					sm.OnBarrierTransition(0x7070, kStateUnorderedAccess, kStateNonPixelShaderResource, false);
					const auto act = sm.OnCompose(c, 0x7070);
					if (act.emitNewCompose)
					{
						CHECK(hasArmed && act.slot == armedSlot);
						// Before CommitAfterNewComposeDispatch, warpOld must STILL be active (Spec §4.5)
						{
							const auto& sBefore = sm.Ring().Slot(act.slot);
							CHECK(!sBefore.warpOld.IsZero());
							CHECK(sBefore.map.IsZero());
							CHECK(sBefore.warpNew.IsZero());
						}
						if (rng.Range(10) == 0)
						{
							sm.AbortComposeBeforeCommit("compose_error");
							const auto& sAfter = sm.Ring().Slot(act.slot);
							CHECK(!sAfter.warpOld.IsZero());
							CHECK(sAfter.map.IsZero() && sAfter.warpNew.IsZero());
							hasArmed = false;
							++totalAbandons;
						}
						else
						{
							sm.CommitAfterNewComposeDispatch(act.useQuads);
							const auto& sAfter = sm.Ring().Slot(act.slot);
							CHECK(sAfter.warpOld.IsZero());
							CHECK(!sAfter.map.IsZero());
							CHECK(!sAfter.warpNew.IsZero());
							CHECK(sm.Ring().SlotHasValidForm(act.slot));
							hasArmed = false;
							++totalCommits;
						}
					}
					else if (hasArmed && sm.State() == WindowState::Idle)
					{
						const auto& s = sm.Ring().Slot(armedSlot);
						CHECK(!s.warpOld.IsZero() && s.map.IsZero() && s.warpNew.IsZero());
						hasArmed = false;
						++totalAbandons;
					}
				}
				else if (kind == 6)
				{
					const uint64_t res = (rng.Range(3) == 0) ? fx.warpIn.frameA.handle
					                   : (rng.Range(2) == 0) ? fx.warpIn.u[1].handle : 0x9999;
					const uint32_t before = (rng.Range(2) == 0) ? kStateUnorderedAccess : kStateNonPixelShaderResource;
					const uint32_t after = (rng.Range(2) == 0) ? kStateUnorderedAccess : kStateNonPixelShaderResource;
					sm.OnBarrierTransition(res, before, after, /*isInternal=*/false);
					if (hasArmed && sm.State() == WindowState::Idle)
					{
						const auto& s = sm.Ring().Slot(armedSlot);
						CHECK(!s.warpOld.IsZero() && s.map.IsZero() && s.warpNew.IsZero());
						hasArmed = false;
						++totalAbandons;
					}
				}
				else if (kind == 7)
				{
					const uint64_t res = (rng.Range(2) == 0) ? 0ull : fx.warpIn.flow.handle;
					sm.OnBarrierUav(res, /*isInternal=*/false);
					if (hasArmed && sm.State() == WindowState::Idle)
					{
						const auto& s = sm.Ring().Slot(armedSlot);
						CHECK(!s.warpOld.IsZero() && s.map.IsZero() && s.warpNew.IsZero());
						hasArmed = false;
						++totalAbandons;
					}
				}
				else if (kind == 8)
				{
					sm.OnBarrierAliasing(/*isInternal=*/false);
					if (hasArmed && sm.State() == WindowState::Idle)
					{
						const auto& s = sm.Ring().Slot(armedSlot);
						CHECK(!s.warpOld.IsZero() && s.map.IsZero() && s.warpNew.IsZero());
						hasArmed = false;
						++totalAbandons;
					}
				}
				else if (kind == 9)
				{
					sm.OnResetOrClearOrBundle();
					if (hasArmed)
					{
						CHECK(sm.State() == WindowState::Idle);
						const auto& s = sm.Ring().Slot(armedSlot);
						CHECK(!s.warpOld.IsZero() && s.map.IsZero() && s.warpNew.IsZero());
						hasArmed = false;
						++totalAbandons;
					}
				}
				else
				{
					sm.OnSetDescriptorHeap(0x5000 + rng.Range(3));
				}
			}

			const uint64_t sigFence = nextFence++;
			sm.EndExecute(sigFence);
			// Invariant 4: EndExecute leaves zero pending state
			CHECK(sm.State() == WindowState::Idle);
			if (hasArmed)
			{
				const auto& s = sm.Ring().Slot(armedSlot);
				CHECK(!s.warpOld.IsZero() && s.map.IsZero() && s.warpNew.IsZero());
				++totalAbandons;
			}
			for (uint32_t i = 0; i < SlotRing::kSlots; ++i)
			{
				if (shadowInFlight[i] && shadowRetireFence[i] == UINT64_MAX)
					shadowRetireFence[i] = sigFence;
				CHECK(sm.Ring().SlotHasValidForm(i));
			}
		}

		CHECK(totalEvents >= 100000u);
		CHECK(totalCommits > 1000u);
		CHECK(totalAbandons > 1000u);
		std::printf("optical_d3d12_test fuzz: events=%u commits=%llu abandons=%llu ring_full=%llu\n",
			totalEvents,
			static_cast<unsigned long long>(totalCommits),
			static_cast<unsigned long long>(totalAbandons),
			static_cast<unsigned long long>(totalRingFull));
	}

	// The composition is only replaced when its own t0 was written and made readable since the warp.
	void TestT0AndBarriers()
	{
		using namespace OpticalD3d12Policy;
		ValidFixture fx;
		fx.Init(1920, 1080, 960, 540, 0);
		constexpr uint64_t kT0 = 0x7070, kOther = 0x7171;
		auto run = [&](uint64_t transitioned, uint64_t uavBarrier, bool hasUavBarrier) {
			auto sm = std::make_unique<OpticalD3d12StateMachine>();
			sm->BeginExecute(false, 0x5000);
			CHECK(sm->OnWarp(fx.warpIn, fx.mapIn, 0, false, false).emitIndirect);
			if (hasUavBarrier)
				sm->OnBarrierUav(uavBarrier, false);
			if (transitioned)
				sm->OnBarrierTransition(transitioned, kStateUnorderedAccess, kStateNonPixelShaderResource, false);
			return sm->OnCompose(fx.compIn, kT0).emitNewCompose;
		};
		CHECK(run(kT0, 0, false));
		CHECK(!run(0, 0, false));
		CHECK(!run(kOther, 0, false));  // something else was written, not the network's output
		CHECK(run(kT0, 0, true));       // a null UAV barrier names no resource
		CHECK(run(kT0, kOther, true));
		CHECK(!run(kT0, fx.warpIn.flow.handle, true));
	}
	void TestTier4CleanerUiPolicyAndHudRing()
	{
		using namespace OpticalD3d12Policy;

		// 1. SlotTriplet::Near replaces Layer; ring remains 11 triplets
		CHECK(kSlotTripletCount == 11u);
		CHECK(SlotTripletByteOffset(SlotTriplet::Near) == 8u * 12u);
		CHECK(SlotTripletByteOffset(SlotTriplet::Tiles) == 9u * 12u);

		// 2. Buffer sizing (r4 lists buffer: 64 + (tx*ty*5 + tx*2 + 4)*4)
		const uint32_t tx = (1920u + 15u) / 16u; // 120
		const uint32_t ty = (1080u + 15u) / 16u; // 68
		CHECK(HudListsBytes(tx, ty) == 64ull + (uint64_t(tx) * ty * 5ull + uint64_t(tx) * 2ull + 4ull) * 4ull);
		CHECK(HudMaskBytes(1920u, 1080u) == uint64_t(960u) * 540u * 4ull);
		CHECK(HudWideBytes(1920u, 1080u) == uint64_t(480u) * 270u * 4ull);
		CHECK(HudWaysBytes(tx, ty) == uint64_t(tx) * ty * 4ull);
		CHECK(HudLayerBytes(1920u, 1080u) == uint64_t(1920u) * 1080u * 8ull);
		CHECK(HudScenesBytes(1920u, 1080u) == uint64_t(1920u) * 1080u * 4ull);

		// 3. PackD3d12HudWarpCbv: words 12..13 from w[38], w[39] (Build 71 #1), word 31 = pairStamp, word 10 = useLayer
		uint32_t w[51]{};
		w[12] = 960u; w[13] = 540u;
		w[38] = 1920u; w[39] = 1080u;
		uint32_t cbHud[64]{};
		PackD3d12HudWarpCbv(w, 0x105u, true, cbHud);
		CHECK(cbHud[10] == 1u);
		CHECK(cbHud[12] == 1920u);
		CHECK(cbHud[13] == 1080u);
		CHECK(cbHud[31] == 0x105u);
		CHECK(cbHud[62] == tx);
		CHECK(cbHud[63] == ty);
		PackD3d12HudWarpCbv(w, 0x002u, false, cbHud);
		CHECK(cbHud[10] == 0u);
		CHECK(cbHud[31] == 0x002u);

		// 4. SlotRing::CommitHud leaves HUD triplets 0 on abandon and writes non-zero on commit
		SlotRing ring{};
		uint32_t slot = 0;
		CHECK(ring.Acquire(0, slot));
		ring.WriteInitial(slot, {120, 68, 1});
		CHECK(ring.Slot(slot).mask.IsZero());
		CHECK(ring.Slot(slot).grow.IsZero());
		CHECK(ring.Slot(slot).nearTiles.IsZero());
		CHECK(ring.Slot(slot).tiles.IsZero());
		ring.CommitHud(slot, {120, 68, 1}, {60, 34, 1}, {15, 9, 1}, {15, 9, 1});
		CHECK(ring.Slot(slot).mask.x == 120u && ring.Slot(slot).mask.y == 68u);
		CHECK(ring.Slot(slot).grow.x == 60u && ring.Slot(slot).nearTiles.x == 15u && ring.Slot(slot).tiles.x == 15u);

		// 5. EvaluateCleanerUiGate: usable is independent of measureSuspended (Spec §7.1)
		CleanerUiGateInputs g{};
		g.opticalEnabled = true;
		g.opticalActive = true;
		g.f1ProgramsValid = true;
		g.f2ProgramsValid = true;
		g.layerRequested = true;
		g.measureSuspended = false;
		auto dec = EvaluateCleanerUiGate(g);
		CHECK(dec.usable && dec.active && dec.layerUsable);
		g.measureSuspended = true;
		dec = EvaluateCleanerUiGate(g);
		CHECK(dec.usable && !dec.active);
		g.measureSuspended = false;
		g.quads = false;
		CHECK(!EvaluateCleanerUiGate(g).usable && std::strcmp(EvaluateCleanerUiGate(g).reason, "not_quads") == 0);
		g.quads = true;
		g.opticalCommitting = false;
		CHECK(!EvaluateCleanerUiGate(g).usable && std::strcmp(EvaluateCleanerUiGate(g).reason, "no_optical_commit") == 0);
		g.opticalCommitting = true;
		g.crashLatched = true;
		dec = EvaluateCleanerUiGate(g);
		CHECK(!dec.usable && !dec.active);

		// 6. The stamp: never 0, what fresh buffers have, nor above 8 bits, and 255 pairs until it comes back
		uint32_t stamp = 0;
		bool stampOk = true;
		for (uint32_t i = 1; i <= 1000u; ++i)
		{
			stamp = NextHudStamp(stamp);
			stampOk = stampOk && stamp == (i - 1u) % 255u + 1u && stamp >= 1u && stamp <= 255u;
		}
		CHECK(stampOk);

		// 7. What an earlier pair left: of one of the last 8, and with a layer if this one goes by it (Auto's probes have none)
		CHECK(!HudHistoryValid(1u, 0u, true, true));
		CHECK(HudHistoryValid(8u, 7u, true, true) && HudHistoryValid(8u, 7u, true, false) && HudHistoryValid(8u, 7u, false, false));
		CHECK(!HudHistoryValid(8u, 7u, false, true));
		CHECK(HudHistoryValid(9u, 7u, true, true) && HudHistoryValid(15u, 7u, true, true) && !HudHistoryValid(16u, 7u, true, true));
		CHECK(!HudHistoryValid(7u, 7u, true, true) && !HudHistoryValid(6u, 7u, true, true));
		// Not over a reset, whether its own pair was committed (9 on) or not (and the next one is 10 on)
		CHECK(NextHudPair(7u, false) == 8u && !HudHistoryValid(NextHudPair(7u, true), 7u, true, true));
		CHECK(!HudHistoryValid(NextHudPair(NextHudPair(7u, true), false), 7u, true, true));
		CHECK(HudHistoryValid(NextHudPair(NextHudPair(7u, true), false), NextHudPair(7u, true), true, true));
	}
} // namespace

void TestComposeWave32Gate()
{
	using namespace OpticalD3d12Policy;
	ComposeWave32Inputs g{};
	g.iniEnabled = true;
	g.isRdna2 = true;
	g.shaderModel = 0x66u;
	g.waveOps = true;
	g.waveLaneMin = 32u;
	g.waveLaneMax = 64u;
	g.programsValid = true;
	const auto reason = [](const ComposeWave32Inputs& in) { return std::string_view(EvaluateComposeWave32Gate(in).reason); };
	CHECK(EvaluateComposeWave32Gate(g).enabled && reason(g) == "ok");
	{ auto t = g; t.iniEnabled = false; CHECK(!EvaluateComposeWave32Gate(t).enabled && reason(t) == "disabled"); t.envOverride = 1; CHECK(EvaluateComposeWave32Gate(t).enabled); }
	{ auto t = g; t.envOverride = 0; CHECK(!EvaluateComposeWave32Gate(t).enabled && reason(t) == "disabled"); }
	{ auto t = g; t.isRdna2 = false; CHECK(!EvaluateComposeWave32Gate(t).enabled && reason(t) == "not_rdna2"); }
	{ auto t = g; t.shaderModel = 0x65u; CHECK(!EvaluateComposeWave32Gate(t).enabled && reason(t) == "no_sm66"); t.shaderModel = 0u; CHECK(reason(t) == "no_sm66"); t.shaderModel = 0x68u; CHECK(EvaluateComposeWave32Gate(t).enabled); }
	{ auto t = g; t.waveOps = false; CHECK(!EvaluateComposeWave32Gate(t).enabled && reason(t) == "no_wave32"); }
	{ auto t = g; t.waveLaneMin = 64u; CHECK(!EvaluateComposeWave32Gate(t).enabled && reason(t) == "no_wave32"); }
	{ auto t = g; t.waveLaneMin = 4u; t.waveLaneMax = 16u; CHECK(!EvaluateComposeWave32Gate(t).enabled && reason(t) == "no_wave32"); }
	{ auto t = g; t.programsValid = false; CHECK(!EvaluateComposeWave32Gate(t).enabled && reason(t) == "no_program"); }
}

int main()
{
	TestComposeWave32Gate();
	TestGatePriorityOrder();
	Test51WordRootConstantsAndMapSizing();
	TestRingRetirementAndExhaustion();
	TestStateMachine100kFuzz();
	TestT0AndBarriers();
	TestTier4CleanerUiPolicyAndHudRing();

	std::printf("optical_d3d12_test: %llu checks, %llu failed\n",
		static_cast<unsigned long long>(gChecks),
		static_cast<unsigned long long>(gFailed));
	return gFailed == 0 ? 0 : 1;
}
