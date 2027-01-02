// SPDX-License-Identifier: GPL-3.0-or-later
// W1d-C: Unit & 100,000-sequence fuzz test for OpticalD3d12Policy (device gate,
// 128-slot fence-retired ring, 51-word RootConstWordTracker, odd MV map sizing,
// and OpticalD3d12StateMachine invariants).

#include "HudlessColors.h"
#include "HudByAlphaPolicy.h"
#include "MfgPort/OpticalD3d12Policy.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string_view>
#include <vector>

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
		}
		{
			OpticalD3d12GateInputs allBad{};
			allBad.envOverride = 0;
			allBad.iniEnabled = false;
			allBad.isVulkanRoute = true;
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

		// XeFG's formats, and nothing else
		CHECK(DxgiToOpticalVkFormat(24u) == VulkanPolicy::kOpticalVkFormatRgb10A2);
		CHECK(DxgiToOpticalVkFormat(28u) == VulkanPolicy::kOpticalVkFormatRgba8);
		CHECK(DxgiToOpticalVkFormat(29u) == VulkanPolicy::kOpticalVkFormatRgba8Srgb);
		CHECK(DxgiToOpticalVkFormat(87u) == VulkanPolicy::kOpticalVkFormatBgra8);
		CHECK(DxgiToOpticalVkFormat(91u) == VulkanPolicy::kOpticalVkFormatBgra8Srgb);
		CHECK(DxgiToOpticalVkFormat(10u) == 0u);
		CHECK(DxgiToOpticalVkFormat(27u) == 0u);
	}

	// XeFG's ten warps: which is which, and what the checks and the constants make of each
	void TestWarpKinds()
	{
		using namespace OpticalD3d12Policy;
		for (const auto& k : kWarpKinds)
		{
			const std::string_view sha = k.sha256;
			CHECK(sha.size() == 8u);
			CHECK(IsWarpSize(k.bytes));
			CHECK(FindWarpKind(k.program).bytes == k.bytes);
			CHECK(FindWarpKind(k.bytes, sha).program == k.program);
			CHECK(FindWarpKind(k.bytes + 4u, sha).program == 0u);
			CHECK(!(k.model16 && k.fullMotion) && !(k.normalDepth && k.fullMotion));
		}
		CHECK(!IsWarpSize(6108u) && !IsWarpSize(6032u));
		CHECK(FindWarpKind(42068u, "00000000").program == 0u);
		CHECK(FindWarpKind(0u).program == 0u);
		CHECK(FindWarpKind(7478u).model16 && FindWarpKind(7478u).packed && FindWarpKind(7478u).normalDepth);

		uint32_t w[51]{}, n[51]{};
		for (uint32_t i = 0; i < 51u; ++i) w[i] = 100u + i;
		NormalizeWarpWords(FindWarpKind(7423u), w, n);
		CHECK(std::memcmp(w, n, sizeof(w)) == 0);
		NormalizeWarpWords(FindWarpKind(7472u), w, n);
		CHECK(std::memcmp(w, n, 47u * 4u) == 0);
		CHECK(n[47] == w[50] && n[48] == w[47] && n[50] == w[49]); // scale, HDR, time
		NormalizeWarpWords(FindWarpKind(7430u), w, n);
		CHECK(n[22] == 0u && n[23] == 0u && n[21] == w[21] && n[50] == w[50]);

		// An 8-bit output: three images, whose frames may be read as sRGB. And one of an odd size
		ValidFixture fx;
		fx.Init(1366, 768, 683, 384, 0);
		CHECK(std::string_view(VulkanPolicy::CheckOpticalWarp(fx.warpIn).reason) == "unsupported_size"); // Vulkan has four sizes
		fx.warpIn.anySize = true;
		CHECK(VulkanPolicy::CheckOpticalWarp(fx.warpIn).ok);
		fx.warpIn.packed = fx.compIn.packed = true;
		CHECK(std::string_view(VulkanPolicy::CheckOpticalWarp(fx.warpIn).reason) == "frame_format");
		fx.warpIn.frameA = MakeTex(0x1002, 1366, 768, 29u, true);
		fx.warpIn.frameB = MakeTex(0x1003, 1366, 768, 91u, true);
		CHECK(std::string_view(VulkanPolicy::CheckOpticalWarp(fx.warpIn).reason) == "warp_uav_format");
		for (int i = 0; i < 3; ++i) fx.compIn.warpU[i] = fx.compIn.compT[i] = fx.warpIn.u[i] = MakeTex(0x2001 + i, 1366, 768, 28u);
		fx.compIn.warpU[3] = fx.compIn.compT[3] = fx.warpIn.u[3] = {};
		CHECK(VulkanPolicy::CheckOpticalWarp(fx.warpIn).ok);
		fx.compIn.t0WrittenInWindow = true;
		CHECK(std::string_view(VulkanPolicy::CheckOpticalComposition(fx.compIn).reason) == "output_format");
		fx.compIn.outU0 = MakeTex(0x4001, 1366, 768, 29u, true);
		CHECK(std::string_view(VulkanPolicy::CheckOpticalComposition(fx.compIn).reason) == "output_format"); // written as what it is
		fx.compIn.outU0 = MakeTex(0x4001, 1366, 768, 87u, true);
		CHECK(VulkanPolicy::CheckOpticalComposition(fx.compIn).ok);
		fx.warpIn.packed = false;
		CHECK(!VulkanPolicy::CheckOpticalWarp(fx.warpIn).ok);

		ValidFixture odd;
		odd.Init(1367, 769, 683, 385, 0);
		odd.warpIn.anySize = true;
		CHECK(std::string_view(VulkanPolicy::CheckOpticalWarp(odd.warpIn).reason) == "half_size");
		odd.wWords[28] = odd.wWords[30] = 684u;
		odd.wWords[29] = odd.wWords[31] = 385u;
		odd.warpIn.x = 86u;
		odd.warpIn.y = 25u;
		CHECK(VulkanPolicy::CheckOpticalWarp(odd.warpIn).ok);
		CHECK(VulkanPolicy::OpticalComposeQuadAllowed(0u, 0u, 1367u, 769u, true));
		CHECK(!VulkanPolicy::OpticalComposeQuadAllowed(0u, 0u, 1367u, 769u));
		CHECK(!VulkanPolicy::OpticalComposeQuadAllowed(3u, 0u, 1367u, 769u, true));
		{
			auto sm = std::make_unique<OpticalD3d12StateMachine>();
			sm->BeginExecute(false, 0x5000);
			CHECK(sm->OnWarp(odd.warpIn, odd.mapIn, 0, false, false).emitIndirect);
			sm->OnBarrierTransition(0x7070, kStateUnorderedAccess, kStateNonPixelShaderResource, false);
			const auto c = sm->OnCompose(odd.compIn, 0x7070);
			CHECK(c.emitNewCompose && c.useQuads && c.quadArgs.x == 86u && c.quadArgs.y == 49u);
		}

		// Motion vectors of the output's size: each pixel has its own, and there's no depth
		ValidFixture full;
		full.Init(1920, 1080, 1920, 1080, 0);
		full.mapIn.fullMotion = true;
		full.mapIn.depth = {};
		CHECK(std::string_view(VulkanPolicy::CheckMotionMap(full.mapIn).reason) == "mv_full_dims"); // w[18..19] aren't set
		full.wWords[49] = 1u;
		CHECK(VulkanPolicy::CheckMotionMap(full.mapIn).ok);
		full.wWords[49] = 0u;
		full.wWords[18] = VulkanPolicy::OpticalFloatToUintBits(1.0f / 1920.0f);
		full.wWords[19] = VulkanPolicy::OpticalFloatToUintBits(1.0f / 1080.0f);
		CHECK(VulkanPolicy::CheckMotionMap(full.mapIn).ok);
		full.wWords[16] = 960u;
		CHECK(!VulkanPolicy::CheckMotionMap(full.mapIn).ok);

		// Model 16's flow map
		CHECK(FlowMapBytes(480u, 270u) == 480ull * 270ull * 8ull);
		CHECK(!FlowMapGridAllowed(1u, 270u) && !FlowMapGridAllowed(480u, 1u) && FlowMapGridAllowed(2u, 2u));
		uint32_t gx = 0, gy = 0;
		FlowMapGroups(481u, 270u, gx, gy);
		CHECK(gx == 61u && gy == 34u);
		ValidFixture m16;
		m16.Init(1920, 1080, 960, 540, 0);
		m16.wWords[36] = 480u;
		m16.wWords[37] = 270u;
		m16.wWords[46] = 512u;
		m16.wWords[47] = VulkanPolicy::OpticalFloatToUintBits(4.0f);
		auto word = [](uint32_t v) { return VulkanPolicy::OpticalUintBitsToFloat(v); };
		uint32_t cb[64]{};
		PackD3d12FlowMapCbv(m16.wWords.data(), cb);
		CHECK(cb[0] == 480u && cb[1] == 270u && cb[2] == 512u);
		CHECK(word(cb[4]) == 0.5f && word(cb[5]) == 0.5f); // 0.25 cells in a pixel, times 4, at half the time
		PackD3d12WarpMapCbv(m16.wWords.data(), cb, true);
		CHECK(word(cb[8]) == 1920.0f && word(cb[9]) == 1080.0f && cb[12] == 479u && cb[14] == 480u);
		PackD3d12WarpMapCbv(m16.wWords.data(), cb);
		CHECK(word(cb[8]) == 1919.0f && cb[14] == 512u);
		// The compositions and Cleaner UI's passes read the same map, and know by the output's size behind their constants that it is one
		const auto readsMap = [&](const uint32_t* step, const uint32_t* last, const uint32_t* frame) {
			return word(step[0]) == 1920.0f && word(step[1]) == 1080.0f && word(step[3]) == 0.5f && last[0] == 479u && last[1] == 269u && last[2] == 480u &&
				word(frame[0]) == 1920.0f && word(frame[1]) == 1080.0f;
		};
		uint32_t c[18]{};
		PackD3d12ComposeMapCbv(c, m16.wWords.data(), cb, true);
		CHECK(readsMap(cb + 24, cb + 28, cb + 48));
		PackD3d12ComposeMapCbv(c, m16.wWords.data(), cb);
		CHECK(cb[48] == 0u && cb[49] == 0u && word(cb[24]) == 1919.0f && cb[30] == 512u && word(cb[26]) == 4.0f);
		uint32_t hud[64]{};
		PackD3d12HudWarpCbv(m16.wWords.data(), 0x105u, true, hud, true);
		CHECK(readsMap(hud + 24, hud + 28, hud + 48) && hud[31] == 0x105u);
		PackD3d12HudWarpCbv(m16.wWords.data(), 0x105u, true, hud);
		CHECK(hud[48] == 0u && word(hud[24]) == 1919.0f && hud[30] == 512u);

		// Sharper motion from the splat of XeFG's warp: only one that has a cell for each vector, whole, and as the warp has read it
		{
			const uint32_t* w = m16.wWords.data();
			D3d12DescriptorInfo splat{};
			splat.resource = 0x6060;
			splat.isBuffer = true;
			splat.gpuVa = 0x40000u;
			splat.bytes = 960ull * 540ull * 8ull;
			const auto says = [&](const D3d12DescriptorInfo& d, bool untouched, const char* what) { return std::strcmp(CheckXefgSplat(w, d, untouched), what) == 0; };
			CHECK(says(splat, true, "ok") && says(splat, false, "splat_touched"));
			auto other = splat;
			other.bytes -= 4u;
			CHECK(says(other, true, "splat_size"));
			other = splat;
			other.gpuVa = 0u;
			CHECK(says(other, true, "splat_view"));
			other = splat;
			other.isBuffer = false;
			CHECK(says(other, true, "splat_view"));
			CHECK(says({}, true, "splat_view"));
			auto scaled = m16.wWords;
			scaled[16] = 480u;
			CHECK(std::strcmp(CheckXefgSplat(scaled.data(), splat, true), "grid_scale") == 0);
			scaled = m16.wWords;
			scaled[16] = scaled[17] = scaled[12] = scaled[13] = 0u;
			CHECK(std::strcmp(CheckXefgSplat(scaled.data(), splat, true), "grid_scale") == 0);

			// The rows of this mod's columns are a cell longer. Nothing else of the constants changes, bar the jitter
			uint32_t columns[64]{}, xefg[64]{};
			const uint32_t jitter[2] = { VulkanPolicy::OpticalFloatToUintBits(0.25f), VulkanPolicy::OpticalFloatToUintBits(-0.125f) };
			PackD3d12ComposeMapCbv(c, w, columns, true);
			std::copy(std::begin(columns), std::end(columns), xefg);
			SetXefgSplat(w, jitter, xefg);
			CHECK(columns[18] == 961u && xefg[18] == 960u && columns[19] == 540u && word(xefg[16]) == 0.25f && word(xefg[17]) == -0.125f);
			for (int i = 0; i < 64; ++i)
				CHECK(i == 16 || i == 17 || i == 18 || columns[i] == xefg[i]);
		}

		// XeFG may use the memory of model 16's flow again before the composition, which reads the map of it
		for (const bool copied : { false, true })
		{
			ValidFixture t;
			t.Init(1920, 1080, 960, 540, 0);
			t.warpIn.flowCopied = copied;
			auto sm = std::make_unique<OpticalD3d12StateMachine>();
			sm->BeginExecute(false, 0x5000);
			CHECK(sm->OnWarp(t.warpIn, t.mapIn, 0, false, false).emitIndirect);
			sm->OnBarrierTransition(t.warpIn.flow.handle, kStateNonPixelShaderResource, kStateUnorderedAccess, false);
			sm->OnBarrierTransition(0x7070, kStateUnorderedAccess, kStateNonPixelShaderResource, false);
			CHECK(sm->OnCompose(t.compIn, 0x7070).emitNewCompose == copied);
		}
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

		// 1. SlotTriplet::Near replaces Layer; Made is after the rest
		CHECK(kSlotTripletCount == 12u && SlotTripletByteOffset(SlotTriplet::Made) == 11u * 12u && kSlotArgsBytes <= 256u);
		CHECK(SlotTripletByteOffset(SlotTriplet::Near) == 8u * 12u);
		CHECK(SlotTripletByteOffset(SlotTriplet::Tiles) == 9u * 12u);

		// 2. Buffer sizing (the lists, 112 + (tx*ty*8 + tx*2)*4, and what DeltaHudBare.hlsl has after them, as the last of DeltaHudApart.hlsli's goes)
		const uint32_t tx = (1920u + 15u) / 16u; // 120
		const uint32_t ty = (1080u + 15u) / 16u; // 68
		CHECK(HudCountsAt(tx, ty) == 112ull + (uint64_t(tx) * ty * 8ull + uint64_t(tx) * 2ull) * 4ull);
		CHECK(HudListsBytes(tx, ty) == HudCountsAt(tx, ty) + (13ull + 2ull + uint64_t(tx) * ty * 93ull + 30ull * 17ull + 11ull) * 4ull); // squares of 4 x 4 tiles
		CHECK(HudListsBytes(tx, ty, false) == VulkanPolicy::DeltaHudListsBytes(1920u, 1080u, false));
		CHECK(HudListsBytes(tx, ty) == VulkanPolicy::DeltaHudListsBytes(1920u, 1080u) && HudCountsAt(tx, ty) == VulkanPolicy::DeltaHudCountsAt(1920u, 1080u));
		CHECK(HudSmallBytes(tx, ty) == uint64_t(tx) * ty * 16ull); // 4 x 4 of a byte each
		CHECK(HudSwayBytes(tx, ty) == uint64_t(tx) * ty * 8ull);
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
		// By the game's pictures without interface: words that nothing else has
		CHECK(cbHud[0] == 0u && cbHud[1] == 0u && cbHud[52] == 0u && cbHud[53] == 0u);
		SetHudPicture(1921u, HudPicture::Rgb10A2, cbHud);
		CHECK(cbHud[52] == 7936u && HudPicturePitch(1920u) == 7680u && HudPictureBytes(1920u, 1080u) == 7680ull * 1080ull && cbHud[53] == 2u);
		SetHudBare(1u, true, true, true, 0x107u, cbHud);
		CHECK(cbHud[0] == 2u && cbHud[1] == 7u && cbHud[31] == 0x107u);
		SetHudBare(0u, true, false, false, 7u, cbHud);
		CHECK(cbHud[0] == 0u && cbHud[1] == 1u && cbHud[31] == 7u);
		SetHudBare(1u, false, true, true, 7u, cbHud); // only looked at: no list of what moves, and nothing goes by it
		CHECK(cbHud[0] == 2u && cbHud[1] == 0u);
		// Their formats, by DXGI's numbers: R8G8B8A8, B8G8R8A8 and R10G10B10A2, typed or not, and none that isn't the bits of the shown one
		CHECK(HudPictureOf(27u) == HudPicture::Rgba8 && HudPictureOf(28u) == HudPicture::Rgba8 && HudPictureOf(29u) == HudPicture::Rgba8);
		CHECK(HudPictureOf(87u) == HudPicture::Bgra8 && HudPictureOf(90u) == HudPicture::Bgra8 && HudPictureOf(91u) == HudPicture::Bgra8);
		CHECK(HudPictureOf(23u) == HudPicture::Rgb10A2 && HudPictureOf(24u) == HudPicture::Rgb10A2);
		CHECK(HudPictureOf(10u) == HudPicture::None && HudPictureOf(26u) == HudPicture::None && HudPictureOf(0u) == HudPicture::None);
		for (uint32_t format = 0u; format < 133u; ++format)
		{
			const uint32_t copied = HudPictureCopyFormat(format);
			CHECK(HudPictureOf(copied) == HudPictureOf(format) && copied != 23u && copied != 27u && copied != 90u && copied != 92u); // typed, of the same kind
			CHECK(HudShownFormat(format) == (format == 28u || format == 87u || format == 24u));
			CHECK(!HudShownFormat(format) || HudPictureOf(format) != HudPicture::None);
		}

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
		g.oddSize = true;
		CHECK(!EvaluateCleanerUiGate(g).usable && std::strcmp(EvaluateCleanerUiGate(g).reason, "odd_size") == 0);
		g.oddSize = false;
		g.opticalCommitting = false;
		CHECK(!EvaluateCleanerUiGate(g).usable && std::strcmp(EvaluateCleanerUiGate(g).reason, "no_optical_commit") == 0);
		g.opticalCommitting = true;
		g.crashLatched = true;
		dec = EvaluateCleanerUiGate(g);
		CHECK(!dec.usable && !dec.active);

		// 5b. A latch goes when what armed it hasn't been in a frame for a while, but never one that is there for making pipelines
		CHECK(!CrashLatchIdle(true, false, false, 5u, 1000u + kOpticalD3d12LatchIdleExecutes, 1000u));
		CHECK(CrashLatchIdle(true, false, false, 5u, 1001u + kOpticalD3d12LatchIdleExecutes, 1000u));
		CHECK(!CrashLatchIdle(true, false, true, 5u, 5000u, 1000u) && !CrashLatchIdle(true, false, false, 0u, 5000u, 0u));
		CHECK(!CrashLatchIdle(false, false, false, 5u, 5000u, 1000u) && !CrashLatchIdle(true, true, false, 5u, 5000u, 1000u));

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

// Whether the game's picture without interface is of use, by what the GPU counts of it
void TestHudBareWatch()
{
	using namespace OpticalD3d12Policy;
	constexpr uint32_t kTiles = 8160u; // 1920 x 1080
	struct Gpu
	{
		uint32_t counts[VulkanPolicy::kHudBareCounts]{};
		// A pair of real frames: tiles that moved, of them the ones that differ, and what goes along with the scene (less than 0: what doesn't)
		void Pair(uint32_t moved, uint32_t differ, int32_t along, uint32_t late = 0u)
		{
			counts[0] += differ; counts[1] += 1u; counts[2] += moved; counts[3] += uint32_t(along); counts[10] += late;
		}
	};
	const auto run = [&](HudBareWatch& watch, Gpu& gpu, uint32_t pairs, uint32_t moved, uint32_t differ, int32_t along, uint32_t late = 0u) {
		uint32_t looks = 0u;
		for (uint32_t i = 0; i < pairs; ++i)
		{
			if (watch.Use() || watch.Look()) gpu.Pair(moved, differ, along, late); // it's counted only when somebody goes by it
			watch.Pair(gpu.counts, kTiles);
			looks += watch.Look() ? 1u : 0u;
		}
		return looks;
	};
	{
		// A fine one: known after some movement, and soon where the interface stays while the scene goes far
		HudBareWatch watch, fast; Gpu gpu, quick;
		CHECK(watch.Use() && !watch.Known() && !watch.Look() && watch.By() == HudTier::CleanerUiBy::Looking);
		run(watch, gpu, 7u, 4000u, 300u, 0);
		CHECK(watch.Use() && !watch.Known());
		run(watch, gpu, 40u, 4000u, 300u, 0);
		CHECK(watch.Known() && watch.Share() == 7u && !watch.Lacks() && watch.By() == HudTier::CleanerUiBy::Hudless);
		run(fast, quick, 9u, 4000u, 300u, -100);
		CHECK(fast.Known());
		// The interface goes away: it stays known. Nothing moves: nothing is decided
		run(watch, gpu, 100u, 4000u, 0u, 0);
		run(watch, gpu, 5000u, 0u, 0u, 0);
		CHECK(watch.Use() && watch.Known());
		// Hardly anything but the interface moves
		run(watch, gpu, 400u, 100u, 90u, 0);
		CHECK(watch.Use() && watch.Known());
		// A flash of a moment is let go, more of it isn't
		run(watch, gpu, 8u, 8000u, 7000u, 0);
		CHECK(watch.Use());
		run(watch, gpu, 40u, 8000u, 7000u, 0);
		CHECK(!watch.Use() && !watch.Known() && watch.By() == HudTier::CleanerUiBy::HudlessWrong);
	}
	{
		// The frame before's: it's never used, and looked at less and less often
		HudBareWatch watch; Gpu gpu;
		run(watch, gpu, 10u, 6000u, 5500u, 0, 5400u);
		CHECK(!watch.Use() && !watch.Known() && watch.Share() == 91u && watch.Late() == 98u && watch.By() == HudTier::CleanerUiBy::HudlessOther);
		const uint32_t first = run(watch, gpu, 400u, 6000u, 5500u, 0, 5400u), later = run(watch, gpu, 4000u, 6000u, 5500u, 0, 5400u);
		CHECK(!watch.Use() && first > 0u && later > 0u && later * 2u < first * 10u); // ten times as many pairs: less than half as often
		// And when the game gives a fine one, it's found
		run(watch, gpu, 3000u, 4000u, 300u, 0);
		CHECK(watch.Use() && watch.Known());
	}
	{
		// The shown picture once more: nothing differs, so it isn't known to be one without interface. Or there's none now, as in a film: it's
		// looked at again before long, however often that has been so
		HudBareWatch watch; Gpu gpu;
		run(watch, gpu, 500u, 6000u, 0u, 0);
		CHECK(!watch.Known() && !watch.Use() && watch.By() == HudTier::CleanerUiBy::HudlessHasHud);
		run(watch, gpu, 20000u, 6000u, 0u, 0);
		CHECK(run(watch, gpu, 400u, 6000u, 0u, 0) >= 8u);
		run(watch, gpu, 400u, 4000u, 300u, 0);
		CHECK(watch.Use() && watch.Known());
	}
	{
		// It lacks what is brightest: what differs goes with the scene. Not by a moment of it, and then that one isn't tried again
		HudBareWatch watch; Gpu gpu;
		run(watch, gpu, 9u, 6000u, 600u, 9 * 400);
		CHECK(!watch.Lacks() && watch.Along() == 6u);
		run(watch, gpu, 40u, 6000u, 600u, 9 * 400);
		CHECK(!watch.Use() && watch.Lacks() && !watch.Look() && watch.By() == HudTier::CleanerUiBy::HudlessLacks);
		CHECK(run(watch, gpu, 5000u, 6000u, 600u, 0) == 0u && !watch.Use());
	}
	{
		// Names and marks go with the scene as well: a few of those don't make it a bad one
		HudBareWatch watch; Gpu gpu;
		run(watch, gpu, 3000u, 6000u, 600u, 9 * 80);
		CHECK(watch.Use() && watch.Known() && !watch.Lacks() && watch.Along() == 1u);
	}
	{
		// Another buffer, with numbers of its own
		HudBareWatch watch; Gpu gpu;
		run(watch, gpu, 60u, 4000u, 300u, 0);
		CHECK(watch.Known());
		for (auto& c : gpu.counts) c = 0xDEADBEEFu;
		run(watch, gpu, 1u, 4000u, 4000u, 0);
		run(watch, gpu, 30u, 4000u, 300u, 0);
		CHECK(watch.Use() && watch.Known());
	}
	{
		// Where it's the only way: as the frame, nothing is cleaned, and the interface is seen as soon as there's any
		HudBareWatch watch; Gpu gpu;
		const auto alone = [&](uint32_t pairs, uint32_t moved, uint32_t differ, int32_t along) {
			for (uint32_t i = 0; i < pairs; ++i)
			{
				if (watch.Use() || watch.Look()) gpu.Pair(moved, differ, along);
				watch.Pair(gpu.counts, kTiles, false, true);
			}
		};
		alone(500u, 6000u, 0u, 0);
		CHECK(watch.Use() && !watch.Known() && watch.Same() && watch.Refusals() == 0u && watch.By() == HudTier::CleanerUiBy::HudlessSame);
		alone(9u, 4000u, 300u, 0);
		CHECK(watch.Use() && watch.Known() && !watch.Same() && watch.By() == HudTier::CleanerUiBy::Hudless);
		// Once it has had some, none now is fine as it is otherwise
		alone(50u, 4000u, 0u, 0);
		CHECK(watch.Use() && watch.Known() && !watch.Same());
		// And one that is another frame's is turned down here too
		HudBareWatch other; Gpu late;
		for (uint32_t i = 0; i < 10u; ++i)
		{
			late.Pair(6000u, 5500u, 0, 5400u);
			other.Pair(late.counts, kTiles, false, true);
		}
		CHECK(!other.Use() && !other.Same() && other.By() == HudTier::CleanerUiBy::HudlessOther);
		// It's looked at once more right away, then after 4, 8, 16 and 32 pairs, and never later than that. A fine one is found soon
		{
			HudBareWatch once; Gpu gone;
			uint32_t pair = 0u, gap = 0u;
			std::vector<uint32_t> gaps;
			const auto step = [&](uint32_t moved, uint32_t differ, int32_t with) {
				const bool counted = once.Use() || once.Look();
				if (counted) gone.Pair(moved, differ, with);
				once.Pair(gone.counts, kTiles, false, true, ++pair);
				if (!once.Use() && !once.Look()) ++gap;
				else if (gap) { gaps.push_back(gap); gap = 0u; }
			};
			for (uint32_t i = 0; i < 400u; ++i) step(6000u, 5500u, 0);
			CHECK(gaps.size() >= 6u && gaps[0] == 3u && gaps[1] == 7u && gaps[2] == 15u && gaps[3] == 31u && gaps[4] == 31u && gaps.back() == 31u);
			CHECK(!once.Use() && !once.Known() && once.Differs());
			for (uint32_t i = 0; i < 60u; ++i) step(4000u, 300u, 0);
			CHECK(once.Use() && once.Known());
			// After a cut a fine one stays one
			pair += kHudPairsKept + 1u;
			step(4000u, 300u, 0);
			CHECK(once.Use() && once.Known());
			// One that lacks something is left out for good, but only until there's another scene. What was on its way isn't judged with that
			for (uint32_t i = 0; i < 60u; ++i) step(6000u, 600u, 9 * 400);
			CHECK(!once.Use() && once.Lacks() && !once.Look());
			for (uint32_t i = 0; i < 500u; ++i) step(6000u, 600u, 0);
			CHECK(!once.Use() && !once.Look());
			pair += kHudPairsKept + 1u;
			gone.Pair(8000u, 8000u, 0);
			step(4000u, 300u, 0);
			CHECK(once.Use() && !once.Known() && !once.Lacks() && !once.Look() && once.By() == HudTier::CleanerUiBy::Looking);
			for (uint32_t i = 0; i < 7u; ++i) step(4000u, 4000u, 0); // of before the cut
			CHECK(once.Use() && !once.Known() && once.Refusals() == 0u);
			for (uint32_t i = 0; i < 40u; ++i) step(4000u, 300u, 0);
			CHECK(once.Use() && once.Known());
		}
		// A cut every 16 pairs: one with the learnt colors, which isn't used until it's known, gets there all the same. So does one that has only
		// just become right
		for (const bool matched : { true, false })
		{
			HudBareWatch often; Gpu seen;
			uint32_t pair = 0u;
			const auto step = [&](bool with, uint32_t moved, uint32_t differ) {
				if (often.Use() || often.Look()) seen.Pair(moved, differ, 0);
				pair += pair % 25u == 16u ? kHudPairsKept + 1u : 1u;
				often.Pair(seen.counts, kTiles, with, true, pair);
			};
			for (uint32_t i = 0; i < 100u; ++i) step(false, 6000u, 5900u);
			CHECK(!often.Known() && often.Share() == 98u);
			for (uint32_t i = 0; i < 80u; ++i) step(matched, 6000u, 240u);
			CHECK(often.Use() && often.Known() && often.Matched() == matched);
		}
		HudColorsLink link;
		CHECK(!link.Alone());
		link.SetAlone(true);
		link.Reset(); // where the picture comes from has nothing to do with its colors
		CHECK(link.Alone());
	}
	{
		// By the shown one's alpha: it's its own source, and the pairs of the one before aren't judged with it
		HudBareWatch watch; Gpu gpu;
		run(watch, gpu, 60u, 4000u, 300u, 0);
		CHECK(watch.Known());
		watch.Restart();
		CHECK(watch.Use() && !watch.Known() && watch.ByAlpha() == HudTier::CleanerUiBy::AlphaLooking);
		gpu.counts[0] += 4000u; gpu.counts[2] += 4000u; // what the other one left behind
		run(watch, gpu, 8u, 4000u, 4000u, 0);
		CHECK(watch.Use() && !watch.Known());
		run(watch, gpu, 60u, 4000u, 300u, 0);
		CHECK(watch.Known() && watch.ByAlpha() == HudTier::CleanerUiBy::Alpha);
		run(watch, gpu, 60u, 8000u, 7000u, 0);
		CHECK(!watch.Use() && watch.ByAlpha() == HudTier::CleanerUiBy::AlphaTurnedDown);
	}
	{
		// Which alpha is the one of no interface
		HudAlphaBase alpha;
		uint32_t counts[256]{};
		const auto frame = [&](uint32_t base, uint32_t others, uint32_t above) { counts[base] += 10000u; counts[(base + 100u) % 256u] += others; counts[255] += above; };
		CHECK(alpha.Base() == -1 && !alpha.Look(counts)); // nothing has been counted
		frame(0u, 0u, 500u);
		CHECK(!alpha.Look(counts) && alpha.Base() == -1); // once may be by half of the numbers
		frame(0u, 0u, 500u);
		CHECK(alpha.Look(counts) && alpha.Base() == 0 && alpha.Share() > 0.04f && alpha.Share() < 0.05f);
		CHECK(!alpha.Look(counts) && alpha.Base() == 0);
		frame(128u, 0u, 500u);
		CHECK(!alpha.Look(counts) && alpha.Base() == 0);
		frame(128u, 0u, 500u);
		CHECK(alpha.Look(counts) && alpha.Base() == 128);
		// All of it the same, and nothing that most has
		for (int i = 0; i < 2; ++i) { counts[255] += 10000u; alpha.Look(counts); }
		CHECK(alpha.Base() == -1);
		for (int i = 0; i < 3; ++i) { for (auto& c : counts) c += 40u; alpha.Look(counts); }
		CHECK(alpha.Base() == -1);
	}
	{
		// The constants of the passes by the pictures that are made here
		uint32_t cb[64]{};
		SetHudMade(1920u, 1u, cb);
		CHECK(cb[0] == 2u && cb[1] == 4u && cb[52] == HudPicturePitch(1920u) && cb[53] == static_cast<uint32_t>(HudPicture::Rgb10A2));
		// Its frame's copy is only there once the composition is
		SlotRing ring; ring.Reset();
		uint32_t slot = 0u;
		CHECK(ring.Acquire(0u, slot));
		ring.WriteInitial(slot, { 1u, 1u, 1u });
		CHECK(ring.Slot(slot).made.IsZero());
		ring.CommitHud(slot, { 1u, 1u, 1u }, {}, {}, {}, { 240u, 135u, 1u });
		CHECK(ring.Slot(slot).made == (DispatchArgs{ 240u, 135u, 1u }));
		ring.CommitHud(slot, { 1u, 1u, 1u }, {}, {}, {});
		CHECK(ring.Slot(slot).made.IsZero());
	}
	{
		HudBareWait wait; // both, or none after two pairs
		CHECK(!wait.Wait(true, true) && wait.Wait(false, true) && !wait.Wait(true, true));
		CHECK(wait.Wait(true, false) && wait.Wait(false, true) && !wait.Wait(true, false) && !wait.Wait(false, true));
		CHECK(!wait.Wait(false, false) && wait.Wait(false, true));
	}
}

// The same picture with colors that something changes afterwards, as ReShade's effects or RenoDX do, and who learns how
void TestHudBareWatchColors()
{
	using namespace OpticalD3d12Policy;
	using State = HudColorsLink::State;
	using Is = HudTier::CleanerUiBy;
	constexpr uint32_t kTiles = 8160u;
	struct Game
	{
		HudBareWatch watch;
		HudColorsLink link;
		uint32_t counts[VulkanPolicy::kHudBareCounts]{};
		uint32_t waited = 0u; // pairs until it was used
		uint32_t pair = 0u;   // the number of it, where it's known
		void Run(uint32_t pairs, uint32_t moved, uint32_t differ, int32_t along = 0, uint32_t late = 0u, bool matched = false)
		{
			for (uint32_t i = 0; i < pairs; ++i)
			{
				if (pair) ++pair;
				if (matched) link.MatchedPair();
				if (watch.Use() || watch.Look()) { counts[0] += differ; counts[1] += 1u; counts[2] += moved; counts[3] += uint32_t(along); counts[10] += late; }
				if (watch.Pair(counts, kTiles, link.Now() == State::Matched, link.Alone(), pair)) link.Judged(watch);
				waited = watch.Use() ? waited : waited + 1u;
			}
		}
	};
	{
		// Nearly all of it differs: it's asked for with the shown colors. It isn't used with them at once, but soon, and then it stays so
		Game g;
		CHECK(g.link.Judges(g.watch.By()));
		g.Run(9u, 6000u, 5800u);
		CHECK(!g.watch.Use() && g.watch.Refusals() == 1u && g.watch.Differs() && g.link.Now() == State::Asked && g.watch.By() == Is::HudlessWrong);
		CHECK(g.link.Judges(g.watch.By()));
		g.Run(1u, 6000u, 300u, 0, 0u, true);
		CHECK(g.link.Now() == State::Matched && g.watch.Matched() && !g.watch.Use() && g.watch.By() == Is::LookingMatched);
		g.Run(16u, 6000u, 300u, 0, 0u, true);
		CHECK(!g.watch.Use()); // the first ones were still the game's own, and these are looked at
		g.Run(40u, 6000u, 300u, 0, 0u, true);
		CHECK(g.watch.Use() && g.watch.Known() && g.watch.By() == Is::HudlessMatched && HudTier::GoesByHudless(g.watch.By()) && !g.link.Failed());
		g.Run(3000u, 6000u, 300u, 0, 0u, true);
		CHECK(g.watch.Use() && g.link.Now() == State::Matched && g.link.Judges(g.watch.By()));
		// Something else changes the colors now: it isn't used, but as they were right what was learnt isn't thrown away at once (v23.1, 896d02c)
		g.Run(40u, 6000u, 3600u, 0, 0u, true);
		CHECK(!g.watch.Use() && g.link.Now() == State::Matched && g.link.Rests() && !g.link.Another());
		// Only after a while, and then the game's own is looked at again
		uint32_t kept = 0u;
		for (; kept < 10000u && g.link.Now() == State::Matched; ++kept)
			g.Run(1u, 6000u, 3600u, 0, 0u, true);
		CHECK(!g.watch.Use() && g.link.Now() == State::Refused && !g.link.Rests() && kept > HudColorsLink::kTrusted * 8u && kept < HudColorsLink::kTrusted * 80u);
		g.link.Stopped(true);
		CHECK(g.link.Now() == State::Own && g.link.Failed());
		g.Run(120u, 6000u, 300u); // the next look can be 64 pairs after the last one
		CHECK(!g.watch.Matched() && g.watch.Use() && g.watch.Known() && g.watch.By() == Is::Hudless && !g.link.Failed());
	}
	{
		// A menu over a scene with learnt colors: nothing is as in the picture, for longer than anything else would be forgiven. It's back within two
		// seconds of 60 pairs, without having to learn anything again
		Game g;
		g.Run(9u, 6000u, 5800u);
		g.Run(100u, 6000u, 300u, 0, 0u, true);
		CHECK(g.watch.Use() && g.link.Now() == State::Matched && !g.link.Rests());
		g.Run(20000u, 6000u, 5900u, 0, 0u, true);
		CHECK(!g.watch.Use() && g.link.Now() == State::Matched && g.link.Rests() && g.link.Another());
		g.waited = 0u;
		g.Run(200u, 6000u, 300u, 0, 0u, true);
		CHECK(g.watch.Use() && g.watch.By() == Is::HudlessMatched && g.waited <= 120u && !g.link.Rests() && !g.link.Another());
		// One that turned out to be right in nothing yet isn't kept so
		Game once;
		once.Run(9u, 6000u, 5800u);
		once.Run(60u, 6000u, 5900u, 0, 0u, true);
		CHECK(once.link.Now() == State::Refused);
	}
	{
		// The same where it's the only way: the picture stays the one that it goes by, and its passes clean the first pair after the menu
		for (const bool matched : { false, true })
		{
			Game g;
			g.pair = 1u;
			g.link.SetAlone(true);
			if (matched) g.Run(9u, 6000u, 5800u);
			g.Run(100u, 6000u, 300u, 0, 0u, matched);
			const auto by = matched ? Is::HudlessMatched : Is::Hudless;
			CHECK(g.watch.Use() && g.watch.Known() && g.watch.By() == by && !g.watch.Holds());
			g.waited = 0u;
			g.Run(3000u, 6000u, 5900u, 0, 0u, matched);
			CHECK(g.watch.Holds() && g.watch.Use() && g.watch.Known() && g.watch.By() == Is::HudlessHeld && g.link.Now() == (matched ? State::Matched : State::Asked));
			CHECK(!HudTier::GoesByHudless(g.watch.By()) && HudTier::KnowsHudless(g.watch.By()));
			g.Run(20u, 6000u, 300u, 0, 0u, matched);
			CHECK(g.waited == 0u && !g.watch.Holds() && g.watch.By() == by && g.link.Now() == (matched ? State::Matched : State::Own) && !g.link.Rests());
			// But not for ever: then it's another picture after all, and is looked at anew
			g.Run(4200u, 6000u, 5900u, 0, 0u, matched);
			CHECK(!g.watch.Holds() && !g.watch.Use());
		}
		// A menu over a scene that stands still says nothing, and a picture that isn't known yet isn't held
		Game g;
		g.pair = 1u;
		g.link.SetAlone(true);
		g.Run(60u, 6000u, 5900u);
		CHECK(!g.watch.Holds() && !g.watch.Known() && g.link.Now() == State::Asked);
	}
	{
		// A film grain over the shown picture: the game's own is of use, but more differs than an interface does. It's in use all the same, and who
		// learns the colors is told. With them it's as any other picture, and one that they were no better for leaves the game's own in use (v24)
		Game g;
		g.Run(60u, 6000u, 300u);
		CHECK(g.watch.Use() && g.watch.Known() && !g.watch.Rough() && !g.link.Rough());
		g.Run(24u, 6000u, 1500u);
		CHECK(g.watch.Use() && !g.link.Rough()); // it may be a moment of the interface's
		g.Run(24u, 6000u, 1500u);
		CHECK(g.watch.Use() && g.watch.Known() && g.watch.Rough() && g.link.Rough() && g.link.Now() == State::Own);
		g.link.Stopped(true);
		CHECK(!g.link.Failed() && !g.link.Waits() && g.link.Now() == State::Own);
		g.Run(100u, 6000u, 200u, 0, 0u, true);
		CHECK(g.watch.Use() && g.watch.Matched() && !g.watch.Rough() && !g.link.Rough());
		Game less;
		less.Run(60u, 6000u, 300u);
		less.Run(40u, 6000u, 1500u);
		CHECK(less.link.Rough());
		less.Run(20u, 6000u, 300u);
		CHECK(!less.link.Rough());
	}
	{
		// With the learnt colors a part of the scene goes along, which they are wrong about. That isn't fine, but it isn't left for good
		Game g;
		g.Run(9u, 6000u, 5800u);
		g.Run(80u, 6000u, 600u, 9 * 80, 0u, true);
		CHECK(!g.watch.Use() && !g.watch.Lacks() && g.link.Now() == State::Refused);
	}
	{
		// Nothing differs with them: the picture may have the interface in it
		Game g;
		g.Run(9u, 6000u, 5800u);
		g.Run(100u, 6000u, 0u, 0, 0u, true);
		CHECK(!g.watch.Use() && g.link.Now() == State::Matched);
		g.Run(400u, 6000u, 0u, 0, 0u, true);
		CHECK(g.link.Now() == State::Refused);
	}
	{
		// The frame before's isn't one with other colors. And one that has been tried in vain leaves the verdict to others for a while
		Game g;
		g.Run(400u, 6000u, 5500u, 0, 5400u);
		CHECK(g.link.Now() == State::Own && g.watch.By() == Is::HudlessOther && !g.link.Judges(g.watch.By()));
		HudColorsLink link;
		link.Stopped(true);
		CHECK(link.Waits() && !link.Judges(Is::HudlessWrong) && !link.Judges(Is::Looking));
		link.TryAgain();
		CHECK(link.Judges(Is::HudlessWrong) && link.Judges(Is::Looking) && !link.Judges(Is::Hudless) && !link.Judges(Is::HudlessHasHud) && !link.Judges(Is::HudlessLacks));
	}
	{
		// After a loading screen, where nothing is alike, it's back within seconds and not a minute
		Game g;
		g.Run(60u, 4000u, 300u);
		CHECK(g.watch.Known());
		g.Run(1200u, 8000u, 7800u);
		CHECK(!g.watch.Use() && g.link.Now() == State::Asked);
		g.waited = 0u;
		g.Run(1000u, 4000u, 300u);
		CHECK(g.watch.Use() && g.watch.Known() && g.waited <= 100u && g.link.Now() == State::Own);
		// While one that differs in half of it is looked at less and less often, as before
		Game slow;
		slow.Run(2200u, 8000u, 4000u);
		slow.waited = 0u;
		slow.Run(3000u, 4000u, 300u);
		CHECK(slow.watch.Use() && slow.waited > 200u);
	}
}

void TestHudlessColors()
{
	using namespace HudlessColors;
	// Pixels of a made-up frame, a fifth of them under interface, which is translucent
	const auto pack = [](const Color& c) {
		const auto part = [](float v) { return uint32_t(std::clamp(v, 0.0f, 1.0f) * 1023.0f + 0.5f); };
		return part(c[0]) | part(c[1]) << 10 | part(c[2]) << 20;
	};
	const auto frame = [&](const auto& change, bool interface, uint32_t seed) {
		std::vector<Sample> samples;
		uint32_t state = seed;
		const auto random = [&] { state = state * 1664525u + 1013904223u; return float(state >> 8) / float(1u << 24); };
		for (uint32_t i = 0; i < 12000u; ++i)
		{
			const float light = random();
			const Color own{ light * (0.5f + 0.5f * random()), light * (0.6f + 0.4f * random()), light * (0.4f + 0.6f * random()) };
			Color shown = change(own);
			if (interface && i % 5u == 0u)
				for (uint32_t k = 0; k < 3u; ++k) shown[k] = i % 10u == 0u ? 0.95f : 0.3f * shown[k] + 0.05f;
			samples.push_back({ pack(own), pack(shown), 0.01f });
		}
		return samples;
	};
	const auto grade = [](const Color& c) { // a contrast curve, more saturation and a warm tint
		const float grey = 0.3f * c[0] + 0.6f * c[1] + 0.1f * c[2];
		Color out{};
		for (uint32_t k = 0; k < 3u; ++k)
		{
			const float v = std::clamp(grey + 1.25f * (c[k] - grey), 0.0f, 1.0f);
			out[k] = std::pow(v, 0.8f) * (k == 0u ? 1.0f : k == 1u ? 0.96f : 0.88f);
		}
		return out;
	};
	const auto same = [](const Color& c) { return c; };
	const auto graded = Learn(frame(grade, true, 1u));
	CHECK(graded.Known() && !graded.Plain() && graded.over && graded.fits > 0.75f && graded.moves > 0.02f);
	// Of another frame, all that isn't interface is as the map says
	const auto others = frame(grade, false, 77u);
	CHECK(graded.Fits(others) > 0.98f && graded.Fits(frame(same, false, 77u)) < 0.3f);
	double off = 0.0;
	for (const auto& s : others)
	{
		const Color y = graded(Unpack(s.bare)), seen = Unpack(s.shown);
		off += (std::max)({ std::abs(y[0] - seen[0]), std::abs(y[1] - seen[1]), std::abs(y[2] - seen[2]) });
	}
	CHECK(off / others.size() < 0.006);
	// What the pass reads of it: the curves' ends, and the cube's middle for nothing
	std::vector<uint32_t> words(Words);
	graded.Pack(words.data());
	CHECK(std::bit_cast<float>(words[0]) == graded.slack && std::bit_cast<float>(words[1]) == graded.slackAround && words[2] == graded.change);
	CHECK((words[Head + 10u] >> 16) == (words[Head + 11u] & 0xFFFFu));
	Map empty;
	std::vector<uint32_t> nothing(Words);
	empty.Pack(nothing.data());
	CHECK(nothing[Head + CurveWords] == (1023u | 1023u << 11 | 511u << 22));
	// The same colors, no interface over them, no colors at all, and another picture
	CHECK(Learn(frame(same, true, 3u)).Known() && Learn(frame(same, true, 3u)).Plain());
	CHECK(Learn(frame(grade, false, 4u)).Known() && !Learn(frame(grade, false, 4u)).over);
	CHECK(!Learn(frame([](const Color&) { return Color{ 0.02f, 0.02f, 0.02f }; }, true, 5u)).Known());
	auto torn = frame(grade, true, 6u);
	for (size_t i = 0; i < torn.size(); ++i) torn[i].shown = torn[(i * 7919u + 13u) % torn.size()].shown;
	CHECK(!Learn(torn).Known());
	// A film grain over the frame, of as many steps at most, by itself and with other colors (HudGrain.h). Without interface all of it is as the map says,
	// which is when the pass takes the shown one's pixel
	const auto grainy = [&](const auto& change, bool interface, float steps, bool colored, uint32_t seed) {
		auto samples = frame(change, interface, seed);
		uint32_t state = seed * 31u + 7u;
		const auto dot = [&] { state = state * 1664525u + 1013904223u; return (float(state >> 8) / float(1u << 24) * 2.0f - 1.0f) * steps / 255.0f; };
		for (auto& s : samples)
		{
			Color c = Unpack(s.shown);
			const float one = dot();
			for (float& v : c) v += colored ? dot() : one;
			s.shown = pack(c);
		}
		return samples;
	};
	for (const float steps : { 2.0f, 6.0f, 12.0f })
	{
		const bool colored = steps == 6.0f;
		const auto map = Learn(grainy(same, true, steps, colored, 8u));
		CHECK(map.Known() && !map.Plain() && map.over && map.grain == (steps > 3.0f));
		CHECK(map.slack > steps / 255.0f && map.slack <= 0.065f);
		CHECK(map.Fits(grainy(same, false, steps, colored, 9u)) > 0.98f);
		// Without regard to it, as it was before: with more than a few steps the picture is of no use
		CHECK(Learn(grainy(same, true, steps, colored, 8u), false).Known() == (steps < 3.0f));
	}
	CHECK(Learn(grainy(grade, true, 12.0f, true, 10u)).Known());
	// That's not what it is where the shown one is only ever darker there, as under a shadow or a dirty glass, nor with far more than a grain
	auto darker = frame(same, true, 11u);
	for (size_t i = 0; i < darker.size(); ++i)
	{
		Color c = Unpack(darker[i].shown);
		for (float& v : c) v -= i % 3u == 0u ? 0.08f : 0.0f;
		darker[i].shown = pack(c);
	}
	CHECK(!Learn(darker).grain);
	CHECK(!Learn(grainy(same, true, 40.0f, false, 12u)).Known());
}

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
	TestHudBareWatch();
	TestHudBareWatchColors();
	TestHudlessColors();
	TestComposeWave32Gate();
	TestGatePriorityOrder();
	Test51WordRootConstantsAndMapSizing();
	TestWarpKinds();
	TestRingRetirementAndExhaustion();
	TestStateMachine100kFuzz();
	TestT0AndBarriers();
	TestTier4CleanerUiPolicyAndHudRing();

	std::printf("optical_d3d12_test: %llu checks, %llu failed\n",
		static_cast<unsigned long long>(gChecks),
		static_cast<unsigned long long>(gFailed));
	return gFailed == 0 ? 0 : 1;
}
