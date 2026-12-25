// Unit tests for MvEdgeFixPolicy.h (v17r77 MV edge pre-pass).
#include "MvEdgeFixPolicy.h"
#include "XeFgEnabler.h"

#include <cmath>
#include <cstdio>
#include <cstring>

using namespace MvEdgeFixPolicy;

namespace
{
	int gChecks = 0;
	int gFailures = 0;

	void Check(bool cond, const char* expr, int line)
	{
		++gChecks;
		if (!cond)
		{
			++gFailures;
			std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
		}
	}

	bool Near(float a, float b, float eps = 1e-4f)
	{
		return std::fabs(a - b) <= eps;
	}

	bool Near2(Float2 a, Float2 b, float eps = 1e-4f)
	{
		return Near(a.x, b.x, eps) && Near(a.y, b.y, eps);
	}
}

#define CHECK(cond) Check((cond), #cond, __LINE__)

int main()
{
	// 1. Env parsing (narrow + wide, trimming, invalid values -> Off)
	{
		CHECK(ParseModeString("") == Mode::Off);
		CHECK(ParseModeString("0") == Mode::Off);
		CHECK(ParseModeString("1") == Mode::EdgeOnly);
		CHECK(ParseModeString("2") == Mode::DilateAndEdge);
		CHECK(ParseModeString("  1\r\n") == Mode::EdgeOnly);
		CHECK(ParseModeString("\t2 ") == Mode::DilateAndEdge);
		CHECK(ParseModeString("3") == Mode::Off);
		CHECK(ParseModeString("true") == Mode::Off);

		CHECK(ParseModeWide(L"") == Mode::Off);
		CHECK(ParseModeWide(L"0") == Mode::Off);
		CHECK(ParseModeWide(L"1") == Mode::EdgeOnly);
		CHECK(ParseModeWide(L"2") == Mode::DilateAndEdge);
		CHECK(ParseModeWide(L" 2\n") == Mode::DilateAndEdge);
		CHECK(ParseModeWide(L"9") == Mode::Off);
	}

	// 2. Car bumper edge case (inverted depth, finite planes, Mode 1)
	// Grid 7x7: rows y<=3 are near car (rz=0.50 -> ~0.2m), rows y>=4 are far road (rz=0.02 -> ~5m).
	// Car interior has MV=(0, 0); road has MV=(0, 20); bumper edge row y=3 carries blended MV=(0, 10).
	{
		constexpr int W = 7, H = 7;
		auto sampleDepthInv = [](int, int y) noexcept -> float {
			return (y <= 3) ? 0.50f : 0.02f;
		};
		auto sampleMv = [](int, int y) noexcept -> Float2 {
			if (y < 3) return { 0.0f, 0.0f };
			if (y == 3) return { 0.0f, 10.0f }; // blended bumper edge
			return { 0.0f, 20.0f };             // fast road
		};

		// Mode 1 on edge texel (3, 3): must replace blended (0, 10) with car MV (0, 0).
		const auto planes = ResolvePlanesForMeters(0.1f, 1000.0f);
		CHECK(!planes.ratioOnly);
		const Float2 edgeOut = ComputePixel(3, 3, W, H, Mode::EdgeOnly,
			true, planes.ratioOnly, planes.nearPlane, planes.farPlane, { 0.0f, 0.0f },
			sampleMv, sampleDepthInv);
		CHECK(Near2(edgeOut, { 0.0f, 0.0f }));

		// Mode 1 on road texel (3, 4) right below bumper: nothing farther within 2 texels -> keeps road MV.
		const Float2 roadOut = ComputePixel(3, 4, W, H, Mode::EdgeOnly,
			true, planes.ratioOnly, planes.nearPlane, planes.farPlane, { 0.0f, 0.0f },
			sampleMv, sampleDepthInv);
		CHECK(Near2(roadOut, { 0.0f, 20.0f }));

		// Folded unjitter delta is added to the chosen MV.
		const Float2 edgeWithDelta = ComputePixel(3, 3, W, H, Mode::EdgeOnly,
			true, planes.ratioOnly, planes.nearPlane, planes.farPlane, { 0.25f, -0.5f },
			sampleMv, sampleDepthInv);
		CHECK(Near2(edgeWithDelta, { 0.25f, -0.5f }));

		// 3. Non-inverted depth (depthInverted=false): flipped depth values give identical result.
		auto sampleDepthStd = [&](int x, int y) noexcept -> float {
			return 1.0f - sampleDepthInv(x, y);
		};
		const Float2 stdEdgeOut = ComputePixel(3, 3, W, H, Mode::EdgeOnly,
			false, planes.ratioOnly, planes.nearPlane, planes.farPlane, { 0.0f, 0.0f },
			sampleMv, sampleDepthStd);
		const Float2 stdRoadOut = ComputePixel(3, 4, W, H, Mode::EdgeOnly,
			false, planes.ratioOnly, planes.nearPlane, planes.farPlane, { 0.0f, 0.0f },
			sampleMv, sampleDepthStd);
		CHECK(Near2(stdEdgeOut, edgeOut));
		CHECK(Near2(stdRoadOut, roadOut));

		// 4. Missing near/far (ratioOnly=true) still catches the bumper edge.
		const auto noPlanes = ResolvePlanesForMeters(0.0f, 0.0f);
		CHECK(noPlanes.ratioOnly);
		CHECK(Near(noPlanes.nearPlane, 1.0f));
		CHECK(noPlanes.farPlane > 1e6f);
		const Float2 ratioOut = ComputePixel(3, 3, W, H, Mode::EdgeOnly,
			true, noPlanes.ratioOnly, noPlanes.nearPlane, noPlanes.farPlane, { 0.0f, 0.0f },
			sampleMv, sampleDepthInv);
		CHECK(Near2(ratioOut, { 0.0f, 0.0f }));

		// 5. Infinite far planes: both (0, n) and (n, 0) normalize to near=n, far=1e7 and catch the bumper edge.
		const auto infA = ResolvePlanesForMeters(0.0f, 0.1f);
		const auto infB = ResolvePlanesForMeters(0.1f, 0.0f);
		CHECK(!infA.ratioOnly && Near(infA.nearPlane, 0.1f) && infA.farPlane > 1e6f);
		CHECK(!infB.ratioOnly && Near(infB.nearPlane, 0.1f) && infB.farPlane > 1e6f);
		const Float2 infOutA = ComputePixel(3, 3, W, H, Mode::EdgeOnly,
			true, infA.ratioOnly, infA.nearPlane, infA.farPlane, { 0.0f, 0.0f },
			sampleMv, sampleDepthInv);
		const Float2 infOutB = ComputePixel(3, 3, W, H, Mode::EdgeOnly,
			true, infB.ratioOnly, infB.nearPlane, infB.farPlane, { 0.0f, 0.0f },
			sampleMv, sampleDepthInv);
		CHECK(Near2(infOutA, { 0.0f, 0.0f }));
		CHECK(Near2(infOutB, { 0.0f, 0.0f }));

		// 6. Mode 2 (dilate 3x3 + edge): road texel (3, 4) adjacent to bumper dilates from nearest car depth.
		const Float2 dilateRoadOut = ComputePixel(3, 4, W, H, Mode::DilateAndEdge,
			true, planes.ratioOnly, planes.nearPlane, planes.farPlane, { 0.0f, 0.0f },
			sampleMv, sampleDepthInv);
		CHECK(Near2(dilateRoadOut, { 0.0f, 0.0f }));
	}

	// 7. Flat background: no farther neighbor -> MV stays untouched in both Mode 1 and Mode 2.
	{
		constexpr int W = 5, H = 5;
		auto flatDepth = [](int, int) noexcept -> float { return 0.25f; };
		auto varyingMv = [](int x, int y) noexcept -> Float2 {
			return { static_cast<float>(x) * 2.0f, static_cast<float>(y) * -3.0f };
		};
		const auto planes = ResolvePlanesForMeters(0.1f, 500.0f);
		const Float2 m1 = ComputePixel(2, 2, W, H, Mode::EdgeOnly,
			true, planes.ratioOnly, planes.nearPlane, planes.farPlane, { 0.0f, 0.0f },
			varyingMv, flatDepth);
		const Float2 m2 = ComputePixel(2, 2, W, H, Mode::DilateAndEdge,
			true, planes.ratioOnly, planes.nearPlane, planes.farPlane, { 0.0f, 0.0f },
			varyingMv, flatDepth);
		CHECK(Near2(m1, { 4.0f, -6.0f }));
		// In Mode 2 with identical depths, strictly-greater (d > bd) keeps first 3x3 texel (1,1) = (2, -3).
		CHECK(Near2(m2, { 2.0f, -3.0f }));
	}

	// 8. Activation policy: env 0/1/2, formats, shared, compute, compile, size mismatch,
	//    and Mortal Shell 2 padded depth (1496x632 resource with 1494x630 subrect) not skipped.
	{
		ActivationInputs base{};
		base.mode = Mode::EdgeOnly;
		base.hudComputeReady = true;
		base.wantShared = false;
		base.mvResourceValid = true;
		base.depthResourceValid = true;
		base.mvFormatSupported = IsSupportedMvFormat(kFmtR16G16Float);
		base.depthFormatSupported = IsSupportedDepthFormat(kFmtR32G8X24Typeless);
		base.shaderReady = true;
		base.mvSubrectW = 1280u;
		base.mvSubrectH = 720u;
		base.depthSubrectW = 1280u;
		base.depthSubrectH = 720u;

		auto dOk = EvaluateActivation(base);
		CHECK(dOk.active && dOk.mode == Mode::EdgeOnly && dOk.reason == SkipReason::None);

		// Mode 0 -> disabled
		{
			auto in = base;
			in.mode = Mode::Off;
			auto d = EvaluateActivation(in);
			CHECK(!d.active && d.reason == SkipReason::Disabled);
		}
		// Mode 2 -> active
		{
			auto in = base;
			in.mode = Mode::DilateAndEdge;
			auto d = EvaluateActivation(in);
			CHECK(d.active && d.mode == Mode::DilateAndEdge && d.reason == SkipReason::None);
		}
		// Shared textures (WMMA bridge) -> skipped shared
		{
			auto in = base;
			in.wantShared = true;
			auto d = EvaluateActivation(in);
			CHECK(!d.active && d.reason == SkipReason::Shared);
			CHECK(std::strcmp(SkipReasonName(d.reason), "shared") == 0);
		}
		// No compute -> skipped no_compute
		{
			auto in = base;
			in.hudComputeReady = false;
			auto d = EvaluateActivation(in);
			CHECK(!d.active && d.reason == SkipReason::NoCompute);
			CHECK(std::strcmp(SkipReasonName(d.reason), "no_compute") == 0);
		}
		// Unsupported MV format -> skipped mv_format
		{
			auto in = base;
			in.mvFormatSupported = IsSupportedMvFormat(87u); // B8G8R8A8_UNORM
			auto d = EvaluateActivation(in);
			CHECK(!d.active && d.reason == SkipReason::MvFormat);
			CHECK(std::strcmp(SkipReasonName(d.reason), "mv_format") == 0);
		}
		// Unsupported depth format -> skipped depth_format
		{
			auto in = base;
			in.depthFormatSupported = IsSupportedDepthFormat(87u);
			auto d = EvaluateActivation(in);
			CHECK(!d.active && d.reason == SkipReason::DepthFormat);
			CHECK(std::strcmp(SkipReasonName(d.reason), "depth_format") == 0);
		}
		// Shader compile failed -> skipped compile_failed
		{
			auto in = base;
			in.shaderReady = false;
			auto d = EvaluateActivation(in);
			CHECK(!d.active && d.reason == SkipReason::CompileFailed);
			CHECK(std::strcmp(SkipReasonName(d.reason), "compile_failed") == 0);
		}
		// Subrect size mismatch (e.g. UE4 half-res depth vs full-res MV) -> skipped size_mismatch
		{
			auto in = base;
			in.depthSubrectW = 640u;
			in.depthSubrectH = 360u;
			auto d = EvaluateActivation(in);
			CHECK(!d.active && d.reason == SkipReason::SizeMismatch);
			CHECK(std::strcmp(SkipReasonName(d.reason), "size_mismatch") == 0);
		}
		// Padded depth texture (1496x632) vs MV (1494x630) clamped to 1494x630 subrect -> NOT skipped!
		{
			uint32_t depthW = 1496u, depthH = 632u;
			uint32_t mvW = 1494u, mvH = 630u;
			const auto clampRes = XeFgEnabler::ClampSharedDepthMotionSize(depthW, depthH, mvW, mvH);
			CHECK(clampRes == XeFgEnabler::DepthMotionClampResult::Clamped);
			CHECK(depthW == 1494u && depthH == 630u);
			auto in = base;
			in.depthSubrectW = depthW;
			in.depthSubrectH = depthH;
			in.mvSubrectW = mvW;
			in.mvSubrectH = mvH;
			auto d = EvaluateActivation(in);
			CHECK(d.active && d.reason == SkipReason::None);
		}
		// Supported depth formats include R16_UNORM, R16_FLOAT, R24_UNORM_X8_TYPELESS, R32_FLOAT, R32_FLOAT_X8X24_TYPELESS
		CHECK(IsSupportedDepthFormat(kFmtR32Float));
		CHECK(IsSupportedDepthFormat(kFmtR24UnormX8Typeless));
		CHECK(IsSupportedDepthFormat(kFmtR32FloatX8X24Typeless));
		CHECK(IsSupportedDepthFormat(kFmtR16Unorm));
		CHECK(IsSupportedDepthFormat(kFmtR16Float));
	}

	std::printf("mv_edge_fix_test: %d checks, %d failed\n", gChecks, gFailures);
	return gFailures == 0 ? 0 : 1;
}
