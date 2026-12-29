#include "warp/WarpShapePolicy.h"

#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>

using xemfg_warp::EdgeShade;
using xemfg_warp::kTurnGridBytes;
using xemfg_warp::kTurnGridHeight;
using xemfg_warp::kTurnGridWidth;
using xemfg_warp::ViewShape;

namespace
{
constexpr float kAspect = 16.0f / 9.0f;

float SceneBrightness(float azimuth, float elevation)
{
	// Smooth multi-frequency sky/scenery pattern in [0.20, 0.85]
	const float v =
		0.52f +
		0.18f * std::sin(azimuth * 5.0f + 0.3f) * std::cos(elevation * 4.0f) +
		0.12f * std::cos(azimuth * 11.0f - elevation * 7.0f) +
		0.05f * std::sin(azimuth * 2.0f + elevation * 3.0f);
	return std::clamp(v, 0.10f, 0.95f);
}

std::array<uint8_t, kTurnGridBytes> RenderGrid(float fovDeg, float yawRad, float vigA, float vigB)
{
	std::array<uint8_t, kTurnGridBytes> g{};
	const float f = std::tan(fovDeg * (3.14159265f / 360.0f));
	const float invAspect2 = 1.0f / (kAspect * kAspect);
	const float cy = std::cos(yawRad);
	const float sy = std::sin(yawRad);

	for (uint32_t r = 0; r < kTurnGridHeight; ++r)
	{
		const float v = (static_cast<float>(r) + 0.5f) * (2.0f / static_cast<float>(kTurnGridHeight)) - 1.0f;
		for (uint32_t c = 0; c < kTurnGridWidth; ++c)
		{
			const float u = (static_cast<float>(c) + 0.5f) * (2.0f / static_cast<float>(kTurnGridWidth)) - 1.0f;
			const float rx = u * f;
			const float ry = v * f / kAspect;
			const float rz = 1.0f;

			// Rotate camera ray by yawRad
			const float wx = rx * cy + rz * sy;
			const float wz = -rx * sy + rz * cy;
			const float az = std::atan2(wx, wz);
			const float el = std::atan2(ry, std::hypot(wx, wz));

			const float q = u * u + v * v * invAspect2;
			const float vig = std::exp(-(vigA * q + vigB * q * q));
			const float lin = SceneBrightness(az, el) * vig;
			const float sq = std::sqrt(std::clamp(lin, 0.0f, 1.0f));
			g[r * kTurnGridWidth + c] = static_cast<uint8_t>(std::clamp(std::lround(sq * 255.0f), 0l, 255l));
		}
	}
	return g;
}

void TestEdgeShadeRecoversVignette()
{
	EdgeShade shade;
	const float trueA = 0.45f;
	const float trueB = 0.15f;
	const float fovDeg = 90.0f;
	const float f = std::tan(fovDeg * (3.14159265f / 360.0f));
	const float yawStep = 0.10f;

	for (int k = 0; k < 24; ++k)
	{
		const float y0 = static_cast<float>(k % 5) * 0.12f;
		const float y1 = y0 + ((k % 2 == 0) ? yawStep : -yawStep);
		const float dy = y1 - y0;
		const auto oldG = RenderGrid(fovDeg, y0, trueA, trueB);
		const auto nowG = RenderGrid(fovDeg, y1, trueA, trueB);
		const float ca = std::cos(dy), sa = std::sin(dy);

		shade.Add(oldG.data(), nowG.data(), kAspect, [&](float u, float v, float& px, float& py) noexcept {
			const float X = u * f;
			const float Y = v * f / kAspect;
			const float x1 = X * ca + sa;
			const float z1 = -X * sa + ca;
			if (z1 < 0.05f)
				return false;
			px = (x1 / z1 / f) * (kTurnGridWidth * 0.5f) + (kTurnGridWidth * 0.5f - 0.5f);
			py = (Y / z1 / (f / kAspect)) * (kTurnGridHeight * 0.5f) + (kTurnGridHeight * 0.5f - 0.5f);
			return true;
		});
	}

	const float trueEdge = EdgeShade::Dark(trueA, trueB, 1.0f);
	const float estEdge = EdgeShade::Dark(shade.A(), shade.B(), 1.0f);
	assert(shade.A() > 0.15f);
	assert(std::fabs(estEdge - trueEdge) < 0.18f);
}

void TestViewShapeMovesTowardTrueFov()
{
	ViewShape shape;
	assert(std::fabs(shape.Degrees() - 90.0f) < 1e-4f);

	const float trueFov = 115.0f;
	const float trueTan = std::tan(trueFov * (3.14159265f / 360.0f));
	const float yawStep = 0.12f; // rad

	for (int iter = 0; iter < 90; ++iter)
	{
		const float y0 = static_cast<float>(iter % 7) * 0.15f;
		const float y1 = y0 - yawStep;
		const auto oldG = RenderGrid(trueFov, y0, 0.0f, 0.0f);
		const auto nowG = RenderGrid(trueFov, y1, 0.0f, 0.0f);

		// Center pixel shift dx (in half-width units) for yawStep under trueFov is tan(yawStep) / trueTan.
		// Each candidate FOV sees the same center pixel displacement!
		const double centerDx = static_cast<double>(std::tan(yawStep) / trueTan);
		ViewShape::TurnTriple t{};
		for (int i = 0; i < 3; ++i)
			t.x[i] = centerDx;
		(void)shape.Look(oldG.data(), nowG.data(), t, kAspect);
	}

	assert(shape.Moved());
	assert(shape.Degrees() > 100.0f);
	assert(shape.Degrees() <= ViewShape::kWideDeg);

	// FixFocal overrides and locks FOV
	shape.FixFocal(1.0f);
	assert(shape.Fixed());
	assert(std::fabs(shape.Degrees() - 90.0f) < 0.05f);
}
} // namespace

int main()
{
	TestEdgeShadeRecoversVignette();
	TestViewShapeMovesTowardTrueFov();
	std::puts("warp_shape_policy_test: PASS (2/2)");
	return 0;
}
