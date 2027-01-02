#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Ray reconstruction (RayReconstruction.h): what is worked out from a game's matrices, and what the shaders get. Without Windows, for the tests

#include <array>
#include <cmath>
#include <cstdint>

namespace rr
{

// As NGX and the FidelityFX API have them: rows one after the other, v' = v * M
using Matrix = std::array<double, 16>;

inline Matrix ToMatrix(const float* m) noexcept
{
	Matrix out;
	for (size_t i = 0; i < 16u; ++i)
		out[i] = m[i];
	return out;
}

inline Matrix Multiply(const Matrix& a, const Matrix& b) noexcept
{
	Matrix out{};
	for (size_t r = 0; r < 4u; ++r)
		for (size_t c = 0; c < 4u; ++c)
			for (size_t k = 0; k < 4u; ++k)
				out[r * 4u + c] += a[r * 4u + k] * b[k * 4u + c];
	return out;
}

// By elimination. false: there is none
inline bool Invert(Matrix m, Matrix& out) noexcept
{
	out = {};
	for (size_t i = 0; i < 4u; ++i)
		out[i * 5u] = 1.0;
	for (size_t c = 0; c < 4u; ++c)
	{
		size_t best = c;
		for (size_t r = c + 1u; r < 4u; ++r)
			if (std::fabs(m[r * 4u + c]) > std::fabs(m[best * 4u + c]))
				best = r;
		const double p = m[best * 4u + c];
		if (!(std::fabs(p) > 1e-30) || !std::isfinite(p))
			return false;
		for (size_t k = 0; k < 4u; ++k)
		{
			const double a = m[best * 4u + k] / p, b = out[best * 4u + k] / p;
			m[best * 4u + k] = m[c * 4u + k];
			out[best * 4u + k] = out[c * 4u + k];
			m[c * 4u + k] = a;
			out[c * 4u + k] = b;
		}
		for (size_t r = 0; r < 4u; ++r)
		{
			const double f = m[r * 4u + c];
			if (r == c || f == 0.0)
				continue;
			for (size_t k = 0; k < 4u; ++k)
			{
				m[r * 4u + k] -= f * m[c * 4u + k];
				out[r * 4u + k] -= f * out[c * 4u + k];
			}
		}
	}
	for (const double v : out)
		if (!std::isfinite(v))
			return false;
	return true;
}

struct Camera
{
	float nearPlane = 0.1f, farPlane = 1.0e5f, verticalFov = 1.0f; // positive, radians
	float side = 1.0f;                                             // of the view space's z that the camera looks to
};

inline Camera CameraOf(const Matrix& viewToClip, bool depthInverted) noexcept
{
	Camera out;
	out.side = viewToClip[11] < 0.0 ? -1.0f : 1.0f;
	if (viewToClip[5] != 0.0)
		out.verticalFov = static_cast<float>(2.0 * std::atan(1.0 / std::fabs(viewToClip[5])));
	const auto distance = [&](double depth) {
		const double below = viewToClip[10] - depth * viewToClip[11];
		return below != 0.0 ? std::fabs((depth * viewToClip[15] - viewToClip[14]) / below) : 1.0e5;
	};
	const double a = distance(depthInverted ? 1.0 : 0.0), b = distance(depthInverted ? 0.0 : 1.0);
	if (std::isfinite(a) && a > 0.0)
		out.nearPlane = static_cast<float>(a);
	if (std::isfinite(b) && b > a)
		out.farPlane = static_cast<float>(b < 1.0e5 ? b : 1.0e5);
	if (!(out.farPlane > out.nearPlane))
		out.farPlane = out.nearPlane * 1.0e5f;
	return out;
}

// The shaders' constants (RrShaders.h), b0
struct Constants
{
	float clipToView[16];
	float viewToPreviousView[16];
	float viewToClip[16];
	float size[4];        // of the picture, and 1 / that
	float motion[4];      // a stored vector to UV; what goes with the jitter, in UV
	float depth[4];       // the side of z, the sky's hardware depth, what is behind everything, 0
	float split[4];       // how much of the light goes round the denoiser, the least albedo to divide by, how far above its neighbours' light one may be,
	                      // and how much of what the game marks goes round it
	uint32_t motionSize[2];
	uint32_t flags;
	uint32_t unused;
	uint32_t base[12];    // where each input's part of its texture begins: x, y << 16, in the order of Input
};
static_assert(sizeof(Constants) == 320u);

enum Input : uint32_t { Color, Depth, Motion, Normals, Roughness, DiffuseAlbedo, SpecularAlbedo, SpecularHit, DiffuseHit, BeforeParticles, Marked, kInputs };

enum Flags : uint32_t
{
	HardwareDepth = 1u,
	RoughnessInNormals = 2u,
	HasSpecularHit = 4u,
	SpecularHitInW = 8u, // of a ray's direction
	HasDiffuseHit = 16u,
	DiffuseHitInW = 32u,
	NormalsUnorm = 64u,  // 0 .. 1 stands for -1 .. 1
	HasBeforeParticles = 128u,
	NothingToDenoise = 256u, // all of the picture goes round the denoiser
	DiffuseHitEstimated = 512u,        // the game gives no length of the diffuse light's rays: as far as the camera is away
	DiffuseHitFromReflections = 1024u, // or as far as the reflections' rays go
};

} // namespace rr
