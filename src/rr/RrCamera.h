// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include "RrMath.h"

#include <cmath>
#include <cstdint>
#include <numbers>

// Where the camera of a picture comes from. DLSS Ray Reconstruction asks a game for two matrices, WorldToViewMatrix and ViewToClipMatrix. A game can leave
// them out, or hand on what it never filled in, and a denoiser can't tell then what has moved. Such a game mostly has told Streamline the same
// (slSetConstants), as a projection and the camera's place and directions, or as its field of view and planes. Without Windows and without a graphics API.
namespace rr
{

// What of Streamline's constants says something of the camera (sl_consts.h of its public headers). Its FLT_MAX stands for "not given"
struct ToldCamera
{
	float viewToClip[16]{};
	float place[3]{}, up[3]{}, right[3]{}, forward[3]{}; // in the world
	float nearPlane = 0.0f, farPlane = 0.0f, fov = 0.0f, aspect = 0.0f; // fov: from the lower to the upper edge
	float jitter[2]{};
	bool flat = false; // no perspective
};

enum class CameraFrom : uint8_t { Nowhere, Game, Streamline, Angles };

struct FoundCamera
{
	Matrix worldToView{}, viewToClip{};
	CameraFrom view = CameraFrom::Nowhere, clip = CameraFrom::Nowhere;
	bool Whole() const noexcept { return view != CameraFrom::Nowhere && clip != CameraFrom::Nowhere; }
	bool SameAs(const FoundCamera& o) const noexcept { return view == o.view && clip == o.clip; }
};

inline bool IsGiven(float v) noexcept { return std::isfinite(v) && std::fabs(v) < 3.4e38f; }
inline bool IsGiven(const float (&v)[3]) noexcept { return IsGiven(v[0]) && IsGiven(v[1]) && IsGiven(v[2]); }
// false: some of it isn't given, or it can't be turned round
inline bool IsMatrix(const float* m, Matrix& to) noexcept
{
	if (!m)
		return false;
	for (size_t i = 0; i < 16u; ++i)
		if (!IsGiven(m[i]))
			return false;
	Matrix back;
	to = ToMatrix(m);
	return Invert(to, back);
}
// What is farther away gets smaller. An identity matrix, which some games give, says nothing of the camera
inline bool HasPerspective(const Matrix& viewToClip) noexcept { return viewToClip[11] != 0.0; }

// The side of the view space's z that the camera looks to: 1 in a left-handed one, -1 in a right-handed one, 0: it can't be told. Where the projection
// doesn't say it, the directions do: right, up and the one that z goes to are a turn of x, y and z, and never a mirror image
inline double SideOf(const ToldCamera& t) noexcept
{
	if (const float w = t.viewToClip[11]; IsGiven(w) && w != 0.0f)
		return w < 0.0f ? -1.0 : 1.0;
	if (!IsGiven(t.right) || !IsGiven(t.up) || !IsGiven(t.forward))
		return 0.0;
	const double turned = (double(t.right[1]) * t.up[2] - double(t.right[2]) * t.up[1]) * t.forward[0] + (double(t.right[2]) * t.up[0] - double(t.right[0]) * t.up[2]) * t.forward[1] +
		(double(t.right[0]) * t.up[1] - double(t.right[1]) * t.up[0]) * t.forward[2];
	return turned > 1e-3 ? 1.0 : turned < -1e-3 ? -1.0 : 0.0;
}

// From the field of view and the planes. aspect: of the picture, where the game doesn't say its own
inline bool ByAngles(const ToldCamera& t, double side, bool inverted, double aspect, Matrix& to) noexcept
{
	if (t.flat || side == 0.0 || !IsGiven(t.fov) || !IsGiven(t.nearPlane) || !(t.fov > 0.0f))
		return false;
	constexpr double kPi = std::numbers::pi;
	const double fov = t.fov < kPi ? double(t.fov) : t.fov * kPi / 180.0; // some games say it in degrees
	if (IsGiven(t.aspect) && t.aspect > 0.0f)
		aspect = t.aspect;
	double from = t.nearPlane, until = IsGiven(t.farPlane) ? double(t.farPlane) : 0.0; // 0: there is no end
	if (until > 0.0 && until < from) // as they are in a depth buffer whose 1 is near
		std::swap(from, until);
	if (!(fov < kPi) || !(aspect > 0.0) || !std::isfinite(aspect) || !(from > 0.0) || until == from)
		return false;
	// The depth of what is z away is a + b / z
	const double a = until > 0.0 ? (inverted ? from / (from - until) : until / (until - from)) : inverted ? 0.0 : 1.0;
	const double b = until > 0.0 ? -a * (inverted ? until : from) : inverted ? from : -from, tall = 1.0 / std::tan(fov * 0.5);
	to = { tall / aspect, 0.0, 0.0, 0.0, 0.0, tall, 0.0, 0.0, 0.0, 0.0, a * side, side, 0.0, 0.0, b, 0.0 };
	Matrix back;
	return Invert(to, back);
}

// From where the camera is and where it looks to
inline bool ByDirections(const ToldCamera& t, double side, Matrix& to) noexcept
{
	if (side == 0.0 || !IsGiven(t.place) || !IsGiven(t.up) || !IsGiven(t.right) || !IsGiven(t.forward))
		return false;
	Matrix viewToWorld{};
	for (size_t i = 0; i < 3u; ++i)
	{
		viewToWorld[i] = t.right[i];
		viewToWorld[4u + i] = t.up[i];
		viewToWorld[8u + i] = side * t.forward[i];
		viewToWorld[12u + i] = t.place[i];
	}
	viewToWorld[15] = 1.0;
	return Invert(viewToWorld, to);
}

// Whether a game's own two matrices are all that is needed
inline bool IsEnough(const float* worldToView, const float* viewToClip) noexcept
{
	Matrix m;
	return IsMatrix(worldToView, m) && IsMatrix(viewToClip, m) && HasPerspective(m);
}

// worldToView, viewToClip: what the game gave with the picture, or nullptr. told: what Streamline was told, or nullptr. Each of the two comes from the first
// that has it, and what was there without Streamline stays as it is
inline FoundCamera FindCamera(const float* worldToView, const float* viewToClip, const ToldCamera* told, bool inverted, double aspect) noexcept
{
	FoundCamera c;
	const bool ownClip = IsMatrix(viewToClip, c.viewToClip);
	if (ownClip)
		c.clip = CameraFrom::Game;
	if (told && !(ownClip && HasPerspective(c.viewToClip)))
	{
		Matrix m;
		if (!told->flat && IsMatrix(told->viewToClip, m) && HasPerspective(m))
		{
			c.viewToClip = m;
			c.clip = CameraFrom::Streamline;
		}
		else if (ByAngles(*told, SideOf(*told), inverted, aspect, m))
		{
			c.viewToClip = m;
			c.clip = CameraFrom::Angles;
		}
	}
	if (c.clip == CameraFrom::Nowhere)
		c.viewToClip = {};
	if (IsMatrix(worldToView, c.worldToView))
		c.view = CameraFrom::Game;
	else
	{
		c.worldToView = {};
		// Its z goes to the side that the projection takes for the front
		const double side = c.clip != CameraFrom::Nowhere && HasPerspective(c.viewToClip) ? (c.viewToClip[11] < 0.0 ? -1.0 : 1.0) : told ? SideOf(*told) : 0.0;
		if (Matrix m; told && ByDirections(*told, side, m))
		{
			c.worldToView = m;
			c.view = CameraFrom::Streamline;
		}
	}
	return c;
}

// For the log
inline const char* Say(const FoundCamera& c) noexcept
{
	constexpr auto kGame = CameraFrom::Game;
	constexpr auto kNone = CameraFrom::Nowhere;
	if (c.view == kNone && c.clip == kNone)
		return "the game doesn't give its camera";
	if (c.view == kNone)
		return "the game gives its camera's projection, but not where it is";
	if (c.clip == kNone)
		return "the game gives where its camera is, but not its projection";
	if (c.view == kGame)
		return c.clip == kGame ? "the camera is the game's own" : c.clip == CameraFrom::Angles ?
			"the camera's projection is from the field of view and the planes that the game tells Streamline (slSetConstants)" :
			"the camera's projection is from what the game tells Streamline (slSetConstants)";
	return c.clip == kGame ? "where the camera is comes from what the game tells Streamline (slSetConstants)" : c.clip == CameraFrom::Angles ?
		"the camera is from what the game tells Streamline (slSetConstants), its projection from the field of view and the planes" :
		"the camera is from what the game tells Streamline (slSetConstants)";
}

// What the log is to hear of it: at first, and when it comes from somewhere else. Not for ever, where a game goes back and forth
class CameraNews
{
public:
	const char* Next(const FoundCamera& now) noexcept
	{
		if (lines != 0u && now.SameAs(last))
			return nullptr;
		last = now;
		return lines < 12u ? ++lines, Say(now) : nullptr;
	}

private:
	FoundCamera last;
	uint32_t lines = 0u;
};

} // namespace rr
