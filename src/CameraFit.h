#pragma once
// SPDX-License-Identifier: GPL-3.0-only
//
// Whether the camera that a game gives is the one of its picture. Nothing of NVIDIA's reads where the camera looks, so a game can put anything there: axes that are mirrored or upside down, or
// those of another camera. What this mod does along the camera's turn (CurvedFrames.h, StillShadows.h, DeepReusePolicy.h) would then bend the picture the wrong way.
// So now and then the motion that the turn gives is compared with the game's motion vectors at 48 x 27 places. The idea, the places and what counts as an answer are after d4r
// (fg/dlssg/host/camera_fix.h, compare and Trust, Copyright 2026 itchyfeetleech, project dlssg-amd, and the d4r contributors, GPL-3.0-only). d4r rebuilds the whole motion, with the depth, and uses
// it only once it is proved. Here only the turn is used and so only the turn is looked at, which needs no depth, and the camera counts until it is found out.
// No Windows headers: tests/vulkan_runtime/policy_test.cpp has it too.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <utility>
#include <vector>

namespace CameraFit
{
	inline constexpr uint32_t kColumns = 48u, kRows = 27u;
	inline constexpr uint32_t kGuesses = 4u; // as it is given, mirrored, upside down, and both, which is the same as looking back

	// Of a picture's width or height, where a place is
	constexpr uint32_t Place(uint32_t i, uint32_t count, uint32_t size) noexcept { return static_cast<uint32_t>((uint64_t{ 2u } * i + 1u) * size / (2u * count)); }

	// In pixels of the motion vectors, each the one in the middle of all places
	struct Fit
	{
		float seen = 0.0f;              // how long the vectors are
		float turned = 0.0f;            // how long the turn alone would make them
		float left[kGuesses] = {};      // what remains of them without the turn
		uint32_t places = 0u;
	};

	// The camera's axes to the right, up and ahead are the first three columns of a view matrix, as in CurvedFrames::TurnOf. False: one of them has none
	inline bool Axes(const float before[16], const float now[16], double (&m)[3][3]) noexcept
	{
		for (int i = 0; i < 3; ++i)
			for (int j = 0; j < 3; ++j)
			{
				double sum = 0.0, own = 0.0, other = 0.0;
				for (int k = 0; k < 3; ++k)
				{
					sum += static_cast<double>(now[k * 4 + i]) * before[k * 4 + j];
					own += static_cast<double>(now[k * 4 + i]) * now[k * 4 + j];
					other += static_cast<double>(before[k * 4 + i]) * before[k * 4 + j];
				}
				const double want = i == j ? 1.0 : 0.0;
				if (!(std::fabs(own - want) < 0.02) || !(std::fabs(other - want) < 0.02))
					return false;
				m[i][j] = sum;
			}
		return true;
	}

	// Where the vector of a pixel points, if only the camera turned: in pixels, from where it is now to where it was before. u, v: from 0 to 1. False: it was behind the camera
	inline bool Moved(const double (&m)[3][3], uint32_t guess, const float projection[16], double u, double v, double width, double height, double& x, double& y) noexcept
	{
		const double across = std::fabs(static_cast<double>(projection[0])), up = std::fabs(static_cast<double>(projection[5]));
		const double side[3] = { guess & 1u ? -1.0 : 1.0, guess & 2u ? -1.0 : 1.0, 1.0 };
		const double ray[3] = { (u * 2.0 - 1.0) / across, (1.0 - v * 2.0) / up, 1.0 };
		double was[3] = {};
		for (int j = 0; j < 3; ++j)
			for (int i = 0; i < 3; ++i)
				was[j] += ray[i] * side[i] * side[j] * m[i][j];
		if (!(was[2] > 1e-3))
			return false;
		x = ((was[0] / was[2] * across + 1.0) * 0.5 - u) * width;
		y = ((1.0 - was[1] / was[2] * up) * 0.5 - v) * height;
		return std::isfinite(x) && std::isfinite(y);
	}

	// Whether it turned far enough that a picture can say something: by this many pixels in its middle
	inline constexpr float kLeast = 4.0f;
	inline bool Worth(const float before[16], const float now[16], const float projection[16], float width, float height) noexcept
	{
		double m[3][3], x = 0.0, y = 0.0;
		return projection[15] == 0.0f && std::fabs(projection[0]) > 0.05f && std::fabs(projection[5]) > 0.05f && Axes(before, now, m) && Moved(m, 0u, projection, 0.5, 0.5, width, height, x, y) &&
			std::hypot(x, y) >= kLeast && std::hypot(x, y) < 0.3 * width;
	}

	// vector(column, row, x, y): the motion at a place, in pixels. False: it can't be read
	template <typename Vector>
	Fit Compare(const float before[16], const float now[16], const float projection[16], float width, float height, Vector&& vector)
	{
		Fit fit;
		double m[3][3];
		if (!Axes(before, now, m))
			return fit;
		std::vector<float> seen, turned, left[kGuesses];
		for (uint32_t row = 0u; row < kRows; ++row)
			for (uint32_t column = 0u; column < kColumns; ++column)
			{
				float x = 0.0f, y = 0.0f;
				// Nothing at all is where a game draws the sky, for which it makes no vectors
				if (!vector(column, row, x, y) || !(std::fabs(x) < width && std::fabs(y) < height) || (x == 0.0f && y == 0.0f))
					continue;
				const double u = (column + 0.5) / kColumns, v = (row + 0.5) / kRows;
				seen.push_back(std::hypot(x, y));
				for (uint32_t guess = 0u; guess < kGuesses; ++guess)
				{
					double tx = 0.0, ty = 0.0;
					const bool is = Moved(m, guess, projection, u, v, width, height, tx, ty);
					left[guess].push_back(is ? static_cast<float>(std::hypot(x - tx, y - ty)) : width);
					if (guess == 0u)
						turned.push_back(is ? static_cast<float>(std::hypot(tx, ty)) : width);
				}
			}
		fit.places = static_cast<uint32_t>(seen.size());
		if (seen.empty())
			return fit;
		const auto middle = [](std::vector<float>& values) {
			std::nth_element(values.begin(), values.begin() + static_cast<ptrdiff_t>(values.size() / 2u), values.end());
			return values[values.size() / 2u];
		};
		fit.seen = middle(seen);
		fit.turned = middle(turned);
		for (uint32_t guess = 0u; guess < kGuesses; ++guess)
			fit.left[guess] = middle(left[guess]);
		return fit;
	}

	enum class Camera : uint8_t
	{
		Unknown,
		Fits,
		TurnedRound, // mirrored, upside down or both
		Another,
	};

	// A turn that accounts for most of the motion is the picture's. Three pictures in a row that fit another guess well and the given one badly are axes the wrong way round. And where the vectors are
	// longer without the turn than with it, it is another camera's: but a hero with a wall behind, around whom the camera goes, looks like that for a moment too, so that takes eight.
	// What lies in between, a walk, a crowd or the inside of a car, says nothing
	class Trust
	{
	public:
		// Whether the picture said something
		bool Judge(const Fit& fit) noexcept
		{
			if (fit.places < 100u || fit.seen < kLeast || fit.turned < kLeast)
				return false;
			const float own = fit.left[0], other = (std::min)({ fit.left[1], fit.left[2], fit.left[3] });
			if (own < 0.25f * fit.seen)
			{
				round_ = another_ = 0u;
				if (++fits_ >= 2u)
					camera_ = Camera::Fits;
			}
			else if (own > 0.5f * fit.seen && other < 0.2f * fit.seen)
			{
				fits_ = another_ = 0u;
				if (++round_ >= 3u)
					camera_ = Camera::TurnedRound;
			}
			else if (own > 1.5f * fit.seen)
			{
				fits_ = round_ = 0u;
				if (++another_ >= 8u)
					camera_ = Camera::Another;
			}
			else
			{
				fits_ = round_ = another_ = 0u;
				return false;
			}
			return true;
		}
		Camera Is() const noexcept { return camera_; }
		bool Wrong() const noexcept { return camera_ == Camera::TurnedRound || camera_ == Camera::Another; }

	private:
		Camera camera_ = Camera::Unknown;
		uint32_t fits_ = 0u, round_ = 0u, another_ = 0u;
	};

	// A motion vector as it is stored. format: DXGI_FORMAT. 0 bytes: not one of these
	constexpr uint32_t Bytes(uint32_t format) noexcept
	{
		switch (format)
		{
		case 1u: case 2u: return 16u;          // R32G32B32A32_TYPELESS, _FLOAT
		case 9u: case 10u: return 8u;          // R16G16B16A16_TYPELESS, _FLOAT
		case 15u: case 16u: return 8u;         // R32G32_TYPELESS, _FLOAT
		case 33u: case 34u: case 37u: return 4u; // R16G16_TYPELESS, _FLOAT, _SNORM
		default: return 0u;
		}
	}
	inline void Read(uint32_t format, const uint8_t* at, float& x, float& y) noexcept
	{
		const auto half = [&](uint32_t from) {
			uint16_t v;
			std::memcpy(&v, at + from, 2u);
			const int e = (v >> 10) & 31;
			const float is = e == 31 ? INFINITY : e == 0 ? std::ldexp(static_cast<float>(v & 1023u), -24) : std::ldexp(static_cast<float>((v & 1023u) + 1024u), e - 25);
			return v & 0x8000u ? -is : is;
		};
		if (format == 37u)
		{
			int16_t v[2];
			std::memcpy(v, at, 4u);
			x = (std::max)(static_cast<float>(v[0]) / 32767.0f, -1.0f);
			y = (std::max)(static_cast<float>(v[1]) / 32767.0f, -1.0f);
		}
		else if (format == 1u || format == 2u || format == 15u || format == 16u)
		{
			std::memcpy(&x, at, 4u);
			std::memcpy(&y, at + 4u, 4u);
		}
		else
		{
			x = half(0u);
			y = half(2u);
		}
	}
}

// When to look, for Direct3D 12 and Vulkan alike: the caller copies kRows rows of its motion vectors into a buffer that the CPU reads, one below the other, and they are looked at a few real
// frames later. Nothing waits
class CameraWatch
{
public:
	static constexpr uint32_t kLatency = 8u;   // real frames until the CPU reads them
	static constexpr uint32_t kSeldom = 600u;  // real frames between two pictures once it is known

	struct Vectors
	{
		uint32_t format = 0u;             // DXGI_FORMAT
		uint32_t base[2]{}, size[2]{};    // the part that has the picture
		float scale[2]{};                 // of a vector, in pixels of the motion vectors
		bool usable = false;              // they have the camera's motion, and belong to this frame
	};

	// Each real frame, with the view that the game gave. True: copy the rows now, each Width() vectors from Left() on, Top(i) from above
	bool Next(const float (&view)[16], const float (&projection)[16], const Vectors& vectors, bool follows) noexcept
	{
		++frame_;
		const bool take = has_ && follows && !due_ && frame_ >= next_ && vectors.usable && CameraFit::Bytes(vectors.format) && vectors.size[0] >= CameraFit::kColumns && vectors.size[1] >= CameraFit::kRows &&
			CameraFit::Worth(last_, view, projection, static_cast<float>(vectors.size[0]), static_cast<float>(vectors.size[1]));
		if (take)
		{
			std::memcpy(before_, last_, sizeof(before_));
			std::memcpy(now_, view, sizeof(now_));
			std::memcpy(projection_, projection, sizeof(projection_));
			of_ = vectors;
			due_ = frame_ + kLatency;
			next_ = frame_ + (trust_.Is() == CameraFit::Camera::Unknown ? kLatency : kSeldom);
		}
		has_ = std::any_of(std::begin(view), std::end(view), [](float v) { return v != 0.0f; });
		std::memcpy(last_, view, sizeof(last_));
		return take;
	}
	uint32_t Left() const noexcept { return of_.base[0]; }
	uint32_t Width() const noexcept { return of_.size[0]; }
	uint32_t Top(uint32_t row) const noexcept { return of_.base[1] + CameraFit::Place(row, CameraFit::kRows, of_.size[1]); }
	uint32_t RowBytes() const noexcept { return Width() * CameraFit::Bytes(of_.format); }

	bool Due() const noexcept { return due_ != 0u && frame_ >= due_; }
	// The rows, each pitch bytes after the one before. True for the log: it's the first picture that says something, or what is known has changed
	bool Look(const uint8_t* rows, uint32_t pitch)
	{
		due_ = 0u;
		const uint32_t bytes = CameraFit::Bytes(of_.format);
		fit_ = CameraFit::Compare(before_, now_, projection_, static_cast<float>(of_.size[0]), static_cast<float>(of_.size[1]), [&](uint32_t column, uint32_t row, float& x, float& y) {
			CameraFit::Read(of_.format, rows + size_t{ row } * pitch + size_t{ CameraFit::Place(column, CameraFit::kColumns, of_.size[0]) } * bytes, x, y);
			x *= of_.scale[0];
			y *= of_.scale[1];
			return std::isfinite(x) && std::isfinite(y);
		});
		const CameraFit::Camera was = trust_.Is();
		const bool first = trust_.Judge(fit_) && !std::exchange(answered_, true);
		return first || trust_.Is() != was;
	}
	void Drop() noexcept { due_ = 0u; } // the copy didn't come about
	const CameraFit::Fit& Last() const noexcept { return fit_; }
	CameraFit::Camera Is() const noexcept { return trust_.Is(); }
	bool Wrong() const noexcept { return trust_.Wrong(); }

private:
	CameraFit::Trust trust_;
	CameraFit::Fit fit_;
	uint64_t frame_ = 0u, due_ = 0u, next_ = 0u;
	float last_[16]{}, before_[16]{}, now_[16]{}, projection_[16]{};
	bool has_ = false, answered_ = false;
	Vectors of_;
};
