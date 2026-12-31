#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Whether the picture moves evenly through the generated frames. Frames that come evenly still stutter where a generated one is nearly the same as the
// real one beside it: then the picture stands for a frame and jumps in the next, and no time between two frames tells of it. So of some pairs of real
// frames a few rows of pixels are kept, of both and of what was generated between them, and what each step changes is a share of what all of them
// do. At 3x that is a third each. Two generated frames that are the same make it 50, 0 and 50 %.
// The idea is of Darner (render/steps.rs, GPL-3.0-or-later). No Windows headers: tests/vulkan_runtime/policy_test.cpp has it too.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>

class EvenSteps
{
public:
	static constexpr uint32_t kRows = 12u;     // of a frame, from top to bottom
	static constexpr uint32_t kEvery = 300u;   // real frames between two pairs that are looked at
	static constexpr uint32_t kPairs = 8u;     // that something moved in, until the log says how it went
	static constexpr uint32_t kGenerated = 5u; // at most, between two real frames
	static constexpr uint32_t kSteps = kGenerated + 1u;
	static constexpr float kMoves = 0.004f;    // of the whole range, on average over a row's pixels: less is noise, as in a menu

	// Where the rows are. A little into the picture on, as the edges have black bars and the interface
	static constexpr uint32_t Row(uint32_t i, uint32_t height) noexcept { return static_cast<uint32_t>((uint64_t{ 2u } * i + 3u) * height / (2u * kRows + 4u)); }

	// A pixel's light from 0 to about 1, however it's stored. format: DXGI_FORMAT. below 0: not one of these
	static float Light(uint32_t format, const uint8_t* pixel) noexcept
	{
		const auto word = [&](uint32_t at) { uint32_t v; std::memcpy(&v, pixel + at, 4u); return v; };
		const auto half = [&](uint32_t at) {
			uint16_t v;
			std::memcpy(&v, pixel + at, 2u);
			const int e = (v >> 10) & 31;
			if (v & 0x8000u || e == 31) return 0.0f;
			return e == 0 ? std::ldexp(static_cast<float>(v & 1023u), -24) : std::ldexp(static_cast<float>((v & 1023u) + 1024u), e - 25);
		};
		switch (format)
		{
		case 24u: { const uint32_t v = word(0u); return Of((v & 1023u) / 1023.0f, ((v >> 10) & 1023u) / 1023.0f, ((v >> 20) & 1023u) / 1023.0f); } // R10G10B10A2_UNORM
		case 28u: case 29u: return Of(pixel[0] / 255.0f, pixel[1] / 255.0f, pixel[2] / 255.0f);                                                     // R8G8B8A8_UNORM, _SRGB
		case 87u: case 88u: case 91u: case 93u: return Of(pixel[2] / 255.0f, pixel[1] / 255.0f, pixel[0] / 255.0f);                                 // B8G8R8A8, B8G8R8X8, _SRGB
		case 10u: { const float light = Of(half(0u), half(2u), half(4u)); return light / (1.0f + light); }                                          // R16G16B16A16_FLOAT
		default: return -1.0f;
		}
	}
	static constexpr uint32_t Bytes(uint32_t format) noexcept
	{
		return format == 10u ? 8u : format == 24u || format == 28u || format == 29u || format == 87u || format == 88u || format == 91u || format == 93u ? 4u : 0u;
	}

	// One pair. light: of each frame one after the other, the older real one first, pixels of each. Whether something moved, and it counts
	bool Add(const float* light, size_t pixels, uint32_t generated) noexcept
	{
		if (generated == 0u || generated > kGenerated || pixels == 0u)
			return false;
		if (generated != generated_)
		{
			*this = {};
			generated_ = generated;
		}
		const uint32_t steps = generated + 1u;
		std::array<double, kSteps> by{};
		double all = 0.0, ends = 0.0;
		for (uint32_t s = 0u; s < steps; ++s)
		{
			for (size_t p = 0u; p < pixels; ++p)
				by[s] += std::fabs(light[(s + 1u) * pixels + p] - light[s * pixels + p]);
			all += by[s];
		}
		for (size_t p = 0u; p < pixels; ++p)
			ends += std::fabs(light[steps * pixels + p] - light[p]);
		if (!(ends / static_cast<double>(pixels) > kMoves) || !(all > 0.0)) // or it isn't a number
			return false;
		for (uint32_t s = 0u; s < steps; ++s)
			share_[pairs_ % kPairs][s] = static_cast<float>(100.0 * by[s] / all);
		++pairs_;
		return true;
	}
	bool Ready(uint32_t pairs = kPairs) const noexcept { return pairs_ >= pairs; }
	uint32_t Pairs() const noexcept { return pairs_; }
	uint32_t Generated() const noexcept { return generated_; }
	// In percent of the way from one real frame to the next, in the middle of what the last pairs had: one with a cut in it says nothing about the others
	double Share(uint32_t step) const noexcept
	{
		const uint32_t n = (std::min)(pairs_, kPairs);
		if (n == 0u || step > generated_)
			return 0.0;
		std::array<float, kPairs> all{};
		for (uint32_t i = 0u; i < n; ++i)
			all[i] = share_[i][step];
		std::sort(all.begin(), all.begin() + n);
		return 0.5 * (all[(n - 1u) / 2u] + all[n / 2u]);
	}
	// How far the one that is farthest off is from an even one, as a part of that. 1 is a step that is none, or twice as long
	double Worst() const noexcept
	{
		double worst = 0.0;
		for (uint32_t s = 0u; s <= generated_ && pairs_; ++s)
			worst = (std::max)(worst, std::fabs(Share(s) * (generated_ + 1u) / 100.0 - 1.0));
		return worst;
	}

private:
	static float Of(float r, float g, float b) noexcept { return 0.2126f * r + 0.7152f * g + 0.0722f * b; }
	std::array<std::array<float, kSteps>, kPairs> share_{};
	uint32_t generated_ = 0u, pairs_ = 0u;
};
