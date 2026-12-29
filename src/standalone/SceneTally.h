#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// How many pictures came to the host with the game's own motion vectors and depth, for the log: a line for every few seconds, and only when it
// isn't what the line before said. No Windows types: tests/standalone/pacer_test.cpp runs it.
// No picture is given those of the one before it, here or in the game's process. One that has none has its motion from the two pictures.

#include <array>
#include <cstdint>
#include <cstdio>

namespace xemfg_standalone
{

class SceneTally
{
public:
	enum What : uint32_t { kVectors, kCamera, kDepth, kNothing, kWhats }; // each with those after it, but for the last
	static constexpr double kSeconds = 5.0;
	static constexpr double kChange = 0.05; // of the pictures

	// late: the graphics card wasn't through with them in time. leftOut: the picture before wasn't taken, and vectors would go to that one
	void Count(What what, bool late, bool leftOut) noexcept
	{
		++now_[what];
		late_ += late;
		leftOut_ += leftOut;
	}

	// at: seconds. The line to be written, or an empty one
	const char* Line(double at) noexcept
	{
		text_[0] = 0;
		uint32_t all = 0u;
		for (const uint32_t n : now_)
			all += n;
		if (all == 0u)
			began_ = at;
		if (at - began_ < kSeconds)
			return text_;
		bool other = !said_ && now_[kNothing] != all; // a game where nothing was found so far has nothing to be told about
		std::array<double, kWhats> shares{};
		for (uint32_t i = 0; i < kWhats; ++i)
		{
			shares[i] = static_cast<double>(now_[i]) / all;
			const double by = shares[i] - was_[i];
			other = other || (said_ && (by > kChange || by < -kChange));
		}
		if (other)
		{
			said_ = true;
			was_ = shares;
			int n = std::snprintf(text_, sizeof(text_), "of %u pictures %u had the game's motion vectors and depth, %u its depth and camera, %u its depth, %u nothing", all,
				now_[kVectors], now_[kCamera], now_[kDepth], now_[kNothing]);
			if (late_ != 0u)
				n += std::snprintf(text_ + n, sizeof(text_) - n, ". %u weren't drawn in time", late_);
			if (leftOut_ != 0u)
				std::snprintf(text_ + n, sizeof(text_) - n, ". %u came after a picture that wasn't taken", leftOut_);
		}
		now_ = {};
		late_ = leftOut_ = 0u;
		began_ = at;
		return text_;
	}

private:
	std::array<uint32_t, kWhats> now_{};
	std::array<double, kWhats> was_{};
	uint32_t late_ = 0u, leftOut_ = 0u;
	double began_ = 0.0;
	bool said_ = false;
	char text_[280]{};
};

} // namespace xemfg_standalone
