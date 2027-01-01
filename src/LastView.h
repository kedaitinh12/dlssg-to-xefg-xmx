#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// XeFG takes a frame for one of another scene when the camera looks elsewhere than in the frame before, and shows an old picture once more instead of
// making one in between. A game that doesn't give its camera has an empty view matrix in every frame, which is fine. But in a game that gives it, single
// frames can come without, and a matrix beside an empty one is another scene to XeFG: with every third frame so, 8 of 23 pictures were made. Such a frame
// keeps the view of the one before. That something was missing for others (Beer 0.15.2 on XeSS) is how this was found.
//
// The mod itself goes by how the camera turned from one frame to the next (CurvedFrames::TurnOf), and a view that is only kept knows nothing of that.
// So its axes are a little longer than 1: XeFG looks at where they point, and TurnOf takes them for none.

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iterator>

class LastView
{
public:
	static constexpr float kLonger = 1.02f; // TurnOf allows 0.02 for the square

	// Of the next frame. True: it had none, and has the last one's now
	bool Fill(float (&view)[16]) noexcept
	{
		const bool is = std::all_of(std::begin(view), std::end(view), [](float v) { return std::isfinite(v); }) && std::any_of(std::begin(view), std::end(view), [](float v) { return v != 0.0f; });
		if (is)
		{
			std::memcpy(last, view, sizeof(last));
			has = true;
			return false;
		}
		if (!has)
			return false;
		std::memcpy(view, last, sizeof(last));
		NoTurn(view);
		return true;
	}
	// The mod goes along no turn from or to this view. For XeFG it stays as it is
	static void NoTurn(float (&view)[16]) noexcept
	{
		for (int row = 0; row < 3; ++row)
			for (int axis = 0; axis < 3; ++axis)
				view[row * 4 + axis] *= kLonger;
	}
	void Reset() noexcept { has = false; }

private:
	float last[16]{};
	bool has = false;
};
