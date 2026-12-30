#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Frame Warp behind OptiScaler's XeFG output (HostWarp.h): which pictures a frame lies between that XeFG's swap chain is about to show, and
// where, and how the game's camera turned. Without Windows or Direct3D (tests/standalone/warp_test.cpp).
//
// What XeFG does was seen from outside, by the Direct3D and DXGI calls that come (libxess_fg.dll 1.3.1.78): the game's Present makes the frames
// and shows the first of them itself, a thread of its own shows the others at their time and the game's picture last. The game's next Present makes
// frames again before that last one is shown, and shows none until it was.

#include "WarpPolicy.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>

namespace xemfg_warp
{

// The three places in XeFG's code that show a frame (src/pacing/HostPresentWait.cpp tells them apart)
enum class From : uint8_t
{
	Opens, // the first frame between two pictures, or a picture that nothing was made for
	Paced, // the ones after it
	Last   // the newer picture
};

struct Pair
{
	uint64_t id = 0u;
	int64_t before = 0, at = 0; // when the game showed its two pictures. before = 0: the newer one doesn't follow from the other
	uint32_t made = 0u;         // frames between them
	uint64_t through = 0u;      // the fence's value from which on the graphics card is done with what was recorded for them. 0: not known yet
	uint64_t drawn = 0u;        // and with the last frame that shows something of the newer picture
	double fov = 0.0;
	Turn turn;                  // from one to the other: the camera's at first, and what it goes by once that is known
	bool sure = false;          // the interface is known, HostWarpTake.hlsl
	bool nearby = false;        // what is near is looked for by the depth
	Planes planes;              // of that depth, where distances are measured
	bool measures = false;      // the weapon's
	bool deep = false;          // and that of what the camera goes around: how near each place is was kept
	bool read = false;          // the motion between them
	bool held = false;          // WarpHold.hlsl has learned from it
};

class Pairs
{
public:
	static constexpr uint32_t kKept = 3u;

	// XeFG makes the frames between the last picture and one that the game shows now. Null: the graphics card still has what was recorded for the
	// oldest pair, whose place this one would take. done: the fence's value
	Pair* Begin(int64_t now, uint32_t made, bool cut, uint64_t done) noexcept
	{
		const int64_t before = cut ? 0 : last;
		last = now;
		++begun;
		Pair& p = pairs[begun % kKept];
		if (p.id != 0u && (p.through == 0u || p.through > done || p.drawn > done))
			return nullptr;
		p = {};
		p.id = begun;
		p.before = before;
		p.at = now;
		p.made = made;
		return &p;
	}

	struct Frame
	{
		Pair* pair = nullptr; // null: nothing is known about it
		double share = 1.0;   // of the way from the picture before to the newer one
	};

	// place: among the made frames, for Paced only: 1 is the second one
	Frame Show(From from, uint64_t place, int64_t now) noexcept
	{
		if (from == From::Opens)
		{
			if (opened == begun)
			{
				last = now; // the game's own picture. What comes next follows from it
				shown = 0u;
				return {};
			}
			shown = opened = begun;
		}
		Pair* const p = Find(shown);
		if (!p || (from == From::Paced && (place == 0u || place >= p->made)))
			return {};
		const double steps = p->made + 1.0;
		return { p, from == From::Opens ? 1.0 / steps : from == From::Paced ? (static_cast<double>(place) + 1.0) / steps : 1.0 };
	}

	// The queue that shows the frames signals `value` after the frame that Show() was called for. It waited for the frame to be made, so what was
	// recorded with it is done as well
	void Signalled(uint64_t value) noexcept
	{
		for (Pair& p : pairs)
			if (p.id != 0u && p.id <= opened && p.through == 0u)
				p.through = value;
	}

	// The oldest pair whose motion can be read by now
	Pair* Readable(uint64_t done) noexcept
	{
		Pair* oldest = nullptr;
		for (Pair& p : pairs)
			if (p.id != 0u && !p.read && p.through != 0u && p.through <= done && (!oldest || p.id < oldest->id))
				oldest = &p;
		return oldest;
	}

	uint32_t Slot(const Pair& p) const noexcept { return static_cast<uint32_t>(p.id % kKept); }

	// The pair whose newer picture is this one's older. Null: it isn't kept
	Pair* Before(const Pair& p) noexcept
	{
		Pair* const b = p.before != 0 ? Find(p.id - 1u) : nullptr;
		return b && b->at == p.before ? b : nullptr;
	}

	// No frames are made any more. What the graphics card has stays taken
	void Break() noexcept { last = 0; }

private:
	Pair* Find(uint64_t id) noexcept
	{
		Pair& p = pairs[id % kKept];
		return id != 0u && p.id == id ? &p : nullptr;
	}

	std::array<Pair, kKept> pairs{};
	uint64_t begun = 0u, opened = 0u, shown = 0u;
	int64_t last = 0;
};

// ---- The game's camera ---------------------------------------------------------------------------------------------------------------------

// How the view turned between two view matrices, whose first three columns are the camera's axes to the right, up and ahead: what OptiScaler gives XeFG
// where the game's camera is known to it, and otherwise all zeros
inline Turn TurnOf(const float before[16], const float now[16]) noexcept
{
	double m[3][3]; // to the right, down and ahead, of the camera before: how the one now has them
	for (int r = 0; r < 3; ++r)
		for (int c = 0; c < 3; ++c)
		{
			double sum = 0.0;
			for (int i = 0; i < 3; ++i)
				sum += static_cast<double>(before[i * 4 + r]) * now[i * 4 + c];
			m[r][c] = (r == 1) != (c == 1) ? -sum : sum;
		}
	const double all = m[0][2] * m[0][2] + m[1][2] * m[1][2] + m[2][2] * m[2][2];
	if (!(all > 0.98 && all < 1.02) || m[2][2] <= 0.0)
		return {};
	return Lens::OfMatrix(m, true);
}

// A camera is there at once, and the motion between the pictures only when the graphics card is through with it. But it can be another one than the
// picture's, or have its axes the other way round. So it counts once it has said the same as the motion for a while
class CameraTrust
{
public:
	void Compare(const Turn& camera, const Turn& motion) noexcept
	{
		if (!camera.known || !motion.known)
			return;
		const double turned = std::hypot(motion.right, motion.down), off = std::hypot(camera.right - motion.right, camera.down - motion.down);
		if ((std::max)(turned, off) < 0.003)
			return;
		good = off < (std::max)(turned * 0.1, 0.0006) ? (std::min)(good + 1, 12) : (std::max)(good - 4, 0);
	}
	bool Trusted() const noexcept { return good >= 8; }

private:
	int good = 0;
};

// Whether the game's camera for the next picture is there already when a frame is about to be shown, and for how long. A frame could then be turned to that
// camera, which knows a gamepad, a gun's kick and a camera that moves by itself, in place of the mouse. Only measured so far. The camera itself comes to
// OptiScaler, which hands on the picture's depth and motion at once: when the first of them comes, the camera is known at the latest
class NextCamera
{
public:
	// From the game's thread. id: of the picture that something is handed over for
	void Told(uint32_t id, int64_t now) noexcept
	{
		if (last.exchange(id, std::memory_order_relaxed) != id)
			told.store(now, std::memory_order_release);
	}
	// shown: when the game showed the newer picture of the frame's pair. Whatever is told of after that is for the one behind it
	void Shows(int64_t shown, int64_t now, double ticksPerMs) noexcept
	{
		const int64_t at = told.load(std::memory_order_acquire);
		++frames;
		if (at <= shown || at > now)
			return;
		++there;
		lead.Add(static_cast<double>(now - at) / ticksPerMs);
	}
	uint32_t Frames() const noexcept { return frames; }
	double Share() const noexcept { return frames != 0u ? static_cast<double>(there) / frames : 0.0; } // of the frames, that had it
	const WaitTimes& Lead() const noexcept { return lead; }                                           // in ms, of those

private:
	std::atomic<uint32_t> last{ UINT32_MAX };
	std::atomic<int64_t> told{ 0 };
	uint32_t frames = 0u, there = 0u;
	WaitTimes lead;
};

} // namespace xemfg_warp
