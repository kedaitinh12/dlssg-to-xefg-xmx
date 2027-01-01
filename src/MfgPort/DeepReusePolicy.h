#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Which generated frames get the inner layers of XeFG's fusion U-Net from an earlier frame (DeepReuse): 2 to 6 of its twelve, a third of its arithmetic,
// see the picture at a sixteenth of its size and less, and what they say hardly changes from one of the game's pictures to the next. They are only the
// same for the same place between two pictures: the first of three goes by the first of three before, never by the second (tried on WARP, trial/chat-reuse).
// After DeepReuse of Valarck's dlssg-to-xefg (GPL-3.0); the camera's turn, the places' turns and all of the code are this mod's.
// And the same for all of the coarse flow net but its last layer (CoarseReuse), after coarseReuse there: the finer net goes over what it finds anyway.
// No Windows types: tests/vulkan_runtime/policy_test.cpp.

#include "../CurvedFrames.h"

#include <array>
#include <cmath>
#include <cstdint>

namespace xefg_deep_reuse
{

inline constexpr uint32_t kFirst = 2u, kLast = 6u; // of the U-Net's layers
inline constexpr uint32_t kPlaces = 5u;            // generated frames of a pair: 6x
inline constexpr int32_t kMostOf = 4;              // the setting: they run once in so many of the game's pictures
inline constexpr int32_t kMostOfCoarse = 6;        // and the coarse flow net

// What an Execute is about, for the U-Net that comes
struct Frame
{
	uint32_t place = 1u, count = 1u; // which one of how many between two of the game's pictures, from 1 on
	uint64_t of = 0u;                // XeFG's context
	uint64_t picture = 0u;           // which of the game's pictures these frames lead to, counted
	float turn = 0.0f;               // of the camera from the one picture to the other, in radians. 0 as well where the game doesn't say
	bool cut = false;                // another scene, or the game began anew
};

// By how much the camera turned between the two, for Frame::turn
inline float TurnBetween(const float before[16], const float now[16]) noexcept
{
	const CurvedFrames::Turn turn = CurvedFrames::TurnOf(before, now);
	return turn.known ? static_cast<float>(std::sqrt(turn.right * turn.right + turn.down * turn.down + turn.ahead * turn.ahead)) : 0.0f;
}

// Something that a net made for one of the game's pictures, and that the next ones may go by
struct Kept
{
	uint64_t of = 0u, picture = 0u;
	uint32_t left = 0u; // times that it can still be taken
	float turn = 0.0f;
	bool has = false;

	// of: everything that it depends on besides the picture. later: by how many pictures its first turn is put off, for not all of them to run at the same one
	bool Take(int32_t every, const Frame& f, uint64_t whose, bool cut, uint32_t later) noexcept
	{
		constexpr float kTurn = 0.01f; // the camera turns by so much more or less than when it was made: half a degree a picture
		// Not one from before a pause either, in which the net ran whole without asking, or didn't run
		const bool same = has && of == whose && !cut && picture + 1u == f.picture && std::fabs(f.turn - turn) <= kTurn;
		picture = f.picture;
		if (same && left != 0u)
		{
			--left;
			return true;
		}
		left = static_cast<uint32_t>(every) - 1u - (same ? 0u : later % static_cast<uint32_t>(every));
		of = whose;
		turn = f.turn;
		has = !cut; // between two scenes there's nothing that the next one could go by
		return false;
	}
};

inline uint64_t Whose(const Frame& f, uint64_t size, uint32_t more = 0u) noexcept
{
	return (f.of * 0x9e3779b97f4a7c15ull ^ size) * 0x9e3779b97f4a7c15ull ^ f.count ^ uint64_t{ more } << 32u;
}

// What a route does with the U-Net it is about to record. place 0: all of it as ever. Else which of kPlaces tensors layer kLast writes, from 1 on, and with
// taken that it doesn't, as that tensor has it already: kFirst to kLast stay out
struct Layers
{
	uint32_t place = 0u;
	bool taken = false;
};

class Places
{
public:
	// Once for each U-Net that is recorded. size: what else the layers' output depends on. True: take what this place kept. False: it's made now, and kept
	bool Take(int32_t every, const Frame& f, uint64_t size) noexcept
	{
		if (every < 2 || f.place < 1u || f.place > kPlaces || f.place > f.count)
		{
			*this = {};
			return false;
		}
		if (f.cut)
			cut_ = f.picture;
		const bool cut = cut_ == f.picture && f.picture != 0u; // for all the frames before it, also when only the first one says so
		// The places don't all do it at the same picture: that one would take longer than the others
		return places_[f.place - 1u].Take(every, f, Whose(f, size), cut, f.place - 1u);
	}

private:
	std::array<Kept, kPlaces> places_{};
	uint64_t cut_ = 0u;
};

// The coarse flow net's. Its tensors are there once: where each frame of a pair has flows of its own (ShareFlows off), the next one writes over them, and
// nothing is ever taken
class Coarse
{
public:
	// Once for each that is recorded. True: its last layer goes by what the others made before
	bool Take(int32_t every, const Frame& f, uint64_t size) noexcept
	{
		if (every < 2)
		{
			*this = {};
			return false;
		}
		// One picture after the first place of the U-Net's inner layers
		return kept_.Take(every, f, Whose(f, size, f.place), f.cut, 1u);
	}

private:
	Kept kept_;
};

} // namespace xefg_deep_reuse
