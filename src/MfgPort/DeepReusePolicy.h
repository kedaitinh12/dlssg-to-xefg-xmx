#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Which generated frames get the inner layers of XeFG's fusion U-Net from an earlier frame (DeepReuse): 2 to 6 of its twelve, a third of its arithmetic,
// see the picture at a sixteenth of its size and less, and what they say hardly changes from one of the game's pictures to the next. They are only the
// same for the same place between two pictures: the first of three goes by the first of three before, never by the second (tried on WARP, trial/chat-reuse).
// After DeepReuse of Valarck's dlssg-to-xefg (GPL-3.0); the camera's turn, the places' turns and all of the code are this mod's.
// No Windows types: tests/vulkan_runtime/policy_test.cpp.

#include <array>
#include <cmath>
#include <cstdint>

namespace xefg_deep_reuse
{

inline constexpr uint32_t kFirst = 2u, kLast = 6u; // of the U-Net's layers
inline constexpr uint32_t kPlaces = 5u;            // generated frames of a pair: 6x
inline constexpr int32_t kMostOf = 4;              // the setting: they run once in so many of the game's pictures

// What an Execute is about, for the U-Net that comes
struct Frame
{
	uint32_t place = 1u, count = 1u; // which one of how many between two of the game's pictures, from 1 on
	uint64_t of = 0u;                // XeFG's context
	uint64_t picture = 0u;           // which of the game's pictures these frames lead to, counted
	float turn = 0.0f;               // of the camera from the one picture to the other, in radians. 0 as well where the game doesn't say
	bool cut = false;                // another scene, or the game began anew
};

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
		Place& p = places_[f.place - 1u];
		const uint64_t of = (f.of * 0x9e3779b97f4a7c15ull ^ size) * 0x9e3779b97f4a7c15ull ^ f.count;
		// Not one from before a pause either, in which the U-Net ran whole without asking, or didn't run
		const bool same = p.has && p.of == of && !cut && p.picture + 1u == f.picture && std::fabs(f.turn - p.turn) <= kTurn;
		p.picture = f.picture;
		if (same && p.left != 0u)
		{
			--p.left;
			return true;
		}
		// The places don't all do it at the same picture: that one would take longer than the others
		p.left = static_cast<uint32_t>(every) - 1u - (same ? 0u : (f.place - 1u) % static_cast<uint32_t>(every));
		p.of = of;
		p.turn = f.turn;
		p.has = !cut; // between two scenes there's nothing that the next one could go by
		return false;
	}

private:
	static constexpr float kTurn = 0.01f; // the camera turns by so much more or less than when it was made: half a degree a picture

	struct Place
	{
		uint64_t of = 0u, picture = 0u;
		uint32_t left = 0u; // times that it can still be taken
		float turn = 0.0f;
		bool has = false;
	};
	std::array<Place, kPlaces> places_{};
	uint64_t cut_ = 0u;
};

} // namespace xefg_deep_reuse
