#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// A film grain or a dither that the game adds after its picture without the interface. Every pixel differs a little by that, and Tier 2 and 3, which keep the
// real frame's pixel wherever the two pictures differ, would dot the generated scene with the old one's. So where it's seen all over the picture a small
// difference is added to the generated scene, and only a larger one is taken for interface.
//
//   1. Look: of one tile in sixteen, whether the small differences in it go both ways. An interface is lighter or darker than the scene, a grain is both
//      (HudGrainLookCS in HudTierPass.cpp, HUD_MODE 7 in xefg_hud_tier.comp, HudGrainTile here).
//   2. HudGrainWatch: so many tiles of the picture have it, and it's this strong.
//   3. HudStays: what is interface all the same. The rest is the generated scene and what the real frame has more than its picture without interface
//      (BlendHudAlpha with everything shown through; kHudAlphaHlsl and HUD_MODE 6 with kHudFlagGrain).
//
// Cleaner UI takes every pixel for interface that isn't as in the picture without it, so that picture gets the grain first: on Vulkan by 1 to 3 (HUD_MODE 8),
// on Direct3D 12 by what HudlessMatch.cpp learns of it (HudlessColors.h, Map::grain).
//
// Without a grain nothing here changes a pixel. hud_tier_test.cpp and hud_alpha_gpu_test.cpp go by these numbers, and the shaders have the same.

#include "HudTierPolicy.h"

#include <atomic>
#include <cstdint>

namespace HudTier
{
	// Of kHudAlphaHlsl and HUD_MODE 6: small differences go along with the generated scene, and the third constant is how large those are
	inline constexpr uint32_t kHudFlagGrain = 16u;
	// The same: there's no frame before, so that an interface is opaque
	inline constexpr uint32_t kHudFlagOneFrame = 32u;
	// Of HUD_MODE 7: for Cleaner UI, which a grain of two steps is too much for already
	inline constexpr uint32_t kHudFlagFine = 64u;

	inline constexpr float kGrainFrom = 3.5f / 255.0f;  // from here on Tier 2 would take a difference for interface
	inline constexpr float kGrainFromFine = 0.004f;       // and Cleaner UI (DeltaHudApart.hlsli)
	inline constexpr float kGrainLeast = 6.5f / 255.0f; // what is taken for grain once there is one, at least and at most
	inline constexpr float kGrainMost = 16.5f / 255.0f;
	inline constexpr float kGrainUnit = 4096.0f;        // the shaders count in whole numbers

	// The small differences of one tile of 8x8 pixels
	struct HudGrainTile
	{
		uint32_t above = 0u, below = 0u; // lighter and darker than without the interface
		uint32_t amount = 0u, of = 0u;   // all of them together, and of how many pixels

		void Add(const float (&real)[3], const float (&hudless)[3], bool scRgb = false, float from = kGrainFrom) noexcept
		{
			float most = 0.0f, sum = 0.0f;
			for (int i = 0; i < 3; ++i)
			{
				const float apart = HudCode(real[i], scRgb) - HudCode(hudless[i], scRgb);
				const float size = apart < 0.0f ? -apart : apart;
				most = size > most ? size : most;
				sum += apart;
			}
			if (most > kGrainMost)
				return;
			++of;
			amount += static_cast<uint32_t>(most * kGrainUnit + 0.5f);
			if (most > from)
				++(sum > 0.0f ? above : below);
		}
		bool IsGrain() const noexcept
		{
			const uint32_t less = above < below ? above : below;
			return less >= 2u && less * 4u >= above + below;
		}
		uint32_t Mean() const noexcept { return of == 0u ? 0u : (amount + of / 2u) / of; }
	};

	// Of a pixel in the middle of 3x3: how far each of them is from the picture without interface. Whether it's interface although there is a grain: far more
	// than that alone, more than that and not by itself, or nearly all around it is, as where an opaque interface happens to have the scene's color
	inline bool HudStays(const float (&apart)[9], float limit) noexcept
	{
		uint32_t n = 0u;
		for (const float a : apart)
			n += a > limit ? 1u : 0u;
		return apart[4] > 2.0f * limit || n >= (apart[4] > limit ? 2u : 5u);
	}

	class HudGrainWatch
	{
	public:
		static constexpr uint32_t kCell = 32u;           // pixels from one tile that is looked at to the next
		static constexpr float kMuch = 0.25f;            // of these tiles have it: it's all over the scene, and no interface
		static constexpr float kLittle = 0.10f;
		static constexpr uint32_t kOn = 2u, kOff = 8u;   // frames in a row

		static constexpr uint32_t Tiles(uint32_t width, uint32_t height) noexcept { return ((width + kCell - 1u) / kCell) * ((height + kCell - 1u) / kCell); }

		// Of one of the game's frames: how many tiles have a grain, and how strong it is in all of them together (HudGrainTile::Mean)
		void Look(uint32_t tiles, uint32_t amount, uint32_t width, uint32_t height) noexcept
		{
			const uint32_t all = Tiles(width, height);
			const float share = all == 0u ? 0.0f : static_cast<float>(tiles) / static_cast<float>(all);
			seen_ = share >= kMuch;
			if (seen_)
			{
				// A grain's largest dots are three to four times as far off as they are on average
				const float mean = static_cast<float>(amount) / (static_cast<float>(tiles) * kGrainUnit);
				float limit = 3.0f * mean + 2.0f / 255.0f;
				limit = limit < kGrainLeast ? kGrainLeast : limit > kGrainMost ? kGrainMost : limit;
				limit_ = streak_ == 0u && !on_ ? limit : limit_ + (limit - limit_) * 0.25f;
			}
			if (on_ ? share >= kLittle : !seen_)
			{
				streak_ = 0u;
				return;
			}
			if (++streak_ < (on_ ? kOff : kOn))
				return;
			on_ = !on_;
			streak_ = 0u;
		}
		bool On() const noexcept { return on_; }
		float Limit() const noexcept { return limit_; }
		int32_t Steps() const noexcept { return static_cast<int32_t>(limit_ * 255.0f); } // of 255
		// What was counted as interface in the frame that Look has just had, without regard to the grain (by: with regard to it), says nothing of whether the
		// game's picture without interface is of use: the grain was counted with it
		bool Spoils(bool by) const noexcept { return !by && (on_ || seen_); }

	private:
		bool on_ = false, seen_ = false;
		uint32_t streak_ = 0u;
		float limit_ = kGrainLeast;
	};

	// For the menu: when a frame was last made with it on either API, and up to how many steps of 255 the grain is taken to go
	inline std::atomic<uint64_t> gHudGrainAtMs{ 0u };
	inline std::atomic<int32_t> gHudGrainSteps{ 0 };
	inline void NoteHudGrain(uint64_t nowMs, int32_t steps) noexcept
	{
		gHudGrainSteps.store(steps, std::memory_order_relaxed);
		gHudGrainAtMs.store(nowMs, std::memory_order_relaxed);
	}
} // namespace HudTier
