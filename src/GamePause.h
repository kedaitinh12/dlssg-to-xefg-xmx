#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// A game tells Streamline when it shows something else than its own frames: a menu, a film, a loading screen (DLSSG.NotRenderingGameFrames). Nothing
// there moves the way its motion vectors say, if it gives any at all, so generated frames smear the pointer and the text and cost what the menu could
// do without. Nothing is generated meanwhile, as with a game that turns generating off for its menu by itself.
//
// Not every game's word can be taken for it. One that says so from its start on would never get a generated frame, so a game has to have said for a
// moment that it shows its frames before the other counts, and again after every pause. And one frame alone that says so is no menu.
//
// That the word is read at all is after nr_asi_main.cpp of DLSSNR-AMD (MIT, Copyright (c) 2026 mochizuki0323). No code of it is used.

#include <atomic>
#include <cstdint>

namespace game_pause
{
	inline constexpr uint32_t kShown = 30u; // of the game's frames in a row, before its word counts
	inline constexpr uint32_t kGone = 2u;   // in a row that aren't its own, before nothing is generated
	inline constexpr uint32_t kNever = 600u; // from the start on without one of its own: the log says that it isn't gone by

	enum class News : uint8_t { None, Paused, Resumed, NotGoneBy };

	struct Watch
	{
		uint32_t shown = 0u;
		uint32_t gone = 0u;
		bool everShown = false;
		bool paused = false;

		// Once for every frame of the game. wanted: the setting. gone: what the game says of this frame
		News Next(bool wanted, bool saysGone) noexcept
		{
			if (!saysGone)
			{
				gone = 0u;
				if (shown < kShown)
					++shown;
				everShown = everShown || shown >= kShown;
				return Set(false);
			}
			if (gone < kNever + 1u)
				++gone;
			if (!wanted)
			{
				paused = false;
				return News::None;
			}
			if (paused)
				return News::None;
			if (shown >= kShown && gone >= kGone)
				return Set(true);
			if (gone < kGone)
				return News::None; // one alone takes nothing from what the game has shown
			shown = 0u;
			return !everShown && gone == kNever ? News::NotGoneBy : News::None;
		}

	private:
		News Set(bool to) noexcept
		{
			if (paused == to)
				return News::None;
			paused = to;
			shown = 0u;
			return to ? News::Paused : News::Resumed;
		}
	};

	// What the menu shows
	inline std::atomic<bool> gPaused{ false };
	inline std::atomic<bool> gNotGoneBy{ false };

	inline const char* Say(News news) noexcept
	{
		switch (news)
		{
		case News::Paused: return "The game says that it shows a menu or a film instead of its own frames: nothing is generated until it's back (PauseInMenus)";
		case News::Resumed: return "The game shows its own frames again, so they are generated again";
		case News::NotGoneBy: return "The game has said since its start that it doesn't show its own frames. Frames are generated anyway, its word isn't gone by";
		default: return nullptr;
		}
	}

	// For both APIs, at the first of a pair's frames: the others go the way that it went. log: takes the line, if there is one to write
	template <class Log> bool First(Watch& watch, bool wanted, bool saysGone, Log&& log)
	{
		const News news = watch.Next(wanted, saysGone);
		if (news == News::None)
			return watch.paused;
		gPaused.store(watch.paused, std::memory_order_relaxed);
		gNotGoneBy.store(news == News::NotGoneBy, std::memory_order_relaxed);
		static std::atomic<uint32_t> sLines{ 0u }; // a game may go to its menu very often
		if (sLines.fetch_add(1u, std::memory_order_relaxed) < 40u)
			log(Say(news));
		return watch.paused;
	}
}
