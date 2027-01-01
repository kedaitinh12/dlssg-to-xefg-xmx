// SPDX-License-Identifier: GPL-3.0-or-later
#include "ThreadStacks.h"

#include "Log.h"
#include "Plugin.h"
#include "ShortFreeze.h"
#include "StallWatchdog.h"

#include <cstring>
#include <string>
#include <vector>

namespace
{
	constexpr int kMost = 4; // in a session: a game that stands still again and again says the same each time

	// The watchdog's thread asks at every look while a stall lasts. True: it needn't again for this one
	bool OnStall(const char* stage) noexcept
	{
		static int taken = 0;
		if (taken >= kMost)
			return true;
		if (!Plugin::options.freezeStacks.load(std::memory_order_relaxed))
			return false; // the box may still be ticked
		// Without frames, and with nothing of the mod's to be waited for, the game is mostly in a menu or loads. It's frozen when its window is
		if (std::strcmp(stage, "no_evaluate") == 0 && !ThreadStacks::WindowHangs())
			return false;
		++taken;
		try
		{
			for (const std::string& line : ThreadStacks::Take())
				Log::Info("freeze {}", line);
		}
		catch (...)
		{
		}
		return true;
	}

	// The same for a game that stands still for a moment only
	uint32_t OnLook(uint64_t now, uint64_t last) noexcept
	{
		static ShortFreeze freeze;
		static std::vector<std::string> kept;
		if (!Plugin::options.freezeStacks.load(std::memory_order_relaxed))
			return 0u;
		try
		{
			switch (freeze.Look(now, last))
			{
			case ShortFreeze::Do::Take:
				kept = ThreadStacks::Take();
				break;
			case ShortFreeze::Do::Tell:
				Log::Info("freeze: the game made no frame for about {} ms and went on. After {} ms of them:", freeze.Stood(), freeze.Into());
				for (const std::string& line : kept)
					Log::Info("freeze {}", line);
				[[fallthrough]];
			case ShortFreeze::Do::Drop:
				kept.clear();
				break;
			default:
				break;
			}
		}
		catch (...)
		{
		}
		return ShortFreeze::kLook;
	}
} // namespace

void ThreadStacks::WatchStalls() noexcept
{
	Prepare();
	StallWatchdog::SetStacksCallback(&OnStall);
	StallWatchdog::SetLookCallback(&OnLook);
}
