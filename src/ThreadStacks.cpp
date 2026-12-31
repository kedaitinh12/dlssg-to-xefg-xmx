// SPDX-License-Identifier: GPL-3.0-or-later
#include "ThreadStacks.h"

#include "Log.h"
#include "Plugin.h"
#include "StallWatchdog.h"

#include <cstring>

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
} // namespace

void ThreadStacks::WatchStalls() noexcept
{
	Prepare();
	StallWatchdog::SetStacksCallback(&OnStall);
}
