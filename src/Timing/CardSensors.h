#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Asks Windows once a second what a graphics card does (CardPolicy.h), on a thread of its own, and NVIDIA's driver why it holds the clock back. Never on
// the game's thread: one such question can take some milliseconds.

#include "CardPolicy.h"

#include <Windows.h>

#include <cstdint>

namespace xefg_card
{
class Sensors
{
public:
	Sensors() noexcept = default;
	~Sensors() { Stop(); }
	Sensors(const Sensors&) = delete;
	Sensors& operator=(const Sensors&) = delete;

	enum class Ask : uint8_t
	{
		All,
		Memory, // only Reading::inRamMB and Reading::promise, every two seconds: for as long as a game runs
	};
	// The card, and the game's process, 0: this one. Again for the same: nothing
	void Start(const LUID& card, uint32_t process, Ask what = Ask::All) noexcept;
	void Stop() noexcept; // doesn't wait for the thread
	// How often there was an answer since Start. The last one, nothing known before the first
	uint64_t Latest(Reading& r) const noexcept;
	// How many of the ms between two moments of Now() Windows or the driver needed for the last question that one of these threads had. A driver that is
	// asked may hold up the game meanwhile
	static double Asking(double from, double to) noexcept;
	static double Now() noexcept;

private:
	struct Shared;
	Shared* shared = nullptr;
};
} // namespace xefg_card
