#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Asks Windows once a second what a graphics card does (CardPolicy.h), on a thread of its own, and NVIDIA's driver why it holds the clock back.

#include "CardPolicy.h"

#include <Windows.h>

#include <cstdint>

namespace xefg_card
{
// How much of this process' memory should be on the card and had to go into the main memory, in MB. Asks Windows once, on this thread
double MovedOff(const LUID& card, HANDLE process = nullptr) noexcept;

class Sensors
{
public:
	Sensors() noexcept = default;
	~Sensors() { Stop(); }
	Sensors(const Sensors&) = delete;
	Sensors& operator=(const Sensors&) = delete;

	// The card, and the game's process, 0: this one. Again for the same: nothing
	void Start(const LUID& card, uint32_t process) noexcept;
	void Stop() noexcept; // doesn't wait for the thread
	// How often there was an answer since Start. The last one, nothing known before the first
	uint64_t Latest(Reading& r) const noexcept;

private:
	struct Shared;
	Shared* shared = nullptr;
};
} // namespace xefg_card
