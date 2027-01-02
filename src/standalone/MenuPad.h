#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// The menu with a gamepad that Windows has as an Xbox controller (XInput): the arrows or the left stick go through it, A takes, B goes back, LB and RB go to the next tab. Both sticks
// pressed for a second open and close it, where the player has asked for that: games use both of them at once as well, but hardly for so long. The pad is asked by a thread, as one
// that isn't there takes long to say so, and only while the menu is open or may be opened with it.

#include <Windows.h>

#include <atomic>
#include <cstdint>
#include <thread>

struct ImGuiIO;

namespace xemfg_standalone
{

// Whether both sticks have been down for long enough, once each time
class BothSticks
{
public:
	static constexpr double kSeconds = 1.0;
	bool Next(bool both, double seconds) noexcept
	{
		held = both ? held + seconds : 0.0;
		said = said && both;
		return held >= kSeconds && !said ? said = true : false;
	}

private:
	double held = 0.0;
	bool said = false;
};

struct PadState
{
	uint16_t buttons = 0u;
	int16_t x = 0, y = 0;
	static constexpr uint16_t kSticks = 0x00C0u; // XINPUT_GAMEPAD_LEFT_THUMB and RIGHT_THUMB
};

class MenuPad
{
public:
	~MenuPad() { Stop(); }
	void Stop() noexcept;
	// What is wanted now. Both false: nobody is asked
	void Want(bool menuOpen, bool opens) noexcept;
	// Once for each time that both sticks were held
	bool Asked() noexcept { return asks.exchange(false, std::memory_order_acq_rel); }
	// What is pressed, for Dear ImGui
	void Feed(ImGuiIO& io) const noexcept;

private:
	void Watch() noexcept;

	std::thread thread;
	HANDLE wake = nullptr;
	std::atomic<uint32_t> wanted{ 0u }; // 1: the menu is open, 2: it may be opened with the pad
	std::atomic<bool> stop{ false }, asks{ false }, there{ false };
	std::atomic<uint64_t> now{ 0u }; // PadState
};

} // namespace xemfg_standalone
