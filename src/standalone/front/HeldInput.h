#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// While the menu is open nothing is pressed, for a game that asks for it instead of waiting for messages: the keys (GetAsyncKeyState, GetKeyState, GetKeyboardState, raw input in one
// go), a gamepad (XInput), and the keyboard and the mouse of DirectInput 8. That a menu has to keep the controller from the game as well is from VIPT 0.4.3 (noasden, GPL-3.0,
// vipt/src/pads.rs), and the code is this mod's own. What goes up still gets to the game, or it would think that it's held.
// A gamepad that the game reads from the device itself (a PlayStation one without Steam Input, GameInput) isn't kept from it.

#include <Windows.h>

#include <cstdint>
#include <cstring>

namespace xemfg_standalone::held
{

// XINPUT_STATE: a count of the changes, and then 12 bytes of buttons, triggers and sticks, which are all 0 when nobody touches it
inline void RestPad(void* state) noexcept
{
	if (state)
		std::memset(static_cast<uint8_t*>(state) + 4, 0, 12u);
}

// GetKeyState and GetKeyboardState say in the lowest bit whether Caps Lock and the like are on. That stays
inline SHORT RestKey(SHORT state) noexcept { return static_cast<SHORT>(state & 1); }
inline void RestKeys(BYTE* all) noexcept
{
	for (int i = 0; all && i < 256; ++i)
		all[i] &= 1;
}

enum class Device : uint32_t { Other, Mouse, Keyboard }; // DI8DEVTYPE_MOUSE is 0x12, DI8DEVTYPE_KEYBOARD 0x13
inline Device DeviceOf(uint32_t type) noexcept { return (type & 0xFFu) == 0x12u ? Device::Mouse : (type & 0xFFu) == 0x13u ? Device::Keyboard : Device::Other; }

// IDirectInputDevice8::GetDeviceState
inline void RestState(Device device, DWORD bytes, void* data) noexcept
{
	if (data && device != Device::Other)
		std::memset(data, 0, bytes);
}
// IDirectInputDevice8::GetDeviceData: of the events only what goes up is left. each: bytes from one to the next, which begin with the place (a button of the mouse from 12 on) and
// the value. How many are left
inline DWORD KeepReleases(Device device, DWORD each, void* data, DWORD count) noexcept
{
	if (device == Device::Other || !data || each < 8u)
		return count;
	auto* const at = static_cast<uint8_t*>(data);
	DWORD left = 0u;
	for (DWORD i = 0u; i < count; ++i)
	{
		uint32_t place = 0u, value = 0u;
		std::memcpy(&place, at + static_cast<size_t>(i) * each, 4u);
		std::memcpy(&value, at + static_cast<size_t>(i) * each + 4u, 4u);
		if ((value & 0x80u) != 0u || (device == Device::Mouse && place < 12u))
			continue;
		if (left != i)
			std::memmove(at + static_cast<size_t>(left) * each, at + static_cast<size_t>(i) * each, each);
		++left;
	}
	return left;
}

} // namespace xemfg_standalone::held
