// SPDX-License-Identifier: GPL-3.0-or-later
//
// What a game that asks for its input gets while the menu is open (src/standalone/front/HeldInput.h): nothing is pressed, and what goes up still goes up. And the two sticks that
// open the menu (src/standalone/MenuPad.h). Included by standalone_test.cpp.

#include "../../src/standalone/MenuPad.h"
#include "../../src/standalone/front/HeldInput.h"

#define DIRECTINPUT_VERSION 0x0800
#include <dinput.h>
#pragma comment(lib, "dinput8.lib")
#pragma comment(lib, "dxguid.lib")

namespace held_checks
{
namespace held = xemfg_standalone::held;

inline void Run()
{
	uint8_t pad[20];
	std::memset(pad, 0x5A, sizeof(pad));
	held::RestPad(pad);
	const bool rests = std::count(pad, pad + 4, uint8_t{ 0x5A }) == 4 && std::count(pad + 4, pad + 16, uint8_t{ 0 }) == 12 && std::count(pad + 16, pad + 20, uint8_t{ 0x5A }) == 4;
	BYTE keys[256];
	std::fill(std::begin(keys), std::end(keys), BYTE{ 0x81 });
	held::RestKeys(keys);
	const bool toggles = std::count(std::begin(keys), std::end(keys), BYTE{ 1 }) == 256 && held::RestKey(static_cast<SHORT>(0x8001)) == 1 && held::RestKey(static_cast<SHORT>(0x8000)) == 0;
	const auto events = [] { return std::array<DIDEVICEOBJECTDATA, 5>{ { { 30u, 0x80u, 1u }, { 30u, 0u, 2u }, { 4u, 7u, 3u }, { 12u, 0x80u, 4u }, { 13u, 0u, 5u } } }; };
	auto keyboard = events(), mouse = events(), other = events();
	const DWORD a = held::KeepReleases(held::Device::Keyboard, sizeof(keyboard[0]), keyboard.data(), 5u), b = held::KeepReleases(held::Device::Mouse, sizeof(mouse[0]), mouse.data(), 5u),
		c = held::KeepReleases(held::Device::Other, sizeof(other[0]), other.data(), 5u);
	const bool releases = a == 3u && keyboard[0].dwTimeStamp == 2u && keyboard[1].dwTimeStamp == 3u && keyboard[2].dwTimeStamp == 5u && b == 2u && mouse[0].dwTimeStamp == 2u && mouse[1].dwTimeStamp == 5u && c == 5u;
	const bool kinds = held::DeviceOf(0x413u) == held::Device::Keyboard && held::DeviceOf(0x112u) == held::Device::Mouse && held::DeviceOf(0x115u) == held::Device::Other;
	Check("the menu's input: nothing is pressed, and what goes up goes up", rests && toggles && releases && kinds, std::to_string(rests) + std::to_string(toggles) + std::to_string(releases) + std::to_string(kinds));

	xemfg_standalone::BothSticks sticks;
	int asked = 0;
	for (int i = 0; i < 18; ++i) // 0.9 s
		asked += sticks.Next(true, 0.05);
	const int soon = asked;
	sticks.Next(false, 0.05);
	for (int i = 0; i < 60; ++i) // three seconds: once
		asked += sticks.Next(true, 0.05);
	const int once = asked;
	sticks.Next(false, 0.05);
	for (int i = 0; i < 21; ++i)
		asked += sticks.Next(true, 0.05);
	Check("both sticks open the menu after a second, once", soon == 0 && once == 1 && asked == 2, std::to_string(soon) + ", " + std::to_string(once) + ", " + std::to_string(asked));
}

// A game that asks for the keys in every way there is
class Asker
{
public:
	explicit Asker(HWND window)
	{
		if (FAILED(DirectInput8Create(GetModuleHandleW(nullptr), DIRECTINPUT_VERSION, IID_IDirectInput8W, reinterpret_cast<void**>(input.GetAddressOf()), nullptr)) ||
			FAILED(input->CreateDevice(GUID_SysKeyboard, &keyboard, nullptr)) || FAILED(keyboard->SetDataFormat(&c_dfDIKeyboard)) ||
			FAILED(keyboard->SetCooperativeLevel(window, DISCL_BACKGROUND | DISCL_NONEXCLUSIVE)) || FAILED(keyboard->Acquire()))
			keyboard.Reset();
	}
	~Asker()
	{
		if (keyboard)
			keyboard->Unacquire();
	}
	// Who says that K is down: 1 GetAsyncKeyState, 2 GetKeyState, 4 GetKeyboardState, 8 DirectInput
	int Down()
	{
		BYTE all[256]{}, direct[256]{};
		const BOOL is = GetKeyboardState(all);
		return (GetAsyncKeyState('K') < 0 ? 1 : 0) | (GetKeyState('K') < 0 ? 2 : 0) | (is && (all['K'] & 0x80) ? 4 : 0) |
			(keyboard && SUCCEEDED(keyboard->GetDeviceState(sizeof(direct), direct)) && (direct[DIK_K] & 0x80) ? 8 : 0);
	}

private:
	ComPtr<IDirectInput8W> input;
	ComPtr<IDirectInputDevice8W> keyboard;
};
} // namespace held_checks
