// SPDX-License-Identifier: GPL-3.0-or-later

#include "MenuPad.h"

#include "../../third_party/imgui/imgui.h"

#include <algorithm>
#include <utility>

namespace xemfg_standalone
{
namespace
{
struct XState // XINPUT_STATE
{
	DWORD count;
	WORD buttons;
	BYTE left, right;
	SHORT leftX, leftY, rightX, rightY;
};
} // namespace

void MenuPad::Stop() noexcept
{
	stop.store(true, std::memory_order_release);
	if (wake)
		SetEvent(wake);
	if (thread.joinable())
		thread.join();
	if (wake)
		CloseHandle(std::exchange(wake, nullptr));
}

void MenuPad::Want(bool menuOpen, bool opens) noexcept
{
	const uint32_t is = (menuOpen ? 1u : 0u) | (opens ? 2u : 0u);
	if (wanted.exchange(is, std::memory_order_acq_rel) == is)
		return;
	if (!thread.joinable() && is != 0u)
	{
		wake = CreateEventW(nullptr, FALSE, FALSE, nullptr);
		try
		{
			thread = std::thread([this] { Watch(); });
		}
		catch (...) // no thread: the menu has the keyboard and the mouse
		{
		}
	}
	if (wake)
		SetEvent(wake);
}

void MenuPad::Watch() noexcept
{
	const HMODULE dll = LoadLibraryExW(L"xinput1_4.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
	const auto get = dll ? reinterpret_cast<DWORD(WINAPI*)(DWORD, XState*)>(reinterpret_cast<void*>(GetProcAddress(dll, "XInputGetState"))) : nullptr;
	uint32_t pads = 0u; // those that answered
	ULONGLONG looked = 0u, before = GetTickCount64();
	BothSticks both;
	while (get && !stop.load(std::memory_order_acquire))
	{
		const uint32_t want = wanted.load(std::memory_order_acquire);
		WaitForSingleObject(wake, want == 0u ? INFINITE : (want & 1u) != 0u ? 8u : 50u);
		const ULONGLONG ms = GetTickCount64();
		const double passed = static_cast<double>((std::min)(ms - std::exchange(before, ms), 100ull)) * 0.001;
		if (want == 0u)
			continue;
		const bool all = pads == 0u ? looked == 0u || ms - looked >= 2000u : ms - looked >= 5000u;
		if (all)
			looked = ms;
		PadState sum;
		for (DWORD i = 0u; i < 4u; ++i)
		{
			if (!all && !(pads >> i & 1u))
				continue;
			XState s{};
			const bool is = get(i, &s) == ERROR_SUCCESS;
			pads = is ? pads | 1u << i : pads & ~(1u << i);
			if (!is)
				continue;
			sum.buttons |= s.buttons;
			if (static_cast<int>(s.leftX) * s.leftX / 2 + static_cast<int>(s.leftY) * s.leftY / 2 > static_cast<int>(sum.x) * sum.x / 2 + static_cast<int>(sum.y) * sum.y / 2)
				sum.x = s.leftX, sum.y = s.leftY;
		}
		there.store(pads != 0u, std::memory_order_relaxed);
		now.store(static_cast<uint64_t>(sum.buttons) | static_cast<uint64_t>(static_cast<uint16_t>(sum.x)) << 16 | static_cast<uint64_t>(static_cast<uint16_t>(sum.y)) << 32, std::memory_order_release);
		if (both.Next((want & 2u) != 0u && (sum.buttons & PadState::kSticks) == PadState::kSticks, passed))
			asks.store(true, std::memory_order_release);
	}
	if (dll)
		FreeLibrary(dll);
}

void MenuPad::Feed(ImGuiIO& io) const noexcept
{
	const bool is = there.load(std::memory_order_relaxed);
	io.BackendFlags = is ? io.BackendFlags | ImGuiBackendFlags_HasGamepad : io.BackendFlags & ~ImGuiBackendFlags_HasGamepad;
	if (!is)
		return;
	const uint64_t all = now.load(std::memory_order_acquire);
	const auto buttons = static_cast<uint16_t>(all);
	const float x = static_cast<float>(static_cast<int16_t>(all >> 16)) / 32767.0f, y = static_cast<float>(static_cast<int16_t>(all >> 32)) / 32767.0f;
	static constexpr std::pair<ImGuiKey, uint16_t> kButtons[] = { { ImGuiKey_GamepadDpadUp, 0x0001u }, { ImGuiKey_GamepadDpadDown, 0x0002u }, { ImGuiKey_GamepadDpadLeft, 0x0004u },
		{ ImGuiKey_GamepadDpadRight, 0x0008u }, { ImGuiKey_GamepadStart, 0x0010u }, { ImGuiKey_GamepadBack, 0x0020u }, { ImGuiKey_GamepadL3, 0x0040u }, { ImGuiKey_GamepadR3, 0x0080u },
		{ ImGuiKey_GamepadL1, 0x0100u }, { ImGuiKey_GamepadR1, 0x0200u }, { ImGuiKey_GamepadFaceDown, 0x1000u }, { ImGuiKey_GamepadFaceRight, 0x2000u }, { ImGuiKey_GamepadFaceLeft, 0x4000u },
		{ ImGuiKey_GamepadFaceUp, 0x8000u } };
	for (const auto& [key, bit] : kButtons)
		io.AddKeyEvent(key, (buttons & bit) != 0u);
	constexpr float kDead = 0.24f; // XINPUT_GAMEPAD_LEFT_THUMB_DEADZONE
	for (const auto& [key, by] : { std::pair{ ImGuiKey_GamepadLStickLeft, -x }, std::pair{ ImGuiKey_GamepadLStickRight, x }, std::pair{ ImGuiKey_GamepadLStickUp, y }, std::pair{ ImGuiKey_GamepadLStickDown, -y } })
	{
		const float v = std::clamp((by - kDead) / (1.0f - kDead), 0.0f, 1.0f);
		io.AddKeyAnalogEvent(key, v > 0.1f, v);
	}
}

} // namespace xemfg_standalone
