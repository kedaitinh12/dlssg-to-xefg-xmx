// SPDX-License-Identifier: GPL-3.0-or-later
//
// While the menu is open, the mouse and the keyboard are the menu's: the messages of the game's window go to the host instead, and the
// game can't hold the cursor. Keys that go up still reach the game, or it would think that they're held.

#include "Front.h"

#include "../../../third_party/minhook/include/MinHook.h"

namespace xemfg_standalone
{
namespace
{
Block* gBlock = nullptr;
HWND gWindow = nullptr;
WNDPROC gBefore = nullptr;
bool gUnicode = false, gOpen = false, gHooked = false;
RECT gClip{};

decltype(&SetCursorPos) gSetCursorPos = nullptr;
decltype(&ClipCursor) gClipCursor = nullptr;

bool Open() noexcept { return gBlock && gBlock->menuOpen.load(std::memory_order_acquire) != 0u; }

BOOL WINAPI HookSetCursorPos(int x, int y) { return Open() ? TRUE : gSetCursorPos(x, y); }
BOOL WINAPI HookClipCursor(const RECT* r)
{
	if (!Open())
		return gClipCursor(r);
	if (r)
		gClip = *r; // for when the menu closes
	return TRUE;
}

void Push(UINT m, WPARAM w, LPARAM l) noexcept
{
	const uint32_t n = gBlock->inputs.load(std::memory_order_relaxed);
	gBlock->input[n % kInputs] = { m, static_cast<uint32_t>(w), static_cast<int32_t>(l) };
	gBlock->inputs.store(n + 1u, std::memory_order_release);
}

LRESULT CALLBACK Procedure(HWND window, UINT m, WPARAM w, LPARAM l)
{
	const auto game = [&] { return gUnicode ? CallWindowProcW(gBefore, window, m, w, l) : CallWindowProcA(gBefore, window, m, w, l); };
	if (!Open())
		return game();
	switch (m)
	{
	case WM_MOUSEMOVE:
	case WM_LBUTTONDOWN:
	case WM_LBUTTONDBLCLK:
	case WM_RBUTTONDOWN:
	case WM_RBUTTONDBLCLK:
	case WM_MBUTTONDOWN:
	case WM_MOUSEWHEEL:
	case WM_KEYDOWN:
	case WM_CHAR:
		Push(m, w, l);
		return 0;
	case WM_SYSKEYDOWN:
		if (w == VK_F4 || w == VK_TAB)
			return game();
		Push(m, w, l);
		return 0;
	case WM_LBUTTONUP:
	case WM_RBUTTONUP:
	case WM_KEYUP:
	case WM_SYSKEYUP:
		Push(m, w, l);
		return game();
	case WM_INPUT:
		return DefWindowProcW(window, m, w, l);
	default:
		return game();
	}
}
} // namespace

void WatchInput(HWND window, Block* block) noexcept
{
	gBlock = block;
	const bool open = Open();
	if (open && !gHooked)
	{
		gHooked = true;
		if (MH_CreateHook(reinterpret_cast<void*>(&SetCursorPos), reinterpret_cast<void*>(&HookSetCursorPos), reinterpret_cast<void**>(&gSetCursorPos)) == MH_OK)
			MH_EnableHook(reinterpret_cast<void*>(&SetCursorPos));
		if (MH_CreateHook(reinterpret_cast<void*>(&ClipCursor), reinterpret_cast<void*>(&HookClipCursor), reinterpret_cast<void**>(&gClipCursor)) == MH_OK)
			MH_EnableHook(reinterpret_cast<void*>(&ClipCursor));
	}
	if (open && gWindow != window)
	{
		// Only when the menu is opened for the first time: a game that nobody opens it in keeps its window as it is
		gUnicode = IsWindowUnicode(window) != FALSE;
		const auto mine = reinterpret_cast<LONG_PTR>(&Procedure);
		const LONG_PTR before = gUnicode ? GetWindowLongPtrW(window, GWLP_WNDPROC) : GetWindowLongPtrA(window, GWLP_WNDPROC);
		if (before && before != mine)
		{
			gBefore = reinterpret_cast<WNDPROC>(before);
			gWindow = window;
			gUnicode ? SetWindowLongPtrW(window, GWLP_WNDPROC, mine) : SetWindowLongPtrA(window, GWLP_WNDPROC, mine);
		}
	}
	if (open == gOpen)
		return;
	gOpen = open;
	if (open)
	{
		GetClipCursor(&gClip);
		if (gClipCursor)
			gClipCursor(nullptr);
	}
	else if (gClipCursor)
		gClipCursor(&gClip);
}

} // namespace xemfg_standalone
