// SPDX-License-Identifier: GPL-3.0-or-later
//
// While the menu is open, the mouse and the keyboard are the menu's: the messages of the game's window go to the host instead, and the
// game can't hold the cursor. Keys that go up still reach the game, or it would think that they're held. A game that asks for the keys
// instead, and a gamepad, which has no messages: HeldInput.h.

#include "HeldInput.h"
#include "Hooks.h"

#include <intrin.h>
#include <unknwn.h>

#include <iterator>
#include <utility>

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

// The host is in the game's process, and asks for the same keys and the same gamepad: it's told how they are
HMODULE gHost = nullptr;
bool Kept(const void* caller) noexcept
{
	HMODULE at = nullptr;
	return Open() && !(gHost && GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, static_cast<const wchar_t*>(caller), &at) && at == gHost);
}

decltype(&GetAsyncKeyState) gGetAsyncKeyState = nullptr;
decltype(&GetKeyState) gGetKeyState = nullptr;
decltype(&GetKeyboardState) gGetKeyboardState = nullptr;
decltype(&GetRawInputBuffer) gGetRawInputBuffer = nullptr;
SHORT WINAPI HookGetAsyncKeyState(int key) { return Kept(_ReturnAddress()) ? SHORT{} : gGetAsyncKeyState(key); }
SHORT WINAPI HookGetKeyState(int key) { return Kept(_ReturnAddress()) ? held::RestKey(gGetKeyState(key)) : gGetKeyState(key); }
BOOL WINAPI HookGetKeyboardState(PBYTE keys)
{
	const bool kept = Kept(_ReturnAddress());
	const BOOL is = gGetKeyboardState(keys);
	if (is && kept)
		held::RestKeys(keys);
	return is;
}
UINT WINAPI HookGetRawInputBuffer(PRAWINPUT data, PUINT bytes, UINT header)
{
	const bool kept = Kept(_ReturnAddress());
	const UINT n = gGetRawInputBuffer(data, bytes, header);
	return kept && data && n != static_cast<UINT>(-1) ? 0u : n; // they're taken, and nobody gets them
}

// A game has one of these, or loads another beside it. Each is hooked by itself, for the way back to each is its own
constexpr const wchar_t* kXInput[] = { L"xinput1_4.dll", L"xinput1_3.dll", L"xinput9_1_0.dll", L"xinputuap.dll", L"xinput1_2.dll", L"xinput1_1.dll" };
using XInputGet = DWORD(WINAPI*)(DWORD, void*);
using XInputStroke = DWORD(WINAPI*)(DWORD, DWORD, void*);
template <size_t N, int Kind> XInputGet gPadState = nullptr;
template <size_t N> XInputStroke gPadStroke = nullptr;
template <size_t N, int Kind>
DWORD WINAPI HookPadState(DWORD pad, void* state)
{
	const bool kept = Kept(_ReturnAddress());
	const DWORD is = gPadState<N, Kind>(pad, state);
	if (is == ERROR_SUCCESS && kept)
		held::RestPad(state);
	return is;
}
template <size_t N>
DWORD WINAPI HookPadStroke(DWORD pad, DWORD reserved, void* stroke)
{
	const bool kept = Kept(_ReturnAddress());
	const DWORD is = gPadStroke<N>(pad, reserved, stroke);
	return is == ERROR_SUCCESS && kept ? static_cast<DWORD>(ERROR_EMPTY) : is;
}
bool gPadsHooked[std::size(kXInput)]{};
// A function that two of the dlls share is hooked once, which MinHook sees to
template <class Fn>
bool HookQuietly(void* function, Fn hook, Fn& original) noexcept
{
	return function && MH_CreateHook(function, reinterpret_cast<void*>(hook), reinterpret_cast<void**>(&original)) == MH_OK && MH_EnableHook(function) == MH_OK;
}
template <size_t... N>
void HookPads(std::index_sequence<N...>) noexcept
{
	const auto one = [](auto n) {
		constexpr size_t i = decltype(n)::value;
		const HMODULE dll = gPadsHooked[i] ? nullptr : GetModuleHandleW(kXInput[i]);
		if (!dll)
			return;
		gPadsHooked[i] = true;
		const bool state = HookQuietly(reinterpret_cast<void*>(GetProcAddress(dll, "XInputGetState")), &HookPadState<i, 0>, gPadState<i, 0>);
		HookQuietly(reinterpret_cast<void*>(GetProcAddress(dll, MAKEINTRESOURCEA(100))), &HookPadState<i, 1>, gPadState<i, 1>); // with the guide button. It has no name
		HookQuietly(reinterpret_cast<void*>(GetProcAddress(dll, "XInputGetKeystroke")), &HookPadStroke<i>, gPadStroke<i>);
		if (state)
			FrontLog("the menu keeps the gamepad from the game (%ls)", kXInput[i]);
	};
	(one(std::integral_constant<size_t, N>{}), ...);
}

// DirectInput 8's devices, by their table of functions: the keyboard, the mouse and the joysticks share one, and the game's letters are wide or not
struct DirectInputGuid { uint32_t a; uint16_t b, c; uint8_t d[8]; };
constexpr DirectInputGuid kDirectInput[2] = { { 0xBF798030u, 0x483Au, 0x4DA2u, { 0xAA, 0x99, 0x5D, 0x64, 0xED, 0x36, 0x97, 0x00 } }, { 0xBF798031u, 0x483Au, 0x4DA2u, { 0xAA, 0x99, 0x5D, 0x64, 0xED, 0x36, 0x97, 0x00 } } };
constexpr DirectInputGuid kSystemKeyboard{ 0x6F1D2B61u, 0xD5A0u, 0x11CFu, { 0xBF, 0xC7, 0x44, 0x45, 0x53, 0x54, 0x00, 0x00 } };
using DeviceState = HRESULT(STDMETHODCALLTYPE*)(void*, DWORD, void*);
using DeviceData = HRESULT(STDMETHODCALLTYPE*)(void*, DWORD, void*, DWORD*, DWORD);
template <int Wide> DeviceState gDeviceState = nullptr;
template <int Wide> DeviceData gDeviceData = nullptr;
held::Device DeviceOf(void* device) noexcept
{
	DWORD caps[11]{ sizeof(caps) }; // DIDEVCAPS: its size, what it can do, its type
	const auto ask = reinterpret_cast<HRESULT(STDMETHODCALLTYPE*)(void*, DWORD*)>(Method(device, 3));
	return SUCCEEDED(ask(device, caps)) ? held::DeviceOf(caps[2]) : held::Device::Other;
}
template <int Wide>
HRESULT STDMETHODCALLTYPE HookDeviceState(void* self, DWORD bytes, void* data)
{
	const bool kept = Kept(_ReturnAddress());
	const HRESULT hr = gDeviceState<Wide>(self, bytes, data);
	if (SUCCEEDED(hr) && kept)
		held::RestState(DeviceOf(self), bytes, data);
	return hr;
}
template <int Wide>
HRESULT STDMETHODCALLTYPE HookDeviceData(void* self, DWORD each, void* data, DWORD* count, DWORD flags)
{
	const bool kept = Kept(_ReturnAddress());
	const HRESULT hr = gDeviceData<Wide>(self, each, data, count, flags);
	if (SUCCEEDED(hr) && kept && count && data)
		*count = held::KeepReleases(DeviceOf(self), each, data, *count);
	return hr;
}
bool gDirectInputHooked = false;
template <int Wide>
bool HookDirectInput(HRESULT(WINAPI* create)(HINSTANCE, DWORD, const void*, void**, void*)) noexcept
{
	void *input = nullptr, *device = nullptr;
	if (FAILED(create(GetModuleHandleW(nullptr), 0x0800u, &kDirectInput[Wide], &input, nullptr)) || !input)
		return false;
	const auto make = reinterpret_cast<HRESULT(STDMETHODCALLTYPE*)(void*, const void*, void**, void*)>(Method(input, 3));
	bool is = false;
	if (SUCCEEDED(make(input, &kSystemKeyboard, &device, nullptr)) && device)
	{
		is = HookQuietly(Method(device, 9), &HookDeviceState<Wide>, gDeviceState<Wide>);
		is = HookQuietly(Method(device, 10), &HookDeviceData<Wide>, gDeviceData<Wide>) && is;
		static_cast<IUnknown*>(device)->Release();
	}
	static_cast<IUnknown*>(input)->Release();
	return is;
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
		HookFunction(reinterpret_cast<void*>(&GetAsyncKeyState), &HookGetAsyncKeyState, gGetAsyncKeyState, "GetAsyncKeyState");
		HookFunction(reinterpret_cast<void*>(&GetKeyState), &HookGetKeyState, gGetKeyState, "GetKeyState");
		HookFunction(reinterpret_cast<void*>(&GetKeyboardState), &HookGetKeyboardState, gGetKeyboardState, "GetKeyboardState");
		HookFunction(reinterpret_cast<void*>(&GetRawInputBuffer), &HookGetRawInputBuffer, gGetRawInputBuffer, "GetRawInputBuffer");
	}
	if (open && !gOpen) // what the game has loaded since
	{
		gHost = GetModuleHandleW(L"dlssg_to_xefg_intel_is_better.dll");
		HookPads(std::make_index_sequence<std::size(kXInput)>{});
		const HMODULE directInput = gDirectInputHooked ? nullptr : GetModuleHandleW(L"dinput8.dll");
		if (const auto create = Export<HRESULT(WINAPI*)(HINSTANCE, DWORD, const void*, void**, void*)>(directInput, "DirectInput8Create"))
		{
			gDirectInputHooked = true;
			const bool letters = HookDirectInput<0>(create), wide = HookDirectInput<1>(create);
			FrontLog("the menu keeps DirectInput's keyboard and mouse from the game: %s", letters || wide ? "yes" : "no");
		}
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
