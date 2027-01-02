#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// MinHook with a line in the log, and Windows' own copy of a dll: a game may have another one of the same name beside it.

#include "Front.h"

#include "../../../third_party/minhook/include/MinHook.h"

#include <string>

namespace xemfg_standalone
{

template <class Fn>
bool HookFunction(void* function, Fn hook, Fn& original, const char* name) noexcept
{
	const MH_STATUS s = function ? MH_CreateHook(function, reinterpret_cast<void*>(hook), reinterpret_cast<void**>(&original)) : MH_ERROR_FUNCTION_NOT_FOUND;
	if (s != MH_OK || MH_EnableHook(function) != MH_OK)
	{
		FrontLog("%s couldn't be hooked: %s", name, MH_StatusToString(s));
		return false;
	}
	return true;
}

inline void* Method(void* object, size_t index) noexcept { return object ? (*static_cast<void***>(object))[index] : nullptr; }

template <class Fn>
bool HookMethod(void* object, size_t index, Fn hook, Fn& original, const char* name) noexcept
{
	return HookFunction(Method(object, index), hook, original, name);
}

// Hooked where a function is first seen, by its address. Devices of two kinds may have functions of their own, so there can be two
template <class Fn>
struct Twice
{
	void* at[2]{};
	Fn original[2]{};
};

template <class Fn>
bool Learn(Twice<Fn>& known, void* object, size_t index, Fn first, Fn second, const char* name) noexcept
{
	void* const function = Method(object, index);
	for (int i = 0; function && i < 2; ++i)
	{
		if (known.at[i] == function)
			return true;
		if (known.at[i])
			continue;
		known.at[i] = function;
		return HookFunction(function, i ? second : first, known.original[i], name);
	}
	return false;
}

inline HMODULE SystemDll(const wchar_t* name) noexcept
{
	wchar_t folder[MAX_PATH]{};
	const UINT n = GetSystemDirectoryW(folder, MAX_PATH);
	return n != 0u && n < MAX_PATH ? LoadLibraryW((std::wstring(folder, n) + L"\\" + name).c_str()) : nullptr;
}

template <class Fn>
Fn Export(HMODULE dll, const char* name) noexcept
{
	return dll ? reinterpret_cast<Fn>(GetProcAddress(dll, name)) : nullptr;
}

// A window nobody sees, to make a device with that only shows where an API's functions are
class ProbeWindow
{
public:
	ProbeWindow() noexcept
	{
		WNDCLASSW wc{};
		wc.style = CS_OWNDC;
		wc.lpfnWndProc = DefWindowProcW;
		wc.hInstance = GetModuleHandleW(nullptr);
		wc.lpszClassName = L"XeMFGStandaloneProbe";
		RegisterClassW(&wc);
		window = CreateWindowExW(0, wc.lpszClassName, L"", WS_OVERLAPPED, 0, 0, 64, 64, nullptr, nullptr, wc.hInstance, nullptr);
	}
	~ProbeWindow()
	{
		if (window)
			DestroyWindow(window);
		UnregisterClassW(L"XeMFGStandaloneProbe", GetModuleHandleW(nullptr));
	}
	ProbeWindow(const ProbeWindow&) = delete;
	ProbeWindow& operator=(const ProbeWindow&) = delete;
	operator HWND() const noexcept { return window; }

private:
	HWND window = nullptr;
};

// One API can call another one inside a present, and a call of the front's own isn't the game's
class Inside
{
public:
	Inside() noexcept : outer(!Flag()) { Flag() = true; }
	~Inside()
	{
		if (!outer)
			return;
		Flag() = false;
		Front::CallIsOver();
	}
	Inside(const Inside&) = delete;
	Inside& operator=(const Inside&) = delete;
	static bool Now() noexcept { return Flag(); }

private:
	static bool& Flag() noexcept
	{
		thread_local bool inside = false;
		return inside;
	}
	bool outer;
};

} // namespace xemfg_standalone
