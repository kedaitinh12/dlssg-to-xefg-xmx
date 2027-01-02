#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// The clocks that the mod's dll sees in the tests here

#include <windows.h>

#include <cstdint>
#include <cstring>

// ---- The mod's clock --------------------------------------------------------------------------------------------------------------------------

// Half a second without a frame is a pause in the game to the mod, and a software renderer can need that long for one. So it gets the game's time:
// 300 ms for each frame, which gets it over the two seconds that it waits here and there, and a little of what really passes, for whoever waits.
// Less yet from two seconds on: one of CI's machines stood still for 18 s while it made programs, and that was a pause after all.
class GameTime
{
public:
	// chrono: the clock of std::chrono as well
	static void For(HMODULE mod, bool chrono)
	{
		QueryPerformanceFrequency(&second);
		QueryPerformanceCounter(&began);
		time = began.QuadPart;
		start = time - static_cast<LONGLONG>(GetTickCount64()) * second.QuadPart / 1000;
		auto* image = reinterpret_cast<uint8_t*>(mod);
		const auto* headers = reinterpret_cast<const IMAGE_NT_HEADERS*>(image + reinterpret_cast<const IMAGE_DOS_HEADER*>(image)->e_lfanew);
		const auto& imports = headers->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_IMPORT];
		for (auto* from = reinterpret_cast<const IMAGE_IMPORT_DESCRIPTOR*>(image + imports.VirtualAddress); from->Name; ++from)
		{
			const auto* name = reinterpret_cast<const IMAGE_THUNK_DATA*>(image + from->OriginalFirstThunk);
			auto* place = reinterpret_cast<IMAGE_THUNK_DATA*>(image + from->FirstThunk);
			for (; from->OriginalFirstThunk && name->u1.AddressOfData; ++name, ++place)
			{
				if (IMAGE_SNAP_BY_ORDINAL(name->u1.Ordinal)) continue;
				const char* is = reinterpret_cast<const IMAGE_IMPORT_BY_NAME*>(image + name->u1.AddressOfData)->Name;
				const auto ours = std::strcmp(is, "GetTickCount64") == 0 ? reinterpret_cast<ULONGLONG>(&Ticks) :
					chrono && std::strcmp(is, "QueryPerformanceCounter") == 0 ? reinterpret_cast<ULONGLONG>(&Counter) : 0u;
				if (!ours) continue;
				DWORD before = 0u;
				VirtualProtect(place, sizeof(*place), PAGE_READWRITE, &before);
				place->u1.Function = ours;
				VirtualProtect(place, sizeof(*place), before, &before);
				++places;
			}
		}
	}
	static void Frame()
	{
		AcquireSRWLockExclusive(&lock);
		time = Now() + second.QuadPart * 3 / 10;
		QueryPerformanceCounter(&began);
		ReleaseSRWLockExclusive(&lock);
	}
	static inline int places = 0;

private:
	static LONGLONG Now()
	{
		LARGE_INTEGER real;
		QueryPerformanceCounter(&real);
		const LONGLONG passed = real.QuadPart - began.QuadPart, two = second.QuadPart * 2;
		return time + (passed < two ? passed / 16 : two / 16 + (passed - two) / 256);
	}
	static BOOL WINAPI Counter(LARGE_INTEGER* to)
	{
		AcquireSRWLockShared(&lock);
		to->QuadPart = Now();
		ReleaseSRWLockShared(&lock);
		return TRUE;
	}
	static ULONGLONG WINAPI Ticks()
	{
		LARGE_INTEGER now;
		Counter(&now);
		return static_cast<ULONGLONG>((now.QuadPart - start) / (second.QuadPart / 1000));
	}
	static inline SRWLOCK lock = SRWLOCK_INIT;
	static inline LARGE_INTEGER second{}, began{};
	static inline LONGLONG time = 0, start = 0;
};
