// SPDX-License-Identifier: GPL-3.0-or-later

#include "Mouse.h"

#include "../warp/WarpPolicy.h"

#include <cstdio>
#include <cwchar>
#include <iterator>
#include <string>

namespace xemfg_standalone
{
namespace
{

// The gamepads as Windows' XInput has them. Asking for one that isn't there takes long, so that is done now and then
class Pads
{
public:
	Pads() noexcept
	{
		if ((dll = LoadLibraryExW(L"xinput1_4.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32)) != nullptr)
			get = reinterpret_cast<DWORD(WINAPI*)(DWORD, State*)>(reinterpret_cast<void*>(GetProcAddress(dll, "XInputGetState")));
		timer = get ? CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS) : nullptr;
		Next();
	}
	~Pads()
	{
		if (timer)
			CloseHandle(timer);
		if (dll)
			FreeLibrary(dll);
	}
	HANDLE Timer() const noexcept { return timer; }

	// When the timer is through
	void Read(MouseRing& ring) noexcept
	{
		const ULONGLONG ms = GetTickCount64();
		const bool all = there == 0u || ms - looked >= 3000u;
		if (all)
			looked = ms;
		float x = 0.0f, y = 0.0f;
		for (DWORD i = 0u; i < 4u; ++i)
		{
			if (!all && !(there >> i & 1u))
				continue;
			State s{};
			const bool is = get(i, &s) == ERROR_SUCCESS;
			there = is ? there | 1u << i : there & ~(1u << i);
			const float px = static_cast<float>(s.rightX) / 32767.0f, py = -static_cast<float>(s.rightY) / 32767.0f;
			if (is && px * px + py * py > x * x + y * y)
				x = px, y = py;
		}
		const bool now = x * x + y * y > 0.01f;
		if (now || pushed)
		{
			LARGE_INTEGER at{};
			QueryPerformanceCounter(&at);
			ring.sticks[count % MouseRing::kSticks] = { at.QuadPart, x, y };
			ring.stickCount.store(++count, std::memory_order_release);
		}
		pushed = now;
		Next();
	}

private:
	struct State // XINPUT_STATE
	{
		DWORD packet;
		WORD buttons;
		BYTE leftTrigger, rightTrigger;
		SHORT leftX, leftY, rightX, rightY;
	};
	static_assert(sizeof(State) == 16u);
	void Next() noexcept
	{
		LARGE_INTEGER due{};
		due.QuadPart = there != 0u ? -40'000 : -20'000'000; // 4 ms, or 2 s until one is there
		if (timer)
			SetWaitableTimer(timer, &due, 0, nullptr, nullptr, FALSE);
	}
	HMODULE dll = nullptr;
	DWORD(WINAPI* get)(DWORD, State*) = nullptr;
	HANDLE timer = nullptr;
	ULONGLONG looked = 0u;
	uint64_t count = 0u;
	DWORD there = 0u;
	bool pushed = false;
};
} // namespace

void ListenToMouse(MouseRing& ring, const HANDLE* quit, uint32_t quits) noexcept
{
	SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL);
	const HINSTANCE module = GetModuleHandleW(nullptr);
	WNDCLASSW c{};
	c.lpfnWndProc = DefWindowProcW;
	c.hInstance = module;
	c.lpszClassName = L"XeMFG mouse";
	RegisterClassW(&c);
	const HWND window = CreateWindowExW(0, c.lpszClassName, nullptr, 0, 0, 0, 0, 0, HWND_MESSAGE, nullptr, module, nullptr);
	// Since 2023 Windows 11 hands a mouse to a program in the background in sums, about 125 times a second, and this one always is in the background:
	// with a mouse of 1000 reports a second a frame would be turned to where the hand was up to 8 ms ago. The bit 0x8000 asks for every report.
	// Microsoft doesn't document it. A Windows that doesn't know it refuses, and is asked as before
	constexpr DWORD kEveryReport = 0x8000u;
	RAWINPUTDEVICE device{ 1, 2, RIDEV_INPUTSINK | kEveryReport, window }; // a mouse, whoever has the keyboard's focus
	bool listens = window && RegisterRawInputDevices(&device, 1, sizeof(device));
	if (window && !listens)
	{
		ring.error = GetLastError(); // InSums()
		device.dwFlags = RIDEV_INPUTSINK;
		listens = RegisterRawInputDevices(&device, 1, sizeof(device)) != FALSE;
	}
	if (!listens)
	{
		ring.error = GetLastError();
		ring.state.store(MouseRing::kFailed, std::memory_order_release);
		if (window)
			DestroyWindow(window);
		return;
	}
	ring.state.store(MouseRing::kListening, std::memory_order_release);
	uint64_t count = 0u;
	Pads pads;
	HANDLE handles[4]{}; // quit, and the timer
	quits = quits < 3u ? quits : 3u;
	for (uint32_t i = 0u; i < quits; ++i)
		handles[i] = quit[i];
	handles[quits] = pads.Timer();
	const DWORD waits = quits + (pads.Timer() ? 1u : 0u);
	for (;;)
	{
		const DWORD what = MsgWaitForMultipleObjectsEx(waits, handles, INFINITE, QS_ALLINPUT, MWMO_INPUTAVAILABLE);
		if (what < WAIT_OBJECT_0 + quits || what > WAIT_OBJECT_0 + waits)
			break;
		if (what == WAIT_OBJECT_0 + quits && waits != quits)
		{
			pads.Read(ring);
			continue;
		}
		MSG m{};
		while (PeekMessageW(&m, nullptr, 0, 0, PM_REMOVE))
		{
			RAWINPUT raw{};
			UINT bytes = sizeof(raw);
			if (m.message == WM_INPUT &&
				GetRawInputData(reinterpret_cast<HRAWINPUT>(m.lParam), RID_INPUT, &raw, &bytes, sizeof(RAWINPUTHEADER)) != static_cast<UINT>(-1) &&
				raw.header.dwType == RIM_TYPEMOUSE)
			{
				LARGE_INTEGER now{};
				QueryPerformanceCounter(&now);
				if ((raw.data.mouse.usFlags & MOUSE_MOVE_ABSOLUTE) == 0 && (raw.data.mouse.lLastX != 0 || raw.data.mouse.lLastY != 0))
				{
					ring.events[count % MouseRing::kEvents] = { now.QuadPart, raw.data.mouse.lLastX, raw.data.mouse.lLastY };
					ring.count.store(++count, std::memory_order_release);
				}
				if (raw.data.mouse.usButtonFlags & (RI_MOUSE_LEFT_BUTTON_DOWN | RI_MOUSE_RIGHT_BUTTON_DOWN | RI_MOUSE_MIDDLE_BUTTON_DOWN))
					ring.click.store(now.QuadPart, std::memory_order_release);
			}
			DispatchMessageW(&m);
		}
	}
	const RAWINPUTDEVICE none{ 1, 2, RIDEV_REMOVE, nullptr };
	RegisterRawInputDevices(&none, 1, sizeof(none));
	DestroyWindow(window);
}

bool Mouse::Start(const wchar_t* ini, bool own) noexcept
{
	if (ring || failed)
		return ring != nullptr;
	SECURITY_ATTRIBUTES inherit{ sizeof(inherit), nullptr, TRUE };
	mapping = CreateFileMappingW(INVALID_HANDLE_VALUE, &inherit, PAGE_READWRITE, 0, sizeof(MouseRing), nullptr);
	quit = CreateEventW(&inherit, TRUE, FALSE, nullptr);
	ring = mapping ? static_cast<MouseRing*>(MapViewOfFile(mapping, FILE_MAP_ALL_ACCESS, 0, 0, sizeof(MouseRing))) : nullptr;
	bool ok = ring && quit;
	if (ok && own)
	{
		try
		{
			thread = std::thread([this] { ListenToMouse(*ring, &quit, 1u); });
		}
		catch (...)
		{
			ok = false;
		}
	}
	else if (ok)
	{
		// As Front::StartHost does it: nothing of the game's is inherited but these three
		std::wstring exe = ini ? ini : L"";
		exe.resize(exe.find_last_of(L"\\/") == std::wstring::npos ? 0u : exe.find_last_of(L"\\/") + 1u);
		const std::wstring folder = exe;
		exe += L"XeMFG-Host.exe";
		HANDLE game = nullptr;
		DuplicateHandle(GetCurrentProcess(), GetCurrentProcess(), GetCurrentProcess(), &game, SYNCHRONIZE, TRUE, 0);
		wchar_t line[1024]{};
		std::swprintf(line, std::size(line), L"\"%ls\" --mouse %lu %lu %lu", exe.c_str(), static_cast<unsigned long>(HandleToULong(mapping)),
			static_cast<unsigned long>(HandleToULong(game)), static_cast<unsigned long>(HandleToULong(quit)));
		HANDLE pass[3] = { mapping, game, quit };
		SIZE_T bytes = 0;
		InitializeProcThreadAttributeList(nullptr, 1, 0, &bytes);
		std::string storage(bytes, '\0');
		STARTUPINFOEXW si{};
		si.StartupInfo.cb = sizeof(si);
		si.StartupInfo.dwFlags = STARTF_FORCEOFFFEEDBACK; // no busy cursor over the game
		si.lpAttributeList = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(storage.data());
		PROCESS_INFORMATION pi{};
		ok = game && InitializeProcThreadAttributeList(si.lpAttributeList, 1, 0, &bytes);
		if (ok)
		{
			ok = UpdateProcThreadAttribute(si.lpAttributeList, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, pass, sizeof(pass), nullptr, nullptr) &&
				CreateProcessW(exe.c_str(), line, nullptr, nullptr, TRUE, EXTENDED_STARTUPINFO_PRESENT | CREATE_NO_WINDOW | HIGH_PRIORITY_CLASS, nullptr,
					folder.empty() ? nullptr : folder.c_str(), &si.StartupInfo, &pi);
			failed = ok ? 0u : GetLastError();
			DeleteProcThreadAttributeList(si.lpAttributeList);
		}
		if (game)
			CloseHandle(game);
		if (pi.hThread)
			CloseHandle(pi.hThread);
		process = pi.hProcess;
	}
	if (ok)
		return true;
	const uint32_t error = failed ? failed : GetLastError();
	Stop();
	failed = error ? error : 1u;
	return false;
}

void Mouse::Read(xemfg_warp::MouseTrack& track, xemfg_warp::StickTrack& stick) noexcept
{
	if (!ring)
		return;
	const uint64_t count = ring->count.load(std::memory_order_acquire);
	if (count - read > MouseRing::kEvents / 2u) // the older ones may be written over by now. Only while nobody looked at them
		read = count - MouseRing::kEvents / 2u;
	for (; read != count; ++read)
	{
		const MouseRing::Event e = ring->events[read % MouseRing::kEvents];
		track.Add(e.at, e.x, e.y);
	}
	const uint64_t sticks = ring->stickCount.load(std::memory_order_acquire);
	if (sticks - readSticks > MouseRing::kSticks / 2u)
		readSticks = sticks - MouseRing::kSticks / 2u;
	for (; readSticks != sticks; ++readSticks)
	{
		const MouseRing::Stick s = ring->sticks[readSticks % MouseRing::kSticks];
		stick.Add(s.at, s.x, s.y);
	}
}

int64_t Mouse::Clicked() noexcept
{
	const int64_t at = ring ? ring->click.load(std::memory_order_acquire) : 0;
	return at != lastClick ? lastClick = at : 0;
}

void Mouse::Stop() noexcept
{
	if (quit)
		SetEvent(quit);
	if (thread.joinable())
		thread.join();
	for (HANDLE* h : { &process, &quit })
	{
		if (*h)
			CloseHandle(*h);
		*h = nullptr;
	}
	if (ring)
		UnmapViewOfFile(ring);
	ring = nullptr;
	if (mapping)
		CloseHandle(mapping);
	mapping = nullptr;
	read = readSticks = 0u;
	lastClick = 0;
	failed = 0u;
}

} // namespace xemfg_standalone
