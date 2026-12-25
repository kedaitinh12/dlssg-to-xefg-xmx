// SPDX-License-Identifier: GPL-3.0-or-later

#include "Mouse.h"

#include "../warp/WarpPolicy.h"

#include <cstdio>
#include <cwchar>
#include <iterator>
#include <string>

namespace xemfg_standalone
{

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
	const RAWINPUTDEVICE device{ 1, 2, RIDEV_INPUTSINK, window }; // a mouse, whoever has the keyboard's focus
	if (!window || !RegisterRawInputDevices(&device, 1, sizeof(device)))
	{
		ring.error = GetLastError();
		ring.state.store(MouseRing::kFailed, std::memory_order_release);
		if (window)
			DestroyWindow(window);
		return;
	}
	ring.state.store(MouseRing::kListening, std::memory_order_release);
	uint64_t count = 0u;
	while (MsgWaitForMultipleObjectsEx(quits, quit, INFINITE, QS_ALLINPUT, MWMO_INPUTAVAILABLE) == WAIT_OBJECT_0 + quits)
	{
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

void Mouse::Read(xemfg_warp::MouseTrack& track) noexcept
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
	read = 0u;
	lastClick = 0;
	failed = 0u;
}

} // namespace xemfg_standalone
