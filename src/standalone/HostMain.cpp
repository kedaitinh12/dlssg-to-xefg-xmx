// SPDX-License-Identifier: GPL-3.0-or-later
//
// XeMFG-Host.exe: the standalone host for 32-bit games. The front starts it with the handles it inherits:
//   XeMFG-Host.exe <block> <wake> <game> <ini> <the mod's dll>
// For the host in a 64-bit game it only listens to the mouse (Mouse.h):
//   XeMFG-Host.exe --mouse <ring> <game> <quit>
// Started by itself, it is the standalone from outside the game (outside/Outside.h), for the window with this handle or for the one that is
// in front when its key is pressed:
//   XeMFG-Host.exe [--window <handle>]

#include "Host.h"
#include "Mouse.h"
#include "outside/Outside.h"

#include <Windows.h>
#include <shellapi.h>

#include <cwchar>

int WINAPI wWinMain(HINSTANCE, HINSTANCE, PWSTR, int)
{
	using namespace xemfg_standalone;
	int count = 0;
	wchar_t** args = CommandLineToArgvW(GetCommandLineW(), &count);
	const auto handle = [&](int i) { return ULongToHandle(static_cast<unsigned long>(std::wcstoul(args[i], nullptr, 10))); };
	if (args && count == 5 && std::wcscmp(args[1], L"--mouse") == 0)
	{
		auto* ring = static_cast<MouseRing*>(MapViewOfFile(handle(2), FILE_MAP_ALL_ACCESS, 0, 0, sizeof(MouseRing)));
		if (!ring)
			return 3;
		const HANDLE quit[2] = { handle(3), handle(4) };
		ListenToMouse(*ring, quit, 2u);
		return 0;
	}
	if (args && (count == 1 || (count == 3 && std::wcscmp(args[1], L"--window") == 0)))
	{
		const int result = RunOutside(count == 3 ? static_cast<HWND>(handle(2)) : nullptr);
		ExitProcess(static_cast<UINT>(result)); // the dll's threads don't outlive this one
	}
	if (!args || count < 6)
		return 2;
	const HANDLE mapping = handle(1), wake = handle(2), game = handle(3);
	auto* block = static_cast<Block*>(MapViewOfFile(mapping, FILE_MAP_ALL_ACCESS, 0, 0, sizeof(Block)));
	if (!block || block->magic != kMagic || block->version != kVersion || block->bytes != sizeof(Block))
		return 3;

	const HMODULE mod = LoadLibraryW(args[5]);
	const auto run = mod ? reinterpret_cast<LPTHREAD_START_ROUTINE>(GetProcAddress(mod, "XeMFG_StandaloneHost")) : nullptr;
	if (!run)
	{
		block->reason.store(static_cast<uint32_t>(Reason::NoGenerator), std::memory_order_release);
		block->state.store(static_cast<uint32_t>(HostState::Failed), std::memory_order_release);
		return 4;
	}
	SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
	HostStart start{};
	start.bytes = sizeof(HostStart);
	start.block = block;
	start.wake = wake;
	start.game = game;
	start.ini = args[4];
	const DWORD result = run(&start);
	ExitProcess(result); // the dll's threads don't outlive the game
}
