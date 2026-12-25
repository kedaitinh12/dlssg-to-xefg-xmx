// SPDX-License-Identifier: GPL-3.0-or-later
//
// Where the standalone front starts the host: on a thread in the game (64-bit), or from XeMFG-Host.exe (32-bit games).

#include "Host.h"

#include "../Log.h"

#include <string>

extern "C" __declspec(dllexport) DWORD WINAPI XeMFG_StandaloneHost(void* start)
{
	if (!start)
		return 1u;
	const auto copy = *static_cast<const xemfg_standalone::HostStart*>(start);
	SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
	const bool ok = xemfg_standalone::RunHost(copy, [](const char* level, const char* text) noexcept {
		try
		{
			Log::Write(level, std::string("standalone ") + text);
		}
		catch (...)
		{
		}
	});
	return ok ? 0u : 1u;
}
