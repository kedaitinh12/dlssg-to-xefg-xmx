// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <Windows.h>
#include <cstdint>
namespace diagnostic_paths
{
inline uint64_t ProcessBirth() noexcept
{
	FILETIME created{}, exited{}, kernel{}, user{};
	return GetProcessTimes(GetCurrentProcess(), &created, &exited, &kernel, &user) ?
		(static_cast<uint64_t>(created.dwHighDateTime) << 32) | created.dwLowDateTime : 0u;
}
}
