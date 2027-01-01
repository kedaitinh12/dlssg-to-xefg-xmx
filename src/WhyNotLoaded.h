#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Why Windows didn't load a dll or start a program, in words for the log. A number alone doesn't tell a player that a virus scanner has taken the file
// away, which is the most frequent cause with a mod that nobody has signed. The numbers are Windows' own (winerror.h). Without it, so that CI tests it.

namespace WhyNotLoaded
{
	inline constexpr const char* Text(unsigned long error) noexcept
	{
		switch (error)
		{
		case 225ul: // ERROR_VIRUS_INFECTED
		case 226ul: // ERROR_VIRUS_DELETED
			return "Windows Security or another virus scanner takes it for harmful, and has blocked or removed it";
		case 1260ul: // ERROR_ACCESS_DISABLED_BY_POLICY
		case 4551ul: // ERROR_SYSTEM_INTEGRITY_POLICY_VIOLATION
			return "a rule on this PC, such as Smart App Control, doesn't let it run";
		case 5ul:  // ERROR_ACCESS_DENIED
		case 32ul: // ERROR_SHARING_VIOLATION
			return "it can't be opened. A virus scanner may hold it, or another program";
		case 2ul: // ERROR_FILE_NOT_FOUND
		case 3ul: // ERROR_PATH_NOT_FOUND
			return "it isn't there. If it was in the package, a virus scanner may have removed it";
		case 126ul: // ERROR_MOD_NOT_FOUND
			return "it, or a dll that it needs, isn't there. If it was in the package, a virus scanner may have removed it";
		case 127ul: // ERROR_PROC_NOT_FOUND
			return "a dll that it needs is of another version";
		case 193ul: // ERROR_BAD_EXE_FORMAT
			return "it is damaged, or not made for this kind of program (32 or 64 bit)";
		case 1114ul: // ERROR_DLL_INIT_FAILED
			return "it didn't start";
		case 8ul:    // ERROR_NOT_ENOUGH_MEMORY
		case 14ul:   // ERROR_OUTOFMEMORY
		case 1455ul: // ERROR_COMMITMENT_LIMIT
			return "Windows has no memory left for it, RAM and page file together";
		default:
			return "Windows only gives the number";
		}
	}
} // namespace WhyNotLoaded
