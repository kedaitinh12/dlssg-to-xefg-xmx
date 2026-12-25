#pragma once
// DirectStorage-safe atomic file replacement (MFG-Unlocker #197):
// Games using DirectStorage (e.g. GTA V Enhanced) briefly open files in the game directory
// unbuffered with read-only sharing, causing transient ERROR_ACCESS_DENIED / SHARING_VIOLATION
// on MoveFileExW. Retry for up to budgetMs before treating the replace as failed.
#include <Windows.h>

namespace FileReplace
{
	inline bool IsTransientError(DWORD error) noexcept
	{
		return error == ERROR_ACCESS_DENIED ||
			error == ERROR_SHARING_VIOLATION ||
			error == ERROR_LOCK_VIOLATION;
	}

	inline bool MoveRetrying(const wchar_t* from, const wchar_t* to, DWORD flags = MOVEFILE_REPLACE_EXISTING, DWORD budgetMs = 250) noexcept
	{
		if (!from || !to)
			return false;
		const ULONGLONG start = GetTickCount64();
		for (;;)
		{
			if (MoveFileExW(from, to, flags))
				return true;
			const DWORD err = GetLastError();
			if (!IsTransientError(err) || (GetTickCount64() - start) >= budgetMs)
			{
				SetLastError(err);
				return false;
			}
			Sleep(5);
		}
	}
} // namespace FileReplace
