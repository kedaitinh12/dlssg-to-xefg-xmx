#pragma once

#include "Windows.h"

#ifndef KF_FLAG_CREATE
#define KF_FLAG_CREATE 0x00008000u
#endif

#ifndef ERROR_ALREADY_EXISTS
#define ERROR_ALREADY_EXISTS 183L
#endif

using PWSTR = wchar_t*;
using REFKNOWNFOLDERID = const GUID&;

inline constexpr GUID FOLDERID_LocalAppData{};

inline HRESULT SHGetKnownFolderPath(REFKNOWNFOLDERID, DWORD, HANDLE, PWSTR* ppszPath)
{
	if (ppszPath)
		*ppszPath = nullptr;
	return E_FAIL;
}

inline int SHCreateDirectoryExW(HWND, LPCWSTR, const void*)
{
	return ERROR_ACCESS_DENIED;
}

inline void CoTaskMemFree(LPVOID) {}
