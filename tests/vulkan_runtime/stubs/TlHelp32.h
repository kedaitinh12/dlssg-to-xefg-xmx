#pragma once
#include "Windows.h"

// Toolhelp module walk, as used by src/host/XeFgHost.cpp (declarations only, for the syntax check).
#define TH32CS_SNAPMODULE 0x00000008
#define TH32CS_SNAPMODULE32 0x00000010

struct MODULEENTRY32W
{
	DWORD dwSize;
	DWORD th32ModuleID;
	DWORD th32ProcessID;
	DWORD GlblcntUsage;
	DWORD ProccntUsage;
	BYTE* modBaseAddr;
	DWORD modBaseSize;
	HMODULE hModule;
	wchar_t szModule[256];
	wchar_t szExePath[MAX_PATH];
};

extern "C++" HANDLE CreateToolhelp32Snapshot(DWORD flags, DWORD processId);
extern "C++" BOOL Module32FirstW(HANDLE snapshot, MODULEENTRY32W* entry);
extern "C++" BOOL Module32NextW(HANDLE snapshot, MODULEENTRY32W* entry);
