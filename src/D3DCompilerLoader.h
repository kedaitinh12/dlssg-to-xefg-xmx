#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Loads d3dcompiler_47.dll from System32 first so older game-local copies (which reject cs_5_1
// with X3506) cannot shadow the OS compiler, falling back to the standard DLL search path only
// if System32 lookup fails. Logs the resolved path once per process.

#include "Log.h"

#include <Windows.h>
#include <d3dcompiler.h>

#include <filesystem>
#include <string>
#include <string_view>

using D3DCompileFn = HRESULT(WINAPI*)(LPCVOID, SIZE_T, LPCSTR, const D3D_SHADER_MACRO*, ID3DInclude*,
	LPCSTR, LPCSTR, UINT, UINT, ID3DBlob**, ID3DBlob**);

inline std::string EscapeD3DCompilerPathJson(std::string_view text)
{
	std::string out;
	out.reserve(text.size() + 16u);
	for (unsigned char c : text)
	{
		if (c == '\\')
			out += "\\\\";
		else if (c == '"')
			out += "\\\"";
		else if (c >= 0x20u && c != 0x7Fu)
			out.push_back(static_cast<char>(c));
	}
	return out;
}

inline D3DCompileFn LoadSystemD3DCompile() noexcept
{
	static const D3DCompileFn fn = []() noexcept -> D3DCompileFn {
		// Full System32 path, not a bare name: if the game already loaded its own (older) copy, a bare
		// name - even with LOAD_LIBRARY_SEARCH_SYSTEM32 - can resolve to that already-loaded module.
		HMODULE mod = nullptr;
		bool fromSystem32 = false;
		{
			wchar_t sysDir[MAX_PATH]{};
			const UINT n = GetSystemDirectoryW(sysDir, MAX_PATH);
			if (n > 0 && n < MAX_PATH - 24)
			{
				std::wstring full(sysDir, n);
				full += L"\\d3dcompiler_47.dll";
				mod = LoadLibraryW(full.c_str());
				fromSystem32 = (mod != nullptr);
			}
		}
		if (!mod)
			mod = LoadLibraryW(L"d3dcompiler_47.dll");

		if (!mod)
		{
			try
			{
				Log::Info("d3dcompiler {{\"path\":\"\",\"system32\":false}}");
			}
			catch (...)
			{
			}
			return nullptr;
		}

		try
		{
			wchar_t pathBuf[MAX_PATH]{};
			const DWORD len = GetModuleFileNameW(mod, pathBuf, MAX_PATH);
			const std::string utf8Path = (len > 0 && len < MAX_PATH)
				? Log::PathToUtf8(std::filesystem::path(pathBuf))
				: std::string();
			Log::Info("d3dcompiler {{\"path\":\"{}\",\"system32\":{}}}",
				EscapeD3DCompilerPathJson(utf8Path),
				fromSystem32 ? "true" : "false");
		}
		catch (...)
		{
		}

		return reinterpret_cast<D3DCompileFn>(GetProcAddress(mod, "D3DCompile"));
	}();
	return fn;
}
