#pragma once

// Zero-overhead kill-switch sentinel file check (inspired by DLSSGOptimizer):
// Placing an empty "dlssg_to_xefg.disabled" file beside the mod DLL disables all ASI/OptiScaler/NGX hooks
// on startup so testers can isolate issues without deleting or renaming binaries.

#include <Windows.h>
#include <filesystem>

namespace DisableSentinel
{
	inline constexpr const wchar_t* kSentinelFileName = L"dlssg_to_xefg.disabled";

	inline bool IsDisabled() noexcept
	{
		static const bool disabled = []() noexcept -> bool
		{
			HMODULE selfModule = nullptr;
			if (!GetModuleHandleExW(
				GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
				reinterpret_cast<LPCWSTR>(&IsDisabled),
				&selfModule) || !selfModule)
			{
				return false;
			}

			wchar_t buf[MAX_PATH * 4]{};
			const DWORD len = GetModuleFileNameW(selfModule, buf, static_cast<DWORD>(std::size(buf)));
			if (len == 0 || len >= std::size(buf))
				return false;

			try
			{
				const std::filesystem::path sentinel = std::filesystem::path(buf).parent_path() / kSentinelFileName;
				std::error_code ec;
				return std::filesystem::exists(sentinel, ec);
			}
			catch (...)
			{
				return false;
			}
		}();
		return disabled;
	}
} // namespace DisableSentinel
