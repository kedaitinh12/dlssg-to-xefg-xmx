#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
// The root signatures and pipelines of the mod's own kernels: a second time after 20 ms where the driver refuses one, for what only
// fails once, and what that may be due to for the log. After Valarck82/Delta-FG (xefg/src/NetworkPort.cpp, Build 78, GPL-3.0), see
// NOTICE.md.

#include "../DriverOptimize.h"

#include <Windows.h>
#include <d3d12.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

namespace xefg_kernel_create
{
	constexpr DWORD WaitMs = 20;
	// ID3D12Device's vtable
	constexpr size_t PipelineSlot = 11;
	constexpr size_t RootSignatureSlot = 16;

	// The two methods, as they are without the mod's own hooks
	struct Methods
	{
		const void* pipeline;
		const void* rootSignature;
	};

	// The module that a function is in, and the ones that it goes on to if it's detoured, each once
	inline std::string ModulesOf(const void* function)
	{
		std::string names, last;
		for (int i = 0; function && i < 5; ++i)
		{
			HMODULE module = nullptr;
			wchar_t path[1024]{};
			std::string name = "unknown"; // in no module: another mod's trampoline
			if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
				static_cast<LPCWSTR>(function), &module) && GetModuleFileNameW(module, path, 1023))
			{
				const wchar_t* const slash = wcsrchr(path, L'\\');
				name.clear();
				for (const wchar_t* c = slash ? slash + 1 : path; *c; ++c)
					name += *c > 31 && *c < 127 && *c != L'"' && *c != L'\\' ? static_cast<char>(*c) : '?';
			}
			if (name != last)
				names += (names.empty() ? "" : " -> ") + name;
			last = name;
			// jmp to an offset, or to an address that is at one
			const auto* const code = static_cast<const uint8_t*>(function);
			int32_t offset = 0;
			if (code[0] == 0xE9)
			{
				std::memcpy(&offset, code + 1, 4);
				function = code + 5 + offset;
			}
			else if (code[0] == 0xFF && code[1] == 0x25)
			{
				std::memcpy(&offset, code + 2, 4);
				std::memcpy(&function, code + 6 + offset, sizeof(function));
			}
			else
				break;
		}
		return names.empty() ? "none" : names;
	}

	// create() makes the kernel's root signature or pipeline, log takes the fields of a line of JSON
	template <class Create, class Log>
	HRESULT Twice(ID3D12Device* device, const Methods& methods, const char* kernel, bool pipeline, const Create& create, const Log& log) noexcept
	{
		const char* const stage = pipeline ? "pipeline" : "root_signature";
		for (int attempt = 0;; ++attempt)
		{
			LARGE_INTEGER from{}, to{}, frequency{};
			QueryPerformanceCounter(&from);
			const HRESULT result = create();
			QueryPerformanceCounter(&to);
			QueryPerformanceFrequency(&frequency);
			if (SUCCEEDED(result) && pipeline)
				xefg_pipelines_created.fetch_add(1u, std::memory_order_relaxed);
			const HRESULT removed = SUCCEEDED(result) ? S_OK : device->GetDeviceRemovedReason();
			const bool again = FAILED(result) && attempt == 0 && SUCCEEDED(removed);
			try
			{
				char text[320];
				// What failed, and not whose fault it is: the runtime's, of something that is hooked in or the driver's
				if (FAILED(result))
				{
					std::snprintf(text, sizeof(text), R"("kernel":"%.64s","stage":"%s","state":"%s","hr":"0x%08X","ms":%.2f,"device":"0x%08X","call_of":")", kernel, stage,
						again ? "trying_again" : "failed", static_cast<unsigned>(result),
						1000.0 * static_cast<double>(to.QuadPart - from.QuadPart) / static_cast<double>(frequency.QuadPart), static_cast<unsigned>(removed));
					log(std::string(text) + ModulesOf(pipeline ? methods.pipeline : methods.rootSignature) + "\"");
				}
				else if (attempt)
				{
					std::snprintf(text, sizeof(text), R"("kernel":"%.64s","stage":"%s","state":"created_the_second_time")", kernel, stage);
					log(std::string(text));
				}
			}
			catch (...)
			{
			}
			if (!again)
				return result;
			Sleep(WaitMs);
		}
	}
} // namespace xefg_kernel_create
