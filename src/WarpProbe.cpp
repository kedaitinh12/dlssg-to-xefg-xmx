#include "WarpProbe.h"
#include "WarpProbePolicy.h"
#include "Log.h"

#include <Windows.h>
#include <MinHook.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string_view>

namespace warp_probe
{
namespace
{

using GetRawInputDataFn = UINT(WINAPI*)(HRAWINPUT, UINT, LPVOID, PUINT, UINT);
using GetRawInputBufferFn = UINT(WINAPI*)(PRAWINPUT, PUINT, UINT);

std::atomic<GetRawInputDataFn> gOrigGetRawInputData{ nullptr };
std::atomic<GetRawInputBufferFn> gOrigGetRawInputBuffer{ nullptr };

std::atomic<int64_t> gMouseDx{ 0 };
std::atomic<int64_t> gMouseDy{ 0 };

std::mutex gSessionMutex;
WarpProbeSession gSession{};

inline void AccumulateRawMouse(const RAWINPUT* raw, std::size_t byteSize) noexcept
{
	if (!raw || byteSize < offsetof(RAWINPUT, data.mouse) + sizeof(RAWMOUSE))
		return;
	if (raw->header.dwType != RIM_TYPEMOUSE)
		return;
	// Only accumulate relative mouse movement (ignore absolute tablet/touch/RDP coords).
	if ((raw->data.mouse.usFlags & MOUSE_MOVE_ABSOLUTE) != 0)
		return;

	const int64_t dx = static_cast<int64_t>(raw->data.mouse.lLastX);
	const int64_t dy = static_cast<int64_t>(raw->data.mouse.lLastY);
	if (dx != 0)
		gMouseDx.fetch_add(dx, std::memory_order_relaxed);
	if (dy != 0)
		gMouseDy.fetch_add(dy, std::memory_order_relaxed);
}

UINT WINAPI Detour_GetRawInputData(
	HRAWINPUT hRawInput, UINT uiCommand, LPVOID pData, PUINT pcbSize, UINT cbSizeHeader)
{
	const auto orig = gOrigGetRawInputData.load(std::memory_order_acquire);
	if (!orig)
		return static_cast<UINT>(-1);

	const UINT ret = orig(hRawInput, uiCommand, pData, pcbSize, cbSizeHeader);
	if (ret != static_cast<UINT>(-1) && ret >= sizeof(RAWINPUTHEADER) && uiCommand == RID_INPUT && pData != nullptr)
	{
		AccumulateRawMouse(static_cast<const RAWINPUT*>(pData), static_cast<std::size_t>(ret));
	}
	return ret;
}

UINT WINAPI Detour_GetRawInputBuffer(PRAWINPUT pData, PUINT pcbSize, UINT cbSizeHeader)
{
	const auto orig = gOrigGetRawInputBuffer.load(std::memory_order_acquire);
	if (!orig)
		return static_cast<UINT>(-1);

	// Capture caller's buffer capacity before the call for safe pointer bounds checking.
	const UINT capBytes = (pcbSize != nullptr) ? *pcbSize : 0u;
	const UINT count = orig(pData, pcbSize, cbSizeHeader);
	if (count != static_cast<UINT>(-1) && count > 0u && pData != nullptr)
	{
		const auto* base = reinterpret_cast<const uint8_t*>(pData);
		PRAWINPUT cur = pData;
		for (UINT i = 0; i < count; ++i)
		{
			const auto offset = static_cast<std::size_t>(reinterpret_cast<const uint8_t*>(cur) - base);
			if (capBytes != 0u && offset + sizeof(RAWINPUTHEADER) > static_cast<std::size_t>(capBytes))
				break;
			const DWORD dwSize = cur->header.dwSize;
			if (dwSize < sizeof(RAWINPUTHEADER))
				break;
			if (capBytes != 0u && offset + static_cast<std::size_t>(dwSize) > static_cast<std::size_t>(capBytes))
				break;

			AccumulateRawMouse(cur, static_cast<std::size_t>(dwSize));
			// NEXTRAWINPUTBLOCK without its QWORD typedef (not declared under this project's Windows.h
			// settings): the next block starts at the 8-byte aligned end of this one
			const auto next = (reinterpret_cast<uintptr_t>(cur) + dwSize + 7u) & ~static_cast<uintptr_t>(7u);
			cur = reinterpret_cast<PRAWINPUT>(next);
		}
	}
	return count;
}

bool QueryEnvEnabled() noexcept
{
	char buf[32]{};
	const DWORD len = GetEnvironmentVariableA("XEFG_WARP_PROBE", buf, static_cast<DWORD>(sizeof(buf)));
	if (len == 0 || len >= sizeof(buf))
		return false;
	return ParseBoolEnv(std::string_view(buf, len));
}

void InstallHooksOnce() noexcept
{
	static std::once_flag sOnce;
	std::call_once(sOnce, []() noexcept {
		bool hookedData = false;
		bool hookedBuffer = false;

		const MH_STATUS mhInit = MH_Initialize();
		if (mhInit == MH_OK || mhInit == MH_ERROR_ALREADY_INITIALIZED)
		{
			if (HMODULE user32 = GetModuleHandleW(L"user32.dll"))
			{
				if (void* targetData = reinterpret_cast<void*>(GetProcAddress(user32, "GetRawInputData")))
				{
					void* origData = nullptr;
					if (MH_CreateHook(targetData, reinterpret_cast<void*>(&Detour_GetRawInputData), &origData) == MH_OK &&
						origData != nullptr)
					{
						gOrigGetRawInputData.store(reinterpret_cast<GetRawInputDataFn>(origData), std::memory_order_release);
						if (MH_EnableHook(targetData) == MH_OK)
							hookedData = true;
						else
							(void)MH_RemoveHook(targetData);
					}
				}

				if (void* targetBuffer = reinterpret_cast<void*>(GetProcAddress(user32, "GetRawInputBuffer")))
				{
					void* origBuffer = nullptr;
					if (MH_CreateHook(targetBuffer, reinterpret_cast<void*>(&Detour_GetRawInputBuffer), &origBuffer) == MH_OK &&
						origBuffer != nullptr)
					{
						gOrigGetRawInputBuffer.store(reinterpret_cast<GetRawInputBufferFn>(origBuffer), std::memory_order_release);
						if (MH_EnableHook(targetBuffer) == MH_OK)
							hookedBuffer = true;
						else
							(void)MH_RemoveHook(targetBuffer);
					}
				}
			}
		}

		Log::Info("warp_probe \"state\":\"hooks_installed\",\"raw_input_data\":{},\"raw_input_buffer\":{}",
			hookedData ? "true" : "false", hookedBuffer ? "true" : "false");
	});
}

} // namespace

bool IsEnabled() noexcept
{
	static const bool sEnabled = QueryEnvEnabled();
	return sEnabled;
}

void ObserveFrame(const float* viewMatrix, bool resetHistory, uint64_t nowTickMs) noexcept
{
	if (!IsEnabled())
		return;

	InstallHooksOnce();

	const int64_t dx = gMouseDx.exchange(0, std::memory_order_relaxed);
	const int64_t dy = gMouseDy.exchange(0, std::memory_order_relaxed);

	try
	{
		std::string logJson;
		{
			std::lock_guard lock(gSessionMutex);
			gSession.ObserveFrame(viewMatrix, dx, dy, resetHistory, nowTickMs);
			if (gSession.ShouldEmitLog(nowTickMs, kDefaultLogIntervalMs))
				logJson = gSession.FormatJson();
		}

		if (!logJson.empty())
			Log::Info("warp_probe {}", logJson);
	}
	catch (...)
	{
	}
}

void NotifyReset() noexcept
{
	if (!IsEnabled())
		return;

	gMouseDx.store(0, std::memory_order_relaxed);
	gMouseDy.store(0, std::memory_order_relaxed);
	std::lock_guard lock(gSessionMutex);
	gSession.SoftReset();
}

void NotifyHardReset() noexcept
{
	if (!IsEnabled())
		return;

	gMouseDx.store(0, std::memory_order_relaxed);
	gMouseDy.store(0, std::memory_order_relaxed);
	std::lock_guard lock(gSessionMutex);
	gSession.HardReset();
}

} // namespace warp_probe
