#pragma once

#include "BridgeFaultTestPolicy.h"

#if defined(_WIN32) || defined(XEFG_LINUX_SYNTAX_CHECK)
#include "Log.h"

#include <Windows.h>
#include <d3d12.h>
#include <wrl/client.h>

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>

namespace BridgeFaultTest
{
	namespace detail
	{
		inline std::string ReadEnvAscii(const wchar_t* name) noexcept
		{
			wchar_t buf[64]{};
			const DWORD len = GetEnvironmentVariableW(name, buf, static_cast<DWORD>(std::size(buf)));
			if (len == 0u || len >= std::size(buf))
				return {};
			std::string out;
			out.reserve(len);
			for (DWORD i = 0; i < len; ++i)
				out.push_back((buf[i] >= 0x20 && buf[i] < 0x7F) ? static_cast<char>(buf[i]) : '?');
			return out;
		}

		struct Runtime
		{
			bridge_fault_test::Config config{};
			std::mutex mutex;
			PTP_TIMER timer = nullptr;
			Microsoft::WRL::ComPtr<ID3D12Fence> stallFence;
			std::atomic<bool> stallFired{ false };
			std::atomic<bool> closeFailFired{ false };
			std::atomic<uint64_t> intelJobs{ 0u };
			std::atomic<uint64_t> wmmaJobs{ 0u };
			std::atomic<uint64_t> closeCount{ 0u };

			Runtime() noexcept
			{
				config = bridge_fault_test::ParseConfig(
					ReadEnvAscii(L"XEFG_TEST_BRIDGE_STALL_MS"),
					ReadEnvAscii(L"XEFG_TEST_BRIDGE_STALL_KIND"),
					ReadEnvAscii(L"XEFG_TEST_BRIDGE_STALL_AT"),
					ReadEnvAscii(L"XEFG_TEST_CLOSEFAIL"));
			}
		};

		// Immortal singleton: avoids static-destructor order races with an in-flight threadpool timer callback.
		inline Runtime& State() noexcept
		{
			static auto* rt = new Runtime();
			return *rt;
		}

		inline VOID CALLBACK StallTimerCallback(PTP_CALLBACK_INSTANCE, PVOID, PTP_TIMER) noexcept
		{
			if (Log::IsProcessShuttingDown())
				return;
			Microsoft::WRL::ComPtr<ID3D12Fence> fence;
			{
				auto& rt = State();
				std::scoped_lock lock(rt.mutex);
				fence = std::move(rt.stallFence);
			}
			if (fence)
				(void)fence->Signal(1u);
		}
	} // namespace detail

	inline bool IsStallArmed(bridge_fault_test::Kind kind) noexcept
	{
		auto& rt = detail::State();
		return bridge_fault_test::IsStallEnabled(rt.config, kind) && !rt.stallFired.load(std::memory_order_acquire);
	}

	// Debug-only (off by default unless XEFG_TEST_BRIDGE_STALL_MS + XEFG_TEST_BRIDGE_STALL_KIND are set).
	// On the configured job index, injects a one-shot GPU queue Wait on a private fence signaled from CPU after <ms>.
	inline void MaybeInjectQueueStall(bridge_fault_test::Kind kind, ID3D12Device* device, ID3D12CommandQueue* queue) noexcept
	{
		if (!device || !queue || Log::IsProcessShuttingDown())
			return;
		auto& rt = detail::State();
		if (!bridge_fault_test::IsStallEnabled(rt.config, kind))
			return;
		if (rt.stallFired.load(std::memory_order_acquire))
			return;

		const uint64_t jobIndex = (kind == bridge_fault_test::Kind::Intel)
			? (rt.intelJobs.fetch_add(1u, std::memory_order_relaxed) + 1u)
			: (rt.wmmaJobs.fetch_add(1u, std::memory_order_relaxed) + 1u);
		if (!bridge_fault_test::ShouldTriggerStall(rt.config, kind, jobIndex, false))
			return;
		if (rt.stallFired.exchange(true, std::memory_order_acq_rel))
			return;

		Microsoft::WRL::ComPtr<ID3D12Fence> fence;
		if (FAILED(device->CreateFence(0u, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence))) || !fence)
			return;

		PTP_TIMER timer = CreateThreadpoolTimer(&detail::StallTimerCallback, nullptr, nullptr);
		if (!timer)
			return;

		if (FAILED(queue->Wait(fence.Get(), 1u)))
		{
			CloseThreadpoolTimer(timer);
			return;
		}

		{
			std::scoped_lock lock(rt.mutex);
			rt.stallFence = fence;
			rt.timer = timer;
			ULARGE_INTEGER due{};
			due.QuadPart = static_cast<ULONGLONG>(-static_cast<LONGLONG>(rt.config.stallMs) * 10000LL);
			FILETIME ft{};
			ft.dwLowDateTime = due.LowPart;
			ft.dwHighDateTime = due.HighPart;
			SetThreadpoolTimer(rt.timer, &ft, 0u, 0u);
		}

		Log::Info("test_stall {}", bridge_fault_test::FormatTestStallJson(kind, rt.config.stallMs, rt.config.stallAt));
	}

	// Debug-only (off by default unless XEFG_TEST_CLOSEFAIL=<n> is set).
	// Returns true once on the n-th bridge command list Close() so the caller skips ExecuteCommandLists.
	inline bool ShouldInjectCloseFail() noexcept
	{
		auto& rt = detail::State();
		if (rt.config.closeFailAt == 0u || rt.closeFailFired.load(std::memory_order_acquire))
			return false;
		const uint64_t idx = rt.closeCount.fetch_add(1u, std::memory_order_relaxed) + 1u;
		if (!bridge_fault_test::ShouldTriggerCloseFail(rt.config, idx, false))
			return false;
		return !rt.closeFailFired.exchange(true, std::memory_order_acq_rel);
	}

	// Follows v17r123 teardown rule: waitCallbacks=true in NGX Shutdown, waitCallbacks=false in ~LogSession / DllMain.
	inline void Shutdown(bool waitCallbacks) noexcept
	{
		auto& rt = detail::State();
		PTP_TIMER timer = nullptr;
		Microsoft::WRL::ComPtr<ID3D12Fence> fence;
		{
			std::scoped_lock lock(rt.mutex);
			timer = rt.timer;
			rt.timer = nullptr;
			fence = std::move(rt.stallFence);
			if (timer)
				SetThreadpoolTimer(timer, nullptr, 0u, 0u);
		}
		if (fence)
		{
			// NGX Shutdown: release a queue still parked on the test fence. The exit path (~LogSession, DllMain) runs
			// when d3d12 may already be torn down, so it neither signals nor releases the fence: it is leaked on purpose.
			if (waitCallbacks)
				(void)fence->Signal(1u);
			else
				(void)new Microsoft::WRL::ComPtr<ID3D12Fence>(std::move(fence));
		}
		if (timer)
		{
			if (waitCallbacks)
				WaitForThreadpoolTimerCallbacks(timer, TRUE);
			CloseThreadpoolTimer(timer);
		}
	}
} // namespace BridgeFaultTest
#endif
