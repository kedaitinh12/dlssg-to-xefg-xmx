#pragma once

// Opt-in per-real-frame timing logger (inspired by dlssg-0.4.3 FrameTiming=1):
// - Zero overhead when disabled (single relaxed atomic check).
// - When enabled via XEFG_FRAME_TIMING=1 or Plugin::options.frameTimingLog, pushes samples into a
//   fixed-capacity ring buffer and writes TSV rows asynchronously on a BELOW_NORMAL background thread
//   so the game render thread never stalls on disk I/O.
// - Never leaves a joinable std::thread alive across DLL_PROCESS_DETACH.

#include "Log.h"
#include <Windows.h>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>

namespace AsyncFrameTimer
{
	struct Sample
	{
		uint64_t frameIndex = 0;
		double elapsedMs = 0.0;
		float dtMs = 0.0f;
		uint32_t genFrames = 0;
		const char* route = "none";
		bool abBaseline = false;
		float waitMs = 0.0f;
		float submitMs = 0.0f;
		uint32_t flags = 0;
	};

	namespace Detail
	{
		constexpr size_t kRingCapacity = 1024u;

		struct State
		{
			std::atomic<bool> enabled{ false };
			std::atomic<bool> stopRequested{ false };
			std::atomic<uint64_t> dropped{ 0 };

			std::mutex mutex;
			std::condition_variable cv;
			std::array<Sample, kRingCapacity> ring{};
			size_t head = 0;
			size_t tail = 0;
			size_t count = 0;
			bool headerWritten = false;
			std::filesystem::path outPath;
			std::thread worker;
		};

		inline State& GetState() noexcept
		{
			// Heap-allocated singleton avoids static destructor deadlock/terminate during DLL_PROCESS_DETACH.
			static State* s = new State();
			return *s;
		}

		inline std::filesystem::path DefaultOutputPath() noexcept
		{
			try
			{
				HMODULE self = nullptr;
				wchar_t modPath[MAX_PATH]{};
				if (GetModuleHandleExW(
					    GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
					    reinterpret_cast<LPCWSTR>(&DefaultOutputPath), &self) &&
				    self && GetModuleFileNameW(self, modPath, MAX_PATH) > 0)
				{
					return std::filesystem::path(modPath).parent_path() / L"dlssg_to_xefg_frame_timing.tsv";
				}
			}
			catch (...)
			{
			}
			return std::filesystem::path(L"dlssg_to_xefg_frame_timing.tsv");
		}

		inline void WorkerLoop(State* st) noexcept
		{
#if defined(_WIN32)
			SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
#endif
			std::ofstream out;
			std::array<Sample, 64> batch{};

			for (;;)
			{
				size_t batchCount = 0;
				std::filesystem::path targetPath;
				bool writeHeader = false;
				{
					std::unique_lock<std::mutex> lock(st->mutex);
					st->cv.wait(lock, [&]() {
						return st->count > 0 || st->stopRequested.load(std::memory_order_acquire);
					});
					if (st->count == 0 && st->stopRequested.load(std::memory_order_acquire))
						break;

					while (batchCount < batch.size() && st->count > 0)
					{
						batch[batchCount++] = st->ring[st->head];
						st->head = (st->head + 1u) % kRingCapacity;
						--st->count;
					}
					targetPath = st->outPath;
					if (!st->headerWritten)
					{
						st->headerWritten = true;
						writeHeader = true;
					}
				}

				if (batchCount == 0)
					continue;

				try
				{
					if (!out.is_open())
					{
						out.open(targetPath, std::ios::out | std::ios::trunc);
					}
					if (out.is_open())
					{
						if (writeHeader)
						{
							out << "# frame\tt_ms\tdt_ms\tgen_frames\troute\tab_state\twait_ms\tsubmit_ms\tflags\n";
						}
						char line[256]{};
						for (size_t i = 0; i < batchCount; ++i)
						{
							const Sample& s = batch[i];
							const int n = std::snprintf(
								line, sizeof(line),
								"%llu\t%.3f\t%.3f\t%u\t%s\t%s\t%.3f\t%.3f\t0x%X\n",
								static_cast<unsigned long long>(s.frameIndex),
								s.elapsedMs,
								static_cast<double>(s.dtMs),
								s.genFrames,
								s.route ? s.route : "none",
								s.abBaseline ? "B_baseline" : "A_accel",
								static_cast<double>(s.waitMs),
								static_cast<double>(s.submitMs),
								s.flags);
							if (n > 0)
								out.write(line, static_cast<std::streamsize>(n));
						}
						out.flush();
					}
				}
				catch (...)
				{
				}
			}
		}
	} // namespace Detail

	inline bool IsRequestedByEnvironment() noexcept
	{
		wchar_t buf[16]{};
		const DWORD len = GetEnvironmentVariableW(L"XEFG_FRAME_TIMING", buf, static_cast<DWORD>(std::size(buf)));
		if (len == 0 || len >= std::size(buf))
			return false;
		return buf[0] == L'1' || _wcsicmp(buf, L"true") == 0 || _wcsicmp(buf, L"on") == 0;
	}

	inline bool Enabled() noexcept
	{
		return Detail::GetState().enabled.load(std::memory_order_relaxed);
	}

	inline void SetEnabled(bool enable) noexcept
	{
		auto& st = Detail::GetState();
		if (enable == st.enabled.load(std::memory_order_acquire))
			return;
		if (Log::IsProcessShuttingDown())
		{
			st.enabled.store(false, std::memory_order_release);
			return;
		}

		std::thread threadToJoin;
		{
			std::lock_guard<std::mutex> lock(st.mutex);
			if (enable)
			{
				if (st.outPath.empty())
					st.outPath = Detail::DefaultOutputPath();
				st.headerWritten = false;
				st.stopRequested.store(false, std::memory_order_release);
				if (!st.worker.joinable())
				{
					try
					{
						st.worker = std::thread(Detail::WorkerLoop, &st);
					}
					catch (...)
					{
						st.enabled.store(false, std::memory_order_release);
						return;
					}
				}
				st.enabled.store(true, std::memory_order_release);
			}
			else
			{
				st.enabled.store(false, std::memory_order_release);
				st.stopRequested.store(true, std::memory_order_release);
				if (st.worker.joinable())
					threadToJoin = std::move(st.worker);
			}
		}
		st.cv.notify_all();
		if (threadToJoin.joinable())
			threadToJoin.join();
	}

	inline void Push(const Sample& sample) noexcept
	{
		auto& st = Detail::GetState();
		if (!st.enabled.load(std::memory_order_relaxed))
			return;
		std::unique_lock<std::mutex> lock(st.mutex, std::try_to_lock);
		if (!lock.owns_lock())
		{
			st.dropped.fetch_add(1u, std::memory_order_relaxed);
			return;
		}
		if (st.count >= Detail::kRingCapacity)
		{
			st.dropped.fetch_add(1u, std::memory_order_relaxed);
			return;
		}
		st.ring[st.tail] = sample;
		st.tail = (st.tail + 1u) % Detail::kRingCapacity;
		++st.count;
		lock.unlock();
		st.cv.notify_one();
	}

	inline void Shutdown() noexcept
	{
		SetEnabled(false);
	}
} // namespace AsyncFrameTimer
