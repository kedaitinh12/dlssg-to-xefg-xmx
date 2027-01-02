#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Room on the stack. Some games call DLSS-G from a thread, or a fiber of their job system, whose stack is small, 192 KB or less. That's enough for the
// game's own work and for a generated frame, but not for XeFG's start: Direct3D and the graphics driver compile all of the networks on the stack of the
// thread that asks. When it is used up the process ends at once, and no log says why.
//
// Do() runs such work where it's called if the stack has room for it, as it nearly always has. Otherwise it runs on a thread of its own with a large
// stack, and the caller waits. So for everybody else it's as if the work was done in place, but for what is kept per thread: what the work needs of that
// has to be set within the work, or go along (see FrameGenerator.cpp, "XeFG's start").
//
// Only for what happens once. What runs with every frame stays on the game's thread, whatever its stack is like: other programs' hooks go by the thread.

#include <Windows.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iterator>
#include <optional>
#include <type_traits>
#include <utility>
#if defined(_M_X64) || defined(__x86_64__)
#include <xmmintrin.h>
#endif

namespace stack_room
{
	inline constexpr size_t kNeeds = 256u * 1024u;       // less than this left: too little
	inline constexpr size_t kOwn = 4u * 1024u * 1024u;   // of the thread that is made for it. Only what is used of it takes memory

	// After work was done on a thread of its own. what: what the work is. left: how much the caller's stack had. used: how much the work took of its thread's, 0 if that can't be told
	using Told = void (*)(const char* what, size_t left, size_t used) noexcept;
	inline std::atomic<Told> gTell{ nullptr };
	inline std::atomic<uint32_t> gMoved{ 0u }; // how often work went to a thread of its own

	namespace detail
	{
		enum class Mode : uint8_t { Needed, Never, Always };

		// XEFG_STACK_ROOM, to find out whether it's this: 0 leaves all work where it is, 1 takes all of it to a thread of its own
		inline Mode ModeNow() noexcept
		{
			static const Mode mode = []() noexcept {
				wchar_t v[8]{};
				const DWORD n = GetEnvironmentVariableW(L"XEFG_STACK_ROOM", v, static_cast<DWORD>(std::size(v)));
				return n != 1u ? Mode::Needed : v[0] == L'0' ? Mode::Never : v[0] == L'1' ? Mode::Always : Mode::Needed;
			}();
			return mode;
		}

		inline thread_local bool tOwn = false; // this thread is one that was made here

		// The memory that has the stack this thread is on, from its lowest address on. A stack is one allocation, a fiber's as well
		inline uintptr_t Begin(uintptr_t here) noexcept
		{
			MEMORY_BASIC_INFORMATION m{};
			uintptr_t begin = VirtualQuery(reinterpret_cast<const void*>(here), &m, sizeof(m)) ? reinterpret_cast<uintptr_t>(m.AllocationBase) : 0u;
			// Where a game cuts many stacks out of one piece of memory Windows may know better, if the game tells it. Not every Wine has this function
			using Limits = void(WINAPI*)(ULONG_PTR*, ULONG_PTR*);
			static const auto limits = reinterpret_cast<Limits>(reinterpret_cast<void*>(GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "GetCurrentThreadStackLimits")));
			ULONG_PTR low = 0u, high = 0u;
			if (limits)
				limits(&low, &high);
			if (low > begin && here > low && here <= high)
				begin = low;
			return begin;
		}

		struct Job
		{
			const char* what = nullptr;
			size_t left = 0u;
			void (*call)(void*) = nullptr;
			void* of = nullptr;
			int priority = THREAD_PRIORITY_NORMAL;
			unsigned floats = 0u;
			std::exception_ptr threw;
		};

		// How far down the stack of a thread that was made here has ever been used: below that its memory is only reserved, or the page that grows it.
		// 0 on Wine, where all of it is there from the start
		inline size_t Used(uintptr_t here) noexcept
		{
			const uintptr_t begin = Begin(here);
			MEMORY_BASIC_INFORMATION m{};
			for (uintptr_t at = begin; at && at < here && VirtualQuery(reinterpret_cast<const void*>(at), &m, sizeof(m)) && m.RegionSize; at += m.RegionSize)
				if (m.State == MEM_COMMIT && !(m.Protect & (PAGE_GUARD | PAGE_NOACCESS)))
					return here - at < kOwn - 128u * 1024u ? here - at : 0u;
			return 0u;
		}

		inline DWORD WINAPI Work(void* p)
		{
			Job& job = *static_cast<Job*>(p);
			tOwn = true;
			SetThreadPriority(GetCurrentThread(), job.priority);
#if defined(_M_X64) || defined(__x86_64__)
			_mm_setcsr(job.floats); // a game can have denormal numbers as zero, and what it calls gets the same
#endif
			// A crash isn't caught here: the crash log is about the place where it was
			try { job.call(job.of); }
			catch (...) { job.threw = std::current_exception(); }
			const char here = 0;
			const size_t used = Used(reinterpret_cast<uintptr_t>(&here));
			if (const auto tell = gTell.load(std::memory_order_acquire)) // here, as a log needs room as well
				tell(job.what, job.left, used);
			return 0u;
		}

		// false: there is no thread to be had, and nothing was done
		inline bool Elsewhere(const char* what, size_t left, void (*call)(void*), void* of)
		{
			Job job;
			job.what = what;
			job.left = left;
			job.call = call;
			job.of = of;
			if (const int priority = GetThreadPriority(GetCurrentThread()); priority != THREAD_PRIORITY_ERROR_RETURN)
				job.priority = priority;
#if defined(_M_X64) || defined(__x86_64__)
			job.floats = _mm_getcsr();
#endif
			constexpr DWORD kReserve = 0x00010000u; // STACK_SIZE_PARAM_IS_A_RESERVATION
			const HANDLE thread = CreateThread(nullptr, kOwn, &Work, &job, kReserve, nullptr);
			if (!thread)
				return false;
			WaitForSingleObject(thread, INFINITE);
			CloseHandle(thread);
			gMoved.fetch_add(1u, std::memory_order_relaxed);
			if (job.threw)
				std::rethrow_exception(job.threw);
			return true;
		}
	}

	// How much is left of the stack that this is called on, a thread's or a fiber's
	inline size_t Left() noexcept
	{
		const char here = 0;
		const uintptr_t at = reinterpret_cast<uintptr_t>(&here), begin = detail::Begin(at);
		return begin && at > begin ? static_cast<size_t>(at - begin) : SIZE_MAX;
	}

	inline bool Moves(size_t left) noexcept
	{
		if (detail::tOwn)
			return false;
		const auto mode = detail::ModeNow();
		return mode == detail::Mode::Always || (mode == detail::Mode::Needed && left < kNeeds);
	}

	// Runs work and returns what it does. What it throws is thrown here
	template <class F> auto Do(const char* what, F&& work) -> std::invoke_result_t<F&>
	{
		using R = std::invoke_result_t<F&>;
		const size_t left = Left();
		if (!Moves(left))
			return work();
		if constexpr (std::is_void_v<R>)
		{
			auto run = [&work] { work(); };
			if (!detail::Elsewhere(what, left, [](void* of) { (*static_cast<decltype(run)*>(of))(); }, &run))
				work();
		}
		else
		{
			std::optional<R> result;
			auto run = [&] { result.emplace(work()); };
			if (!detail::Elsewhere(what, left, [](void* of) { (*static_cast<decltype(run)*>(of))(); }, &run))
				return work();
			return std::move(*result);
		}
	}

	// A compute pipeline of the mod's own, which the driver compiles on the stack of the thread that asks for it
	template <class Device, class Desc> auto ComputePipeline(const Device& device, const Desc* desc, REFIID iid, void** out)
	{
		return Do("a pipeline", [&] { return device->CreateComputePipelineState(desc, iid, out); });
	}
}
