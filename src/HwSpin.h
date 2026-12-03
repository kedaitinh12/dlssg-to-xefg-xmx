#pragma once

// Hardware power-efficient pacing spin (MWAITX on AMD Zen+, TPAUSE on Intel 12+, YieldProcessor fallback).
// Adapted from ReLimiter v4.1.10 hw_spin.cpp: QPC is always the authoritative clock; TSC is used only for
// bounded 3/4 geometric naps above a 20 us tight-spin tail so Zen boost-state TSC drift cannot overshoot.

#ifdef _WIN32
#include <Windows.h>
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <immintrin.h>
#include <intrin.h>
#define XEFG_HWSPIN_HAS_MSVC_INTRINSICS 1
#else
#define XEFG_HWSPIN_HAS_MSVC_INTRINSICS 0
#endif

namespace HwSpin
{
	enum class Method : uint8_t
	{
		Yield = 0,
		Mwaitx = 1,
		Tpause = 2,
	};

	inline constexpr uint64_t kTightTailNs = 20'000ull;   // 20 us tight QPC tail
	inline constexpr uint64_t kMaxMwaitxNapNs = 80'000ull; // 80 us max C1 nap
	inline constexpr uint64_t kMaxTpauseNapNs = 200'000ull; // 200 us max C0.2 nap

	// Pure geometric nap helper (unit-tested): 3/4 of remaining headroom above the 20 us tight tail,
	// capped at maxNapNs so moderate TSC drift cannot overshoot the QPC deadline.
	inline constexpr uint64_t CalcGeometricNapNs(uint64_t remNs, uint64_t maxNapNs) noexcept
	{
		if (remNs <= kTightTailNs)
			return 0ull;
		const uint64_t safeNap = ((remNs - kTightTailNs) * 3ull) / 4ull;
		return safeNap < maxNapNs ? safeNap : maxNapNs;
	}

	inline constexpr const char* MethodName(Method method) noexcept
	{
		switch (method)
		{
		case Method::Mwaitx: return "MWAITX";
		case Method::Tpause: return "TPAUSE";
		case Method::Yield:
		default:             return "YieldProcessor";
		}
	}

	inline Method DetectMethod() noexcept
	{
#if XEFG_HWSPIN_HAS_MSVC_INTRINSICS
		int cpuInfo[4] = {};
		__cpuidex(cpuInfo, 7, 0);
		if ((cpuInfo[2] & (1 << 5)) != 0)
			return Method::Tpause;
		__cpuid(cpuInfo, static_cast<int>(0x80000001u));
		if ((cpuInfo[2] & (1 << 29)) != 0)
			return Method::Mwaitx;
#endif
		return Method::Yield;
	}

	inline double CalibrateTscPerNs() noexcept
	{
#if XEFG_HWSPIN_HAS_MSVC_INTRINSICS
		LARGE_INTEGER freq{}, q0{}, q1{};
		if (!QueryPerformanceFrequency(&freq) || freq.QuadPart <= 0)
			return 0.0;
		QueryPerformanceCounter(&q0);
		const uint64_t t0 = __rdtsc();
		const int64_t target = q0.QuadPart + (std::max)(int64_t{ 1 }, freq.QuadPart / 500); // ~2 ms
		do
		{
			_mm_pause();
			QueryPerformanceCounter(&q1);
		} while (q1.QuadPart < target);
		const uint64_t t1 = __rdtsc();
		if (t1 <= t0 || q1.QuadPart <= q0.QuadPart)
			return 0.0;
		const double elapsedNs = (static_cast<double>(q1.QuadPart - q0.QuadPart) * 1e9) / static_cast<double>(freq.QuadPart);
		const double tscPerNs = static_cast<double>(t1 - t0) / elapsedNs;
		if (!std::isfinite(tscPerNs) || tscPerNs < 0.5 || tscPerNs > 10.0)
			return 0.0;
		return tscPerNs;
#else
		return 0.0;
#endif
	}

	struct State
	{
		Method method = Method::Yield;
		double tscPerNs = 0.0;
	};

	inline const State& GetState() noexcept
	{
		static const State state = []() noexcept
		{
			State s{};
			s.method = DetectMethod();
			if (s.method != Method::Yield)
			{
				s.tscPerNs = CalibrateTscPerNs();
				if (s.tscPerNs <= 0.0)
					s.method = Method::Yield;
			}
			return s;
		}();
		return state;
	}

	// Spins until nowNsFn() >= deadlineNs.
	// Falls back cleanly to YieldProcessor() under Wine/VM or when sleepSpin yields via SwitchToThread().
	inline void SpinUntilNs(uint64_t deadlineNs, uint64_t (*nowNsFn)(), bool sleepSpin, bool underWine) noexcept
	{
		if (!nowNsFn)
			return;

		const State& st = GetState();
		const Method activeMethod = underWine ? Method::Yield : st.method;
		// Dedicated 64-byte-aligned monitor line so unrelated writes never cause spurious MWAITX wakes.
		alignas(64) static volatile uint8_t sMonitorDummy = 0;

		while (true)
		{
			const uint64_t cur = nowNsFn();
			if (cur >= deadlineNs)
				break;
			const uint64_t remNs = deadlineNs - cur;
			if (sleepSpin && remNs > 100'000ull)
			{
#ifdef _WIN32
				SwitchToThread();
#endif
				continue;
			}

#if XEFG_HWSPIN_HAS_MSVC_INTRINSICS
			if (activeMethod == Method::Mwaitx && remNs > kTightTailNs)
			{
				const uint64_t napNs = CalcGeometricNapNs(remNs, kMaxMwaitxNapNs);
				uint64_t ticks = static_cast<uint64_t>(static_cast<double>(napNs) * st.tscPerNs);
				if (ticks < 500ull) ticks = 500ull;
				if (ticks > 500'000ull) ticks = 500'000ull;
				_mm_monitorx(const_cast<void*>(static_cast<const volatile void*>(&sMonitorDummy)), 0u, 0u);
				_mm_mwaitx(2u, 0u, static_cast<uint32_t>(ticks));
				continue;
			}
			if (activeMethod == Method::Tpause && remNs > kTightTailNs)
			{
				const uint64_t napNs = CalcGeometricNapNs(remNs, kMaxTpauseNapNs);
				const uint64_t ticks = static_cast<uint64_t>(static_cast<double>(napNs) * st.tscPerNs);
				if (ticks >= 500ull)
				{
					_tpause(0u, __rdtsc() + ticks);
					continue;
				}
			}
#else
			(void)activeMethod;
			(void)sMonitorDummy;
#endif
#ifdef _WIN32
			YieldProcessor();
#endif
		}
	}
} // namespace HwSpin
