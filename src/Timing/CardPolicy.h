#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// What a graphics card says of itself: its clock, its power, its heat and the game's memory. Without Windows, so that CI tests it. CardSensors.cpp asks.
// A time of the graphics card means little without its clock: at a third less, the same work takes a half more.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>

namespace xefg_card
{
inline constexpr double kUnknown = -1.0; // which isn't 0: Windows, the driver or this kind of card doesn't say

// Why the driver holds the clock back. Only NVIDIA's says it (NVML)
enum Slowed : uint32_t
{
	kSlowedByPower = 1u,
	kSlowedByHeat = 2u,
	kSlowedByHardware = 4u, // a power supply's brake, or a cause that isn't told
	kSlowedByUser = 8u,     // a program or the player has set a clock
	kSlowedUnknown = 0x80000000u,
};

// What Windows can promise to programs: the RAM and the page file together. Memory on the card counts there, too. Where nothing is left, a game or its
// driver is refused memory and closes, although neither the RAM nor the card's memory has to be full
struct Promise
{
	double ramMB = kUnknown, allMB = kUnknown, leftMB = kUnknown;
};

struct Reading
{
	double clockMHz = kUnknown, memoryMHz = kUnknown;
	double powerPercent = kUnknown; // of what the card may draw. Windows has no watts
	double celsius = kUnknown;
	uint32_t slowed = kSlowedUnknown;
	double gameMB = kUnknown, gameMayMB = kUnknown; // the game's own memory on the card, and how much Windows lets it have
	double inRamMB = kUnknown;                      // of the game: what should be on the card and had to go into the main memory
	Promise promise{};                              // only with Ask::Memory
};

// ---- What Windows answers, or kUnknown for nothing and for nonsense

inline double Megahertz(uint64_t hz) noexcept { return hz != 0u && hz <= 10'000'000'000ull ? static_cast<double>(hz) * 1e-6 : kUnknown; }
inline double Percent(uint32_t tenths) noexcept { return tenths != 0u && tenths <= 3000u ? static_cast<double>(tenths) * 0.1 : kUnknown; }
inline double Celsius(uint32_t tenths) noexcept { return tenths != 0u && tenths <= 1500u ? static_cast<double>(tenths) * 0.1 : kUnknown; }
inline double Megabytes(uint64_t bytes) noexcept { return bytes <= 1ull << 40 ? static_cast<double>(bytes) / 1048576.0 : kUnknown; }

// Of nvmlDeviceGetCurrentClocksThrottleReasons
inline uint32_t SlowedBy(uint64_t nvml) noexcept
{
	uint32_t by = 0u;
	if ((nvml & 0x4u) != 0u) by |= kSlowedByPower;
	if ((nvml & (0x20u | 0x40u)) != 0u) by |= kSlowedByHeat;
	if ((nvml & 0x80u) != 0u || (nvml & (0x8u | 0x40u)) == 0x8u) by |= kSlowedByHardware;
	if ((nvml & 0x2u) != 0u) by |= kSlowedByUser;
	return by;
}

// Which of NVML's answers mean that the card or its driver went away: then it isn't asked any more in this process, as it can crash or hang in there.
// 1: uninitialized, 9: driver not loaded, 15: the card is lost, 16: it needs a reset
inline constexpr bool NvmlIsOver(int answer) noexcept { return answer == 1 || answer == 9 || answer == 15 || answer == 16; }

inline std::string SlowedText(uint32_t slowed, const char* between)
{
	if (slowed == kSlowedUnknown)
		return "unknown";
	std::string s;
	for (const auto& [bit, name] : { std::pair{ kSlowedByPower, "power" }, std::pair{ kSlowedByHeat, "heat" }, std::pair{ kSlowedByHardware, "hardware" }, std::pair{ kSlowedByUser, "user" } })
		if ((slowed & bit) != 0u)
			s += (s.empty() ? "" : between) + std::string(name);
	return s.empty() ? "no" : s;
}

// ---- The two sides of a comparison

struct Side
{
	void Add(const Reading& r) noexcept
	{
		clock.Add(r.clockMHz);
		power.Add(r.powerPercent);
		heat.Add(r.celsius);
		if (r.slowed != kSlowedUnknown)
			slowed = (slowed == kSlowedUnknown ? 0u : slowed) | r.slowed;
		inRamMB = (std::max)(inRamMB, r.inRamMB);
	}
	void Add(const Side& s) noexcept
	{
		clock.Add(s.clock);
		power.Add(s.power);
		heat.Add(s.heat);
		if (s.slowed != kSlowedUnknown)
			slowed = (slowed == kSlowedUnknown ? 0u : slowed) | s.slowed;
		inRamMB = (std::max)(inRamMB, s.inRamMB);
	}

	struct Mean
	{
		void Add(double v) noexcept
		{
			if (v >= 0.0 && std::isfinite(v))
			{
				sum += v;
				++count;
			}
		}
		void Add(const Mean& m) noexcept
		{
			sum += m.sum;
			count += m.count;
		}
		double Now() const noexcept { return count != 0u ? sum / count : kUnknown; }
		double sum = 0.0;
		uint32_t count = 0u;
	};
	Mean clock, power, heat;
	uint32_t slowed = kSlowedUnknown;
	double inRamMB = kUnknown; // the most
};

enum class Clocks : uint8_t
{
	Unknown, // too few answers on one of the sides
	Same,
	Differ,  // by more than kClockTolerance: the times are of two different cards, so to speak
};
inline constexpr double kClockTolerance = 0.02;
inline constexpr uint32_t kLeastReadings = 2u; // on each side

inline Clocks Compare(const Side& off, const Side& on) noexcept
{
	if (off.clock.count < kLeastReadings || on.clock.count < kLeastReadings)
		return Clocks::Unknown;
	const double a = off.clock.Now(), b = on.clock.Now();
	return std::fabs(a - b) > kClockTolerance * (std::max)(a, b) ? Clocks::Differ : Clocks::Same;
}
inline const char* ClocksToken(Clocks c) noexcept { return c == Clocks::Same ? "same" : c == Clocks::Differ ? "differ" : "unknown"; }

inline std::string Number(double v, const char* format)
{
	if (!(v >= 0.0))
		return "unknown";
	char s[32]{};
	std::snprintf(s, sizeof(s), format, v);
	return s;
}

// The game's memory has to go into the main memory: a known cause of stutter once frames are generated. A few megabytes come and go
inline bool Spills(double inRamMB) noexcept { return inRamMB >= 64.0; }

// The same while a game runs, for the log: when it begins, each time that it is twice as much, and when it is over
class SpillWatch
{
public:
	enum class Says : uint8_t { Nothing, Off, Back };
	Says Add(double inRamMB) noexcept
	{
		if (inRamMB < 0.0)
			return Says::Nothing;
		if (Spills(inRamMB) && inRamMB >= 2.0 * said)
		{
			said = inRamMB;
			calm = 0u;
			return Says::Off;
		}
		calm = said > 0.0 && inRamMB < kBack ? calm + 1u : 0u;
		if (calm < kCalm)
			return Says::Nothing;
		said = 0.0;
		calm = 0u;
		return Says::Back;
	}

private:
	static constexpr double kBack = 16.0;
	static constexpr uint32_t kCalm = 5u; // looks in a row
	double said = 0.0;
	uint32_t calm = 0u;
};

// Whether there is little left of what Windows can promise, for the log: when it begins, and when there is room again. Windows makes a page file larger by
// itself while it may, so that there is less than this for long only where it may not, or its drive is full
class PromiseWatch
{
public:
	enum class Says : uint8_t { Nothing, Short, Enough };
	Says Add(const Promise& p) noexcept
	{
		if (!(p.leftMB >= 0.0) || !(p.allMB > 0.0))
			return Says::Nothing;
		const double little = std::clamp(p.allMB * 0.05, 512.0, 1536.0);
		const bool other = isShort ? p.leftMB >= 2.0 * little : p.leftMB < little;
		looks = other ? looks + 1u : 0u;
		if (looks < (isShort ? kCalm : kShort) || (!isShort && told >= kMostTold))
			return Says::Nothing;
		looks = 0u;
		isShort = !isShort;
		told += isShort ? 1u : 0u;
		return isShort ? Says::Short : Says::Enough;
	}

private:
	static constexpr uint32_t kShort = 2u, kCalm = 5u, kMostTold = 10u; // looks in a row, and how often in a run
	uint32_t looks = 0u, told = 0u;
	bool isShort = false;
};

// How much of the time between two moments another one took. 0 where they don't touch
inline double Overlap(double from, double to, double otherFrom, double otherTo) noexcept
{
	return (std::max)((std::min)(to, otherTo) - (std::max)(from, otherFrom), 0.0);
}

} // namespace xefg_card
