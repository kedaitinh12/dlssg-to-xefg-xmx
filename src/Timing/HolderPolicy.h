#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Which other programs have how much of a graphics card's memory, for a player whose game has too little of it: the guard takes frames away then, and a browser or two may hold more
// than those frames would have needed. Without Windows, so that CI tests it. CardHolders.cpp asks.
// The idea is VRAM Liberation's (AndrewIsFat).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <iterator>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace xefg_card
{
// The process that a counter of "GPU Process Memory" is about, by its name: pid_1234_luid_0x00000000_0x0000D2F1_phys_0. 0: of another card, or nonsense
inline uint32_t ProcessOf(std::wstring_view counter, uint32_t luidHigh, uint32_t luidLow) noexcept
{
	const auto number = [&counter](std::wstring_view before, uint32_t base, uint32_t& n) noexcept {
		if (!counter.starts_with(before))
			return false;
		counter.remove_prefix(before.size());
		uint64_t v = 0u;
		size_t digits = 0u;
		for (; !counter.empty() && v <= UINT32_MAX; counter.remove_prefix(1u), ++digits)
		{
			const wchar_t c = counter.front(), letter = static_cast<wchar_t>(c | 32);
			const uint32_t d = c >= L'0' && c <= L'9' ? static_cast<uint32_t>(c - L'0') : base == 16u && letter >= L'a' && letter <= L'f' ? static_cast<uint32_t>(letter - L'a') + 10u : base;
			if (d >= base)
				break;
			v = v * base + d;
		}
		n = static_cast<uint32_t>(v);
		return digits != 0u && v <= UINT32_MAX;
	};
	uint32_t process = 0u, high = 0u, low = 0u;
	return number(L"pid_", 10u, process) && number(L"_luid_0x", 16u, high) && number(L"_0x", 16u, low) && counter.starts_with(L"_phys_") && high == luidHigh && low == luidLow ? process : 0u;
}

// The programs, each of them with all of its processes
class HolderList
{
public:
	void Add(const std::string& name, double mb)
	{
		if (name.empty() || !(mb > 0.0) || mb > 1048576.0)
			return;
		const auto there = std::find_if(all.begin(), all.end(), [&name](const Holder& h) { return h.name == name; });
		if (there != all.end())
			there->mb += mb;
		else
			all.push_back({ name, mb });
	}
	// Those worth closing, the largest first: "chrome.exe 612 MB, Discord.exe 210 MB". Empty: none is
	std::string Text(size_t most = 3u) const
	{
		std::string s;
		for (const Holder& h : Large())
		{
			if (most-- == 0u)
				break;
			char mb[32];
			std::snprintf(mb, sizeof(mb), " %.0f MB", h.mb);
			s += (s.empty() ? "" : ", ") + h.name + mb;
		}
		return s;
	}
	// And for the log: how many of those there are, and what they have together
	std::pair<size_t, double> Sum() const
	{
		double mb = 0.0;
		const auto large = Large();
		for (const Holder& h : large)
			mb += h.mb;
		return { large.size(), mb };
	}

private:
	static constexpr double kLeast = 50.0; // MB
	struct Holder
	{
		std::string name;
		double mb = 0.0;
	};
	std::vector<Holder> Large() const
	{
		std::vector<Holder> large;
		std::copy_if(all.begin(), all.end(), std::back_inserter(large), [](const Holder& h) { return h.mb >= kLeast; });
		std::stable_sort(large.begin(), large.end(), [](const Holder& a, const Holder& b) { return a.mb > b.mb; });
		return large;
	}
	std::vector<Holder> all;
};
} // namespace xefg_card
