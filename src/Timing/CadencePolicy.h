#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// M1-C: how evenly the frames come out, from the times of their Presents. FPS doesn't tell: 4, 4, 4, 4 ms and 7, 1, 4, 4 ms are the
// same 250 FPS. tools/present_cadence.py has the same formulas for PresentMon's files, and cadence_test.cpp compares the two.
//
// d[i] is the time between two Presents in a row and m how many of them a real frame gives (4x: 4). D[i] is the mean of the m windows
// of m intervals that hold i, so it neither depends on where in the cycle the measurement starts nor on an FPS that drifts.
// uneven is the mean of |d[i] - D[i]| / D[i], in percent: 0 is perfectly even, 7, 1, 4, 4 is 37.5.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace xefg_cadence
{

inline constexpr double kMaxGapMs = 100.0; // A longer one is a stall or a load, and parts the measurement in two

struct Present
{
	uint64_t tNs{ 0u };
	int32_t index{ -1 }; // Place in the burst of its real frame from 0, -1 if not known
	uint32_t mult{ 0u };
	bool metered{ false }; // The driver spaces the flips out: these times say nothing about what the screen shows
};

struct Cadence
{
	std::vector<double> ms;          // Every interval up to kMaxGapMs
	double unevenPct{ 0.0 };
	uint32_t used{ 0u };             // Intervals behind unevenPct, 0: none
	uint32_t gaps{ 0u };
	std::vector<double> phase;       // Mean d / D of the interval before each place of the burst, empty if the places aren't known
};

namespace detail
{
struct Sums
{
	double sum{ 0.0 };
	uint32_t used{ 0u };
	std::vector<double> phaseSum;
	std::vector<uint32_t> phaseCount;
};

// One run of intervals without a gap. places: of the Present that ends each interval, or empty
inline void AddRun(const std::vector<double>& d, const std::vector<int32_t>& places, uint32_t m, Sums& s)
{
	const size_t n = d.size();
	if (m < 2u || n < 3u * static_cast<size_t>(m) - 2u)
		return;
	// The first and last m - 1 intervals don't have all of their m windows, and an incomplete cycle at the end would weigh its
	// first places more than the others
	const size_t first = m - 1u;
	const size_t count = (n - 2u * first) / m * m;

	std::vector<double> window(n - m + 1u); // Mean of d[k .. k + m - 1]
	for (size_t k = 0; k < window.size(); ++k)
	{
		double w = 0.0;
		for (size_t j = 0; j < m; ++j)
			w += d[k + j];
		window[k] = w / static_cast<double>(m);
	}
	for (size_t i = first; i < first + count; ++i)
	{
		double mean = 0.0;
		for (size_t k = i + 1u - m; k <= i; ++k)
			mean += window[k];
		mean /= static_cast<double>(m);
		if (!(mean > 0.0))
			continue;
		s.sum += std::fabs(d[i] - mean) / mean;
		++s.used;
		if (!places.empty() && places[i] >= 0 && static_cast<uint32_t>(places[i]) < m)
		{
			s.phaseSum[static_cast<size_t>(places[i])] += d[i] / mean;
			++s.phaseCount[static_cast<size_t>(places[i])];
		}
	}
}
} // namespace detail

// Presents in the order they were made. All of one multiplier: a block of M1 with two of them isn't measured.
inline Cadence Measure(const std::vector<Present>& presents, uint32_t m)
{
	Cadence c{};
	detail::Sums s{};
	s.phaseSum.assign(m, 0.0);
	s.phaseCount.assign(m, 0u);
	bool placesKnown = !presents.empty();
	for (const auto& p : presents)
		placesKnown = placesKnown && p.index >= 0;

	std::vector<double> run;
	std::vector<int32_t> places;
	for (size_t i = 1; i < presents.size(); ++i)
	{
		const uint64_t a = presents[i - 1u].tNs;
		const uint64_t b = presents[i].tNs;
		const double ms = b > a ? static_cast<double>(b - a) / 1e6 : 0.0;
		if (ms > kMaxGapMs)
		{
			++c.gaps;
			detail::AddRun(run, places, m, s);
			run.clear();
			places.clear();
			continue;
		}
		c.ms.push_back(ms);
		run.push_back(ms);
		if (placesKnown)
			places.push_back(presents[i].index);
	}
	detail::AddRun(run, places, m, s);

	c.used = s.used;
	if (s.used > 0u)
		c.unevenPct = 100.0 * s.sum / static_cast<double>(s.used);
	bool everyPlace = placesKnown && s.used > 0u;
	for (uint32_t n : s.phaseCount)
		everyPlace = everyPlace && n > 0u;
	if (everyPlace)
	{
		c.phase.resize(m);
		for (uint32_t k = 0; k < m; ++k)
			c.phase[k] = s.phaseSum[k] / static_cast<double>(s.phaseCount[k]);
	}
	return c;
}

} // namespace xefg_cadence
