#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// "Record a test" in the menu: two minutes in which the host shows the game without generated frames, at 2x, 3x and 4x, and the same back again, so that a
// scene or a graphics card that changes meanwhile is the same for all of them on average. What was measured (MeasurePolicy.h) goes into one zip with every
// frame's times, the logs and the ini, for a tester to send: a number from a real card says more than any guess here. The names of the player and of
// the machine are taken out of it.
//
// Nothing of Windows in here, so tests/standalone/pacer_test.cpp can go through it.

#include "MeasurePolicy.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>
#include <vector>

namespace xemfg_standalone
{

class TestRun
{
public:
	static constexpr std::array<uint32_t, 8> kOrder = { 1u, 2u, 3u, 4u, 4u, 3u, 2u, 1u }; // frames for a picture
	static constexpr double kSettles = 3.0, kLasts = 15.0;                                // seconds, the first of the second
	static constexpr double kPatience = 5.0;
	static constexpr size_t kNumbers = 8192u;                                             // of a step: more than any display shows in twelve seconds

	enum class Do : uint8_t { Nothing, Restart, Take };

	struct Step // as it was
	{
		uint32_t asked = 0u, made = 0u; // frames for a picture
		double from = 0.0, to = 0.0;    // seconds since the test began
		Measurements::Table t;
		double makeMs = 0.0, busy = xefg_card::kUnknown; // for the generated frames of a picture; 0 to 1
		double same = 0.0;                               // of the game's pictures, how many were the one before once more. 0 to 1
		xefg_card::Reading card;
	};

	// shorter: a part of the usual time, for the tests
	void Start(int64_t now, int64_t ticksPerSecond, double shorter = 1.0)
	{
		*this = {};
		second = static_cast<double>(ticksPerSecond > 0 ? ticksPerSecond : 1);
		scale = shorter > 0.0 ? shorter : 1.0;
		began = stepAt = lastAt = now;
		running = true;
	}
	void Stop() noexcept { running = false; }
	bool Running() const noexcept { return running; }
	bool Over() const noexcept { return steps.size() == kOrder.size(); }
	const std::vector<Step>& Steps() const noexcept { return steps; }

	// What the host has to show now
	uint32_t Multiplier() const noexcept { return running && !Over() ? kOrder[steps.size()] : 0u; }
	bool Measuring() const noexcept { return measures; }
	size_t At() const noexcept { return steps.size(); }
	double Left(int64_t now) const noexcept // seconds until the end
	{
		return (std::max)(static_cast<double>(kOrder.size() - steps.size()) * kLasts * scale - Seconds(now - stepAt), 0.0);
	}
	// Nothing was shown for a while: the game is paused or gone
	bool Stands(int64_t now) const noexcept { return running && Seconds(now - lastAt) > (std::max)(4.0 * scale, 2.0); }

	// After each frame that was shown. made: frames for a picture that the host is really at. Restart: the measurements begin anew.
	// Take: this step is through, and Took has to follow with what they say
	Do Next(int64_t now, uint32_t made) noexcept
	{
		if (!running || Over())
			return Do::Nothing;
		lastAt = now;
		// The host hasn't changed over yet: the time that counts begins after that. A generator that can't make so many never does
		if (made != Multiplier() && !measures && late < kPatience)
		{
			late += Seconds(now - stepAt);
			stepAt = now;
			return Do::Nothing;
		}
		const double at = Seconds(now - stepAt);
		if (measures)
			seen[(std::min)(static_cast<size_t>(made), seen.size() - 1u)] += 1.0 / static_cast<double>((std::max)(made, 1u));
		if (!measures && at >= kSettles * scale)
		{
			measures = true;
			seen = {};
			from = Seconds(now - began);
			return Do::Restart;
		}
		return measures && at >= kLasts * scale ? Do::Take : Do::Nothing;
	}
	void Took(int64_t now, Step s)
	{
		if (!running || Over())
			return;
		s.asked = Multiplier();
		s.made = static_cast<uint32_t>(std::max_element(seen.begin(), seen.end()) - seen.begin()); // what most of the pictures had
		s.from = from;
		s.to = Seconds(now - began);
		steps.push_back(s);
		stepAt = now;
		measures = false;
		late = 0.0;
		if (Over())
			running = false;
	}

private:
	double Seconds(int64_t ticks) const noexcept { return static_cast<double>(ticks) / second; }

	std::vector<Step> steps;
	std::array<double, 8> seen{}; // pictures with so many frames
	double second = 1.0, scale = 1.0, from = 0.0, late = 0.0;
	int64_t began = 0, stepAt = 0, lastAt = 0;
	bool running = false, measures = false;
};

// What is above the numbers
struct TestHead
{
	std::string when, game, card, driver, display, frames, settings;
};

inline std::string TestReport(const TestHead& head, const std::vector<TestRun::Step>& steps)
{
	std::string out = "XeMFG, a test\n\n";
	const auto line = [&out](const char* name, const std::string& is) {
		if (!is.empty())
			out += std::string(name) + is + "\n";
	};
	line("When           ", head.when);
	line("Game           ", head.game);
	line("Graphics card  ", head.card);
	line("Driver         ", head.driver);
	line("Picture        ", head.display);
	line("Frames by      ", head.frames);
	line("Settings       ", head.settings);

	const auto cell = [](double v, bool known, int wide, int digits) {
		char t[32];
		if (known)
			std::snprintf(t, sizeof(t), "%*.*f", wide, digits, v);
		else
			std::snprintf(t, sizeof(t), "%*s", wide, "-");
		return std::string(t);
	};
	const auto rate = [](double ms) { return ms > 0.0 ? 1000.0 / ms : 0.0; };
	out += "\n        shown/s  game/s   1% low  uneven  latency     made    held   card   clock  heat  power  memory  in RAM   from - to\n"
		"                         shown/s      ms       ms       ms      ms      %     MHz     C      %      MB      MB   seconds\n";
	const auto row = [&](const std::string& name, const TestRun::Step& s, bool times) {
		const auto& t = s.t;
		out += name + cell(rate(t.shownMs), t.shownMs > 0.0, 9, 1) + cell(rate(t.gameMs), t.gameMs > 0.0, 8, 1) + cell(rate(t.slowShownMs), t.slowShownMs > 0.0, 9, 1) +
			cell(t.errorMs, t.frames != 0u && s.made > 1u, 8, 2) + cell(t.latencyMs, t.latencyMs > 0.0, 9, 1) + cell(s.makeMs, s.made > 1u && s.makeMs > 0.0, 9, 2) +
			cell(t.heldMs, t.gameMs > 0.0, 8, 1) + cell(s.busy * 100.0, s.busy >= 0.0, 7, 0) + cell(s.card.clockMHz, s.card.clockMHz >= 0.0, 8, 0) +
			cell(s.card.celsius, s.card.celsius >= 0.0, 6, 0) + cell(s.card.powerPercent, s.card.powerPercent >= 0.0, 7, 0) + cell(s.card.gameMB, s.card.gameMB >= 0.0, 8, 0) +
			cell(s.card.inRamMB, s.card.inRamMB >= 0.0, 8, 0);
		char at[48]{};
		if (times)
			std::snprintf(at, sizeof(at), "   %5.1f - %5.1f", s.from, s.to);
		out += at;
		// It was asked for so many and made others: XeFG on an old driver, or another generator
		if (s.made != s.asked)
		{
			std::snprintf(at, sizeof(at), "   (%ux in fact)", s.made);
			out += at;
		}
		out += '\n';
	};
	const auto name = [](uint32_t multiplier) { return multiplier == 1u ? std::string("off   ") : std::to_string(multiplier) + "x    "; };
	for (const TestRun::Step& s : steps)
		row(name(s.asked), s, true);

	// Both times of each together. What changed from the first to the last is the scene or the card, not the frames
	out += "\nBoth times together\n";
	for (uint32_t multiplier = 1u; multiplier <= 4u; ++multiplier)
	{
		TestRun::Step sum;
		double n = 0.0;
		std::array<double, 6> known{};
		for (const TestRun::Step& s : steps)
		{
			if (s.asked != multiplier)
				continue;
			n += 1.0;
			sum.asked = s.asked;
			sum.made = (std::max)(sum.made, s.made);
			sum.t.frames += s.t.frames;
			for (double Measurements::Table::*const of : { &Measurements::Table::gameMs, &Measurements::Table::shownMs, &Measurements::Table::slowShownMs, &Measurements::Table::latencyMs,
					&Measurements::Table::errorMs, &Measurements::Table::heldMs })
				sum.t.*of += s.t.*of;
			sum.makeMs += s.makeMs;
			const std::array<double, 6> is = { s.busy, s.card.clockMHz, s.card.celsius, s.card.powerPercent, s.card.gameMB, s.card.inRamMB };
			for (size_t i = 0; i < is.size(); ++i)
				known[i] = is[i] < 0.0 || known[i] < 0.0 ? -1.0 : known[i] + is[i];
		}
		if (n == 0.0)
			continue;
		for (double Measurements::Table::*const of : { &Measurements::Table::gameMs, &Measurements::Table::shownMs, &Measurements::Table::slowShownMs, &Measurements::Table::latencyMs,
				&Measurements::Table::errorMs, &Measurements::Table::heldMs })
			sum.t.*of /= n;
		sum.makeMs /= n;
		for (double& v : known)
			v = v < 0.0 ? v : v / n;
		sum.busy = known[0];
		sum.card.clockMHz = known[1];
		sum.card.celsius = known[2];
		sum.card.powerPercent = known[3];
		sum.card.gameMB = known[4];
		sum.card.inRamMB = known[5];
		row(name(multiplier), sum, false);
	}
	if (steps.size() == TestRun::kOrder.size() && steps.front().t.gameMs > 0.0 && steps.back().t.gameMs > 0.0)
	{
		char t[200];
		const double other = (steps.front().t.gameMs / steps.back().t.gameMs - 1.0) * 100.0;
		std::snprintf(t, sizeof(t), "\nWithout generated frames the game was %.1f %% %s at the end than at the beginning%s.\n", std::fabs(other), other >= 0.0 ? "faster" : "slower",
			std::fabs(other) > 10.0 ? ": the scene was another one, so compare with care" : "");
		out += t;
	}
	double same = 0.0;
	for (const TestRun::Step& s : steps)
		same = (std::max)(same, s.same);
	if (same > 0.1)
	{
		out += "\nUp to " + std::to_string(static_cast<int>(same * 100.0 + 0.5)) + " % of the game's pictures were the one before once more: it stood still, or shows each of them more\n"
			"than once. Such a picture gets no frames before it. If it stood still, the test says little: take it again with something that moves.\n";
	}
	out += steps.empty() || steps.front().t.display ? "\nThe times are the display's.\n" : "\nThe display gave no times: they are of the calls that show the frames.\n";
	out += "shown/s: frames on the display. game/s: pictures of the game. 1% low: one frame in a hundred takes longer. uneven: how far the motion is from its\n"
		"place on average. latency: from the game's start of a picture to the display. made: the graphics card, for the generated frames of a picture.\n"
		"held: the game waits for the display's rate. from - to: in frames.csv the test begins with the first line.\n";
	return out;
}

// Without the names in it: what stands behind a folder of users in a path, and the given ones as whole words. For logs in UTF-8
inline std::string WithoutNames(std::string text, const std::vector<std::string>& names)
{
	const auto lower = [](char c) { return static_cast<char>(std::tolower(static_cast<unsigned char>(c))); };
	const auto slash = [](char c) { return c == '\\' || c == '/'; };
	const auto same = [&](size_t at, std::string_view word) {
		if (at + word.size() > text.size())
			return false;
		for (size_t i = 0; i < word.size(); ++i)
			if (lower(text[at + i]) != lower(word[i]))
				return false;
		return true;
	};
	for (const std::string_view folder : { std::string_view("users"), std::string_view("home"), std::string_view("documents and settings") })
		for (size_t at = 1u; at < text.size(); ++at)
		{
			if (!slash(text[at - 1u]) || !same(at, folder))
				continue;
			size_t from = at + folder.size();
			if (from >= text.size() || !slash(text[from]))
				continue;
			while (from < text.size() && slash(text[from])) // twice in what is written as JSON
				++from;
			size_t to = from;
			while (to < text.size() && !slash(text[to]) && std::string_view("\"'\r\n\t<>|*?:;,").find(text[to]) == std::string_view::npos)
				++to;
			if (to > from)
				text.replace(from, to - from, "player");
			at = from;
		}
	const auto letter = [](char c) { return std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '_' || (static_cast<unsigned char>(c) & 0x80u) != 0u; };
	for (const std::string& name : names)
	{
		if (name.size() < 3u) // would hit half of the log
			continue;
		for (size_t at = 0u; at + name.size() <= text.size();)
		{
			const size_t to = at + name.size();
			if (same(at, name) && (at == 0u || !letter(text[at - 1u])) && (to == text.size() || !letter(text[to])))
			{
				text.replace(at, name.size(), "player");
				at += 6u;
			}
			else
				++at;
		}
	}
	return text;
}

// A zip, as every system opens it: deflate with the fixed codes, which is enough for tables and logs (a fifth of their size or less)
class Zip
{
public:
	void Add(const std::string& name, const std::string& data)
	{
		const std::string packed = Deflate(data);
		const bool pack = packed.size() < data.size();
		const std::string& body = pack ? packed : data;
		Entry e{ name, Crc(data), static_cast<uint32_t>(body.size()), static_cast<uint32_t>(data.size()), static_cast<uint32_t>(bytes.size()), static_cast<uint16_t>(pack ? 8u : 0u) };
		Four(bytes, 0x04034B50u);
		Shared(bytes, e);
		Two(bytes, 0u); // nothing more
		bytes += name;
		bytes += body;
		entries.push_back(std::move(e));
	}
	std::string Finish()
	{
		const uint32_t at = static_cast<uint32_t>(bytes.size());
		for (const Entry& e : entries)
		{
			Four(bytes, 0x02014B50u);
			Two(bytes, 20u);
			Shared(bytes, e);
			Two(bytes, 0u); // nothing more, no comment, the first disk, a file as any other
			Two(bytes, 0u);
			Two(bytes, 0u);
			Two(bytes, 0u);
			Four(bytes, 0u);
			Four(bytes, e.at);
			bytes += e.name;
		}
		const uint32_t size = static_cast<uint32_t>(bytes.size()) - at;
		Four(bytes, 0x06054B50u);
		Two(bytes, 0u);
		Two(bytes, 0u);
		Two(bytes, static_cast<uint16_t>(entries.size()));
		Two(bytes, static_cast<uint16_t>(entries.size()));
		Four(bytes, size);
		Four(bytes, at);
		Two(bytes, 0u);
		return std::move(bytes);
	}

	static uint32_t Crc(const std::string& data) noexcept
	{
		static const auto table = [] {
			std::array<uint32_t, 256> t{};
			for (uint32_t i = 0; i < 256u; ++i)
			{
				uint32_t c = i;
				for (int k = 0; k < 8; ++k)
					c = c & 1u ? 0xEDB88320u ^ c >> 1u : c >> 1u;
				t[i] = c;
			}
			return t;
		}();
		uint32_t c = ~0u;
		for (const char ch : data)
			c = table[(c ^ static_cast<uint8_t>(ch)) & 255u] ^ c >> 8u;
		return ~c;
	}

	// RFC 1951, one block with the fixed codes
	static std::string Deflate(const std::string& in)
	{
		std::string out;
		uint64_t kept = 0u;
		uint32_t bits = 0u;
		const auto put = [&](uint32_t value, uint32_t count) { // the lowest bit first
			kept |= static_cast<uint64_t>(value) << bits;
			for (bits += count; bits >= 8u; bits -= 8u, kept >>= 8u)
				out += static_cast<char>(kept & 255u);
		};
		const auto code = [&](uint32_t value, uint32_t count) { // the highest first, as codes are
			uint32_t turned = 0u;
			for (uint32_t i = 0; i < count; ++i)
				turned |= (value >> i & 1u) << (count - 1u - i);
			put(turned, count);
		};
		const auto symbol = [&](uint32_t s) {
			if (s < 144u) code(0x30u + s, 8u);
			else if (s < 256u) code(0x190u + s - 144u, 9u);
			else if (s < 280u) code(s - 256u, 7u);
			else code(0xC0u + s - 280u, 8u);
		};
		// A length or a distance: which of the groups it's in, whose first ones these are, and how far into it. e bits say that
		const auto group = [](uint32_t v, uint32_t perStep, uint32_t& index, uint32_t& extra, uint32_t& e) {
			uint32_t first = 0u, i = 0u;
			for (;; ++i)
			{
				e = i < 2u * perStep ? 0u : i / perStep - 1u;
				if (v < first + (1u << e))
					break;
				first += 1u << e;
			}
			index = i;
			extra = v - first;
		};
		const auto* const p = reinterpret_cast<const uint8_t*>(in.data());
		const uint32_t n = static_cast<uint32_t>(in.size());
		constexpr uint32_t kWindow = 32768u, kNone = ~0u;
		std::vector<uint32_t> head(1u << 15u, kNone), before(kWindow, kNone);
		const auto hash = [&](uint32_t at) { return ((p[at] | p[at + 1u] << 8u | p[at + 2u] << 16u) * 0x9E3779B1u) >> 17u; };
		const auto know = [&](uint32_t at) {
			if (at + 3u > n)
				return;
			uint32_t& h = head[hash(at)];
			before[at % kWindow] = h;
			h = at;
		};
		put(1u, 1u); // the last block
		put(1u, 2u); // by the fixed codes
		for (uint32_t at = 0u; at < n;)
		{
			uint32_t length = 0u, distance = 0u;
			if (at + 3u <= n)
			{
				const uint32_t most = (std::min)(n - at, 258u);
				uint32_t from = head[hash(at)];
				for (uint32_t looks = 0u; looks < 48u && from != kNone && at - from <= kWindow - 1u; ++looks)
				{
					uint32_t l = 0u;
					while (l < most && p[from + l] == p[at + l])
						++l;
					if (l > length)
					{
						length = l;
						distance = at - from;
						if (l == most)
							break;
					}
					const uint32_t next = before[from % kWindow];
					if (next == kNone || next >= from)
						break;
					from = next;
				}
			}
			if (length < 4u)
			{
				symbol(p[at]);
				know(at++);
				continue;
			}
			uint32_t index = 0u, extra = 0u, e = 0u;
			if (length == 258u)
				symbol(285u);
			else
			{
				group(length - 3u, 4u, index, extra, e);
				symbol(257u + index);
				put(extra, e);
			}
			group(distance - 1u, 2u, index, extra, e);
			code(index, 5u);
			put(extra, e);
			for (uint32_t i = 0; i < length; ++i)
				know(at + i);
			at += length;
		}
		symbol(256u);
		if (bits != 0u)
			out += static_cast<char>(kept & 255u);
		return out;
	}

private:
	struct Entry
	{
		std::string name;
		uint32_t crc, packed, size, at;
		uint16_t method;
	};
	static void Two(std::string& to, uint32_t v)
	{
		to += static_cast<char>(v & 255u);
		to += static_cast<char>(v >> 8u & 255u);
	}
	static void Four(std::string& to, uint32_t v)
	{
		Two(to, v & 0xFFFFu);
		Two(to, v >> 16u);
	}
	static void Shared(std::string& to, const Entry& e) // of both headers
	{
		Two(to, 20u);
		Two(to, 0x0800u); // names in UTF-8
		Two(to, e.method);
		Two(to, 0u); // midnight of 1/1/1980: when it was is in the report
		Two(to, 0x0021u);
		Four(to, e.crc);
		Four(to, e.packed);
		Four(to, e.size);
		Two(to, static_cast<uint32_t>(e.name.size()));
	}

	std::string bytes;
	std::vector<Entry> entries;
};

} // namespace xemfg_standalone
