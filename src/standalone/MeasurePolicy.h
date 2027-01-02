#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// The arithmetic behind "Measurements" and "Test the latency": which times belong to a frame, what is told about them, and the lines of the
// file. Nothing of Windows in here, so tests/standalone/pacer_test.cpp can go through it.
//
// The columns have the names and the meaning of PresentMon's (2.x, --v2_metrics; README-ConsoleApplication.md there), so whatever reads its
// files reads these. PresentMon watches Windows from outside and has to be allowed to; here is what the two ends know by themselves, and a
// column nobody here can know says NA. Where the two differ in what they can see:
// - An application's frame starts where its last call that shows a picture came back, as PresentMon has it.
// - A generated frame's place in the game's time is known, not guessed: AnimationError is what is left between that and the display.

#include "../Timing/CardPolicy.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <string>
#include <vector>

namespace xemfg_standalone
{

// A picture of the game. Times in ticks, 0 where one isn't known
struct GamePicture
{
	uint64_t number = 0u;
	uint32_t calls = 0u; // how many pictures the game has shown so far, this one among them: some never get to the host
	int64_t began = 0;   // the call before this one came back, the processor is at this picture from there on
	int64_t called = 0;  // the game calls to show it
	int64_t drawn = 0;   // the graphics card is through with it
	int64_t held = 0;    // of the time in the call: for the display's rate (Limiter)
};

// A frame that was handed to the display
struct ShownFrame
{
	uint64_t picture = 0u; // the newer one of the two it is between, or the one that it is
	bool generated = false;
	bool last = false;     // of this picture's
	int64_t moment = 0;    // of the game's time, that it shows
	int64_t shown = 0;     // our call to show it
	uint32_t present = 0u; // DXGI's number for that call, as in DXGI_FRAME_STATISTICS::PresentCount. 0: not known
	int64_t displayed = 0; // on the display. 0: not known, or never
};

// From DXGI_FRAME_STATISTICS to the moment a frame got to the display. It tells about the last one only, so the ones between two answers are
// filled in where there was one to every refresh
class DisplayTimes
{
public:
	// Of the last present that got there: its number, its refresh, and the last refresh with its time. ticksPerRefresh: 0 when it isn't known
	template <class Tell> // void(uint32_t present, int64_t at)
	void Next(uint32_t present, uint32_t refresh, uint32_t lastRefresh, int64_t lastAt, double ticksPerRefresh, const Tell& tell)
	{
		if (present == 0u || lastAt == 0 || present == lastPresent)
			return;
		const auto since = static_cast<int32_t>(lastRefresh - refresh);
		if (since < 0 || (since > 0 && !(ticksPerRefresh > 0.0)))
			return;
		const int64_t at = lastAt - static_cast<int64_t>(ticksPerRefresh * since);
		const uint32_t presents = present - lastPresent, refreshes = refresh - lastOn;
		if (lastPresent != 0u && presents > 1u && presents == refreshes && presents <= 8u && at > before)
			for (uint32_t i = 1u; i < presents; ++i)
				tell(lastPresent + i, before + (at - before) * static_cast<int64_t>(i) / static_cast<int64_t>(presents));
		tell(present, at);
		lastPresent = present;
		lastOn = refresh;
		before = at;
	}
	void Reset() noexcept { *this = {}; }

private:
	uint32_t lastPresent = 0u, lastOn = 0u;
	int64_t before = 0;
};

// The middle and the slow end of the last values
class Spread
{
public:
	explicit Spread(size_t kept = kUsual) noexcept : most(kept) {}
	void Add(double v)
	{
		if (!std::isfinite(v))
			return;
		if (values.size() < most)
			values.push_back(v);
		else
			values[next] = v;
		next = (next + 1u) % most;
	}
	size_t Count() const noexcept { return values.size(); }
	double Mean() const noexcept
	{
		double sum = 0.0;
		for (double v : values)
			sum += v;
		return values.empty() ? 0.0 : sum / static_cast<double>(values.size());
	}
	double At(double share) const // 0.99: only one in a hundred is above it
	{
		if (values.empty())
			return 0.0;
		std::vector<double> sorted = values;
		const size_t i = (std::min)(sorted.size() - 1u, static_cast<size_t>(share * static_cast<double>(sorted.size())));
		std::nth_element(sorted.begin(), sorted.begin() + static_cast<ptrdiff_t>(i), sorted.end());
		return sorted[i];
	}

	static constexpr size_t kUsual = 600u;

private:
	std::vector<double> values;
	size_t most, next = 0u;
};

struct MeasureSource // what is the same in every line
{
	std::string application = "game.exe";
	uint32_t process = 0u;
	uint64_t chain = 0u;
	bool vsync = false;
	xefg_card::Reading card; // the last one: it is asked once a second
};

class Measurements
{
public:
	explicit Measurements(int64_t ticksPerSecond) noexcept : toMs(1000.0 / static_cast<double>(ticksPerSecond > 0 ? ticksPerSecond : 1)) {}

	// In this order: the picture before the frames that show it
	void Picture(const GamePicture& p)
	{
		if (!pictures.empty())
		{
			Known& before = pictures.back();
			// Its call came back where this one began, if no other picture was between them
			if (p.began > before.p.called && before.p.called != 0 && p.calls == before.p.calls + 1u)
				before.back = p.began;
			before.over = true;
			if (before.back != 0 && before.p.began != 0)
			{
				frameMs.Add(Ms(before.back - before.p.began));
				busyMs.Add(Ms(before.p.called - before.p.began));
				waitMs.Add(Ms(before.back - before.p.called));
				heldMs.Add(Ms(before.p.held));
			}
		}
		if (p.drawn > p.called)
			drawnMs.Add(Ms(p.drawn - p.called));
		pictures.push_back({ p });
		// The first picture that the game began to work on after the click has it in it
		for (auto click = clicks.begin(); click != clicks.end();)
			if (const int64_t from = p.began != 0 ? p.began : p.called; from >= *click)
			{
				if (pictures.back().click == 0)
					pictures.back().click = *click;
				click = clicks.erase(click);
			}
			else
				++click;
		while (pictures.size() > 32u)
			pictures.pop_front();
	}
	void Frame(const ShownFrame& f) { frames.push_back(f); }
	void Displayed(uint32_t present, int64_t at) noexcept
	{
		for (auto i = frames.rbegin(); i != frames.rend(); ++i)
			if (i->present == present)
			{
				i->displayed = at;
				if (at > i->shown)
					toDisplayMs += (Ms(at - i->shown) - toDisplayMs) * (toDisplayMs > 0.0 ? 0.1 : 1.0);
				return;
			}
	}
	void Click(int64_t at)
	{
		if (clicks.size() < 8u)
			clicks.push_back(at);
	}

	// The lines that nothing can be added to any more: the frame after it is on the display and the picture's call is back, or both won't come
	template <class Take> // void(const std::string&)
	void Lines(const MeasureSource& source, const Take& take)
	{
		while (frames.size() > 1u)
		{
			const ShownFrame& f = frames.front();
			const Known* const k = Of(f.picture);
			const bool waits = frames.size() < kPatience;
			if (waits && (f.displayed == 0 || frames[1].displayed == 0 || (!f.generated && k && !k->over)))
				return;
			Line(f, frames[1], k, source, take);
			frames.pop_front();
		}
	}
	static const char* Header() noexcept
	{
		return "Application,ProcessID,SwapChainAddress,PresentRuntime,SyncInterval,PresentFlags,AllowsTearing,PresentMode,FrameType,CPUStartTime,FrameTime,CPUBusy,CPUWait,"
			"GPULatency,GPUTime,GPUBusy,GPUWait,DisplayLatency,DisplayedTime,AnimationError,AnimationTime,ClickToPhotonLatency,MsBetweenPresents,MsRenderPresentLatency,"
			"GPUFrequency,GPUPowerPercent,GPUTemperature,GameMemoryInRamMB"; // the last four aren't PresentMon's: what reads its files goes by the names
	}

	// For the table on the screen, over the last frames
	struct Table
	{
		double gameMs = 0.0, slowMs = 0.0;  // of a picture: usual, and what one in a hundred is above
		double busyMs = 0.0, waitMs = 0.0;  // of that: the processor is at it, and in the call that shows it
		double heldMs = 0.0;                // of the second: kept to the display's rate
		double drawnMs = 0.0;               // until the graphics card is through with it, from the call on
		double shownMs = 0.0, slowShownMs = 0.0; // from frame to frame
		double latencyMs = 0.0;             // from the picture's beginning to the display
		double errorMs = 0.0;               // AnimationError without its sign
		double clickMs = 0.0;
		bool display = false;               // by the display's times, not by the calls
		size_t clicks = 0u, frames = 0u;
	};
	Table Now() const
	{
		Table t;
		t.gameMs = frameMs.Mean();
		t.slowMs = frameMs.At(0.99);
		t.busyMs = busyMs.Mean();
		t.waitMs = waitMs.Mean();
		t.heldMs = heldMs.Mean();
		t.drawnMs = drawnMs.Mean();
		t.shownMs = shownMs.Mean();
		t.slowShownMs = shownMs.At(0.99);
		t.latencyMs = latencyMs.Mean();
		t.errorMs = errorMs.Mean();
		t.clickMs = clickMs.Mean();
		t.clicks = clickMs.Count();
		t.frames = shownMs.Count();
		t.display = byDisplay;
		return t;
	}
	double ToDisplayMs() const noexcept { return toDisplayMs; } // from our call to the display, 0 while it isn't known
	// The table begins anew, over the last `kept` values of each. The lines and what is still waited for go on
	void Restart(size_t kept = Spread::kUsual)
	{
		for (Spread* const s : { &frameMs, &busyMs, &waitMs, &heldMs, &drawnMs, &shownMs, &latencyMs, &errorMs, &clickMs })
			*s = Spread(kept);
	}
	void Reset() noexcept
	{
		const double ms = toMs;
		*this = Measurements(1);
		toMs = ms;
	}

private:
	static constexpr size_t kPatience = 24u; // frames: then what isn't known won't be any more
	struct Known
	{
		GamePicture p;
		int64_t back = 0;  // where the call that showed it came back
		int64_t click = 0; // the one that it is the first with
		bool over = false; // the next picture is here
	};

	double Ms(int64_t ticks) const noexcept { return static_cast<double>(ticks) * toMs; }
	const Known* Of(uint64_t number) const noexcept
	{
		for (const Known& k : pictures)
			if (k.p.number == number)
				return &k;
		return nullptr;
	}

	template <class Take>
	void Line(const ShownFrame& f, const ShownFrame& next, const Known* k, const MeasureSource& source, const Take& take)
	{
		if (start == 0)
			start = k && k->p.began != 0 ? k->p.began : f.moment;
		if (firstMoment == 0)
			firstMoment = f.moment;
		const bool own = !f.generated && k != nullptr, cpu = own && k->p.began != 0, back = cpu && k->back != 0;
		std::string line = source.application;
		const auto text = [&line](const char* t) { line += ','; line += t; };
		const auto number = [&](bool known, double v) {
			char t[48];
			std::snprintf(t, sizeof(t), "%.4f", v);
			text(known ? t : "NA");
		};
		char t[64];
		std::snprintf(t, sizeof(t), "%u,0x%llX,DXGI,%d,0,0,Other", source.process, static_cast<unsigned long long>(source.chain), source.vsync ? 1 : 0);
		text(t);
		text(f.generated ? "Intel XeSS-FG" : "Application");
		number(cpu, k ? Ms(k->p.began - start) : 0.0);
		number(back, back ? Ms(k->back - k->p.began) : 0.0);
		number(cpu, cpu ? Ms(k->p.called - k->p.began) : 0.0);
		number(back, back ? Ms(k->back - k->p.called) : 0.0);
		for (int i = 0; i < 4; ++i)
			text("NA");
		const bool on = f.displayed != 0, onNext = on && next.displayed > f.displayed;
		number(on && cpu, cpu ? Ms(f.displayed - k->p.began) : 0.0);
		number(onNext, Ms(next.displayed - f.displayed));
		const bool error = on && before.displayed != 0 && f.moment > before.moment && f.displayed > before.displayed;
		const double off = Ms((f.moment - before.moment) - (f.displayed - before.displayed));
		number(error, off);
		number(f.moment > firstMoment, Ms(f.moment - firstMoment));
		const bool click = f.last && k && k->click != 0 && on;
		number(click, click ? Ms(f.displayed - k->click) : 0.0);
		number(before.shown != 0, Ms(f.shown - before.shown));
		number(own && k->p.drawn != 0, own ? Ms(k->p.drawn - k->p.called) : 0.0);
		for (const double v : { source.card.clockMHz, source.card.powerPercent, source.card.celsius, source.card.inRamMB })
			number(v >= 0.0, v);
		line += '\n';

		// The same for the table. Without the display's times the calls have to do
		byDisplay = on;
		const int64_t at = on ? f.displayed : f.shown, atBefore = on ? before.displayed : before.shown;
		if (atBefore != 0 && at > atBefore && Ms(at - atBefore) < 250.0)
		{
			shownMs.Add(Ms(at - atBefore));
			if (f.moment > before.moment)
				errorMs.Add(std::fabs(Ms((f.moment - before.moment) - (at - atBefore))));
		}
		if (cpu)
			latencyMs.Add(Ms(at - k->p.began));
		if (f.last && k && k->click != 0)
			clickMs.Add(Ms(at - k->click));
		before = f;
		take(line);
	}

	double toMs, toDisplayMs = 0.0;
	std::deque<Known> pictures;
	std::deque<ShownFrame> frames;
	std::vector<int64_t> clicks;
	ShownFrame before;
	int64_t start = 0, firstMoment = 0;
	bool byDisplay = false;
	Spread frameMs, busyMs, waitMs, heldMs, drawnMs, shownMs, latencyMs, errorMs, clickMs;
};

// The share of its time that the busiest part of a graphics card works, by how long each of them has run since ever. One that doesn't answer any more
// or starts over, as after a reset, or that says it ran for longer than there was time: then it isn't known, which isn't the same as idle
class EngineLoad
{
public:
	static constexpr uint32_t kEngines = 32u;
	static constexpr uint64_t kSilent = ~uint64_t(0);

	// ran: in 100 ns, kSilent for one that doesn't answer. at: when that was. Below 0 while it isn't known
	double Next(const std::array<uint64_t, kEngines>& ran, int64_t at, int64_t ticksPerSecond) noexcept
	{
		uint64_t most = 0u;
		bool known = last != 0 && at > last && ticksPerSecond > 0;
		for (uint32_t i = 0u; i < kEngines; ++i)
		{
			if (before[i] == kSilent && ran[i] == kSilent)
				continue;
			if (before[i] == kSilent || ran[i] == kSilent || ran[i] < before[i])
				known = false;
			else
				most = (std::max)(most, ran[i] - before[i]);
		}
		const double share = known ? static_cast<double>(most) * 1e-7 * static_cast<double>(ticksPerSecond) / static_cast<double>(at - last) : -1.0;
		before = ran;
		last = at;
		return share > 2.0 ? -1.0 : (std::min)(share, 1.0); // a bit over 1 is work that began before the last time
	}

private:
	std::array<uint64_t, kEngines> before = [] { std::array<uint64_t, kEngines> none; none.fill(kSilent); return none; }();
	int64_t last = 0;
};

// What the graphics card says of itself, for the table. busy: 0 to 1, below 0 when it isn't known, as with everything here: then it isn't there.
// others: HoldersText, for when the game lacks memory
inline std::string CardLines(double busy, const xefg_card::Reading& r, const std::string& others = {})
{
	std::string s;
	const auto add = [&s](double v, const char* format) {
		if (v >= 0.0)
			s += (s.empty() ? "" : ", ") + xefg_card::Number(v, format);
	};
	add(busy < 0.0 ? busy : busy * 100.0, "%.0f %%");
	add(r.clockMHz, "%.0f MHz");
	add(r.celsius, "%.0f C");
	add(r.powerPercent, "%.0f %% of its power");
	if (!s.empty())
		s = "Graphics card  " + s + "\n";
	if (r.gameMB >= 0.0)
		s += "   the game has " + xefg_card::Number(r.gameMB, "%.0f") + " MB on it, and may have " + xefg_card::Number(r.gameMayMB, "%.0f") + "\n";
	if (r.slowed != xefg_card::kSlowedUnknown && r.slowed != 0u)
		s += "   its clock is held back: " + xefg_card::SlowedText(r.slowed, ", ") + "\n";
	if (xefg_card::Spills(r.inRamMB))
		s += "   its memory is full: " + xefg_card::Number(r.inRamMB, "%.0f") + " MB of the game went into RAM, which stutters\n";
	if (xefg_card::Spills(r.inRamMB) && !others.empty())
		s += "   also in its memory: " + others + "\n";
	return s;
}

// What keeps the game from being quicker. gpuBusy: the share of its time that the graphics card works, below 0 when it isn't known
enum class HeldBy : uint8_t { Unknown, Display, GraphicsCard, Processor };
inline HeldBy WhatHolds(const Measurements::Table& t, double gpuBusy) noexcept
{
	if (!(t.gameMs > 0.0))
		return HeldBy::Unknown;
	if (t.heldMs > t.gameMs * 0.05)
		return HeldBy::Display;
	if (gpuBusy >= 0.95)
		return HeldBy::GraphicsCard;
	if (t.waitMs < t.gameMs * 0.1)
		return HeldBy::Processor;
	return gpuBusy < 0.0 ? HeldBy::Unknown : gpuBusy > 0.85 ? HeldBy::GraphicsCard : HeldBy::Processor;
}

// How long it takes from the mouse to the display, by moving the mouse and looking when the game's view turns. AMD's Frame Latency Meter (MIT)
// works that way with a picture of the screen; written from the idea. The view's turn is what Frame Warp sees in the motion between two
// pictures, so nothing but the turn counts and grass may wave. It needs a game that is looked around in with the mouse, and a hand that lets go
class LatencyTest
{
public:
	static constexpr int kSamples = 20;
	enum class State : uint8_t { Off, Calm, Turning, Resting, Done, Failed };

	explicit LatencyTest(int64_t ticksPerSecond) noexcept : second(static_cast<double>(ticksPerSecond > 0 ? ticksPerSecond : 1)) {}

	void Start(int64_t now) noexcept
	{
		const double s = second;
		*this = LatencyTest(1);
		second = s;
		state = State::Calm;
		since = now;
	}
	void Stop() noexcept { state = State::Off; }
	bool Running() const noexcept { return state == State::Calm || state == State::Turning || state == State::Resting; }
	State Now() const noexcept { return state; }

	// How far the mouse is to be moved now, in counts. 0: not now. Sent() has to follow when it was
	int Move(int64_t now) noexcept
	{
		if (state == State::Resting && now >= due)
			return direction * counts;
		if (state == State::Turning && Seconds(now - sentAt) > kWait)
		{
			// Nothing was seen: more of it, until it is clear that this game has no view that follows the mouse
			if (counts >= kMostCounts || turns > 0)
				Fail();
			else
			{
				counts *= 2;
				Rest(now);
			}
		}
		else if (state == State::Calm && Seconds(now - since) > kCalmWait)
			Fail();
		return 0;
	}
	void Sent(int64_t now) noexcept
	{
		sentAt = now;
		direction = -direction;
		state = State::Turning;
	}

	// The first frame of every picture, when it is handed to the display. turn: how far the view is from where it was in the picture before, in
	// radians. known: that could be seen. called: when the game showed the picture
	void Frame(double turn, bool known, int64_t called, int64_t at)
	{
		if (!Running() || !known)
			return;
		turn = std::fabs(turn);
		if (state == State::Turning)
		{
			if (called < sentAt || turn < (std::max)(kLeast, noise * 4.0))
				return;
			++turns;
			ms.push_back(Seconds(at - sentAt) * 1000.0);
			game.push_back(Seconds(called - sentAt) * 1000.0);
			if (turns >= kSamples)
				state = State::Done;
			else
				Rest(at);
			calm = 0;
			return;
		}
		// The view has to stand still first, and what it does then is the noise
		if (turn > kCalm)
		{
			calm = 0;
			if (state == State::Resting)
				due = (std::max)(due, at + Ticks(kRest));
			return;
		}
		noise = calm == 0 && state == State::Calm ? turn : (std::max)(noise * 0.98, turn);
		if (++calm >= kCalmPictures && state == State::Calm)
			Rest(at);
	}

	// Milliseconds from the mouse to the first frame with it, and to the game's call that shows the picture
	struct Result
	{
		double mean = 0.0, least = 0.0, most = 0.0, game = 0.0;
		int samples = 0;
	};
	Result Get() const
	{
		Result r;
		r.samples = static_cast<int>(ms.size());
		if (ms.empty())
			return r;
		r.least = *std::min_element(ms.begin(), ms.end());
		r.most = *std::max_element(ms.begin(), ms.end());
		for (size_t i = 0u; i < ms.size(); ++i)
		{
			r.mean += ms[i] / static_cast<double>(ms.size());
			r.game += game[i] / static_cast<double>(ms.size());
		}
		return r;
	}

private:
	static constexpr double kLeast = 0.004, kCalm = 0.002; // radians
	static constexpr double kWait = 1.0, kCalmWait = 20.0, kRest = 0.15; // seconds
	static constexpr int kCalmPictures = 12, kMostCounts = 640;

	double Seconds(int64_t ticks) const noexcept { return static_cast<double>(ticks) / second; }
	int64_t Ticks(double seconds) const noexcept { return static_cast<int64_t>(seconds * second); }
	void Rest(int64_t now) noexcept
	{
		// Never in step with the game's pictures, or the same part of the way would be measured every time
		random = random * 1664525u + 1013904223u;
		due = now + Ticks(kRest + 0.1 * static_cast<double>((random >> 16) & 1023u) / 1023.0);
		state = State::Resting;
	}
	void Fail() noexcept { state = State::Failed; }

	double second, noise = 0.0;
	State state = State::Off;
	int counts = 40, direction = 1, turns = 0, calm = 0;
	int64_t since = 0, sentAt = 0, due = 0;
	uint32_t random = 1u;
	std::vector<double> ms, game;
};

} // namespace xemfg_standalone
