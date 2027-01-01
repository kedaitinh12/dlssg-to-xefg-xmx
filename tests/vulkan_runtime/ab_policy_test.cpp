// SPDX-License-Identifier: GPL-3.0-or-later
//
// Linux unit tests for src/Timing/AbPolicy.h (v17r56a):
//   - dlssg_to_xefg_ab.txt parsing (directives, malformed lines, unknown keys, route=bridge restart-only, <2 sets)
//   - ABBA round ordering
//   - Pair-boundary discipline (never switches mid-pair across frames 1..N)
//   - Delay, warmup, not_ready handling, and end-of-round CSV flush
//   - 16-real-frame ring SlotIndex / StampIndex bounds & collision freedom
//   - WriteBufferImmediate stamp verification vs ring-distance fallback
//   - Summary & passes CSV formatting
//   - M1-C: how evenly the frames come out (CadencePolicy.h, with the cases tools/present_cadence.py reads too)

#include "Timing/AbPolicy.h"

#include <cstdio>
#include <fstream>
#include <random>
#include <set>
#include <string>
#include <vector>

static int gChecks = 0;
static int gFailures = 0;

#define CHECK(expr) do { \
	++gChecks; \
	if (!(expr)) { \
		++gFailures; \
		std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr); \
	} \
} while (0)

// The cases of cadence_cases.txt: the same numbers as tools/present_cadence.py --check
static void TestCadenceCases(const char* path)
{
	std::ifstream in(path);
	CHECK(in.is_open());
	std::string line;
	uint32_t cases = 0u;
	while (std::getline(in, line))
	{
		line = line.substr(0, line.find('#'));
		const size_t a = line.find('|');
		const size_t b = line.rfind('|');
		if (a == std::string::npos || b <= a)
			continue;
		const uint32_t mult = static_cast<uint32_t>(std::stoul(line.substr(0, a)));
		std::istringstream ms(line.substr(a + 1u, b - a - 1u));
		std::istringstream want(line.substr(b + 1u));
		std::vector<xefg_cadence::Present> presents;
		double at = 1000.0;
		presents.push_back({ static_cast<uint64_t>(at * 1e6 + 0.5), -1, mult, false });
		for (double d = 0.0; ms >> d;)
		{
			at += d;
			presents.push_back({ static_cast<uint64_t>(at * 1e6 + 0.5), -1, mult, false });
		}
		const auto c = xefg_cadence::Measure(presents, mult);
		double uneven = 0.0, used = 0.0, p50 = 0.0, p95 = 0.0, p99 = 0.0;
		CHECK(static_cast<bool>(want >> uneven >> used >> p50 >> p95 >> p99));
		// The clock counts in ns, the cases have 0.0001 ms: the times come out exact, the percentiles between two of them nearly
		CHECK(std::fabs(c.unevenPct - uneven) <= 1e-6);
		CHECK(static_cast<double>(c.used) == used);
		CHECK(std::fabs(xefg_ab::PercentileMs(c.ms, 0.50) - p50) <= 1e-6);
		CHECK(std::fabs(xefg_ab::PercentileMs(c.ms, 0.95) - p95) <= 1e-6);
		CHECK(std::fabs(xefg_ab::PercentileMs(c.ms, 0.99) - p99) <= 1e-6);
		CHECK(c.phase.empty());
		++cases;
	}
	CHECK(cases >= 11u);
}

// A whole M1 run with the Presents that a route gives between two real frames. pattern(on, k): ms before the k-th of 4.
template <typename Pattern, typename Tweak>
static xefg_ab::FeatureResult RunWithPresents(Pattern pattern, Tweak tweak)
{
	xefg_ab::FeatureMeasure fm;
	fm.Start({ { "overlap", false, "", "" } }, 0u, false);
	double ms = 1000.0;
	bool on = true;
	for (uint32_t i = 0; i < 2000u && fm.IsRunning(); ++i)
	{
		xefg_ab::FeatureFrameInfo info{};
		info.realFrameId = i + 1u;
		info.mult = 4u;
		info.width = 1920u;
		info.height = 1080u;
		tweak(i, info);
		const auto step = fm.OnRealFrame(static_cast<uint64_t>(ms * 1e6 + 0.5), info);
		on = !step.suspendActiveFeature;
		for (uint32_t k = 0; k < 4u; ++k)
		{
			ms += pattern(on, k, i);
			xefg_cadence::Present p{ static_cast<uint64_t>(ms * 1e6 + 0.5), static_cast<int32_t>(k), 4u, false };
			tweak(i, k, p);
			if (p.mult != 0u)
				fm.OnPresent(p);
		}
	}
	CHECK(!fm.IsRunning());
	CHECK(fm.Results().size() == 1u);
	return fm.Results().empty() ? xefg_ab::FeatureResult{} : fm.Results()[0];
}

struct NoTweak
{
	void operator()(uint32_t, xefg_ab::FeatureFrameInfo&) const {}
	void operator()(uint32_t, uint32_t, xefg_cadence::Present&) const {}
};

// What the graphics card says of itself, one reading in a while as Windows is asked once a second
static void TestCard()
{
	using namespace xefg_card;
	// Nothing and nonsense aren't 0
	CHECK(Megahertz(0u) == kUnknown && Megahertz(2'715'000'000ull) == 2715.0 && Megahertz(~0ull) == kUnknown);
	CHECK(Percent(0u) == kUnknown && std::fabs(Percent(987u) - 98.7) < 1e-9 && Percent(60000u) == kUnknown);
	CHECK(Celsius(0u) == kUnknown && std::fabs(Celsius(715u) - 71.5) < 1e-9 && Celsius(0xFFFFFFFFu) == kUnknown);
	CHECK(Megabytes(0u) == 0.0 && Megabytes(3ull << 30) == 3072.0 && Megabytes(~0ull) == kUnknown); // no memory at all is an answer
	CHECK(Number(kUnknown, "%.0f") == "unknown" && Number(0.0, "%.0f") == "0");
	// And while a game runs: once when it begins, again at twice as much, and when it has been over for a while
	{
		SpillWatch w;
		using Says = SpillWatch::Says;
		CHECK(w.Add(kUnknown) == Says::Nothing && w.Add(10.0) == Says::Nothing && w.Add(300.0) == Says::Off && w.Add(500.0) == Says::Nothing && w.Add(700.0) == Says::Off);
		for (int i = 0; i < 4; ++i)
			CHECK(w.Add(0.0) == Says::Nothing);
		CHECK(w.Add(90.0) == Says::Nothing); // not over yet
		for (int i = 0; i < 4; ++i)
			CHECK(w.Add(0.0) == Says::Nothing);
		CHECK(w.Add(0.0) == Says::Back && w.Add(0.0) == Says::Nothing && w.Add(70.0) == Says::Off);
	}
	// What Windows has left for programs: not for a moment, once, and again only after there was room
	{
		PromiseWatch w;
		using Says = PromiseWatch::Says;
		const auto left = [](double mb, double all = 24576.0) { return Promise{ 16384.0, all, mb }; };
		CHECK(w.Add({}) == Says::Nothing && w.Add(left(9000.0)) == Says::Nothing && w.Add(left(700.0)) == Says::Nothing && w.Add(left(5000.0)) == Says::Nothing);
		CHECK(w.Add(left(700.0)) == Says::Nothing && w.Add(left(600.0)) == Says::Short && w.Add(left(100.0)) == Says::Nothing && w.Add(left(1500.0)) == Says::Nothing);
		for (int i = 0; i < 4; ++i)
			CHECK(w.Add(left(4000.0)) == Says::Nothing);
		CHECK(w.Add(left(4000.0)) == Says::Enough && w.Add(left(4000.0)) == Says::Nothing);
		int told = 0;
		for (int i = 0; i < 400; ++i)
			told += w.Add(left(i / 8 % 2 ? 9000.0 : 300.0)) == Says::Short;
		CHECK(told == 9); // ten in a run
		PromiseWatch large; // of much, a twentieth would be a lot
		CHECK(large.Add(left(3000.0, 131072.0)) == Says::Nothing && large.Add(left(3000.0, 131072.0)) == Says::Nothing);
		CHECK(large.Add(left(1500.0, 131072.0)) == Says::Nothing && large.Add(left(1500.0, 131072.0)) == Says::Short);
	}
	CHECK(Overlap(100.0, 160.0, 90.0, 104.0) == 4.0 && Overlap(100.0, 160.0, 120.0, 123.0) == 3.0 && Overlap(100.0, 160.0, 150.0, 1e300) == 10.0);
	CHECK(Overlap(100.0, 160.0, 20.0, 24.0) == 0.0 && Overlap(100.0, 160.0, 161.0, 170.0) == 0.0 && Overlap(100.0, 160.0, 120.0, 24.0) == 0.0);
	CHECK(!Spills(kUnknown) && !Spills(12.0) && Spills(700.0));
	CHECK(SlowedText(kSlowedUnknown, "+") == "unknown" && SlowedText(SlowedBy(0u), "+") == "no" && SlowedText(SlowedBy(0x1u), "+") == "no"); // idle
	CHECK(SlowedText(SlowedBy(0x4u), "+") == "power" && SlowedText(SlowedBy(0x8u | 0x40u), "+") == "heat" && SlowedText(SlowedBy(0x4u | 0x20u), "+") == "power+heat");
	CHECK(SlowedText(SlowedBy(0x8u), "+") == "hardware" && SlowedText(SlowedBy(0x80u), "+") == "hardware" && SlowedText(SlowedBy(0x2u), "+") == "user");
	CHECK(!NvmlIsOver(0) && !NvmlIsOver(3) && NvmlIsOver(1) && NvmlIsOver(9) && NvmlIsOver(15));

	// A run with a reading every `every` frames, 2 ms quicker with the feature on
	const auto run = [](uint32_t every, double clockOff, double clockOn, double inRam) {
		xefg_ab::FeatureMeasure fm;
		fm.Start({ { "overlap", false, "", "" } }, 0u, false);
		double ms = 1000.0;
		bool on = true;
		for (uint32_t i = 0; i < 2000u && fm.IsRunning(); ++i)
		{
			xefg_ab::FeatureFrameInfo info{};
			info.realFrameId = i + 1u;
			info.mult = 2u;
			info.width = 1920u;
			info.height = 1080u;
			on = !fm.OnRealFrame(static_cast<uint64_t>(ms * 1e6 + 0.5), info).suspendActiveFeature;
			if (every != 0u && i % every == 0u)
			{
				Reading r;
				r.clockMHz = on ? clockOn : clockOff;
				r.powerPercent = on ? 90.0 : 97.0;
				r.celsius = 70.0;
				r.slowed = on ? 0u : static_cast<uint32_t>(kSlowedByPower);
				r.inRamMB = inRam;
				fm.OnCard(r);
			}
			ms += on ? 12.0 : 14.0;
		}
		CHECK(fm.Results().size() == 1u);
		return fm.Results().empty() ? xefg_ab::FeatureResult{} : fm.Results()[0];
	};
	const auto has = [](const xefg_ab::FeatureResult& r, const char* text) { return (xefg_ab::FormatFeatureResultLine(r) + xefg_ab::FormatFeatureCardLine(r)).find(text) != std::string::npos; };
	{
		const auto r = run(7u, 2700.0, 2720.0, 0.0);
		CHECK(r.Clocks() == Clocks::Same && std::string(FeatureVerdict(r)) == "faster");
		CHECK(r.cardOff.clock.count >= 10u && r.cardOn.clock.count >= 10u);
		CHECK(std::fabs(r.cardOff.clock.Now() - 2700.0) < 1e-6 && std::fabs(r.cardOn.clock.Now() - 2720.0) < 1e-6); // never the other side's
		CHECK(has(r, " clocks=same clock_mhz_off=2700 clock_mhz_on=2720 power_pct_off=97.0 power_pct_on=90.0 temp_c_off=70.0 temp_c_on=70.0 in_ram_mb_off=0 in_ram_mb_on=0 "
			"held_back_off=power held_back_on=no\n"));
	}
	{
		const auto r = run(7u, 2700.0, 2600.0, 900.0); // 3.7 % apart
		CHECK(r.Clocks() == Clocks::Differ && std::string(FeatureVerdict(r)) == "not sure, the graphics card's clock changed");
		CHECK(has(r, " verdict=not_sure ") && has(r, " clocks=differ ") && has(r, " in_ram_mb_off=900 "));
	}
	{
		const auto r = run(0u, 0.0, 0.0, 0.0); // a card that says nothing: the times stand as they always did
		CHECK(r.Clocks() == Clocks::Unknown && std::string(FeatureVerdict(r)) == "faster");
		CHECK(has(r, " clocks=unknown clock_mhz_off=unknown clock_mhz_on=unknown power_pct_off=unknown ") && has(r, " in_ram_mb_on=unknown held_back_off=unknown held_back_on=unknown\n"));
		CHECK(xefg_ab::FormatFeatureCardLine(xefg_ab::FeatureResult{}).empty());
	}
	{
		const auto r = run(7u, kUnknown, 2600.0, kUnknown); // one side only
		CHECK(r.Clocks() == Clocks::Unknown && has(r, " clocks=unknown clock_mhz_off=unknown clock_mhz_on=2600 "));
	}
	{
		Side a, b;
		a.Add(Reading{ .clockMHz = 2000.0 });
		b.Add(Reading{ .clockMHz = 1000.0 });
		CHECK(Compare(a, b) == Clocks::Unknown); // one reading each is chance
		a.Add(a);
		b.Add(b);
		CHECK(Compare(a, b) == Clocks::Differ && a.clock.Now() == 2000.0);
	}
}

static void TestCadenceInMeasure()
{
	using namespace xefg_ab;
	// On is faster, and one frame of each four comes late with the next right behind it
	const auto rough = [](bool on, uint32_t k, uint32_t) {
		constexpr double kOn[4]{ 6.0, 1.0, 2.5, 2.5 };
		return on ? kOn[k] : 3.5;
	};
	{
		const auto r = RunWithPresents(rough, NoTweak{});
		CHECK(r.status == "ok" && r.pairs == 16u);
		CHECK(std::fabs(r.offMs - 14.0) < 0.01 && std::fabs(r.onMs - 12.0) < 0.01);
		CHECK(r.outState == "ok" && r.outPairs == 16u);
		CHECK(r.unevenOff < 0.01);
		CHECK(std::fabs(r.unevenOn - 100.0 * (3.0 + 2.0 + 0.5 + 0.5) / 12.0) < 0.01);
		CHECK(r.phaseOff.size() == 4u && std::fabs(r.phaseOff[2] - 1.0) < 1e-3);
		CHECK(r.phaseOn.size() == 4u && std::fabs(r.phaseOn[0] - 2.0) < 1e-3 && std::fabs(r.phaseOn[1] - 1.0 / 3.0) < 1e-3);
		CHECK(std::fabs(r.outOnMs[0] - 2.5) < 1e-6 && std::fabs(r.outOnMs[2] - 6.0) < 1e-6);
		CHECK(std::string(FeatureVerdict(r)) == "faster");
		CHECK(FeaturePaceToken(r) && std::string(FeaturePaceToken(r)) == "rougher");
		CHECK(std::string(FeaturePaceText(r)) == ", higher FPS but less even frames");
		const std::string line = FormatFeatureResultLine(r);
		CHECK(line.find(" verdict=faster fps_cap=0 out=ok uneven_off=0.0 uneven_on=50.0 ") != std::string::npos);
		CHECK(line.find(" phase_on=2.00/0.33/0.83/0.83 pace=rougher\n") != std::string::npos);

		// The line to paste
		FeatureResult skipped{}, capped = r;
		skipped.name = "sharp_hud";
		skipped.status = "skipped";
		skipped.reason = "off";
		CHECK(FormatFeatureShareLine("b", "card", "1.2", "vulkan", 4u, 2560u, 1440u, {}).empty());
		CHECK(FormatFeatureShareLine("b", "card", "1.2", "vulkan", 4u, 2560u, 1440u, { skipped }).empty());
		char want[256]{};
		std::snprintf(want, sizeof(want), "dlssg-to-xefg-xmx b | card one, driver unknown | dlssg_d3d12 2560x1440 4x, 12.0 ms a real frame | %s -2.00 ms (+/- %.2f) "
			"faster, higher FPS but less even frames | not measured: sharp_hud, sharp_hud", r.name.c_str(), r.stderrMs);
		CHECK(!r.hasGpu && FormatFeatureShareLine("b", "card\none", "", "dlssg_d3d12", 4u, 2560u, 1440u, { skipped, r, skipped }) == want);
		capped.possibleFpsCap = true;
		capped.hasGpu = true;
		capped.gpuDeltaMs = -0.256;
		capped.cardOn.inRamMB = 900.0;
		const std::string doubtful = FormatFeatureShareLine("b", "card", "1.2", "vulkan", 4u, 2560u, 1440u, { r, capped });
		CHECK(doubtful.find(", GPU -0.26) faster") != std::string::npos);
		CHECK(doubtful.ends_with(" | possible FPS cap | the card's memory was full"));
	}
	// Off is the rough one: smoother
	{
		const auto r = RunWithPresents([&](bool on, uint32_t k, uint32_t i) { return rough(!on, k, i); }, NoTweak{});
		CHECK(FeaturePaceToken(r) && std::string(FeaturePaceToken(r)) == "smoother");
	}
	// Nobody tells about the Presents, or the driver spaces them out: every other number stays the same, and no word on the pace
	{
		struct Hide : NoTweak
		{
			using NoTweak::operator();
			void operator()(uint32_t, uint32_t, xefg_cadence::Present& p) const { p.mult = 0u; }
		};
		struct Metered : NoTweak
		{
			using NoTweak::operator();
			void operator()(uint32_t, uint32_t, xefg_cadence::Present& p) const { p.metered = true; }
		};
		const auto seen = RunWithPresents(rough, NoTweak{});
		const auto hidden = RunWithPresents(rough, Hide{});
		const auto metered = RunWithPresents(rough, Metered{});
		CHECK(hidden.outState == "not_observed" && metered.outState == "metered");
		for (const auto* r : { &hidden, &metered })
		{
			CHECK(r->offMs == seen.offMs && r->onMs == seen.onMs && r->deltaMs == seen.deltaMs && r->stderrMs == seen.stderrMs);
			CHECK(!FeaturePaceToken(*r) && std::string(FeaturePaceText(*r)).empty());
			CHECK(FormatFeatureResultLine(*r).find("pace=") == std::string::npos);
		}
		CHECK(FormatFeatureResultLine(hidden).find(" out=not_observed\n") != std::string::npos);
	}
	// A reset in a block, a Present that got lost, a stall and a change of multiplier for a moment: the rest still counts
	{
		struct Trouble
		{
			void operator()(uint32_t i, FeatureFrameInfo& info) const { info.resetHistory = i == 30u || i == 47u; }
			void operator()(uint32_t i, uint32_t k, xefg_cadence::Present& p) const
			{
				if (i == 90u && k == 2u)
					p.mult = 0u;
				if (i >= 130u && i < 136u) // Longer than a warm-up: at least one block has two of them
					p.mult = 3u;
			}
		};
		const auto stall = [&](bool on, uint32_t k, uint32_t i) { return i == 111u && k == 1u ? 180.0 : rough(on, k, i); };
		const auto r = RunWithPresents(stall, Trouble{});
		CHECK(r.status == "ok" && r.pairs == 16u && r.outState == "ok");
		CHECK(r.outPairs >= 14u && r.outPairs < 16u); // Without the pairs with two multipliers in them
		CHECK(std::fabs(r.unevenOn - 50.0) < 2.0 && r.unevenOff < 2.0);
		CHECK(FeaturePaceToken(r) && std::string(FeaturePaceToken(r)) == "rougher");
	}
	// Noise without a difference is not called one
	{
		std::mt19937 rng(11u);
		std::normal_distribution<double> noise(3.5, 0.4);
		const auto r = RunWithPresents([&](bool, uint32_t, uint32_t) { return std::max(0.5, noise(rng)); }, NoTweak{});
		CHECK(r.outState == "ok" && r.unevenOff > 3.0);
		CHECK(FeaturePaceToken(r) && std::string(FeaturePaceToken(r)) == "no_measurable_change");
	}
}

int main(int argc, char** argv)
{
	using namespace xefg_ab;

	TestCadenceCases(argc > 1 ? argv[1] : "cadence_cases.txt");
	TestCadenceInMeasure();
	TestCard();

	// 1. Valid config with directives, comments, hot sets, and a restart-only bridge set
	{
		const std::string txt =
			"# comment line\n"
			"frames=120 warmup=24 passes=0 delay=60\n"
			"stock: route=stock,chain=0\n"
			"native_chain: route=native,chain=1\n"
			"dot4: route=dot4,chain=0\n"
			"vk_bridge: route=bridge,chain=0\n";
		const auto cfg = ParseAbConfig(txt);
		CHECK(cfg.valid);
		CHECK(cfg.frames == 120u);
		CHECK(cfg.warmup == 24u);
		CHECK(cfg.delay == 60u);
		CHECK(!cfg.passes);
		CHECK(cfg.parseErrors == 0u);
		CHECK(cfg.hotSets.size() == 3u);
		CHECK(cfg.hotSets[0].name == "stock" && cfg.hotSets[0].route == AbRoute::Stock && !cfg.hotSets[0].chain);
		CHECK(cfg.hotSets[1].name == "native_chain" && cfg.hotSets[1].route == AbRoute::Native && cfg.hotSets[1].chain);
		CHECK(cfg.hotSets[2].name == "dot4" && cfg.hotSets[2].route == AbRoute::Dot4 && !cfg.hotSets[2].chain);
		CHECK(cfg.skippedRestartOnly.size() == 1u && cfg.skippedRestartOnly[0] == "vk_bridge");
	}

	// 2. Parse errors, unknown keys, malformed lines, and <2 hot sets -> invalid
	{
		const std::string badTxt =
			"frames=10 bogus_dir=5 badtoken\n"
			"only_one: route=native,chain=1\n"
			"bad_key: route=dot4,mystery=1\n"
			"bad_route: route=magic\n"
			"empty_body:\n"
			"bridge_only: route=bridge\n";
		const auto cfg = ParseAbConfig(badTxt);
		CHECK(!cfg.valid);
		CHECK(cfg.hotSets.size() == 1u);
		CHECK(cfg.skippedRestartOnly.size() == 1u);
		CHECK(cfg.parseErrors >= 5u);
		CHECK(!cfg.warnings.empty());
	}

	// 3. ABBA ordering
	{
		const auto o2 = BuildAbbaOrder(2u);
		CHECK(o2.size() == 4u && o2[0] == 0u && o2[1] == 1u && o2[2] == 1u && o2[3] == 0u);
		const auto o3 = BuildAbbaOrder(3u);
		CHECK(o3.size() == 6u && o3[0] == 0u && o3[1] == 1u && o3[2] == 2u && o3[3] == 2u && o3[4] == 1u && o3[5] == 0u);
	}

	// 4. Pair-boundary discipline, delay, warmup, ABBA round progression, and flushCsv
	{
		const auto cfg = ParseAbConfig(
			"frames=3 warmup=2 delay=2\n"
			"a: route=stock,chain=0\n"
			"b: route=native,chain=1\n");
		CHECK(cfg.valid);
		AbState st{};
		st.Init(cfg);

		// Delay: 2 real frames (not counting)
		for (int i = 0; i < 2; ++i)
		{
			const auto r1 = NextState(st, cfg, /*isPairStart=*/true, true);
			CHECK(!r1.counting && !r1.flushCsv && r1.activeSetIndex == 0u);
			// Mid-pair frames 2 and 3 must NOT advance state or change set
			const auto r2 = NextState(st, cfg, /*isPairStart=*/false, true);
			const auto r3 = NextState(st, cfg, /*isPairStart=*/false, true);
			CHECK(r2.activeSetIndex == r1.activeSetIndex && r2.counting == r1.counting);
			CHECK(r3.activeSetIndex == r1.activeSetIndex && r3.counting == r1.counting);
		}
		CHECK(st.delayRemaining == 0u);

		// 4 slots in ABBA round [0, 1, 1, 0], each has 2 warmup + 3 measured real frames
		const uint32_t expectedSets[4] = { 0u, 1u, 1u, 0u };
		for (int slot = 0; slot < 4; ++slot)
		{
			for (int w = 0; w < 2; ++w)
			{
				const auto rw = NextState(st, cfg, true, true);
				CHECK(!rw.counting && rw.activeSetIndex == expectedSets[slot] && !rw.flushCsv);
				// Mid-pair stays identical
				const auto rm = NextState(st, cfg, false, true);
				CHECK(!rm.counting && rm.activeSetIndex == expectedSets[slot]);
			}
			for (int m = 0; m < 3; ++m)
			{
				const auto rm = NextState(st, cfg, true, true);
				CHECK(rm.counting && rm.activeSetIndex == expectedSets[slot]);
				const bool expectFlush = (slot == 3 && m == 2);
				CHECK(rm.flushCsv == expectFlush);
				// Mid-pair frames 2..3 stay on the exact same set even after slot advanced on frame 1!
				const auto rMid = NextState(st, cfg, false, true);
				CHECK(rMid.activeSetIndex == expectedSets[slot] && rMid.counting);
			}
		}
		CHECK(st.roundIndex == 1u);
		CHECK(st.schedulePos == 0u);
	}

	// 5. Not-ready set handling (e.g. chain still compiling -> not counted, advances after cfg.frames)
	{
		const auto cfg = ParseAbConfig(
			"frames=2 warmup=0 delay=0\n"
			"stock: route=stock,chain=0\n"
			"chain: route=native,chain=1\n");
		AbState st{};
		st.Init(cfg);
		// Slot 0 (set 0) ready: 2 frames
		CHECK(NextState(st, cfg, true, true).counting);
		CHECK(NextState(st, cfg, true, true).counting);
		// Slot 1 (set 1) NOT ready: 2 frames -> never counted, setNotReady=true, then advances to slot 2
		const auto nr1 = NextState(st, cfg, true, false);
		CHECK(!nr1.counting && nr1.setNotReady && nr1.activeSetIndex == 1u);
		const auto nr2 = NextState(st, cfg, true, false);
		CHECK(!nr2.counting && nr2.setNotReady && nr2.activeSetIndex == 1u);
		CHECK(st.schedulePos == 2u);
	}

	// 6. Ring SlotIndex & StampIndex bounds and collision freedom
	{
		std::set<uint32_t> seenQueries;
		std::set<uint32_t> seenStamps;
		for (uint64_t f = 0; f < kRingRealFrames; ++f)
		{
			for (uint32_t e = 0; e < kMaxExecsPerRealFrame; ++e)
			{
				const uint32_t stIdx = StampIndex(f, e);
				CHECK(stIdx < kTotalRingStamps);
				CHECK(seenStamps.insert(stIdx).second);

				const uint32_t q0 = SlotIndex(f, e, -1, false);
				const uint32_t q1 = SlotIndex(f, e, -1, true);
				CHECK(q0 < kTotalRingQueries && q1 == q0 + 1u);
				CHECK(seenQueries.insert(q0).second && seenQueries.insert(q1).second);

				for (uint32_t p = 0; p < kMaxPassesPerExec; ++p)
				{
					const uint32_t pq0 = SlotIndex(f, e, static_cast<int32_t>(p), false);
					const uint32_t pq1 = SlotIndex(f, e, static_cast<int32_t>(p), true);
					CHECK(pq0 < kTotalRingQueries && pq1 == pq0 + 1u);
					CHECK(seenQueries.insert(pq0).second && seenQueries.insert(pq1).second);
				}
				for (uint32_t st = 0; st < kStageSpansPerExec; ++st)
				{
					const uint32_t sq0 = StageSlotIndex(f, e, static_cast<StageSpan>(st), false);
					const uint32_t sq1 = StageSlotIndex(f, e, static_cast<StageSpan>(st), true);
					CHECK(sq0 < kTotalRingQueries && sq1 == sq0 + 1u);
					CHECK(seenQueries.insert(sq0).second && seenQueries.insert(sq1).second);
				}
			}
		}
		CHECK(seenQueries.size() == kTotalRingQueries);
		CHECK(seenStamps.size() == kTotalRingStamps);
		// Wrap-around matches frame % kRingRealFrames
		CHECK(SlotIndex(17u, 2u, 4, true) == SlotIndex(1u, 2u, 4, true));
		CHECK(StampIndex(19u, 3u) == StampIndex(3u, 3u));
	}

	// 7. WriteBufferImmediate stamp verification vs ring-age fallback
	{
		CHECK(VerifyRingSlotStamp(0u, 0u, true, 100u) == StampCheckResult::Empty);
		CHECK(VerifyRingSlotStamp(42u, 42u, true, 58u) == StampCheckResult::Ready);
		CHECK(VerifyRingSlotStamp(26u, 42u, true, 58u) == StampCheckResult::Stale);
		CHECK(VerifyRingSlotStamp(0u, 42u, true, 58u) == StampCheckResult::Stale);
		// Fallback without WriteBufferImmediate uses kRingRealFrames distance
		CHECK(VerifyRingSlotStamp(0u, 10u, false, 25u) == StampCheckResult::Stale);
		CHECK(VerifyRingSlotStamp(0u, 10u, false, 26u) == StampCheckResult::Ready);
	}

	// 8. CSV formatters
	{
		std::vector<AbSetStats> stats;
		stats.push_back({ "stock", { 2.0, 2.2, 2.4, 2.6, 2.8 }, { 1.0, 1.1, 1.2 }, false, false, 3u });
		stats.push_back({ "native_chain", {}, {}, false, true, 0u });
		stats.push_back({ "native_unavail", {}, {}, true, false, 0u });
		const std::string csv = FormatAbSummaryCsv(stats);
		CHECK(csv.find("set,frames,median_ms,mean_ms,min_ms,p90_ms,gen_median_ms,pass_overflow,status\n") == 0u);
		CHECK(csv.find("stock,5,2.400,2.400,2.000,2.720,1.100,3,ok\n") != std::string::npos);
		CHECK(csv.find("native_chain,0,0.000,0.000,0.000,0.000,0.000,0,not_ready\n") != std::string::npos);
		CHECK(csv.find("native_unavail,0,0.000,0.000,0.000,0.000,0.000,0,unavailable\n") != std::string::npos);

		const std::string pcsv = FormatAbPassesCsv({
			{ "stock", 2u, "cs_4096_deadbeef", 0.4, 2u },
			{ "stock", 1u, "aa016078", 1.5, 3u },
			{ "stock", 1u, "unet_chain", 2.4, 4u },
		});
		const std::string expectedPcsv =
			"set,frame_index,pass,calls,total_ms,mean_ms\n"
			"stock,1,unet_chain,4,2.4000,0.6000\n"
			"stock,1,aa016078,3,1.5000,0.5000\n"
			"stock,2,cs_4096_deadbeef,2,0.4000,0.2000\n";
		CHECK(pcsv == expectedPcsv);
	}

	// 9. v17r56b: parser rejects chain=1 with route=dot4 or route=stock
	{
		const auto cfg = ParseAbConfig(
			"frames=10 warmup=2 delay=0\n"
			"stock: route=stock,chain=0\n"
			"bad_dot4_chain: route=dot4,chain=1\n"
			"bad_stock_chain: route=stock,chain=1\n"
			"good_native_chain: route=native,chain=1\n");
		CHECK(cfg.valid);
		CHECK(cfg.hotSets.size() == 2u);
		CHECK(cfg.hotSets[0].name == "stock");
		CHECK(cfg.hotSets[1].name == "good_native_chain");
		CHECK(cfg.parseErrors == 2u);
	}

	// 10. v17r56b: OnContextReset resets schedule to a fresh round & drops partial slot counts
	{
		const auto cfg = ParseAbConfig(
			"frames=4 warmup=2 delay=3\n"
			"s0: route=stock,chain=0\n"
			"s1: route=native,chain=1\n");
		AbState st{};
		st.Init(cfg);
		for (int i = 0; i < 7; ++i)
			NextState(st, cfg, true, true);
		CHECK(st.delayRemaining == 0u && st.measuredInSlot == 2u);
		st.OnContextReset(cfg);
		CHECK(st.delayRemaining == 3u && st.warmupRemaining == 2u);
		CHECK(st.measuredInSlot == 0u && st.schedulePos == 0u && st.roundIndex == 0u && !st.counting);
	}

	// 11. v17r56b: abRoute / activeSetIndex never changes mid-pair (frames 2..N) even on slot boundary or readiness flip
	{
		const auto cfg = ParseAbConfig(
			"frames=1 warmup=0 delay=0\n"
			"s0: route=stock,chain=0\n"
			"s1: route=native,chain=1\n");
		AbState st{};
		st.Init(cfg);
		// Pair 1 frame 1: selects s0 and advances schedulePos to 1 (s1) for NEXT pair
		const auto p1f1 = NextState(st, cfg, true, true);
		CHECK(p1f1.activeSetIndex == 0u && p1f1.counting && st.schedulePos == 1u);
		// Pair 1 frames 2..5 MUST keep s0 (never switch to s1 mid-pair, even if activeSetReady=false!)
		for (int fi = 2; fi <= 5; ++fi)
		{
			const auto mid = NextState(st, cfg, false, false);
			CHECK(mid.activeSetIndex == 0u && mid.counting && !mid.flushCsv);
		}
		// Pair 2 frame 1: now transitions cleanly to s1
		const auto p2f1 = NextState(st, cfg, true, true);
		CHECK(p2f1.activeSetIndex == 1u && p2f1.counting);
	}

	// 11. v17r57a: flowtime=0|1 parsing on all hot routes & invalid value rejection
	{
		const auto cfg = ParseAbConfig(
			"frames=60 warmup=12 delay=30\n"
			"base: route=native,chain=1,flowtime=0\n"
			"ft_chain: route=native,chain=1,flowtime=1\n"
			"ft_dot4: route=dot4,flowtime=1\n"
			"ft_stock: route=stock,flowtime=1\n"
			"bad_ft: route=native,flowtime=2\n");
		CHECK(cfg.valid);
		CHECK(cfg.parseErrors == 1u);
		CHECK(cfg.hotSets.size() == 4u);
		CHECK(!cfg.hotSets[0].flowTime);
		CHECK(cfg.hotSets[1].flowTime && cfg.hotSets[1].chain);
		CHECK(cfg.hotSets[2].flowTime && cfg.hotSets[2].route == AbRoute::Dot4);
		CHECK(cfg.hotSets[3].flowTime && cfg.hotSets[3].route == AbRoute::Stock);
	}

	// 12. v17r57c + v17r112: kMaxPassesPerExec == 128 + 4 stage spans geometry (21,280 queries) & PassNameTable interning + capacity cap
	{
		CHECK(kMaxPassesPerExec == 128u);
		CHECK(kStageSpansPerExec == 4u);
		CHECK(kTotalRingQueries == 21280u);
		PassNameTable tbl{};
		const uint16_t i0 = tbl.Intern(0x1122334455667788ull, 47728u, "aa016078");
		const uint16_t i0Dup = tbl.Intern(0x1122334455667788ull, 47728u, "ignored_dup");
		const uint16_t i1 = tbl.Intern(0x0000000100000002ull, 4096u, nullptr);
		const uint16_t i1Dup = tbl.Intern(0x0000000100000002ull, 4096u, nullptr);
		CHECK(i0 == 0u && i0Dup == 0u);
		CHECK(std::string(tbl.NameAt(i0)) == "aa016078");
		CHECK(i1 == 1u && i1Dup == 1u);
		CHECK(std::string(tbl.NameAt(i1)) == "cs_4096_00000003");
		// Fill to capacity (256) and verify overflow returns kInvalidIndex without corrupting existing names
		for (uint32_t k = 2u; k < PassNameTable::kCapacity; ++k)
		{
			const uint16_t idx = tbl.Intern(0xABCDEF0000000000ull + k, 1024u + k, nullptr);
			CHECK(idx == static_cast<uint16_t>(k));
		}
		CHECK(tbl.Intern(0x9999999999999999ull, 9999u, nullptr) == PassNameTable::kInvalidIndex);
		CHECK(tbl.NameAt(PassNameTable::kInvalidIndex) == nullptr);
		CHECK(std::string(tbl.NameAt(0u)) == "aa016078");
		// Simulated passOverflow counting for >128 passes in one Execute
		uint32_t recorded = 0u;
		uint32_t overflow = 0u;
		for (uint32_t d = 0u; d < 140u; ++d)
		{
			if (recorded < kMaxPassesPerExec) ++recorded;
			else ++overflow;
		}
		CHECK(recorded == 128u && overflow == 12u);
	}

	// v17r58k: RDNA 2 hybrid route parser, ResolveLayerVariant, and pair-boundary mask latching.
	{
		// Valid 4-set RDNA 2 A/B config with hyb4 (w32+w64) and hyb3 (w32 only)
		const char* cfgTxt =
			"frames=120 warmup=24 delay=60 passes=0\n"
			"stock: route=stock\n"
			"hyb4: route=hybrid,layers=50f0c205:w32,cb391582:w32,a3c3caa1:w32,748b0baf:w64\n"
			"hyb3: route=hybrid,layers=50f0c205:w32,cb391582:w32,a3c3caa1:w32\n"
			"dot4: route=dot4\n";
		const auto cfg = ParseAbConfig(cfgTxt);
		CHECK(cfg.valid && cfg.parseErrors == 0u);
		CHECK(cfg.hotSets.size() == 4u);
		CHECK(cfg.hotSets[1].name == "hyb4" && cfg.hotSets[1].route == AbRoute::Hybrid);
		const uint32_t idx50 = FindHybridLayerIndex("50f0c205");
		const uint32_t idxCb = FindHybridLayerIndex("cb391582");
		const uint32_t idxA3 = FindHybridLayerIndex("a3c3caa1");
		const uint32_t idx74 = FindHybridLayerIndex("748b0baf");
		const uint32_t idxAa = FindHybridLayerIndex("aa016078");
		CHECK(idx50 == 5u && idxA3 == 6u && idx74 == 10u && idxCb == 11u && idxAa == 1u);
		const uint32_t expectW32 = (1u << (idx50 - 1u)) | (1u << (idxCb - 1u)) | (1u << (idxA3 - 1u));
		const uint32_t expectW64 = (1u << (idx74 - 1u));
		CHECK(cfg.hotSets[1].w32Mask == expectW32 && cfg.hotSets[1].w64Mask == expectW64);
		CHECK(cfg.hotSets[2].w32Mask == expectW32 && cfg.hotSets[2].w64Mask == 0u);

		// Parser error cases: unknown layer, invalid variant, empty list, missing layers=, layers on non-hybrid, chain=1
		uint32_t m32 = 0u, m64 = 0u;
		std::string err;
		CHECK(!ParseHybridLayerList("", m32, m64, err));
		CHECK(!ParseHybridLayerList("   ", m32, m64, err));
		CHECK(!ParseHybridLayerList("deadbeef:w32", m32, m64, err));
		CHECK(!ParseHybridLayerList("50f0c205:w16", m32, m64, err));
		CHECK(!ParseHybridLayerList("50f0c205", m32, m64, err));
		CHECK(!ParseHybridLayerList("50f0c205:w32,", m32, m64, err));
		const auto badCfg = ParseAbConfig(
			"stock: route=stock\n"
			"bad1: route=hybrid\n"
			"bad2: route=hybrid,layers=\n"
			"bad3: route=hybrid,layers=badname:w32\n"
			"bad4: route=hybrid,layers=50f0c205:native\n"
			"bad5: route=dot4,layers=50f0c205:w32\n"
			"bad6: route=hybrid,chain=1,layers=50f0c205:w32\n");
		CHECK(!badCfg.valid);
		CHECK(badCfg.hotSets.size() == 1u);
		CHECK(badCfg.parseErrors >= 6u);

		// ResolveLayerVariant pure tests
		CHECK(ResolveLayerVariant(AbRoute::Stock, idx50, expectW32, expectW64, true, true) == HybridLayerVariant::Stock);
		CHECK(ResolveLayerVariant(AbRoute::Dot4, idxAa, 0u, 0u, true, false) == HybridLayerVariant::W32);
		CHECK(ResolveLayerVariant(AbRoute::Dot4, idxAa, 0u, 0u, false, true) == HybridLayerVariant::Stock);
		CHECK(ResolveLayerVariant(AbRoute::Hybrid, idx50, expectW32, expectW64, true, true) == HybridLayerVariant::W32);
		CHECK(ResolveLayerVariant(AbRoute::Hybrid, idx74, expectW32, expectW64, true, true) == HybridLayerVariant::W64);
		CHECK(ResolveLayerVariant(AbRoute::Hybrid, idx74, expectW32, expectW64, true, false) == HybridLayerVariant::Stock);
		CHECK(ResolveLayerVariant(AbRoute::Hybrid, idxAa, expectW32, expectW64, true, true) == HybridLayerVariant::Stock);
		CHECK(ResolveLayerVariant(AbRoute::Hybrid, 0u, expectW32, expectW64, true, true) == HybridLayerVariant::Stock);
		CHECK(ResolveLayerVariant(AbRoute::Hybrid, 18u, expectW32, expectW64, true, true) == HybridLayerVariant::Stock);

		// Pair-boundary latching: masks only change on isPairStart=true, stay constant across gen frames 2..N
		AbConfig latchCfg = ParseAbConfig(
			"frames=2 warmup=0 delay=0 passes=0\n"
			"stock: route=stock\n"
			"hyb4: route=hybrid,layers=50f0c205:w32,748b0baf:w64\n");
		CHECK(latchCfg.valid);
		AbState st{};
		st.Init(latchCfg);
		uint32_t latchedW32 = 0xFFFFFFFFu, latchedW64 = 0xFFFFFFFFu;
		// First 2 real frames -> stock (masks 0, 0)
		for (int f = 0; f < 2; ++f)
		{
			const auto s1 = NextState(st, latchCfg, true, true);
			latchedW32 = latchCfg.hotSets[s1.activeSetIndex].w32Mask;
			latchedW64 = latchCfg.hotSets[s1.activeSetIndex].w64Mask;
			CHECK(latchedW32 == 0u && latchedW64 == 0u);
			// Gen frame 2 (isPairStart=false) keeps same set/masks
			const auto s2 = NextState(st, latchCfg, false, true);
			CHECK(s2.activeSetIndex == s1.activeSetIndex);
		}
		// Next real frame switches to hyb4 at pair boundary
		const auto sHyb = NextState(st, latchCfg, true, true);
		latchedW32 = latchCfg.hotSets[sHyb.activeSetIndex].w32Mask;
		latchedW64 = latchCfg.hotSets[sHyb.activeSetIndex].w64Mask;
		CHECK(latchedW32 == (1u << (idx50 - 1u)) && latchedW64 == (1u << (idx74 - 1u)));
		const auto sHybGen2 = NextState(st, latchCfg, false, true);
		CHECK(sHybGen2.activeSetIndex == sHyb.activeSetIndex);
	}

	// 9. X0-CUDA (v17r113): AbRoute::Cuda parsing, validation, and pair-boundary latching
	{
		CHECK(std::string(AbRouteName(AbRoute::Cuda)) == "cuda");

		const AbConfig cfg = ParseAbConfig(
			"frames=60 warmup=12 delay=30 passes=1\n"
			"cuda: route=cuda\n"
			"stock: route=stock\n");
		CHECK(cfg.valid);
		CHECK(cfg.passes);
		CHECK(cfg.parseErrors == 0u);
		CHECK(cfg.hotSets.size() == 2u);
		CHECK(cfg.hotSets[0].name == "cuda" && cfg.hotSets[0].route == AbRoute::Cuda && !cfg.hotSets[0].chain);
		CHECK(cfg.hotSets[1].name == "stock" && cfg.hotSets[1].route == AbRoute::Stock && !cfg.hotSets[1].chain);

		// Reject chain=1 and layers=... with route=cuda
		const AbConfig badChain = ParseAbConfig(
			"frames=10\n"
			"cuda_bad: route=cuda,chain=1\n"
			"stock: route=stock\n");
		CHECK(!badChain.valid);
		CHECK(badChain.parseErrors >= 1u);

		const AbConfig badLayers = ParseAbConfig(
			"frames=10\n"
			"cuda_bad: route=cuda,layers=50f0c205:w32\n"
			"stock: route=stock\n");
		CHECK(!badLayers.valid);
		CHECK(badLayers.parseErrors >= 1u);

		// Pair-boundary latching: cuda vs stock switches only on isPairStart=true
		AbConfig latchCfg = ParseAbConfig(
			"frames=2 warmup=0 delay=0 passes=1\n"
			"cuda: route=cuda\n"
			"stock: route=stock\n");
		CHECK(latchCfg.valid);
		AbState st{};
		st.Init(latchCfg);
		for (int f = 0; f < 2; ++f)
		{
			const auto s1 = NextState(st, latchCfg, true, true);
			CHECK(latchCfg.hotSets[s1.activeSetIndex].route == AbRoute::Cuda);
			const auto s2 = NextState(st, latchCfg, false, true);
			CHECK(s2.activeSetIndex == s1.activeSetIndex);
		}
		const auto sStock = NextState(st, latchCfg, true, true);
		CHECK(latchCfg.hotSets[sStock.activeSetIndex].route == AbRoute::Stock);
		const auto sStockGen2 = NextState(st, latchCfg, false, true);
		CHECK(sStockGen2.activeSetIndex == sStock.activeSetIndex);
	}


	// 10. M1-1: ABBA schedule (off-on-on-off) and 4-frame warmup exclusion
	{
		FeatureMeasure fm;
		fm.Start({ { "overlap", false, "", "" } }, /*delaySec=*/0u, /*expectGpuDrain=*/false);
		CHECK(fm.IsRunning());

		std::vector<bool> blockStates;
		uint64_t tNs = 1000000000ull;
		uint64_t frameId = 1u;
		bool prevSuspend = true;
		uint32_t runLen = 0u;

		// Feed 32 blocks * 20 frames + 1 closing frame, injecting huge 50ms intervals ONLY during warmup frames
		// to verify warmup frames are excluded from block averages.
		for (uint32_t i = 0; i < 32u * 20u + 1u && fm.IsRunning(); ++i)
		{
			FeatureFrameInfo info{};
			info.realFrameId = frameId++;
			info.mult = 2u;
			info.width = 2560u;
			info.height = 1440u;
			const auto step = fm.OnRealFrame(tNs, info);
			if (i < 32u * 20u)
			{
				const uint32_t inBlock = i % 20u;
				if (inBlock == 0u)
					blockStates.push_back(!step.suspendActiveFeature); // true=on, false=off
				else
					CHECK(step.suspendActiveFeature == prevSuspend);
				prevSuspend = step.suspendActiveFeature;
				++runLen;
				// Warmup frames (0..3) get 40ms; measured frames (4..19) get 14ms (off) or 12ms (on)
				const double dtMs = (inBlock < 4u) ? 40.0 : (step.suspendActiveFeature ? 14.0 : 12.0);
				tNs += static_cast<uint64_t>(dtMs * 1e6);
			}
			else
			{
				tNs += 12000000ull;
			}
		}
		CHECK(!fm.IsRunning());
		CHECK(blockStates.size() == 32u);
		// Verify exact off, on, on, off repeating 8 rounds
		for (size_t r = 0; r < 8u && r * 4u + 3u < blockStates.size(); ++r)
		{
			CHECK(blockStates[r * 4u + 0u] == false);
			CHECK(blockStates[r * 4u + 1u] == true);
			CHECK(blockStates[r * 4u + 2u] == true);
			CHECK(blockStates[r * 4u + 3u] == false);
		}
		CHECK(fm.Results().size() == 1u);
		if (!fm.Results().empty())
		{
			const auto& r = fm.Results()[0];
			CHECK(r.status == "ok");
			CHECK(r.pairs == 16u);
			// Warmup 40ms must NOT pollute 14ms/12ms averages
			CHECK(std::fabs(r.offMs - 14.0) < 0.01);
			CHECK(std::fabs(r.onMs - 12.0) < 0.01);
			CHECK(std::fabs(r.deltaMs - (-2.0)) < 0.01);
			CHECK(std::string(FeatureVerdict(r)) == "faster");
		}
	}

	// 11. M1-2: Synthetic data with known effect (-1.2 ms) and noise -> within 3*stderr and correct sign
	{
		std::mt19937 rng(42u);
		std::normal_distribution<double> noise(0.0, 0.35);
		FeatureMeasure fm;
		fm.Start({ { "overlap", false, "", "" } }, 0u, false);
		uint64_t tNs = 1000000000ull;
		uint64_t frameId = 1u;
		for (uint32_t i = 0; i < 1000u && fm.IsRunning(); ++i)
		{
			FeatureFrameInfo info{};
			info.realFrameId = frameId++;
			info.mult = 2u; info.width = 1920u; info.height = 1080u;
			const auto step = fm.OnRealFrame(tNs, info);
			const double baseMs = step.suspendActiveFeature ? 15.0 : 13.8; // true delta = -1.2 ms
			const double dtMs = std::max(1.0, baseMs + noise(rng));
			tNs += static_cast<uint64_t>(dtMs * 1e6);
		}
		CHECK(!fm.IsRunning());
		CHECK(fm.Results().size() == 1u);
		if (!fm.Results().empty())
		{
			const auto& r = fm.Results()[0];
			CHECK(r.status == "ok");
			CHECK(r.deltaMs < 0.0);
			CHECK(r.stderrMs > 0.0);
			CHECK(std::fabs(r.deltaMs - (-1.2)) <= 3.0 * r.stderrMs);
			CHECK(std::string(FeatureVerdict(r)) == "faster");
		}
	}

	// 12. M1-3: Strong linear drift with zero true effect -> ABBA cancels drift
	{
		FeatureMeasure fm;
		fm.Start({ { "overlap", false, "", "" } }, 0u, false);
		uint64_t tNs = 1000000000ull;
		uint64_t frameId = 1u;
		const double driftPerFrameMs = 0.015; // +9.6 ms total drift over 640 frames
		for (uint32_t i = 0; i < 1000u && fm.IsRunning(); ++i)
		{
			FeatureFrameInfo info{};
			info.realFrameId = frameId++;
			info.mult = 2u; info.width = 1920u; info.height = 1080u;
			(void)fm.OnRealFrame(tNs, info);
			const double dtMs = 12.0 + driftPerFrameMs * static_cast<double>(i);
			tNs += static_cast<uint64_t>(dtMs * 1e6);
		}
		CHECK(!fm.IsRunning());
		CHECK(fm.Results().size() == 1u);
		if (!fm.Results().empty())
		{
			const auto& r = fm.Results()[0];
			CHECK(r.status == "ok");
			const double totalDrift = driftPerFrameMs * 640.0;
			CHECK(std::fabs(r.deltaMs) < totalDrift * 0.02); // virtually zero (<2% of drift)
			CHECK(std::string(FeatureVerdict(r)) == "no measurable change");
		}
	}

	// 13. M1-4: 1000 null seeds -> false positive rate <= 10%
	{
		uint32_t falsePositives = 0u;
		for (uint32_t seed = 1u; seed <= 1000u; ++seed)
		{
			std::mt19937 rng(seed);
			std::normal_distribution<double> noise(0.0, 0.5);
			FeatureMeasure fm;
			fm.Start({ { "overlap", false, "", "" } }, 0u, false);
			uint64_t tNs = 1000000000ull;
			uint64_t frameId = 1u;
			for (uint32_t i = 0; i < 800u && fm.IsRunning(); ++i)
			{
				FeatureFrameInfo info{};
				info.realFrameId = frameId++;
				info.mult = 2u; info.width = 1920u; info.height = 1080u;
				(void)fm.OnRealFrame(tNs, info);
				const double dtMs = std::max(1.0, 14.0 + noise(rng));
				tNs += static_cast<uint64_t>(dtMs * 1e6);
			}
			if (!fm.Results().empty())
			{
				const std::string v = FeatureVerdict(fm.Results()[0]);
				if (v == "faster" || v == "slower")
					++falsePositives;
			}
		}
		CHECK(falsePositives <= 100u); // <= 10%
	}

	// 14. M1-5: Outliers (>250ms or >3x median), pair retry, and exceeding max retries (4)
	{
		// 5a: Single outlier in a block -> dropped, block still valid (<=4 dropped)
		{
			FeatureMeasure fm;
			fm.Start({ { "overlap", false, "", "" } }, 0u, false);
			uint64_t tNs = 1000000000ull;
			uint64_t frameId = 1u;
			for (uint32_t i = 0; i < 800u && fm.IsRunning(); ++i)
			{
				FeatureFrameInfo info{};
				info.realFrameId = frameId++;
				info.mult = 2u; info.width = 1920u; info.height = 1080u;
				const auto step = fm.OnRealFrame(tNs, info);
				double dtMs = step.suspendActiveFeature ? 14.0 : 12.0;
				if (i == 6u) dtMs = 300.0;      // >250ms outlier
				if (i == 26u) dtMs = 50.0;      // >3x median (3*12=36) outlier
				tNs += static_cast<uint64_t>(dtMs * 1e6);
			}
			CHECK(!fm.IsRunning());
			CHECK(fm.Results().size() == 1u && fm.Results()[0].status == "ok");
			CHECK(std::fabs(fm.Results()[0].deltaMs - (-2.0)) < 0.05);
		}
		// 5b: Block with 5 outliers (>4) triggers pair retry and still completes with 16 pairs
		{
			FeatureMeasure fm;
			fm.Start({ { "overlap", false, "", "" } }, 0u, false);
			uint64_t tNs = 1000000000ull;
			uint64_t frameId = 1u;
			uint32_t framesUsed = 0u;
			for (uint32_t i = 0; i < 1200u && fm.IsRunning(); ++i)
			{
				FeatureFrameInfo info{};
				info.realFrameId = frameId++;
				info.mult = 2u; info.width = 1920u; info.height = 1080u;
				const auto step = fm.OnRealFrame(tNs, info);
				double dtMs = step.suspendActiveFeature ? 14.0 : 12.0;
				// Inject 5 outliers in block 0 measured frames (i = 4..8) -> pair 0 retried
				if (i >= 4u && i <= 8u) dtMs = 300.0;
				tNs += static_cast<uint64_t>(dtMs * 1e6);
				++framesUsed;
			}
			CHECK(!fm.IsRunning());
			CHECK(framesUsed > 641u); // needed extra frames to re-measure the dropped pair
			CHECK(fm.Results().size() == 1u && fm.Results()[0].status == "ok");
			CHECK(fm.Results()[0].pairs == 16u);
		}
		// 5c: Exceeding max 4 pair retries aborts feature cleanly
		{
			FeatureMeasure fm;
			fm.Start({ { "overlap", false, "", "" } }, 0u, false);
			uint64_t tNs = 1000000000ull;
			uint64_t frameId = 1u;
			for (uint32_t i = 0; i < 1500u && fm.IsRunning(); ++i)
			{
				FeatureFrameInfo info{};
				info.realFrameId = frameId++;
				info.mult = 2u; info.width = 1920u; info.height = 1080u;
				(void)fm.OnRealFrame(tNs, info);
				// Every block has 5 outliers in its measured frames -> every pair fails
				const uint32_t inBlock = i % 20u;
				const double dtMs = (inBlock >= 4u && inBlock <= 8u) ? 300.0 : 12.0;
				tNs += static_cast<uint64_t>(dtMs * 1e6);
			}
			CHECK(!fm.IsRunning());
			CHECK(fm.Results().size() == 1u);
			CHECK(fm.Results()[0].status == "aborted");
			CHECK(fm.Results()[0].reason == "retest_limit");
		}
	}

	// 15. M1-6: MFG change, resetHistory, context recreate (Abort), feature became_unavailable -> always ends suspend=false
	{
		// 6a: resetHistory & mult change mid-block discard block and retry, still finishing ok
		{
			FeatureMeasure fm;
			fm.Start({ { "overlap", false, "", "" } }, 0u, false);
			uint64_t tNs = 1000000000ull;
			uint64_t frameId = 1u;
			bool lastSuspend = true;
			for (uint32_t i = 0; i < 1200u && fm.IsRunning(); ++i)
			{
				FeatureFrameInfo info{};
				info.realFrameId = frameId++;
				info.mult = (i < 30u) ? 2u : 3u; // mult change at frame 30
				info.width = 1920u; info.height = 1080u;
				info.resetHistory = (i == 10u);
				const auto step = fm.OnRealFrame(tNs, info);
				lastSuspend = step.suspendActiveFeature;
				tNs += static_cast<uint64_t>((step.suspendActiveFeature ? 14.0 : 12.0) * 1e6);
			}
			CHECK(!fm.IsRunning());
			CHECK(!lastSuspend);
			CHECK(fm.Results().size() == 1u && fm.Results()[0].status == "ok");
		}
		// 6a2: one reset at any frame, the one after a block's last counted frame included, costs no more than a block
		for (uint32_t resetAt = 1u; resetAt <= 100u; ++resetAt)
		{
			FeatureMeasure fm;
			fm.Start({ { "overlap", false, "", "" } }, 0u, false);
			uint64_t tNs = 1000000000ull;
			uint32_t frames = 0u;
			for (; frames < 1200u && fm.IsRunning(); ++frames)
			{
				FeatureFrameInfo info{};
				info.realFrameId = frames + 1u;
				info.mult = 2u; info.width = 1920u; info.height = 1080u;
				info.resetHistory = (frames == resetAt);
				const auto step = fm.OnRealFrame(tNs, info);
				tNs += static_cast<uint64_t>((step.suspendActiveFeature ? 14.0 : 12.0) * 1e6);
			}
			CHECK(fm.Results().size() == 1u && fm.Results()[0].status == "ok");
			CHECK(std::fabs(fm.Results()[0].deltaMs + 2.0) < 0.001);
			CHECK(frames <= 640u + 25u);
		}
		// 6b: feature becomes unavailable mid-run -> became_unavailable, moves to next feature, ends suspend=false
		{
			FeatureMeasure fm;
			fm.Start({
				{ "optical_compose", false, "", "" },
				{ "overlap", false, "", "" },
			}, 0u, false);
			uint64_t tNs = 1000000000ull;
			uint64_t frameId = 1u;
			bool lastSuspend = true;
			for (uint32_t i = 0; i < 1200u && fm.IsRunning(); ++i)
			{
				FeatureFrameInfo info{};
				info.realFrameId = frameId++;
				info.mult = 2u; info.width = 1920u; info.height = 1080u;
				if (i == 15u)
				{
					info.featureStillAvailable = false;
					info.unavailableReason = "stale_read";
				}
				const auto step = fm.OnRealFrame(tNs, info);
				lastSuspend = step.suspendActiveFeature;
				tNs += static_cast<uint64_t>((step.suspendActiveFeature ? 14.0 : 12.0) * 1e6);
			}
			CHECK(!fm.IsRunning());
			CHECK(!lastSuspend);
			CHECK(fm.Results().size() == 2u);
			CHECK(fm.Results()[0].name == "optical_compose" && fm.Results()[0].status == "became_unavailable");
			CHECK(fm.Results()[0].reason == "stale_read");
			CHECK(fm.Results()[1].name == "overlap" && fm.Results()[1].status == "ok");
		}
		// 6c: Abort("context_recreated")
		{
			FeatureMeasure fm;
			fm.Start({ { "overlap", false, "", "" } }, 0u, false);
			FeatureFrameInfo info{};
			info.realFrameId = 1u; info.mult = 2u; info.width = 1920u; info.height = 1080u;
			(void)fm.OnRealFrame(1000000000ull, info);
			fm.Abort("context_recreated");
			CHECK(!fm.IsRunning());
			CHECK(fm.Results().size() == 1u);
			CHECK(fm.Results()[0].status == "aborted" && fm.Results()[0].reason == "context_recreated");
		}
	}

	// 16. M1-7: GPU samples arriving late, out-of-order (including during 16-frame drain), or absent
	{
		// 7a: Late & out-of-order GPU samples
		{
			FeatureMeasure fm;
			fm.Start({ { "optical_compose", false, "", "" } }, 0u, /*expectGpuDrain=*/true);
			uint64_t tNs = 1000000000ull;
			uint64_t frameId = 1u;
			std::vector<std::pair<uint64_t, double>> delayedGpu;
			for (uint32_t i = 0; i < 800u && fm.IsRunning(); ++i)
			{
				FeatureFrameInfo info{};
				info.realFrameId = frameId;
				info.mult = 2u; info.width = 1920u; info.height = 1080u;
				const auto step = fm.OnRealFrame(tNs, info);
				const double gpuMs = step.suspendActiveFeature ? 2.50 : 2.10; // -0.40 ms
				delayedGpu.emplace_back(frameId, gpuMs);
				// Deliver 10 frames late, swapping pairs out of order
				if (delayedGpu.size() >= 12u)
				{
					const size_t idx = delayedGpu.size() - 10u;
					fm.OnGpuSample(delayedGpu[idx].first, delayedGpu[idx].second);
					if (idx > 0u)
						fm.OnGpuSample(delayedGpu[idx - 1u].first, delayedGpu[idx - 1u].second);
				}
				++frameId;
				tNs += static_cast<uint64_t>((step.suspendActiveFeature ? 14.0 : 13.6) * 1e6);
			}
			CHECK(!fm.IsRunning());
			CHECK(fm.Results().size() == 1u && fm.Results()[0].status == "ok");
			CHECK(fm.Results()[0].hasGpu);
			CHECK(std::fabs(fm.Results()[0].gpuDeltaMs - (-0.40)) < 0.02);
		}
		// 7b: No GPU samples -> hasGpu == false
		{
			FeatureMeasure fm;
			fm.Start({ { "overlap", false, "", "" } }, 0u, false);
			uint64_t tNs = 1000000000ull;
			uint64_t frameId = 1u;
			for (uint32_t i = 0; i < 800u && fm.IsRunning(); ++i)
			{
				FeatureFrameInfo info{};
				info.realFrameId = frameId++;
				info.mult = 2u; info.width = 1920u; info.height = 1080u;
				(void)fm.OnRealFrame(tNs, info);
				tNs += 14000000ull;
			}
			CHECK(!fm.IsRunning());
			CHECK(fm.Results().size() == 1u && !fm.Results()[0].hasGpu);
		}
	}

	// 17. M1-8: FPS cap detection (constant 16.667 ms +/- 0.05 ms in both states)
	{
		std::mt19937 rng(7u);
		std::normal_distribution<double> tinyJitter(0.0, 0.04);
		FeatureMeasure fm;
		fm.Start({ { "overlap", false, "", "" } }, 0u, false);
		uint64_t tNs = 1000000000ull;
		uint64_t frameId = 1u;
		for (uint32_t i = 0; i < 800u && fm.IsRunning(); ++i)
		{
			FeatureFrameInfo info{};
			info.realFrameId = frameId++;
			info.mult = 2u; info.width = 1920u; info.height = 1080u;
			(void)fm.OnRealFrame(tNs, info);
			tNs += static_cast<uint64_t>((16.667 + tinyJitter(rng)) * 1e6);
		}
		CHECK(!fm.IsRunning());
		CHECK(fm.Results().size() == 1u);
		CHECK(fm.Results()[0].possibleFpsCap);
		const std::string line = FormatFeatureResultLine(fm.Results()[0]);
		CHECK(line.find("fps_cap=1") != std::string::npos);
	}

	// 18. M1-9: ParseFeatureMeasureConfig (unknown names, duplicates, all, delay out of 0..600)
	{
		const auto c1 = ParseFeatureMeasureConfig("features=overlap,bogus,overlap,optical_compose\ndelay=20\n");
		CHECK(c1.valid);
		CHECK(c1.features.size() == 2u);
		CHECK(c1.features[0] == "overlap" && c1.features[1] == "optical_compose");
		CHECK(c1.unknownFeatures.size() == 1u && c1.unknownFeatures[0] == "bogus");
		CHECK(c1.delaySec == 20u && !c1.delayClamped);

		const auto cAll = ParseFeatureMeasureConfig("features=all\ndelay=999\n");
		CHECK(cAll.valid);
		CHECK(cAll.features.size() == kKnownMeasureFeatures.size());
		CHECK(cAll.HasFeature("overlap_pacing"));
		CHECK(cAll.HasFeature("overlap") && cAll.HasFeature("optical_compose") && cAll.HasFeature("rewritten_warp") &&
		      cAll.HasFeature("skip_waits") && cAll.HasFeature("fast_networks") && cAll.HasFeature("column_splat") &&
		      cAll.HasFeature("column_splat_d3d12") && cAll.HasFeature("sharp_motion") && cAll.HasFeature("cleaner_ui"));
		CHECK(cAll.delaySec == 600u && cAll.delayClamped);

		const auto cNeg = ParseFeatureMeasureConfig("features=overlap\ndelay=-5\n");
		CHECK(cNeg.valid);
		CHECK(cNeg.delaySec == 0u && cNeg.delayClamped);

		const auto cBad = ParseFeatureMeasureConfig("features=unknown_only\ndelay=10\n");
		CHECK(!cBad.valid);
		CHECK(cBad.unknownFeatures.size() == 1u);
	}

	std::printf("ab_policy_test: %d checks, %d failed\n", gChecks, gFailures);
	return gFailures ? 1 : 0;
}
