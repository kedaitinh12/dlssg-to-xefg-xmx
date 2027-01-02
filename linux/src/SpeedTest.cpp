#include "SpeedTest.h"
#include "Build.h"
#include "D3D12OnVk.h"
#include "Log.h"
#include "NetworkPort.h"
#include "Plugin.h"
#include "Settings.h"
#include "Util.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <format>
#include <map>
#include <mutex>
#include <utility>

using namespace SpeedTest;

namespace
{
	// A variant stays for Hold sets and only the last Counted of them count: some of the options change what a frame keeps for
	// the next pair. Not 4: XeFG's cost can alternate in steps of 4 real frames
	constexpr uint32_t Hold = 5, Counted = 3;
	// For every variant, and at least so many of them: what's to be found out is about as large as a game's noise
	constexpr ULONGLONG MeasureMs = 4000;
	constexpr size_t LeastVariants = 8;
	constexpr size_t LeastRounds = 12;
	// Without a set for this long the game stopped generating
	constexpr ULONGLONG GapMs = 5000;
	constexpr ULONGLONG PrepareLimitMs = 120000;
	// Sets to wait for the last times, longer than GpuTimer keeps them
	constexpr uint32_t ReadingSets = 100;
	// Splitting: whole sets with a timestamp around every pass, and how long it takes
	constexpr uint32_t SplitSets = 40;
	constexpr ULONGLONG SplitMs = 5000, SplitLimitMs = 15000;
	// Both lines have to fit into a message on Discord, which takes 2000 characters
	constexpr size_t LineLimit = 1250, PassesLimit = 620;

	struct Variant
	{
		std::string name;
		Tweaks tweaks;
		uint32_t ran = 0;   // as Preparing found it
		bool steady = true; // and in this cycle of it always the same
		bool seen = false;
		size_t base = 0; // the variant its difference is against
		std::string what; // of it is different, where that isn't all the name says
		std::string failure;  // why its frames aren't generated, while preparing
		uint32_t failures = 0; // sets it happened in while measuring, the last one's reason is failure then
	};

	// One variant's times in one round
	struct Times
	{
		double sum = 0.0;
		uint32_t count = 0;
		double Mean() const { return sum / count; }
	};

	struct Tag
	{
		size_t round;
		size_t variant;
		uint32_t intervals;
		bool split = false; // it's of Splitting, the round and the variant say nothing
		uint32_t splits = 0; // evaluations that are in passes
		std::array<double, Timing::Passes> passes{}; // ms
	};

	// The settings a test compares with: when one changes it's over
	struct Settings
	{
		Tweaks tweaks;
		Plugin::WaveMatrices waveMatrices;
		bool uiInterpolation;
		bool debugLines;
		int32_t cleanUiStrength;
		bool cleanUiOverlay;

		bool operator==(const Settings&) const = default;
	};

	std::mutex mutex; // guards all below
	std::atomic<State> state = State::Idle;
	size_t fixedRounds = 0; // DLSSG_TO_XEFG_TEST's

	const void* generator = nullptr;
	Settings settings;
	Situation situation;
	std::string header; // the line's first part
	std::vector<Row> failed; // the variants that weren't measured, and why

	std::vector<Variant> variants;
	std::vector<size_t> order;
	std::vector<std::vector<Times>> rounds;
	std::map<uint64_t, Tag> tags; // real frames whose times are still to come
	uint64_t firstFrame = 1, lastFrame = 0; // the test's
	uint64_t frame = 0;
	uint32_t step = 0;     // sets of the cycle or round so far
	size_t current = 0;    // variant
	bool inSet = false;    // its end hasn't come
	uint32_t readingSets = 0;
	std::string driver;
	uint32_t splitDone = 0; // sets recorded whole
	std::vector<std::array<double, Timing::Passes>> splits; // us per generated frame, Rest is all of it
	uint32_t random = 12345;
	ULONGLONG lastSetAt = 0, startedAt = 0, splitAt = 0;

	// The last test's
	std::string message, resultLine, resultPasses, resultWhat, resultNoise;
	bool noisy = false;
	std::vector<Row> resultRows;

	// DLSSG_TO_XEFG_TEST=1 runs the test with the first generated frames, for runs without the menu. A higher number: that many
	// rounds, however long they take
	const bool environmentRead = []
		{
			const int rounds = ::Settings::Number("TEST").value_or(0);
			if (rounds > 0)
				state = State::Waiting;
			if (rounds > 1)
				fixedRounds = size_t(rounds);
			return true;
		}();

	Tweaks Own(ID3D12Device* device)
	{
		const auto& o = Plugin::options;
		Tweaks tweaks;
		tweaks.sharpBlend = o.sharpBlend;
		tweaks.cleanUi = o.cleanUi;
		tweaks.halfInputs = o.halfInputs;
		tweaks.motionMap = o.motionMap;
		tweaks.shareFlows = o.shareFlows;
		static const auto newPasses = ::Settings::Switch("NEW_PASSES");
		static const auto kernelSet = ::Settings::Number("KERNEL_SET");
		static uint32_t frames = 0;
		tweaks.choice.newPasses = newPasses ? *newPasses : NetworkPort::NewPasses(device);
		// 3: turns of 4 real frames
		tweaks.choice.kernels = kernelSet ? NetworkPort::KernelSet((*kernelSet >= 3 ? frames++ / 4 : uint32_t(*kernelSet)) % NetworkPort::KernelSets)
			: NetworkPort::DefaultKernels(device);
		return o.stock ? XeFGAlone(tweaks) : tweaks;
	}

	Settings CurrentSettings(const Tweaks& own)
	{
		const auto& o = Plugin::options;
		return { own, o.waveMatrices, o.uiInterpolation, o.debugLines, o.cleanUiStrength, o.cleanUiOverlay };
	}

	// The test is over, whichever way
	void Reset()
	{
		NetworkPort::EndTrials();
		state = State::Idle;
		generator = nullptr;
		situation = {};
		variants.clear();
		order.clear();
		rounds.clear();
		tags.clear();
		splits.clear();
		inSet = false;
	}

	void End(std::string why)
	{
		Log::Info("Test: {}", why);
		message = std::move(why);
		Reset();
	}

	// For what comes from drivers, the user or a list of failures
	std::string Short(std::string text, size_t limit)
	{
		if (text.size() > limit)
			text = text.substr(0, limit - 2) + "..";
		return text;
	}

	// What the network runs on
	std::string Kernels(uint32_t ran)
	{
		uint32_t parts = 0;
		for (uint32_t part = 0; part < NetworkPort::Parts; part++)
			parts += (ran & NetworkPort::RanPart << part) != 0;
		if (!parts)
			return "XeFG's shaders";
		return parts == NetworkPort::Parts ? NetworkPort::PathName(situation.path)
			: std::format("{} ({} of {} parts)", NetworkPort::PathName(situation.path), parts, NetworkPort::Parts);
	}

	std::string Header(uint32_t ran)
	{
		const uint32_t ids = D3D12OnVk::PciIds(situation.device);
		// Whatever the user's environment holds is in every number
		const std::string variables = Short(::Settings::Variables(), 120);
		return std::format("XeMFG for Linux {} | {:04x}:{:04x} {} | {}x{} {}X{}, model {} | {}{}{}", Build::Name(), ids >> 16, ids & 0xFFFF,
			D3D12OnVk::DeviceName(situation.device), situation.width, situation.height, situation.frames + 1,
			situation.hdr16 ? ", 16-bit HDR" : "", situation.multiFrame ? 16 : 18, Kernels(ran), variables.empty() ? "" : " | variables: ", variables);
	}

	// The variants that may differ here, Preparing finds out which of them do. None needs another XeFG context
	void MakeVariants()
	{
		const Tweaks now = settings.tweaks;
		variants.clear();
		const auto add = [&](const char* name, auto&& change)
			{
				Variant variant{ name, now };
				change(variant.tweaks);
				variants.push_back(std::move(variant));
			};

		add("now", [](Tweaks&) {});
		add("now again", [](Tweaks&) {});

		add("XeFG alone", [](Tweaks& t) { t = XeFGAlone(t); });
		add("kernels only", [](Tweaks& t) { const bool kernels = t.kernels; t = XeFGAlone(t); t.kernels = kernels; });
		// Cleaner UI brings the map along, and runs on the sharp blend's output
		add("no motion map", [](Tweaks& t) { t.motionMap = t.cleanUi = false; });
		add("no sharp blend", [](Tweaks& t) { t.sharpBlend = t.cleanUi = false; });
		add("inputs as given", [](Tweaks& t) { t.halfInputs = false; });
		add("no Cleaner UI", [](Tweaks& t) { t.cleanUi = false; });
		add("no sharing", [](Tweaks& t) { t.shareFlows = t.share = false; });
		// Newer ways to do the same and the ones they take the place of
		using NetworkPort::KernelSet;
		if (NetworkPort::HasKernelSets(situation.device, situation.path))
			for (const auto& [name, set] : { std::pair{ "old kernels", KernelSet::Present }, std::pair{ "RDNA2 kernels", KernelSet::Tuned },
				std::pair{ "fewer products", KernelSet::Fewer } })
				if (set != now.choice.kernels)
					add(name, [set](Tweaks& t) { t.choice.kernels = set; });
		add(now.choice.newPasses ? "old passes" : "new passes", [](Tweaks& t) { t.choice.newPasses = !t.choice.newPasses; });
	}

	// Drops the variants that run the same as what they're compared with, or whose frames aren't generated
	void Prune()
	{
		const uint32_t now = variants[0].ran;
		const auto find = [](const char* name)
			{ return size_t(std::ranges::find(variants, name, &Variant::name) - variants.begin()); };

		std::vector<std::string> same;
		const auto drop = [&](size_t i) { same.push_back(variants[i].name); };
		failed.clear();
		// Where Cleaner UI runs, the two others that go without it are against that: against now they'd be a sum of two
		const size_t clean = find("no Cleaner UI"), alone = find("XeFG alone"), old = find("old kernels"), tuned = find("RDNA2 kernels");
		const auto likes = [&](const Variant& v, const char* name, size_t other)
			{ return v.name == name && other < variants.size() && v.ran == variants[other].ran; };
		const bool cleans = (now & NetworkPort::RanClean) && variants[clean].failure.empty();
		for (size_t i = 2; i < variants.size(); i++)
		{
			auto& v = variants[i];
			if (!v.failure.empty())
			{
				failed.push_back({ v.name, 0.0f, "didn't generate, " + Short(v.failure, 80) });
				Log::Warn("Test: {} didn't generate: {}", v.name, v.failure);
				drop(i);
				continue;
			}
			if (cleans && (v.name == "no motion map" || v.name == "no sharp blend"))
				v.base = clean;
			if (v.ran == variants[v.base].ran || likes(v, "kernels only", alone) || likes(v, "RDNA2 kernels", old) || likes(v, "fewer products", tuned))
				drop(i);
			// The motion map and what goes by it can be off, or their kernels not there
			else if ((v.name == "new passes" || v.name == "old passes") && !((v.ran | now) & NetworkPort::RanGrouped))
				v.what = " (inputs only)";
		}

		const std::string base = clean < variants.size() ? variants[clean].name : "";
		std::erase_if(variants, [&](const Variant& v) { return std::ranges::find(same, v.name) != same.end(); });
		for (auto& v : variants)
			if (v.base)
				v.base = find(base.c_str());
	}

	std::string Percent(double ratio)
	{
		const double percent = (ratio - 1.0) * 100.0;
		return std::abs(percent) < 9.95 ? std::format("{:+.1f}%", percent) : std::format("{:+.0f}%", percent);
	}

	// The mean without the lowest and the highest fifth
	double Trimmed(std::vector<double> values)
	{
		std::ranges::sort(values);
		const size_t cut = values.size() / 5;
		double sum = 0.0;
		for (size_t i = cut; i < values.size() - cut; i++)
			sum += values[i];
		return sum / double(values.size() - 2 * cut);
	}

	// A variant's times in one round. "now" is both of its turns
	Times InRound(const std::vector<Times>& round, size_t variant)
	{
		Times times = round[variant];
		if (variant == 0)
			times.sum += round[1].sum, times.count += round[1].count;
		return times;
	}

	std::string Ran(uint32_t ran)
	{
		static constexpr std::pair<uint32_t, const char*> Names[] = { { NetworkPort::RanPart * 7, "kernels" },
			{ NetworkPort::RanTuned, "RDNA2's" }, { NetworkPort::RanFewer, "fewer products" },
			{ NetworkPort::RanSharp, "sharp blend" }, { NetworkPort::RanMap, "motion map" }, { NetworkPort::RanClean, "Cleaner UI" },
			{ NetworkPort::RanSplat, "padded splat" }, { NetworkPort::RanQuarters, "quarters" }, { NetworkPort::RanScaled, "flows scaled" },
			{ NetworkPort::RanShared, "flows shared" }, { NetworkPort::RanGrouped, "new passes" },
			{ RanLowered, "inputs lowered" }, { NetworkPort::RanGroupedInputs, "by the new pass" } };
		std::string text;
		for (const auto& [bits, name] : Names)
			if (ran & bits)
				text += (text.empty() ? "" : ", ") + std::string(name);
		return text.empty() ? "nothing of the dll's" : text;
	}

	// The second line. Empty where nothing was split
	std::string PassesLine()
	{
		using namespace Timing;
		if (splits.size() < 5)
			return {};
		const auto mean = [](std::initializer_list<Pass> passes)
			{
				std::vector<double> values;
				for (const auto& split : splits)
				{
					double& sum = values.emplace_back(0.0);
					for (const Pass pass : passes)
						sum += split[pass];
				}
				return Trimmed(std::move(values));
			};

		const uint32_t now = variants[0].ran;
		std::string text = std::format("passes of {}, us per fake frame, each timed by itself: ", Build::Name());
		double named = 0.0;
		const auto add = [&](const char* name, double us)
			{
				text += std::format("{} {:.0f}, ", name, us);
				named += us;
			};
		add("flow nets", mean({ FlowNets }));
		add("U-Net", mean({ UNet }));
		add("splat", mean({ Splat }));
		add("motion map", mean({ MotionMap }));
		add("stem", mean({ Stem }));
		add(now & NetworkPort::RanSharp ? "sharp blend" : "blend", mean({ Blend }));
		if (now & NetworkPort::RanClean)
			add(std::format("Cleaner UI at {}%", Plugin::options.cleanUiStrength.load()).c_str(), mean({ StillUi }));
		// Rest holds the whole time, see Timed
		const double whole = mean({ Rest });
		text += std::format("rest {:.0f}, all {:.0f}", whole - named, whole);

		if (!driver.empty())
			text += " | " + Short(driver, 60);
		// Last, it can be long
		if (const auto check = NetworkPort::KernelSetsCheck(); !check.empty())
			text += " | kernel check: " + check;
		return Short(std::move(text), PassesLimit);
	}

	// The times are in
	void Finish()
	{
		// Each round's ratio by itself: the scene and the GPU's clocks change over the test, hardly within a round
		std::vector<double> ms, again;
		for (const auto& round : rounds)
		{
			if (const Times now = InRound(round, 0); now.count)
				ms.push_back(now.Mean());
			if (round[0].count && round[1].count)
				again.push_back(round[1].Mean() / round[0].Mean());
		}

		if (again.size() < 3)
			return End("The GPU's time couldn't be measured, there is no result");

		// How far the same settings are apart: what the two turns of them differ by, or could have by chance
		const double mean = Trimmed(again);
		double spread = 0.0;
		for (const double ratio : again)
			spread += (ratio - mean) * (ratio - mean);
		spread = std::sqrt(spread / double(again.size() - 1) / double(again.size()));
		const double noise = (std::max)(std::abs(mean - 1.0), 2.0 * spread) * 100.0;

		resultRows = { { "now", float(Trimmed(ms)), "" } };
		resultWhat = header;
		resultLine = header;
		// Sets of the measuring whose frames weren't generated, which aren't in the times
		const auto failures = [](const Variant& v)
			{ return v.failures ? std::format(" ({} times not generated: {})", v.failures, Short(v.failure, 80)) : ""; };
		variants[0].failures += variants[1].failures;
		if (variants[0].failure.empty())
			variants[0].failure = variants[1].failure;
		resultLine += std::format(" | now {:.2f} ms{}", resultRows[0].ms, failures(variants[0]));
		resultRows[0].difference = failures(variants[0]);
		Log::Info("Test: now {:.3f} ms, {} rounds. Ran: {}", resultRows[0].ms, rounds.size(), Ran(variants[0].ran));

		for (size_t i = 2; i < variants.size(); i++)
		{
			const auto& variant = variants[i];
			std::vector<double> ratios, times;
			for (const auto& round : rounds)
				if (const Times base = InRound(round, variant.base); base.count && round[i].count)
					ratios.push_back(round[i].Mean() / base.Mean()), times.push_back(round[i].Mean());
			if (ratios.size() < 3)
			{
				failed.push_back({ variant.name, 0.0f, "not measured" + failures(variant) });
				continue;
			}

			std::string difference = Percent(Trimmed(ratios));
			if (variant.base)
				difference += " over " + variants[variant.base].name;
			difference += failures(variant);
			const std::string name = variant.name + variant.what;
			Log::Info("Test: {} {:.3f} ms, {}. Ran: {}", name, Trimmed(times), difference, Ran(variant.ran));
			resultLine += std::format(" | {} {}", name, difference);
			resultRows.push_back({ name, float(Trimmed(times)), std::move(difference) });
		}

		resultNoise = std::format("{:.1f}%", noise);
		noisy = noise > 2.0;
		for (const auto& row : failed)
		{
			resultLine += std::format(" | {} {}", row.name, row.difference);
			resultRows.push_back(row);
		}
		// Why a row isn't there
		const std::string lost = Short(NetworkPort::NotCreated(situation.device), 120);
		const std::string end = (lost.empty() ? "" : " | not created: " + lost) + " | noise " + resultNoise;
		resultLine = Short(resultLine, LineLimit - end.size()) + end;
		resultPasses = PassesLine();
		Log::Info("{}", resultLine);
		if (!resultPasses.empty())
			Log::Info("{}", resultPasses);
		message.clear();
		Reset();
	}

	// Something ends the test before it's through. What was measured until Splitting is a result
	void Over(std::string why)
	{
		if (state < State::Splitting)
			return End(std::move(why));
		Log::Info("Test: {}, after its measurements", why);
		Finish();
	}

	// Rounds with times of the settings as they are. The others were in a menu or a cut
	size_t GoodRounds()
	{
		return size_t(std::ranges::count_if(rounds, [](const auto& round) { return round[0].count && round[1].count; }));
	}

	ULONGLONG MeasuringMs() { return MeasureMs * (std::max)(variants.size(), LeastVariants); }

	// No set for a while: the game stopped generating, whoever notices first
	bool GoneQuiet(ULONGLONG now)
	{
		if (state <= State::Waiting || now - lastSetAt <= GapMs)
			return false;
		Over("The game stopped generating frames before the test was done");
		return true;
	}

	void Shuffle()
	{
		for (size_t i = order.size(); i > 1; i--)
		{
			random = random * 1664525u + 1013904223u;
			std::swap(order[i - 1], order[(random >> 16) % i]);
		}
	}

	// A cycle of Preparing is through: whether every variant ran the same in it as in the one before, with nothing being compiled
	bool Steady()
	{
		const bool steady = std::ranges::all_of(variants, [](const Variant& v) { return v.steady && v.seen; });
		for (auto& v : variants)
			v.steady = true;
		return steady;
	}

	// The variant of the set that begins
	void Advance(ULONGLONG now)
	{
		if (step == order.size() * Hold)
		{
			step = 0;
			if (state == State::Preparing && Steady())
			{
				if (const auto& now = variants[0].failure.empty() ? variants[1] : variants[0]; !now.failure.empty())
					return End("The frames aren't generated any more: " + now.failure);
				Prune();
				header = Header(variants[0].ran);
				driver = D3D12OnVk::DriverInfo(situation.device);
				order.resize(variants.size());
				for (size_t i = 0; i < order.size(); i++)
					order[i] = i;
				current = 0;
				state = State::Measuring;
				startedAt = now;
			}
			else if (state == State::Preparing && now - startedAt > PrepareLimitMs)
				return End("What runs didn't settle in two minutes, the test needs a steadier scene");
			else if (state == State::Measuring &&
				(fixedRounds ? rounds.size() >= fixedRounds : now - startedAt >= MeasuringMs() &&
					(GoodRounds() >= LeastRounds || now - startedAt >= 2 * MeasuringMs())))
			{
				state = State::Splitting;
				readingSets = splitDone = 0;
				splitAt = now;
				return;
			}

			if (state == State::Measuring)
			{
				Shuffle();
				rounds.emplace_back(variants.size());
			}
		}

		current = order[step / Hold];
		step++;
	}
} // namespace

Tweaks SpeedTest::XeFGAlone(Tweaks tweaks)
{
	tweaks.sharpBlend = tweaks.cleanUi = tweaks.motionMap = tweaks.halfInputs = false;
	tweaks.shareFlows = tweaks.kernels = tweaks.paddedSplat = tweaks.share = false;
	tweaks.ownFlows = true;
	return tweaks;
}

bool SpeedTest::Running() { return state != State::Idle; }

Tweaks SpeedTest::BeginSet(const void* caller, ID3D12Device* device, uint64_t realFrame)
{
	const Tweaks own = Own(device);
	if (state == State::Idle)
		return own;

	std::scoped_lock lock(mutex);
	const ULONGLONG now = GetTickCount64();
	if (state == State::Waiting)
	{
		// The first sets are the user's own, they tell what there is to test
		generator = caller;
		settings = CurrentSettings(own);
		frame = realFrame;
		lastSetAt = now;
		situation = {};
		return own;
	}

	if (state == State::Idle || caller != generator || GoneQuiet(now))
		return own;

	lastSetAt = now;
	if (CurrentSettings(own) != settings)
	{
		Over("A setting changed, the test stopped");
		return own;
	}

	// The last set's end never came
	if (inSet && state == State::Preparing)
		variants[current].steady = false;
	inSet = false;

	if (state == State::Reading)
	{
		if (tags.empty() || ++readingSets > ReadingSets)
			Finish();
		return own;
	}

	if (state != State::Splitting)
		Advance(now);
	if (state == State::Splitting)
	{
		const ULONGLONG since = now - splitAt;
		if (since >= SplitLimitMs || (since >= SplitMs && splitDone >= SplitSets))
		{
			state = State::Reading;
			return own;
		}
		frame = lastFrame = realFrame;
		inSet = true;
		Tweaks tweaks = own;
		tweaks.split = true;
		return tweaks;
	}
	if (state != State::Preparing && state != State::Measuring)
		return own;

	frame = lastFrame = realFrame;
	inSet = true;
	Tweaks tweaks = variants[current].tweaks;
	tweaks.choice.trial = tweaks != own;
	return tweaks;
}

void SpeedTest::Captured(const void* caller, const Situation& now)
{
	if (state == State::Idle)
		return;

	std::scoped_lock lock(mutex);
	if (state == State::Idle || caller != generator)
		return;

	if (state == State::Waiting)
	{
		situation = now;
		return;
	}

	if (now.context != situation.context || now.device != situation.device || now.frames != situation.frames ||
		now.width != situation.width || now.height != situation.height || now.path != situation.path)
		Over("XeFG was recreated or the number of generated frames changed, the test stopped");
}

void SpeedTest::EndSet(const void* caller, bool complete, const std::string& failure, uint32_t ran, uint32_t intervals)
{
	if (state == State::Idle)
		return;

	std::scoped_lock lock(mutex);
	if (state == State::Idle || caller != generator)
		return;

	if (state == State::Waiting)
	{
		if (!complete || !situation.context)
			return;

		message.clear();
		header = Header(ran);
		Log::Info("Test: starting");
		MakeVariants();
		order.resize(variants.size());
		for (size_t i = 0; i < order.size(); i++)
			order[i] = i;
		step = 0;
		current = 0;
		firstFrame = lastFrame = frame + 1;
		startedAt = GetTickCount64();
		state = State::Preparing;
		return;
	}

	if (!inSet)
		return;
	inSet = false;
	complete = complete && NetworkPort::Progress().total == 0 && NetworkPort::KernelSetsSettled();

	if (state == State::Splitting)
	{
		if (complete && ran == variants[0].ran)
		{
			tags[frame] = { .round = 0, .variant = 0, .intervals = intervals, .split = true };
			splitDone++;
		}
		return;
	}

	const uint32_t part = (step - 1) % Hold;
	if (part < Hold - Counted)
		return;

	auto& variant = variants[current];
	if (state == State::Preparing)
	{
		// One that fails each time for the same reason is as steady as one that runs
		variant.steady = variant.steady && (complete || !failure.empty()) && variant.seen && variant.ran == ran && variant.failure == failure;
		variant.seen = true;
		variant.ran = ran;
		variant.failure = failure;
	}
	else if (!failure.empty())
	{
		variant.failures++;
		variant.failure = failure;
	}
	// One that ran something else, after a cut, isn't of its variant
	else if (complete && variant.ran == ran)
		tags[frame] = { .round = rounds.size() - 1, .variant = current, .intervals = intervals };
}

void SpeedTest::Gone(const void* caller)
{
	std::scoped_lock lock(mutex);
	if (state > State::Waiting && caller == generator)
		Over("The game turned frame generation off, the test stopped");
}

void SpeedTest::Shutdown()
{
	std::scoped_lock lock(mutex);
	if (state > State::Waiting)
		Over("The game shut frame generation down, the test stopped");
}

bool SpeedTest::Timed(uint64_t timedFrame, float ms, uint32_t intervals)
{
	std::scoped_lock lock(mutex);
	if (const auto tag = tags.find(timedFrame); tag != tags.end())
	{
		auto& t = tag->second;
		if (t.split)
		{
			if (t.intervals == intervals && t.splits == situation.frames)
			{
				// What the capture list took is in none of the passes
				t.passes[Timing::Rest] = ms;
				for (double& pass : t.passes)
					pass *= 1000.0 / situation.frames;
				splits.push_back(t.passes);
			}
		}
		else if (t.intervals == intervals)
		{
			auto& times = rounds[t.round][t.variant];
			times.sum += ms;
			times.count++;
		}
		tags.erase(tag);
	}
	return timedFrame >= firstFrame && timedFrame <= lastFrame;
}

void SpeedTest::TimedPasses(uint64_t timedFrame, const float (&ms)[Timing::Passes])
{
	std::scoped_lock lock(mutex);
	const auto tag = tags.find(timedFrame);
	if (tag == tags.end() || !tag->second.split)
		return;
	tag->second.splits++;
	for (uint32_t pass = 0; pass < Timing::Passes; pass++)
		tag->second.passes[pass] += ms[pass];
}

void SpeedTest::Start()
{
	std::scoped_lock lock(mutex);
	if (state != State::Idle)
		return;
	message.clear();
	resultRows.clear();
	resultLine.clear();
	resultPasses.clear();
	state = State::Waiting;
}

void SpeedTest::Stop()
{
	std::scoped_lock lock(mutex);
	if (state != State::Idle)
		End("Stopped");
}

View SpeedTest::Get()
{
	std::scoped_lock lock(mutex);
	const ULONGLONG now = GetTickCount64();
	GoneQuiet(now);

	View view;
	view.state = state;
	if (view.state == State::Measuring)
	{
		const float least = fixedRounds ? float(rounds.size() - 1) / float(fixedRounds) : float(GoodRounds()) / float(LeastRounds);
		const float measured = (std::min)(1.0f, fixedRounds ? least : (std::min)(least, float(now - startedAt) / float(MeasuringMs())));
		const float ms = measured > 0.02f ? float(now - startedAt) / measured : float(MeasuringMs());
		view.progress = measured * ms / (ms + SplitMs);
		view.seconds = uint32_t(((1.0f - measured) * ms + SplitMs) / 1000.0f) + 1;
	}
	else if (view.state >= State::Splitting)
	{
		const ULONGLONG since = (std::min)(now - splitAt, SplitMs), all = splitAt - startedAt + SplitMs;
		view.progress = float(splitAt - startedAt + since) / float(all);
		view.seconds = uint32_t((SplitMs - since) / 1000) + 1;
	}
	view.message = message;
	view.rows = resultRows;
	view.what = resultWhat;
	view.noise = resultNoise;
	view.noisy = noisy;
	view.line = resultLine;
	view.passes = resultPasses;
	return view;
}
