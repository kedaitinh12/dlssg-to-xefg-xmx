// SPDX-License-Identifier: GPL-3.0-or-later
//
// O1b: src/OverlapPacerPolicy.h, and the release point of src/OverlapPolicy.h that XEFG_OVERLAP_RELEASE moves.
//   - a wait aims at the mark before the last, once per mark, and never at a value that nobody signals
//   - only the game's own submit on the marking thread waits: not another thread, not Streamline's plugins, not a frame generation list
//   - timeouts, a removed device, switching off and on, M1's off blocks, a pair without an early release
//   - 100,000 random runs against a simulated GPU

#include "OverlapPacerPolicy.h"
#include "OverlapPolicy.h"

#include <cstdio>
#include <random>
#include <string>

static int gChecks = 0;
static int gFailures = 0;

#define CHECK(expr) do { \
	++gChecks; \
	if (!(expr)) { \
		++gFailures; \
		if (gFailures < 30) \
			std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr); \
	} \
} while (0)

using namespace OverlapPacerPolicy;

namespace
{
constexpr uint32_t kGame = 10u;
constexpr uint32_t kPresent = 20u;

MarkInput In(bool released = true, bool enabled = true, bool holdOff = false, uint32_t tid = kGame)
{
	MarkInput in{};
	in.tid = tid;
	in.enabled = enabled;
	in.releasedEarly = released;
	in.holdOff = holdOff;
	return in;
}

SubmitResult GameSubmit(Pacer& p, uint64_t completed, uint32_t tid = kGame, bool internal = false, bool eval = false)
{
	return p.OnSubmit(tid, internal, eval, [&]() { return completed; });
}

void TestBasics()
{
	Pacer p;
	// Off: nothing at all, and no fence is asked for
	CHECK(!p.WantsFence(false, true));
	CHECK(!p.OnMark(In(true, false)).signal && !p.On() && !p.Watching());
	// On, but the queue isn't released early (2x): the same
	CHECK(!p.WantsFence(true, false));
	CHECK(!p.OnMark(In(false)).signal && !p.On());

	CHECK(p.WantsFence(true, true));
	auto m = p.OnMark(In());
	CHECK(m.signal && m.value == 1u && m.turnedOn && !m.turnedOff);
	// Nothing of ours is before the first mark
	CHECK(GameSubmit(p, 0u).action == SubmitAction::None);

	for (uint64_t n = 2u; n < 40u; ++n)
	{
		m = p.OnMark(In());
		CHECK(m.signal && m.value == n && !m.turnedOn);
		if (n % 2u == 0u)
		{
			// The GPU is behind: wait for the frame before this one, never for this one
			const auto s = GameSubmit(p, n - 2u);
			CHECK(s.action == SubmitAction::Wait && s.value == n - 1u);
			CHECK(p.OnWaitDone(1.5, true, s.generation) == WaitOutcome::Counted);
		}
		else
			CHECK(GameSubmit(p, n - 1u).action == SubmitAction::None);
		// Once per mark
		CHECK(GameSubmit(p, 0u).action == SubmitAction::None);
	}
	CHECK(p.CurrentStats().waits == 19u && p.CurrentStats().frames == 38u && p.CurrentStats().noSubmit == 0u);
	CHECK(std::string(FormatStatsJson(p.CurrentStats())) ==
		"overlap_pacing_stats {\"frames\":38,\"waits\":19,\"avg_ms\":1.50,\"max_ms\":1.50,\"timeouts\":0,\"skipped_caller\":0,\"no_submit\":0,"
		"\"gen1_seen\":0,\"gen1_behind_game\":0}");
}

void TestWhoWaits()
{
	Pacer p;
	p.OnMark(In());
	p.OnMark(In());
	CHECK(GameSubmit(p, 0u, kPresent).action == SubmitAction::None);               // Another thread
	CHECK(GameSubmit(p, 0u, kPresent, true).action == SubmitAction::None);
	CHECK(GameSubmit(p, 0u, kGame, true).action == SubmitAction::SkipCaller);      // Streamline on the game's thread
	CHECK(GameSubmit(p, 0u, kGame, false, true).action == SubmitAction::None);     // A frame generation list
	CHECK(p.Pending());
	const auto s = GameSubmit(p, 0u);
	CHECK(s.action == SubmitAction::Wait && s.value == 1u);
	CHECK(p.CurrentStats().skippedCaller == 1u);

	// The first generated frame's submit came before the game's own, then after it, then not at all
	CHECK(p.CurrentStats().gen1Seen == 1u && p.CurrentStats().gen1BehindGame == 0u);
	p.OnMark(In());
	GameSubmit(p, 9u);
	GameSubmit(p, 9u, kPresent, true);
	GameSubmit(p, 9u, kPresent, true);
	CHECK(p.CurrentStats().gen1Seen == 2u && p.CurrentStats().gen1BehindGame == 1u && !p.Watching());
	p.OnMark(In());
	for (uint32_t i = 0; i < kMaxLooks + 2u; ++i)
		GameSubmit(p, 9u);
	CHECK(!p.Watching() && p.CurrentStats().gen1Seen == 2u);
}

void TestTimeouts()
{
	Pacer p;
	p.OnMark(In());
	uint64_t n = 1u;
	for (uint32_t i = 1; i <= kTimeoutsToPause; ++i)
	{
		p.OnMark(In());
		++n;
		const auto s = GameSubmit(p, 0u);
		CHECK(s.action == SubmitAction::Wait);
		CHECK(p.OnWaitDone(100.0, false, s.generation) == (i == kTimeoutsToPause ? WaitOutcome::Paused : WaitOutcome::Counted));
	}
	CHECK(p.PausedByTimeouts());
	CHECK(std::string(StatusReason(true, nullptr, p)) == "paused_timeouts");
	// Only signals, until the GPU has caught up
	for (int i = 0; i < 5; ++i)
	{
		CHECK(p.OnMark(In()).signal);
		++n;
		CHECK(GameSubmit(p, n - 3u).action == SubmitAction::None);
	}
	p.OnMark(In());
	++n;
	CHECK(GameSubmit(p, n - 1u).action == SubmitAction::None && !p.PausedByTimeouts());
	p.OnMark(In());
	++n;
	CHECK(GameSubmit(p, n - 2u).action == SubmitAction::Wait);
	CHECK(p.CurrentStats().timeouts == kTimeoutsToPause);

	// A timeout in between doesn't add up
	Pacer q;
	q.OnMark(In());
	for (int i = 0; i < 12; ++i)
	{
		q.OnMark(In());
		const auto s = GameSubmit(q, 0u);
		CHECK(s.action == SubmitAction::Wait);
		CHECK(q.OnWaitDone(5.0, i % 3 == 0, s.generation) == WaitOutcome::Counted);
	}
	// A removed device answers UINT64_MAX
	q.OnMark(In());
	CHECK(GameSubmit(q, kDeviceRemoved).action == SubmitAction::None);
}

void TestStops()
{
	Pacer p;
	p.OnMark(In());
	p.OnMark(In());
	auto s = GameSubmit(p, 0u);
	// The overlap ends, the option goes off or the device goes while a thread waits: its result counts for nothing
	p.Stop();
	CHECK(p.OnWaitDone(3.0, false, s.generation) == WaitOutcome::Stale && p.CurrentStats().waits == 0u);
	CHECK(!p.On() && !p.Watching() && GameSubmit(p, 0u).action == SubmitAction::None);

	// On again: the values go on, and the first mark doesn't wait for one of before
	auto m = p.OnMark(In());
	CHECK(m.turnedOn && m.value == 3u);
	CHECK(p.OnWaitDone(3.0, true, s.generation) == WaitOutcome::Stale);
	CHECK(GameSubmit(p, 0u).action == SubmitAction::None);
	p.OnMark(In());
	s = GameSubmit(p, 0u);
	CHECK(s.action == SubmitAction::Wait && s.value == 3u);
	p.OnWaitDone(1.0, true, s.generation);

	// The option off: the next mark ends it, and a pending wait doesn't come any more
	p.OnMark(In());
	m = p.OnMark(In(true, false));
	CHECK(!m.signal && m.turnedOff && std::string(m.turnedOff) == "off");
	CHECK(GameSubmit(p, 0u).action == SubmitAction::None);

	// No early release for kDisarmAfterMarks marks: goes on signalling until then
	p.OnMark(In());
	for (uint32_t i = 0; i < kDisarmAfterMarks; ++i)
		CHECK(p.OnMark(In(false)).signal);
	m = p.OnMark(In(false));
	CHECK(!m.signal && m.turnedOff && std::string(m.turnedOff) == "no_early_release");

	// A pair that isn't released early (camera cut, M1) doesn't hold the game up
	p.OnMark(In());
	p.OnMark(In());
	p.SkipPair();
	CHECK(GameSubmit(p, 0u).action == SubmitAction::None);
	const uint64_t before = p.CurrentStats().noSubmit;
	p.OnMark(In());
	CHECK(p.CurrentStats().noSubmit == before);

	// M1's off block: signals go on, nothing waits, the pacing stays on; the next on block waits from its first mark
	for (int i = 0; i < 20; ++i)
	{
		CHECK(p.OnMark(In(true, true, true)).signal);
		CHECK(GameSubmit(p, 0u).action == SubmitAction::None);
		CHECK(StatusReason(true, nullptr, p) == nullptr);
	}
	p.OnMark(In());
	CHECK(GameSubmit(p, 0u).action == SubmitAction::Wait);
}

void TestNoSubmit()
{
	Pacer p;
	p.OnMark(In());
	for (uint32_t i = 0; i < kNoSubmitMarks; ++i)
	{
		CHECK(!p.NoSubmitFound());
		p.OnMark(In());
		GameSubmit(p, 0u, kPresent);
	}
	p.OnMark(In());
	CHECK(p.NoSubmitFound() && std::string(StatusReason(true, nullptr, p)) == "no_submit");
	GameSubmit(p, 0u);
	CHECK(!p.NoSubmitFound() && StatusReason(true, nullptr, p) == nullptr);
	CHECK(std::string(StatusReason(false, nullptr, p)) == "off");
	CHECK(std::string(StatusReason(true, "2x", p)) == "2x");
	p.Stop();
	CHECK(std::string(StatusReason(true, nullptr, p)) == "no_early_release");

	Stats out{};
	Pacer q;
	uint32_t taken = 0u;
	for (uint64_t i = 0; i <= 2u * kStatsFrames; ++i)
	{
		q.OnMark(In());
		GameSubmit(q, i);
		if (q.TakeStats(out))
		{
			++taken;
			CHECK(out.frames == kStatsFrames && out.waits == 0u);
		}
	}
	CHECK(taken == 2u);
}

void TestModules()
{
	CHECK(IsInternalModule(L"C:\\Game\\sl.dlss_g.dll"));
	CHECK(IsInternalModule(L"C:\\Game\\SL.Common.DLL"));
	CHECK(!IsInternalModule(L"C:\\Game\\sl.interposer.dll")); // Wraps the game's queue: the game's own submits come through it
	CHECK(IsInternalModule(L"C:\\Game\\libxess_fg.dll"));
	CHECK(IsInternalModule(L"C:/Game/nvngx_dlssg.dll"));
	CHECK(IsInternalModule(L"C:\\ProgramData\\NVIDIA\\NGX\\_nvngx.dll"));
	CHECK(IsInternalModule(L"C:\\Windows\\System32\\dxgi.dll"));
	CHECK(IsInternalModule(L"C:\\WINDOWS\\SYSTEM32\\D3D12.dll"));
	CHECK(IsInternalModule(L"C:\\Game\\D3D12\\D3D12Core.dll"));
	CHECK(!IsInternalModule(L"C:\\Game\\dxgi.dll")); // ReShade or OptiScaler
	CHECK(!IsInternalModule(L"C:\\Game\\d3d12.dll"));
	CHECK(!IsInternalModule(L"C:\\Game\\system32game\\dxgi.dll"));
	CHECK(!IsInternalModule(L"C:\\Game\\Game-Win64-Shipping.exe"));
	CHECK(!IsInternalModule(L"C:\\sl.game\\game.exe"));
	CHECK(!IsInternalModule(L"dxgi.dll") && IsInternalModule(L"sl.reflex.dll") && !IsInternalModule(L""));

	CHECK(ParsePacingEnv(L"1") == 1 && ParsePacingEnv(L"off") == 0 && ParsePacingEnv(L"") == -1 && ParsePacingEnv(L"3") == -1);
}

void TestReleasePoint()
{
	using OverlapPolicy::ReleaseAfterEval;
	for (uint32_t n = 0; n <= 5u; ++n)
	{
		CHECK(ReleaseAfterEval(n, 0u) == ReleaseAfterEval(n));
		for (uint32_t later = 1; later <= 3u; ++later)
		{
			const uint32_t k = ReleaseAfterEval(n, later);
			if (n < 2u)
				CHECK(k == 0u); // 2x has nothing to overlap
			else
				CHECK(k >= ReleaseAfterEval(n) && k < n && (k == later || k == n - 1u || later < ReleaseAfterEval(n)));
		}
	}
	OverlapPolicy::StateMachine sm;
	sm.releaseLater = 2u;
	sm.Arm(0u);
	sm.OnFgWaitA(1u);
	CHECK(!sm.OnEvalSubmit(1u, 3u, true, 0u).shouldSignalF);
	CHECK(sm.OnEvalSubmit(2u, 3u, true, 0u).shouldSignalF);
}

// A game, its GPU and everything that can come in between, at random. The GPU completes the game's marks in order and late.
void Fuzz()
{
	std::mt19937 rng(20261223u);
	const auto chance = [&](uint32_t percent) { return rng() % 100u < percent; };
	uint64_t waits = 0u;
	for (uint32_t run = 0; run < 100000u; ++run)
	{
		Pacer p;
		uint64_t signalled = 0u; // Queued on the game's queue
		uint64_t completed = 0u;
		uint64_t firstOfThisOn = 0u;
		uint64_t lastWaited = 0u;
		uint32_t marks = 0u;
		bool enabled = true;
		for (uint32_t step = 0; step < 40u; ++step)
		{
			if (chance(4u))
				enabled = !enabled;
			if (chance(2u))
				p.Stop();
			const auto m = p.OnMark(In(chance(85u), enabled, chance(10u), chance(95u) ? kGame : kGame + 1u));
			if (m.signal)
			{
				CHECK(m.value == signalled + 1u); // P never goes back, not after a stop either
				signalled = m.value;
				if (m.turnedOn)
					firstOfThisOn = m.value;
				++marks;
			}
			if (chance(8u))
				p.SkipPair();
			if (completed < signalled && chance(70u))
				completed += 1u + rng() % (signalled - completed);
			uint32_t waited = 0u;
			for (uint32_t i = rng() % 5u; i > 0u; --i)
			{
				const bool internal = chance(20u);
				const bool eval = chance(10u);
				const uint32_t tid = chance(80u) ? kGame : kPresent;
				const auto s = p.OnSubmit(tid, internal, eval, [&]() { return chance(1u) ? kDeviceRemoved : completed; });
				if (s.action != SubmitAction::Wait)
					continue;
				++waited;
				++waits;
				CHECK(tid == kGame && !internal && !eval && enabled);
				CHECK(s.value + 1u == signalled);                       // The mark before the last
				CHECK(s.value >= firstOfThisOn && s.value > lastWaited); // And one of ours, which the GPU will come to
				CHECK(s.value > completed);
				lastWaited = s.value;
				const bool stopped = chance(3u);
				if (stopped)
					p.Stop();
				const bool reached = chance(90u);
				if (reached)
					completed = std::max(completed, s.value);
				CHECK((p.OnWaitDone(1.0, reached, s.generation) == WaitOutcome::Stale) == stopped);
			}
			CHECK(waited <= 1u);
		}
		CHECK(p.CurrentStats().frames + p.CurrentStats().noSubmit <= marks);
	}
	CHECK(waits > 150000u);
}
} // namespace

int main()
{
	TestBasics();
	TestWhoWaits();
	TestTimeouts();
	TestStops();
	TestNoSubmit();
	TestModules();
	TestReleasePoint();
	Fuzz();
	std::printf("overlap_pacer_test: %d checks, %d failed\n", gChecks, gFailures);
	return gFailures ? 1 : 0;
}
