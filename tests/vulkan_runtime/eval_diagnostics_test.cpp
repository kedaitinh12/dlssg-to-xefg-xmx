// SPDX-License-Identifier: GPL-3.0-or-later
//
// Linux unit tests for src/EvalDiagnosticsPolicy.h (v17r58d):
//   - Outcome counters (Interpolated, NoContext, MissingPair, Warning, Cooldown, Disabled, Failed)
//   - 300-real-frame periodic summary cadence & formatting
//   - 3-eval state-transition window (first_eval, multiframe_change, interp_off/on, reset, context_recreated)
//   - >=1s gap detection
//   - ExecuteErrorDeduper suppression, code-change summary, recovery flush, and forceLog

#include "EvalDiagnosticsPolicy.h"

#include <cstdio>
#include <string>

namespace
{
int gChecks = 0;
int gFailed = 0;

#define CHECK(expr) do { \
	++gChecks; \
	if (!(expr)) { \
		++gFailed; \
		std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr); \
	} \
} while (0)
} // namespace

int main()
{
	using namespace EvalDiag;

	// 1. First-eval 3-frame diagnostic window + normal frames outside window
	{
		Tracker t{};
		auto e1 = t.OnEvalStart(1000u, 3u, true, false);
		CHECK(!e1.gapDetected && e1.inDiagWindow && std::string(e1.transitionReason) == "first_eval");
		auto e2 = t.OnEvalStart(1016u, 3u, true, false);
		CHECK(!e2.gapDetected && e2.inDiagWindow);
		auto e3 = t.OnEvalStart(1032u, 3u, true, false);
		CHECK(!e3.gapDetected && e3.inDiagWindow);
		auto e4 = t.OnEvalStart(1048u, 3u, true, false);
		CHECK(!e4.gapDetected && !e4.inDiagWindow);

		// MultiFrameCount change re-arms 3-eval window
		auto e5 = t.OnEvalStart(1064u, 2u, true, false);
		CHECK(e5.inDiagWindow && std::string(e5.transitionReason) == "multiframe_change");
		CHECK(t.OnEvalStart(1080u, 2u, true, false).inDiagWindow);
		CHECK(t.OnEvalStart(1096u, 2u, true, false).inDiagWindow);
		CHECK(!t.OnEvalStart(1112u, 2u, true, false).inDiagWindow);

		// EnableInterp toggle re-arms window
		auto eOff = t.OnEvalStart(1128u, 2u, false, false);
		CHECK(eOff.inDiagWindow && std::string(eOff.transitionReason) == "interp_off");
		auto eOn = t.OnEvalStart(1144u, 2u, true, false);
		CHECK(eOn.inDiagWindow && std::string(eOn.transitionReason) == "interp_on");

		// Drain remaining window
		CHECK(t.OnEvalStart(1160u, 2u, true, false).inDiagWindow);
		CHECK(t.OnEvalStart(1176u, 2u, true, false).inDiagWindow);
		CHECK(!t.OnEvalStart(1192u, 2u, true, false).inDiagWindow);

		// Reset re-arms window
		auto eReset = t.OnEvalStart(1208u, 2u, true, true);
		CHECK(eReset.inDiagWindow && std::string(eReset.transitionReason) == "reset");

		// Drain
		(void)t.OnEvalStart(1224u, 2u, true, false);
		(void)t.OnEvalStart(1240u, 2u, true, false);
		CHECK(!t.OnEvalStart(1256u, 2u, true, false).inDiagWindow);

		// OnContextRecreated re-arms window
		t.OnContextRecreated();
		auto eCtx = t.OnEvalStart(1272u, 2u, true, false);
		CHECK(eCtx.inDiagWindow && std::string(eCtx.transitionReason) == "context_recreated");
	}

	// 2. Gap detection (>= 1000 ms)
	{
		Tracker t{};
		CHECK(!t.OnEvalStart(5000u, 1u, true, false).gapDetected);
		CHECK(!t.OnEvalStart(5999u, 1u, true, false).gapDetected);
		auto g = t.OnEvalStart(6999u, 1u, true, false);
		CHECK(g.gapDetected && g.gapMs == 1000u);
		auto g2 = t.OnEvalStart(9500u, 1u, true, false);
		CHECK(g2.gapDetected && g2.gapMs == 2501u);
	}

	// 3. Outcome counters & 300-real-frame summary cadence (e.g. 4x MFG = 3 evals per real frame)
	{
		Tracker t{};
		uint32_t summaries = 0u;
		for (uint32_t rf = 0u; rf < 600u; ++rf)
		{
			if (t.RecordOutcome(EvalOutcome::Interpolated, /*isRealFrameStart=*/true)) ++summaries;
			if (t.RecordOutcome(EvalOutcome::Interpolated, /*isRealFrameStart=*/false)) ++summaries;
			if (t.RecordOutcome(EvalOutcome::Interpolated, /*isRealFrameStart=*/false)) ++summaries;
		}
		CHECK(summaries == 2u);
		CHECK(t.RealFrames() == 600u && t.TotalEvals() == 1800u && t.InterpolatedCount() == 1800u);

		(void)t.RecordOutcome(EvalOutcome::NoContext, false);
		(void)t.RecordOutcome(EvalOutcome::MissingPair, false);
		(void)t.RecordOutcome(EvalOutcome::Warning, false);
		(void)t.RecordOutcome(EvalOutcome::Cooldown, false);
		(void)t.RecordOutcome(EvalOutcome::Disabled, false);
		(void)t.RecordOutcome(EvalOutcome::Failed, false);
		const std::string s = t.FormatSummary("D3D12", "release");
		CHECK(s.find("[D3D12/release]") != std::string::npos);
		CHECK(s.find("no_ctx=1 missing_pair=1 warn=1 cooldown=1 disabled=1 fail=1") != std::string::npos);
	}

	// 4. ExecuteErrorDeduper: suppress repeated codes, report count on change/recovery/forceLog
	{
		ExecuteErrorDeduper d{};
		auto r1 = d.Record(-100, false);
		CHECK(r1.shouldLog && !r1.hasPrevSummary);

		// 1240 repeated -100 errors -> suppressed
		for (int i = 0; i < 1240; ++i)
		{
			auto r = d.Record(-100, false);
			CHECK(!r.shouldLog && !r.hasPrevSummary);
		}

		// Code changes to -200 -> logs AND reports prevCode=-100 suppressed 1240x
		auto r2 = d.Record(-200, false);
		CHECK(r2.shouldLog && r2.hasPrevSummary && r2.prevCode == -100 && r2.prevSuppressed == 1240u);

		// 5 more -200 errors, then forceLog (inside transition window) flushes them
		for (int i = 0; i < 5; ++i)
			CHECK(!d.Record(-200, false).shouldLog);
		auto rForce = d.Record(-200, /*forceLog=*/true);
		CHECK(rForce.shouldLog && rForce.hasPrevSummary && rForce.prevCode == -200 && rForce.prevSuppressed == 5u);

		// 3 more -200 errors, then OnSuccess reports recovery
		for (int i = 0; i < 3; ++i)
			CHECK(!d.Record(-200, false).shouldLog);
		auto rRec = d.OnSuccess();
		CHECK(rRec.hasPrevSummary && rRec.prevCode == -200 && rRec.prevSuppressed == 3u);

		// After recovery, same code -200 logs fresh
		auto rAgain = d.Record(-200, false);
		CHECK(rAgain.shouldLog && !rAgain.hasPrevSummary);
	}

	std::printf("eval_diagnostics_test: %d checks, %d failed\n", gChecks, gFailed);
	return gFailed == 0 ? 0 : 1;
}
