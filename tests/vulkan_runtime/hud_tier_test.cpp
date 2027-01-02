#include <cstring>
#include "CadenceDiagnostics.h"
#include "HudGrain.h"
#include "HudTierPolicy.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <initializer_list>
#include <string_view>

namespace
{
	int gChecks = 0;
	int gFailures = 0;

	void Check(bool cond, const char* expr, int line)
	{
		++gChecks;
		if (!cond)
		{
			++gFailures;
			std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
		}
	}
}

#define CHECK(expr) Check((expr), #expr, __LINE__)

int main()
{
	using namespace HudTier;

	// 1. Healthy game HUDless in Auto mode -> Tier 1 Native + lightweight Diff Guard (zero Tier 3 overhead).
	{
		StateMachine sm;
		Inputs in{};
		in.mode = Mode::Auto;
		in.hudlessUiEnabled = true;
		in.hasGameHudless = true;
		in.hudlessStructurallyValid = true;
		in.gpuComputeAvailable = true;
		in.toneMapMatchAvailable = true;

		const auto d = sm.Evaluate(in);
		CHECK(d.activeTier == ActiveTier::Tier1Native);
		CHECK(d.useXeFgNativeUi);
		CHECK(!d.useHudlessAsSceneSource);
		CHECK(!d.runToneMapMatch);
		CHECK(d.runHudDiffGuard);
		CHECK(!d.runHudDiffComposite);
		CHECK(!d.runStaticHudUpdate);
		CHECK(!d.runStaticHudComposite);

		// HUD alpha blending is Tier 2's: Auto takes that one for it, but not for the price of the hardware WMMA route
		in.hudAlpha = true;
		const auto a = sm.Evaluate(in);
		CHECK(a.activeTier == ActiveTier::Tier2DiffComposite && a.useHudlessAsSceneSource && a.runHudDiffComposite && !a.useXeFgNativeUi);
		CHECK(std::string_view(a.reason) == "hud-alpha -> tier2-diff-composite");
		in.preferNativeForWmma = true;
		CHECK(sm.Evaluate(in).activeTier == ActiveTier::Tier1Native);
		in.preferNativeForWmma = false;
		in.mode = Mode::Tier1NativeOnly;
		CHECK(sm.Evaluate(in).activeTier == ActiveTier::Tier1Native);
		in.mode = Mode::Auto;
		in.gpuComputeAvailable = false;
		CHECK(sm.Evaluate(in).activeTier == ActiveTier::Tier1Native);
	}

	// 2. Color/tonemap-mismatched HUDless (>38% diff for 6 frames, e.g. RenoDX HDR) ->
	//    Tier 3 Hybrid (Tone-Map Match for dynamic/HDR UI + Static Mask for fixed UI).
	//    If even matched output fails >38% for 6 frames -> stays Tier 3 Hybrid with Static Mask only.
	{
		StateMachine sm;
		Inputs in{};
		in.mode = Mode::Auto;
		in.hudlessUiEnabled = true;
		in.hasGameHudless = true;
		in.hudlessStructurallyValid = true;
		in.gpuComputeAvailable = true;
		in.toneMapMatchAvailable = true;

		for (int i = 0; i < 5; ++i)
			sm.FeedHudDiffFraction(0.55f, false);
		CHECK(sm.Evaluate(in).activeTier == ActiveTier::Tier1Native);

		sm.FeedHudDiffFraction(0.55f, false);
		const auto dHybrid = sm.Evaluate(in);
		CHECK(dHybrid.activeTier == ActiveTier::Tier3Hybrid);
		CHECK(!dHybrid.useXeFgNativeUi);
		CHECK(dHybrid.useHudlessAsSceneSource);
		CHECK(dHybrid.runToneMapMatch);
		CHECK(dHybrid.runHudDiffComposite);
		CHECK(dHybrid.runHudDiffGuard);
		CHECK(dHybrid.runStaticHudUpdate);
		CHECK(dHybrid.runStaticHudComposite);

		// Healthy matched output keeps Tier 3 Hybrid (Tone-Match + Static) active.
		sm.FeedHudDiffFraction(0.08f, true);
		const auto dStillHybrid = sm.Evaluate(in);
		CHECK(dStillHybrid.activeTier == ActiveTier::Tier3Hybrid);
		CHECK(dStillHybrid.runToneMapMatch);
		CHECK(dStillHybrid.runStaticHudUpdate);

		// If tone-matched output still fails >38% for 6 frames -> drop Tone-Map Match, keep Static Mask only.
		for (int i = 0; i < 6; ++i)
			sm.FeedHudDiffFraction(0.60f, true);
		const auto dStaticOnly = sm.Evaluate(in);
		CHECK(dStaticOnly.activeTier == ActiveTier::Tier3Hybrid);
		CHECK(!dStaticOnly.runToneMapMatch);
		CHECK(!dStaticOnly.runHudDiffComposite);
		CHECK(dStaticOnly.runStaticHudUpdate);
		CHECK(dStaticOnly.runStaticHudComposite);
		CHECK(dStaticOnly.runHudDiffGuard); // keeps monitoring raw HUDless for recovery

		// Recovery: 20 healthy raw frames return to Tier 1 Native and reset Tone-Map failure state.
		for (int i = 0; i < 20; ++i)
			sm.FeedHudDiffFraction(0.05f, false);
		const auto dRec = sm.Evaluate(in);
		CHECK(dRec.activeTier == ActiveTier::Tier1Native);
		CHECK(!sm.IsToneMapMatchFailed());
	}

	// 3. Format-mismatched HUDless (e.g. Witcher 3 / RenoDX HDR RGBA16F HUDLess + HDR10 Backbuffer):
	//    Auto jumps straight to Tier 3 Hybrid (Tone-Map Match + Static Mask), drops Tone-Match if it fails.
	{
		StateMachine sm;
		Inputs in{};
		in.mode = Mode::Auto;
		in.hudlessUiEnabled = true;
		in.hasGameHudless = true;
		in.hudlessStructurallyValid = false;
		in.hudlessFormatMismatch = true;
		in.gpuComputeAvailable = true;
		in.toneMapMatchAvailable = true;

		const auto d1 = sm.Evaluate(in);
		CHECK(d1.activeTier == ActiveTier::Tier3Hybrid);
		CHECK(d1.runToneMapMatch);
		CHECK(d1.useHudlessAsSceneSource);
		CHECK(d1.runHudDiffComposite);
		CHECK(d1.runStaticHudUpdate);
		CHECK(d1.runStaticHudComposite);

		for (int i = 0; i < 6; ++i)
			sm.FeedHudDiffFraction(0.55f, true);
		const auto d2 = sm.Evaluate(in);
		CHECK(d2.activeTier == ActiveTier::Tier3Hybrid);
		CHECK(!d2.runToneMapMatch);
		CHECK(d2.runStaticHudUpdate);
		CHECK(d2.runStaticHudComposite);
	}

	// 4. Vulkan (toneMapMatchAvailable == false) with broken HUDless -> Tier 3 Hybrid (Static Mask only).
	{
		StateMachine sm;
		Inputs in{};
		in.mode = Mode::Auto;
		in.hudlessUiEnabled = true;
		in.hasGameHudless = true;
		in.hudlessStructurallyValid = true;
		in.gpuComputeAvailable = true;
		in.toneMapMatchAvailable = false;

		for (int i = 0; i < 6; ++i)
			sm.FeedHudDiffFraction(0.50f, false);
		const auto d = sm.Evaluate(in);
		CHECK(d.activeTier == ActiveTier::Tier3Hybrid);
		CHECK(!d.runToneMapMatch);
		CHECK(d.runStaticHudUpdate);
		CHECK(d.runStaticHudComposite);
	}

	// 5. Game with NO HUDless -> Tier 3 Hybrid (Static Mask only), and pause-menu suppression (>45% static).
	{
		StateMachine sm;
		Inputs in{};
		in.mode = Mode::Auto;
		in.hudlessUiEnabled = true;
		in.hasGameHudless = false;
		in.gpuComputeAvailable = true;
		in.toneMapMatchAvailable = true;

		const auto d1 = sm.Evaluate(in);
		CHECK(d1.activeTier == ActiveTier::Tier3Hybrid);
		CHECK(!d1.runToneMapMatch);
		CHECK(d1.runStaticHudUpdate);
		CHECK(d1.runStaticHudComposite);

		// Pause screen (>45% static pixels) suppresses static composite so the screen doesn't freeze.
		sm.FeedStaticHudFraction(0.75f);
		const auto d2 = sm.Evaluate(in);
		CHECK(d2.activeTier == ActiveTier::Tier3Hybrid);
		CHECK(d2.runStaticHudUpdate);
		CHECK(!d2.runStaticHudComposite);
	}

	// 6. Explicit Tier 3 Hybrid mode: runs Tone-Match + Static when HUDless exists, Static-only when missing.
	{
		StateMachine sm;
		Inputs in{};
		in.mode = Mode::Tier3Hybrid;
		in.hudlessUiEnabled = true;
		in.hasGameHudless = true;
		in.hudlessStructurallyValid = true;
		in.gpuComputeAvailable = true;
		in.toneMapMatchAvailable = true;

		const auto d1 = sm.Evaluate(in);
		CHECK(d1.activeTier == ActiveTier::Tier3Hybrid);
		CHECK(d1.runToneMapMatch);
		CHECK(d1.runHudDiffComposite);
		CHECK(d1.runStaticHudUpdate);
		CHECK(d1.runStaticHudComposite);

		in.hasGameHudless = false;
		const auto d2 = sm.Evaluate(in);
		CHECK(d2.activeTier == ActiveTier::Tier3Hybrid);
		CHECK(!d2.runToneMapMatch);
		CHECK(!d2.runHudDiffComposite);
		CHECK(d2.runStaticHudUpdate);
		CHECK(d2.runStaticHudComposite);
	}

	// 7. Separate Vulkan UI plane -> Tier 1 Native.
	{
		StateMachine sm;
		Inputs in{};
		in.mode = Mode::Auto;
		in.hudlessUiEnabled = true;
		in.hasGameHudless = false;
		in.hasSeparateUiPlane = true;
		in.gpuComputeAvailable = false;

		const auto d = sm.Evaluate(in);
		CHECK(d.activeTier == ActiveTier::Tier1Native);
		CHECK(d.useXeFgNativeUi);
	}

	// Hardware WMMA Auto preference: keep Tier 1 Native / Interpolated instead of silently falling back to DXIL
	{
		StateMachine sm;
		Inputs in{};
		in.mode = Mode::Auto;
		in.hudlessUiEnabled = true;
		in.hasGameHudless = false;
		in.gpuComputeAvailable = true;
		in.preferNativeForWmma = true;
		const auto dAuto = sm.Evaluate(in);
		CHECK(dAuto.activeTier == ActiveTier::Interpolated && !dAuto.runStaticHudComposite && !dAuto.runHudDiffComposite);

		// Explicit Tier 3 user override still works even when WMMA is active
		in.mode = Mode::Tier3Hybrid;
		const auto dForced = sm.Evaluate(in);
		CHECK(dForced.activeTier == ActiveTier::Tier3Hybrid && dForced.runStaticHudUpdate);

		// With healthy HUDless, WMMA Auto stays on Tier 1 Native
		in.mode = Mode::Auto;
		in.hasGameHudless = true;
		in.hudlessStructurallyValid = true;
		in.preferTier2ForNativeIssues = false;
		const auto dT1 = sm.Evaluate(in);
		CHECK(dT1.activeTier == ActiveTier::Tier1Native && dT1.useXeFgNativeUi && !dT1.runHudDiffComposite);

		// Stability over performance: preferTier2ForNativeIssues (native UI hang) overrides preferNativeForWmma
		in.preferTier2ForNativeIssues = true;
		const auto dHangGuard = sm.Evaluate(in);
		CHECK(dHangGuard.activeTier == ActiveTier::Tier2DiffComposite && dHangGuard.runHudDiffComposite);
	}

	// 9. Transition-frame skipVerdict guard: camera cuts / resets record telemetry without advancing streaks.
	{
		StateMachine sm;
		for (int i = 0; i < 10; ++i)
			sm.FeedHudDiffFraction(0.85f, false, /*skipVerdict=*/true);
		CHECK(!sm.IsGpuMarkedBroken());
		CHECK(!sm.IsGpuMarkedEmpty());
		CHECK(sm.LastDiffFraction() > 0.80f);
	}

	// 10. Small 1px crosshair (no dead zone) + stronger everHealthy_ threshold (>=0.02% x 4) + source-change reset.
	{
		StateMachine sm;
		Inputs in{};
		in.mode = Mode::Auto;
		in.hudlessUiEnabled = true;
		in.hasGameHudless = true;
		in.hudlessStructurallyValid = true;
		in.gpuComputeAvailable = true;

		// Minimal 1px crosshair (~0.002% = ~70 px at 1440p) is NOT marked empty (zero dead zone),
		// but does NOT prematurely latch everHealthy_ (prevents stray rounding pixels on duplicate backbuffers from latching).
		for (int i = 0; i < 10; ++i)
			sm.FeedHudDiffFraction(0.00002f, false);
		CHECK(!sm.EverHealthy());
		CHECK(!sm.IsGpuMarkedEmpty());
		CHECK(sm.Evaluate(in).activeTier == ActiveTier::Tier1Native);

		// Stronger evidence (>= 0.02% for 4 consecutive samples) across a 3-buffer swapchain ring latches everHealthy_.
		sm.NotifyHudlessSource(0x1001u, 2560u, 1440u, 28u);
		sm.FeedHudDiffFraction(0.005f, false);
		sm.NotifyHudlessSource(0x1002u, 2560u, 1440u, 28u);
		sm.FeedHudDiffFraction(0.005f, false);
		sm.NotifyHudlessSource(0x1003u, 2560u, 1440u, 28u);
		sm.FeedHudDiffFraction(0.005f, false);
		CHECK(!sm.EverHealthy());
		sm.NotifyHudlessSource(0x1001u, 2560u, 1440u, 28u);
		sm.FeedHudDiffFraction(0.005f, false);
		CHECK(sm.EverHealthy());

		// Continuing within the established 3-buffer ring keeps everHealthy_ intact during hidden-HUD cutscenes.
		for (int i = 0; i < 40; ++i)
		{
			sm.NotifyHudlessSource(0x1001u + static_cast<uint64_t>(i % 3), 2560u, 1440u, 28u);
			sm.FeedHudDiffFraction(0.0f, false);
		}
		CHECK(sm.EverHealthy());
		CHECK(!sm.IsGpuMarkedEmpty());
		CHECK(sm.Evaluate(in).activeTier == ActiveTier::Tier1Native);

		// Switching to a brand-new HUDLess resource (e.g. menu -> gameplay) resets everHealthy_ and returns true for logging.
		CHECK(sm.NotifyHudlessSource(0x2001u, 2560u, 1440u, 28u));
		CHECK(!sm.NotifyHudlessSource(0x2001u, 2560u, 1440u, 28u));
		CHECK(!sm.EverHealthy());
		for (int i = 0; i < 30; ++i)
			sm.FeedHudDiffFraction(0.0f, false);
		CHECK(sm.IsGpuMarkedEmpty());
		CHECK(sm.Evaluate(in).activeTier == ActiveTier::Tier3Hybrid);

		// Format or extent change also resets everHealthy_ and returns true.
		StateMachine smFmt;
		CHECK(!smFmt.NotifyHudlessSource(0x3001u, 2560u, 1440u, 28u));
		for (int i = 0; i < 4; ++i)
			smFmt.FeedHudDiffFraction(0.01f, false);
		CHECK(smFmt.EverHealthy());
		CHECK(smFmt.NotifyHudlessSource(0x3001u, 2560u, 1440u, 10u));
		CHECK(!smFmt.EverHealthy());
	}

	// 11. Transient menu/map overlay (>38% diff) after everHealthy_ enters overlay state without changing tier
	//     for up to 30s, while persistent mid-session mismatch (>=30s) still escalates cleanly.
	{
		StateMachine sm;
		for (int i = 0; i < 4; ++i)
			sm.FeedHudDiffFraction(0.03f, false, false, 1000ull + i * 250ull);
		CHECK(sm.EverHealthy());

		// 20s of pause/map overlay (51% and 75% diff) stays in overlay and must NOT trip gpuMarkedBroken_.
		for (int i = 0; i <= 20; ++i)
			sm.FeedHudDiffFraction((i % 2 == 0) ? 0.51f : 0.75f, false, false, 5000ull + i * 1000ull);
		CHECK(sm.IsInOverlay());
		CHECK(!sm.IsGpuMarkedBroken());

		// Returning to normal gameplay requires kOverlayExitConfirmFrames consecutive healthy samples (hysteresis).
		sm.FeedHudDiffFraction(0.03f, false, false, 26000ull);
		CHECK(sm.IsInOverlay());
		sm.FeedHudDiffFraction(0.03f, false, false, 26250ull);
		CHECK(sm.IsInOverlay());
		sm.FeedHudDiffFraction(0.03f, false, false, 26500ull);
		CHECK(!sm.IsInOverlay());
		CHECK(!sm.IsGpuMarkedBroken());

		// Persistent high-diff mismatch >=30s still escalates.
		sm.FeedHudDiffFraction(0.75f, false, false, 30000ull);
		sm.FeedHudDiffFraction(0.75f, false, false, 59999ull);
		CHECK(sm.IsInOverlay());
		CHECK(!sm.IsGpuMarkedBroken());
		sm.FeedHudDiffFraction(0.75f, false, false, 60000ull);
		CHECK(!sm.IsInOverlay());
		CHECK(sm.IsGpuMarkedBroken());
	}

	// 12. Adaptive diff-guard probe cadence: warmup every frame (<=8), steady 1/16, recovery 1/4 + faster 12-frame recovery.
	{
		StateMachine sm;
		for (uint64_t f = 1; f <= 8; ++f)
			CHECK(sm.ShouldRunDiffGuard(f));
		CHECK(!sm.ShouldRunDiffGuard(9));
		CHECK(!sm.ShouldRunDiffGuard(12));
		CHECK(sm.ShouldRunDiffGuard(16));

		// Trigger broken -> cadence accelerates to 1/4 for fast recovery.
		for (int i = 0; i < 6; ++i)
			sm.FeedHudDiffFraction(0.55f, false);
		CHECK(sm.IsGpuMarkedBroken());
		CHECK(sm.ShouldRunDiffGuard(12));
		CHECK(!sm.ShouldRunDiffGuard(13));
		CHECK(sm.ShouldRunDiffGuard(16));

		// 12 healthy samples recover cleanly and return cadence to 1/16.
		for (int i = 0; i < 11; ++i)
			sm.FeedHudDiffFraction(0.04f, false);
		CHECK(sm.IsGpuMarkedBroken());
		sm.FeedHudDiffFraction(0.04f, false);
		CHECK(!sm.IsGpuMarkedBroken());
		CHECK(!sm.ShouldRunDiffGuard(12));
		CHECK(sm.ShouldRunDiffGuard(16));
	}

	// 13. YCoCg HUD diff & static match helpers (luma, opponent chroma, NaN/negative sanitization).
	{
		CHECK(!IsYCoCgHudDiff(0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.08f));
		CHECK(IsYCoCgStaticMatch(0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.02f));

		// Pure luminance jump (> 0.65 * tol = 0.052) -> HUD diff.
		CHECK(IsYCoCgHudDiff(0.50f, 0.50f, 0.50f, 0.56f, 0.56f, 0.56f, 0.08f));
		CHECK(!IsYCoCgHudDiff(0.50f, 0.50f, 0.50f, 0.54f, 0.54f, 0.54f, 0.08f));

		// Isoluminant red vs cyan HUD marker (same Y, strong Co delta) -> detected by chroma gate (> 0.55 * tol).
		CHECK(IsYCoCgHudDiff(0.70f, 0.40f, 0.30f, 0.30f, 0.40f, 0.70f, 0.08f));
		CHECK(!IsYCoCgStaticMatch(0.70f, 0.40f, 0.30f, 0.30f, 0.40f, 0.70f, 0.05f));

		// Single-channel R/B delta = 0.03 at tol = 0.025 (1.2 * tol) must trigger HUD diff and NOT match static HUD.
		CHECK(IsYCoCgHudDiff(0.50f, 0.50f, 0.50f, 0.53f, 0.50f, 0.50f, 0.025f));
		CHECK(IsYCoCgHudDiff(0.50f, 0.50f, 0.50f, 0.50f, 0.50f, 0.53f, 0.025f));
		CHECK(!IsYCoCgStaticMatch(0.50f, 0.50f, 0.50f, 0.53f, 0.50f, 0.50f, 0.025f));
		CHECK(!IsYCoCgStaticMatch(0.50f, 0.50f, 0.50f, 0.50f, 0.50f, 0.53f, 0.025f));

		// NaN and negative inputs sanitize cleanly to 0 without triggering false diff.
		const float nanVal = 0.0f / 0.0f;
		CHECK(!IsYCoCgHudDiff(nanVal, -1.0f, -0.5f, 0.0f, 0.0f, 0.0f, 0.08f));
		CHECK(IsYCoCgStaticMatch(nanVal, -1.0f, -0.5f, 0.0f, 0.0f, 0.0f, 0.01f));
	}

	// 14. CadenceDiagnostics::Tracker: downstreamWait exclusion, >= 500 ms re-anchor, clamp & reset.
	{
		CadenceDiagnostics::Tracker tr;
		CHECK(!tr.HasReading());
		CHECK(!tr.Observe(1'000'000'000ull, 0));
		CHECK(!tr.HasReading());

		// 16.666 ms cadence (60 FPS) with 0 downstream wait.
		CHECK(!tr.Observe(1'016'666'667ull, 0));
		CHECK(tr.HasReading());
		CHECK(tr.BaseFrameMs() > 16.5f && tr.BaseFrameMs() < 16.8f);
		CHECK(tr.BaseFps() > 59.5f && tr.BaseFps() < 60.5f);

		// 22.0 ms wall elapsed including 5.333 ms downstream wait -> pure source interval ~16.667 ms.
		CHECK(!tr.Observe(1'038'666'667ull, 5'333'333ull));
		CHECK(tr.BaseFrameMs() > 16.5f && tr.BaseFrameMs() < 16.8f);
		CHECK(tr.LastDownstreamWaitMs() > 5.2f && tr.LastDownstreamWaitMs() < 5.5f);

		// Menu/alt-tab stall >= 500 ms triggers re-anchor while preserving healthy fallback EMA.
		CHECK(tr.Observe(1'600'000'000ull, 0));
		CHECK(tr.ReanchorCount() == 1u);
		CHECK(!tr.HasActiveSequence());
		CHECK(tr.HasReading());
		CHECK(tr.BaseFrameMs() > 16.5f && tr.BaseFrameMs() < 16.8f);

		// First post-stall sample establishes fresh sequence (22.222 ms = 45 FPS) without blending pre-stall 16.67 ms.
		CHECK(!tr.Observe(1'622'222'222ull, 0));
		CHECK(tr.HasActiveSequence());
		CHECK(tr.BaseFrameMs() > 22.1f && tr.BaseFrameMs() < 22.3f);
		CHECK(tr.BaseFps() > 44.8f && tr.BaseFps() < 45.2f);

		// Over-large downstreamWait clamps safely to elapsed (zero source interval -> ignored without NaN).
		CHECK(!tr.Observe(1'630'000'000ull, 99'000'000ull));
		CHECK(tr.BaseFrameMs() > 22.1f && tr.BaseFrameMs() < 22.3f);

		// Rolling median (9-sample window) rejects single-frame < 500 ms shader-compile spikes.
		tr.Reset();
		uint64_t t = 2'000'000'000ull;
		CHECK(!tr.Observe(t, 0));
		// Bootstrap: frame 1 slow (45 ms), frame 2 normal (16.667 ms) -> bootstrap-min picks 16.667 ms.
		t += 45'000'000ull;
		CHECK(!tr.Observe(t, 0));
		t += 16'666'667ull;
		CHECK(!tr.Observe(t, 0));
		CHECK(tr.BaseFrameMs() > 16.5f && tr.BaseFrameMs() < 16.8f);
		// Establish steady 60 FPS, then inject a 220 ms shader-compile spike (< 500 ms).
		for (int i = 0; i < 6; ++i)
		{
			t += 16'666'667ull;
			CHECK(!tr.Observe(t, 0));
		}
		t += 220'000'000ull;
		CHECK(!tr.Observe(t, 0));
		CHECK(tr.BaseFrameMs() > 16.5f && tr.BaseFrameMs() < 16.8f);

		// Reset clears all readings.
		tr.Reset();
		CHECK(!tr.HasReading());
		CHECK(tr.ReanchorCount() == 0u);
	}

	// 15. WMMA Auto & Tier1NativeOnly keep runHudDiffGuard enabled when broken/empty so they self-recover.
	{
		StateMachine sm;
		Inputs in;
		in.mode = Mode::Auto;
		in.hasGameHudless = true;
		in.hudlessStructurallyValid = true;
		in.gpuComputeAvailable = true;
		in.preferNativeForWmma = true;

		// Early pause menu (6 broken samples before everHealthy_ latches) drops to wmma-auto-keep-hw-route.
		for (int i = 0; i < 6; ++i)
			sm.FeedHudDiffFraction(0.70f, false);
		CHECK(sm.IsGpuMarkedBroken());
		Decision dBroken = sm.Evaluate(in);
		CHECK(dBroken.activeTier == ActiveTier::Interpolated);
		CHECK(dBroken.runHudDiffGuard);
		CHECK(!dBroken.runHudDiffComposite);
		CHECK(!dBroken.runStaticHudComposite);
		CHECK(std::string_view(dBroken.reason) == "wmma-auto-keep-hw-route");

		// 12 healthy samples recover cleanly back to Tier1Native.
		for (int i = 0; i < 12; ++i)
			sm.FeedHudDiffFraction(0.03f, false);
		CHECK(!sm.IsGpuMarkedBroken());
		Decision dRec = sm.Evaluate(in);
		CHECK(dRec.activeTier == ActiveTier::Tier1Native);

		// Same self-recovery check for Mode::Tier1NativeOnly.
		StateMachine smT1;
		in.mode = Mode::Tier1NativeOnly;
		in.preferNativeForWmma = false;
		for (int i = 0; i < 6; ++i)
			smT1.FeedHudDiffFraction(0.70f, false);
		Decision dT1 = smT1.Evaluate(in);
		CHECK(dT1.activeTier == ActiveTier::Interpolated);
		CHECK(dT1.runHudDiffGuard);
	}

	// 16. Large (>4) rotating HUDLess pointer ring of identical extent/format still latches everHealthy_.
	{
		StateMachine sm;
		// 10-pointer rotating ring must NOT wipe healthyConfirmCount_ pre-latch.
		for (uint64_t i = 0; i < 10; ++i)
		{
			CHECK(!sm.NotifyHudlessSource(0x5000u + i, 2560u, 1440u, 28u));
			if (i == 1 || i == 4 || i == 6 || i == 9)
				sm.FeedHudDiffFraction(0.02f, false);
		}
		CHECK(sm.EverHealthy());
	}

	// 17. Per-frame transient HUDLess pointers (ring >= 9) auto-fallback to extent/format tracking after 3 resets (no spam).
	{
		StateMachine sm;
		int resetCount = 0;
		for (uint64_t f = 1; f <= 2000; ++f)
		{
			if (sm.NotifyHudlessSource(0x100000u + f, 2560u, 1440u, 28u))
				++resetCount;
			if ((f % 16u) == 0u)
				sm.FeedHudDiffFraction(0.03f, false);
		}
		CHECK(resetCount == 3);
		CHECK(sm.EverHealthy());
		// Format/extent change still resets everHealthy_ and re-arms pointer tracking cleanly.
		CHECK(sm.NotifyHudlessSource(0x200000u, 1920u, 1080u, 28u));
		CHECK(!sm.EverHealthy());
	}

	// 18. Bilateral Grid promotion gate only triggers in recoverable band (0.18, 0.70], skipping catastrophic 99.4% mismatch.
	{
		CHECK(!StateMachine::ShouldPromoteBilateralToneMatch(0.10f));
		CHECK(!StateMachine::ShouldPromoteBilateralToneMatch(0.18f));
		CHECK(StateMachine::ShouldPromoteBilateralToneMatch(0.25f));
		CHECK(StateMachine::ShouldPromoteBilateralToneMatch(0.70f));
		CHECK(!StateMachine::ShouldPromoteBilateralToneMatch(0.71f));
		CHECK(!StateMachine::ShouldPromoteBilateralToneMatch(0.994f));
	}

	// 19. Catastrophic Tone-Map Matcher residual (>70%) suppresses diff-composite immediately and fast-aborts in 2 frames.
	{
		StateMachine sm;
		Inputs in;
		in.mode = Mode::Auto;
		in.hasGameHudless = true;
		in.hudlessStructurallyValid = true;
		in.gpuComputeAvailable = true;
		in.toneMapMatchAvailable = true;

		for (int i = 0; i < 6; ++i)
			sm.FeedHudDiffFraction(0.969f, false);
		CHECK(sm.IsGpuMarkedBroken());
		// First frame entering Tier 3 Hybrid still allows Tone-Map Matcher + composite (raw sample, not tone-matched yet).
		Decision dEnter = sm.Evaluate(in);
		CHECK(dEnter.activeTier == ActiveTier::Tier3Hybrid);
		CHECK(dEnter.runToneMapMatch);
		CHECK(dEnter.runHudDiffComposite);

		// 1st catastrophic tone-matched readback (99.4%): suppresses diff-composite immediately before abort latch.
		sm.FeedHudDiffFraction(0.994f, true);
		CHECK(!sm.IsToneMapMatchFailed());
		Decision dSuppress = sm.Evaluate(in);
		CHECK(dSuppress.runToneMapMatch);
		CHECK(!dSuppress.runHudDiffComposite);

		// 2nd catastrophic tone-matched readback: fast-aborts Tone-Map Matcher (2 frames instead of 6).
		sm.FeedHudDiffFraction(0.994f, true);
		CHECK(sm.IsToneMapMatchFailed());
		Decision dAbort = sm.Evaluate(in);
		CHECK(dAbort.activeTier == ActiveTier::Tier3Hybrid);
		CHECK(!dAbort.runToneMapMatch);
		CHECK(!dAbort.runHudDiffComposite);
		CHECK(dAbort.runStaticHudUpdate);
		CHECK(std::string_view(dAbort.reason) == "tier3-tonemap-failed -> static-mask");
	}

	// 20. Sliding-window HudGuard (12/16 samples > 30%) latches HUD-less off for the session and stops diff-guard dispatches.
	{
		StateMachine sm;
		Inputs in;
		in.mode = Mode::Auto;
		in.hasGameHudless = true;
		in.hudlessStructurallyValid = true;
		in.gpuComputeAvailable = true;
		in.toneMapMatchAvailable = true;

		for (int i = 0; i < 16; ++i)
			sm.FeedHudDiffFraction(0.95f, false);
		CHECK(sm.IsHudGuardTripped());
		CHECK(sm.IsGpuMarkedBroken());
		CHECK(sm.IsToneMapMatchFailed());

		// Once latched, even 20 healthy frames do not re-enable HUD-less or T1<->T3 thrashing until Reset().
		for (int i = 0; i < 20; ++i)
			sm.FeedHudDiffFraction(0.02f, false);
		CHECK(sm.IsHudGuardTripped());
		Decision dLatched = sm.Evaluate(in);
		CHECK(dLatched.activeTier == ActiveTier::Tier3Hybrid);
		CHECK(!dLatched.useXeFgNativeUi);
		CHECK(!dLatched.useHudlessAsSceneSource);
		CHECK(!dLatched.runToneMapMatch);
		CHECK(!dLatched.runHudDiffComposite);
		CHECK(!dLatched.runHudDiffGuard);
		CHECK(dLatched.runStaticHudUpdate);
		CHECK(std::string_view(dLatched.reason) == "hud-guard-latched -> static-mask");

		// WMMA Auto & Tier1NativeOnly also stop diff-guard dispatches once HudGuard latches.
		in.preferNativeForWmma = true;
		Decision dWmma = sm.Evaluate(in);
		CHECK(dWmma.activeTier == ActiveTier::Interpolated);
		CHECK(!dWmma.runHudDiffGuard);
		CHECK(std::string_view(dWmma.reason) == "hud-guard-latched -> interpolated");

		sm.Reset();
		CHECK(!sm.IsHudGuardTripped());
	}

	// 21. Tier 2 Diff-Composite suppresses unsafe raw diff (>50%) immediately during confirmation window.
	{
		StateMachine sm;
		Inputs in;
		in.mode = Mode::Tier2DiffComposite;
		in.hasGameHudless = true;
		in.hudlessStructurallyValid = true;
		in.gpuComputeAvailable = true;

		sm.FeedHudDiffFraction(0.85f, false);
		CHECK(!sm.IsGpuMarkedBroken());
		Decision d = sm.Evaluate(in);
		CHECK(d.activeTier == ActiveTier::Tier2DiffComposite);
		CHECK(!d.runHudDiffComposite);
	}

	// 22. Long full-screen map/menu (~4s, >=15 samples at diff=0.85) after healthy gameplay (everHealthy_=true)
	//     must NOT latch HudGuard permanently; closing the map recovers back to Tier 1 Native.
	{
		StateMachine sm;
		Inputs in;
		in.mode = Mode::Auto;
		in.hasGameHudless = true;
		in.hudlessStructurallyValid = true;
		in.gpuComputeAvailable = true;
		in.toneMapMatchAvailable = true;

		for (int i = 0; i < 6; ++i)
			sm.FeedHudDiffFraction(0.03f, false);
		CHECK(sm.EverHealthy());

		// Open full-screen map for >30s: escalates to broken, must NOT latch HudGuard.
		for (int i = 0; i < 20; ++i)
			sm.FeedHudDiffFraction(0.85f, false, false, 1000ull + i * 2000ull);
		CHECK(sm.IsGpuMarkedBroken());
		CHECK(!sm.IsHudGuardTripped());

		// Close map: 20 healthy samples recover cleanly back to tier1-native-hudless with diff-guard active.
		for (int i = 0; i < 20; ++i)
			sm.FeedHudDiffFraction(0.03f, false);
		CHECK(!sm.IsGpuMarkedBroken());
		CHECK(!sm.IsHudGuardTripped());
		Decision dRec = sm.Evaluate(in);
		CHECK(dRec.activeTier == ActiveTier::Tier1Native);
		CHECK(dRec.runHudDiffGuard);
		CHECK(std::string_view(dRec.reason) == "tier1-native-hudless");
	}

	// 23. FP16 scRGB relative HUD normalization (v17r58e):
	//     - SDR/HDR10 (fp16ScRgb=false) and values <= 1.0 remain bit-identical.
	//     - Bright scRGB highlights (> 1.0) scale tolerance proportionally via multiply-only peak scale,
	//       preventing false HUD diffs on bright sky/explosions while still catching high-contrast HUD text.
	{
		CHECK(kHudFlagFp16ScRgb == 4u);
		CHECK(Fp16PeakScale(0.2f, 0.4f, 0.8f, 0.3f, 0.5f, 0.9f) == 1.0f);
		CHECK(Fp16PeakScale(0.0f, 0.0f, 0.0f, 1.0f, 0.5f, 0.2f) == 1.0f);
		CHECK(Fp16PeakScale(0.5f, 4.0f, 1.2f, 0.8f, 3.5f, 2.0f) == 4.0f);
		CHECK(Fp16PeakScale(1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 12.5f) == 12.5f);

		// SDR range [0, 1]: fp16ScRgb=true produces identical result to fp16ScRgb=false (scale == 1.0).
		CHECK(IsYCoCgHudDiff(0.50f, 0.50f, 0.50f, 0.56f, 0.56f, 0.56f, 0.08f, true));
		CHECK(!IsYCoCgHudDiff(0.50f, 0.50f, 0.50f, 0.54f, 0.54f, 0.54f, 0.08f, true));
		CHECK(IsYCoCgStaticMatch(0.50f, 0.50f, 0.50f, 0.505f, 0.505f, 0.505f, 0.008f, true));
		CHECK(!IsYCoCgStaticMatch(0.50f, 0.50f, 0.50f, 0.52f, 0.52f, 0.52f, 0.008f, true));

		// Bright FP16 scRGB sky/explosion (~10.0 linear, 0.8% shimmer = 0.08 absolute delta, tol = 0.02):
		//   Unnormalized (SDR/HDR10 path): 0.08 > 0.013 -> false positive HUD diff.
		//   FP16 scRGB normalized: tolY = 0.02 * 0.65 * 10.08 = 0.13104 -> 0.08 <= 0.13104 -> NOT a HUD diff.
		CHECK(IsYCoCgHudDiff(10.0f, 10.0f, 10.0f, 10.08f, 10.08f, 10.08f, 0.02f, false));
		CHECK(!IsYCoCgHudDiff(10.0f, 10.0f, 10.0f, 10.08f, 10.08f, 10.08f, 0.02f, true));

		// High-contrast HUD element over bright scRGB background (e.g., dark/colored HUD text 0.2 over 10.0 sky):
		//   dY = 9.8 >> 0.02 * 0.65 * 10.0 = 0.13 -> still reliably detected as HUD.
		CHECK(IsYCoCgHudDiff(0.2f, 0.2f, 0.2f, 10.0f, 10.0f, 10.0f, 0.02f, true));
		// Bright colored HUD marker (10.0, 2.0, 2.0) over bright neutral background (10.0, 10.0, 10.0):
		//   dY = 6.0, dCo = 4.0 -> still reliably detected as HUD.
		CHECK(IsYCoCgHudDiff(10.0f, 2.0f, 2.0f, 10.0f, 10.0f, 10.0f, 0.02f, true));

		// Static HUD match on bright scRGB (~8.0 linear, 0.5% temporal jitter = 0.04, tol = 0.008):
		//   Unnormalized: 0.04 > 0.008 -> breaks static match.
		//   FP16 scRGB normalized: tolY = 0.008 * 8.04 = 0.06432 -> 0.04 <= 0.06432 -> stays matched.
		CHECK(!IsYCoCgStaticMatch(8.0f, 8.0f, 8.0f, 8.04f, 8.04f, 8.04f, 0.008f, false));
		CHECK(IsYCoCgStaticMatch(8.0f, 8.0f, 8.0f, 8.04f, 8.04f, 8.04f, 0.008f, true));
		// Real change on bright scRGB (8.0 -> 8.2, 2.5% jump): exceeds 0.008 * 8.2 = 0.0656 -> breaks static match.
		CHECK(!IsYCoCgStaticMatch(8.0f, 8.0f, 8.0f, 8.2f, 8.2f, 8.2f, 0.008f, true));

		// NaN/negative/Inf inputs still sanitize safely to 0 with scale == 1.0 in FP16 scRGB mode.
		const float nanVal = 0.0f / 0.0f;
		const float infVal = 1.0f / 0.0f;
		CHECK(!IsYCoCgHudDiff(nanVal, -2.0f, infVal, 0.0f, 0.0f, 0.0f, 0.02f, true));
		CHECK(IsYCoCgStaticMatch(nanVal, -2.0f, infVal, 0.0f, 0.0f, 0.0f, 0.008f, true));
	}

	// 24. Tier 3 tonemap-mismatch raw HUDless recheck (v17r70):
	//     - While in T3 with Tone-Map Matcher active, Decision::runRawRecheck is true and throttles at 500ms.
	//     - Tone-matched samples keep T3 running without recovering; 12 consecutive healthy raw samples (<= 30%)
	//       recover back to Tier 1 Native and fire ConsumeRecovered() once.
	//     - Forced Tier 3 and format-mismatch Tier 3 do NOT enable runRawRecheck.
	{
		StateMachine sm;
		Inputs in;
		in.mode = Mode::Auto;
		in.hasGameHudless = true;
		in.hudlessStructurallyValid = true;
		in.gpuComputeAvailable = true;
		in.toneMapMatchAvailable = true;

		// Trigger Tier 3 tonemap-mismatch (6 broken raw samples).
		for (int i = 0; i < 6; ++i)
			sm.FeedHudDiffFraction(0.85f, false, false, 10000ull + i * 16ull);
		CHECK(sm.IsGpuMarkedBroken());
		Decision dT3 = sm.Evaluate(in);
		CHECK(dT3.activeTier == ActiveTier::Tier3Hybrid);
		CHECK(dT3.runToneMapMatch);
		CHECK(dT3.runHudDiffComposite);
		CHECK(dT3.runRawRecheck);

		// Forced Tier 3 and format-mismatch Tier 3 must NOT request raw recheck.
		Inputs forcedIn = in;
		forcedIn.mode = Mode::Tier3Hybrid;
		CHECK(!sm.Evaluate(forcedIn).runRawRecheck);
		Inputs fmtMismatchIn = in;
		fmtMismatchIn.hudlessFormatMismatch = true;
		CHECK(!sm.Evaluate(fmtMismatchIn).runRawRecheck);

		// Raw recheck cadence is ~500ms.
		CHECK(sm.ShouldRunRawRecheck(20000ull));
		CHECK(!sm.ShouldRunRawRecheck(20100ull));
		CHECK(!sm.ShouldRunRawRecheck(20499ull));
		CHECK(sm.ShouldRunRawRecheck(20500ull));

		// Tone-matched healthy samples alone do NOT recover T3 -> T1.
		for (int i = 0; i < 20; ++i)
			sm.FeedHudDiffFraction(0.05f, true, false, 21000ull + i * 16ull);
		CHECK(sm.IsGpuMarkedBroken());
		CHECK(!sm.ConsumeRecovered());

		// Interleaved tone-matched samples + 11 healthy raw rechecks: still in T3 (no premature tier switch).
		for (int i = 0; i < 11; ++i)
		{
			sm.FeedHudDiffFraction(0.08f, true, false, 22000ull + i * 500ull);
			sm.FeedHudDiffFraction(0.04f, false, false, 22016ull + i * 500ull);
		}
		CHECK(sm.IsGpuMarkedBroken());
		CHECK(sm.Evaluate(in).activeTier == ActiveTier::Tier3Hybrid);
		CHECK(!sm.ConsumeRecovered());

		// 12th consecutive healthy raw recheck recovers cleanly to Tier 1 Native and latches ConsumeRecovered() once.
		sm.FeedHudDiffFraction(0.04f, false, false, 28000ull);
		CHECK(!sm.IsGpuMarkedBroken());
		CHECK(sm.ConsumeRecovered());
		CHECK(!sm.ConsumeRecovered());
		Decision dRec = sm.Evaluate(in);
		CHECK(dRec.activeTier == ActiveTier::Tier1Native);
		CHECK(!dRec.runRawRecheck);
		CHECK(std::string_view(dRec.reason) == "tier1-native-hudless");
	}

	// 25. Transition grace window (v17r70): 100% diff during the first 2 seconds after context creation,
	//     game_reset, or long_pause is treated as skipVerdict and does NOT push into Tier 3.
	{
		StateMachine sm;
		Inputs in;
		in.mode = Mode::Auto;
		in.hasGameHudless = true;
		in.hudlessStructurallyValid = true;
		in.gpuComputeAvailable = true;
		in.toneMapMatchAvailable = true;

		// Context just created at t=1000ms: 100% diff loading screen for 1.9s must not mark broken.
		sm.NotifyTransition(1000ull);
		CHECK(sm.IsInTransitionGrace(1000ull));
		CHECK(sm.IsInTransitionGrace(2999ull));
		CHECK(!sm.IsInTransitionGrace(3000ull));

		for (int i = 0; i < 30; ++i)
			sm.FeedHudDiffFraction(1.00f, false, false, 1050ull + i * 60ull); // up to t=2790ms < 3000ms
		CHECK(!sm.IsGpuMarkedBroken());
		CHECK(!sm.IsHudGuardTripped());
		CHECK(sm.LastDiffFraction() == 1.00f);
		Decision dGrace = sm.Evaluate(in);
		CHECK(dGrace.activeTier == ActiveTier::Tier1Native);
		CHECK(std::string_view(dGrace.reason) == "tier1-native-hudless");

		// Healthy gameplay resumes after loading: stays Tier 1 and latches everHealthy_.
		for (int i = 0; i < 4; ++i)
			sm.FeedHudDiffFraction(0.03f, false, false, 3100ull + i * 16ull);
		CHECK(sm.EverHealthy());
		CHECK(!sm.IsGpuMarkedBroken());
	}

	// 26. Truly broken HUDless (e.g. persistent HDR tonemap mismatch > 2s after context creation)
	//     still escalates to Tier 3 Hybrid once the 2-second grace window expires.
	{
		StateMachine sm;
		Inputs in;
		in.mode = Mode::Auto;
		in.hasGameHudless = true;
		in.hudlessStructurallyValid = true;
		in.gpuComputeAvailable = true;
		in.toneMapMatchAvailable = true;

		sm.NotifyTransition(5000ull);
		// High diff inside grace window (5000..6900ms): ignored.
		for (int i = 0; i < 10; ++i)
			sm.FeedHudDiffFraction(0.92f, false, false, 5100ull + i * 180ull);
		CHECK(!sm.IsGpuMarkedBroken());

		// Grace window expired at t >= 7000ms: 6 broken samples escalate to Tier 3 Hybrid as before.
		for (int i = 0; i < 6; ++i)
			sm.FeedHudDiffFraction(0.92f, false, false, 7000ull + i * 50ull);
		CHECK(sm.IsGpuMarkedBroken());
		Decision dBroken = sm.Evaluate(in);
		CHECK(dBroken.activeTier == ActiveTier::Tier3Hybrid);
		CHECK(dBroken.runToneMapMatch);
		CHECK(dBroken.runRawRecheck);
		CHECK(std::string_view(dBroken.reason) == "hudless-tonemap-mismatch -> tier3-hybrid");
	}

	// v17r73: Overlay backbuffer substitution for HUDless, no ping-pong while raw diff stays high,
	// healthyStreak_ hysteresis on exit, accelerated diff-guard cadence, and format/size/state gate.
	{
		Inputs in{};
		in.mode = Mode::Auto;
		in.hudlessUiEnabled = true;
		in.hasGameHudless = true;
		in.hudlessStructurallyValid = true;
		in.gpuComputeAvailable = true;
		in.toneMapMatchAvailable = true;

		StateMachine sm;
		for (uint64_t i = 0; i < 4; ++i)
			sm.FeedHudDiffFraction(0.03f, false, false, 1000ull + i * 250ull);
		CHECK(sm.EverHealthy());
		auto d0 = sm.Evaluate(in);
		CHECK(d0.activeTier == ActiveTier::Tier1Native);
		CHECK(d0.useXeFgNativeUi);
		CHECK(!d0.substituteBackbufferForHudless);

		// Enter overlay on high raw diff (e.g. RDR2 Dead Eye 99% diff): stays T1 Native and requests backbuffer substitution.
		sm.FeedHudDiffFraction(0.99f, false, false, 5000ull);
		CHECK(sm.IsInOverlay());
		CHECK(sm.ShouldRunDiffGuard(12)); // accelerated to kRecoveryGuardStride (4) during overlay
		auto dOv = sm.Evaluate(in);
		CHECK(dOv.activeTier == ActiveTier::Tier1Native);
		CHECK(dOv.useXeFgNativeUi);
		CHECK(dOv.substituteBackbufferForHudless);

		// Sustained high raw diff (RecordHudDiffGuard measures raw HUDless, not substituted backbuffer)
		// must stay continuously in overlay without exiting and re-entering (no ping-pong).
		for (uint64_t i = 1; i <= 15; ++i)
		{
			sm.FeedHudDiffFraction((i % 3 == 0) ? 0.52f : 0.999f, false, false, 5000ull + i * 1000ull);
			CHECK(sm.IsInOverlay());
			CHECK(!sm.IsGpuMarkedBroken());
			auto dLoop = sm.Evaluate(in);
			CHECK(dLoop.activeTier == ActiveTier::Tier1Native);
			CHECK(dLoop.substituteBackbufferForHudless);
		}

		// Hysteresis: 2 healthy samples interrupted by a deadband (0.35) or high-diff (0.60) sample must NOT exit overlay.
		sm.FeedHudDiffFraction(0.03f, false, false, 21000ull);
		sm.FeedHudDiffFraction(0.03f, false, false, 21200ull);
		CHECK(sm.IsInOverlay());
		sm.FeedHudDiffFraction(0.35f, false, false, 21400ull); // deadband resets healthyStreak_ without exiting
		CHECK(sm.IsInOverlay());
		sm.FeedHudDiffFraction(0.03f, false, false, 21600ull);
		sm.FeedHudDiffFraction(0.03f, false, false, 21800ull);
		CHECK(sm.IsInOverlay());
		sm.FeedHudDiffFraction(0.60f, false, false, 22000ull); // high diff resets healthyStreak_
		CHECK(sm.IsInOverlay());

		// 3 consecutive healthy samples cleanly exit overlay and restore real HUDless.
		sm.FeedHudDiffFraction(0.03f, false, false, 22200ull);
		CHECK(sm.IsInOverlay());
		sm.FeedHudDiffFraction(0.03f, false, false, 22400ull);
		CHECK(sm.IsInOverlay());
		sm.FeedHudDiffFraction(0.03f, false, false, 22600ull);
		CHECK(!sm.IsInOverlay());
		auto dBack = sm.Evaluate(in);
		CHECK(dBack.activeTier == ActiveTier::Tier1Native);
		CHECK(dBack.useXeFgNativeUi);
		CHECK(!dBack.substituteBackbufferForHudless);

		// Format / size / state compatibility gate for substitution.
		CHECK(CanSubstituteBackbufferForHudless(true, 1920u, 1080u, 87u, true, 1920u, 1080u, 87u, true));
		CHECK(!CanSubstituteBackbufferForHudless(true, 1920u, 1080u, 87u, true, 1920u, 1080u, 91u, true));  // format mismatch
		CHECK(!CanSubstituteBackbufferForHudless(true, 1920u, 1080u, 87u, true, 1280u, 720u, 87u, true));   // size mismatch
		CHECK(!CanSubstituteBackbufferForHudless(true, 1920u, 1080u, 87u, true, 1920u, 1080u, 87u, false)); // state incompatible
		CHECK(!CanSubstituteBackbufferForHudless(false, 1920u, 1080u, 87u, true, 1920u, 1080u, 87u, true)); // missing bb
		CHECK(!CanSubstituteBackbufferForHudless(true, 1920u, 1080u, 87u, false, 1920u, 1080u, 87u, true)); // missing hudless
	}

	// v17r74 (H): Overlay exit tracking (frames, durationMs, reason) on confirmed exit, deadband, reset, and re-entry.
	{
		StateMachine sm;
		for (uint64_t i = 0; i < 4; ++i)
			sm.FeedHudDiffFraction(0.03f, false, false, 1000ull + i * 100ull);
		CHECK(sm.EverHealthy());
		OverlayExitInfo exitInfo{};
		CHECK(!sm.ConsumeOverlayExit(exitInfo));

		// 1) Enter overlay, then 3 consecutive healthy samples -> confirmed exit with exact frames & durationMs.
		sm.FeedHudDiffFraction(0.99f, false, false, 5000ull); // frame 1
		CHECK(sm.IsInOverlay());
		CHECK(sm.OverlayFrames() == 1u);
		sm.FeedHudDiffFraction(0.03f, false, false, 5100ull); // frame 2
		CHECK(sm.IsInOverlay());
		CHECK(sm.OverlayFrames() == 2u);
		sm.FeedHudDiffFraction(0.03f, false, false, 5200ull); // frame 3
		CHECK(sm.IsInOverlay());
		CHECK(sm.OverlayFrames() == 3u);
		sm.FeedHudDiffFraction(0.03f, false, false, 5350ull); // frame 4 -> confirmed exit
		CHECK(!sm.IsInOverlay());
		CHECK(sm.OverlayFrames() == 0u);
		CHECK(sm.ConsumeOverlayExit(exitInfo));
		CHECK(exitInfo.valid);
		CHECK(exitInfo.frames == 4u);
		CHECK(exitInfo.durationMs == 350ull);
		CHECK(exitInfo.reason == OverlayExitReason::Confirmed);
		CHECK(!sm.ConsumeOverlayExit(exitInfo)); // consumed once

		// 2) Re-entry starts counter fresh from 0 -> 1; deadband 0.30-0.38 does not exit and increments frames.
		sm.FeedHudDiffFraction(0.95f, false, false, 10000ull); // frame 1
		CHECK(sm.IsInOverlay());
		CHECK(sm.OverlayFrames() == 1u);
		sm.FeedHudDiffFraction(0.03f, false, false, 10100ull); // frame 2
		sm.FeedHudDiffFraction(0.34f, false, false, 10200ull); // frame 3 (deadband: resets healthyStreak_, keeps overlay)
		CHECK(sm.IsInOverlay());
		CHECK(sm.OverlayFrames() == 3u);
		CHECK(!sm.ConsumeOverlayExit(exitInfo));
		sm.FeedHudDiffFraction(0.03f, false, false, 10300ull); // frame 4
		sm.FeedHudDiffFraction(0.03f, false, false, 10400ull); // frame 5
		CHECK(sm.IsInOverlay());
		CHECK(sm.OverlayFrames() == 5u);
		sm.FeedHudDiffFraction(0.03f, false, false, 10500ull); // frame 6 -> confirmed exit
		CHECK(!sm.IsInOverlay());
		CHECK(sm.ConsumeOverlayExit(exitInfo));
		CHECK(exitInfo.frames == 6u);
		CHECK(exitInfo.durationMs == 500ull);
		CHECK(exitInfo.reason == OverlayExitReason::Confirmed);

		// 3) game_reset / long_pause (NotifyTransition) keeps an active overlay (v17r73 behaviour, no exit event);
		//    tearing the context down (EndOverlay) exits with reason=Reset, once.
		sm.FeedHudDiffFraction(0.99f, false, false, 20000ull); // frame 1
		sm.FeedHudDiffFraction(0.99f, false, false, 20120ull); // frame 2
		CHECK(sm.IsInOverlay());
		CHECK(sm.OverlayFrames() == 2u);
		sm.NotifyTransition(20250ull);
		CHECK(sm.IsInOverlay());
		CHECK(!sm.ConsumeOverlayExit(exitInfo));
		sm.EndOverlay(20300ull);
		CHECK(!sm.IsInOverlay());
		CHECK(sm.OverlayFrames() == 0u);
		CHECK(sm.ConsumeOverlayExit(exitInfo));
		CHECK(exitInfo.frames == 2u);
		CHECK(exitInfo.durationMs == 300ull);
		CHECK(exitInfo.reason == OverlayExitReason::Reset);
		CHECK(OverlayExitReasonField(exitInfo.reason) != nullptr);
		// Ending again outside overlay must not emit a duplicate exit.
		sm.EndOverlay(20400ull);
		CHECK(!sm.ConsumeOverlayExit(exitInfo));

		// 4) Entering overlay a second time after reset restarts counter cleanly from 0 -> 1.
		sm.FeedHudDiffFraction(0.98f, false, false, 25000ull); // outside grace window (>2000ms)
		CHECK(sm.IsInOverlay());
		CHECK(sm.OverlayFrames() == 1u);
		CHECK(sm.OverlayStartMs() == 25000ull);

		// 5) Overlay held past kHealthyOverlayTimeoutMs -> exits with reason=Timeout (and T3).
		sm.FeedHudDiffFraction(0.98f, false, false, 25000ull + StateMachine::kHealthyOverlayTimeoutMs);
		CHECK(!sm.IsInOverlay());
		CHECK(sm.ConsumeOverlayExit(exitInfo));
		CHECK(exitInfo.reason == OverlayExitReason::Timeout);
		CHECK(exitInfo.durationMs == StateMachine::kHealthyOverlayTimeoutMs);
		CHECK(OverlayExitReasonField(OverlayExitReason::Confirmed) == nullptr);
	}

	// Tier 2 unsafe-diff / overlay suppression (WWM menu bleed during grace & healthy overlay exit).
	{
		StateMachine sm;
		Inputs in{};
		in.mode = Mode::Tier2DiffComposite;
		in.hudlessUiEnabled = true;
		in.hasGameHudless = true;
		in.hudlessStructurallyValid = true;
		in.gpuComputeAvailable = true;

		// 1) Immediate diff=0.80 inside the 2 s transition grace window suppresses HUDLess scene & composite.
		sm.NotifyTransition(1000ull);
		sm.FeedHudDiffFraction(0.80f, false, false, 1100ull);
		CHECK(!sm.IsGpuMarkedBroken());
		CHECK(!sm.IsInOverlay());
		Decision dGrace = sm.Evaluate(in);
		CHECK(dGrace.activeTier == ActiveTier::Tier2DiffComposite);
		CHECK(!dGrace.useHudlessAsSceneSource);
		CHECK(dGrace.substituteBackbufferForHudless);
		CHECK(!dGrace.runHudDiffComposite);
		CHECK(dGrace.runHudDiffGuard);

		// 2) Before everHealthy_ latches, returning to diff=0.05 restores HUDLess scene & composite immediately.
		sm.FeedHudDiffFraction(0.05f, false, false, 1200ull);
		Decision dBack = sm.Evaluate(in);
		CHECK(dBack.activeTier == ActiveTier::Tier2DiffComposite);
		CHECK(dBack.useHudlessAsSceneSource);
		CHECK(!dBack.substituteBackbufferForHudless);
		CHECK(dBack.runHudDiffComposite);
		CHECK(dBack.runHudDiffGuard);

		// 3) After everHealthy_ latches, entering overlay suppresses HUDLess and exits only after 3 healthy samples.
		for (uint32_t i = 0; i < StateMachine::kEverHealthyConfirmFrames; ++i)
			sm.FeedHudDiffFraction(0.05f, false, false, 4000ull + i * 100ull);
		CHECK(sm.EverHealthy());

		sm.FeedHudDiffFraction(0.80f, false, false, 5000ull);
		CHECK(sm.IsInOverlay());
		Decision dOverlay = sm.Evaluate(in);
		CHECK(dOverlay.activeTier == ActiveTier::Tier2DiffComposite);
		CHECK(!dOverlay.useHudlessAsSceneSource);
		CHECK(dOverlay.substituteBackbufferForHudless);
		CHECK(!dOverlay.runHudDiffComposite);
		CHECK(dOverlay.runHudDiffGuard);

		// Two healthy samples keep overlay active (hysteresis requires kOverlayExitConfirmFrames = 3).
		sm.FeedHudDiffFraction(0.05f, false, false, 5100ull);
		sm.FeedHudDiffFraction(0.05f, false, false, 5200ull);
		CHECK(sm.IsInOverlay());
		Decision dStillOverlay = sm.Evaluate(in);
		CHECK(!dStillOverlay.useHudlessAsSceneSource);
		CHECK(dStillOverlay.substituteBackbufferForHudless);
		CHECK(!dStillOverlay.runHudDiffComposite);

		// Third healthy sample exits overlay and restores HUDLess scene & composite.
		sm.FeedHudDiffFraction(0.05f, false, false, 5300ull);
		CHECK(!sm.IsInOverlay());
		Decision dExited = sm.Evaluate(in);
		CHECK(dExited.activeTier == ActiveTier::Tier2DiffComposite);
		CHECK(dExited.useHudlessAsSceneSource);
		CHECK(!dExited.substituteBackbufferForHudless);
		CHECK(dExited.runHudDiffComposite);
		CHECK(dExited.runHudDiffGuard);
	}

	// --- DX-E: Tier 4 (Cleaner UI) mode numbering, migration, usability, arbiter (§6.4) ---
	{
		// 1. Migration: legacy 4 (version < 2) -> 5 (Off); version 2 keeps 4; empty/default 0 stays 0.
		bool migrated = false;
		CHECK(MigrateHudTierMode(4, 0, migrated) == static_cast<int32_t>(Mode::Off));
		CHECK(migrated);
		CHECK(MigrateHudTierMode(4, 1, migrated) == static_cast<int32_t>(Mode::Off));
		CHECK(migrated);
		CHECK(MigrateHudTierMode(4, 2, migrated) == static_cast<int32_t>(Mode::Tier4CleanerUi));
		CHECK(!migrated);
		CHECK(MigrateHudTierMode(0, 0, migrated) == 0);
		CHECK(!migrated);
		CHECK(MigrateHudTierMode(5, 2, migrated) == 5);
		CHECK(!migrated);
		CHECK(MigrateHudTierMode(99, 2, migrated) == kHudTierModeMax);
		CHECK(MigrateHudTierMode(-3, 0, migrated) == 0);
		CHECK(kHudTierModeMax == 5);
		CHECK(kHudTierModeVersion == 2);
	}
	{
		// 2. Forced Tier 4: usable -> Tier 4 even if HUDless is present; unusable -> Tier 3 with reason.
		StateMachine sm;
		Inputs in{};
		in.mode = Mode::Tier4CleanerUi;
		in.hasGameHudless = true;
		in.hudlessStructurallyValid = true;
		in.gpuComputeAvailable = true;
		in.cleanerUiUsable = true;
		in.cleanerUiReason = "ok";

		Decision d = sm.Evaluate(in);
		CHECK(d.activeTier == ActiveTier::Tier4CleanerUi);
		CHECK(d.runCleanerUi);
		CHECK(!d.runStaticHudUpdate && !d.runStaticHudComposite && !d.runToneMapMatch && !d.useXeFgNativeUi);

		// Unusable falls back to Tier 3 branch with reason.
		in.cleanerUiUsable = false;
		in.cleanerUiReason = "vulkan_route";
		Decision dFallback = sm.Evaluate(in);
		CHECK(dFallback.activeTier == ActiveTier::Tier3Hybrid);
		CHECK(!dFallback.runCleanerUi);
		CHECK(dFallback.runStaticHudUpdate);
		CHECK(std::strcmp(dFallback.reason, "vulkan_route") == 0);

		// 3 consecutive missed commits -> cleaner_ui_missed fallback to Tier 3; commit recovers.
		in.cleanerUiUsable = true;
		in.cleanerUiReason = "ok";
		sm.NotifyCleanerUiCommit(false);
		sm.NotifyCleanerUiCommit(false);
		CHECK(sm.Evaluate(in).activeTier == ActiveTier::Tier4CleanerUi);
		sm.NotifyCleanerUiCommit(false);
		Decision dMissed = sm.Evaluate(in);
		CHECK(dMissed.activeTier == ActiveTier::Tier3Hybrid);
		CHECK(std::strcmp(dMissed.reason, "cleaner_ui_missed") == 0);
		sm.NotifyCleanerUiCommit(true);
		CHECK(sm.Evaluate(in).activeTier == ActiveTier::Tier4CleanerUi);

		// In Tier 3 nothing commits: it tries again by itself after 30 s, and one that still misses goes back
		for (int i = 0; i < 3; ++i) sm.NotifyCleanerUiCommit(false);
		sm.NotifyCleanerUiRealPair(false, 1000u);
		sm.NotifyCleanerUiRealPair(false, 1000u + StateMachine::kCleanerUiLockBaseMs - 1u);
		CHECK(sm.Evaluate(in).activeTier == ActiveTier::Tier3Hybrid);
		sm.NotifyCleanerUiRealPair(false, 1000u + StateMachine::kCleanerUiLockBaseMs);
		CHECK(sm.Evaluate(in).activeTier == ActiveTier::Tier4CleanerUi);
		for (int i = 0; i < 3; ++i) sm.NotifyCleanerUiCommit(false);
		CHECK(sm.Evaluate(in).activeTier == ActiveTier::Tier3Hybrid);
	}
	{
		// 3. Auto with tier4AutoEnabled == false is identical to pre-Tier-4 on all combinations, including WMMA.
		StateMachine sm;
		Inputs in{};
		in.mode = Mode::Auto;
		in.gpuComputeAvailable = true;
		in.cleanerUiUsable = true;
		in.tier4AutoEnabled = false;
		Decision dNoHudless = sm.Evaluate(in);
		CHECK(dNoHudless.activeTier == ActiveTier::Tier3Hybrid);
		CHECK(!dNoHudless.runCleanerUi && !dNoHudless.runCleanerUiProbe);

		in.preferNativeForWmma = true;
		Decision dWmma = sm.Evaluate(in);
		CHECK(dWmma.activeTier == ActiveTier::Interpolated);
		CHECK(std::strcmp(dWmma.reason, "wmma-auto-keep-hw-route") == 0);
		CHECK(!dWmma.runCleanerUi && !dWmma.runCleanerUiProbe);
	}
	{
		// 4. Auto arbiter: promote after 3x drag >= 0.2%, stay on low drag, demote on 8x hud > 35% with 30s..300s backoff.
		StateMachine sm;
		Inputs in{};
		in.mode = Mode::Auto;
		in.gpuComputeAvailable = true;
		in.cleanerUiUsable = true;
		in.tier4AutoEnabled = true;

		// Probe cadence: pairs 0 and 1 active (readback on pair 1), pairs 2..15 inactive.
		sm.NotifyCleanerUiRealPair(false, 1000ull);
		CHECK(sm.Evaluate(in).runCleanerUiProbe);
		CHECK(!sm.IsCleanerUiProbeReadbackPair());
		sm.NotifyCleanerUiRealPair(false, 1016ull);
		CHECK(sm.Evaluate(in).runCleanerUiProbe);
		CHECK(sm.IsCleanerUiProbeReadbackPair());
		sm.NotifyCleanerUiRealPair(false, 1032ull);
		CHECK(!sm.Evaluate(in).runCleanerUiProbe);

		// 2 valid drag samples (>= 0.2%) not yet promoted; skipped samples neither increment nor reset streak.
		sm.FeedCleanerUiStats(20u, 3u, 1000u, 50u, 0u, true, true, false, 2000ull);  // 0.3% drag (#1)
		sm.FeedCleanerUiStats(20u, 3u, 1000u, 50u, 0u, true, true, false, 2100ull);  // 0.3% drag (#2)
		CHECK(!sm.IsCleanerUiAutoActive());

		// Skipped samples: movingTiles == 0, non-consecutive, M1 frozen, reset + 4 frames, transition grace, overlay.
		sm.FeedCleanerUiStats(20u, 0u, 1000u, 0u, 0u, true, true, false, 2150ull);   // still screen -> skip
		sm.FeedCleanerUiStats(20u, 0u, 1000u, 50u, 0u, false, true, false, 2160ull); // non-consecutive -> skip
		sm.FeedCleanerUiStats(20u, 0u, 1000u, 50u, 0u, true, true, true, 2170ull);   // M1 frozen -> skip
		sm.NotifyTransition(2200ull);
		sm.FeedCleanerUiStats(20u, 0u, 1000u, 50u, 0u, true, true, false, 2500ull);  // within 2s grace -> skip
		sm.NotifyCleanerUiRealPair(true, 5000ull); // arms 4-frame reset cooldown
		sm.FeedCleanerUiStats(20u, 0u, 1000u, 50u, 0u, true, true, false, 5016ull);  // in reset cooldown -> skip
		for (int i = 0; i < 4; ++i)
			sm.NotifyCleanerUiRealPair(false, 5032ull + i * 16ull);

		// 3rd valid drag sample promotes immediately (proving skipped samples did NOT reset streak).
		sm.FeedCleanerUiStats(20u, 2u, 1000u, 50u, 0u, true, true, false, 6000ull);  // 0.2% drag (#3)
		CHECK(sm.IsCleanerUiAutoActive());
		CHECK(sm.CleanerUiUpCount() == 1u);
		Decision dT4 = sm.Evaluate(in);
		CHECK(dT4.activeTier == ActiveTier::Tier4CleanerUi);
		CHECK(dT4.runCleanerUi);
		CHECK(!dT4.runStaticHudUpdate && !dT4.runStaticHudComposite);

		// Low drag does NOT demote Tier 4.
		for (int i = 0; i < 12; ++i)
			sm.FeedCleanerUiStats(20u, 0u, 1000u, 50u, 0u, true, true, false, 7000ull + i * 16ull);
		CHECK(sm.IsCleanerUiAutoActive());

		// 8 consecutive hud > 35% demotes and locks for 30 s.
		for (int i = 0; i < 7; ++i)
			sm.FeedCleanerUiStats(360u, 5u, 1000u, 50u, 0u, true, true, false, 10000ull + i * 16ull);
		CHECK(sm.IsCleanerUiAutoActive());
		sm.FeedCleanerUiStats(360u, 5u, 1000u, 50u, 0u, true, true, false, 10200ull);
		CHECK(!sm.IsCleanerUiAutoActive());
		CHECK(sm.CleanerUiDownCount() == 1u);
		CHECK(sm.CleanerUiLockUntilMs() == 40200ull);

		// During 30s lock, drag >= 0.2% cannot re-promote.
		for (int i = 0; i < 5; ++i)
			sm.FeedCleanerUiStats(20u, 10u, 1000u, 50u, 0u, true, true, false, 20000ull + i * 16ull);
		CHECK(!sm.IsCleanerUiAutoActive());

		// After lock expires, 3 valid drag samples re-promote; next false-pos demotion locks for 60 s.
		for (int i = 0; i < 3; ++i)
			sm.FeedCleanerUiStats(20u, 10u, 1000u, 50u, 0u, true, true, false, 50000ull + i * 16ull);
		CHECK(sm.IsCleanerUiAutoActive());
		for (int i = 0; i < 8; ++i)
			sm.FeedCleanerUiStats(400u, 5u, 1000u, 50u, 0u, true, true, false, 60000ull + i * 16ull);
		CHECK(!sm.IsCleanerUiAutoActive());
		CHECK(sm.CleanerUiLockUntilMs() == 60000ull + 7 * 16ull + 60000ull);

		// Immediate demotion when cleanerUiUsable becomes false.
		for (int i = 0; i < 3; ++i)
			sm.FeedCleanerUiStats(20u, 10u, 1000u, 50u, 0u, true, true, false, 200000ull + i * 16ull);
		CHECK(sm.IsCleanerUiAutoActive());
		sm.FeedCleanerUiStats(20u, 10u, 1000u, 50u, 0u, true, false, false, 200100ull);
		CHECK(!sm.IsCleanerUiAutoActive());
	}

	{
		// 5. Cleaner UI by default: Auto has it from the first frame on where it would have the static mask alone, and nowhere else.
		CHECK(CleanerUiMayRun(static_cast<int32_t>(Mode::Tier4CleanerUi), false, false));
		CHECK(CleanerUiMayRun(static_cast<int32_t>(Mode::Auto), true, true));
		CHECK(!CleanerUiMayRun(static_cast<int32_t>(Mode::Auto), false, true) && !CleanerUiMayRun(static_cast<int32_t>(Mode::Auto), true, false));
		for (const Mode m : { Mode::Tier1NativeOnly, Mode::Tier2DiffComposite, Mode::Tier3Hybrid, Mode::Off })
			CHECK(!CleanerUiMayRun(static_cast<int32_t>(m), true, true));

		StateMachine sm;
		Inputs in{};
		in.mode = Mode::Auto;
		in.gpuComputeAvailable = true;
		in.toneMapMatchAvailable = true;
		in.cleanerUiUsable = true;
		in.cleanerUiReason = "ok";
		in.tier4AutoEnabled = in.cleanerUiFirst = true;
		Decision d = sm.Evaluate(in);
		CHECK(d.activeTier == ActiveTier::Tier4CleanerUi && d.runCleanerUi && d.wantsCleanerUi && !d.runCleanerUiProbe);
		CHECK(!d.runStaticHudUpdate && !d.runStaticHudComposite && !d.useXeFgNativeUi);

		// Until it can run it's Tier 3, which has to ask for it: the composition isn't on for anything else
		in.cleanerUiUsable = false;
		in.cleanerUiReason = "compiling";
		d = sm.Evaluate(in);
		CHECK(d.activeTier == ActiveTier::Tier3Hybrid && !d.runCleanerUi && !d.runCleanerUiProbe && d.runStaticHudUpdate && d.wantsCleanerUi);
		in.cleanerUiUsable = true;

		// The game's own picture without the interface comes first, and nothing of Cleaner UI's is asked for then
		in.hasGameHudless = in.hudlessStructurallyValid = true;
		d = sm.Evaluate(in);
		CHECK(d.activeTier == ActiveTier::Tier1Native && d.useXeFgNativeUi && !d.runCleanerUi && !d.wantsCleanerUi);
		in.hudlessStructurallyValid = false;
		in.hudlessFormatMismatch = true;
		d = sm.Evaluate(in);
		CHECK(d.activeTier == ActiveTier::Tier3Hybrid && d.runToneMapMatch && !d.runCleanerUi && !d.wantsCleanerUi);
		in.hasGameHudless = in.hudlessFormatMismatch = false;
		in.hasSeparateUiPlane = true;
		d = sm.Evaluate(in);
		CHECK(d.activeTier == ActiveTier::Tier1Native && !d.wantsCleanerUi);
		in.hasSeparateUiPlane = false;

		// Nor with the master switch off, in the other modes, or on the bridge that keeps its networks
		in.hudlessUiEnabled = false;
		CHECK(sm.Evaluate(in).activeTier == ActiveTier::Interpolated && !sm.Evaluate(in).wantsCleanerUi);
		in.hudlessUiEnabled = true;
		in.preferNativeForWmma = true;
		CHECK(sm.Evaluate(in).activeTier == ActiveTier::Interpolated && !sm.Evaluate(in).wantsCleanerUi);
		in.preferNativeForWmma = false;
		for (const Mode m : { Mode::Tier1NativeOnly, Mode::Tier2DiffComposite, Mode::Tier3Hybrid, Mode::Off })
		{
			in.mode = m;
			CHECK(!sm.Evaluate(in).runCleanerUi && !sm.Evaluate(in).wantsCleanerUi);
		}
		in.mode = Mode::Auto;
		in.tier4AutoEnabled = in.cleanerUiFirst = false;
		CHECK(sm.Evaluate(in).activeTier == ActiveTier::Tier3Hybrid && !sm.Evaluate(in).wantsCleanerUi);
		in.tier4AutoEnabled = in.cleanerUiFirst = true;

		// Too much of the picture taken for interface, 8 pairs in a row: Tier 3 for 30 s, and then until the probes see it being dragged
		for (int i = 0; i < 7; ++i)
			sm.FeedCleanerUiStats(360u, 5u, 1000u, 50u, 0u, true, true, false, 10000ull + i * 16ull, true);
		CHECK(sm.Evaluate(in).activeTier == ActiveTier::Tier4CleanerUi && sm.CleanerUiDownCount() == 0u);
		sm.FeedCleanerUiStats(360u, 5u, 1000u, 50u, 0u, true, true, false, 10200ull, true);
		d = sm.Evaluate(in);
		CHECK(d.activeTier == ActiveTier::Tier3Hybrid && d.wantsCleanerUi && sm.CleanerUiDownCount() == 1u);
		sm.FeedCleanerUiStats(20u, 0u, 1000u, 50u, 0u, true, false, false, 11000ull, true); // not usable for a while: it isn't forgotten
		CHECK(sm.Evaluate(in).activeTier == ActiveTier::Tier3Hybrid);
		for (int i = 0; i < 9; ++i)
			sm.FeedCleanerUiStats(20u, i % 3 == 2 ? 0u : 10u, 1000u, 50u, 0u, true, true, false, (i < 5 ? 20000ull : 50000ull) + i * 16ull, true);
		CHECK(sm.Evaluate(in).activeTier == ActiveTier::Tier3Hybrid); // locked, and later never three times in a row
		sm.NotifyCleanerUiRealPair(false, 50200ull);
		CHECK(sm.Evaluate(in).runCleanerUiProbe);
		for (int i = 0; i < 3; ++i)
			sm.FeedCleanerUiStats(20u, 10u, 1000u, 50u, 0u, true, true, false, 50300ull + i * 16ull, true);
		CHECK(sm.Evaluate(in).activeTier == ActiveTier::Tier4CleanerUi);

		// One that goes away and comes back needs no probes
		sm.FeedCleanerUiStats(20u, 0u, 1000u, 50u, 0u, true, false, false, 51000ull, true);
		CHECK(sm.Evaluate(in).activeTier == ActiveTier::Tier4CleanerUi);

		// Where it never gets in, it asks for nothing between the tries, and they are 30 s, 60 s and at most 5 minutes apart
		uint64_t now = 100000ull;
		for (const uint64_t wait : { 30000ull, 60000ull, 120000ull, 240000ull, 300000ull, 300000ull })
		{
			for (int i = 0; i < 3; ++i) sm.NotifyCleanerUiCommit(false);
			CHECK(sm.Evaluate(in).activeTier == ActiveTier::Tier3Hybrid && !sm.Evaluate(in).wantsCleanerUi);
			sm.NotifyCleanerUiRealPair(false, now);
			sm.NotifyCleanerUiRealPair(false, now + wait - 1u);
			CHECK(sm.Evaluate(in).activeTier == ActiveTier::Tier3Hybrid);
			sm.NotifyCleanerUiRealPair(false, now += wait);
			CHECK(sm.Evaluate(in).activeTier == ActiveTier::Tier4CleanerUi);
		}
		sm.NotifyCleanerUiCommit(true);
		for (int i = 0; i < 3; ++i) sm.NotifyCleanerUiCommit(false);
		sm.NotifyCleanerUiRealPair(false, now);
		sm.NotifyCleanerUiRealPair(false, now + StateMachine::kCleanerUiLockBaseMs);
		CHECK(sm.Evaluate(in).activeTier == ActiveTier::Tier4CleanerUi);
	}

	// Where Tier 4 can find the interface by the game's HUDless, Auto has it instead of Tier 1, and XeFG doesn't get that picture
	{
		StateMachine sm;
		Inputs in{};
		in.mode = Mode::Auto;
		in.gpuComputeAvailable = in.toneMapMatchAvailable = true;
		in.hasGameHudless = in.hudlessStructurallyValid = true;
		in.tier4AutoEnabled = in.cleanerUiFirst = in.cleanerUiByImage = in.cleanerUiUsable = true;
		in.cleanerUiReason = "ok";
		Decision d = sm.Evaluate(in);
		CHECK(d.activeTier == ActiveTier::Tier4CleanerUi && d.runCleanerUi && d.cleanerUiByImage && d.wantsCleanerUi);
		CHECK(!d.useXeFgNativeUi && !d.useHudlessAsSceneSource && !d.runHudDiffComposite && !d.substituteBackbufferForHudless);
		CHECK(d.runHudDiffGuard); // it still has to notice one that is broken, or the shown picture once more
		// Tier 1 until it can run, but it's asked for
		in.cleanerUiUsable = false;
		d = sm.Evaluate(in);
		CHECK(d.activeTier == ActiveTier::Tier1Native && d.useXeFgNativeUi && !d.runCleanerUi && !d.cleanerUiByImage && d.wantsCleanerUi);
		in.cleanerUiUsable = true;
		// And after it has missed frames, for a while
		for (int i = 0; i < 3; ++i) sm.NotifyCleanerUiCommit(false);
		d = sm.Evaluate(in);
		CHECK(d.activeTier == ActiveTier::Tier1Native && !d.wantsCleanerUi);
		sm.NotifyCleanerUiCommit(true);
		// What else there is for such a picture stays before it
		in.hudAlpha = true;
		CHECK(sm.Evaluate(in).activeTier == ActiveTier::Tier2DiffComposite && !sm.Evaluate(in).cleanerUiByImage);
		in.hudAlpha = false;
		in.preferNativeForWmma = true;
		CHECK(sm.Evaluate(in).activeTier == ActiveTier::Tier1Native && !sm.Evaluate(in).wantsCleanerUi);
		in.preferNativeForWmma = false;
		in.tier4AutoEnabled = false;
		CHECK(sm.Evaluate(in).activeTier == ActiveTier::Tier1Native);
		in.tier4AutoEnabled = true;
		// Chosen itself: by the picture if there is one to use
		in.mode = Mode::Tier4CleanerUi;
		CHECK(sm.Evaluate(in).runCleanerUi && sm.Evaluate(in).cleanerUiByImage);
		in.hudlessStructurallyValid = false;
		CHECK(sm.Evaluate(in).runCleanerUi && !sm.Evaluate(in).cleanerUiByImage);
		in.hudlessStructurallyValid = true;
		in.hudlessUiEnabled = false;
		CHECK(sm.Evaluate(in).runCleanerUi && !sm.Evaluate(in).cleanerUiByImage);
		in.hudlessUiEnabled = true;
		for (const Mode m : { Mode::Tier1NativeOnly, Mode::Tier2DiffComposite, Mode::Tier3Hybrid, Mode::Off })
		{
			in.mode = m;
			CHECK(!sm.Evaluate(in).cleanerUiByImage && !sm.Evaluate(in).runCleanerUi);
		}
		// A menu over the whole screen doesn't send it back and forth: DirectX 12's context would be made again each time
		in.mode = Mode::Auto;
		uint64_t now = 100000ull;
		for (int i = 0; i < 8; ++i) sm.FeedHudDiffFraction(0.05f, false, false, now += 16ull);
		for (int i = 0; i < 40; ++i) sm.FeedHudDiffFraction(0.9f, false, false, now += 16ull);
		CHECK(sm.IsInOverlay() && sm.Evaluate(in).activeTier == ActiveTier::Tier4CleanerUi && sm.Evaluate(in).cleanerUiByImage);
		// Up to Tier 4's verdict on it, how many pixels differ says nothing: something may change its colors afterwards. The guard, which goes by
		// that, would have sent it to Tier 3 by then
		{
			StateMachine colors;
			in.cleanerUiJudges = true;
			for (int i = 0; i < 40; ++i) colors.FeedHudDiffFraction(0.95f, false, false, now += 16ull);
			d = colors.Evaluate(in);
			CHECK(d.activeTier == ActiveTier::Tier4CleanerUi && d.runCleanerUi && d.cleanerUiByImage && d.wantsCleanerUi && !d.runHudDiffGuard && !d.runToneMapMatch);
			in.cleanerUiJudges = false;
			d = colors.Evaluate(in);
			CHECK(d.activeTier != ActiveTier::Tier1Native && !d.cleanerUiByImage);
			in.cleanerUiJudges = true;
			in.cleanerUiByImage = false; // nor where it can't look at it, or somebody has chosen something else
			CHECK(!colors.Evaluate(in).cleanerUiByImage);
			in.cleanerUiByImage = true;
			in.hudAlpha = true;
			CHECK(!colors.Evaluate(in).cleanerUiByImage);
			in.hudAlpha = false;
			for (const Mode m : { Mode::Tier1NativeOnly, Mode::Tier2DiffComposite, Mode::Tier3Hybrid, Mode::Off })
			{
				in.mode = m;
				CHECK(!colors.Evaluate(in).runCleanerUi);
			}
			in.mode = Mode::Auto;
			in.cleanerUiJudges = false;
		}
		CHECK(GoesByHudless(CleanerUiBy::Hudless) && GoesByHudless(CleanerUiBy::HudlessMatched) && !GoesByHudless(CleanerUiBy::LookingMatched));
		CHECK(std::string_view(CleanerUiByName(CleanerUiBy::HudlessMatched)) == "used_colors_adapted" &&
			std::string_view(CleanerUiOnText(CleanerUiBy::HudlessMatched)).rfind("on, by the game's picture", 0) == 0);
		CHECK(!GoesByHudless(CleanerUiBy::Alpha) && !GoesByHudless(CleanerUiBy::AlphaLooking)); // XeFG doesn't get that one
		// The menu and the log say each of them in words of its own, and all but the two that are XeFG's or the picture's that it's on by itself
		CHECK(std::string_view(CleanerUiOnText(CleanerUiBy::Itself)) == "on");
		for (int a = 0; a <= static_cast<int>(CleanerUiBy::HudlessHeld); ++a)
		{
			const std::string_view text = CleanerUiOnText(static_cast<CleanerUiBy>(a)), name = CleanerUiByName(static_cast<CleanerUiBy>(a));
			CHECK(((a >= static_cast<int>(CleanerUiBy::HudlessHasHud) && a <= static_cast<int>(CleanerUiBy::HudlessWrong)) || a == static_cast<int>(CleanerUiBy::AlphaTurnedDown)) ==
				(text.rfind("on by itself: ", 0) == 0));
			for (int b = 0; b < a; ++b)
				CHECK(text != CleanerUiOnText(static_cast<CleanerUiBy>(b)) && name != CleanerUiByName(static_cast<CleanerUiBy>(b)));
		}
	}

	// An input that has gone missing is back after 8 frames in a row
	{
		SteadyInput input;
		CHECK(input.Use(true) && input.Use(true) && !input.Use(false));
		for (int i = 0; i < 7; ++i) CHECK(!input.Use(true));
		CHECK(input.Use(true) && input.Use(true));
		for (int i = 0; i < 100; ++i) CHECK(!input.Use(i % 8 != 0)); // now and then
		SteadyInput late;
		for (int i = 0; i < 9; ++i) CHECK(late.Use(i != 0) == (i == 8));
	}

	// Cleaner UI goes by the game's picture or not at all, but only while that picture is handed over
	{
		OnlyByPicture by;
		CHECK(!by.Next(false, false, true)); // the game has given none yet
		CHECK(by.Next(true, true, true) && !by.Next(true, true, false));
		CHECK(by.Next(true, true, true) && !by.Next(true, false, true)); // turned off in the menu, or of another size
		CHECK(by.Next(true, true, true));
		for (int i = 0; i < 119; ++i)
			CHECK(by.Next(false, false, true)); // left out for a moment
		CHECK(!by.Next(false, false, true) && !by.Next(false, false, true)); // it's gone
		CHECK(by.Next(true, true, true));
	}

	// A film grain goes both ways, an interface only one (HudGrain.h)
	{
		const auto tile = [](auto&& of) {
			HudGrainTile t;
			for (int i = 0; i < 64; ++i)
			{
				const float bare[3] = { 0.5f, 0.4f, 0.3f }, by = of(i) / 255.0f, with[3] = { bare[0] + by, bare[1] + by, bare[2] + by };
				t.Add(with, bare);
			}
			return t;
		};
		const auto grain = [](float steps) { return [steps](int i) { return static_cast<float>(i * 29 % 64) / 31.5f * steps - steps; }; };
		CHECK(!tile(grain(0.0f)).IsGrain() && !tile(grain(2.0f)).IsGrain() && !tile(grain(3.0f)).IsGrain()); // Tier 2 doesn't see that one at all
		CHECK(tile(grain(6.0f)).IsGrain() && tile(grain(12.0f)).IsGrain() && tile(grain(16.0f)).IsGrain());
		CHECK(!tile([](int) { return 6.0f; }).IsGrain() && !tile([](int) { return -10.0f; }).IsGrain()); // a panel that's hardly there, a vignette
		CHECK(!tile([](int i) { return i % 5 == 0 ? 9.0f : 0.0f; }).IsGrain());                         // faint letters
		CHECK(!tile([](int i) { return i % 2 == 0 ? 60.0f : -60.0f; }).IsGrain());                      // letters with a shadow: far more than a grain
		CHECK(tile([&](int i) { return i < 32 ? 90.0f : grain(8.0f)(i); }).IsGrain());                  // a panel over half of it, with a grain beside it
		const HudGrainTile six = tile(grain(6.0f));
		CHECK(six.of == 64u && six.Mean() > 3u * 4096u / 255u - 4u && six.Mean() < 3u * 4096u / 255u + 4u); // half of the steps on average
		CHECK(HudGrainTile{}.Mean() == 0u && !HudGrainTile{}.IsGrain());

		// It takes two frames that have it all over the picture, and eight without to forget it
		const uint32_t w = 1920u, h = 1080u, all = HudGrainWatch::Tiles(w, h), mean = six.Mean();
		CHECK(all == 60u * 34u);
		HudGrainWatch watch;
		CHECK(!watch.On() && !watch.Spoils(false));
		watch.Look(all / 5u, all / 5u * mean, w, h); // in a part of it: a noisy television in the game, or a panel with a pattern
		watch.Look(all / 5u, all / 5u * mean, w, h);
		watch.Look(all / 5u, all / 5u * mean, w, h);
		CHECK(!watch.On() && !watch.Spoils(false));
		watch.Look(all / 2u, all / 2u * mean, w, h);
		CHECK(!watch.On() && watch.Spoils(false)); // what was counted in this frame is the grain's already
		watch.Look(0u, 0u, w, h);
		CHECK(!watch.Spoils(false));
		watch.Look(all / 2u, all / 2u * mean, w, h);
		watch.Look(all / 2u, all / 2u * mean, w, h);
		CHECK(watch.On() && watch.Spoils(false) && !watch.Spoils(true));
		CHECK(watch.Steps() == 11 && watch.Limit() > 6.0f / 255.0f); // all of the grain's dots, and not much more
		for (int i = 0; i < 7; ++i) watch.Look(0u, 0u, w, h);
		CHECK(watch.On());
		watch.Look(all / 5u, all / 5u * mean, w, h); // a little is enough to go on, as in a dark scene
		for (int i = 0; i < 7; ++i) watch.Look(0u, 0u, w, h);
		CHECK(watch.On() && watch.Spoils(false));
		watch.Look(0u, 0u, w, h);
		CHECK(!watch.On() && !watch.Spoils(false));
		for (const float steps : { 0.5f, 40.0f }) // never less than it takes, and never so much that an interface goes along
		{
			HudGrainWatch other;
			for (int i = 0; i < 2; ++i) other.Look(all, all * static_cast<uint32_t>(steps * 4096.0f / 255.0f), w, h);
			CHECK(other.On() && other.Limit() >= kGrainLeast && other.Limit() <= kGrainMost);
		}
		HudGrainWatch none;
		none.Look(0u, 0u, 0u, 0u);
		CHECK(!none.On());

		// What is interface all the same
		const float limit = 10.0f / 255.0f, dot = 11.0f / 255.0f, far = 30.0f / 255.0f, grainy = 5.0f / 255.0f;
		const auto stays = [&](std::initializer_list<float> v) {
			float a[9];
			std::copy(v.begin(), v.end(), a);
			return HudStays(a, limit);
		};
		CHECK(!stays({ grainy, grainy, grainy, grainy, grainy, grainy, grainy, grainy, grainy }));
		CHECK(!stays({ grainy, grainy, grainy, grainy, dot, grainy, grainy, grainy, grainy }));  // a grain's largest dot, by itself
		CHECK(stays({ grainy, grainy, grainy, grainy, far, grainy, grainy, grainy, grainy }));   // a crosshair of one pixel
		CHECK(stays({ grainy, dot, grainy, grainy, dot, grainy, grainy, dot, grainy }));         // a thin line
		CHECK(!stays({ far, far, far, grainy, grainy, grainy, grainy, grainy, grainy }));        // beside a panel: no fringe of the old scene
		CHECK(stays({ far, far, far, far, grainy, far, far, far, far }));                        // in a panel, where it has the scene's color

		// With nothing but a grain the generated scene gets what the real frame has more, and the picture is Tier 2's as ever without one
		const float real = 0.52f, bare = 0.5f, made = 0.8f;
		CHECK(std::fabs(BlendHudAlpha(real, bare, made, 1.0f, 1.0f) - 0.82f) < 1e-6f && BlendHudAlpha(bare, bare, made, 1.0f, 1.0f) == made);

		// The state machine: a game with a grain of 6 steps, whose HUDLess is of use all the same. Without regard to the grain it would be given up
		for (const bool regard : { false, true })
		{
			StateMachine sm;
			HudGrainWatch w2;
			for (int frame = 0; frame < 20; ++frame)
			{
				const bool by = regard && w2.On();
				w2.Look(all, all * mean, w, h);
				if (!regard || !w2.Spoils(by))
					sm.FeedHudDiffFraction(by ? 0.03f : 0.60f, false, false, 1000ull + static_cast<uint64_t>(frame) * 16ull);
			}
			Inputs in{};
			in.mode = Mode::Tier2DiffComposite;
			in.hasGameHudless = in.hudlessStructurallyValid = true;
			const auto d = sm.Evaluate(in);
			CHECK((d.activeTier == ActiveTier::Tier2DiffComposite && d.runHudDiffComposite) == regard);
			CHECK(sm.IsGpuMarkedBroken() != regard);
		}
	}

	std::printf("hud_tier_test: %d checks, %d failed\n", gChecks, gFailures);
	return gFailures == 0 ? 0 : 1;
}
