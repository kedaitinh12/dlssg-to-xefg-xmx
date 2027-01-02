// 3-Tier Adaptive HUD Protection & Fallback Policy (shared across DX12, Vulkan, and unit tests).
//
// Tier 1 (NativeHudless): Uses the game's native DLSSG.HUDLess / DLSSG.UI plane through XeFG UI composition,
//   continuously monitored by a lightweight 1/16-pixel GPU Pixel-Diff Guard (zero GPU stall).
//
// Tier 2 (HudDiffComposite): XeFG interpolates clean HUD-less scene in UI_MODE_AUTO and a lightweight 3x3
//   dilated compute shader (|Real - Hudless| > tolerance) composites HUD pixels on top. With "HUD alpha blending" a translucent
//   interface keeps the generated scene behind it, and Auto takes this tier instead of Tier 1.
//
// Tier 3 (Hybrid: Tone-Map Matcher + Static HUD Mask):
//   Combines two complementary protection engines, each handling the UI elements it is best suited for:
//   - HUDless Tone-Map Matcher (lazy-allocated inline 256-bin log-luminance median LUT, 0 cost/VRAM when unused):
//     Handles dynamic, animated, and semi-transparent UI whenever the game provides a HUDLess buffer whose
//     color/exposure/HDR format mismatches Backbuffer (e.g. RenoDX HDR or Witcher 3 RGBA16F vs HDR10).
//   - Temporal Static HUD Mask:
//     Handles fixed UI elements (crosshairs, static health/ammo bars, minimap borders, fixed HUD text) —
//     reinforcing static elements alongside Tone-Map Matcher, and taking over completely when a game has NO
//     HUDLess buffer, a duplicate/broken HUDLess, or when Tone-Map Matcher itself fails (>38% diff for 6 frames).
//
// Tier 4 (Cleaner UI): inside XeFG's composition, tells what stays on the screen where the motion vectors say that something moves from
//   the scene behind it. Auto has it instead of the Static HUD Mask alone (HudTier4Auto, on by default), wherever it can run. Where the game
//   gives a usable HUDLess it finds the interface by that, and Auto has it instead of Tier 1.
#pragma once

#include <atomic>
#include <cmath>
#include <cstdint>

namespace HudTier
{
	// User-selectable mode in OptiScaler menu / OptiScaler.ini (HudTierMode).
	enum class Mode : int32_t
	{
		Auto = 0,               // Automatic tier selection & escalation (default)
		Tier1NativeOnly = 1,    // Strictly Tier 1 (Native XeFG HUDless/UI) or interpolated if unavailable
		Tier2DiffComposite = 2, // Prefer Tier 2 (Custom HUD-Diff Composite), escalate to Tier 3 if HUDless breaks/missing
		Tier3Hybrid = 3,        // Force Tier 3 Hybrid (Tone-Map Match for dynamic/HDR HUD + Static Mask for fixed HUD)
		Tier4CleanerUi = 4,     // Force Tier 4 (Cleaner UI, Experimental: motion-mask + layer separation in W1d)
		Off = 5,                // Pure XeFG fast-path: disables all HudTierPass compute/readback passes for maximum FPS
	};

	inline constexpr int32_t kHudTierModeMax = static_cast<int32_t>(Mode::Off);
	inline constexpr int32_t kHudTierModeVersion = 2;

	// One-time INI migration: legacy HudTierMode=4 meant Off before Tier 4 was inserted at 4.
	inline int32_t MigrateHudTierMode(int32_t rawMode, int32_t savedVersion, bool& migrated) noexcept
	{
		if (savedVersion < kHudTierModeVersion && rawMode == 4)
		{
			migrated = true;
			return static_cast<int32_t>(Mode::Off);
		}
		migrated = false;
		if (rawMode < 0)
			return 0;
		if (rawMode > kHudTierModeMax)
			return kHudTierModeMax;
		return rawMode;
	}

	// Whether Tier 4 may run with these settings: chosen itself, or by Auto, which has it (HudTier4Auto) where the game gives no usable
	// picture without its interface
	inline constexpr bool CleanerUiMayRun(int32_t mode, bool hudlessUi, bool tier4Auto) noexcept
	{
		return mode == static_cast<int32_t>(Mode::Tier4CleanerUi) || (mode == static_cast<int32_t>(Mode::Auto) && hudlessUi && tier4Auto);
	}

	// Effective HUD protection tier active on the current frame.
	enum class ActiveTier : int32_t
	{
		Interpolated = 0,       // No separate HUD protection; UI interpolated with scene
		Tier1Native = 1,        // Tier 1: Native XeFG HUDless / UI plane (with GPU Pixel-Diff Guard)
		Tier2DiffComposite = 2, // Tier 2: Custom GPU HUD-Diff Composite (xmx_hud_composite style)
		Tier3Hybrid = 3,        // Tier 3: Hybrid fallback (Tone-Map Match + Static HUD Mask, or Static Mask alone)
		Tier4CleanerUi = 4,     // Tier 4: Cleaner UI (Delta-FG motion-based HUD mask & layer separation)
	};

	// How Tier 4 found the interface in the last frame that it was in: by itself, or by the game's HUDless. That is looked at first, and until it's
	// known to be of use the frames are XeFG's own. The ones after are by itself too, for what was seen in that HUDless
	enum class CleanerUiBy : uint8_t { Itself = 0, Looking, Hudless, HudlessHasHud, HudlessLacks, HudlessOther, HudlessWrong,
		LookingMatched, HudlessMatched, // with the shown picture's colors, which something changes after it (src/HudlessColors.h)
		HudlessSame, HudlessTurnedDown, // where it's the only way: it's as the frame now, or not of use, and nothing is cleaned
		AlphaLooking, Alpha, AlphaTurnedDown, // by a picture that is made of the shown one's alpha (src/HudByAlpha.h)
		HudlessHeld }; // another screen, as a menu, is over the scene of a picture that is of use: nothing is cleaned until it's gone

	inline constexpr bool GoesByHudless(CleanerUiBy by) noexcept { return by == CleanerUiBy::Hudless || by == CleanerUiBy::HudlessMatched; }
	// The picture is known to be of use, and goes on being the way under another screen too
	inline constexpr bool KnowsHudless(CleanerUiBy by) noexcept { return GoesByHudless(by) || by == CleanerUiBy::HudlessHeld; }

	// What the menu says next to the option when it's on
	inline constexpr const char* CleanerUiOnText(CleanerUiBy by) noexcept
	{
		switch (by)
		{
		case CleanerUiBy::Looking: return "looking at the game's picture without HUD";
		case CleanerUiBy::Hudless: return "on, by the game's picture without HUD";
		case CleanerUiBy::HudlessHasHud: return "on by itself: the game's picture without HUD has the HUD in it";
		case CleanerUiBy::HudlessLacks: return "on by itself: the game's picture without HUD lacks a part of the scene";
		case CleanerUiBy::HudlessOther: return "on by itself: the game's picture without HUD is another frame's";
		case CleanerUiBy::HudlessWrong: return "on by itself: the game's picture without HUD looks wrong";
		case CleanerUiBy::LookingMatched: return "looking at the game's picture without HUD, its colors adapted to the frame's";
		case CleanerUiBy::HudlessMatched: return "on, by the game's picture without HUD, its colors adapted to the frame's";
		case CleanerUiBy::HudlessSame: return "waiting: the game's picture without HUD is as the frame, nothing to clean";
		case CleanerUiBy::HudlessTurnedDown: return "waiting: the game's picture without HUD isn't of use now, nothing is cleaned";
		case CleanerUiBy::AlphaLooking: return "on by itself, and looking at what the frame's alpha says of the HUD";
		case CleanerUiBy::Alpha: return "on, by the frame's alpha";
		case CleanerUiBy::AlphaTurnedDown: return "on by itself: what the frame's alpha says of the HUD isn't right";
		case CleanerUiBy::HudlessHeld: return "waiting: the game's picture without HUD isn't of this screen, nothing is cleaned until it's gone";
		default: return "on";
		}
	}

	// And the log
	inline constexpr const char* CleanerUiByName(CleanerUiBy by) noexcept
	{
		switch (by)
		{
		case CleanerUiBy::Looking: return "looking";
		case CleanerUiBy::Hudless: return "used";
		case CleanerUiBy::HudlessHasHud: return "has_the_hud";
		case CleanerUiBy::HudlessLacks: return "lacks_a_part_of_the_scene";
		case CleanerUiBy::HudlessOther: return "another_frame";
		case CleanerUiBy::HudlessWrong: return "not_of_use";
		case CleanerUiBy::LookingMatched: return "looking_colors_adapted";
		case CleanerUiBy::HudlessMatched: return "used_colors_adapted";
		case CleanerUiBy::HudlessSame: return "as_the_frame";
		case CleanerUiBy::HudlessTurnedDown: return "nothing_cleaned";
		case CleanerUiBy::AlphaLooking: return "looking_at_the_alpha";
		case CleanerUiBy::Alpha: return "alpha_used";
		case CleanerUiBy::AlphaTurnedDown: return "alpha_not_of_use";
		case CleanerUiBy::HudlessHeld: return "another_screen";
		default: return "none";
		}
	}

	inline const char* ModeName(Mode mode) noexcept
	{
		switch (mode)
		{
		case Mode::Auto: return "Auto (3-Tier)";
		case Mode::Tier1NativeOnly: return "Tier 1 (Native HUDless)";
		case Mode::Tier2DiffComposite: return "Tier 2 (HUD-Diff Composite)";
		case Mode::Tier3Hybrid: return "Tier 3 (Hybrid: Tone-Match + Static)";
		case Mode::Tier4CleanerUi: return "Tier 4 (Cleaner UI, Experimental)";
		case Mode::Off: return "Off (Pure XeFG / Max FPS)";
		default: return "Auto (3-Tier)";
		}
	}

	inline const char* ActiveTierShortName(ActiveTier tier) noexcept
	{
		switch (tier)
		{
		case ActiveTier::Tier1Native: return "HUD T1: Native";
		case ActiveTier::Tier2DiffComposite: return "HUD T2: Diff-Comp";
		case ActiveTier::Tier3Hybrid: return "HUD T3: Hybrid";
		case ActiveTier::Tier4CleanerUi: return "HUD T4: Cleaner UI";
		default: return "UI interpolated";
		}
	}

	struct Inputs
	{
		Mode mode = Mode::Auto;
		bool hudlessUiEnabled = true;            // Master "HUDless UI" checkbox
		bool hasGameHudless = false;             // Game supplied a non-null DLSSG.HUDLess
		bool hudlessStructurallyValid = false;   // Passed size/format/MSAA/subrect/alias/known-broken checks
		bool hudlessFormatMismatch = false;      // Same size/subrect, but HUDLess format differs from Backbuffer (e.g. RGBA16F vs HDR10)
		bool hasSeparateUiPlane = false;         // Vulkan DLSSG.UI separate plane available & valid
		bool gpuComputeAvailable = true;         // GPU compute pass available
		bool toneMapMatchAvailable = false;      // Inline DX12 256-bin Tone-Map Matcher available (false on Vulkan)
		bool preferTier2ForNativeIssues = false; // True if XeFG native UI composition previously stalled/failed
		bool preferNativeForWmma = false;        // True on active D3D12->Vulkan WMMA bridge: Auto keeps hardware WMMA
		bool hudAlpha = false;                   // "HUD alpha blending" is on and can run: Auto takes Tier 2 for it instead of Tier 1
		bool cleanerUiUsable = false;            // True when W1d quads + Cleaner UI shaders/latch are ready
		const char* cleanerUiReason = "unavailable";
		bool tier4AutoEnabled = false;           // HudTier4Auto: allow Auto to escalate Tier 3 -> Tier 4
		bool cleanerUiFirst = false;             // And at once, not only when the probes have seen the interface being dragged
		bool cleanerUiByImage = false;           // Tier 4 can find the interface by the game's HUDLess itself on this route
		bool cleanerUiJudges = false;            // And it's for Tier 4 to say if that is of use: it's still looking, or learns how its colors differ
		bool cleanerUiFrozen = false;            // True while M1 measurement is active (freeze arbiter)
	};

	struct Decision
	{
		ActiveTier activeTier = ActiveTier::Interpolated;
		bool useXeFgNativeUi = false;         // Pass HUDless/UI to XeFG's own UI composition mode
		bool useHudlessAsSceneSource = false; // Feed clean (or tone-matched) HUDless as scene source while Diff-Composite runs
		bool runToneMapMatch = false;         // Tier 3 dynamic/HDR engine: inline 256-bin log-luminance median LUT (lazy allocated)
		bool runHudDiffGuard = false;         // Run lightweight 1/16-pixel Real-vs-Hudless diff counter
		bool runRawRecheck = false;           // Tier 3 tonemap-mismatch: periodic (~500ms) raw HUDless diff probe to detect recovery to Tier 1
		bool runHudDiffComposite = false;     // Run 3x3 HUD-diff composite onto generated output (Tier 2 or Tier 3 Hybrid)
		bool runStaticHudUpdate = false;      // Tier 3 static engine: temporal stability map update on real frames
		bool runStaticHudComposite = false;   // Tier 3 static engine: static HUD composite onto generated output
		bool substituteBackbufferForHudless = false; // Overlay active on Tier 1 Native: feed backbuffer copy as HUDless
		bool runCleanerUi = false;            // Tier 4 Cleaner UI active inside W1d compose
		bool cleanerUiByImage = false;        // And it gets both real frames' HUDLess, which XeFG doesn't
		bool runCleanerUiProbe = false;       // Auto Tier 3: run mask-only probe (2 consecutive pairs every 16) without changing output
		bool wantsCleanerUi = false;          // Tier 4 is this frame's as soon as it can run: its pipelines and the composition that it goes in are needed
		const char* reason = "interpolated";
	};

	enum class OverlayExitReason : uint8_t
	{
		None = 0,
		Confirmed = 1,
		Reset = 2,
		Timeout = 3,
	};

	// Log field for an exit that was not confirmed by healthy samples (nullptr: confirmed, no field).
	inline constexpr const char* OverlayExitReasonField(OverlayExitReason reason) noexcept
	{
		switch (reason)
		{
		case OverlayExitReason::Reset: return "reset";
		case OverlayExitReason::Timeout: return "timeout";
		default: return nullptr;
		}
	}

	struct OverlayExitInfo
	{
		bool valid = false;
		uint32_t frames = 0u;
		uint64_t durationMs = 0u;
		OverlayExitReason reason = OverlayExitReason::None;
	};

	// Validates whether the captured Backbuffer copy can safely replace HUDless in XeFG's
	// native UI slot during an active overlay (exact extent, format, and resource state match).
	inline bool CanSubstituteBackbufferForHudless(
		bool backbufferValid, uint32_t bbWidth, uint32_t bbHeight, uint32_t bbFormat,
		bool hudlessValid, uint32_t hlWidth, uint32_t hlHeight, uint32_t hlFormat,
		bool stateCompatible = true) noexcept
	{
		return backbufferValid && hudlessValid && stateCompatible &&
			bbWidth > 0u && bbHeight > 0u &&
			bbWidth == hlWidth && bbHeight == hlHeight &&
			bbFormat != 0u && bbFormat == hlFormat;
	}

	// The picture without the interface, or the interface's own. Each time that it comes or goes, two frames don't go together and XeFG starts again.
	// So once it has been missing, it's used when it has been there for 8 frames in a row, and a game that has it now and then is one that has none
	// (after Fidelity on Hustler, which has ray reconstruction's inputs so)
	class SteadyInput
	{
	public:
		bool Use(bool there) noexcept
		{
			frames_ = !there ? 0u : frames_ < kFrames ? frames_ + 1u : kFrames;
			return frames_ == kFrames;
		}

	private:
		static constexpr uint32_t kFrames = 8u;
		uint32_t frames_ = kFrames;
	};

	// Whether Cleaner UI goes by the game's picture without the interface or not at all. That holds only while the mod hands the picture over: one
	// that is turned off, of another size or the frame itself says nothing, and Cleaner UI finds the interface by itself as in a game that has none.
	// A game that leaves it out for a moment stays what it was, one that no longer gives it for two seconds or so has none
	class OnlyByPicture
	{
	public:
		// there: the game gives one, steadily. used: it's handed over. only: there would be no other way (Plugin::HudlessFromNvngx)
		bool Next(bool there, bool used, bool only) noexcept
		{
			if (there)
			{
				missing_ = 0u;
				is_ = used && only;
			}
			else if (missing_ < kGone && ++missing_ == kGone)
				is_ = false;
			return is_;
		}

	private:
		static constexpr uint32_t kGone = 120u; // pictures
		uint32_t missing_ = 0u;
		bool is_ = false;
	};

	class StateMachine
	{
	public:
		static constexpr float kBrokenDiffFraction = 0.38f;
		static constexpr float kFullScreenOverlayFraction = 0.60f;
		// 0.0005% (~18 px at 1440p, <=1 sampled pixel at 1/16 stride): distinguishes a truly empty/duplicate
		// HUDLess from a minimal 1 px crosshair (~30-100 px), with zero dead zone below kHealthyMinFraction.
		static constexpr float kEmptyDiffFraction = 0.000005f;
		static constexpr float kHealthyMinFraction = 0.000005f;
		// Stronger threshold (0.02%, ~737 px at 1440p) required to latch everHealthy_ so a few stray tonemap/sharpen
		// rounding pixels on a duplicate backbuffer can never permanently disable empty-HUDLess detection.
		static constexpr float kEverHealthyMinFraction = 0.0002f;
		static constexpr float kHealthyMaxFraction = 0.30f;
		static constexpr uint32_t kBrokenConfirmFrames = 6u;
		static constexpr uint32_t kHealthyOverlayConfirmFrames = 14u;
		static constexpr uint64_t kHealthyOverlayTimeoutMs = 30000ull;
		static constexpr uint32_t kOverlayExitConfirmFrames = 3u;
		static constexpr uint32_t kEverHealthyConfirmFrames = 4u;
		static constexpr uint32_t kEmptyConfirmFrames = 30u;
		static constexpr uint32_t kRecoveryConfirmFrames = 12u;
		static constexpr uint64_t kRawRecheckIntervalMs = 500ull;
		static constexpr uint64_t kTransitionGraceMs = 2000ull;

		// Adaptive Tier 1 diff-guard probe cadence (shared by DX12 and Vulkan):
		// every real frame during 8-frame warmup, 1/4 while recovering from fallback, 1/16 in steady state (>93% less GPU cost).
		static constexpr uint64_t kWarmupGuardFrames = 8u;
		static constexpr uint64_t kRecoveryGuardStride = 4u;
		static constexpr uint64_t kSteadyGuardStride = 16u;

		static constexpr float kStaticHudMinFraction = 0.0001f;
		static constexpr float kStaticHudMaxFraction = 0.45f;

		// Recoverable vs catastrophic Tone-Map Matcher residual bounds (e.g. Phantom Blade Zero HDR/RT 99.4% residual):
		// - Only promote 1D LUT -> 3D Bilateral Grid when residual is in (0.18, 0.70] (local vignette/tonemap band).
		// - Above 0.70, skip Bilateral Grid compile/VRAM/dispatches and fast-abort Tone-Map Matcher in 2 frames.
		static constexpr float kBilateralPromoteMinDiff = 0.18f;
		static constexpr float kCatastrophicToneMatchDiff = 0.70f;
		static constexpr uint32_t kCatastrophicConfirmFrames = 2u;
		// Per-frame safety gate: suppress diff-composite when the latest applicable readback exceeds 50% screen diff
		// so mismatched HUD-less buffers never paste the real frame over generated frames during confirmation.
		static constexpr float kUnsafeCompositeDiffFraction = 0.50f;
		// Sliding-window HudGuard session latch (adapted from MFGAdaUnlock-RenoDx 1.10.1):
		// once HUD-less is already marked broken (never preempting everHealthy_ pause/map overlay confirmation),
		// if >=12 of the last 16 diff samples exceed catastrophic 70% (e.g. Phantom Blade Zero 96.9%-99.4% HDR/RT
		// mismatch), latch HUD-less off for the session to stop T1<->T3 thrashing and skip all HUD-less copies,
		// Tone-Map Match, and diff-guard GPU passes.
		static constexpr uint32_t kHudGuardWindow = 16u;
		static constexpr uint32_t kHudGuardTripFrames = 12u;
		static constexpr float kHudGuardLimit = kCatastrophicToneMatchDiff;

		// Tier 4 (Cleaner UI) arbiter constants (spec §6.2-§6.3).
		static constexpr uint32_t kCleanerUiMissedLimit = 3u;
		static constexpr uint32_t kCleanerUiProbePeriodPairs = 16u;
		static constexpr float kCleanerUiDragPromoteThreshold = 0.002f; // 0.2%
		static constexpr uint32_t kCleanerUiDragPromoteStreak = 3u;
		static constexpr float kCleanerUiFalsePosThreshold = 0.35f;     // 35%
		static constexpr uint32_t kCleanerUiFalsePosStreak = 8u;
		static constexpr uint64_t kCleanerUiLockBaseMs = 30000ull;      // 30 s
		static constexpr uint64_t kCleanerUiLockMaxMs = 300000ull;      // 5 min
		static constexpr uint32_t kCleanerUiResetCooldownFrames = 4u;

		static constexpr bool ShouldPromoteBilateralToneMatch(float residualDiff) noexcept
		{
			return residualDiff > kBilateralPromoteMinDiff && residualDiff <= kCatastrophicToneMatchDiff;
		}

		void Reset() noexcept
		{
			brokenStreak_ = 0;
			emptyStreak_ = 0;
			healthyStreak_ = 0;
			healthyConfirmCount_ = 0;
			matchedBrokenStreak_ = 0;
			catastrophicMatchedStreak_ = 0;
			hudGuardHistory_ = 0;
			hudGuardMeasured_ = 0;
			hudGuardTripped_ = false;
			everHealthy_ = false;
			inOverlay_ = false;
			overlayStartValid_ = false;
			overlayStartMs_ = 0u;
			overlayFrames_ = 0u;
			lastFeedMs_ = 0u;
			pendingOverlayExit_ = {};
			transitionGraceValid_ = false;
			transitionGraceStartMs_ = 0u;
			rawRecheckLastValid_ = false;
			rawRecheckLastMs_ = 0u;
			recoveredPending_ = false;
			gpuMarkedBroken_ = false;
			gpuMarkedEmpty_ = false;
			toneMapMatchFailed_ = false;
			lastDiffFraction_ = 0.0f;
			lastStaticFraction_ = 0.0f;
			hasDiffSample_ = false;
			lastDiffFromToneMatch_ = false;
			hasStaticSample_ = false;
			ResetCleanerUiArbiter();
			ResetHudlessSourceTracking();
		}

		void ResetCleanerUiArbiter() noexcept
		{
			cleanerUiAutoActive_ = false;
			cleanerUiDemoted_ = false;
			cleanerUiMissedStreak_ = 0u;
			cleanerUiMissedFallback_ = false;
			cleanerUiMissedUntilMs_ = 0u;
			cleanerUiNextMissedMs_ = kCleanerUiLockBaseMs;
			cleanerUiPromoteStreak_ = 0u;
			cleanerUiFalsePosStreak_ = 0u;
			cleanerUiLockUntilMs_ = 0u;
			cleanerUiNextLockMs_ = kCleanerUiLockBaseMs;
			cleanerUiResetCooldown_ = 0u;
			cleanerUiPairCounter_ = 0u;
			cleanerUiProbePairActive_ = false;
			cleanerUiProbeReadbackPair_ = false;
			cleanerUiUpCount_ = 0u;
			cleanerUiDownCount_ = 0u;
			cleanerUiValidPairs_ = 0u;
			cleanerUiLastHudPct_ = 0.0f;
			cleanerUiLastDragPct_ = 0.0f;
			cleanerUiLastLayerPct_ = 0.0f;
		}

		// Advance per-real-pair Tier 4 arbiter state (reset cooldown + 2-pair-per-16 probe cadence).
		void NotifyCleanerUiRealPair(bool hadReset, uint64_t nowMs) noexcept
		{
			// Missed frames can be a loading screen: another try after a while, not off until the game closes. Where it never gets in,
			// the tries are further and further apart
			if (cleanerUiMissedFallback_)
			{
				if (cleanerUiMissedUntilMs_ == 0u)
				{
					cleanerUiMissedUntilMs_ = nowMs + cleanerUiNextMissedMs_;
					cleanerUiNextMissedMs_ = cleanerUiNextMissedMs_ * 2ull > kCleanerUiLockMaxMs ? kCleanerUiLockMaxMs : cleanerUiNextMissedMs_ * 2ull;
				}
				else if (nowMs >= cleanerUiMissedUntilMs_)
				{
					cleanerUiMissedFallback_ = false;
					cleanerUiMissedStreak_ = 0u;
					cleanerUiMissedUntilMs_ = 0u;
				}
			}
			if (hadReset)
			{
				cleanerUiResetCooldown_ = kCleanerUiResetCooldownFrames;
				cleanerUiProbePairActive_ = false;
				cleanerUiProbeReadbackPair_ = false;
				return;
			}
			if (cleanerUiResetCooldown_ > 0u)
			{
				--cleanerUiResetCooldown_;
				cleanerUiProbePairActive_ = false;
				cleanerUiProbeReadbackPair_ = false;
				return;
			}
			const bool locked = (nowMs < cleanerUiLockUntilMs_);
			if (locked || inOverlay_ || IsInTransitionGrace(nowMs))
			{
				cleanerUiProbePairActive_ = false;
				cleanerUiProbeReadbackPair_ = false;
				return;
			}
			const uint32_t phase = cleanerUiPairCounter_ % kCleanerUiProbePeriodPairs;
			++cleanerUiPairCounter_;
			cleanerUiProbePairActive_ = (phase == 0u || phase == 1u);
			cleanerUiProbeReadbackPair_ = (phase == 1u);
		}

		// Track consecutive frames where Tier 4 was selected but W1d did not commit.
		void NotifyCleanerUiCommit(bool committed) noexcept
		{
			if (committed)
			{
				cleanerUiMissedStreak_ = 0u;
				cleanerUiMissedFallback_ = false;
				cleanerUiNextMissedMs_ = kCleanerUiLockBaseMs;
			}
			else if (++cleanerUiMissedStreak_ >= kCleanerUiMissedLimit)
			{
				cleanerUiMissedFallback_ = true;
			}
		}

		// Feed GPU tile stats from D12HudTilesStats:
		// stats[0]=hudTiles, stats[1]=dragTiles, stats[2]=totalTiles, stats[3]=movingTiles, stats[4]=layerTiles.
		// Skipped samples (reset cooldown, overlay, transition grace, still screen, non-consecutive pair, M1 frozen)
		// neither increment nor reset any counter.
		// first: Inputs::cleanerUiFirst. There's no waiting for the first promotion then, only after a demotion.
		void FeedCleanerUiStats(uint32_t hudTiles, uint32_t dragTiles, uint32_t totalTiles,
		                        uint32_t movingTiles, uint32_t layerTiles,
		                        bool consecutivePair, bool usable, bool frozen, uint64_t nowMs, bool first = false) noexcept
		{
			if (!usable)
			{
				if (cleanerUiAutoActive_)
				{
					cleanerUiAutoActive_ = false;
					++cleanerUiDownCount_;
				}
				cleanerUiPromoteStreak_ = 0u;
				cleanerUiFalsePosStreak_ = 0u;
				return;
			}

			if (frozen || !consecutivePair || totalTiles == 0u || movingTiles == 0u ||
			    inOverlay_ || IsInTransitionGrace(nowMs) || cleanerUiResetCooldown_ > 0u)
			{
				return;
			}

			const float invTotal = 1.0f / static_cast<float>(totalTiles);
			const float hudFrac = static_cast<float>(hudTiles) * invTotal;
			const float dragFrac = static_cast<float>(dragTiles) * invTotal;
			const float layerFrac = static_cast<float>(layerTiles) * invTotal;
			cleanerUiLastHudPct_ = hudFrac * 100.0f;
			cleanerUiLastDragPct_ = dragFrac * 100.0f;
			cleanerUiLastLayerPct_ = layerFrac * 100.0f;
			++cleanerUiValidPairs_;
			if (first && !cleanerUiDemoted_)
				cleanerUiAutoActive_ = true;

			if (!cleanerUiAutoActive_)
			{
				if (nowMs < cleanerUiLockUntilMs_)
					return;
				if (dragFrac >= kCleanerUiDragPromoteThreshold)
				{
					if (++cleanerUiPromoteStreak_ >= kCleanerUiDragPromoteStreak)
					{
						cleanerUiAutoActive_ = true;
						cleanerUiDemoted_ = false;
						cleanerUiPromoteStreak_ = 0u;
						cleanerUiFalsePosStreak_ = 0u;
						++cleanerUiUpCount_;
					}
				}
				else
				{
					cleanerUiPromoteStreak_ = 0u;
				}
			}
			else
			{
				if (hudFrac > kCleanerUiFalsePosThreshold)
				{
					if (++cleanerUiFalsePosStreak_ >= kCleanerUiFalsePosStreak)
					{
						cleanerUiAutoActive_ = false;
						cleanerUiDemoted_ = true;
						cleanerUiFalsePosStreak_ = 0u;
						cleanerUiPromoteStreak_ = 0u;
						++cleanerUiDownCount_;
						cleanerUiLockUntilMs_ = nowMs + cleanerUiNextLockMs_;
						const uint64_t doubled = cleanerUiNextLockMs_ * 2ull;
						cleanerUiNextLockMs_ = (doubled > kCleanerUiLockMaxMs) ? kCleanerUiLockMaxMs : doubled;
					}
				}
				else
				{
					cleanerUiFalsePosStreak_ = 0u;
				}
			}
		}

		// Tracks the game's active HUDLess resource identity (pointer/handle, extent, format).
		// Tolerates up to 8 rotating swapchain/ring-buffer pointers of the same extent/format, and resets
		// the everHealthy_ latch whenever the game switches to a different HUDLess source (e.g. menu <-> gameplay).
		// Returns true when an active everHealthy_ latch was reset by a source change (for rate-limited logging).
		bool NotifyHudlessSource(uint64_t resourceId, uint32_t width, uint32_t height, uint32_t format) noexcept
		{
			if (resourceId == 0u)
				return false;

			bool resetEverHealthy = false;
			const bool shapeChanged = (recentHudlessCount_ > 0u) &&
				(width != lastHudlessW_ || height != lastHudlessH_ || format != lastHudlessFmt_);
			if (shapeChanged)
			{
				resetEverHealthy = everHealthy_;
				everHealthy_ = false;
				RecordOverlayExit(lastFeedMs_, OverlayExitReason::Reset);
				healthyConfirmCount_ = 0u;
				emptyStreak_ = 0u;
				recentHudlessCount_ = 0u;
				sameShapePointerResets_ = 0u;
				ignorePointerIdentityForShape_ = false;
			}
			else if (ignorePointerIdentityForShape_)
			{
				// Game uses >8 rotating buffers or per-frame transient HUDLess allocations of the same extent/format:
				// track by extent/format only to avoid repeated unlatching and log spam.
				return false;
			}

			for (uint32_t i = 0u; i < recentHudlessCount_; ++i)
			{
				if (recentHudlessIds_[i] == resourceId)
					return resetEverHealthy;
			}

			if (everHealthy_)
			{
				// Brand-new resource pointer outside the established ring -> game switched HUDLess source.
				resetEverHealthy = true;
				everHealthy_ = false;
				RecordOverlayExit(lastFeedMs_, OverlayExitReason::Reset);
				healthyConfirmCount_ = 0u;
				emptyStreak_ = 0u;
				recentHudlessCount_ = 0u;
				if (++sameShapePointerResets_ >= kMaxSameShapePointerResets)
					ignorePointerIdentityForShape_ = true;
			}
			else if (recentHudlessCount_ >= kMaxTrackedHudlessRing)
			{
				// Pre-latch rotating ring larger than kMaxTrackedHudlessRing of the same extent/format:
				// evict the oldest pointer without wiping healthyConfirmCount_ so everHealthy_ can still latch.
				for (uint32_t i = 1u; i < kMaxTrackedHudlessRing; ++i)
					recentHudlessIds_[i - 1u] = recentHudlessIds_[i];
				recentHudlessCount_ = kMaxTrackedHudlessRing - 1u;
			}

			recentHudlessIds_[recentHudlessCount_++] = resourceId;
			lastHudlessW_ = width;
			lastHudlessH_ = height;
			lastHudlessFmt_ = format;
			return resetEverHealthy;
		}

		// Arms a 2-second grace window after context creation, game_reset, or long_pause.
		// High-diff/empty loading or transition samples during this window are treated as skipVerdict
		// so transient loading screens cannot push HUD protection into Tier 3.
		void NotifyTransition(uint64_t nowMs) noexcept
		{
			transitionGraceValid_ = true;
			transitionGraceStartMs_ = nowMs;
			brokenStreak_ = 0;
			// An active overlay is kept through the grace window (v17r73 behaviour): a full-screen effect that
			// spans a game_reset/long_pause must not fall back to the raw HUDless while re-entry is suppressed.
		}

		// Ends an active overlay because its context/feature is going away (logging only; the state is discarded).
		void EndOverlay(uint64_t nowMs) noexcept
		{
			if (inOverlay_)
			{
				RecordOverlayExit(nowMs, OverlayExitReason::Reset);
				healthyStreak_ = 0;
			}
		}

		bool IsInTransitionGrace(uint64_t nowMs) const noexcept
		{
			if (!transitionGraceValid_)
				return false;
			return nowMs >= transitionGraceStartMs_ && (nowMs - transitionGraceStartMs_) < kTransitionGraceMs;
		}

		// Returns whether the analyze-only 1/16-pixel HUD diff guard should run on this real frame.
		bool ShouldRunDiffGuard(uint64_t guardFrame) const noexcept
		{
			if (guardFrame <= kWarmupGuardFrames)
				return true;
			const uint64_t stride = (gpuMarkedBroken_ || gpuMarkedEmpty_ || inOverlay_)
				? kRecoveryGuardStride
				: kSteadyGuardStride;
			return (guardFrame % stride) == 0u;
		}

		// Returns true once every ~kRawRecheckIntervalMs (500ms) while in Tier 3 tonemap-mismatch
		// so the backend can probe raw HUDless diff without disturbing Tier 3's tone-matched composite.
		bool ShouldRunRawRecheck(uint64_t nowMs) noexcept
		{
			if (!gpuMarkedBroken_ || hudGuardTripped_)
				return false;
			if (!rawRecheckLastValid_ || nowMs < rawRecheckLastMs_ || (nowMs - rawRecheckLastMs_) >= kRawRecheckIntervalMs)
			{
				rawRecheckLastValid_ = true;
				rawRecheckLastMs_ = nowMs;
				return true;
			}
			return false;
		}

		// Feeds the non-blocking GPU readback of |Real - Hudless| > tolerance (1/16 sampled fraction in [0, 1]).
		// Pass fromToneMatched = true when the sample came from Tier 3's tone-matched HUDless output.
		// Pass skipVerdict = true on camera-cut / reset / invalid-history transition frames to record telemetry
		// without advancing escalation or recovery streaks.
		void FeedHudDiffFraction(float fraction, bool fromToneMatched = false, bool skipVerdict = false, uint64_t nowMs = 0u) noexcept
		{
			if (!(fraction >= 0.0f && fraction <= 1.0f))
				return;

			if (nowMs != 0u)
				lastFeedMs_ = nowMs;
			lastDiffFraction_ = fraction;
			hasDiffSample_ = true;
			lastDiffFromToneMatch_ = fromToneMatched;
			if (skipVerdict)
				return;

			if (transitionGraceValid_)
			{
				if (nowMs >= transitionGraceStartMs_ && (nowMs - transitionGraceStartMs_) < kTransitionGraceMs)
				{
					if (fraction > kBrokenDiffFraction || fraction < kEmptyDiffFraction)
						return;
				}
				else
				{
					transitionGraceValid_ = false;
				}
			}

			// Sliding-window HudGuard (12 of last 16 samples > 70%, gated on !everHealthy_ && gpuMarkedBroken_ so
			// long full-screen maps/menus in healthy gameplay still self-recover when closed, while persistently
			// broken games like Phantom Blade Zero latch off for the session).
			if (!hudGuardTripped_)
			{
				hudGuardHistory_ = ((hudGuardHistory_ << 1u) | (fraction > kHudGuardLimit ? 1u : 0u)) &
					((1u << kHudGuardWindow) - 1u);
				if (hudGuardMeasured_ < kHudGuardWindow)
					++hudGuardMeasured_;
				if (!everHealthy_ && gpuMarkedBroken_ && hudGuardMeasured_ >= kHudGuardWindow)
				{
					uint32_t over = 0u;
					for (uint32_t i = 0u; i < kHudGuardWindow; ++i)
						over += (hudGuardHistory_ >> i) & 1u;
					if (over >= kHudGuardTripFrames)
					{
						hudGuardTripped_ = true;
						toneMapMatchFailed_ = true;
					}
				}
			}

			if (fromToneMatched)
			{
				if (fraction > kCatastrophicToneMatchDiff)
				{
					++matchedBrokenStreak_;
					if (++catastrophicMatchedStreak_ >= kCatastrophicConfirmFrames ||
						matchedBrokenStreak_ >= kBrokenConfirmFrames)
					{
						toneMapMatchFailed_ = true;
					}
				}
				else if (fraction > kBrokenDiffFraction)
				{
					catastrophicMatchedStreak_ = 0;
					if (++matchedBrokenStreak_ >= kBrokenConfirmFrames)
						toneMapMatchFailed_ = true;
				}
				else if (fraction >= kHealthyMinFraction && fraction <= kHealthyMaxFraction)
				{
					matchedBrokenStreak_ = 0;
					catastrophicMatchedStreak_ = 0;
				}
				return;
			}

			if (fraction > kBrokenDiffFraction)
			{
				healthyStreak_ = 0;
				emptyStreak_ = 0;
				if (everHealthy_)
				{
					// Once HUDLess is proven healthy in this session, treat high-diff spikes (menus/maps)
					// as an overlay without recreating the XeFG context; only escalate to broken if the
					// high diff persists continuously for >= kHealthyOverlayTimeoutMs (e.g. mid-session HDR toggle).
					if (!gpuMarkedBroken_)
					{
						if (!overlayStartValid_)
						{
							overlayStartValid_ = true;
							overlayStartMs_ = nowMs;
							overlayFrames_ = 1u;
							inOverlay_ = true;
						}
						else if (nowMs >= overlayStartMs_ && (nowMs - overlayStartMs_) >= kHealthyOverlayTimeoutMs)
						{
							RecordOverlayExit(nowMs, OverlayExitReason::Timeout);
							gpuMarkedBroken_ = true;
							gpuMarkedEmpty_ = false;
						}
						else
						{
							inOverlay_ = true;
							++overlayFrames_;
						}
					}
				}
				else if (++brokenStreak_ >= kBrokenConfirmFrames)
				{
					gpuMarkedBroken_ = true;
					gpuMarkedEmpty_ = false;
				}
			}
			else if (fraction < kEmptyDiffFraction)
			{
				healthyStreak_ = 0;
				brokenStreak_ = 0;
				RecordOverlayExit(nowMs, OverlayExitReason::Reset);
				// Once HUDLess is proven non-empty/healthy, hidden-HUD cutscenes or photo mode (diff == 0)
				// must not demote it as a duplicate backbuffer.
				if (!everHealthy_ && ++emptyStreak_ >= kEmptyConfirmFrames)
				{
					gpuMarkedEmpty_ = true;
				}
			}
			else if (fraction >= kHealthyMinFraction && fraction <= kHealthyMaxFraction)
			{
				brokenStreak_ = 0;
				emptyStreak_ = 0;
				if (inOverlay_)
				{
					++overlayFrames_;
					// Hysteresis reuses healthyStreak_: overlay ends only after consecutive healthy diff samples.
					if (++healthyStreak_ >= kOverlayExitConfirmFrames)
					{
						RecordOverlayExit(nowMs, OverlayExitReason::Confirmed);
						healthyStreak_ = 0;
					}
				}
				else
				{
					overlayStartValid_ = false;
					overlayStartMs_ = 0u;
				}
				if (!everHealthy_)
				{
					if (fraction >= kEverHealthyMinFraction)
					{
						if (++healthyConfirmCount_ >= kEverHealthyConfirmFrames)
							everHealthy_ = true;
					}
					else
					{
						healthyConfirmCount_ = 0;
					}
				}
				if (!inOverlay_ && !hudGuardTripped_ && (gpuMarkedBroken_ || gpuMarkedEmpty_) && ++healthyStreak_ >= kRecoveryConfirmFrames)
				{
					gpuMarkedBroken_ = false;
					gpuMarkedEmpty_ = false;
					toneMapMatchFailed_ = false;
					matchedBrokenStreak_ = 0;
					catastrophicMatchedStreak_ = 0;
					healthyStreak_ = 0;
					rawRecheckLastValid_ = false;
					rawRecheckLastMs_ = 0u;
					recoveredPending_ = true;
				}
			}
			else
			{
				// Deadband (kHealthyMaxFraction..kBrokenDiffFraction]: reset healthyStreak_ without dropping an active overlay.
				healthyStreak_ = 0;
				if (inOverlay_)
				{
					++overlayFrames_;
				}
				else
				{
					overlayStartValid_ = false;
					overlayStartMs_ = 0u;
				}
			}
		}

		void FeedStaticHudFraction(float fraction) noexcept
		{
			if (!(fraction >= 0.0f && fraction <= 1.0f))
				return;

			lastStaticFraction_ = fraction;
			hasStaticSample_ = true;
		}

		Decision Evaluate(const Inputs& in) const noexcept
		{
			Decision d{};

			// Pure XeFG fast-path: zero HudTierPass compute passes, barriers, or readbacks (matches Nov 18 baseline speed).
			if (in.mode == Mode::Off)
			{
				if (in.hudlessUiEnabled && in.hasGameHudless && in.hudlessStructurallyValid)
				{
					d.activeTier = ActiveTier::Tier1Native;
					d.useXeFgNativeUi = true;
					d.reason = "off-pure-xefg-hudless";
				}
				else
				{
					d.activeTier = ActiveTier::Interpolated;
					d.reason = "off-pure-xefg";
				}
				return d;
			}

			const bool staticCoverageUsable = !hasStaticSample_ ||
				(lastStaticFraction_ >= kStaticHudMinFraction && lastStaticFraction_ <= kStaticHudMaxFraction);

			const bool canToneMatch = in.hasGameHudless &&
				(in.hudlessStructurallyValid || in.hudlessFormatMismatch) &&
				in.gpuComputeAvailable && in.toneMapMatchAvailable && !toneMapMatchFailed_ && !hudGuardTripped_;

			// Suppress diff-composite immediately when the latest applicable readback shows >50% screen diff
			// (prevents pasting the real frame over generated frames during the 1-2 frame abort window).
			const bool toneMatchedDiffUnsafe = hasDiffSample_ && lastDiffFromToneMatch_ &&
				lastDiffFraction_ > kUnsafeCompositeDiffFraction;
			const bool rawDiffUnsafe = hasDiffSample_ && !lastDiffFromToneMatch_ &&
				lastDiffFraction_ > kUnsafeCompositeDiffFraction;

			// Explicit Tier 4 (Cleaner UI, Experimental) override (spec §6.2):
			// When usable, runs Tier 4 even if HUDless is present; otherwise falls back to exact Tier 3 branch with reason.
			if (in.mode == Mode::Tier4CleanerUi)
			{
				d.wantsCleanerUi = !cleanerUiMissedFallback_;
				if (in.cleanerUiUsable && !cleanerUiMissedFallback_)
				{
					d.activeTier = ActiveTier::Tier4CleanerUi;
					d.runCleanerUi = true;
					d.cleanerUiByImage = in.cleanerUiByImage && in.hudlessUiEnabled && in.hasGameHudless && in.hudlessStructurallyValid;
					d.runStaticHudUpdate = false;
					d.runStaticHudComposite = false;
					d.reason = "forced-tier4-cleaner-ui";
					return d;
				}
				const char* fallbackReason = cleanerUiMissedFallback_
					? "cleaner_ui_missed"
					: ((in.cleanerUiReason && in.cleanerUiReason[0] != '\0') ? in.cleanerUiReason : "cleaner_ui_unavailable");
				if (!in.gpuComputeAvailable)
				{
					d.activeTier = ActiveTier::Interpolated;
					d.reason = fallbackReason;
					return d;
				}
				d.activeTier = ActiveTier::Tier3Hybrid;
				d.runStaticHudUpdate = true;
				d.runStaticHudComposite = staticCoverageUsable;
				if (in.hudlessUiEnabled && canToneMatch)
				{
					d.useHudlessAsSceneSource = true;
					d.runToneMapMatch = true;
					d.runHudDiffGuard = true;
					d.runHudDiffComposite = !toneMatchedDiffUnsafe;
				}
				d.reason = fallbackReason;
				return d;
			}

			// Explicit Tier 3 Hybrid override: combines Tone-Map Matcher (when a compatible HUDLess exists)
			// for dynamic/HDR UI with Static HUD Mask for fixed UI (crosshairs, static HUD bars/text).
			if (in.mode == Mode::Tier3Hybrid)
			{
				if (!in.gpuComputeAvailable)
				{
					d.activeTier = ActiveTier::Interpolated;
					d.reason = "tier3-unavailable-no-compute";
					return d;
				}
				d.activeTier = ActiveTier::Tier3Hybrid;
				d.runStaticHudUpdate = true;
				d.runStaticHudComposite = staticCoverageUsable;
				if (in.hudlessUiEnabled && canToneMatch)
				{
					d.useHudlessAsSceneSource = true;
					d.runToneMapMatch = true;
					d.runHudDiffGuard = true;
					d.runHudDiffComposite = !toneMatchedDiffUnsafe;
					d.reason = "forced-tier3-hybrid-tonemap+static";
				}
				else
				{
					d.reason = hudGuardTripped_
						? "hud-guard-latched -> static-mask"
						: (toneMapMatchFailed_
							? "forced-tier3-tonemap-failed -> static-mask"
							: "forced-tier3-static-mask");
				}
				return d;
			}

			if (!in.hudlessUiEnabled)
			{
				d.activeTier = ActiveTier::Interpolated;
				d.reason = "hudless-ui-disabled";
				return d;
			}

			// How many pixels differ says nothing of a HUDLess whose colors something changes afterwards, as ReShade's effects or RenoDX do: nearly all
			// of them. Tier 4 finds that out and has the colors learnt, so up to its verdict the guard below neither runs nor counts
			if (in.mode == Mode::Auto && in.tier4AutoEnabled && in.cleanerUiJudges && in.cleanerUiByImage && in.cleanerUiUsable && in.hasGameHudless &&
				in.hudlessStructurallyValid && !in.hudAlpha && !in.preferNativeForWmma && !cleanerUiMissedFallback_)
			{
				d.wantsCleanerUi = true;
				d.activeTier = ActiveTier::Tier4CleanerUi;
				d.runCleanerUi = d.cleanerUiByImage = true;
				d.reason = "auto-tier4-judges-hudless";
				return d;
			}

			const bool hudlessUsable = in.hasGameHudless && in.hudlessStructurallyValid &&
				!gpuMarkedBroken_ && !gpuMarkedEmpty_ && !hudGuardTripped_;

			if (hudlessUsable)
			{
				const bool forAlpha = in.hudAlpha && !in.preferNativeForWmma;
				if (in.mode == Mode::Tier2DiffComposite ||
					(in.mode == Mode::Auto && (in.preferTier2ForNativeIssues || forAlpha) && in.gpuComputeAvailable))
				{
					if (in.gpuComputeAvailable)
					{
						// Suppress raw HUDLess on unsafe diff (>50%, including during the 2 s transition grace
						// window) or active overlay so XeFG interpolates backbuffer instead of bleeding a stale
						// 3D HUDLess scene through opaque menus. Note: diffs in 0.38..0.50 during the 2 s grace
						// window remain unsuppressed (overlay cannot latch yet and rawDiffUnsafe requires >0.50).
						const bool suppressHudless = rawDiffUnsafe || inOverlay_;
						d.activeTier = ActiveTier::Tier2DiffComposite;
						d.substituteBackbufferForHudless = suppressHudless;
						d.useHudlessAsSceneSource = !suppressHudless;
						d.runHudDiffGuard = true;
						d.runHudDiffComposite = !suppressHudless;
						d.reason = (in.mode == Mode::Tier2DiffComposite) ? "tier2-diff-composite"
							: in.preferTier2ForNativeIssues ? "tier1-issue -> tier2-diff-composite" : "hud-alpha -> tier2-diff-composite";
						return d;
					}
				}

				// What the shown picture has and the HUDLess doesn't is interface. XeFG puts the newer frame's over its own, with the scene that
				// shows through it. Cleaner UI takes the two apart, and moves an interface that sways. Under an overlay it leaves the pair to
				// XeFG by itself, since most of what moves differs there
				if (in.mode == Mode::Auto && in.tier4AutoEnabled && in.cleanerUiByImage && !in.preferNativeForWmma)
				{
					d.wantsCleanerUi = !cleanerUiMissedFallback_;
					if (d.wantsCleanerUi && in.cleanerUiUsable)
					{
						d.activeTier = ActiveTier::Tier4CleanerUi;
						d.runCleanerUi = d.cleanerUiByImage = true;
						d.runHudDiffGuard = in.gpuComputeAvailable;
						d.reason = "auto-tier4-by-hudless";
						return d;
					}
				}

				d.activeTier = ActiveTier::Tier1Native;
				d.useXeFgNativeUi = true;
				d.runHudDiffGuard = in.gpuComputeAvailable;
				d.substituteBackbufferForHudless = inOverlay_;
				d.reason = "tier1-native-hudless";
				return d;
			}

			if (in.hasSeparateUiPlane)
			{
				d.activeTier = ActiveTier::Tier1Native;
				d.useXeFgNativeUi = true;
				d.reason = "tier1-separate-ui-plane";
				return d;
			}

			if (in.mode == Mode::Tier1NativeOnly)
			{
				d.activeTier = ActiveTier::Interpolated;
				// Keep the analyze-only diff guard running so transient broken/empty states (e.g. pause menus)
				// can self-recover back to native Tier 1 once healthy gameplay frames return; once HudGuard
				// latches for the session, stop diff-guard dispatches and HUD-less copies completely.
				d.runHudDiffGuard = !hudGuardTripped_ && in.gpuComputeAvailable && in.hasGameHudless && in.hudlessStructurallyValid;
				if (hudGuardTripped_)
					d.reason = "hud-guard-latched -> interpolated";
				else if (gpuMarkedBroken_)
					d.reason = "tier1-only-hudless-broken";
				else if (gpuMarkedEmpty_)
					d.reason = "tier1-only-hudless-empty";
				else
					d.reason = "tier1-only-no-hudless";
				return d;
			}

			// On the D3D12->Vulkan WMMA bridge, Auto mode avoids escalating to post-HUD compute composite (Tier 2/3),
			// which would silently disable hardware WMMA and fall back to slow DXIL. Explicit Tier 2/3 modes still work.
			// Keep the analyze-only diff guard active (never triggers composite / never disables WMMA) so transient
			// broken/empty states (e.g. early pause menu) can recover back to Tier 1 native HUDLess.
			if (in.mode == Mode::Auto && in.preferNativeForWmma)
			{
				d.activeTier = ActiveTier::Interpolated;
				d.runHudDiffGuard = !hudGuardTripped_ && in.gpuComputeAvailable && in.hasGameHudless && in.hudlessStructurallyValid;
				d.reason = hudGuardTripped_ ? "hud-guard-latched -> interpolated" : "wmma-auto-keep-hw-route";
				return d;
			}

			// Tier 3 Hybrid fallback (Auto / Tier 2 when native HUDLess is missing, empty, or color/format-mismatched):
			// - When a color/format-mismatched HUDLess is present and Tone-Map Matcher is available, run BOTH:
			//   Tone-Map Matcher (protects dynamic, animated, semi-transparent, HDR-mismatched UI) +
			//   Static HUD Mask (protects fixed crosshairs, static HUD bars/text).
			// - Otherwise (no HUDLess, duplicate/empty HUDLess, Vulkan, or Tone-Map Matcher failed), run Static HUD Mask alone.
			if (in.gpuComputeAvailable)
			{
				d.activeTier = ActiveTier::Tier3Hybrid;
				d.runStaticHudUpdate = true;
				d.runStaticHudComposite = staticCoverageUsable;

				const bool toneMatchEligible = canToneMatch && (gpuMarkedBroken_ || in.hudlessFormatMismatch);
				if (toneMatchEligible)
				{
					d.useHudlessAsSceneSource = true;
					d.runToneMapMatch = true;
					d.runHudDiffGuard = true;
					d.runRawRecheck = gpuMarkedBroken_ && !in.hudlessFormatMismatch && in.hudlessStructurallyValid;
					d.runHudDiffComposite = !toneMatchedDiffUnsafe;
					d.reason = in.hudlessFormatMismatch
						? "hudless-format-mismatch -> tier3-hybrid"
						: "hudless-tonemap-mismatch -> tier3-hybrid";
					return d;
				}

				// Auto Tier 3 -> Tier 4 (Cleaner UI) escalation when HudTier4Auto is enabled (spec §6.2-§6.3).
				// When tier4AutoEnabled is false, Auto behavior is bit-identical to pre-Tier-4.
				d.wantsCleanerUi = in.mode == Mode::Auto && in.tier4AutoEnabled && !cleanerUiMissedFallback_;
				if (d.wantsCleanerUi && in.cleanerUiUsable)
				{
					if (cleanerUiAutoActive_ || (in.cleanerUiFirst && !cleanerUiDemoted_))
					{
						d.activeTier = ActiveTier::Tier4CleanerUi;
						d.runCleanerUi = true;
						d.runStaticHudUpdate = false;
						d.runStaticHudComposite = false;
						d.runHudDiffGuard = !hudGuardTripped_ && in.hasGameHudless && in.hudlessStructurallyValid;
						d.reason = "auto-tier4-cleaner-ui";
						return d;
					}
					if (!in.cleanerUiFrozen && cleanerUiProbePairActive_)
						d.runCleanerUiProbe = true;
				}

				// Once HudGuard latches for the session, drop diff-guard dispatches & HUD-less copies completely.
				d.runHudDiffGuard = !hudGuardTripped_ && in.hasGameHudless && in.hudlessStructurallyValid;
				if (hudGuardTripped_)
					d.reason = "hud-guard-latched -> static-mask";
				else if (toneMapMatchFailed_)
					d.reason = "tier3-tonemap-failed -> static-mask";
				else if (gpuMarkedBroken_)
					d.reason = "hudless-pixel-diff-broken -> tier3-static-mask";
				else if (gpuMarkedEmpty_)
					d.reason = "hudless-duplicate-backbuffer -> tier3-static-mask";
				else if (in.hasGameHudless)
					d.reason = "hudless-invalid -> tier3-static-mask";
				else
					d.reason = "no-hudless -> tier3-static-mask";
				return d;
			}

			d.activeTier = ActiveTier::Interpolated;
			d.reason = "no-hudless-no-compute";
			return d;
		}

		bool EverHealthy() const noexcept { return everHealthy_; }
		bool IsInOverlay() const noexcept { return inOverlay_; }
		uint32_t OverlayFrames() const noexcept { return overlayFrames_; }
		uint64_t OverlayStartMs() const noexcept { return overlayStartMs_; }
		bool ConsumeOverlayExit(OverlayExitInfo& out) noexcept
		{
			if (!pendingOverlayExit_.valid)
				return false;
			out = pendingOverlayExit_;
			pendingOverlayExit_ = {};
			return true;
		}
		bool ConsumeRecovered() noexcept
		{
			const bool was = recoveredPending_;
			recoveredPending_ = false;
			return was;
		}
		bool IsGpuMarkedBroken() const noexcept { return gpuMarkedBroken_; }
		bool IsGpuMarkedEmpty() const noexcept { return gpuMarkedEmpty_; }
		bool IsToneMapMatchFailed() const noexcept { return toneMapMatchFailed_; }
		bool IsHudGuardTripped() const noexcept { return hudGuardTripped_; }
		float LastDiffFraction() const noexcept { return lastDiffFraction_; }
		float LastStaticFraction() const noexcept { return lastStaticFraction_; }
		bool IsCleanerUiAutoActive() const noexcept { return cleanerUiAutoActive_; }
		bool IsCleanerUiMissedFallback() const noexcept { return cleanerUiMissedFallback_; }
		bool IsCleanerUiProbeReadbackPair() const noexcept { return cleanerUiProbeReadbackPair_; }
		uint32_t CleanerUiUpCount() const noexcept { return cleanerUiUpCount_; }
		uint32_t CleanerUiDownCount() const noexcept { return cleanerUiDownCount_; }
		uint32_t CleanerUiValidPairs() const noexcept { return cleanerUiValidPairs_; }
		float CleanerUiLastHudPct() const noexcept { return cleanerUiLastHudPct_; }
		float CleanerUiLastDragPct() const noexcept { return cleanerUiLastDragPct_; }
		float CleanerUiLastLayerPct() const noexcept { return cleanerUiLastLayerPct_; }
		uint64_t CleanerUiLockUntilMs() const noexcept { return cleanerUiLockUntilMs_; }

	private:
		uint32_t brokenStreak_ = 0;
		uint32_t emptyStreak_ = 0;
		uint32_t healthyStreak_ = 0;
		uint32_t healthyConfirmCount_ = 0;
		uint32_t matchedBrokenStreak_ = 0;
		uint32_t catastrophicMatchedStreak_ = 0;
		uint32_t hudGuardHistory_ = 0;
		uint32_t hudGuardMeasured_ = 0;
		bool hudGuardTripped_ = false;
		bool everHealthy_ = false;
		bool inOverlay_ = false;
		bool overlayStartValid_ = false;
		uint64_t overlayStartMs_ = 0u;
		uint32_t overlayFrames_ = 0u;
		uint64_t lastFeedMs_ = 0u;
		OverlayExitInfo pendingOverlayExit_{};
		bool transitionGraceValid_ = false;
		uint64_t transitionGraceStartMs_ = 0u;
		bool rawRecheckLastValid_ = false;
		uint64_t rawRecheckLastMs_ = 0u;
		bool recoveredPending_ = false;
		bool gpuMarkedBroken_ = false;
		bool gpuMarkedEmpty_ = false;
		bool toneMapMatchFailed_ = false;
		float lastDiffFraction_ = 0.0f;
		float lastStaticFraction_ = 0.0f;
		bool hasDiffSample_ = false;
		bool lastDiffFromToneMatch_ = false;
		bool hasStaticSample_ = false;

		// Tier 4 Cleaner UI arbiter state
		bool cleanerUiAutoActive_ = false;
		bool cleanerUiDemoted_ = false; // it took too much of the picture for interface, and hasn't been promoted since
		uint32_t cleanerUiMissedStreak_ = 0u;
		bool cleanerUiMissedFallback_ = false;
		uint64_t cleanerUiMissedUntilMs_ = 0u;
		uint64_t cleanerUiNextMissedMs_ = kCleanerUiLockBaseMs;
		uint32_t cleanerUiPromoteStreak_ = 0u;
		uint32_t cleanerUiFalsePosStreak_ = 0u;
		uint64_t cleanerUiLockUntilMs_ = 0u;
		uint64_t cleanerUiNextLockMs_ = kCleanerUiLockBaseMs;
		uint32_t cleanerUiResetCooldown_ = 0u;
		uint32_t cleanerUiPairCounter_ = 0u;
		bool cleanerUiProbePairActive_ = false;
		bool cleanerUiProbeReadbackPair_ = false;
		uint32_t cleanerUiUpCount_ = 0u;
		uint32_t cleanerUiDownCount_ = 0u;
		uint32_t cleanerUiValidPairs_ = 0u;
		float cleanerUiLastHudPct_ = 0.0f;
		float cleanerUiLastDragPct_ = 0.0f;
		float cleanerUiLastLayerPct_ = 0.0f;

		static constexpr uint32_t kMaxTrackedHudlessRing = 8u;
		static constexpr uint32_t kMaxSameShapePointerResets = 3u;
		uint64_t recentHudlessIds_[kMaxTrackedHudlessRing]{};
		uint32_t recentHudlessCount_ = 0u;
		uint32_t sameShapePointerResets_ = 0u;
		bool ignorePointerIdentityForShape_ = false;
		uint32_t lastHudlessW_ = 0u;
		uint32_t lastHudlessH_ = 0u;
		uint32_t lastHudlessFmt_ = 0u;

		void RecordOverlayExit(uint64_t nowMs, OverlayExitReason reason) noexcept
		{
			if (!inOverlay_)
				return;
			pendingOverlayExit_.valid = true;
			pendingOverlayExit_.frames = overlayFrames_;
			pendingOverlayExit_.durationMs = (overlayStartValid_ && nowMs >= overlayStartMs_)
				? (nowMs - overlayStartMs_)
				: 0u;
			pendingOverlayExit_.reason = reason;
			inOverlay_ = false;
			overlayStartValid_ = false;
			overlayStartMs_ = 0u;
			overlayFrames_ = 0u;
		}

		void ResetHudlessSourceTracking() noexcept
		{
			for (uint32_t i = 0u; i < kMaxTrackedHudlessRing; ++i)
				recentHudlessIds_[i] = 0u;
			recentHudlessCount_ = 0u;
			sameShapePointerResets_ = 0u;
			ignorePointerIdentityForShape_ = false;
			lastHudlessW_ = 0u;
			lastHudlessH_ = 0u;
			lastHudlessFmt_ = 0u;
		}
	};

	// Root-constant flag bit shared with HudTierPass.cpp HLSL (v17r58e): enables FP16 scRGB relative threshold scaling.
	// Strictly 0 on SDR and HDR10 (R10G10B10A2), keeping those formats bit-identical.
	inline constexpr uint32_t kHudFlagFp16ScRgb = 4u;
	// Root-constant flag bit (v17r108): renders continuous HUD alpha coverage as grayscale (0..1) in Tier 2 alpha mode.
	inline constexpr uint32_t kHudFlagDebugAlphaGray = 8u;

	// CPU reference matching HudTierPass.cpp HLSL YCoCg perceptual diff and static match rules.
	inline float SanitizeChannel(float v) noexcept
	{
		return (v == v && v > 0.0f && v < 1e30f) ? v : 0.0f;
	}

	inline float Fp16PeakScale(float rA, float gA, float bA, float rB, float gB, float bB) noexcept
	{
		const float pA = (rA > gA ? (rA > bA ? rA : bA) : (gA > bA ? gA : bA));
		const float pB = (rB > gB ? (rB > bB ? rB : bB) : (gB > bB ? gB : bB));
		const float peak = (pA > pB) ? pA : pB;
		return (peak > 1.0f) ? peak : 1.0f;
	}

	inline bool IsYCoCgHudDiff(float rA, float gA, float bA, float rB, float gB, float bB,
	                           float tolerance, bool fp16ScRgb = false) noexcept
	{
		const float srA = SanitizeChannel(rA), sgA = SanitizeChannel(gA), sbA = SanitizeChannel(bA);
		const float srB = SanitizeChannel(rB), sgB = SanitizeChannel(gB), sbB = SanitizeChannel(bB);
		const float coA = 0.5f * (srA - sbA), tA = sbA + coA, cgA = 0.5f * (sgA - tA), yA = tA + cgA;
		const float coB = 0.5f * (srB - sbB), tB = sbB + coB, cgB = 0.5f * (sgB - tB), yB = tB + cgB;
		const float dY = (yA > yB) ? (yA - yB) : (yB - yA);
		const float dCo = (coA > coB) ? (coA - coB) : (coB - coA);
		const float dCg = (cgA > cgB) ? (cgA - cgB) : (cgB - cgA);
		const float dChroma = (dCo > dCg) ? dCo : dCg;
		// Chroma weight 0.55 preserves single-channel R/B sensitivity (~1.10*tol, matching prior 1.15*tol RGB gate).
		// Multiply-only FP16 scRGB relative scale avoids division and keeps SDR/HDR10 bit-identical.
		float tolY = tolerance * 0.65f;
		float tolC = tolerance * 0.55f;
		if (fp16ScRgb)
		{
			const float scale = Fp16PeakScale(srA, sgA, sbA, srB, sgB, sbB);
			tolY *= scale;
			tolC *= scale;
		}
		return (dY > tolY) || (dChroma > tolC);
	}

	inline bool IsYCoCgStaticMatch(float rA, float gA, float bA, float rB, float gB, float bB,
	                               float tolerance, bool fp16ScRgb = false) noexcept
	{
		const float srA = SanitizeChannel(rA), sgA = SanitizeChannel(gA), sbA = SanitizeChannel(bA);
		const float srB = SanitizeChannel(rB), sgB = SanitizeChannel(gB), sbB = SanitizeChannel(bB);
		const float coA = 0.5f * (srA - sbA), tA = sbA + coA, cgA = 0.5f * (sgA - tA), yA = tA + cgA;
		const float coB = 0.5f * (srB - sbB), tB = sbB + coB, cgB = 0.5f * (sgB - tB), yB = tB + cgB;
		const float dY = (yA > yB) ? (yA - yB) : (yB - yA);
		const float dCo = (coA > coB) ? (coA - coB) : (coB - coA);
		const float dCg = (cgA > cgB) ? (cgA - cgB) : (cgB - cgA);
		const float dChroma = (dCo > dCg) ? dCo : dCg;
		// Keep single-channel R/B static-match threshold tight (~1.10*tol) instead of 2.0*tol.
		float tolY = tolerance;
		float tolC = tolerance * 0.55f;
		if (fp16ScRgb)
		{
			const float scale = Fp16PeakScale(srA, sgA, sbA, srB, sgB, sbB);
			tolY *= scale;
			tolC *= scale;
		}
		return (dY <= tolY) && (dChroma <= tolC);
	}

	// Tier 2 with a translucent interface, as HudTierPass.cpp's kHudAlphaHlsl has it: a pixel of the picture is what the interface adds plus some part
	// of the scene behind it. That part is how much of the scene's change between the two real frames shows in the picture.
	inline float HudSaturate(float v) noexcept { return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v); }

	inline float HudSmoothstep(float edge0, float edge1, float x) noexcept
	{
		if (edge1 <= edge0)
			return x >= edge1 ? 1.0f : 0.0f;
		const float t = HudSaturate((x - edge0) / (edge1 - edge0));
		return t * t * (3.0f - 2.0f * t);
	}

	inline float HudCode(float v, bool scRgb) noexcept // scRGB goes by its square root
	{
		if (!(v - v == 0.0f)) // neither a number nor finite
			return 0.0f;
		return scRgb ? (v < 0.0f ? -std::sqrt(-v) : std::sqrt(v)) : HudSaturate(v);
	}
	inline float HudDecode(float v, bool scRgb) noexcept { return scRgb ? v * (v < 0.0f ? -v : v) : (v > 0.0f ? v : 0.0f); }

	struct HudAlphaTexel // of the later real frame and of the one before, with and without the interface
	{
		float real[3], hudless[3], realBefore[3], hudlessBefore[3];
	};

	struct HudAlphaSums
	{
		float scene = 0.0f, both = 0.0f, picture = 0.0f; // the scene's change squared, that times the picture's, the picture's squared
		float sure = 0.0f;                               // that there's interface at all
	};

	inline HudAlphaSums SumHudAlpha(const HudAlphaTexel& t, bool scRgb = false) noexcept
	{
		HudAlphaSums s{};
		float most = 0.0f;
		for (int i = 0; i < 3; ++i)
		{
			const float apart = HudCode(t.real[i], scRgb) - HudCode(t.hudless[i], scRgb);
			most = apart > most ? apart : (-apart > most ? -apart : most);
		}
		s.sure = HudSmoothstep(1.5f / 255.0f, 4.0f / 255.0f, most);
		if (s.sure > 0.0f)
			for (int i = 0; i < 3; ++i)
			{
				const float scene = HudCode(t.hudless[i], scRgb) - HudCode(t.hudlessBefore[i], scRgb);
				const float picture = HudCode(t.real[i], scRgb) - HudCode(t.realBefore[i], scRgb);
				s.scene += scene * scene;
				s.both += picture * scene;
				s.picture += picture * picture;
			}
		return s;
	}

	// Of the middle one of 3x3 pixels: 0 opaque, 1 nothing there but what the interface adds. grain: how large a film grain's dots are (HudGrain.h)
	inline float HudThrough(const HudAlphaSums (&s)[9], float grain = 0.0f) noexcept
	{
		const HudAlphaSums& own = s[4];
		const float share = 0.0022145f / (0.0022145f + 4.0f * own.scene);
		float scene = own.scene, both = own.both;
		for (int i = 0; i < 9; ++i)
			if (i != 4)
			{
				scene += share * s[i].scene;
				both += share * s[i].both;
			}
		const float through = HudSaturate(both / (scene + 0.0001038f));
		const float left = own.picture - 2.0f * through * own.both + through * through * own.scene;
		const float unexplained = left > 0.0f ? left : 0.0f;
		return through * (1.0f - HudSmoothstep(1.0f, 4.0f, unexplained / (0.0004152f + 0.02f * own.scene + grain * grain)));
	}

	inline float BlendHudAlpha(float real, float hudless, float generated, float through, float sure, bool scRgb = false) noexcept
	{
		const float scene = HudCode(generated, scRgb);
		const float shown = HudCode(real, scRgb) + through * (scene - HudCode(hudless, scRgb));
		return HudDecode(scene + (shown - scene) * sure, scRgb);
	}

	enum class HudAlphaFormatKind : uint8_t
	{
		Unsupported = 0,
		SdrUnorm = 1,
		Fp16ScRgb = 2,
		Hdr10Pq = 3,
	};

	enum class HudAlphaReadMode : uint8_t
	{
		Off = 0,
		Uav = 1,
		Copy = 2,
	};

	inline const char* HudAlphaReadModeName(HudAlphaReadMode mode) noexcept
	{
		switch (mode)
		{
		case HudAlphaReadMode::Uav: return "uav";
		case HudAlphaReadMode::Copy: return "copy";
		default: return "off";
		}
	}

	struct HudAlphaPlan
	{
		bool useAlpha = false;
		bool fp16ScRgb = false;
		HudAlphaReadMode readMode = HudAlphaReadMode::Off;
		const char* state = "off";
		const char* reason = "disabled";
	};

	// The plan for the last frame that HUD alpha blending was asked for, on either API, for the menu: when, and why it wasn't used (null: it was)
	inline std::atomic<uint64_t> gHudAlphaAskedAtMs{ 0u };
	inline std::atomic<const char*> gHudAlphaOffReason{ nullptr };
	inline void NoteHudAlpha(uint64_t nowMs, const HudAlphaPlan& plan) noexcept
	{
		gHudAlphaOffReason.store(plan.useAlpha ? nullptr : plan.reason, std::memory_order_relaxed);
		gHudAlphaAskedAtMs.store(nowMs, std::memory_order_relaxed);
	}

	inline HudAlphaPlan EvaluateHudAlphaPlan(bool enabled, bool fromToneMatched,
	                                         bool hasBothFrames, // the earlier real frame as well, with and without the interface
	                                         HudAlphaFormatKind formatKind,
	                                         bool typedUavLoadSupported,
	                                         bool uavPsoReady,
	                                         bool copyPsoReady,
	                                         bool allowCopyFallback = true) noexcept
	{
		HudAlphaPlan plan{};
		if (!enabled)
			return plan;
		if (fromToneMatched)
		{
			plan.state = "fallback_binary";
			plan.reason = "tone_matched_t3";
			return plan;
		}
		if (!hasBothFrames)
		{
			plan.state = "fallback_binary";
			plan.reason = "one_frame";
			return plan;
		}
		if (formatKind == HudAlphaFormatKind::Unsupported)
		{
			plan.state = "fallback_binary";
			plan.reason = "unsupported_format";
			return plan;
		}
		const bool isScRgb = (formatKind == HudAlphaFormatKind::Fp16ScRgb);
		if (typedUavLoadSupported && uavPsoReady)
		{
			plan.useAlpha = true;
			plan.fp16ScRgb = isScRgb;
			plan.readMode = HudAlphaReadMode::Uav;
			plan.state = "active";
			plan.reason = "typed_uav_load";
			return plan;
		}
		if (allowCopyFallback && copyPsoReady)
		{
			plan.useAlpha = true;
			plan.fp16ScRgb = isScRgb;
			plan.readMode = HudAlphaReadMode::Copy;
			plan.state = "active";
			plan.reason = typedUavLoadSupported ? "uav_pso_unavailable" : "no_typed_uav_load";
			return plan;
		}
		plan.state = "fallback_binary";
		plan.reason = "no_read_path";
		return plan;
	}
} // namespace HudTier
