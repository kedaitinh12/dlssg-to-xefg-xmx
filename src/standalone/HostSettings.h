#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// XeMFG-Standalone.ini, next to the standalone dll. Every value is clamped where it is read: the file is edited by hand.

#include "../PerfOptions.h"
#include "../ssgi/SsgiChoice.h"
#include "../warp/WarpPolicy.h"

#include <algorithm>
#include <cstdint>

namespace xemfg_standalone
{

inline constexpr uint32_t kMaxMultiplier = 6u;

// DlssMode in the ini's section [SceneFeed], where the scene feed looks for it
inline constexpr const wchar_t* kSuperModes[] = { L"dlaa", L"quality", L"balanced", L"performance", L"ultra_performance" };

// DlssPreset: which of DLSS's networks, as NVIDIA counts them. Behind them the ones that Odd DLSS answers for its own (docs/STANDALONE.md)
struct DlssPreset
{
	uint32_t number;
	const char* name;
};
inline constexpr DlssPreset kDlssPresets[] = { { 0u, "NVIDIA's choice" }, { 5u, "E" }, { 10u, "J" }, { 11u, "K" }, { 12u, "L" }, { 13u, "M" },
	{ 1u, "A (Odd DLSS: K, quicker)" }, { 14u, "N (Odd DLSS: M, a little quicker)" }, { 15u, "O (Odd DLSS: M, quicker)" } };
inline uint32_t ClampedPreset(uint32_t number) noexcept
{
	for (const DlssPreset& p : kDlssPresets)
		if (p.number == number)
			return number;
	return 0u;
}

enum class Scaler : uint32_t
{
	Fsr1 = 0,
	Mako = 1, // one pass instead of two, and the only one for half floats
};

enum class MadeBy : uint32_t
{
	XeFg = 0,
	Frayxel = 1, // Frayxel.h. Also where XeFG can't run
};

struct HostSettings
{
	uint32_t multiplier = 2u;   // frames shown per picture of the game, 1: off, 0: as many as fit (AutoMultiplier)
	uint32_t targetFps = 0u;    // frames shown a second instead, whatever the game manages (SteadyPacer). 0: no, 1: the display's rate
	bool skipRepeats = true;    // a picture that the game shows more than once counts once (RepeatWatch)
	bool notices = true;        // a line on the screen when the graphics card can't keep up
	bool limitToDisplay = true; // keep the game slow enough for the display to show every frame
	uint32_t leastFps = 10u;    // no frames where the game shows fewer pictures a second than this (Crawl). 0: always
	bool mendEdges = false;     // the frames' edges, from the one picture that has what is there (Edges)
	MadeBy madeBy = MadeBy::XeFg; // the frames
	bool vMotion = true;        // the motion is searched for by V Motion (VMotion.h). false: by Optical F5Low for XeFG, and by Frayxel for its own frames
	uint32_t frayxelPairs = 1u; // two of Frayxel's frames in one pass (PartnerOf). 0: never, 1: where the first frame isn't one of them, 2: always
	bool paceByGame = false;    // every frame as long after the moment of the game's time that it shows as every other one, not at an even beat (MomentPacer)
	bool copyAhead = true;      // a frame is copied into the display's buffer before its moment, not at it (CopyRoom)
	bool evenPictures = false;  // a game whose pictures take short and long in turn is held back a little after the short ones (Evener)
	bool easeOff = false;       // a graphics card that is full gets a little room when the game stutters (EaseOff)
	bool limitAtStart = false;  // a game that is slowed down waits at the start of a picture, and not with a finished one (LimitStart)
	bool lowLatency = false;    // the game doesn't work ahead of the graphics card by more than a picture
	bool oneMore = true;        // a game that waits for its own pictures may have one more on its way while it is held back (OneMore)
	bool antiLagNotice = false; // a Radeon's driver is told that frames are generated (AntiLag.h)
	bool catchUp = true;        // a picture that a newer one waits behind is shown without frames (CatchUp). Only in the file
	int presentMark = 1;        // a time stamp behind each present (AfterPresent.h). 0: never, 1: on NVIDIA's cards, 2: on every card. Read at the start, only in the file
	bool measure = false;       // a table on the screen (Measure.h)
	bool measureFile = false;   // and a file. The menu doesn't keep it, or every start would leave one
	bool upscale = true;        // fill the window when the game draws fewer pixels than it has
	Scaler scaler = Scaler::Fsr1;
	int sharpness = 30;         // 0 to 100, after upscaling
	bool vsync = false;
	uint32_t framesOn = 0u;     // the graphics card that makes the frames: 0: the game's, 1: the display's, 2: another one than the game's (CardPolicy.h). Read at the start
	bool sceneData = false;     // the game's own depth and motion vectors. The front reads it when the game starts
	bool findInterface = false; // and the picture before the game's interface went over it. The front reads it
	bool findMovers = true;     // with its depth and camera but no vectors: what moves by itself is searched for in the pictures (Movers.h)
	bool twoMotions = false;    // with its vectors: the motion is looked for in the pictures, too, and each place has the one of the two that the pictures bear out
	uint32_t superResolution = 0u; // 0: off, 1: DittoSR, 2: XeSS, 3: FSR, 4: DLSS (front/Upscaler.h). The front reads this and the next five
	uint32_t dlssPreset = 0u;      // kDlssPresets
	uint32_t fsrShaders = 0u;      // 0: the dlls in XeMFG-SR, 1: the one in its folder exact, 2: in lossy
	int srSharpness = 0;           // 0 to 100, behind super resolution, before the game goes on with the picture
	bool srTrails = false;         // around it: less of a trail behind what moves fast (front/UpscalerSteady.cpp). The front reads these three
	int srSteady = 0;              // 0 to 100: fewer dots that blink
	xemfg_ssgi::Choice light{ .own = true }; // before super resolution: light and shade between what is on the screen. The front reads it
	bool sharperTextures = false;  // while the game draws fewer pixels it takes its textures as sharp as for all of them
	uint32_t superMode = 1u;       // kSuperModes: how much smaller the game draws
	bool gameTaa = true;           // the game's temporal anti-aliasing stays. false: super resolution takes its place. GameTaa in [SceneFeed]
	bool warp = false;          // frames are turned to where the mouse points by the time they are shown
	int warpStrength = 100;     // of the way there, 10 to 100
	int warpMost = xemfg_warp::kFirstTurn; // degrees that a frame is turned by at most
	int warpNear = 0;           // what is nearer than this stays still, in hundredths of a meter for a picture that begins 0.1 m away. Needs sceneData. 0: off
	bool warpLate = false;      // the graphics card takes the turn right before it uses it (src/warp/LateTurn.h)
	uint32_t toggleKey = 0x23u; // End: generated frames on and off
	uint32_t menuKey = 0x2Du;   // Insert, as OptiScaler's
	bool menuPad = false;       // and both sticks of a gamepad, pressed for a second (MenuPad.h)
	uint32_t latencyKey = 0u;   // starts the latency test, as the button in the menu does
	uint32_t testKey = 0u;      // and "Record a test"
};

// One of the menu's three buttons (src/PerfOptions.h) for these settings. Default Settings puts back everything that the menu has and leaves the keys.
// The other two only touch what is about speed and quality, from the same values. The faster upscaler is all that Max Performance has here: Frayxel
// would be faster still, but its frames are clearly worse
inline HostSettings WithPreset(const HostSettings& now, xefg_perf::Preset preset) noexcept
{
	const HostSettings usual;
	HostSettings s = now;
	if (preset == xefg_perf::Preset::Default)
	{
		s = usual;
		s.toggleKey = now.toggleKey;
		s.menuKey = now.menuKey;
		s.latencyKey = now.latencyKey;
		s.testKey = now.testKey;
		s.notices = now.notices;
		s.presentMark = now.presentMark; // the menu doesn't have these two
		s.catchUp = now.catchUp;
		return s;
	}
	const bool quality = preset == xefg_perf::Preset::Quality;
	s.scaler = quality ? usual.scaler : Scaler::Mako;
	s.sceneData = quality || (now.warp && now.warpNear != 0 && now.sceneData); // Frame Warp's "What is nearer stays still" goes by the game's depth
	s.findMovers = quality || usual.findMovers;
	s.findInterface = quality || usual.findInterface;
	s.mendEdges = quality || usual.mendEdges;
	s.vMotion = usual.vMotion; // it is both the better one and the quicker one
	return s;
}

// How many of the settings are others, and how many of those wait for the game's next start
inline xefg_perf::PresetCounts Differences(const HostSettings& a, const HostSettings& b) noexcept
{
	xefg_perf::PresetCounts n;
	const auto one = [&n](bool other, bool atStart = false) {
		n.changed += other ? 1u : 0u;
		n.atStart += other && atStart ? 1u : 0u;
	};
	one(a.multiplier != b.multiplier);
	one(a.targetFps != b.targetFps);
	one(a.skipRepeats != b.skipRepeats);
	one(a.notices != b.notices);
	one(a.limitToDisplay != b.limitToDisplay);
	one(a.leastFps != b.leastFps);
	one(a.mendEdges != b.mendEdges);
	one(a.madeBy != b.madeBy);
	one(a.vMotion != b.vMotion);
	one(a.frayxelPairs != b.frayxelPairs);
	one(a.paceByGame != b.paceByGame);
	one(a.copyAhead != b.copyAhead);
	one(a.evenPictures != b.evenPictures);
	one(a.easeOff != b.easeOff);
	one(a.limitAtStart != b.limitAtStart);
	one(a.lowLatency != b.lowLatency);
	one(a.oneMore != b.oneMore);
	one(a.antiLagNotice != b.antiLagNotice);
	one(a.measure != b.measure);
	one(a.measureFile != b.measureFile);
	one(a.upscale != b.upscale);
	one(a.scaler != b.scaler);
	one(a.sharpness != b.sharpness);
	one(a.vsync != b.vsync);
	one(a.framesOn != b.framesOn, true);
	one(a.sceneData != b.sceneData, true);
	one(a.findInterface != b.findInterface);
	one(a.findMovers != b.findMovers);
	one(a.twoMotions != b.twoMotions);
	one(a.superResolution != b.superResolution);
	one(a.dlssPreset != b.dlssPreset);
	one(a.fsrShaders != b.fsrShaders);
	one(a.srSharpness != b.srSharpness);
	one(a.srTrails != b.srTrails);
	one(a.srSteady != b.srSteady);
	one(a.light.Pack() != b.light.Pack());
	one(a.sharperTextures != b.sharperTextures);
	one(a.superMode != b.superMode);
	one(a.gameTaa != b.gameTaa);
	one(a.warp != b.warp);
	one(a.warpStrength != b.warpStrength);
	one(a.warpMost != b.warpMost);
	one(a.warpNear != b.warpNear);
	one(a.warpLate != b.warpLate);
	return n;
}

// When a key was pressed, from looks at it now and then. down: it is, at this look. since: it went down since the last one, which Windows says once.
// A tap can be over before the next look, and a second one can follow while the first was only just seen. But a key that is held goes down again and
// again by itself, a quarter of a second after it was pressed at the earliest. later: seconds since the last look
class KeyWatch
{
public:
	bool Pressed(bool down, bool since, double later) noexcept
	{
		held += later;
		const bool pressed = wasDown ? since && held < 0.25 : down || since;
		if (pressed)
			held = 0.0;
		wasDown = down;
		return pressed;
	}

private:
	bool wasDown = false;
	double held = 0.0;
};

inline HostSettings Clamped(HostSettings s) noexcept
{
	s.multiplier = (std::min)(s.multiplier, kMaxMultiplier);
	if (s.targetFps > 1u)
		s.targetFps = std::clamp(s.targetFps, 5u, 1000u);
	s.leastFps = (std::min)(s.leastFps, 60u);
	if (s.madeBy != MadeBy::Frayxel)
		s.madeBy = MadeBy::XeFg;
	s.frayxelPairs = (std::min)(s.frayxelPairs, 2u);
	if (s.scaler != Scaler::Mako)
		s.scaler = Scaler::Fsr1;
	s.sharpness = std::clamp(s.sharpness, 0, 100);
	s.framesOn = (std::min)(s.framesOn, 2u);
	s.presentMark = std::clamp(s.presentMark, 0, 2);
	s.superResolution = (std::min)(s.superResolution, 4u);
	s.dlssPreset = ClampedPreset(s.dlssPreset);
	s.fsrShaders = (std::min)(s.fsrShaders, 2u);
	s.srSharpness = std::clamp(s.srSharpness, 0, 100);
	s.srSteady = std::clamp(s.srSteady, 0, 100);
	s.light = s.light.Clamped();
	s.superMode = (std::min)(s.superMode, 4u);
	s.warpStrength = std::clamp(s.warpStrength, 10, 100);
	s.warpMost = xemfg_warp::ClampedTurn(s.warpMost);
	s.warpNear = xemfg_warp::ClampedNear(s.warpNear);
	if (s.toggleKey > 0xFEu)
		s.toggleKey = 0u;
	if (s.menuKey > 0xFEu)
		s.menuKey = 0u;
	if (s.latencyKey > 0xFEu)
		s.latencyKey = 0u;
	if (s.testKey > 0xFEu)
		s.testKey = 0u;
	return s;
}

// The game's shortest frame, in ticks, for the display to show every frame of a group. Slightly under the refresh rate, by the rule that
// NVIDIA's Reflex goes by, so that a display with a variable refresh rate stays inside its range
inline constexpr int64_t MinimumInterval(double refreshHz, uint32_t multiplier, int64_t ticksPerSecond) noexcept
{
	if (!(refreshHz >= 20.0 && refreshHz <= 1000.0) || multiplier == 0u)
		return 0;
	const double shown = refreshHz - refreshHz * refreshHz / 3600.0;
	return shown > 10.0 ? static_cast<int64_t>(static_cast<double>(ticksPerSecond) * multiplier / shown) : 0;
}

} // namespace xemfg_standalone
