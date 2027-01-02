#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// The speed options that the menu stores together, and what its three buttons (Default Settings, Max Performance, Quality) set.

#include <cstdint>
#include <string>
#include <string_view>

namespace xefg_perf
{

struct PerfOptions
{
	int32_t overlapMode = 2;
	bool rewrittenWarp = true;
	bool rewrittenWarpD3d12 = false;
	bool opticalCompose = false;
	bool opticalComposeD3d12 = false;
	bool skipWaits = false;
	bool fastNetworks = true;
	bool columnSplat = false;
	bool columnSplatD3d12 = false;
};

constexpr bool operator==(const PerfOptions& a, const PerfOptions& b) noexcept
{
	return a.overlapMode == b.overlapMode &&
		a.rewrittenWarp == b.rewrittenWarp &&
		a.rewrittenWarpD3d12 == b.rewrittenWarpD3d12 &&
		a.opticalCompose == b.opticalCompose &&
		a.opticalComposeD3d12 == b.opticalComposeD3d12 &&
		a.skipWaits == b.skipWaits &&
		a.fastNetworks == b.fastNetworks &&
		a.columnSplat == b.columnSplat &&
		a.columnSplatD3d12 == b.columnSplatD3d12;
}

// XEFG_SKIP_WAITS / XEFG_FAST_NETWORKS: -1 = unset or not understood, 0 = off, 1 = on.
constexpr int ParseSwitch(std::wstring_view v) noexcept
{
	if (v == L"0" || v == L"off" || v == L"OFF" || v == L"false" || v == L"FALSE")
		return 0;
	if (v == L"1" || v == L"on" || v == L"ON" || v == L"true" || v == L"TRUE")
		return 1;
	return -1;
}

// ---- The three buttons -------------------------------------------------------------------------------------------------------------------
//
// Default Settings puts every setting of the mod back and then sets these. Max Performance and Quality start from the same values, so that nothing of
// one is left after the other, and touch nothing that isn't in the table: the network path, what mends a single game, pacing and latency, Frame Warp,
// ray reconstruction, light and reflections, NVIDIA's DLSS and the diagnostics.
//
// Default: faster with the same picture, or a better picture for nothing. Max Performance: and what is faster and changes the picture a little.
// Quality: and what mends the generated frames without costing much. An option that is known to cost more than about 4 % of the frame rate leaves
// Quality, and one that costs next to nothing goes to Default.

enum class Preset : int32_t { Default, Performance, Quality };
inline constexpr int kPresets = 3;

struct PresetText
{
	const char* name;
	const char* says; // beside the button
};
inline constexpr PresetText kPresetTexts[kPresets] = {
	{ "Default Settings", "Faster, and the picture stays as good or gets better. Puts all other settings back to their defaults." },
	{ "Max Performance", "The fastest. Generated frames look slightly worse." },
	{ "Quality", "The best generated frames, with fewer errors. A little slower than Default Settings." },
};

inline constexpr int32_t kKeep = -1000; // Max Performance and Quality leave it as it is

enum class Counts : uint8_t { AtOnce, NextStart, NextStartOnD3d12 };

struct Setting
{
	const char* key;      // of the ini
	const char* variable; // of the environment, which goes before the ini and the menu. nullptr: none
	int32_t own;          // what the mod does without the key
	int32_t normal, fast, fine; // the three buttons
	Counts counts;
	const char* speed;    // the last line of its description: what it does to the frame rate. Only what was measured has a number

	constexpr int32_t For(Preset p) const noexcept { return p == Preset::Default ? normal : p == Preset::Performance ? fast : fine; }
};

inline constexpr const char* kUnmeasuredGain = "Performance: made to be faster, not measured";
inline constexpr const char* kUnmeasured = "Performance: not measured";
inline constexpr const char* kTimedInGame = "Performance: the mod times both in the game and keeps the faster one";
inline constexpr const char* kSkips = "Performance: no difference, but some frames aren't generated";

inline constexpr Setting kSettings[] = {
	// Faster, the same picture
	{ "Overlap", "XEFG_OVERLAP", 2, 2, 2, 2, Counts::NextStart, kUnmeasuredGain },
	{ "RewrittenWarp", "XEFG_DELTA_WARP", 1, 1, 1, 1, Counts::NextStart, "Performance: faster on an RX 6700 on Linux, not measured elsewhere" },
	{ "FastNetworks", "XEFG_FAST_NETWORKS", 1, 1, 1, 1, Counts::AtOnce, kTimedInGame },
	{ "FastNetworksD3D12", "XEFG_FAST_NETWORKS_D3D12", 1, 1, 1, 1, Counts::AtOnce, kTimedInGame },
	{ "ShareFlows", "XEFG_SHARE_FLOWS", 1, 1, 1, 1, Counts::AtOnce, "Performance: made to be faster from 3x on, not measured. No difference at 2x" },
	{ "XmxPasses", "XEFG_XMX_PASSES", 1, 1, 1, 1, Counts::AtOnce, "Performance: made to be faster from 3x on, not measured" },
	// From 3x on Direct3D 12: a generated frame gets into the game's picture without a copy (Timing/MfgOutputsPolicy.h). The first lets this mod's
	// composition write it there, the second lets XeFG, which can't be told whether it has: off since a tester of another mod saw old pictures
	{ "ComposeIntoOutput", "XEFG_COMPOSE_INTO_OUTPUT", 1, 1, 1, 1, Counts::AtOnce,
		"Performance: at 3x and 1440p 1.30 instead of 1.34 ms for each of the game's frames on an RX 9070 XT in another mod, next to nothing at 4x and 4K" },
	{ "ComposeIntoOutputVulkan", nullptr, 0, 0, 0, 0, Counts::AtOnce, "Performance: one copy less for each generated frame, which was 3 % at most on Direct3D 12. Not measured on Vulkan" },
	{ "MfgDirectOutput", "XEFG_MFG_DIRECT_OUTPUT", 0, 0, 0, 0, Counts::AtOnce, "Performance: one copy less for each of the game's frames from 3x on, not measured" },
	{ "Model16UNet", nullptr, 1, 1, 1, 1, Counts::AtOnce, kTimedInGame },
	{ "RewrittenWarpD3D12", "XEFG_DELTA_WARP", 0, 1, 1, 1, Counts::NextStart, kTimedInGame },
	{ "WarpConstantWeights", "XEFG_WARP_CONSTANT_WEIGHTS", 1, 1, 1, 1, Counts::NextStart, kTimedInGame }, // of the one above, on RTX cards
	{ "OpticalCompose", "XEFG_OPTICAL_COMPOSE", 0, 1, 1, 1, Counts::NextStart, kUnmeasuredGain },
	{ "SkipWaits", "XEFG_SKIP_WAITS", 0, 1, 1, 1, Counts::AtOnce, kUnmeasuredGain },
	// Cleaner UI turns it on for itself. Faster motion splat, Sharper motion and the frames along the camera's turn need it
	{ "OpticalComposeD3D12", "XEFG_OPTICAL_COMPOSE_D3D12", 0, 0, 1, 1, Counts::NextStart, kUnmeasuredGain },
	// Faster, the picture changes a little
	{ "ColumnSplat", "XEFG_COLUMN_SPLAT", 0, 0, 1, 0, Counts::AtOnce, kUnmeasuredGain },
	// It writes no padding, which HalfInputs needs: on the DP4A models of Direct3D 12 this one runs then, and HalfInputs on the others
	{ "ColumnSplatD3D12", "XEFG_COLUMN_SPLAT_D3D12", 0, 0, 1, 0, Counts::NextStart, kUnmeasuredGain },
	{ "HalfInputs", "XEFG_HALF_INPUTS", 0, 0, 1, 0, Counts::AtOnce, "Performance: about 10 % faster where the game draws at the output's size" },
	{ "UNetScale", nullptr, 0, 0, 1, 0, Counts::AtOnce, kUnmeasuredGain },
	{ "UNetSideHalf", nullptr, 0, 0, 0, 0, Counts::AtOnce, kUnmeasuredGain },
	{ "DeepReuse", nullptr, 0, 0, 0, 0, Counts::AtOnce, kUnmeasuredGain },
	{ "CoarseReuse", nullptr, 0, 0, 0, 0, Counts::AtOnce, kUnmeasuredGain },
	// The smaller U-Net of model 16 needs this one or Model16UNet
	{ "CudaChain", "XEFG_CUDA_CHAIN", 0, 0, 1, 0, Counts::AtOnce, kUnmeasuredGain },
	{ "AcoUNet", "XEFG_ACO_UNET", 0, 0, 0, 0, Counts::AtOnce, kTimedInGame },
	// Needs AcoUNet and OpticalComposeD3D12
	{ "AcoCompose", "XEFG_ACO_COMPOSE", 0, 0, 0, 0, Counts::AtOnce, kTimedInGame },
	// A better picture
	{ "SharperEdge", nullptr, 1, 1, 1, 1, Counts::AtOnce, "Performance: no difference" },
	{ "HudTierMode", nullptr, 0, 0, 0, 0, Counts::AtOnce, nullptr },
	{ "HudTier4Auto", nullptr, 1, 1, 1, 1, Counts::AtOnce, nullptr },
	{ "CameraCutDetection", nullptr, 1, 1, 1, 1, Counts::AtOnce, nullptr },
	// It looks at a sixteenth of the picture, and only does more in a game that has such a grain
	{ "HudGrain", "XEFG_HUD_GRAIN", 1, 1, 1, 1, Counts::AtOnce, kUnmeasured },
	{ "VramGuard", nullptr, 1, 1, 1, 1, Counts::AtOnce, nullptr },
	{ "SharpMotion", "XEFG_SHARP_MOTION", 0, 0, 0, 1, Counts::NextStartOnD3d12,
		"Performance: slower. At 4x and 1440p about 0.5 ms for each of the game's frames on an RX 6700M, and 4.53 instead of 4.09 ms on an Arc B580" },
	{ "CleanTrails", "XEFG_CLEAN_TRAILS", 0, 0, 0, 1, Counts::AtOnce,
		"Performance: slower, not measured on a graphics card. Windows' software renderer takes three times as long for it as for Sharper motion" },
	// Only a few more instructions, and only while the camera turns
	{ "CurvedFrames", nullptr, 0, 1, 1, 1, Counts::AtOnce, "Performance: no difference on Windows' software renderer, not measured on a graphics card" },
	// Beside Sharper motion alone some scenes got a little worse with it. Beside GhostBuster (CleanTrails) none does
	{ "StillShadows", nullptr, 0, 0, 0, 1, Counts::AtOnce, kUnmeasured },
	{ "HudByAlpha", "XEFG_HUD_BY_ALPHA", 0, 0, 0, 1, Counts::AtOnce, kUnmeasured },
	// In none of the three: too slow, worse in a test, without generated frames for a while, or nobody has measured it where it could be slower.
	// One says where the others may run, and one is about the game's own drawing: only Default Settings turns those two off
	{ "FindHudless", "XEFG_FIND_HUDLESS", 0, 0, 0, 0, Counts::AtOnce, "Performance: a copy of the picture for each of the game's frames, not measured" },
	{ "FineFlow", "XEFG_FINE_FLOW", 0, 0, 0, 0, Counts::AtOnce, "Performance: slower, half as much more work for the networks" },
	{ "GhostBuster", nullptr, 0, 0, 0, 0, Counts::AtOnce, kSkips },
	{ "UiTransitionCooldown", nullptr, 0, 0, 0, 0, Counts::AtOnce, kSkips },
	// It costs all the time, and only counts while a panel slides in a game that gives no picture without its interface
	{ "HudPanels", "XEFG_HUD_PANELS", 0, 0, 0, 0, Counts::AtOnce,
		"Performance: slower, not measured on a graphics card. Windows' software renderer takes eight times as long for it as for Sharper motion" },
	// For motion vectors that are wrong at edges. Where they are right it changes nothing, and with 2 the frames are farther off
	{ "MvEdgeFixMode", "XEFG_MV_EDGE_FIX", 0, 0, 0, 0, Counts::AtOnce, kUnmeasured },
	{ "SharpMotionOnAmd", nullptr, 0, 0, 0, 0, Counts::AtOnce, "Performance: slower, as Sharper motion, not measured with this driver" },
	{ "VulkanWarpAnyAmd", "XEFG_VK_WARP_ANY_AMD", 0, 0, kKeep, kKeep, Counts::NextStart, kUnmeasuredGain },
	{ "RewrittenWarpAll", "XEFG_DELTA_WARP_ALL", 0, 0, 0, 0, Counts::NextStart, kUnmeasuredGain },
	{ "ComposeWave32", "XEFG_COMPOSE_WAVE32", 0, 0, 0, 0, Counts::NextStart, kUnmeasuredGain },
	{ "VkRayQueryWave32", "XEFG_VK_RT_WAVE32", 0, 0, kKeep, kKeep, Counts::NextStart, "Performance: depends on the game, not measured with this mod" },
	{ "OverlapPacing", "XEFG_OVERLAP_PACING", 0, 0, 0, 0, Counts::AtOnce, "Performance: may be a little slower, not measured" },
	{ "HudAlphaComposite", "XEFG_HUD_ALPHA", 0, 0, 0, 0, Counts::AtOnce, kUnmeasured },
};

// The mod's tab and the standalone's own one have the same buttons, and each changes both
struct PresetCounts
{
	uint32_t changed = 0u, atStart = 0u; // settings, and those of them that wait for the game's next start
};
inline constexpr int kUndoPreset = -1;
inline PresetCounts (*gPressHere)(int preset) = nullptr;       // the standalone's settings, while its menu is drawn
inline void (*gPress)(int preset) = nullptr;                   // everything: the mod's settings, and the above
inline std::string gPresetNews;                                // what the last one did, for under the buttons
inline const char* gPresetUndo = nullptr;                      // the one that Undo takes back

constexpr const Setting* Find(std::string_view key) noexcept
{
	for (const Setting& s : kSettings)
		if (key == s.key)
			return &s;
	return nullptr;
}

// What only Default Settings puts back, and counts from the game's next start
inline constexpr std::string_view kOthersAtStart[] = {
	"D3D12VulkanWmmaBridge", "D3D12NativeWmma", "D3D12VulkanWmmaQueue", "VkAmdAntiLag", "RemixFrames", "OwnRr", "RayReconstruction", "OpenRr", "XeFgHostMode", "NvDlss",
	"NvDlssDlls", "ForceDRED", "WmmaGpuBench", "CoopLayerBench", "CoopMatTune", "CoopRdna3RegMode",
};

constexpr bool WaitsForStart(std::string_view key, bool d3d12) noexcept
{
	if (const Setting* s = Find(key))
		return s->counts == Counts::NextStart || (s->counts == Counts::NextStartOnD3d12 && d3d12);
	for (const std::string_view other : kOthersAtStart)
		if (other == key)
			return true;
	return false;
}

} // namespace xefg_perf
