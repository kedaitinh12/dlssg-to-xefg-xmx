// The dlssg-to-xefg tab of OptiScaler's menu. Its settings are kept in [Plugin.<name>] of OptiScaler.ini when this dll
// is in OptiScaler's custom\<name>\dlssg, without OptiScaler the defaults are used
#pragma once

#include "HudTierPolicy.h"

#include <atomic>
#include <cstdint>

namespace Plugin
{
	// The selected network path
	enum class Path : int32_t
	{
		XmxPort,
		Cuda,
		Fallback, // DP4a model 18
		XmxNative, // XeFG's own XMX network (17), no port, Intel GPUs with XMX only
		Wmma, // Ported XMX model (16) with WMMA INT8 acceleration (AMD RDNA 4 / RDNA 3 & Vulkan Cooperative Matrix)
		Dp4aPerformance, // Model 18 stock with ShareFlows + FlowUp + Padded Splat (NO matrix cores; D3D12 only)
	};

	// The path's name in the menu and in the log
	const char* PathName(Path path);

	// Preferred network path fallback order per GPU vendor:
	//   AMD (0x1002):    WMMA -> XMX Port -> Fallback (DP4a)
	//   NVIDIA (0x10DE): CUDA -> XMX Port -> Fallback (DP4a)
	//   Intel (0x8086):  XMX (native) -> XMX Port -> Fallback (DP4a)
	//   Unknown vendor:  XMX (native) -> XMX Port -> Fallback (DP4a)
	Path PreferredPathForGpu(uint32_t vendorId, bool xmxReady, bool cudaReady, bool wmmaReady, bool portReady, bool isRdna2 = false, bool dp4aPerfReady = false) noexcept;

	// Safely resolves a requested path for the active GPU; if XMX (native) is requested on a GPU that cannot run it
	// (e.g. AMD/NVIDIA default or stale INI), falls back through that vendor's own priority chain.
	Path ResolveEffectivePath(Path requested, uint32_t vendorId, bool xmxReady, bool cudaReady, bool wmmaReady, bool portReady, bool dp4aPerfReady = true, bool isRdna2 = false) noexcept;

	struct Options
	{
		// XeFG's own XMX network on Intel GPUs with XMX, the ported model on DXIL, CUDA tensor cores, or WMMA INT8,
		// or its DP4a model. Unsupported choices fall back the way the menu shows
		std::atomic<Path> path = Path::XmxNative;
		// True when NetworkPath was explicitly saved in OptiScaler.ini or changed in UI (disables Auto RDNA 2 override)
		std::atomic_bool pathExplicit = false;
		// Lets XeFG composite the UI from the game's HUDless color instead of interpolating it with the scene
		std::atomic_bool hudlessUi = true;
		// Detects sudden camera teleports / cutscene cuts and forces XeFG history reset to prevent smearing
		std::atomic_bool cameraCutDetection = true;
		// Monitors local VRAM via IDXGIAdapter3 and temporarily clamps high MFG multipliers to 2x near budget
		std::atomic_bool vramGuard = true;
		// Caps Vulkan present pacer cadence to (DisplayHz - 3) to stay inside the VRR/G-Sync/FreeSync window
		std::atomic_bool autoVrrPacing = false;
		std::atomic_bool vkSourcePacing = false;
		// Opt-in (OFF by default): enables VK_AMD_anti_lag on AMD GPUs in Vulkan games (skip if game already enables it)
		std::atomic_bool vkAmdAntiLag = false;
		// Opt-in: the game's compute shaders with ray queries run 32 lanes wide on AMD's cards that can do 32 and 64 (src/vulkan/RayQueryWave32.h), and
		// RTX Remix's sparse rendering works there (src/vulkan/RemixRadeon.h). Overridden by XEFG_VK_RT_WAVE32
		std::atomic_bool remixFrames = false;      // RTX Remix's instance and device as those of a Vulkan game (src/vulkan/VulkanHost.cpp). Overridden by XEFG_REMIX_FRAMES
		std::atomic_bool vkRayQueryWave32 = false;
		// Experimental D3D12->Vulkan VK_KHR_cooperative_matrix bridge (default on; disable in OptiScaler menu or via
		// XEFG_D3D12_VULKAN_WMMA=0 to fall back to D3D12 cs_6_6 WMMA overrides if a game freezes or conflicts with hooks)
		std::atomic_bool d3d12VulkanWmmaBridge = true;
		// W1: Delta-FG rewritten warp shader (program 7423) on xvk/RADV (default on inside gate; overridden by XEFG_DELTA_WARP)
		std::atomic_bool rewrittenWarp = true;
		// The Vulkan warp and composition rewrites also on AMD's own drivers (Windows) and on GPUs nobody measured
		std::atomic_bool vulkanWarpAnyAmd = false;
		// W1b: Delta-FG rewritten warp HLSL on native D3D12 (AMD, SM 6.4, wave 32). Off by default until verified on real HW.
		std::atomic_bool rewrittenWarpD3d12 = false;
		// W1c: Delta-FG OpticalCompose + MotionMap + Quad Composition on xvk. Off by default until verified on real HW.
		std::atomic_bool opticalCompose = false;
		std::atomic_bool opticalComposeD3d12 = false;
		std::atomic_bool columnSplatD3d12 = false;
		std::atomic_bool composeWave32 = false; // DX-W, RDNA 2
		std::atomic_int32_t unetScale = 0;         // the U-Net of DP4A Performance and of model 16 (on RX 7000 and 9000, on RTX in cudaChain, elsewhere with the next one) on DX12: 0 whole, 1 three quarters, 2 half
		std::atomic_bool unetSideHalf = false;    // from 3x on that U-Net at half its size for the frames of a pair away from its middle (xefg_dp4a_port::SetUNetSideHalf)
		std::atomic_int32_t deepReuse = 0;        // the inner layers of that U-Net from the frame before of the same place: 0 never, 1 every second time, 2 and 3: twice and three times running (xefg_dp4a_port::SetDeepReuse)
		std::atomic_int32_t coarseReuse = 0;      // the coarse flow net of the same paths but for its last layer, as deepReuse, up to 5 (xefg_dp4a_port::SetCoarseReuse)
		std::atomic_bool model16UNet = true;       // model 16's networks by DP4A Performance's kernels, each where it takes less time on the card
		std::atomic_bool fastNetworksD3d12 = true; // Delta-FG's faster kernels for DP4A Performance on RDNA 2, upstream's in waves of 64 on RDNA 3. On, as in Valarck's builds since v19
		std::atomic_bool cudaChain = false; // the U-Net of model 16 as one chain of tensor-core kernels (MfgPort/Cuda/CudaChain.h), DX12, RTX. Off until a card has compared it
		std::atomic_bool acoUNet = false; // the U-Net of model 16 on machine code from ACO (MfgPort/Aco/AcoUNetRuntime.h), DX12, RX 7000 and 9000. Off until a card has tried it
		std::atomic_bool acoCompose = false; // and its last step together with the composition of Direct3D 12 (MfgPort/Aco/AcoCompose.h). Needs acoUNet. Off until a card has tried it
		std::atomic_bool sharpMotion = false;
		std::atomic_bool sharpMotionOnAmd = false; // Vulkan, with AMD's Windows driver as well, in a form for it (VulkanPolicy::kStraightShaderNames). Off until a game has shown it clean
		std::atomic_bool fineFlow = false; // FineFlow.h (FineFlow, env XEFG_FINE_FLOW)
		// W3: Skip unneeded barriers inside xvk CommandList (Vulkan native). Off by default.
		std::atomic_bool skipWaits = false;
		// W2: the DP4A Vulkan network kernels in the shapes that are fastest on RDNA 2 with RADV, and only there. On, as in Valarck's builds since v19
		std::atomic_bool fastNetworks = true;
		std::atomic_bool columnSplat = false;
		// Native D3D12 WMMA tri-state (-1 = Auto [RDNA 4 ON, RDNA 3 opt-in OFF], 0 = Off, 1 = On)
		std::atomic_int32_t d3d12NativeWmmaMode = -1;
		// D3D12->Vulkan WMMA queue family preference (requires game restart; overridden by XEFG_D3D12_VULKAN_WMMA_GFX_QUEUE):
		// 0 = Auto (RDNA 4 -> Graphics Family 0, others -> Async Compute Family 1), 1 = Async Compute (Family 1), 2 = Graphics (Family 0)
		std::atomic<int32_t> wmmaQueueMode = 0;
		// Live A/B toggle for 16x16x16 WMMA weight LDS column stride (0 = Stride 4 [16B aligned], 1 = Stride 5 [padded])
		std::atomic<int32_t> wmmaLdsStride = 0;
		// DLSS Enabler 4.10.0.26 RC1 features (opt-in OFF by default for maximum uninterrupted smoothness & FPS):
		// Skips 10 real frames when HUD-less/UI composition state toggles to prevent glitched menu transitions
		std::atomic_bool uiTransitionCooldown = false;
		// A part of the menu's GhostBuster, which is cleanTrails: resets history on sharp snaps (>45 deg), sudden FOV/ADS jumps, or missing camera MV
		std::atomic_bool ghostBuster = false;
		// Behind something that moves, and at the picture's edges: from the one real frame that has it, not blended of both (CleanTrails, XEFG_CLEAN_TRAILS)
		// The menu's GhostBuster. Before 2027 that was the name of the reset above alone, and this was called Cleaner trails
		std::atomic_bool cleanTrails = false;
		std::atomic<int32_t> ghostBusterShow = 0; // CleanTrailsPolicy::ShownParts
		// Shares optical flow nets across generated frames 2..N of each 3x+ batch on DP4a model 18 (DX12).
		std::atomic_bool shareFlows = true;
		// True when ShareFlows was explicitly set via OptiScaler.ini, XEFG_SHARE_FLOWS, or UI toggle
		std::atomic_bool shareFlowsExplicit = false;
		// From 3x on Direct3D 12: this mod's composition writes a generated frame into the game's picture itself, which saves the copy. Any other is
		// copied there (ComposeIntoOutput, XEFG_COMPOSE_INTO_OUTPUT; Timing/MfgOutputsPolicy.h)
		std::atomic_bool composeIntoOutput = true;
		// The same on native Vulkan, at 2x too (ComposeIntoOutputVulkan). Off: only the game's word says that a shader may write its picture
		std::atomic_bool composeIntoOutputVulkan = false;
		// And the old way: XeFG gets the game's picture for the first one. Off, as in upstream and in Valarck's builds since 131, where a tester saw old
		// pictures between the new ones from 3x on (MfgDirectOutput, XEFG_MFG_DIRECT_OUTPUT). Over vkd3d-proton it's on whatever this says
		std::atomic_bool mfgDirectOutput = false;
		// Opt-in (OFF by default): downsamples full-res depth + MVs to half resolution when padded splat is active.
		std::atomic_bool halfInputs = false;
		// Model 18 NetworkPort backend preference (INI NetworkPortBackend, overridden by XEFG_NETWORK_PORT_BACKEND):
		// 0 = Auto (LinAlg -> DotProduct [Preferred only] -> None), 1 = Dot, 2 = LinAlg, 3 = Off
		std::atomic<int32_t> networkPortBackend = 0;
		// Allows Vulkan present pacer spinlock to sleep/yield to reduce CPU usage
		std::atomic_bool pacingSpinlockSleep = false;
		// Extended XeFG flag overrides: 0 = Auto (game), 1 = Force Off, 2 = Force On
		std::atomic<int32_t> depthInvertedOverride = 0;
		std::atomic<int32_t> jitteredMvOverride = 0;
		// Not in the tab, for testers with an Intel GPU: how the XMX network's constants get to the GPU (XmxUploads::Mode)
		std::atomic<int32_t> xmxUploads = 2;
		// The mod's passes in XeFG's own XMX network: flows once for a pair, the padded splat (src/xmx/XmxPasses.h). On, as upstream has them
		std::atomic_bool xmxPasses = true;
		// The same for the frames of XeFG's own swap chain, OptiScaler's FG Output = XeFG. Off: upstream doesn't have them there
		std::atomic_bool hostXmxPasses = false;
		// Opt-in MV edge pre-pass (v17r77): 0 = Off, 1 = Edge-only, 2 = Dilate 3x3 + Edge (D3D12)
		std::atomic<int32_t> mvEdgeFixMode = 0; // MvEdgeFixPolicy::Chosen. 0: 1 with GhostBuster, and off without it
		// UI alpha mode for Vulkan separate UI texture: 0 = Auto, 1 = Straight, 2 = Premultiplied (RTX-Encore xefgUiAlpha)
		std::atomic<int32_t> uiAlphaMode = 0;
		// Adaptive HUD Protection mode: 0 = Auto, 1 = Tier 1 Native, 2 = Tier 2 Diff, 3 = Tier 3 Hybrid, 4 = Tier 4 Cleaner UI (Experimental), 5 = Off
		std::atomic<int32_t> hudTierMode = 0;
		// Auto has Tier 4 Cleaner UI where it would have Tier 3 without a picture without the interface (HudTier4Auto, default true)
		std::atomic_bool hudTier4Auto = true;
		// Cleaner UI F2 layer separation toggle (CleanerUiLayer, default true; env XEFG_CLEANER_UI_LAYER)
		std::atomic_bool cleanerUiLayer = true;
		// Tier 4 Tone-Map Matcher mode: 0 = Auto (1D LUT -> 3D Bilateral Grid), 1 = 1D LUT only, 2 = 3D Bilateral Grid
		std::atomic<int32_t> toneMapMatchMode = 0;
		// Opt-in Tier 2 continuous HUD alpha blending (v17r108 H1, OFF by default; overridden by XEFG_HUD_ALPHA)
		std::atomic_bool hudAlphaComposite = false;
		// A film grain that the game adds after its picture without interface isn't taken for interface by Tier 2 and 3 (src/HudGrain.h, HudGrain, XEFG_HUD_GRAIN)
		std::atomic_bool hudGrain = true;
		// Cleaner UI in a game that gives no picture without interface: by the shown one's alpha, where that tells (HudByAlpha, XEFG_HUD_BY_ALPHA)
		std::atomic_bool hudByAlpha = false;
		// The picture without interface is looked for in what the game draws, where the game gives none (src/hudless/FindHudless.h, FindHudless, XEFG_FIND_HUDLESS)
		std::atomic_bool findHudless = false;
		// Panels that slide, where the game gives no picture without interface: they go as a whole (HudPanels, XEFG_HUD_PANELS)
		std::atomic_bool hudPanels = false;
		// Debug overlay (not saved): paints detected Tier 2 / Tier 3 HUD mask pixels magenta
		std::atomic_bool hudDebugMagenta = false;
		// Debug overlay (not saved): renders Tier 2 continuous HUD alpha coverage as grayscale (0..1)
		std::atomic_bool hudDebugAlphaGray = false;
		// Diagnostic (not saved; 0% overhead when off): hides game HUD-less input to isolate pre-FG judder vs HUD compositing
		std::atomic_bool debugHideHudless = false;
		// Debug split-screen comparison (not saved; 0% overhead when off): left = original real frame, right = generated/HUD-protected output
		std::atomic_bool hudSplitCompare = false;
		std::atomic<float> hudSplitPos = 0.5f;
		// Enables runtime file logging (dlssg_to_xefg_intel_is_better.log); turn OFF for zero disk I/O
		std::atomic_bool logging = true;
		// Opt-in DX12 DRED crash diagnostics (AutoBreadcrumbs + PageFault on TDR; 0% overhead when OFF; requires game restart)
		std::atomic_bool forceDred = false;
		// Opt-in lightweight crash minidump (.dmp via System32 dbghelp.dll on unhandled crash; 0% overhead when OFF)
		std::atomic_bool crashMiniDump = false;
		// What every thread is doing goes into the log when the game freezes (ThreadStacks.h). Off: it holds each of the game's threads for a moment
		std::atomic_bool freezeStacks = false;
		// Debug per-stage GPU time profiler (not saved; 0% overhead when off)
		std::atomic_bool gpuProfiler = false;
		// Opt-in WMMA / CoopMat GPU batch timing benchmark log (OFF by default; 0% overhead when OFF).
		std::atomic_bool wmmaGpuBench = false;
		// NVIDIA's driver is asked to go on optimizing the shaders while a rewritten warp runs (DriverOptimize.h). It watches the game's shaders too, which
		// may cost a little where few frames are generated: the ini key DriverOptimizes=0 turns it off. Not in the menu
		std::atomic_bool driverOptimizes = true;
		// Opt-in per-real-frame TSV timing log written asynchronously on a BELOW_NORMAL thread (0% overhead when OFF).
		std::atomic_bool frameTimingLog = false;
		// Opt-in per-layer cooperative-matrix GPU timing in log (requires game restart; 0% overhead when off;
		// overridden by XEFG_COOP_MATRIX_LAYER_BENCH)
		std::atomic_bool coopLayerBench = false;
		// Opt-in coopmat tuning: WG_SWIZZLE + resolution-based Flow tile_h + startup parity check
		// (OFF by default; overridden by XEFG_COOPMAT_TUNE)
		std::atomic_bool coopMatTune = false;
		// RDNA 3 (Gfx11Reg) A/B shader variant mode via OptiScaler.ini (0=all_reg, 1=sacc4, 2=sacc7, 3=all_sacc, 4=measured;
		// overridden by XEFG_COOP_MATRIX_RDNA3_REG_MODE / XEFG_COOP_MATRIX_RADV_REG=0; requires game restart)
		std::atomic_int32_t coopRdna3RegMode = 0;
		// Session-only live A/B toggle for K=16 Flow LDS buffering (0=double default, 1=single_win, 2=single_wsm, 3=single_both)
		std::atomic_int32_t coopFlowLdsMode = 0;
		std::atomic_bool coopUpSkipCache = false;
		// DX12 XeFG output host (auto-detour on libxess_fg.dll or [Libraries] XeFGPath proxy): 0 = Auto, 1 = Off, 2 = On (1 kept from v17r74; overridden by XEFG_HOST)
		std::atomic_int32_t xefgHostMode = 0;
		// Host pacing mode: 0 = Auto (HostPresentWait 3x+), 1 = XeFG Native (overridden by XEFG_PACING_MODE)
		std::atomic_int32_t hostPacingMode = 0;
		// NVIDIA flip metering on host route: 0 = Auto, 1 = On, 2 = Off (overridden by XEFG_FLIP_METERING)
		std::atomic_int32_t nvFlipMeteringMode = 0;
		// 3x and more on the host route: the pace of the frames gives in where it would hold the game back (Pacing::HoldBack)
		std::atomic_bool hostPacingYields = false;
		// Intel's swap chain is told the game's time for a picture without its hitches (src/host/HostFrameTime.h)
		std::atomic_bool hostSteadyFrameTime = false;
		// Frame Warp on the host route (src/warp/HostWarp.h): each frame is turned to where the mouse points right before XeFG shows it
		std::atomic_bool hostLowLatency = false; // HostLowLatency, src/host/HostHold.h
		std::atomic_bool hostFrameWarp = false;
		std::atomic_int hostWarpMost = 15; // HostWarpMost, degrees: kFirstTurn in src/warp/WarpPolicy.h
		std::atomic_int hostWarpNear = 0; // HostWarpNear, kNearLimits in src/warp/WarpPolicy.h
		std::atomic_bool hostWarpMemory = false; // HostWarpMemory: SeenBefore there
		std::atomic_bool hostWarpWeapon = false; // HostWarpWeapon: Weapon there finds that limit
		std::atomic_bool hostWarpOrbit = false; // HostWarpOrbit: Orbit there
		std::atomic_bool hostWarpLate = false; // HostWarpLate: src/warp/LateTurn.h
		// NVIDIA's DLSS in the game (src/ngx/nv_dlss.h): a newer dll beside this one, and the presets. 0: the game's
		std::atomic_bool nvDlss = false, nvDlssDlls = true;
		std::atomic_int32_t nvDlssPreset = 0, nvDlssdPreset = 0;
		// Ignores game-supplied DLSSG.Reset (fixes games that spam Reset=1 every frame; internal safety resets still apply)
		std::atomic_bool ignoreGameReset = false;
		std::atomic_bool pauseInMenus = true; // PauseInMenus, GamePause.h
		// O1a D3D12 queue overlap: 0 = Off (Overlap=0 / XEFG_OVERLAP=0), 1 = Host only (Overlap=1 / XEFG_OVERLAP=1),
		// 2 = Host + DLSS-G (default). It only arms when the queue pattern allows it.
		std::atomic_int32_t overlapMode = 2;
		std::atomic_int32_t overlapModeInUse = 2; // overlapMode as the game started with it
		std::atomic_bool overlapPacing = false; // O1b, OverlapPacerPolicy.h
		// Optional DLSS-G overlap override via XEFG_OVERLAP_DLSSG (-1 = unset, 0 = off, 1 = on)
		std::atomic_int32_t overlapDlssgOverride = -1;
		// Not saved
		std::atomic_bool debugLines = false;
		// W16: Rewritten warp for all models (7 additional M16/M18 variants; default OFF, env XEFG_DELTA_WARP_ALL).
		std::atomic_bool rewrittenWarpAll = false;
		std::atomic_bool warpConstantWeights = true; // MfgPort/WarpTimes.h, NVIDIA. Where the rewritten warp is on, and only if it takes less time there
	};

	inline Options options;

	// Cleaner UI may run with what is chosen now. It goes in the composition with the warp's colors, which is then on for it, whatever
	// that one's own option says
	inline bool CleanerUiMayRun() noexcept
	{
		return HudTier::CleanerUiMayRun(options.hudTierMode.load(std::memory_order_relaxed), options.hudlessUi.load(std::memory_order_relaxed),
			options.hudTier4Auto.load(std::memory_order_relaxed));
	}

	enum class ActiveApi : int32_t
	{
		Unknown = 0,
		D3D12 = 1,
		Vulkan = 2,
	};

	inline std::atomic<ActiveApi> activeApi{ ActiveApi::Unknown };

	// v17r114b: tri-state Vulkan DP4A Performance readiness so opening the menu in the
	// window between ActiveApi::Vulkan and first xvk::CreateDevice never overwrites NetworkPath.
	enum class VulkanDp4aPerfState : int32_t
	{
		Unknown = 0,
		Ready = 1,
		Unavailable = 2,
	};

	inline std::atomic<VulkanDp4aPerfState> vulkanDp4aPerfState{ VulkanDp4aPerfState::Unknown };

	// v17r114 (V0): DP4A Performance is ready on native Vulkan when the xvk device exists
	// and the FlowUp SPIR-V program is loaded (and has not failed PSO init).
	inline constexpr bool VulkanDp4aPerfReady(bool xvkDevice, bool flowUpReady) noexcept
	{
		return xvkDevice && flowUpReady;
	}

	inline constexpr VulkanDp4aPerfState VulkanDp4aPerfStateFor(bool xvkDevice, bool flowUpReady) noexcept
	{
		return VulkanDp4aPerfReady(xvkDevice, flowUpReady)
			? VulkanDp4aPerfState::Ready
			: VulkanDp4aPerfState::Unavailable;
	}

	// v17r113b: pure menu network-path policy (never resolves or overwrites NetworkPath while ActiveApi::Unknown).
	inline constexpr bool MenuShouldResolvePath(ActiveApi api) noexcept
	{
		return api != ActiveApi::Unknown;
	}

	inline constexpr Path PreferredPathForGpuInline(uint32_t vendorId, bool xmxReady, bool cudaReady, bool wmmaReady,
		bool portReady, bool isRdna2 = false, bool dp4aPerfReady = false) noexcept
	{
		switch (vendorId)
		{
		case 0x1002u: // AMD: RDNA 2 (D3D12 Auto) -> DP4A Performance; RDNA 3/4 -> WMMA -> XMX Port -> Fallback (DP4a)
			if (isRdna2 && dp4aPerfReady)
				return Path::Dp4aPerformance;
			if (wmmaReady && portReady)
				return Path::Wmma;
			return portReady ? Path::XmxPort : Path::Fallback;
		case 0x10DEu: // NVIDIA: CUDA -> WMMA (SM 6.10 LinAlg 16x32x8, v17r81) -> XMX Port -> Fallback (DP4a)
			if (cudaReady && portReady)
				return Path::Cuda;
			if (wmmaReady && portReady)
				return Path::Wmma;
			return portReady ? Path::XmxPort : Path::Fallback;
		case 0x8086u: // Intel: XMX (native) -> XMX Port -> Fallback (DP4a)
		default:      // Unknown GPU: XMX (native) -> XMX Port -> Fallback (DP4a)
			if (xmxReady)
				return Path::XmxNative;
			return portReady ? Path::XmxPort : Path::Fallback;
		}
	}

	inline constexpr Path ResolveEffectivePathInline(Path requested, uint32_t vendorId, bool xmxReady, bool cudaReady,
		bool wmmaReady, bool portReady, bool dp4aPerfReady = true, bool isRdna2 = false) noexcept
	{
		switch (requested)
		{
		case Path::Fallback:
			return Path::Fallback;
		case Path::Dp4aPerformance:
			return dp4aPerfReady ? Path::Dp4aPerformance : Path::Fallback;
		case Path::XmxPort:
			return portReady ? Path::XmxPort : Path::Fallback;
		case Path::Wmma:
			if (wmmaReady && portReady)
				return Path::Wmma;
			return portReady ? Path::XmxPort : Path::Fallback;
		case Path::Cuda:
			if (cudaReady && portReady)
				return Path::Cuda;
			return portReady ? Path::XmxPort : Path::Fallback;
		case Path::XmxNative:
			if (xmxReady && (vendorId == 0x8086u || vendorId == 0u))
				return Path::XmxNative;
			// Safety net: any GPU that ends up with XMX (native) without native XMX support falls back via its vendor chain.
			return PreferredPathForGpuInline(vendorId, false, cudaReady, wmmaReady, portReady, isRdna2, dp4aPerfReady);
		default:
			return PreferredPathForGpuInline(vendorId, xmxReady, cudaReady, wmmaReady, portReady, isRdna2, dp4aPerfReady);
		}
	}

	inline constexpr Path ResolveMenuPath(Path requested, ActiveApi api, uint32_t vendorId,
		bool xmxReady, bool cudaReady, bool wmmaReady, bool portReady,
		bool isRdna2 = false, VulkanDp4aPerfState vkDp4aState = VulkanDp4aPerfState::Unavailable) noexcept
	{
		if (!MenuShouldResolvePath(api))
			return requested;
		if (api == ActiveApi::Vulkan && requested == Path::Dp4aPerformance && vkDp4aState == VulkanDp4aPerfState::Unknown)
			return Path::Dp4aPerformance;
		const bool dp4aPerfReady = (api == ActiveApi::D3D12) ||
			(api == ActiveApi::Vulkan && vkDp4aState == VulkanDp4aPerfState::Ready);
		// Auto RDNA 2 -> DP4A Performance stays D3D12-only until Vulkan dot port (V6) is verified.
		const bool allowAutoRdna2 = isRdna2 && (api == ActiveApi::D3D12);
		return ResolveEffectivePathInline(requested, vendorId, xmxReady, cudaReady, wmmaReady, portReady, dp4aPerfReady, allowAutoRdna2);
	}

	inline constexpr bool MenuPathDisabled(Path candidate, ActiveApi api,
		bool xmxDisabled, bool cudaDisabled, bool wmmaDisabled,
		VulkanDp4aPerfState vkDp4aState = VulkanDp4aPerfState::Unavailable) noexcept
	{
		const bool backendKnown = MenuShouldResolvePath(api);
		switch (candidate)
		{
		case Path::XmxPort:         return false;
		case Path::Cuda:            return cudaDisabled;
		case Path::Fallback:        return false;
		case Path::XmxNative:       return backendKnown && xmxDisabled;
		case Path::Wmma:            return wmmaDisabled;
		case Path::Dp4aPerformance:
			if (!backendKnown || api == ActiveApi::D3D12)
				return false;
			if (api == ActiveApi::Vulkan)
				return vkDp4aState == VulkanDp4aPerfState::Unavailable;
			return true;
		default:                    return false;
		}
	}

	enum class CudaSupport : int32_t
	{
		Unknown, // The startup probe hasn't looked at a GPU yet
		Supported,
		Unsupported,
	};

	inline std::atomic<CudaSupport> cudaSupport = CudaSupport::Unknown;

	enum class XmxSupport : int32_t
	{
		Unknown, // The startup probe hasn't looked at a GPU yet
		Supported, // XeFG picks its own XMX network on this GPU
		Unsupported,
	};

	inline std::atomic<XmxSupport> xmxSupport = XmxSupport::Unknown;

	enum class WmmaSupport : int32_t
	{
		Unknown, // The startup probe hasn't looked at a GPU yet
		Supported, // AMD WMMA INT8 or Vulkan VK_KHR_cooperative_matrix INT8 is available on this GPU
		Unsupported,
	};

	inline std::atomic<WmmaSupport> wmmaSupport = WmmaSupport::Unknown;
	inline std::atomic<uint32_t> gpuVendorId{ 0 };
	inline std::atomic<int32_t> fallbackFromPath{ -1 };
	inline std::atomic<int32_t> fallbackToPath{ -1 };

	inline void RecordPathFallback(Path requested, Path resolved) noexcept
	{
		if (requested != resolved)
		{
			fallbackFromPath.store(static_cast<int32_t>(requested), std::memory_order_relaxed);
			fallbackToPath.store(static_cast<int32_t>(resolved), std::memory_order_relaxed);
		}
	}

	inline void ClearPathFallback() noexcept
	{
		fallbackFromPath.store(-1, std::memory_order_relaxed);
		fallbackToPath.store(-1, std::memory_order_relaxed);
	}

	// Which network is running
	enum class Network : int32_t
	{
		Unknown,
		XmxNative, // XeFG's own XMX network (17)
		XmxPort,
		Cuda,
		Wmma, // Ported XMX model (16) accelerated with WMMA INT8
		Fallback, // DP4a model 18, the ported model isn't available
		Dp4aPerformance, // Model 18 with ShareFlows + FlowUp + Padded Splat (NO matrix cores)
	};

	// One real frame of the frame generator that ran last
	struct Status
	{
		uint32_t width = 0;
		uint32_t height = 0;
		uint32_t generatedFrames = 0; // between two real frames
		bool hudless = false;
		int32_t hudTier = 0; // HudTier::ActiveTier (0=Interpolated, 1=Native, 2=Diff-Comp, 3=Hybrid)
		Network network = Network::Unknown;
		bool failed = false; // no XeFG context
		bool fp16 = false;   // 16-bit float (scRGB) back buffer that wasn't converted, XeFG only takes 8-bit and HDR10
		uint32_t requestedFrames = 0; // requested by game/Streamline before Adaptive VRAM guard clamp
		bool vramGuarded = false;     // Adaptive VRAM guard actively clamping MFG multiplier to 2x
		uint32_t vramUsageMiB = 0;    // local VRAM usage sampled by Adaptive VRAM guard
		uint32_t vramBudgetMiB = 0;   // local VRAM budget sampled by Adaptive VRAM guard
		int32_t toneMapActiveMode = 0; // 0 = Off, 1 = 1D LUT, 2 = 3D Bilateral Grid
		bool profilerActive = false;   // true when opt-in GPU profiler has valid readings
		float totalGpuMs = 0.0f;       // smoothed total Evaluate GPU time (ms)
		float interpGpuMs = 0.0f;      // smoothed XeFG interpolation GPU time (ms)
		float hudGpuMs = 0.0f;         // smoothed HUD / Tone-Map Match GPU time (ms)
		bool cadenceActive = false;    // true when downstream-wait-filtered base cadence has valid readings
		float baseFrameMs = 0.0f;      // smoothed base-frame interval excluding downstream waits (ms)
		float baseFps = 0.0f;          // smoothed base-frame rate derived from baseFrameMs
	};

	inline std::atomic_bool halfInputsUsable{ false };
	inline std::atomic<uint64_t> hudTabDrawnAtMs{ 0 };
	inline std::atomic<uint64_t> hdr16AtMs{ 0 }; // the last frame whose 16-bit HDR was converted for XeFG and back (Hdr16.h)

	void NoteTabDrawn() noexcept;
	// True only while the OptiScaler menu tab was drawn recently (Timing::Wanted);
	// used strictly for HUD GPU profiler, never for coopmat_layer_us or offline telemetry.
	bool HudTimingWanted() noexcept;

	void Report(const Status& status);
	void CheckNgxOtaOverrideOnce() noexcept;

	// Games whose Streamline HUDLess buffer differs from Backbuffer across the 3D scene (post-process/tone-map mismatch),
	// causing XeFG's XEFGD_UI_MODE_BACKBUFFER_HUDLESS UI extractor to overwrite interpolated frames with the real backbuffer.
	bool IsKnownBrokenHudlessGame() noexcept;
	void ApplyBrokenHudlessQuirkOnce() noexcept;
	// Whether the picture without interface is the game's own, given to nvngx, by OptiScaler's settings and the matrices that came with it
	bool HudlessFromNvngx(const void* clipToPrevious, const void* previousToClip) noexcept;

	// Applies option-modifying XEFG_* environment variable overrides (env > OptiScaler.ini > Auto).
	// Safe to call from both OptiPluginInit and standalone NGX Init entry points.
	void ApplyEnvOverrides() noexcept;
} // namespace Plugin
