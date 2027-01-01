#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
// W1d: D3D12 OpticalCompose runtime (skips 4 warp image writes via ExecuteIndirect)
// + DX-C/DX-D: ColumnSplat (D12SplatClear / D12SplatInverted / D12SplatStandard / D12MotionMapColumns)
//   and Sharper motion (D12SharpQuads).

#include "OpticalD3d12Policy.h"
#include "D3d12ColumnPolicy.h"
#include "../HudTierPolicy.h"

#include <cstdint>
#include <filesystem>
#include <string>

#if defined(_WIN32) || defined(XEFG_LINUX_SYNTAX_CHECK)
#include <d3d12.h>
#include "../XeFG.h"
#include "Wmma/MfgUNetChainRuntime.h"
#endif

namespace xefg_optical_d3d12
{
	struct Status
	{
		bool enabled = false;
		bool active = false;
		bool compiling = false;
		bool probeActive = false;
		bool measureSuspended = false;
		uint64_t warps = 0;
		uint64_t committed = 0;
		uint64_t abandoned = 0;
		uint64_t quads = 0;
		uint64_t hdr = 0;
		std::string reason = "off_in_menu";
		std::string lastReason = "none";

		uint32_t warpProgram = 0;    // XeFG's warp, by its number in the Vulkan model set
		std::string stockWarpReason; // why that one runs, empty if this mod's do
		bool onlyForCleanerUi = false; // its own option is off
		bool heldBack = false;         // and Cleaner UI has nothing to do: XeFG's own passes run

		// DX-C: ColumnSplat (D3D12)
		bool columnSplatEnabled = false;
		bool columnSplatActive = false;
		bool columnSplatLearning = false;
		bool columnSplatCompiling = false;
		bool columnSplatUsable = false; // independent of M1 suspend flag (Spec §7.1)
		bool columnSplatMeasureSuspended = false;
		uint64_t columnSplatColumns = 0;
		uint64_t columnSplatStock = 0;
		uint64_t columnSplatBoth = 0;
		std::string columnSplatReason = "off";

		// DX-D: Sharper motion (D3D12)
		bool sharpMotionEnabled = false;
		bool sharpMotionActive = false;
		bool sharpMotionUsable = false; // independent of M1 suspend flag (Spec §7.1)
		bool sharpMotionMeasureSuspended = false;
		uint64_t sharpMotionColumns = 0;
		uint64_t sharpMotionPlain = 0;
		std::string sharpMotionReason = "off";

		// DX-F1/F2: Tier 4 Cleaner UI (D3D12)
		bool cleanerUiEnabled = false;
		bool cleanerUiActive = false;
		bool cleanerUiCompiling = false;
		bool cleanerUiUsable = false; // independent of M1 suspend flag (Spec §7.1)
		bool cleanerUiLayerActive = false;
		bool cleanerUiMeasureSuspended = false;
		uint64_t cleanerUiFrames = 0;
		uint64_t cleanerUiLayerFrames = 0;
		float cleanerUiLastHudPct = 0.0f;
		float cleanerUiLastDragPct = 0.0f;
		float cleanerUiLastLayerPct = 0.0f;
		std::string cleanerUiReason = "off";
		bool cleanerUiByPicture = false; // it can go by the game's pictures without interface, once it's usable
		HudTier::CleanerUiBy cleanerUiBy = HudTier::CleanerUiBy::Itself; // and whether the last composition did
		bool cleanerUiJudges = false; // it's still for Cleaner UI to say whether those are of use (HudColorsLink::Judges)
		bool cleanerUiCanFeed = false; // the next pair's pictures without interface can go to XeFG in place of the shown ones

		// DX-W: compositions in waves of 32 (RDNA 2)
		bool composeWave32Enabled = false;
		bool composeWave32Usable = false; // the last composition had one; independent of M1 suspend flag (Spec §7.1)
		uint64_t composeWave32Commits = 0;
		std::string composeWave32Reason = "disabled";

		uint64_t composedIntoOutput = 0; // compositions that wrote the game's picture (OfferOutput)
	};

	using LogFunction = void (*)(const char* stage, const std::string& fields) noexcept;
	void SetLog(LogFunction log) noexcept;

	// Initialize at startup/device discovery with delta_fg directory, crash latch directory, and menu settings.
	// Evaluates the 8-step device gate, loads/verifies D12*.dxil, and conditionally installs descriptor hooks.
	// iniCleanerUiRequested: Cleaner UI may run, so the composition that it goes in is on even without iniEnabled.
	void Configure(
		bool iniEnabled,
		bool isVulkanRoute,
		const std::filesystem::path& deltaFgDir,
		const std::filesystem::path& latchDir,
		bool iniColumnSplat = false,
		bool iniSharpMotion = false,
		bool iniCleanerUiRequested = false,
		bool iniCleanerUiLayer = true,
		bool iniComposeWave32 = false) noexcept;

	Status GetStatus() noexcept;
	bool IsEnabledOrProbe() noexcept;
	bool NeedsColumnSplat() noexcept;
	bool WantsColumnSplat() noexcept; // Faster motion splat by itself, not for Sharper motion

	// M1 per-feature measurement suspend toggles (latched at BeginExecute on real-frame boundaries only).
	void SetMeasureSuspended(bool suspended) noexcept;
	bool IsMeasureSuspended() noexcept;
	// XeFG's debug lines are drawn by its own last pass only, so from the next pair on it's that one that runs
	void SetDebugLines(bool on) noexcept;
	void SetColumnSplatMeasureSuspended(bool suspended) noexcept;
	bool IsColumnSplatMeasureSuspended() noexcept;
	void SetSharpMotionMeasureSuspended(bool suspended) noexcept;
	bool IsSharpMotionMeasureSuspended() noexcept;
	// Spec §7.1: when measuring optical_compose_d3d12 or rewritten_warp, disable SharpMotion on BOTH blocks.
	void SetForceDisableSharpForMeasure(bool forceDisable) noexcept;
	void SetCleanerUiMeasureSuspended(bool suspended) noexcept;
	bool IsCleanerUiMeasureSuspended() noexcept;
	void SetForceDisableCleanerUiForMeasure(bool forceDisable) noexcept;
	void SetComposeWave32MeasureSuspended(bool suspended) noexcept;
	void SetIntoOutputMeasureSuspended(bool suspended) noexcept;
	// Trigger lazy Tier 4 PSO compile where HudTier::Decision::wantsCleanerUi says that it's needed
	void EnsureCleanerUiPsosStarted() noexcept;
	// Whether it is so for the frames that come next (latched at BeginExecute on real-frame boundaries only). A composition that is on
	// for Cleaner UI alone leaves XeFG's passes as they are where it isn't
	void SetCleanerUiNeedsComposition(bool needs) noexcept;
	struct CleanerUiStatsSample
	{
		uint32_t realPair = 0;
		bool consecutivePair = false;
		uint32_t hudTiles = 0;
		uint32_t dragTiles = 0;
		uint32_t totalTiles = 0;
		uint32_t movingTiles = 0;
		uint32_t layerTiles = 0;
	};

	// Pop one completed GPU tile-stats sample for HudTier::StateMachine::FeedCleanerUiStats.
	bool ConsumeCleanerUiStats(CleanerUiStatsSample& out) noexcept;

	// Clean shutdown: clears crash latch if no device-lost occurred.
	void OnCleanShutdown(bool deviceLost = false) noexcept;

#if defined(_WIN32) || defined(XEFG_LINUX_SYNTAX_CHECK)
	struct CmdListCallbacks
	{
		void (STDMETHODCALLTYPE* setRootSig)(ID3D12GraphicsCommandList*, ID3D12RootSignature*) = nullptr;
		void (STDMETHODCALLTYPE* setPso)(ID3D12GraphicsCommandList*, ID3D12PipelineState*) = nullptr;
		void (STDMETHODCALLTYPE* setRootTable)(ID3D12GraphicsCommandList*, UINT, D3D12_GPU_DESCRIPTOR_HANDLE) = nullptr;
		void (STDMETHODCALLTYPE* setRootConsts)(ID3D12GraphicsCommandList*, UINT, UINT, const void*, UINT) = nullptr;
		void (STDMETHODCALLTYPE* setRootCbv)(ID3D12GraphicsCommandList*, UINT, D3D12_GPU_VIRTUAL_ADDRESS) = nullptr;
		void (STDMETHODCALLTYPE* setRootSrv)(ID3D12GraphicsCommandList*, UINT, D3D12_GPU_VIRTUAL_ADDRESS) = nullptr;
		void (STDMETHODCALLTYPE* setRootUav)(ID3D12GraphicsCommandList*, UINT, D3D12_GPU_VIRTUAL_ADDRESS) = nullptr;
		void (STDMETHODCALLTYPE* resourceBarrier)(ID3D12GraphicsCommandList*, UINT, const D3D12_RESOURCE_BARRIER*) = nullptr;
		void (STDMETHODCALLTYPE* dispatch)(ID3D12GraphicsCommandList*, UINT, UINT, UINT) = nullptr;
		void (STDMETHODCALLTYPE* executeIndirect)(ID3D12GraphicsCommandList*, ID3D12CommandSignature*, UINT, ID3D12Resource*, UINT64, ID3D12Resource*, UINT64) = nullptr;
		void (STDMETHODCALLTYPE* copyBufferRegion)(ID3D12GraphicsCommandList*, ID3D12Resource*, UINT64, ID3D12Resource*, UINT64, UINT64) = nullptr;
		void (STDMETHODCALLTYPE* copyTextureRegion)(ID3D12GraphicsCommandList*, const D3D12_TEXTURE_COPY_LOCATION*, UINT, UINT, UINT, const D3D12_TEXTURE_COPY_LOCATION*, const D3D12_BOX*) = nullptr;
	};

	// Bind device once device is known: evaluates SM 6.4 / wave32 / AMD vendor, installs descriptor hooks if enabled/probe,
	// creates CommandSignature, and starts async worker PSO build.
	void InitForDevice(ID3D12Device* device) noexcept;

	// Tag provider compute PSOs on create (even if W1b replaced 4d0dee8a).
	void TagProviderComputePso(ID3D12PipelineState* pso, const void* bytecode, SIZE_T bytecodeBytes) noexcept;

	// True for XeFG's warp, composition, and splat PSOs, tagged above.
	bool IsTaggedPso(ID3D12PipelineState* pso) noexcept;
	bool IsCompositionPso(ID3D12PipelineState* pso) noexcept;

	// Between the warp and the composition: whether the latter will most likely be the one by quads and nothing else, which can go with the U-Net's last step
	// (Aco/AcoCompose.h). For model 16, without Cleaner UI, Sharper motion and the interface shown
	bool ComposesPlainly() noexcept;

	// Returns true while W1d is creating its own internal PSOs so mod hooks ignore them.
	bool IsInternalPsoCreation() noexcept;

	void BeginExecute(
		void* contextKey,
		ID3D12Device* device,
		ID3D12GraphicsCommandList* list,
		ID3D12DescriptorHeap* fallbackHeap,
		uint32_t frameIndex,
		uint64_t completedFence,
		const char* routeName,
		uint32_t realPair = 0u,
		bool pairReset = false,
		bool runCleanerUi = false,
		bool runCleanerUiProbe = false,
		bool cleanerUiLayer = true) noexcept;

	// Whether those pictures have other colors than the shown ones, for whoever learns and adapts them (src/HudlessMatch.h)
	OpticalD3d12Policy::HudColorsLink& CleanerUiColors() noexcept;

	// Cleaner UI by the game's picture without interface compares it pixel by pixel with the shown one: whether either is whole, of the output's
	// size and of a format that it reads
	bool IsCleanerUiPicture(const xefgd_resource_t& picture, uint32_t width, uint32_t height) noexcept;

	// The game's pictures without interface for the pair of real frames that the next Execute is between, the older one's and the newer one's, in
	// NON_PIXEL_SHADER_RESOURCE, or none. Cleaner UI finds the interface by them as soon as it knows that they are of use, and by itself without
	// them. They are the caller's: none again after it (ExecuteGuard)
	// olderShown, newerShown: XeFG has these pictures in place of the shown ones, which only this mod's compositions get then (Status's
	// cleanerUiCanFeed). An output that isn't one of them, by Status's committed, has no interface
	// byAlpha: they aren't the game's, but made of the shown ones' alphas (src/HudByAlpha.h)
	void SetCleanerUiPictures(ID3D12Resource* older, ID3D12Resource* newer, ID3D12Resource* olderShown = nullptr,
		ID3D12Resource* newerShown = nullptr, bool byAlpha = false) noexcept;

	// The game's picture for the frame of this thread's next Execute, in UNORDERED_ACCESS, or none. XeFG doesn't know of it: a composition of this
	// mod's writes it in place of XeFG's output, and TakeOutputWritten says so afterwards. Where it doesn't, XeFG's output has the frame. The caller
	// makes sure that the two are alike and that nothing reads it (xefg_mfg_outputs::CheckGameOutput)
	void OfferOutput(ID3D12Resource* output) noexcept;
	bool TakeOutputWritten() noexcept;

	void EndExecute(ID3D12GraphicsCommandList* list, bool succeeded, uint64_t completedFence, uint64_t signalFence) noexcept;
	void OnSetDescriptorHeap(ID3D12GraphicsCommandList* list, ID3D12DescriptorHeap* cbvSrvUavHeap) noexcept;
	void OnResourceBarrier(ID3D12GraphicsCommandList* list, UINT numBarriers, const D3D12_RESOURCE_BARRIER* barriers) noexcept;
	void OnResetOrClearOrBundle(ID3D12GraphicsCommandList* list) noexcept;

	// DX-C (§4.2): intercepts ClearUnorderedAccessViewUint on XeFG's splat buffer when ColumnSplat is active.
	// Returns true if replaced via ExecuteIndirect (D12SplatClear).
	bool OnClearUnorderedAccessViewUint(
		ID3D12GraphicsCommandList* list,
		const CmdListCallbacks& cb,
		ID3D12PipelineState* currentPso,
		const xefg_unet_chain::ComputeRootState& hostRootState,
		D3D12_GPU_DESCRIPTOR_HANDLE viewGpuHandleInCurrentHeap,
		D3D12_CPU_DESCRIPTOR_HANDLE viewCpuHandle,
		ID3D12Resource* pResource,
		const UINT values[4],
		UINT numRects,
		const D3D12_RECT* pRects) noexcept;

	// Returns true if W1d emitted the dispatch (splat ExecuteIndirect, warp ExecuteIndirect, or new composition).
	bool OnDispatch(
		ID3D12GraphicsCommandList* list,
		const CmdListCallbacks& cb,
		ID3D12PipelineState* currentPso,
		const xefg_unet_chain::ComputeRootState& hostRootState,
		UINT x, UINT y, UINT z,
		bool paddedSplatActive = false) noexcept;
#endif
} // namespace xefg_optical_d3d12
