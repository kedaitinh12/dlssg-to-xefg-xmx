#pragma once

#include "Log.h"
#include "NGX.h"
#include "XeFgEnabler.h"
#include "XeFG.h"
#include "CadenceDiagnostics.h"
#include "HudTierPolicy.h"
#include "EvalDiagnosticsPolicy.h"
#include "FgResetPolicy.h"
#include "FineFlow.h"
#include "GamePause.h"
#include "ContextLifecycle.h"
#include "DriverOptimize.h"
#include "LastView.h"
#include "Timing/CardPolicy.h"
#include "Timing/CardHolders.h"
#include "Timing/CardSensors.h"
#include "Timing/GpuProfiler.h"
#include "GameReadsDonePolicy.h"
#include "InitTimingPolicy.h"
#include "Timing/MfgCopiesPolicy.h"
#include "Timing/MfgOutputsPolicy.h"
#include "HudTierPass.h"
#include "HudByAlpha.h"
#include "CleanTrails.h"
#include "HudPanels.h"
#include "CameraRows.h"
#include "SceneCut.h"
#include "SkipHint.h"
#include "StepWatch.h"
#include "HudlessMatch.h"
#include "hudless/FindHudless.h"
#include "vulkan/VulkanPolicy.h"
#include "Util.h"
#include "MfgPort/OpticalD3d12Policy.h"
#include "MfgPort/WaveMatrix.h"
#include "XmxUploads.h"
#include "xmx/XmxPasses.h"
#include "Hdr16.h"
#include "LensInputs.h"

#include <dxgi1_4.h>
#include <wrl/client.h>

#include <memory>

using Microsoft::WRL::ComPtr;

// One DLSSG feature instance, driving one XeFG context
struct ParkedContextEntry;

class FrameGenerator
{
public:
	// 6x
	static constexpr uint32_t MaxFrames = 5;

	explicit FrameGenerator(ID3D12Device* device, bool vkd3dInterop = false);
	~FrameGenerator();

	// Called once per generated frame, DLSSG.MultiFrameIndex 1 starts a new real frame. XeFG gets 16-bit HDR as HDR10 (Hdr16.h)
	NGXResult EvaluateFrame(ID3D12GraphicsCommandList* cmdList, const NGXParameter& params);
	// Whether the last EvaluateFrame() leaves its frame to be written after the list that it was given: by the WMMA bridge or on Intel's own queue
	bool TakeOutputsLater() noexcept { return std::exchange(outputsLater, false); }
	// The same for a back buffer with colors XeFG takes
	NGXResult Evaluate(ID3D12GraphicsCommandList* cmdList, const NGXParameter& params);
	std::vector<std::shared_ptr<DeferredDestroy::FenceSignal>> ActiveGpuSignals() const;

	// Probes XeFG's own XMX network and the CUDA tensor-core route once, as soon as a device is available. Fills
	// Plugin::xmxSupport and Plugin::cudaSupport so the menu can disable paths that would fail before the first FG
	// context. Called from NGX's Init and, as a fallback, from CreateContext.
	static void ProbeSupport(ID3D12Device* device);
	static void QueryCurrentD3D12PathAndModel(int32_t& outEffectivePath, int32_t& outModel) noexcept;
	// Whether the frames come, or will come again, from the WMMA bridge to Vulkan. It makes a picture's frames in one batch of even steps, a
	// frame with DLSSG.InterpolationTime goes past it
	static bool OnWmmaBridge() noexcept;
	static void EnsureLegacyWmmaBridgeFallback(ID3D12Device* d3dDevice) noexcept;
	bool IsVkd3dInterop() const noexcept { return vkd3dInterop; }
	// ParkedContextEntry (FrameGenerator.cpp) holds a retired generator's Context for reuse
	friend struct ::ParkedContextEntry;
	bool TryParkContext() noexcept;
	static void SweepParkedContext(uint64_t nowMs) noexcept;
	static bool HasParkedContext() noexcept;
	static void DropParkedContext(const char* reason) noexcept;
	static void RecordOverlayUnwrapped(const char* wrapper) noexcept;
	static void LogOverlayExit() noexcept;
	static void RecordXeFgLoadTicks(int64_t ticks) noexcept;
	static void RecordWmmaDeferredTicks(int64_t ticks) noexcept;

private:
	bool outputsLater = false;
	// What the context was created for, it's recreated when any of it changes
	struct Settings
	{
		uint32_t width = 0;
		uint32_t height = 0;
		DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
		uint32_t initFlags = 0;
		uint32_t uiMode = XEFGD_UI_MODE_AUTO;
		int32_t model = 0;
		bool softwareUnjitterMvecs = false;
		bool mvEdgeFixActive = false;
		bool useWmmaBridge = false;

		bool operator==(const Settings&) const = default;
	};

	// Copies of a real frame's inputs, XeFG reads them after the game moved on
	struct Frame
	{
		ComPtr<ID3D12Resource> backbuffer;
		ComPtr<ID3D12Resource> hudless;
		ID3D12Resource* matchedHudless = nullptr; // non-owning ping-pong texture owned by HudTierPass (Tier 4 only)
		ComPtr<ID3D12Resource> depth;
		ComPtr<ID3D12Resource> spareDepth;  // provkey.1: alternating depth format cache (Dying Light 2 / The Beast)
		ComPtr<ID3D12Resource> depthScratch;
		ComPtr<ID3D12Resource> mvecs;
		ComPtr<ID3D12Resource> spareMotion; // provkey.1: alternating motion format cache
		xefgd_frame_t data{};
		VulkanPolicy::Subrect2D outputInterpolatedSubrect{};
		bool halved = false;
		bool padSplat = false;
		bool rawHudRecheckRecorded = false;
		bool hudlessWhole = false; // Cleaner UI can go by it
		ComPtr<ID3D12Resource> alphaHudless; // the game gives none, and this one is made of the shown picture's alpha (HudByAlpha)
		ComPtr<ID3D12Resource> adaptedHudless; // and it has other colors than the shown one: this one goes in its place (HudlessMatch)
		HudPanels::Output panels; // vectors and depth with the panels that slide (HudPanels)
		bool cutLooked = false;   // for a cut between this one and the one before (SceneCut)
		bool trails = false;      // the frames between this one and the one before get what only one of the two has (CleanTrails)
		bool valid = false;
	};

	struct Context
	{
		xefgd_handle_t handle = nullptr;
		ComPtr<ID3D12Resource> outputs[MaxFrames];
		xefgd_2d_t outputBases[MaxFrames]{};
		FineFlow::OfPair flowSize;

		// 3-slot ring so CaptureList can capture frame N+1 while pair (N-1, N) is still executing on the FG queue
		static constexpr uint32_t kFrameSlots = game_reads_done::kFrameSlotCount;
		Frame frames[kFrameSlots];
		uint32_t current = 0;
		uint32_t PrevIndex() const noexcept { return game_reads_done::PrevFrameSlot(current); }
		uint32_t AdvanceSlot() noexcept { current = game_reads_done::NextFrameSlot(current); return current; }

		// XeFG's own XMX network only: its constants' way to the GPU
		std::unique_ptr<XmxUploads::Context> uploads;
		// The same network: the mod's passes in it, and the number of the pair at hand for them
		std::unique_ptr<XmxPasses::Context> passes;
		uint64_t passesPair = 0;

		// The previous and the current real frame can be interpolated
		bool pairValid = false;
		// Armed when EnableInterp=0 invalidates buffered frames; triggers an internal reset on the next captured frame
		bool resumeReset = false;
		FgResetPolicy::Tracker resetLogTracker;
		FgResetPolicy::GameResetStormDetector resetStormDetector;
		uint32_t batchGeneratedThrough = 0;
		bool directOutput = false;
		// C1 (v17r117): MFG direct-write to game output at frameIndex == 1.
		// Held alive with AddRef and fence-deferred release across the entire pair.
		ComPtr<ID3D12Resource> mfgDirectOut0;
		ID3D12Resource* mfgDirectArray[MaxFrames]{};
		bool mfgDirectPair = false;
		const char* mfgDirectReason = "none";
		// C1b (Delta-FG build 31): track published MFG pair count and expected next frameIndex
		// so mid-pair resets, multiplier changes, or out-of-order indices invalidate the pair cleanly.
		uint32_t mfgPublishedCount = 0;
		uint32_t mfgNextIndex = 0;
		// DLSSG.Reset as given to the pair's first evaluation: the same reset repeated on the later evaluations of
		// that pair (or a game that sends Reset every frame) is not a mid-pair reset.
		bool mfgPairStartReset = false;
		void ClearMfgDirectPair();
		// Step 1 (v17r120): shared game-reads-done state for OptiScaler InputsCaptured and future O1 overlap.
		bool gameReadsDoneSet = false;
		uint64_t gameReadsDoneGen = 0;
		const char* gameReadsDoneReason = "none";
		bool lastUsedIntelBridge = false;
		VulkanPolicy::Subrect2D outputInterpolatedSubrect{};
		bool hasOutputInterpolatedSubrect = false;
		bool hudlessMismatchLogged = false;
		// Tracks whether cached frame/output copies were allocated with D3D12_HEAP_FLAG_SHARED for Vulkan WMMA
		bool sharedTexturesMode = false;
		// Set if D3D12 XeFG::Execute fallback wrote to shared textures during async Vulkan bridge init
		bool wmmaFallbackTouchedShared = false;
		// XEFG_WMMA_KEEP_PREREFRESH=1: pin pre-refresh shared textures until context teardown (released with ActiveGpuSignals)
		std::vector<ComPtr<ID3D12Resource>> pinnedPreRefresh;

		// Camera Cut & Teleport Detector + GhostBuster state (prevents smearing/ghosting on cuts, snaps, FOV jumps)
		float prevCameraPos[3]{};
		float prevCameraFwd[3]{};
		float prevCameraFov = 0.0f;
		bool hasPrevCamera = false;
		LastView lastView; // for a frame that comes without its camera
		bool cameraMoved = false; // ever: some games give one that never does
		bool hasPrevFov = false;
		// Cooldown window (kQuiet) preventing back-to-back synthetic CameraCut/GhostBuster resets on flashes/shake
		uint32_t syntheticResetQuietFrames = 0;
		// Adaptive camera displacement scale (prevents meter-threshold false positives in UE cm-scale games)
		XeFgEnabler::CameraMotionScale cameraMotionScale;
		XeFgEnabler::CameraTurnGuard cameraTurnGuard;

		// UI / HUD-less transition cooldown (DLSS Enabler XeFG: skip 10 real frames on state toggle)
		uint32_t uiTransitionCooldown = 0;
		bool hasPrevRawHudless = false;
		bool prevRawHudless = false;

		// Long-pause / Alt+Tab history reset (NSS-OFG): resets history if real-frame gap exceeds 500 ms
		uint64_t lastRealFrameTickMs = 0;
		// Throttles Tier 1 Native HudDiffGuardCS to 1/16 real frames after initial 8-frame probe (>93% less GPU cost)
		uint64_t hudDiffGuardFrameCounter = 0;

		// Stall circuit breaker & device-loss latch (f5low-fg ROBUSTNESS):
		// - Real D3D12 DEVICE_REMOVED latches pass-through permanently until feature/device recreation.
		// - Transient stalls recover only after >= 8 evaluations AND >= 300 ms since the last failure.
		uint32_t consecutiveExecuteFailures = 0;
		uint32_t stallCooldownEvaluations = 0;
		uint64_t stallCooldownUntilMs = 0;
		bool deviceLostLatched = false;
		// Max interpolated frames passed to XeFG::Init for this context (3 for Intel native XMX by default, 5 otherwise)
		uint32_t maxInterpolatedFrames = MaxFrames;
		// Active model ID read back from libxess_fg.dll after XeFG::Init()
		int32_t activeModel = 0;
		// Monotonic generation bumped on context create, history reset, or Execute failure to invalidate ShareFlows.
		uint64_t shareFlowsGeneration = 1;
		// Set once per context when a foreign overlay/ReShade command-list wrapper is conditionally unwrapped
		bool loggedCmdListUnwrap = false;
		// Set once per context after logging the first D3D12 XeFG::Execute dispatch diagnostics
		bool loggedFirstExecute = false;
		// Set once per context after logging input dimensions + padSplat/smallInputs diagnostics (v17r74)
		bool loggedSplatInputs = false;
		bool loggedSplatInputsReady = false;
		// Set once per context after logging mv_edge_fix active/skipped diagnostics (v17r77)
		bool loggedMvEdgeFix = false;
		uint32_t loggedMvEdgeFixMode = 0;
		// Set when retired via DeferredDestroy upon context replacement so ~Context() does not reset the new live bridge
		bool retiredForReplacement = false;
		// Assigned ONLY after XeFG::CreateContext() and XeFG::Init() succeed; 0 means unowned/failed init.
		uint64_t generation = 0;
		ContextReuseKey reuseKey{};

		~Context();
	};

	enum class InterpolateResult
	{
		Interpolated,
		NoContext,   // XeFG context not created yet
		MissingPair, // no valid prev/curr pair yet
		Warning,     // XeFG Execute returned a non-fatal warning (> 0)
		Cooldown,    // stall cooldown, device-lost pass-through, or VRAM/exit clamp
		Failed,
	};

	struct HalfPass
	{
		static constexpr uint32_t Sets = 8;
		ComPtr<ID3D12RootSignature> rootSignature;
		ComPtr<ID3D12PipelineState> pipeline;
		ComPtr<ID3D12DescriptorHeap> heap;
		uint32_t next = 0;
		bool failed = false;
	};

	bool HalfUsable(ID3D12Resource* depth, ID3D12Resource* mvecs,
		const xefgd_resource_t& backBufferSub, const xefgd_resource_t& depthSub, const xefgd_resource_t& mvecSub);
	// Depth and motion vectors at the size of result, which is at least half of the depth's
	bool CaptureHalf(ID3D12GraphicsCommandList* cmdList, ID3D12Resource* depth, ID3D12Resource* mvecs,
		xefgd_2d_t result, const xefgd_resource_t& depthSub, const xefgd_resource_t& mvecSub, bool depthInverted, bool shared, Frame& frame);
	struct DepthResamplePass
	{
		static constexpr uint32_t Sets = 8;
		ComPtr<ID3D12RootSignature> rootSignature;
		ComPtr<ID3D12PipelineState> pipeline;
		ComPtr<ID3D12DescriptorHeap> heap;
		uint32_t next = 0;
		bool failed = false;
	};
	bool ResampleDepthToMvSize(ID3D12GraphicsCommandList* cmdList, ID3D12Resource* depth,
		const xefgd_resource_t& depthSub, const xefgd_resource_t& mvSub,
		const D3D12_RESOURCE_DESC& mvDesc, bool wantShared, Frame& frame);
	bool CreateContext();
	bool CreateContextWithRoom(); // on a thread of its own where the game's has too little stack for it
	bool PollVramGuard(uint32_t requestedCount) noexcept;
	void WatchMemory() noexcept; // the game's on the card, and what Windows has left for programs, for the log
	bool CaptureRealFrame(ID3D12GraphicsCommandList* cmdList, const NGXParameter& params,
		ID3D12GraphicsCommandList* captureList = nullptr,
		ID3D12Resource* batchedOutputReal = nullptr,
		bool* outBatchedOutputRealDone = nullptr);
	InterpolateResult Interpolate(ID3D12GraphicsCommandList* cmdList, ID3D12Resource* output,
		D3D12_RESOURCE_DESC outputDesc, uint32_t frameIndex, uint32_t frameCount,
		float interpolationTime = 0.0f, bool callerRecording = false,
		ID3D12Resource* outputReal = nullptr, ID3D12Resource* backbuffer = nullptr);

	ComPtr<ID3D12Device> device;
	bool vkd3dInterop = false;
	bool dp4aDotProbed = false;
	xefg_wave_matrix::ProbeResult waveMatrixProbe{};
	bool loggedNetworkPort = false;
	Log::DredWatchdog dredWatchdog;
	int64_t dredArmedQpc = 0;
	int64_t hudPipelinesStartQpc = 0;
	int64_t hudPipelinesTicks = 0;
	Settings settings;
	VulkanPolicy::DepthPolarityLatch depthPolarityLatch;
	std::shared_ptr<Context> context;
	bool createFailed = false; // retried when the settings change
	// Two-phase non-blocking WMMA exit state (v17r12):
	bool wmmaExitPending = false;
	uint32_t exitWaitFrames = 0;      // Phase 1: Evaluate frames waited for D3D12/Vulkan quiescence before teardown
	uint64_t exitWaitStartMs = 0;     // Phase 1: GetTickCount64() start timestamp for mandatory 2s timeout
	uint32_t createDelayFrames = 0;   // Phase 2: additional Evaluate frames skipped after teardown before CreateContext
	uint32_t wmmaExitDiagRemaining = 0; // Diagnostic trace frames logged across/after WMMA exit
	bool portedModelInitFailed = false;
	bool hdrBootstrapped = false; // auto-fallback to DP4a model 18 if ported model 16 fails XeFG::Init (e.g. VKD3D-Proton)

	// The menu path last seen, and the route launches since the context or the path changed. A few generated frames
	// later they say whether the selected path really runs on tensor cores
	int32_t loggedPath = -1;
	int32_t loggedDp4aDegradedState = 0; // 0=normal, 1=latched, 2=fell_back
	uint64_t routeLaunches = 0;
	uint32_t routeFrames = 0;
	bool routeReported = false;
	enum class ActiveExecRoute : uint8_t { None, VulkanWmma, D3D12WmmaFallback, D3D12Dxil, D3D12Dot4, Cuda };
	ActiveExecRoute lastExecRoute = ActiveExecRoute::None;
	ActiveExecRoute currentExecRoute = ActiveExecRoute::None;
	const char* currentExecRouteReason = "";

	// Adaptive VRAM Guard: cached IDXGIAdapter3 + step-down hysteresis state (zero per-frame factory overhead)
	ComPtr<IDXGIAdapter3> vramAdapter;
	bool vramAdapterChecked = false;
	VulkanPolicy::VramGuardState vramGuard;
	VulkanPolicy::FrontBudget frontBudget;
	uint32_t vramPollCounter = 0;
	xefg_card::SpillWatch movedOff;
	xefg_card::PromiseWatch promised;
	xefg_card::Sensors memoryWatch;
	uint64_t movedOffAnswers = 0u; // of memoryWatch, that were looked at
	bool movedOffAnew = false; // that look has found some, and the guard hasn't heard of it
	uint32_t vramClampHoldFrames = 0;
	uint32_t idleOffFrames = 0;

	// 3-Tier Adaptive HUD Protection (persists across XeFG context recreations when tier changes)
	HudTier::StateMachine hudTierState;
	HudTier::SteadyInput hudlessSteady;
	HudTier::OnlyByPicture onlyByHudless;
	uint32_t cleanerUiRealPair = 0;
	OpticalD3d12Policy::HudBareWait cleanerUiWait;
	HudlessMatch hudlessMatch;
	HudByAlpha hudByAlpha;
	HudPanels hudPanels;
	SceneCut sceneCut;
	CameraRows cameraRows; // whether the game's camera is its picture's
	// Tells the caller that a frame is only the real one again, or with cut, that it is if the GPU found a cut (SkipHint.h)
	void TellSkip(ID3D12GraphicsCommandList* list, ID3D12Resource* buffer, bool skip, bool cut) noexcept;
	skip_hint::Marked skipMarks;
	bool skipTold = false, skipUnable = false; // in the log
	StepWatch stepWatch;
	CleanTrails cleanTrails;
	bool cleanerUiFeeds = false;   // XeFG has the pictures without interface in place of the shown ones in this pair
	bool interfaceMissing = false; // in what the last Execute made
	bool cleanerUiWaits = false; // for the other picture without interface of the pair
	HudTierPass hudTierPass;
	HalfPass halfPass;
	HalfPass halfUintPass; // for a depth of integers that are the bits of its floats
	HalfPass& HalfPassOf(ID3D12Resource* depth);
	DepthResamplePass depthResamplePass;
	HudTier::Decision hudDecision{};
	HudTier::ActiveTier loggedHudTier = HudTier::ActiveTier::Interpolated;
	bool hasLoggedHudTier = false;
	bool loggedHudOverlay = false;
	bool loggedHudOverlayBackbuffer = false;
	void LogPendingHudOverlayExit() noexcept;
	uint32_t vramUsageMiB = 0;
	uint32_t vramBudgetMiB = 0;
	VulkanPolicy::VramDriftTracker vramDrift;
	CadenceDiagnostics::Tracker cadenceTracker;
	struct InterpTimeWindowStats
	{
		uint32_t fiKey = 0;
		uint32_t dlssgKey = 0;
		uint32_t explicitZero = 0;
		uint32_t fractionalT = 0;
		uint32_t wmmaCustomT = 0;
		uint32_t wmmaVkFallback = 0;
		uint64_t prevFrameNs = 0;
		std::array<float, 320> dtMsSamples{};
		size_t dtSampleCount = 0;

		void ResetWindow() noexcept
		{
			fiKey = 0;
			dlssgKey = 0;
			explicitZero = 0;
			fractionalT = 0;
			wmmaCustomT = 0;
			wmmaVkFallback = 0;
			dtSampleCount = 0;
		}
	};
	InterpTimeWindowStats interpTimeStats{};
	uint64_t lastDownstreamWaitNs = 0;

	// Opt-in Per-Stage GPU Time Profiler (lazy-allocated ONLY when Plugin::options.gpuProfiler is enabled; 0% overhead when off)
	struct HudPassProfiler
	{
		static constexpr uint32_t kSlots = 4; // 4-slot ring prevents reading an in-flight GPU slot on 3+ frame DLSS-G pacer queues
		static constexpr uint32_t kQueriesPerSlot = 6; // [0]=start, [1]=afterCapture, [2]=beforeInterp, [3]=afterInterp, [4]=beforePostHud, [5]=end
		ComPtr<ID3D12QueryHeap> queryHeap;
		ComPtr<ID3D12Resource> readback;
		const uint64_t* mapped = nullptr;
		uint64_t freqHz = 0;
		uint32_t slot = 0;
		uint32_t framesRecorded = 0;
		bool slotValid[kSlots]{};
		uint64_t lastConsumedEnd[kSlots]{};
		bool initAttempted = false;
		bool ready = false;
		bool hasReading = false;
		float totalMs = 0.0f;
		float interpMs = 0.0f;
		float hudMs = 0.0f;

		~HudPassProfiler()
		{
			if (readback && mapped)
				readback->Unmap(0, nullptr);
		}

		bool EnsureReady(ID3D12Device* dev, uint64_t clock) noexcept; // clock: the ticks per second of the queue that runs the lists, 0 where it isn't known
		float PollAndAdvance() noexcept; // the generated frame's time, in ms, where a new one is there
		void Mark(ID3D12GraphicsCommandList* cmdList, uint32_t idx) noexcept;
		void ResolveSlot(ID3D12GraphicsCommandList* cmdList) noexcept;
	};
	HudPassProfiler hudPassProfiler;

	// Lets NVIDIA's driver finish the optimization of the generator's shaders (DriverOptimize.h). Whether the time they take is to be told in the log
	bool DriverOptimizes() noexcept;
	TimeChange driverOptimizeTime;

	// v17r38: wmma_gpu_bench for the D3D12 route (native WMMA / dot4 / DP4a), so native batch time can be compared
	// with the Vulkan bridge's wmma_gpu_bench. Times each XeFG::Execute on the command list it runs on; allocated only
	// when WmmaGpuBench / XEFG_WMMA_GPU_BENCH=1 is on and the bridge is not in use, so it costs nothing otherwise.
	struct NativeExecBench
	{
		static constexpr uint32_t kSlots = 8;     // read a batch back 8 real frames later (no fence on the game's queue)
		static constexpr uint32_t kMaxPairs = 6;  // up to 6 generated frames per real frame
		static constexpr uint32_t kQueriesPerSlot = kMaxPairs * 2;
		ComPtr<ID3D12QueryHeap> queryHeap;
		ComPtr<ID3D12Resource> readback;
		const uint64_t* mapped = nullptr;
		uint64_t freqHz = 0;
		D3D12_COMMAND_LIST_TYPE queueType = D3D12_COMMAND_LIST_TYPE_DIRECT;
		uint32_t slot = 0;
		uint32_t slotPairs[kSlots]{};
		uint32_t slotGen[kSlots]{};
		uint64_t lastConsumedEnd[kSlots]{};
		const char* slotRoute[kSlots]{};
		uint32_t activeGen = 0;
		bool initAttempted = false;
		bool ready = false;
		VulkanPolicy::GpuBenchWindow window;

		~NativeExecBench()
		{
			if (readback && mapped)
				readback->Unmap(0, nullptr);
		}

		bool EnsureReady(ID3D12Device* dev, D3D12_COMMAND_LIST_TYPE type) noexcept;
		// Called at frameIndex == 1: consumes the slot about to be reused, then makes it the current one.
		void BeginBatch(uint32_t genFrames, uint32_t renderW, uint32_t renderH, uint32_t outW, uint32_t outH) noexcept;
		void Mark(ID3D12GraphicsCommandList* cmdList, uint32_t pair, bool end) noexcept;
		void ResolvePair(ID3D12GraphicsCommandList* cmdList, uint32_t pair, const char* route) noexcept;
	};
	NativeExecBench nativeExecBench;
	xefg_ab::GpuProfiler abProfiler;
	uint64_t profilerRealFrameSeq = 0;
	bool abProfilerBeganThisPair = false;
	xefg_mfg_copies::MfgCopiesTracker mfgCopiesTracker;
	xefg_mfg_outputs::Log outputsLog;
	bool composedIntoOutput = false; // the frame of the last Interpolate is in the game's picture, by this mod's composition
	struct RealSourceRef
	{
		ID3D12Resource* resource = nullptr;
		D3D12_RESOURCE_STATES state = D3D12_RESOURCE_STATE_COMMON;
		bool redirected = false;
	};
	RealSourceRef RealSourceForLaterEval(uint32_t evalFrameIndex, ID3D12Resource* gameBackbuffer,
		bool capturedOnSeparateList = false) const noexcept;
	uint64_t nextGameReadsDoneGen = 0;
	bool pairGameReadsDoneSet = false;
	uint64_t pairGameReadsDoneGen = 0;
	bool pairGameReadsDoneDroppedLogged = false;
	const char* lastGameReadsDoneReason = nullptr;
	bool lastOverlapInterpEnabled = false;
	game_pause::Watch gamePause;
	// The queue that the lists of this feature go to, where the game's side names it (DLSSG.CmdQueue). The address is only for telling whether it's
	// another one than before: a queue isn't held, and not used past the evaluation that named it
	uintptr_t saidQueue = 0u;
	uint64_t saidQueueClock = 0u; // its ticks per second
	ID3D12CommandQueue* TakeSaidQueue(ID3D12GraphicsCommandList* cmdList, const NGXParameter& params) noexcept;
	uint32_t lastOverlapMultiCount = 0u;
	game_reads_done::SummaryTracker gameReadsDoneTracker;
	struct MfgCopiesVerifier
	{
		ComPtr<ID3D12Resource> tileBuf1;
		ComPtr<ID3D12Resource> tileBuf2;
		uint64_t allocatedBytes = 0;
		D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprint{};
		uint32_t tileW = 0;
		uint32_t tileH = 0;
		uint32_t rowBytes = 0;
		uint64_t lastSampleMs = 0;
		bool pendingIdx1 = false;
		bool pendingVerify = false;
		uint32_t pendingCountdown = 0;

		bool EnsureBuffers(ID3D12Device* dev, const D3D12_RESOURCE_DESC& srcDesc,
			uint32_t& outSrcX, uint32_t& outSrcY) noexcept;
		void RecordTileCopy(ID3D12GraphicsCommandList* cmdList, ID3D12Resource* src,
			D3D12_RESOURCE_STATES srcState, ID3D12Resource* dstBuf, uint32_t srcX, uint32_t srcY) noexcept;
		bool CompareReadyTiles(bool& outIdentical) noexcept;
		void Retire(std::vector<std::shared_ptr<DeferredDestroy::FenceSignal>> signals) noexcept;
	};
	MfgCopiesVerifier mfgCopiesVerifier;
	uint32_t mfgVerifySrcX = 0;
	uint32_t mfgVerifySrcY = 0;
	bool abConfigLoaded = false;
	xefg_ab::AbConfig abConfig;
	xefg_ab::AbState abState;
	std::vector<xefg_ab::AbSetStats> abSetStats;
	std::vector<xefg_ab::AbPassStats> abPassStats;
	uint32_t abLatchedSetIdx = 0;
	uint8_t abLatchedRoute = 2;
	bool abLatchedChain = true;
	bool abLatchedFlowTime = false;
	bool abLatchedCounting = false;
	uint32_t abLatchedW32Mask = 0;
	uint32_t abLatchedW64Mask = 0;
	mutable std::mutex activeSignalsMutex;
	std::vector<std::shared_ptr<DeferredDestroy::FenceSignal>> activeGpuSignals;
	// v17r58d: evaluation outcome counters, 3-eval transition window, >=1s gap detection, Execute error dedup
	EvalDiag::Tracker evalDiag;
	EvalDiag::ExecuteErrorDeduper execErrDedup;
	EvalDiag::ExecuteErrorDeduper execWarnDedup;
	bool evalInDiagWindow = false;

	// v17r91: Diagnostic GPU completion stamp via WriteBufferImmediate (ID3D12GraphicsCommandList2 only; no CopyBufferRegion fallback).
	struct CompletionStampDiag
	{
		ComPtr<ID3D12Resource> readback;
		const uint32_t* mapped = nullptr;
		bool initAttempted = false;
		bool ready = false;
		bool loggedNoCmdList2 = false;
		EvalDiag::CompletionStampRing ring;

		~CompletionStampDiag()
		{
			if (readback && mapped)
				readback->Unmap(0, nullptr);
		}

		bool EnsureReady(ID3D12Device* dev) noexcept;
		void RecordAndPoll(ID3D12Device* dev, ID3D12GraphicsCommandList* cmdList) noexcept;
		void LogAndReset(const char* eventTag) noexcept;
	};
	CompletionStampDiag completionStamp;

	Hdr16 hdr16; // 16-bit HDR as HDR10 for XeFG and back
	LensInputs lensInputs; // depth and motion vectors distorted like the picture, in games with a lens distortion field
};
