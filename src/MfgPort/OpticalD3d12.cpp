// SPDX-License-Identifier: GPL-3.0-or-later
#include "OpticalD3d12.h"
#include "Cuda/cuda_route.h"
#include "ProviderDescriptors.h"
#include "AdapterArch.h"
#include "CrashLatchPolicy.h"
#include "DeltaFgPayload.h"
#include "KernelCreate.h"
#include "../CurvedFrames.h"
#include "../SharperEdge.h"
#include "../StackRoom.h"
#include "../StillShadows.h"
#include "../InterfaceShown.h"
#include "XemfgInterfaceShown.h"

#if defined(_WIN32) || defined(XEFG_LINUX_SYNTAX_CHECK)
#include <Windows.h>
#include <dxgi1_4.h>
#include <wrl/client.h>
#include "Aco/AcoCompose.h"
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <format>
#include <mutex>
#include <sstream>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace xefg_optical_d3d12
{
namespace
{
	// PrivateData GUID attached to recognized warp, composition, splat, and other-warp PSOs.
	constexpr GUID kOpticalPsoTagGuid = {0x9d4e72a1, 0x5c38, 0x4b91, {0xa2, 0x17, 0x6f, 0x3b, 0x8e, 0x44, 0x19, 0xd1}};
	// PrivateData GUID attached to provider compute PSOs storing parsed RTS0 table layout (only when NeedsColumnSplat()).
	constexpr GUID kOpticalPsoRts0Guid = {0x4b71a8c2, 0x2f19, 0x4e63, {0x95, 0x0a, 0x3d, 0x82, 0x71, 0xc4, 0x55, 0xe8}};

	// What a pipeline of XeFG's is, in the first byte, and above it which one: the number of the warp's program (OpticalD3d12Policy::WarpKind)
	constexpr uint32_t kPsoTagWarp = 1u;
	constexpr uint32_t kPsoTagCompose = 2u;       // reads four stored warps
	constexpr uint32_t kPsoTagSplatInverted = 3u;
	constexpr uint32_t kPsoTagSplatStandard = 4u;
	constexpr uint32_t kPsoTagComposePacked = 5u; // three, for outputs with 8 bits of alpha
	constexpr uint32_t PsoRole(uint32_t tag) noexcept { return tag & 0xFFu; }
	constexpr uint32_t PsoProgram(uint32_t tag) noexcept { return tag >> 8; }

	constexpr SIZE_T kComposeBytecodeSize = 6108u;
	constexpr SIZE_T kComposePackedBytecodeSize = 6032u;
	constexpr SIZE_T kSplatInvertedBytecodeSize = 4004u;
	constexpr SIZE_T kSplatStandardBytecodeSize = 4000u;

	constexpr const char* kSplatInvertedSha256 = "aae5e2f67110fc0d7496517208027dd27c79d37088746958803af245cc49f1f7";
	constexpr const char* kSplatStandardSha256 = "c0481f4f9956f35774f0ae529ef1e84ed7e1eef6eb0fb2e2c64891d649de9f2e";

	// DX12 r2 §4.1: 2048 bytes per ring slot:
	//   0..131  : 11 dispatch triplets (OpticalD3d12Policy::SlotTriplet)
	//   256..511: motion map CBV (256 B)
	//   512..767: composition CBV (256 B)
	//   768..1023: warp map CBV (256 B)
	//   1024..1279: clear CBV slot (256 B)
	//   1280..1535: HUD CBV slot (256 B)
	//   1536..1791: flow map CBV (256 B)
	//   1792..2047: CBV of Cleaner UI's passes by the game's pictures without interface (256 B)
	constexpr uint32_t kSlotStrideBytes = 2048u;
	constexpr uint32_t kOffArgsBase = 0u;
	constexpr uint32_t kOffCbvWarp = 256u;
	constexpr uint32_t kOffCbvCompose = 512u;
	constexpr uint32_t kOffCbvWarpMap = 768u;
	constexpr uint32_t kOffCbvClear = 1024u;
	constexpr uint32_t kOffCbvHud = 1280u;
	constexpr uint32_t kOffCbvFlowMap = 1536u;
	constexpr uint32_t kOffCbvBare = 1792u;
	static_assert(kOffArgsBase + OpticalD3d12Policy::kSlotArgsBytes <= kOffCbvWarp);
	static_assert(kOffCbvClear + 256u <= kOffCbvHud);
	static_assert(kOffCbvHud + 256u <= kOffCbvFlowMap);
	static_assert(kOffCbvFlowMap + 256u <= kOffCbvBare);
	static_assert(kOffCbvBare + 256u <= kSlotStrideBytes);

	constexpr uint64_t kRetiredMapExecutes = 256u; // keep a replaced buffer this many Execute calls
	constexpr uint64_t kDummyBufferBytes = 256u;
	// A readback has the counts of D12HudTilesStats first, and those of D12HudBare from here on
	constexpr uint64_t kReadbackBareAt = 64u;
	static_assert(kReadbackBareAt + VulkanPolicy::kHudBareCounts * 4u <= kDummyBufferBytes);

	std::atomic<LogFunction> gLog{nullptr};
	std::atomic<bool> gMeasureSuspended{false};
	std::atomic<bool> gDebugLines{false};
	std::atomic<bool> gColumnSplatMeasureSuspended{false};
	std::atomic<bool> gSharpMotionMeasureSuspended{false};
	std::atomic<bool> gForceDisableSharpForMeasure{false};
	std::atomic<bool> gCleanerUiMeasureSuspended{false};
	OpticalD3d12Policy::HudColorsLink gHudColors;
	std::atomic<bool> gForceDisableCleanerUiForMeasure{false};
	std::atomic<bool> gCleanerUiNeedsIt{false};
	std::atomic<bool> gComposeWave32MeasureSuspended{false};
	std::atomic<bool> gIntoOutputMeasureSuspended{false};
	thread_local bool gInternalPsoCreate = false;
	thread_local bool gInternalBarrier = false;
	struct Offered { ID3D12Resource* resource = nullptr; bool written = false; };
	thread_local Offered gOffered; // OfferOutput

	void EmitLog(const char* stage, const std::string& fields) noexcept
	{
		if (const auto fn = gLog.load(std::memory_order_acquire))
			fn(stage, fields);
	}

#if defined(_WIN32) || defined(XEFG_LINUX_SYNTAX_CHECK)
	using Microsoft::WRL::ComPtr;

	int ReadEnvSwitch(const wchar_t* name) noexcept
	{
		wchar_t buf[16]{};
		const DWORD n = GetEnvironmentVariableW(name, buf, 16);
		if (n == 0 || n >= 16)
			return -1;
		if (buf[0] == L'0' || _wcsicmp(buf, L"off") == 0 || _wcsicmp(buf, L"false") == 0)
			return 0;
		if (buf[0] == L'1' || _wcsicmp(buf, L"on") == 0 || _wcsicmp(buf, L"true") == 0)
			return 1;
		return -1;
	}

	using delta_fg_payload::Sha256Hex;

	struct ShaderBlobs
	{
		// W1d core (5 shaders)
		std::vector<uint8_t> motionMap;
		std::vector<uint8_t> warpMap;
		std::vector<uint8_t> warpMapHdr;
		std::vector<uint8_t> composeMap;
		std::vector<uint8_t> composeQuads;
		// For XeFG's other warps (each one optional): without it that warp stays XeFG's
		std::vector<uint8_t> motionMapNormal;
		std::vector<uint8_t> motionMapFull;
		std::vector<uint8_t> flowMap;
		std::vector<uint8_t> warpMap16;
		std::vector<uint8_t> warpMap16Hdr;
		bool valid = false;
		bool verified = false;

		// DX-A ColumnSplat + SharpMotion (5 shaders, optional)
		std::vector<uint8_t> splatClear;
		std::vector<uint8_t> splatInverted;
		std::vector<uint8_t> splatStandard;
		std::vector<uint8_t> motionMapColumns;
		std::vector<uint8_t> motionMapColumnsNormal; // may be missing
		std::vector<uint8_t> sharpQuads;
		std::vector<uint8_t> sharpQuadsHudless;
		// By the splat that XeFG's warp reads, where there's none of this mod's (each one optional). [1]: motion vectors of the output's size
		struct SharpXefg { std::vector<uint8_t> quads, hudless, list, hud; } sharpXefg[2];
		bool colSplatValid = false;
		bool sharpValid = false;
		bool colSharpVerified = false;

		// DX-F1/F2 Tier 4 Cleaner UI (12 shaders, optional)
		std::vector<uint8_t> hudResetLists;
		std::vector<uint8_t> hudMask;
		std::vector<uint8_t> hudTiles;
		std::vector<uint8_t> hudTilesStats;
		std::vector<uint8_t> hudGrow;
		std::vector<uint8_t> hudNear;
		std::vector<uint8_t> hudLayer;
		std::vector<uint8_t> composeQuadsList;
		std::vector<uint8_t> composeQuadsHud;
		std::vector<uint8_t> composeQuadsLayer;
		std::vector<uint8_t> sharpQuadsList;
		std::vector<uint8_t> sharpQuadsHud;
		bool tier4F1Valid = false;
		bool tier4F2Valid = false;
		bool tier4SharpValid = false;
		bool tier4Verified = false;

		// By the game's pictures without interface. If one is missing, Cleaner UI finds the interface by itself
		std::vector<uint8_t> hudBare;
		std::vector<uint8_t> hudDrawn;
		std::vector<uint8_t> hudSwayCoarse;
		std::vector<uint8_t> hudSwayFine;
		std::vector<uint8_t> hudSwaySpread;
		std::vector<uint8_t> hudTilesBare;
		std::vector<uint8_t> composeQuadsBare;
		std::vector<uint8_t> composeQuadsSway;
		std::vector<uint8_t> composeQuadsDrawn;
		std::vector<uint8_t> composeQuadsMarks;
		std::vector<uint8_t> composeQuadsReads;
		bool tier4BareValid = false;

		// By pictures without interface that are made here, where the game gives none. Without them, by the copies of the interface
		std::vector<uint8_t> hudMadeRaw;
		std::vector<uint8_t> hudMade;
		std::vector<uint8_t> hudMadeOlder;
		std::vector<uint8_t> hudBareMade;
		std::vector<uint8_t> composeQuadsMade;
		std::vector<uint8_t> composeQuadsReadsMade;
		bool tier4MadeValid = false;

		// DX-W: four of the compositions in waves of 32 (each one optional, empty if it's missing)
		std::vector<uint8_t> sharpQuadsW32;
		std::vector<uint8_t> sharpQuadsHudlessW32;
		std::vector<uint8_t> sharpQuadsListW32;
		std::vector<uint8_t> sharpQuadsHudW32;
		std::vector<uint8_t> composeQuadsLayerW32;
	};

	struct RuntimeState
	{
		std::mutex mutex;
		bool configured = false;
		bool deviceInitialized = false;
		bool iniEnabled = false;
		bool iniColumnSplat = false;
		bool iniSharpMotion = false;
		bool iniCleanerUiRequested = false; // it may run: the composition is on for it if it isn't by its own option
		bool cleanerUiAsked = false;        // it's wanted now: its pipelines are needed
		bool onlyForCleanerUi = false;      // the composition isn't on for anything else
		bool iniCleanerUiLayer = true;
		bool iniComposeWave32 = false;
		bool isVulkanRoute = false;
		bool probeActive = false;
		bool enabled = false;
		std::string gateReason = "off_in_menu";
		std::filesystem::path deltaFgDir;
		std::filesystem::path latchPath;
		xefg_crash_latch::CrashLatchSession crashLatch{};
		bool latchArmed = false;
		bool latchCleared = false;

		// DX-C/DX-D feature enable flags & reasons
		bool columnSplatEnabled = false;
		std::string columnSplatGateReason = "off";
		bool sharpMotionEnabled = false;
		std::string sharpMotionGateReason = "off";

		ShaderBlobs blobs{};
		ID3D12Device* device = nullptr;
		ComPtr<ID3D12CommandSignature> dispatchSig;
		ComPtr<ID3D12RootSignature> warpRs;
		ComPtr<ID3D12RootSignature> composeRs;
		ComPtr<ID3D12PipelineState> psoMotionMap;
		ComPtr<ID3D12PipelineState> psoWarpMap;
		ComPtr<ID3D12PipelineState> psoWarpMapHdr;
		ComPtr<ID3D12PipelineState> psoComposeMap;
		ComPtr<ID3D12PipelineState> psoComposeQuads;
		ComPtr<ID3D12PipelineState> psoMotionMapNormal; // these, null if they couldn't be made
		ComPtr<ID3D12PipelineState> psoMotionMapFull;
		ComPtr<ID3D12RootSignature> flowRs;
		ComPtr<ID3D12PipelineState> psoFlowMap;
		ComPtr<ID3D12PipelineState> psoWarpMap16;
		ComPtr<ID3D12PipelineState> psoWarpMap16Hdr;
		std::atomic<bool> psosReady{false};
		std::atomic<bool> psosCompiling{false};

		// DX-C/DX-D root signatures & PSOs (compiled on separate background thread after W1d PSOs)
		ComPtr<ID3D12RootSignature> splatRs;
		ComPtr<ID3D12RootSignature> warp2Rs;
		ComPtr<ID3D12RootSignature> compose2Rs;
		ComPtr<ID3D12PipelineState> psoSplatClear;
		ComPtr<ID3D12PipelineState> psoSplatInverted;
		ComPtr<ID3D12PipelineState> psoSplatStandard;
		ComPtr<ID3D12PipelineState> psoMotionMapColumns;
		ComPtr<ID3D12PipelineState> psoMotionMapColumnsNormal;
		ComPtr<ID3D12PipelineState> psoSharpQuads;
		ComPtr<ID3D12PipelineState> psoSharpQuadsHudless; // UI interpolation off
		struct SharpXefg { ComPtr<ID3D12PipelineState> quads, hudless, list, hud; } psoSharpXefg[2]; // as ShaderBlobs has them
		ComPtr<ID3D12RootSignature> compose2XefgRs, hudComposeXefgRs;
		std::atomic<bool> colSplatPsosReady{false};
		std::atomic<bool> sharpPsosReady{false};
		std::atomic<bool> colSharpCompiling{false};

		// DX-F1/F2 Tier 4 Cleaner UI separate crash latch, root sigs, PSOs, buffers & stats readback
		std::filesystem::path cleanerUiLatchPath;
		xefg_crash_latch::CrashLatchSession cleanerUiCrashLatch{};
		bool cleanerUiLatchArmed = false;
		bool cleanerUiLatchCleared = false;
		bool cleanerUiLatchedOff = false;
		bool cleanerUiPsoLaunchRequested = false;
		ComPtr<ID3D12RootSignature> hudResetRs;
		ComPtr<ID3D12RootSignature> hudWarpRs;
		ComPtr<ID3D12RootSignature> hudComposeRs;
		ComPtr<ID3D12PipelineState> psoInterfaceShown; // InterfaceShown.h, once it's asked for
		bool interfaceShownFailed = false;
		ComPtr<ID3D12PipelineState> psoHudResetLists;
		ComPtr<ID3D12PipelineState> psoHudMask;
		ComPtr<ID3D12PipelineState> psoHudTiles;
		ComPtr<ID3D12PipelineState> psoHudTilesStats;
		ComPtr<ID3D12PipelineState> psoHudGrow;
		ComPtr<ID3D12PipelineState> psoHudNear;
		ComPtr<ID3D12PipelineState> psoHudLayer;
		ComPtr<ID3D12PipelineState> psoComposeQuadsList;
		ComPtr<ID3D12PipelineState> psoComposeQuadsHud;
		ComPtr<ID3D12PipelineState> psoComposeQuadsLayer;
		ComPtr<ID3D12PipelineState> psoSharpQuadsList;
		ComPtr<ID3D12PipelineState> psoSharpQuadsHud;
		struct BarePsos { ComPtr<ID3D12PipelineState> bare, drawn, coarse, fine, spread, tiles, compose, composeSway, composeDrawn, composeMarks, composeReads; } psoBare;
		std::atomic<bool> tier4BarePsosReady{false};
		struct MadePsos { ComPtr<ID3D12PipelineState> raw, made, older, bare, compose, composeReads; } psoMade; // with psoBare's tiles
		std::atomic<bool> tier4MadePsosReady{false};
		std::atomic<bool> tier4F1PsosReady{false};
		std::atomic<bool> tier4F2PsosReady{false};
		std::atomic<bool> tier4SharpPsosReady{false};
		std::atomic<bool> tier4Compiling{false};
		std::string cleanerUiGateReason = "off";

		// DX-W: next to the ones above, and made by the same workers. A missing one only means that its composition stays with the other
		bool composeWave32 = false;
		std::string composeWave32Reason = "disabled";
		ComPtr<ID3D12PipelineState> psoSharpQuadsW32;
		ComPtr<ID3D12PipelineState> psoSharpQuadsHudlessW32;
		ComPtr<ID3D12PipelineState> psoSharpQuadsListW32;
		ComPtr<ID3D12PipelineState> psoSharpQuadsHudW32;
		ComPtr<ID3D12PipelineState> psoComposeQuadsLayerW32;
		bool lastComposeHasWave32 = false;
		uint64_t composeWave32Commits = 0;
		bool latchedWave32Suspend = false;

		ComPtr<ID3D12Resource> dummySrvBuf;
		ComPtr<ID3D12Resource> hudLists;
		ComPtr<ID3D12Resource> hudMask[2];
		ComPtr<ID3D12Resource> hudTileStamps;
		ComPtr<ID3D12Resource> hudStatsBuf;
		ComPtr<ID3D12Resource> hudWide[2];
		ComPtr<ID3D12Resource> hudWays[2];
		ComPtr<ID3D12Resource> hudLayer[2];
		ComPtr<ID3D12Resource> hudScenes; // how sure each pixel of the layer is, read and written by each pair
		uint32_t hudBufW = 0;
		uint32_t hudBufH = 0;
		bool hudF1Allocated = false;
		bool hudF2Allocated = false;

		// Where the game gives no picture without interface: the two frames without it as they are made here, the newer one's by hudParity, what
		// D12HudBareMade finds with them, and its lists, which have a count region of their own
		ComPtr<ID3D12Resource> hudMade[2];
		ComPtr<ID3D12Resource> hudMadeTiles[2];
		ComPtr<ID3D12Resource> hudMadeSmall[2];
		ComPtr<ID3D12Resource> hudMadeLists;
		bool hudMadeAllocated = false;
		bool hudCommittedMade = false;

		// Cleaner UI by the game's pictures without interface: what D12HudBare writes for two pairs of real frames, how far the interface of each
		// tile went, and the two pictures. pictureOf: which one a buffer has, and the pair where it was the newer frame's
		ID3D12Resource* cleanerUiPictures[2]{}; // the caller's
		ID3D12Resource* cleanerUiShown[2]{};    // and the shown ones, if XeFG has those in their place
		uint32_t shownView = 0;                 // how XeFG looks at a shown picture
		struct ShownViews { ID3D12DescriptorHeap* heap = nullptr; ID3D12Resource* of[2]{}; uint32_t pair = 0; D3D12_GPU_DESCRIPTOR_HANDLE tables[2]{}; } shownViews;
		uint32_t shownViewsMade = 0;
		uint32_t outputViewsMade = 0;
		uint64_t composedIntoOutput = 0;
		bool loggedFed = false;
		bool cleanerUiCanFeed = false;
		ComPtr<ID3D12Resource> bareTiles[2];
		ComPtr<ID3D12Resource> bareSmall[2];
		ComPtr<ID3D12Resource> bareSway[2];
		ComPtr<ID3D12Resource> barePicture[2];
		struct PictureOf { ID3D12Resource* resource = nullptr; uint32_t pair = 0; } pictureOf[2];
		bool bareAllocated = false;
		uint32_t bareCommittedPair = 0;
		uint32_t bareParity = 0;
		OpticalD3d12Policy::HudBareWatch bareWatch;
		uint32_t bareWatchedPair = 0;
		bool picturesByAlpha = false; // the caller's are made of the shown ones' alphas
		bool watchedByAlpha = false;  // and those that the watch goes by
		uint32_t bareCounts[VulkanPolicy::kHudBareCounts]{}; // the last ones that got here
		HudTier::CleanerUiBy cleanerUiBy = HudTier::CleanerUiBy::Itself;

		struct StatsReadbackSlot
		{
			ComPtr<ID3D12Resource> res;
			const uint32_t* mapped = nullptr;
			bool pending = false;
			bool stats = false; // what it has
			bool bare = false;
			uint64_t retireSeq = 0;
			uint32_t realPair = 0;
			bool consecutivePair = false;
		};
		std::array<StatsReadbackSlot, 4> statsRb{};
		uint32_t statsRbCursor = 0;
		std::vector<CleanerUiStatsSample> pendingStatsSamples;
		uint32_t hudCommittedPair = 0;
		bool hudCommittedLayer = false; // that pair has a layer
		uint32_t hudStamp = 0;
		uint32_t hudParity = 0;
		uint64_t cleanerUiCommits = 0;
		uint64_t cleanerUiLayerCommits = 0;
		uint64_t lastCleanerUiLogCommits = 0;
		float cleanerUiLastHudPct = 0.0f;
		float cleanerUiLastDragPct = 0.0f;
		float cleanerUiLastLayerPct = 0.0f;
		bool latchedCleanerUiSuspend = false;
		bool latchedForceDisableCleanerUi = false;

		// Per-execute Tier 4 state
		uint32_t execRealPair = 0;
		bool execPairReset = false;
		bool execRunCleanerUi = false;
		bool execRunCleanerUiProbe = false;
		bool execCleanerUiLayer = true;
		bool armedHudActive = false;
		bool armedHudProbe = false;
		bool armedHudFirstOfPair = false;
		bool armedHudUseLayer = false;
		bool armedHudConsecutive = false;
		uint32_t armedHudCandStamp = 0;
		uint32_t armedHudCandParity = 0;
		OpticalD3d12Policy::DispatchArgs armedHudMaskArgs{};
		OpticalD3d12Policy::DispatchArgs armedHudGrowArgs{};
		OpticalD3d12Policy::DispatchArgs armedHudNearArgs{};
		OpticalD3d12Policy::DispatchArgs armedHudTilesArgs{};
		OpticalD3d12Policy::DispatchArgs armedHudMadeArgs{};
		int32_t armedHudRbSlot = -1;
		bool armedHudRbCommitted = false;
		bool armedHudRbStats = false;
		bool armedHudRbBare = false;
		bool armedBare = false;       // the frame goes by the pictures,
		bool armedBareLook = false;   // or by itself, and they are looked at
		bool armedAlpha = false;      // they are made of the shown ones' alphas
		bool armedMade = false;       // or by the ones that are made here
		bool armedNothing = false;    // or by none, as the game's are the only way and aren't of use now: nothing is cleaned
		HudTier::CleanerUiBy armedBy = HudTier::CleanerUiBy::Itself; // and what was seen of them
		uint32_t armedBareParity = 0;
		OpticalD3d12Policy::HudPicture armedPicture = OpticalD3d12Policy::HudPicture::None;
		bool lastComposeKnown = false;
		bool lastOutputOdd = false; // its width or its height
		bool lastComposeUseQuads = true;
		bool lastComposeOwnUi = false; // XeFG had the interface, which it doesn't once Cleaner UI has it
		bool lastComposeSharp = false; // it had what Sharper motion needs, whether or not M1 held that back
		uint64_t lastOpticalCommitExec = 0;
		uint64_t cleanerUiNothings = 0; // frames where nothing was to be cleaned
		uint64_t lastCleanerUiCommitExec = 0;

		ComPtr<ID3D12Resource> uploadRing;
		uint8_t* uploadPtr = nullptr;
		ComPtr<ID3D12Resource> map0;
		ComPtr<ID3D12Resource> map1;
		uint64_t map0Bytes = 0;
		uint64_t map1Bytes = 0;
		ComPtr<ID3D12Resource> flowMap; // model 16's, D12FlowMap writes it
		uint64_t flowMapBytes = 0;
		ComPtr<ID3D12Resource> cols;
		uint64_t colsBytes = 0;
		ComPtr<ID3D12Resource> dummyBuf;
		struct RetiredMap
		{
			ComPtr<ID3D12Resource> resource;
			uint64_t execSeq = 0;
		};
		std::vector<RetiredMap> retiredMaps;
		ComPtr<ID3D12Device> ringDevice; // the device behind our own objects, whatever wrapper made them

		OpticalD3d12Policy::OpticalD3d12StateMachine sm{};
		D3d12ColumnPolicy::ColumnSplatTracker colTracker{};
		std::unordered_set<std::string> loggedSkipReasons;
		uint64_t lastStatsWarp = 0;
		uint64_t lastColStatsWarp = 0;
		uint64_t lastSharpStatsWarp = 0;
		uint64_t sharpColumnsCount = 0;
		uint64_t sharpPlainCount = 0;
		bool loggedColOn = false;
		bool loggedColOff = false;
		bool loggedSharpNoSplat = false;
		bool loggedSharpNotQuads = false;
		uint32_t loggedSharpBy = 0; // 1: with columns, 2: by the splat of XeFG's warp
		std::string sharpLastReason = "none";
		bool latchedSuspend = false;
		bool latchedNotNeeded = false; // and why: onlyForCleanerUi, and it isn't
		bool latchedColSuspend = false;
		bool latchedSharpSuspend = false;
		bool latchedForceDisableSharp = false;

		// Which warp of XeFG's was the last one, and why it ran itself if it did
		uint32_t seenWarpProgram = 0;
		std::string seenWarpReason;

		// Per-execute scratch (single active Execute per recording thread)
		void* execContextKey = nullptr;
		uint64_t execCompletedFence = 0;
		uint64_t execSeq = 0;
		ID3D12DescriptorHeap* boundHeap = nullptr;
		ID3D12DescriptorHeap* fallbackHeap = nullptr;
		std::string routeName;
		OpticalD3d12Policy::WarpKind lastKind{}; // of the last warp whose kernels are there
		OpticalD3d12Policy::WarpKind armedKind{};
		uint32_t armedWarpWords[51]{}; // as model 18's (NormalizeWarpWords)
		D3D12_GPU_DESCRIPTOR_HANDLE armedWarpTables[6]{};
		bool armedFed = false; // XeFG's own tables have the pictures without interface
		D3D12_GPU_DESCRIPTOR_HANDLE armedShown[2]{}; // the shown ones of the pair
		D3D12_GPU_VIRTUAL_ADDRESS armedFlowVa = 0; // the flow as the compositions read it: XeFG's, or model 16's flow map
		OpticalD3d12Policy::D3d12DescriptorInfo armedWarpU[4]{};
		OpticalD3d12Policy::D3d12DescriptorInfo armedFlow{};
		OpticalD3d12Policy::D3d12DescriptorInfo armedFrameA{};
		OpticalD3d12Policy::D3d12DescriptorInfo armedFrameB{};
		OpticalD3d12Policy::D3d12DescriptorInfo armedMotion{};
		OpticalD3d12Policy::D3d12DescriptorInfo armedNoise{};
		OpticalD3d12Policy::D3d12DescriptorInfo armedSplat{}; // as the warp has it, for Sharper motion
		bool armedSplatUntouched = false;                     // still readable, and what it was then
		uint32_t armedJitter[2]{};
		bool execSplatStaleTrippedLogged = false;
		uint64_t execLastSplatResource = 0;

		// Probe counters (Spec §3.5: max 8 lines per context)
		std::unordered_map<void*, uint32_t> probeLines;
		uint32_t probeBetween = 0;
		uint32_t probeSrcTrans = 0;
		uint32_t probeAliasing = 0;
		bool probeHeapChanged = false;
		bool probePlacedOverlap = false;
		std::string probeWarpStatus;
		std::string probeMapStatus;
		uint32_t probeFmt = 0;
		uint32_t probeW = 0;
		uint32_t probeH = 0;
		bool probeArmed = false;
	};

	// Never destroyed: at process exit D3D12 may be gone before our statics.
	RuntimeState& gRt = *new RuntimeState();

	// Same key as the overlap latch: this build on this GPU and driver.
	xefg_crash_latch::CrashLatchKey BuildLatchKey(ID3D12Device* device) noexcept
	{
		xefg_crash_latch::CrashLatchKey key{};
		try
		{
			key.build = std::string(__DATE__) + " " + std::string(__TIME__);
			key.driverVersion = "unknown";
			ComPtr<IDXGIFactory4> factory;
			ComPtr<IDXGIAdapter1> adapter;
			if (device && SUCCEEDED(CreateDXGIFactory1(IID_PPV_ARGS(&factory))) && factory &&
			    SUCCEEDED(factory->EnumAdapterByLuid(device->GetAdapterLuid(), IID_PPV_ARGS(&adapter))) && adapter)
			{
				DXGI_ADAPTER_DESC1 desc{};
				if (SUCCEEDED(adapter->GetDesc1(&desc)))
					key.deviceId = desc.DeviceId;
				LARGE_INTEGER umd{};
				if (SUCCEEDED(adapter->CheckInterfaceSupport(__uuidof(IDXGIDevice), &umd)))
					key.driverVersion = xefg_crash_latch::FormatDriverVersion(static_cast<uint64_t>(umd.QuadPart));
			}
		}
		catch (...)
		{
		}
		return key;
	}

	bool Requested() noexcept
	{
		const int env = ReadEnvSwitch(L"XEFG_OPTICAL_COMPOSE_D3D12");
		return env >= 0 ? env == 1 : gRt.iniEnabled || gRt.iniCleanerUiRequested;
	}

	bool RequestedByOption() noexcept
	{
		return ReadEnvSwitch(L"XEFG_OPTICAL_COMPOSE_D3D12") == 1 || gRt.iniEnabled;
	}

	bool RequestedColumnSplat() noexcept
	{
		const int env = ReadEnvSwitch(L"XEFG_COLUMN_SPLAT_D3D12");
		return env >= 0 ? env == 1 : gRt.iniColumnSplat;
	}

	bool RequestedSharpMotion() noexcept
	{
		const int env = ReadEnvSwitch(L"XEFG_SHARP_MOTION");
		return env >= 0 ? env == 1 : gRt.iniSharpMotion;
	}

	bool RequestedComposeWave32() noexcept
	{
		const int env = ReadEnvSwitch(L"XEFG_COMPOSE_WAVE32");
		return env >= 0 ? env == 1 : gRt.iniComposeWave32;
	}

	void LogComposeWave32Locked() noexcept
	{
		const auto has = [](const ComPtr<ID3D12PipelineState>& pso) { return pso ? "true" : "false"; };
		EmitLog("compose_wave32", std::string(R"({"state":"on","sharp":)") + has(gRt.psoSharpQuadsW32) +
			R"(,"sharp_list":)" + has(gRt.psoSharpQuadsListW32) + R"(,"sharp_hud":)" + has(gRt.psoSharpQuadsHudW32) +
			R"(,"layer":)" + has(gRt.psoComposeQuadsLayerW32) + "}");
	}

	// The same composition in waves of 32 where there is one, unless M1 is measuring without them
	ID3D12PipelineState* InWaves(const ComPtr<ID3D12PipelineState>& wave32, const ComPtr<ID3D12PipelineState>& any) noexcept
	{
		if (!wave32)
			return any.Get();
		gRt.lastComposeHasWave32 = true;
		if (gRt.latchedWave32Suspend)
			return any.Get();
		++gRt.composeWave32Commits;
		return wave32.Get();
	}

	void ArmCrashLatchLocked() noexcept
	{
		if (gRt.latchArmed || gRt.latchPath.empty() || !gRt.crashLatch.record.key.Valid())
			return;
		const auto& rec = gRt.crashLatch.Arm();
		if (std::ofstream out(gRt.latchPath, std::ios::trunc); out)
			out << xefg_crash_latch::FormatCrashLatchRecord(rec);
		gRt.latchArmed = true;
	}

	void ClearCrashLatchLocked(bool markCleared, bool keepRetry = false) noexcept
	{
		if (!gRt.latchPath.empty())
		{
			std::error_code ec;
			std::filesystem::remove(gRt.latchPath, ec);
		}
		gRt.latchArmed = false;
		if (keepRetry)
			return; // the pipelines are built, the frames are still to prove themselves: a retry stays one
		gRt.crashLatch.Reset();
		if (markCleared)
			gRt.latchCleared = true;
	}

	void ArmCleanerUiLatchLocked() noexcept
	{
		if (gRt.cleanerUiLatchArmed || gRt.cleanerUiLatchPath.empty() || !gRt.cleanerUiCrashLatch.record.key.Valid())
			return;
		const auto& rec = gRt.cleanerUiCrashLatch.Arm();
		if (std::ofstream out(gRt.cleanerUiLatchPath, std::ios::trunc); out)
			out << xefg_crash_latch::FormatCrashLatchRecord(rec);
		gRt.cleanerUiLatchArmed = true;
	}

	void ClearCleanerUiLatchLocked(bool markCleared, bool keepRetry = false) noexcept
	{
		if (!gRt.cleanerUiLatchPath.empty())
		{
			std::error_code ec;
			std::filesystem::remove(gRt.cleanerUiLatchPath, ec);
		}
		gRt.cleanerUiLatchArmed = false;
		if (keepRetry)
			return;
		gRt.cleanerUiCrashLatch.Reset();
		if (markCleared)
			gRt.cleanerUiLatchCleared = true;
	}

	void TurnOff(const char* reason) noexcept
	{
		gRt.enabled = false;
		gRt.gateReason = reason;
		gRt.columnSplatEnabled = false;
		gRt.sharpMotionEnabled = false;
		// Turned off by itself isn't a crash, but a game that makes another device after losing this one did have one
		if (!gRt.device || SUCCEEDED(gRt.device->GetDeviceRemovedReason()))
		{
			if (gRt.latchArmed && !gRt.latchCleared)
				ClearCrashLatchLocked(/*markCleared=*/false);
			if (gRt.cleanerUiLatchArmed && !gRt.cleanerUiLatchCleared)
				ClearCleanerUiLatchLocked(/*markCleared=*/false);
		}
		EmitLog("optical_compose_d3d12", std::string(R"({"state":"off","reason":")") + reason + R"("})");
	}

	void LogSkipOnce(const char* reason) noexcept
	{
		if (!reason || std::strcmp(reason, "ok") == 0)
			return;
		if (gRt.loggedSkipReasons.insert(reason).second)
		{
			EmitLog("optical_compose_d3d12_skip", std::string(R"({"reason":")") + reason + R"("})");
		}
	}

	void NoteSharpLocked(bool byColumns) noexcept
	{
		++gRt.sharpColumnsCount;
		gRt.sharpLastReason = "ok";
		if (const uint32_t by = byColumns ? 1u : 2u; !(gRt.loggedSharpBy & by))
		{
			gRt.loggedSharpBy |= by;
			EmitLog("sharp_motion", byColumns ? R"({"state":"on","splat":"columns"})" : R"({"state":"on","splat":"xefg"})");
		}
	}

	void WriteSlotTriplet(uint8_t* slotBase, OpticalD3d12Policy::SlotTriplet which, OpticalD3d12Policy::DispatchArgs a) noexcept
	{
		const D3D12_DISPATCH_ARGUMENTS d{ a.x, a.y, a.z };
		std::memcpy(slotBase + kOffArgsBase + OpticalD3d12Policy::SlotTripletByteOffset(which), &d, sizeof(d));
	}

	void SyncAllSlotTriplets(uint32_t slotIndex) noexcept
	{
		if (!gRt.uploadPtr)
			return;
		uint8_t* slotBase = gRt.uploadPtr + uint64_t(slotIndex) * kSlotStrideBytes;
		const auto& s = gRt.sm.Ring().Slot(slotIndex);
		WriteSlotTriplet(slotBase, OpticalD3d12Policy::SlotTriplet::ClearStock, s.clearStock);
		WriteSlotTriplet(slotBase, OpticalD3d12Policy::SlotTriplet::ClearCols, s.clearCols);
		WriteSlotTriplet(slotBase, OpticalD3d12Policy::SlotTriplet::SplatStock, s.splatStock);
		WriteSlotTriplet(slotBase, OpticalD3d12Policy::SlotTriplet::SplatCols, s.splatCols);
		WriteSlotTriplet(slotBase, OpticalD3d12Policy::SlotTriplet::Map, s.map);
		WriteSlotTriplet(slotBase, OpticalD3d12Policy::SlotTriplet::Mask, s.mask);
		WriteSlotTriplet(slotBase, OpticalD3d12Policy::SlotTriplet::Grow, s.grow);
		WriteSlotTriplet(slotBase, OpticalD3d12Policy::SlotTriplet::WarpNew, s.warpNew);
		WriteSlotTriplet(slotBase, OpticalD3d12Policy::SlotTriplet::Near, s.nearTiles);
		WriteSlotTriplet(slotBase, OpticalD3d12Policy::SlotTriplet::Tiles, s.tiles);
		WriteSlotTriplet(slotBase, OpticalD3d12Policy::SlotTriplet::WarpOld, s.warpOld);
		WriteSlotTriplet(slotBase, OpticalD3d12Policy::SlotTriplet::Made, s.made);
	}

	bool LoadShaderBlobs(const std::filesystem::path& dir, bool wave32, ShaderBlobs& out) noexcept
	{
		out = {};
		std::string mf;
		if (!delta_fg_payload::ReadManifest(dir, mf)) return false;

		out.verified = (mf.find(R"("d3d12_optical_verified": true)") != std::string::npos);
		out.colSharpVerified = (mf.find(R"("d3d12_column_sharp_verified": true)") != std::string::npos);

		auto loadOne = [&](const char* key, const char* file, std::vector<uint8_t>& dst) -> bool {
			return delta_fg_payload::ReadVerifiedDxil(mf, dir, key, file, dst);
		};

		if (!loadOne("D12MotionMap", "D12MotionMap.dxil", out.motionMap)) return false;
		if (!loadOne("D12WarpMap", "D12WarpMap.dxil", out.warpMap)) return false;
		if (!loadOne("D12WarpMapHdr", "D12WarpMapHdr.dxil", out.warpMapHdr)) return false;
		if (!loadOne("D12ComposeMap", "D12ComposeMap.dxil", out.composeMap)) return false;
		if (!loadOne("D12ComposeQuads", "D12ComposeQuads.dxil", out.composeQuads)) return false;
		out.valid = true;

		const auto loadIfThere = [&](const char* key, const char* file, std::vector<uint8_t>& dst) {
			if (!loadOne(key, file, dst))
				dst.clear();
		};
		loadIfThere("D12MotionMapNormal", "D12MotionMapNormal.dxil", out.motionMapNormal);
		loadIfThere("D12MotionMapFull", "D12MotionMapFull.dxil", out.motionMapFull);
		loadIfThere("D12FlowMap", "D12FlowMap.dxil", out.flowMap);
		loadIfThere("D12WarpMap16", "D12WarpMap16.dxil", out.warpMap16);
		loadIfThere("D12WarpMap16Hdr", "D12WarpMap16Hdr.dxil", out.warpMap16Hdr);

		// Optional DX-A blobs: missing or pending hashes never break W1d.
		const bool c0 = loadOne("D12SplatClear", "D12SplatClear.dxil", out.splatClear);
		const bool c1 = loadOne("D12SplatInverted", "D12SplatInverted.dxil", out.splatInverted);
		const bool c2 = loadOne("D12SplatStandard", "D12SplatStandard.dxil", out.splatStandard);
		const bool c3 = loadOne("D12MotionMapColumns", "D12MotionMapColumns.dxil", out.motionMapColumns);
		const bool c4 = loadOne("D12SharpQuads", "D12SharpQuads.dxil", out.sharpQuads);
		out.colSplatValid = c0 && c1 && c2 && c3;
		out.sharpValid = out.colSplatValid && c4;
		loadIfThere("D12SharpQuadsHudless", "D12SharpQuadsHudless.dxil", out.sharpQuadsHudless);
		loadIfThere("D12MotionMapColumnsNormal", "D12MotionMapColumnsNormal.dxil", out.motionMapColumnsNormal);
		loadIfThere("D12SharpXefg", "D12SharpXefg.dxil", out.sharpXefg[0].quads);
		loadIfThere("D12SharpXefgHudless", "D12SharpXefgHudless.dxil", out.sharpXefg[0].hudless);
		loadIfThere("D12SharpXefgList", "D12SharpXefgList.dxil", out.sharpXefg[0].list);
		loadIfThere("D12SharpXefgHud", "D12SharpXefgHud.dxil", out.sharpXefg[0].hud);
		loadIfThere("D12SharpFull", "D12SharpFull.dxil", out.sharpXefg[1].quads);
		loadIfThere("D12SharpFullHudless", "D12SharpFullHudless.dxil", out.sharpXefg[1].hudless);
		loadIfThere("D12SharpFullList", "D12SharpFullList.dxil", out.sharpXefg[1].list);
		loadIfThere("D12SharpFullHud", "D12SharpFullHud.dxil", out.sharpXefg[1].hud);

		// Optional DX-F1/F2 Tier 4 Cleaner UI blobs: missing or pending hashes never break W1d.
		out.tier4Verified = (mf.find(R"("d3d12_tier4_verified": true)") != std::string::npos);
		const bool t0 = loadOne("D12HudResetLists", "D12HudResetLists.dxil", out.hudResetLists);
		const bool t1 = loadOne("D12HudMask", "D12HudMask.dxil", out.hudMask);
		const bool t2 = loadOne("D12HudTiles", "D12HudTiles.dxil", out.hudTiles);
		const bool t3 = loadOne("D12HudTilesStats", "D12HudTilesStats.dxil", out.hudTilesStats);
		const bool t4 = loadOne("D12ComposeQuadsList", "D12ComposeQuadsList.dxil", out.composeQuadsList);
		const bool t5 = loadOne("D12ComposeQuadsHud", "D12ComposeQuadsHud.dxil", out.composeQuadsHud);
		const bool t6 = loadOne("D12SharpQuadsList", "D12SharpQuadsList.dxil", out.sharpQuadsList);
		const bool t7 = loadOne("D12SharpQuadsHud", "D12SharpQuadsHud.dxil", out.sharpQuadsHud);
		const bool f2a = loadOne("D12HudGrow", "D12HudGrow.dxil", out.hudGrow);
		const bool f2b = loadOne("D12HudNear", "D12HudNear.dxil", out.hudNear);
		const bool f2c = loadOne("D12HudLayer", "D12HudLayer.dxil", out.hudLayer);
		const bool f2d = loadOne("D12ComposeQuadsLayer", "D12ComposeQuadsLayer.dxil", out.composeQuadsLayer);
		const bool b0 = loadOne("D12HudBare", "D12HudBare.dxil", out.hudBare);
		const bool b1 = loadOne("D12HudSwayCoarse", "D12HudSwayCoarse.dxil", out.hudSwayCoarse);
		const bool b2 = loadOne("D12HudSwayFine", "D12HudSwayFine.dxil", out.hudSwayFine);
		const bool b3 = loadOne("D12HudSwaySpread", "D12HudSwaySpread.dxil", out.hudSwaySpread);
		const bool b4 = loadOne("D12HudTilesBare", "D12HudTilesBare.dxil", out.hudTilesBare);
		const bool b5 = loadOne("D12ComposeQuadsBare", "D12ComposeQuadsBare.dxil", out.composeQuadsBare);
		const bool b6 = loadOne("D12ComposeQuadsSway", "D12ComposeQuadsSway.dxil", out.composeQuadsSway);
		const bool b7 = loadOne("D12HudDrawn", "D12HudDrawn.dxil", out.hudDrawn);
		const bool b8 = loadOne("D12ComposeQuadsDrawn", "D12ComposeQuadsDrawn.dxil", out.composeQuadsDrawn);
		const bool b9 = loadOne("D12ComposeQuadsMarks", "D12ComposeQuadsMarks.dxil", out.composeQuadsMarks);
		const bool b10 = loadOne("D12ComposeQuadsReads", "D12ComposeQuadsReads.dxil", out.composeQuadsReads);
		const bool m0 = loadOne("D12HudMadeRaw", "D12HudMadeRaw.dxil", out.hudMadeRaw);
		const bool m1 = loadOne("D12HudMade", "D12HudMade.dxil", out.hudMade);
		const bool m2 = loadOne("D12HudMadeOlder", "D12HudMadeOlder.dxil", out.hudMadeOlder);
		const bool m3 = loadOne("D12HudBareMade", "D12HudBareMade.dxil", out.hudBareMade);
		const bool m4 = loadOne("D12ComposeQuadsMade", "D12ComposeQuadsMade.dxil", out.composeQuadsMade);
		const bool m5 = loadOne("D12ComposeQuadsReadsMade", "D12ComposeQuadsReadsMade.dxil", out.composeQuadsReadsMade);
		out.tier4F1Valid = t0 && t1 && t2 && t3 && t4 && t5;
		out.tier4SharpValid = out.tier4F1Valid && t6 && t7;
		out.tier4F2Valid = out.tier4F1Valid && f2a && f2b && f2c && f2d;
		out.tier4BareValid = out.tier4F1Valid && b0 && b1 && b2 && b3 && b4 && b5 && b6 && b7 && b8 && b9 && b10;
		out.tier4MadeValid = out.tier4F2Valid && out.tier4BareValid && m0 && m1 && m2 && m3 && m4 && m5;

		// DX-W, read when they are wanted
		if (wave32)
		{
			loadIfThere("D12SharpQuadsW32", "D12SharpQuadsW32.dxil", out.sharpQuadsW32);
			loadIfThere("D12SharpQuadsHudlessW32", "D12SharpQuadsHudlessW32.dxil", out.sharpQuadsHudlessW32);
			loadIfThere("D12SharpQuadsListW32", "D12SharpQuadsListW32.dxil", out.sharpQuadsListW32);
			loadIfThere("D12SharpQuadsHudW32", "D12SharpQuadsHudW32.dxil", out.sharpQuadsHudW32);
			loadIfThere("D12ComposeQuadsLayerW32", "D12ComposeQuadsLayerW32.dxil", out.composeQuadsLayerW32);
		}
		return true;
	}

	bool MakeDefaultUavBuffer(ID3D12Device* device, uint64_t bytes, ComPtr<ID3D12Resource>& out) noexcept
	{
		D3D12_HEAP_PROPERTIES hp{};
		hp.Type = D3D12_HEAP_TYPE_DEFAULT;
		D3D12_RESOURCE_DESC rd{};
		rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
		rd.Width = bytes;
		rd.Height = 1;
		rd.DepthOrArraySize = 1;
		rd.MipLevels = 1;
		rd.Format = DXGI_FORMAT_UNKNOWN;
		rd.SampleDesc.Count = 1;
		rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
		rd.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
		return SUCCEEDED(device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd,
			D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&out)));
	}

	bool EnsureUploadRing(ID3D12Device* device) noexcept
	{
		if (gRt.uploadRing && gRt.uploadPtr)
			return true;
		D3D12_HEAP_PROPERTIES hp{};
		hp.Type = D3D12_HEAP_TYPE_UPLOAD;
		D3D12_RESOURCE_DESC rd{};
		rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
		rd.Width = uint64_t(OpticalD3d12Policy::kOpticalD3d12RingSlots) * kSlotStrideBytes;
		rd.Height = 1;
		rd.DepthOrArraySize = 1;
		rd.MipLevels = 1;
		rd.Format = DXGI_FORMAT_UNKNOWN;
		rd.SampleDesc.Count = 1;
		rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
		if (FAILED(device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd,
			D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&gRt.uploadRing))))
			return false;
		void* p = nullptr;
		if (FAILED(gRt.uploadRing->Map(0, nullptr, &p)) || !p)
		{
			gRt.uploadRing.Reset();
			return false;
		}
		gRt.uploadPtr = static_cast<uint8_t*>(p);
		return true;
	}

	bool EnsureMapBuffers(ID3D12Device* device, uint32_t mvW, uint32_t mvH) noexcept
	{
		const uint64_t need0 = OpticalD3d12Policy::OpticalMap0Bytes(mvW, mvH);
		const uint64_t need1 = OpticalD3d12Policy::OpticalMap1Bytes(mvW, mvH);
		if (gRt.map0 && gRt.map1 && gRt.map0Bytes >= need0 && gRt.map1Bytes >= need1)
			return true;

		ComPtr<ID3D12Resource> n0, n1;
		if (!MakeDefaultUavBuffer(device, need0, n0) || !MakeDefaultUavBuffer(device, need1, n1))
			return false;
		if (gRt.map0) gRt.retiredMaps.push_back({ std::move(gRt.map0), gRt.execSeq });
		if (gRt.map1) gRt.retiredMaps.push_back({ std::move(gRt.map1), gRt.execSeq });
		gRt.map0 = std::move(n0);
		gRt.map1 = std::move(n1);
		gRt.map0Bytes = need0;
		gRt.map1Bytes = need1;
		return true;
	}

	bool EnsureFlowMapBuffer(ID3D12Device* device, uint32_t flowW, uint32_t flowH) noexcept
	{
		const uint64_t need = OpticalD3d12Policy::FlowMapBytes(flowW, flowH);
		if (gRt.flowMap && gRt.flowMapBytes >= need)
			return true;
		ComPtr<ID3D12Resource> made;
		if (!MakeDefaultUavBuffer(device, need, made))
			return false;
		if (gRt.flowMap)
			gRt.retiredMaps.push_back({ std::move(gRt.flowMap), gRt.execSeq });
		gRt.flowMap = std::move(made);
		gRt.flowMapBytes = need;
		return true;
	}

	bool EnsureColsBuffer(ID3D12Device* device, uint32_t gridW, uint32_t gridH) noexcept
	{
		const uint64_t need = D3d12ColumnPolicy::ColumnSplatBytes(gridW, gridH);
		if (need == 0ull)
			return false;
		if (gRt.cols && gRt.colsBytes >= need)
			return true;
		ComPtr<ID3D12Resource> nCols;
		if (!MakeDefaultUavBuffer(device, need, nCols))
			return false;
		if (gRt.cols)
			gRt.retiredMaps.push_back({ std::move(gRt.cols), gRt.execSeq });
		gRt.cols = std::move(nCols);
		gRt.colsBytes = need;
		return true;
	}

	bool EnsureDummyBuffer(ID3D12Device* device) noexcept
	{
		if (gRt.dummyBuf)
			return true;
		return MakeDefaultUavBuffer(device, kDummyBufferBytes, gRt.dummyBuf);
	}

	constexpr auto kHudListsRead = static_cast<D3D12_RESOURCE_STATES>(
		static_cast<uint32_t>(D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE) | static_cast<uint32_t>(D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT));

	bool EnsureHudSupportBuffers(ID3D12Device* device) noexcept
	{
		if (!EnsureDummyBuffer(device))
			return false;
		if (!gRt.dummySrvBuf)
		{
			D3D12_HEAP_PROPERTIES hp{};
			hp.Type = D3D12_HEAP_TYPE_DEFAULT;
			D3D12_RESOURCE_DESC rd{};
			rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
			rd.Width = kDummyBufferBytes;
			rd.Height = 1;
			rd.DepthOrArraySize = 1;
			rd.MipLevels = 1;
			rd.Format = DXGI_FORMAT_UNKNOWN;
			rd.SampleDesc.Count = 1;
			rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
			if (FAILED(device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd,
				D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&gRt.dummySrvBuf))))
				return false;
		}
		if (!gRt.hudStatsBuf && !MakeDefaultUavBuffer(device, kDummyBufferBytes, gRt.hudStatsBuf))
			return false;
		for (auto& slot : gRt.statsRb)
		{
			if (slot.res && slot.mapped)
				continue;
			D3D12_HEAP_PROPERTIES hp{};
			hp.Type = D3D12_HEAP_TYPE_READBACK;
			D3D12_RESOURCE_DESC rd{};
			rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
			rd.Width = kDummyBufferBytes;
			rd.Height = 1;
			rd.DepthOrArraySize = 1;
			rd.MipLevels = 1;
			rd.Format = DXGI_FORMAT_UNKNOWN;
			rd.SampleDesc.Count = 1;
			rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
			if (FAILED(device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd,
				D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&slot.res))))
				return false;
			void* mp = nullptr;
			if (FAILED(slot.res->Map(0, nullptr, &mp)) || !mp)
			{
				slot.res.Reset();
				return false;
			}
			slot.mapped = static_cast<const uint32_t*>(mp);
			slot.pending = false;
			slot.retireSeq = 0;
			slot.realPair = 0;
		}
		return true;
	}

	void RetireLocked(ComPtr<ID3D12Resource>& r) noexcept
	{
		if (r)
			gRt.retiredMaps.push_back({ std::move(r), gRt.execSeq });
	}

	// What Cleaner UI needs for an output of this size: to find the interface by itself, with the layer, by the game's pictures without it, and by
	// the ones that are made here. If there's no memory for the last ones, hudMadeAllocated stays false, and it goes without them
	bool EnsureHudBuffers(ID3D12Device* device, uint32_t outW, uint32_t outH, bool byItself, bool withLayer, bool byPictures, bool byMade) noexcept
	{
		if (outW < 16u || outH < 16u || !EnsureHudSupportBuffers(device))
			return false;
		const uint32_t tx = (outW + 15u) / 16u;
		const uint32_t ty = (outH + 15u) / 16u;

		if (gRt.hudBufW != outW || gRt.hudBufH != outH || !gRt.hudLists)
		{
			ComPtr<ID3D12Resource> nLists;
			if (!MakeDefaultUavBuffer(device, OpticalD3d12Policy::HudListsBytes(tx, ty), nLists))
				return false;
			RetireLocked(gRt.hudLists);
			for (auto* old : { gRt.hudMask, gRt.hudWide, gRt.hudWays, gRt.hudLayer, gRt.bareTiles, gRt.bareSmall, gRt.bareSway, gRt.barePicture,
				gRt.hudMade, gRt.hudMadeTiles, gRt.hudMadeSmall })
			{
				RetireLocked(old[0]);
				RetireLocked(old[1]);
			}
			RetireLocked(gRt.hudTileStamps);
			RetireLocked(gRt.hudScenes);
			RetireLocked(gRt.hudMadeLists);
			gRt.hudLists = std::move(nLists);
			gRt.hudBufW = outW;
			gRt.hudBufH = outH;
			gRt.hudF1Allocated = gRt.hudF2Allocated = gRt.bareAllocated = gRt.hudMadeAllocated = false;
			gRt.hudCommittedPair = gRt.bareCommittedPair = 0; // force first-pair initialization on new resolution
		}

		if (byItself && !gRt.hudF1Allocated)
		{
			ComPtr<ID3D12Resource> nMask0, nMask1, nStamps;
			if (!MakeDefaultUavBuffer(device, OpticalD3d12Policy::HudMaskBytes(outW, outH), nMask0) ||
			    !MakeDefaultUavBuffer(device, OpticalD3d12Policy::HudMaskBytes(outW, outH), nMask1) ||
			    !MakeDefaultUavBuffer(device, OpticalD3d12Policy::HudWaysBytes(tx, ty), nStamps))
				return false;
			gRt.hudMask[0] = std::move(nMask0);
			gRt.hudMask[1] = std::move(nMask1);
			gRt.hudTileStamps = std::move(nStamps);
			gRt.hudF1Allocated = true;
			gRt.hudCommittedPair = 0;
		}

		if (byPictures && !gRt.bareAllocated)
		{
			ComPtr<ID3D12Resource> made[8];
			const uint64_t bytes[4] = { OpticalD3d12Policy::HudWaysBytes(tx, ty), OpticalD3d12Policy::HudSmallBytes(tx, ty),
				OpticalD3d12Policy::HudSwayBytes(tx, ty), OpticalD3d12Policy::HudPictureBytes(outW, outH) };
			for (int i = 0; i < 8; ++i)
				if (!MakeDefaultUavBuffer(device, bytes[i / 2], made[i]))
					return false;
			ComPtr<ID3D12Resource>* const to[4] = { gRt.bareTiles, gRt.bareSmall, gRt.bareSway, gRt.barePicture };
			for (int i = 0; i < 8; ++i)
				to[i / 2][i % 2] = std::move(made[i]);
			gRt.pictureOf[0] = gRt.pictureOf[1] = {};
			gRt.bareAllocated = true;
			gRt.bareCommittedPair = 0;
		}

		if (withLayer && !gRt.hudF2Allocated)
		{
			ComPtr<ID3D12Resource> nWide0, nWide1, nWays0, nWays1, nLayer0, nLayer1, nScenes;
			if (!MakeDefaultUavBuffer(device, OpticalD3d12Policy::HudWideBytes(outW, outH), nWide0) ||
			    !MakeDefaultUavBuffer(device, OpticalD3d12Policy::HudWideBytes(outW, outH), nWide1) ||
			    !MakeDefaultUavBuffer(device, OpticalD3d12Policy::HudWaysBytes(tx, ty), nWays0) ||
			    !MakeDefaultUavBuffer(device, OpticalD3d12Policy::HudWaysBytes(tx, ty), nWays1) ||
			    !MakeDefaultUavBuffer(device, OpticalD3d12Policy::HudLayerBytes(outW, outH), nLayer0) ||
			    !MakeDefaultUavBuffer(device, OpticalD3d12Policy::HudLayerBytes(outW, outH), nLayer1) ||
			    !MakeDefaultUavBuffer(device, OpticalD3d12Policy::HudScenesBytes(outW, outH), nScenes))
				return false;
			for (int i = 0; i < 2; ++i)
			{
				if (gRt.hudWide[i]) gRt.retiredMaps.push_back({ std::move(gRt.hudWide[i]), gRt.execSeq });
				if (gRt.hudWays[i]) gRt.retiredMaps.push_back({ std::move(gRt.hudWays[i]), gRt.execSeq });
				if (gRt.hudLayer[i]) gRt.retiredMaps.push_back({ std::move(gRt.hudLayer[i]), gRt.execSeq });
			}
			if (gRt.hudScenes) gRt.retiredMaps.push_back({ std::move(gRt.hudScenes), gRt.execSeq });
			gRt.hudScenes = std::move(nScenes);
			gRt.hudWide[0] = std::move(nWide0);
			gRt.hudWide[1] = std::move(nWide1);
			gRt.hudWays[0] = std::move(nWays0);
			gRt.hudWays[1] = std::move(nWays1);
			gRt.hudLayer[0] = std::move(nLayer0);
			gRt.hudLayer[1] = std::move(nLayer1);
			gRt.hudF2Allocated = true;
			gRt.hudCommittedPair = 0; // force first-pair clear of fresh layer buffers
		}

		if (byMade && withLayer && !gRt.hudMadeAllocated)
		{
			ComPtr<ID3D12Resource> made[6], lists;
			const uint64_t bytes[3] = { OpticalD3d12Policy::HudPictureBytes(outW, outH), OpticalD3d12Policy::HudWaysBytes(tx, ty),
				OpticalD3d12Policy::HudSmallBytes(tx, ty) };
			bool all = MakeDefaultUavBuffer(device, OpticalD3d12Policy::HudListsBytes(tx, ty, false), lists);
			for (int i = 0; all && i < 6; ++i)
				all = MakeDefaultUavBuffer(device, bytes[i / 2], made[i]);
			if (all)
			{
				ComPtr<ID3D12Resource>* const to[3] = { gRt.hudMade, gRt.hudMadeTiles, gRt.hudMadeSmall };
				for (int i = 0; i < 6; ++i)
					to[i / 2][i % 2] = std::move(made[i]);
				gRt.hudMadeLists = std::move(lists);
				gRt.hudMadeAllocated = true;
				gRt.hudCommittedMade = false;
			}
		}
		return true;
	}

	void EmitResourceTransition(
		ID3D12GraphicsCommandList* list,
		const CmdListCallbacks& cb,
		ID3D12Resource* res,
		D3D12_RESOURCE_STATES before,
		D3D12_RESOURCE_STATES after) noexcept
	{
		if (!cb.resourceBarrier || !res || before == after)
			return;
		D3D12_RESOURCE_BARRIER b{};
		b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
		b.Transition.pResource = res;
		b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
		b.Transition.StateBefore = before;
		b.Transition.StateAfter = after;
		gInternalBarrier = true;
		cb.resourceBarrier(list, 1u, &b);
		gInternalBarrier = false;
	}

	void EmitAllUavBarrier(ID3D12GraphicsCommandList* list, const CmdListCallbacks& cb) noexcept
	{
		if (!cb.resourceBarrier)
			return;
		D3D12_RESOURCE_BARRIER b{};
		b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
		gInternalBarrier = true;
		cb.resourceBarrier(list, 1u, &b);
		gInternalBarrier = false;
	}

	bool EnsureInterfaceShownLocked() noexcept
	{
		if (!gRt.psoInterfaceShown && !gRt.interfaceShownFailed && gRt.device && gRt.hudComposeRs)
		{
			D3D12_COMPUTE_PIPELINE_STATE_DESC desc{};
			desc.pRootSignature = gRt.hudComposeRs.Get();
			desc.CS = { g_XemfgInterfaceShown, sizeof(g_XemfgInterfaceShown) };
			const HRESULT hr = stack_room::ComputePipeline(gRt.device, &desc, IID_PPV_ARGS(&gRt.psoInterfaceShown));
			gRt.interfaceShownFailed = FAILED(hr);
			EmitLog("interface_shown", std::format(R"({{"state":"{}","hr":"{:#010x}"}})", FAILED(hr) ? "off" : "on", static_cast<uint32_t>(hr)));
		}
		return gRt.psoInterfaceShown != nullptr;
	}

	void EmitSingleUavBarrier(ID3D12GraphicsCommandList* list, const CmdListCallbacks& cb, ID3D12Resource* res) noexcept
	{
		if (!cb.resourceBarrier || !res)
			return;
		D3D12_RESOURCE_BARRIER b{};
		b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
		b.UAV.pResource = res;
		gInternalBarrier = true;
		cb.resourceBarrier(list, 1u, &b);
		gInternalBarrier = false;
	}

	xefg_kernel_create::Methods KernelMethods(ID3D12Device* device) noexcept
	{
		return { xefg_cuda::DeviceMethodBefore(device, static_cast<int>(xefg_kernel_create::PipelineSlot)),
			xefg_cuda::DeviceMethodBefore(device, static_cast<int>(xefg_kernel_create::RootSignatureSlot)) };
	}

	// The kernels have their root signature in them
	bool CreateKernelRootSignature(ID3D12Device* device, const char* name, const std::vector<uint8_t>& dxil, ComPtr<ID3D12RootSignature>& out)
	{
		return SUCCEEDED(xefg_kernel_create::Twice(device, KernelMethods(device), name, /*pipeline=*/false,
			[&] { return device->CreateRootSignature(0, dxil.data(), dxil.size(), IID_PPV_ARGS(&out)); },
			[](const std::string& fields) { EmitLog("kernel_create", "{" + fields + "}"); }));
	}

	bool CreateKernelPipeline(ID3D12Device* device, const char* name, const std::vector<uint8_t>& dxil, ComPtr<ID3D12PipelineState>& out)
	{
		D3D12_COMPUTE_PIPELINE_STATE_DESC d{};
		d.CS = { dxil.data(), dxil.size() };
		return SUCCEEDED(xefg_kernel_create::Twice(device, KernelMethods(device), name, /*pipeline=*/true,
			[&] { return device->CreateComputePipelineState(&d, IID_PPV_ARGS(&out)); },
			[](const std::string& fields) { EmitLog("kernel_create", "{" + fields + "}"); }));
	}

	void BuildTier4PsosWorker(ID3D12Device* device) noexcept
	{
		gInternalPsoCreate = true;
		const auto createRs = [&](const char* name, const std::vector<uint8_t>& dxil, ComPtr<ID3D12RootSignature>& out) {
			return CreateKernelRootSignature(device, name, dxil, out);
		};
		const auto createPso = [&](const char* name, const std::vector<uint8_t>& dxil, ComPtr<ID3D12PipelineState>& out) {
			return CreateKernelPipeline(device, name, dxil, out);
		};

		ComPtr<ID3D12RootSignature> resetRs, warpRs, composeRs;
		ComPtr<ID3D12PipelineState> pReset, pMask, pTiles, pTilesStats, pCompList, pCompHud;
		ComPtr<ID3D12PipelineState> pSharpList, pSharpHud;
		ComPtr<ID3D12PipelineState> pGrow, pNear, pLayer, pCompLayer;
		RuntimeState::BarePsos pBare;
		RuntimeState::MadePsos pMade;
		ComPtr<ID3D12PipelineState> pSharpListW32, pSharpHudW32, pCompLayerW32;
		ComPtr<ID3D12RootSignature> composeXefgRs;
		RuntimeState::SharpXefg pSharpXefg[2];
		bool wantSharp = false;
		{
			std::lock_guard lock(gRt.mutex);
			wantSharp = gRt.sharpMotionEnabled;
		}

		bool f1Ok = false;
		bool sharpOk = false;
		bool f2Ok = false;
		bool bareOk = false;
		bool madeOk = false;

		if (gRt.blobs.tier4F1Valid)
		{
			f1Ok = createRs("D12HudResetLists", gRt.blobs.hudResetLists, resetRs) &&
			       createRs("D12HudMask", gRt.blobs.hudMask, warpRs) &&
			       createRs("D12ComposeQuadsList", gRt.blobs.composeQuadsList, composeRs) &&
			       createPso("D12HudResetLists", gRt.blobs.hudResetLists, pReset) &&
			       createPso("D12HudMask", gRt.blobs.hudMask, pMask) &&
			       createPso("D12HudTiles", gRt.blobs.hudTiles, pTiles) &&
			       createPso("D12ComposeQuadsList", gRt.blobs.composeQuadsList, pCompList) &&
			       createPso("D12ComposeQuadsHud", gRt.blobs.composeQuadsHud, pCompHud);
			if (f1Ok)
				createPso("D12HudTilesStats", gRt.blobs.hudTilesStats, pTilesStats); // without it there are no numbers for the menu and Auto
		}
		if (f1Ok && wantSharp && gRt.blobs.tier4SharpValid)
		{
			sharpOk = createPso("D12SharpQuadsList", gRt.blobs.sharpQuadsList, pSharpList) &&
			          createPso("D12SharpQuadsHud", gRt.blobs.sharpQuadsHud, pSharpHud);
			// Those by XeFG's splat change nothing else if they aren't there or can't be made
			if (const auto& own = gRt.blobs.sharpXefg[0]; sharpOk && !own.list.empty() && createRs("D12SharpXefgList", own.list, composeXefgRs))
				for (int full = 0; full < 2; ++full)
				{
					const auto& from = gRt.blobs.sharpXefg[full];
					if (!from.list.empty() && !from.hud.empty() &&
					    createPso(full ? "D12SharpFullList" : "D12SharpXefgList", from.list, pSharpXefg[full].list))
						createPso(full ? "D12SharpFullHud" : "D12SharpXefgHud", from.hud, pSharpXefg[full].hud);
				}
		}
		if (f1Ok && gRt.blobs.tier4F2Valid)
		{
			f2Ok = createPso("D12HudGrow", gRt.blobs.hudGrow, pGrow) &&
			       createPso("D12HudNear", gRt.blobs.hudNear, pNear) &&
			       createPso("D12HudLayer", gRt.blobs.hudLayer, pLayer) &&
			       createPso("D12ComposeQuadsLayer", gRt.blobs.composeQuadsLayer, pCompLayer);
		}
		if (f1Ok && gRt.blobs.tier4BareValid)
		{
			bareOk = createPso("D12HudBare", gRt.blobs.hudBare, pBare.bare) &&
			         createPso("D12HudSwayCoarse", gRt.blobs.hudSwayCoarse, pBare.coarse) &&
			         createPso("D12HudSwayFine", gRt.blobs.hudSwayFine, pBare.fine) &&
			         createPso("D12HudSwaySpread", gRt.blobs.hudSwaySpread, pBare.spread) &&
			         createPso("D12HudTilesBare", gRt.blobs.hudTilesBare, pBare.tiles) &&
			         createPso("D12ComposeQuadsBare", gRt.blobs.composeQuadsBare, pBare.compose) &&
			         createPso("D12ComposeQuadsSway", gRt.blobs.composeQuadsSway, pBare.composeSway) &&
			         createPso("D12HudDrawn", gRt.blobs.hudDrawn, pBare.drawn) &&
			         createPso("D12ComposeQuadsDrawn", gRt.blobs.composeQuadsDrawn, pBare.composeDrawn) &&
			         createPso("D12ComposeQuadsMarks", gRt.blobs.composeQuadsMarks, pBare.composeMarks) &&
			         createPso("D12ComposeQuadsReads", gRt.blobs.composeQuadsReads, pBare.composeReads);
		}
		if (f2Ok && bareOk && gRt.blobs.tier4MadeValid)
		{
			madeOk = createPso("D12HudMadeRaw", gRt.blobs.hudMadeRaw, pMade.raw) &&
			         createPso("D12HudMade", gRt.blobs.hudMade, pMade.made) &&
			         createPso("D12HudMadeOlder", gRt.blobs.hudMadeOlder, pMade.older) &&
			         createPso("D12HudBareMade", gRt.blobs.hudBareMade, pMade.bare) &&
			         createPso("D12ComposeQuadsMade", gRt.blobs.composeQuadsMade, pMade.compose) &&
			         createPso("D12ComposeQuadsReadsMade", gRt.blobs.composeQuadsReadsMade, pMade.composeReads);
		}
		// DX-W, after the ones they stand in for: one that can't be made changes nothing else
		if (gRt.composeWave32 && sharpOk && !gRt.blobs.sharpQuadsListW32.empty() && !gRt.blobs.sharpQuadsHudW32.empty())
		{
			createPso("D12SharpQuadsListW32", gRt.blobs.sharpQuadsListW32, pSharpListW32);
			createPso("D12SharpQuadsHudW32", gRt.blobs.sharpQuadsHudW32, pSharpHudW32);
		}
		if (gRt.composeWave32 && f2Ok && !gRt.blobs.composeQuadsLayerW32.empty())
			createPso("D12ComposeQuadsLayerW32", gRt.blobs.composeQuadsLayerW32, pCompLayerW32);
		gInternalPsoCreate = false;

		std::lock_guard lock(gRt.mutex);
		if (gRt.cleanerUiLatchArmed && !gRt.cleanerUiLatchCleared)
			ClearCleanerUiLatchLocked(/*markCleared=*/false, /*keepRetry=*/true);

		if (f1Ok)
		{
			gRt.hudResetRs = std::move(resetRs);
			gRt.hudWarpRs = std::move(warpRs);
			gRt.hudComposeRs = std::move(composeRs);
			gRt.psoHudResetLists = std::move(pReset);
			gRt.psoHudMask = std::move(pMask);
			gRt.psoHudTiles = std::move(pTiles);
			gRt.psoHudTilesStats = std::move(pTilesStats);
			gRt.psoComposeQuadsList = std::move(pCompList);
			gRt.psoComposeQuadsHud = std::move(pCompHud);
			gRt.tier4F1PsosReady.store(true, std::memory_order_release);
			if (sharpOk)
			{
				gRt.psoSharpQuadsList = std::move(pSharpList);
				gRt.psoSharpQuadsHud = std::move(pSharpHud);
				gRt.psoSharpQuadsListW32 = std::move(pSharpListW32);
				gRt.psoSharpQuadsHudW32 = std::move(pSharpHudW32);
				gRt.hudComposeXefgRs = std::move(composeXefgRs);
				for (int full = 0; full < 2; ++full)
				{
					gRt.psoSharpXefg[full].list = std::move(pSharpXefg[full].list);
					gRt.psoSharpXefg[full].hud = std::move(pSharpXefg[full].hud);
				}
				gRt.tier4SharpPsosReady.store(true, std::memory_order_release);
			}
			if (f2Ok)
			{
				gRt.psoHudGrow = std::move(pGrow);
				gRt.psoHudNear = std::move(pNear);
				gRt.psoHudLayer = std::move(pLayer);
				gRt.psoComposeQuadsLayer = std::move(pCompLayer);
				gRt.psoComposeQuadsLayerW32 = std::move(pCompLayerW32);
				gRt.tier4F2PsosReady.store(true, std::memory_order_release);
			}
			if (bareOk)
			{
				gRt.psoBare = std::move(pBare);
				gRt.tier4BarePsosReady.store(true, std::memory_order_release);
			}
			if (madeOk)
			{
				gRt.psoMade = std::move(pMade);
				gRt.tier4MadePsosReady.store(true, std::memory_order_release);
			}
			if (gRt.composeWave32)
				LogComposeWave32Locked();
			gRt.cleanerUiGateReason = gRt.blobs.tier4Verified ? "ok" : "on_unverified";
		}
		else
		{
			gRt.cleanerUiGateReason = "pso_create_failed";
			EmitLog("cleaner_ui", R"({"state":"off","reason":"pso_create_failed"})");
		}
		gRt.tier4Compiling.store(false, std::memory_order_release);
	}

	void StartTier4PsosLocked() noexcept
	{
		if (!gRt.enabled || !gRt.device || gRt.cleanerUiLatchedOff || !gRt.blobs.tier4F1Valid)
			return;
		if (gRt.cleanerUiPsoLaunchRequested || gRt.tier4F1PsosReady.load(std::memory_order_acquire) ||
		    gRt.tier4Compiling.load(std::memory_order_acquire))
			return;
		gRt.cleanerUiPsoLaunchRequested = true;
		gRt.tier4Compiling.store(true, std::memory_order_release);
		ArmCleanerUiLatchLocked();
		try
		{
			std::thread([keep = ComPtr<ID3D12Device>(gRt.device)]() { BuildTier4PsosWorker(keep.Get()); }).detach();
		}
		catch (...)
		{
			ClearCleanerUiLatchLocked(/*markCleared=*/false);
			gRt.tier4Compiling.store(false, std::memory_order_release);
			gRt.cleanerUiGateReason = "pso_create_failed";
		}
	}

	void BuildColSharpPsosWorker(ID3D12Device* device) noexcept
	{
		// The mark of W1d's own PSOs is gone by now, and a driver can crash on these as well
		{
			std::lock_guard lock(gRt.mutex);
			if (!gRt.latchCleared)
				ArmCrashLatchLocked();
		}
		gInternalPsoCreate = true;
		const auto createRs = [&](const char* name, const std::vector<uint8_t>& dxil, ComPtr<ID3D12RootSignature>& out) {
			return CreateKernelRootSignature(device, name, dxil, out);
		};
		const auto createPso = [&](const char* name, const std::vector<uint8_t>& dxil, ComPtr<ID3D12PipelineState>& out) {
			return CreateKernelPipeline(device, name, dxil, out);
		};

		ComPtr<ID3D12RootSignature> splatRs, warp2Rs, compose2Rs;
		ComPtr<ID3D12PipelineState> pClear, pInv, pStd, pMapCols, pMapColsNormal, pSharp, pSharpW32, pHudless, pHudlessW32;
		ComPtr<ID3D12RootSignature> compose2XefgRs;
		RuntimeState::SharpXefg pSharpXefg[2];
		bool colOk = false;
		bool sharpOk = false;

		if (gRt.blobs.colSplatValid)
		{
			colOk = createRs("D12SplatClear", gRt.blobs.splatClear, splatRs) &&
			        createRs("D12MotionMapColumns", gRt.blobs.motionMapColumns, warp2Rs) &&
			        createPso("D12SplatClear", gRt.blobs.splatClear, pClear) &&
			        createPso("D12SplatInverted", gRt.blobs.splatInverted, pInv) &&
			        createPso("D12SplatStandard", gRt.blobs.splatStandard, pStd) &&
			        createPso("D12MotionMapColumns", gRt.blobs.motionMapColumns, pMapCols);
			if (colOk && !gRt.blobs.motionMapColumnsNormal.empty())
				createPso("D12MotionMapColumnsNormal", gRt.blobs.motionMapColumnsNormal, pMapColsNormal);
		}
		if (colOk && gRt.blobs.sharpValid)
		{
			sharpOk = createRs("D12SharpQuads", gRt.blobs.sharpQuads, compose2Rs) &&
			          createPso("D12SharpQuads", gRt.blobs.sharpQuads, pSharp);
			if (sharpOk && gRt.composeWave32 && !gRt.blobs.sharpQuadsW32.empty())
				createPso("D12SharpQuadsW32", gRt.blobs.sharpQuadsW32, pSharpW32); // DX-W
			if (sharpOk && !gRt.blobs.sharpQuadsHudless.empty())
				createPso("D12SharpQuadsHudless", gRt.blobs.sharpQuadsHudless, pHudless);
			if (pHudless && gRt.composeWave32 && !gRt.blobs.sharpQuadsHudlessW32.empty())
				createPso("D12SharpQuadsHudlessW32", gRt.blobs.sharpQuadsHudlessW32, pHudlessW32);
			if (const auto& own = gRt.blobs.sharpXefg[0]; sharpOk && !own.quads.empty() && createRs("D12SharpXefg", own.quads, compose2XefgRs))
				for (int full = 0; full < 2; ++full)
				{
					const auto& from = gRt.blobs.sharpXefg[full];
					if (!from.quads.empty())
						createPso(full ? "D12SharpFull" : "D12SharpXefg", from.quads, pSharpXefg[full].quads);
					if (!from.hudless.empty())
						createPso(full ? "D12SharpFullHudless" : "D12SharpXefgHudless", from.hudless, pSharpXefg[full].hudless);
				}
		}
		gInternalPsoCreate = false;

		std::lock_guard lock(gRt.mutex);
		// With W1d already in use the mark is also of its first frames: it goes with those
		if (gRt.latchArmed && !gRt.latchCleared && gRt.sm.CommittedCount() == 0u)
			ClearCrashLatchLocked(/*markCleared=*/false, /*keepRetry=*/true);
		if (colOk)
		{
			gRt.splatRs = std::move(splatRs);
			gRt.warp2Rs = std::move(warp2Rs);
			gRt.psoSplatClear = std::move(pClear);
			gRt.psoSplatInverted = std::move(pInv);
			gRt.psoSplatStandard = std::move(pStd);
			gRt.psoMotionMapColumns = std::move(pMapCols);
			gRt.psoMotionMapColumnsNormal = std::move(pMapColsNormal);
			gRt.colSplatPsosReady.store(true, std::memory_order_release);
		}
		else if (gRt.columnSplatEnabled)
		{
			gRt.columnSplatEnabled = false;
			gRt.columnSplatGateReason = "pso_create_failed";
			EmitLog("column_splat_d3d12", R"({"state":"off","reason":"pso_create_failed"})");
		}
		if (sharpOk)
		{
			gRt.compose2Rs = std::move(compose2Rs);
			gRt.psoSharpQuads = std::move(pSharp);
			gRt.psoSharpQuadsW32 = std::move(pSharpW32);
			gRt.psoSharpQuadsHudless = std::move(pHudless);
			gRt.psoSharpQuadsHudlessW32 = std::move(pHudlessW32);
			gRt.compose2XefgRs = std::move(compose2XefgRs);
			for (int full = 0; full < 2; ++full)
			{
				gRt.psoSharpXefg[full].quads = std::move(pSharpXefg[full].quads);
				gRt.psoSharpXefg[full].hudless = std::move(pSharpXefg[full].hudless);
			}
			gRt.sharpPsosReady.store(true, std::memory_order_release);
			if (gRt.composeWave32)
				LogComposeWave32Locked();
		}
		else if (gRt.sharpMotionEnabled)
		{
			gRt.sharpMotionEnabled = false;
			gRt.sharpMotionGateReason = "pso_create_failed";
			EmitLog("sharp_motion", R"({"state":"off","reason":"pso_create_failed"})");
		}
		gRt.colSharpCompiling.store(false, std::memory_order_release);
	}

	void BuildPsosWorker(ID3D12Device* device) noexcept
	{
		gInternalPsoCreate = true;
		const auto createRs = [&](const char* name, const std::vector<uint8_t>& dxil, ComPtr<ID3D12RootSignature>& out) {
			return CreateKernelRootSignature(device, name, dxil, out);
		};
		const auto createPso = [&](const char* name, const std::vector<uint8_t>& dxil, ComPtr<ID3D12PipelineState>& out) {
			return CreateKernelPipeline(device, name, dxil, out);
		};

		ComPtr<ID3D12RootSignature> warpRs, composeRs, flowRs;
		ComPtr<ID3D12PipelineState> p0, p1, p2, p3, p4, pNormal, pFull, pFlow, p16, p16Hdr;
		bool ok = createRs("D12MotionMap", gRt.blobs.motionMap, warpRs) &&
		          createRs("D12ComposeMap", gRt.blobs.composeMap, composeRs) &&
		          createPso("D12MotionMap", gRt.blobs.motionMap, p0) &&
		          createPso("D12WarpMap", gRt.blobs.warpMap, p1) &&
		          createPso("D12WarpMapHdr", gRt.blobs.warpMapHdr, p2) &&
		          createPso("D12ComposeMap", gRt.blobs.composeMap, p3) &&
		          createPso("D12ComposeQuads", gRt.blobs.composeQuads, p4);
		if (ok)
		{
			// One that isn't there or can't be made: the warps that need it stay XeFG's
			const auto createIfThere = [&](const char* name, const std::vector<uint8_t>& dxil, ComPtr<ID3D12PipelineState>& out) {
				return !dxil.empty() && createPso(name, dxil, out);
			};
			createIfThere("D12MotionMapNormal", gRt.blobs.motionMapNormal, pNormal);
			createIfThere("D12MotionMapFull", gRt.blobs.motionMapFull, pFull);
			if (!gRt.blobs.flowMap.empty() && createRs("D12FlowMap", gRt.blobs.flowMap, flowRs) && createPso("D12FlowMap", gRt.blobs.flowMap, pFlow))
			{
				createIfThere("D12WarpMap16", gRt.blobs.warpMap16, p16);
				createIfThere("D12WarpMap16Hdr", gRt.blobs.warpMap16Hdr, p16Hdr);
			}
		}
		gInternalPsoCreate = false;

		bool launchColSharpWorker = false;
		{
			std::lock_guard lock(gRt.mutex);
			// W16 lesson: clear PSO-creation crash latch immediately after PSO build completes;
			// it will be re-armed on the first Execute commit.
			if (gRt.latchArmed && !gRt.latchCleared)
				ClearCrashLatchLocked(/*markCleared=*/false, /*keepRetry=*/true);

			if (ok)
			{
				gRt.warpRs = std::move(warpRs);
				gRt.composeRs = std::move(composeRs);
				gRt.psoMotionMap = std::move(p0);
				gRt.psoWarpMap = std::move(p1);
				gRt.psoWarpMapHdr = std::move(p2);
				gRt.psoComposeMap = std::move(p3);
				gRt.psoComposeQuads = std::move(p4);
				gRt.psoMotionMapNormal = std::move(pNormal);
				gRt.psoMotionMapFull = std::move(pFull);
				gRt.flowRs = std::move(flowRs);
				gRt.psoFlowMap = std::move(pFlow);
				gRt.psoWarpMap16 = std::move(p16);
				gRt.psoWarpMap16Hdr = std::move(p16Hdr);
				gRt.psosReady.store(true, std::memory_order_release);
				launchColSharpWorker = (gRt.columnSplatEnabled || gRt.sharpMotionEnabled);
			}
			else
			{
				gRt.enabled = false;
				gRt.gateReason = "pso_create_failed";
				gRt.columnSplatEnabled = false;
				gRt.sharpMotionEnabled = false;
				EmitLog("optical_compose_d3d12", R"({"state":"off","reason":"pso_create_failed"})");
			}
			gRt.psosCompiling.store(false, std::memory_order_release);
			if (launchColSharpWorker)
				gRt.colSharpCompiling.store(true, std::memory_order_release);
			if (ok && gRt.cleanerUiAsked)
				StartTier4PsosLocked();
		}

		// Spec §4.3: compile new PSOs on a separate background thread AFTER W1d's 5 PSOs.
		if (launchColSharpWorker)
		{
			try
			{
				std::thread([keep = ComPtr<ID3D12Device>(device)]() { BuildColSharpPsosWorker(keep.Get()); }).detach();
			}
			catch (...)
			{
				std::lock_guard lock(gRt.mutex);
				gRt.colSharpCompiling.store(false, std::memory_order_release);
				gRt.columnSplatEnabled = false;
				gRt.columnSplatGateReason = "pso_create_failed";
				gRt.sharpMotionEnabled = false;
				gRt.sharpMotionGateReason = "pso_create_failed";
			}
		}
	}

	void ReplayRootState(ID3D12GraphicsCommandList* list, const CmdListCallbacks& cb,
		const xefg_unet_chain::ComputeRootState& state) noexcept
	{
		if (!state.rootSig || !cb.setRootSig) return;
		cb.setRootSig(list, state.rootSig);
		for (UINT i = 0; i < xefg_unet_chain::ComputeRootState::kMaxParams; ++i)
		{
			const auto& p = state.params[i];
			switch (p.kind)
			{
			case xefg_unet_chain::ComputeRootState::Kind::Table:
				if (cb.setRootTable) cb.setRootTable(list, i, p.table);
				break;
			case xefg_unet_chain::ComputeRootState::Kind::Constants:
				if (cb.setRootConsts && p.validMask != 0ull)
				{
					UINT pos = 0;
					while (pos < xefg_unet_chain::ComputeRootState::kMaxConstWords)
					{
						while (pos < xefg_unet_chain::ComputeRootState::kMaxConstWords && ((p.validMask & (1ull << pos)) == 0ull))
							++pos;
						if (pos >= xefg_unet_chain::ComputeRootState::kMaxConstWords) break;
						const UINT start = pos;
						while (pos < xefg_unet_chain::ComputeRootState::kMaxConstWords && ((p.validMask & (1ull << pos)) != 0ull))
							++pos;
						cb.setRootConsts(list, i, pos - start, &p.words[start], start);
					}
				}
				break;
			case xefg_unet_chain::ComputeRootState::Kind::Cbv:
				if (cb.setRootCbv) cb.setRootCbv(list, i, p.gpuVa);
				break;
			case xefg_unet_chain::ComputeRootState::Kind::Srv:
				if (cb.setRootSrv) cb.setRootSrv(list, i, p.gpuVa);
				break;
			case xefg_unet_chain::ComputeRootState::Kind::Uav:
				if (cb.setRootUav) cb.setRootUav(list, i, p.gpuVa);
				break;
			default:
				break;
			}
		}
	}

	uint32_t QueryPsoTag(ID3D12PipelineState* pso) noexcept
	{
		if (!pso) return 0u;
		uint32_t tag = 0u;
		UINT sz = sizeof(tag);
		if (SUCCEEDED(pso->GetPrivateData(kOpticalPsoTagGuid, &sz, &tag)) && sz == sizeof(tag))
			return tag;
		return 0u;
	}

	bool QueryPsoRts0(ID3D12PipelineState* pso, D3d12ColumnPolicy::Rts0TableLayout& out) noexcept
	{
		out = {};
		if (!pso) return false;
		UINT sz = sizeof(out);
		return SUCCEEDED(pso->GetPrivateData(kOpticalPsoRts0Guid, &sz, &out)) && sz == sizeof(out);
	}

	void EmitMapUavBarrier(ID3D12GraphicsCommandList* list, const CmdListCallbacks& cb) noexcept
	{
		if (!cb.resourceBarrier || !gRt.map0 || !gRt.map1) return;
		D3D12_RESOURCE_BARRIER b[2]{};
		b[0].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
		b[0].UAV.pResource = gRt.map0.Get();
		b[1].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
		b[1].UAV.pResource = gRt.map1.Get();
		gInternalBarrier = true;
		cb.resourceBarrier(list, 2u, b);
		gInternalBarrier = false;
	}

	// The game's pictures without interface for this pair, if the kernels can compare them with the shown ones pixel by pixel
	OpticalD3d12Policy::HudPicture PicturesLocked(uint32_t w, uint32_t h, uint32_t olderView, uint32_t newerView) noexcept
	{
		using OpticalD3d12Policy::HudPicture;
		if (!gRt.tier4BarePsosReady.load(std::memory_order_acquire))
			return HudPicture::None;
		if (!OpticalD3d12Policy::HudShownFormat(olderView) || !OpticalD3d12Policy::HudShownFormat(newerView))
			return HudPicture::None;
		HudPicture kinds[2]{};
		for (uint32_t i = 0; i < 2u; ++i)
		{
			ID3D12Resource* const picture = gRt.cleanerUiPictures[i];
			if (!IsCleanerUiPicture({ picture, { 0u, 0u }, { w, h } }, w, h))
				return HudPicture::None;
			kinds[i] = OpticalD3d12Policy::HudPictureOf(static_cast<uint32_t>(picture->GetDesc().Format));
		}
		return kinds[0] == kinds[1] ? kinds[0] : HudPicture::None;
	}

	static_assert(xefg_provider_desc::kComposeDescriptors == 2u * xefg_aco::Compose::kOwnSets);

	xefg_aco::ListCalls AcoCalls(const CmdListCallbacks& cb) noexcept
	{
		xefg_aco::ListCalls c{};
		c.setRootSig = cb.setRootSig;
		c.setPso = cb.setPso;
		c.setRootTable = cb.setRootTable;
		c.setRootConsts = cb.setRootConsts;
		c.resourceBarrier = cb.resourceBarrier;
		c.dispatch = cb.dispatch;
		c.copyTextureRegion = cb.copyTextureRegion;
		return c;
	}

	// What the composition by quads reads and writes, for the kernel that makes the U-Net's last step with it. False: they don't go together. t0: the texture that
	// this composition reads from the network
	bool AcoCompositionLocked(ID3D12GraphicsCommandList* list, ID3D12DescriptorHeap* heap, const D3D12_GPU_DESCRIPTOR_HANDLE (&cTbl)[8], const uint32_t (&numbers)[64],
		uint64_t t0, const OpticalD3d12Policy::D3d12DescriptorInfo& picture, xefg_aco::Composition& c) noexcept
	{
		using Info = OpticalD3d12Policy::D3d12DescriptorInfo;
		D3D12_GPU_DESCRIPTOR_HANDLE skip{}, made{};
		if (!gRt.flowMap || !gRt.map0 || !gRt.map1 || !xefg_aco::TheCompose().Textures(list, skip, made))
			return false;
		const auto of = [&](D3D12_GPU_DESCRIPTOR_HANDLE table, uint32_t offset, Info& info) {
			return xefg_provider_desc::ResolveGpuHandle(gRt.device, heap, table, offset, info) && info.resource != 0u;
		};
		Info s{}, m{}, still[2]{}, shown[2]{}, buffers[3]{};
		if (!of(skip, 0u, s) || !of(made, 0u, m) || m.resource != t0)
			return false;
		// The kernel reads each frame once: where the camera's turn is taken out and where it isn't, it has to be the same picture
		for (uint32_t i = 0; i < 2u; ++i)
			if (!of(cTbl[6u + i], 0u, still[i]) || !of(gRt.armedShown[i], 0u, shown[i]) || still[i].resource != shown[i].resource || still[i].viewFormat != shown[i].viewFormat)
				return false;
		for (uint32_t i = 0; i < 3u; ++i)
			if (!of(cTbl[1], i, buffers[i]) || buffers[i].gpuVa == 0u)
				return false;
		// Of 32 bits a pixel, which it can write without a conversion by hand
		if (picture.viewFormat != static_cast<uint32_t>(DXGI_FORMAT_R10G10B10A2_UNORM) && picture.viewFormat != static_cast<uint32_t>(DXGI_FORMAT_R8G8B8A8_UNORM) &&
		    picture.viewFormat != static_cast<uint32_t>(DXGI_FORMAT_B8G8R8A8_UNORM))
			return false;
		c.device = gRt.device;
		std::memcpy(c.numbers, numbers, sizeof(c.numbers));
		c.memory = { gRt.flowMap->GetGPUVirtualAddress(), gRt.map0->GetGPUVirtualAddress(), gRt.map1->GetGPUVirtualAddress(),
			buffers[0].gpuVa, buffers[1].gpuVa, buffers[2].gpuVa };
		c.picture = cTbl[2];
		c.older = gRt.armedShown[0], c.newer = gRt.armedShown[1];
		c.motion = gRt.armedWarpTables[3];
		c.noise = { gRt.armedWarpTables[5].ptr + 4ull * gRt.device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) };
		c.format = picture.viewFormat;
		c.skip = s.resource;
		c.user = heap;
		c.own = [](void* user, uint32_t index, D3D12_CPU_DESCRIPTOR_HANDLE& cpu, D3D12_GPU_DESCRIPTOR_HANDLE& gpu) noexcept {
			return index < xefg_provider_desc::kComposeDescriptors &&
				xefg_provider_desc::OwnDescriptor(gRt.device, static_cast<ID3D12DescriptorHeap*>(user),
					xefg_provider_desc::kShownDescriptors + xefg_provider_desc::kOutputDescriptors + index, cpu, gpu);
		};
		return true;
	}

	// Views of the shown pictures for this pair, in XeFG's heap and as XeFG makes them. There is room for those of many pairs, so the ones that
	// the GPU still reads stay
	bool ShownViewsLocked(ID3D12DescriptorHeap* heap, uint32_t w, uint32_t h) noexcept
	{
		auto& views = gRt.shownViews;
		if (views.heap == heap && views.pair == gRt.execRealPair && views.of[0] == gRt.cleanerUiShown[0] && views.of[1] == gRt.cleanerUiShown[1])
			return true;
		views = {};
		if (!gRt.device || !gRt.shownView || !gRt.execRealPair)
			return false;
		const auto kind = OpticalD3d12Policy::HudPictureOf(gRt.shownView);
		const uint32_t first = 2u * (gRt.shownViewsMade % (xefg_provider_desc::kShownDescriptors / 2u));
		D3D12_CPU_DESCRIPTOR_HANDLE cpu[2]{};
		D3D12_GPU_DESCRIPTOR_HANDLE gpu[2]{};
		for (uint32_t i = 0; i < 2u; ++i)
		{
			ID3D12Resource* const shown = gRt.cleanerUiShown[i];
			if (!IsCleanerUiPicture({ shown, { 0u, 0u }, { w, h } }, w, h) ||
				OpticalD3d12Policy::HudPictureOf(static_cast<uint32_t>(shown->GetDesc().Format)) != kind ||
				!xefg_provider_desc::OwnDescriptor(gRt.device, heap, first + i, cpu[i], gpu[i]))
				return false;
		}
		D3D12_SHADER_RESOURCE_VIEW_DESC d{};
		d.Format = static_cast<DXGI_FORMAT>(gRt.shownView);
		d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
		d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
		d.Texture2D.MipLevels = 1u;
		for (uint32_t i = 0; i < 2u; ++i)
			gRt.device->CreateShaderResourceView(gRt.cleanerUiShown[i], &d, cpu[i]);
		++gRt.shownViewsMade;
		views = { heap, { gRt.cleanerUiShown[0], gRt.cleanerUiShown[1] }, gRt.execRealPair, { gpu[0], gpu[1] } };
		return true;
	}

	// The game's picture for this frame in place of XeFG's output, by a view of its own in XeFG's heap, as XeFG made the one of its output
	bool OfferedViewLocked(ID3D12DescriptorHeap* heap, const OpticalD3d12Policy::D3d12DescriptorInfo& output, D3D12_GPU_DESCRIPTOR_HANDLE& table) noexcept
	{
		if (!gOffered.resource || !gRt.device || gIntoOutputMeasureSuspended.load(std::memory_order_acquire) || !output.isUav || output.isBuffer ||
			output.viewFormat == 0u || output.mip != 0u || output.layer != 0u)
			return false;
		const D3D12_RESOURCE_DESC d = gOffered.resource->GetDesc();
		if (d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || static_cast<uint32_t>(d.Format) != output.viewFormat || d.Width != output.width ||
			d.Height != output.height || (d.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) == 0)
			return false;
		D3D12_CPU_DESCRIPTOR_HANDLE cpu{};
		D3D12_GPU_DESCRIPTOR_HANDLE gpu{};
		const uint32_t at = xefg_provider_desc::kShownDescriptors + gRt.outputViewsMade % xefg_provider_desc::kOutputDescriptors;
		if (!xefg_provider_desc::OwnDescriptor(gRt.device, heap, at, cpu, gpu))
			return false;
		D3D12_UNORDERED_ACCESS_VIEW_DESC view{};
		view.Format = d.Format;
		view.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
		gRt.device->CreateUnorderedAccessView(gOffered.resource, nullptr, &view, cpu);
		++gRt.outputViewsMade;
		table = gpu;
		return true;
	}

	// Both pictures into their buffers, unless the older one is still there from the pair before. A buffer is only written once for a pair, and
	// nobody has used it in this command list by then: it's in the state that every buffer begins in
	void CopyPicturesLocked(ID3D12GraphicsCommandList* list, const CmdListCallbacks& cb, uint32_t w, uint32_t h, uint32_t pair, uint32_t now) noexcept
	{
		const uint32_t was = now ^ 1u;
		ID3D12Resource* const older = gRt.cleanerUiPictures[0];
		ID3D12Resource* const newer = gRt.cleanerUiPictures[1];
		const bool hasOlder = gRt.pictureOf[was].resource == older && gRt.pictureOf[was].pair + 1u == pair;
		const bool hasNewer = gRt.pictureOf[now].resource == newer && gRt.pictureOf[now].pair == pair;
		const auto copy = [&](uint32_t into, ID3D12Resource* picture) {
			D3D12_TEXTURE_COPY_LOCATION to{}, from{};
			to.pResource = gRt.barePicture[into].Get();
			to.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
			to.PlacedFootprint.Footprint.Format = static_cast<DXGI_FORMAT>(OpticalD3d12Policy::HudPictureCopyFormat(static_cast<uint32_t>(picture->GetDesc().Format)));
			to.PlacedFootprint.Footprint.Width = w;
			to.PlacedFootprint.Footprint.Height = h;
			to.PlacedFootprint.Footprint.Depth = 1u;
			to.PlacedFootprint.Footprint.RowPitch = OpticalD3d12Policy::HudPicturePitch(w);
			from.pResource = picture;
			from.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
			EmitResourceTransition(list, cb, picture, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_SOURCE);
			cb.copyTextureRegion(list, &to, 0u, 0u, 0u, &from, nullptr);
			EmitResourceTransition(list, cb, picture, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
			EmitResourceTransition(list, cb, gRt.barePicture[into].Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
			gRt.pictureOf[into] = { picture, pair };
		};
		if (!hasOlder)
		{
			copy(was, older);
			gRt.pictureOf[was].pair = pair - 1u; // it was the newer one of that one
		}
		if (!hasNewer)
			copy(now, newer);
	}

	void EmitColsUavBarrier(ID3D12GraphicsCommandList* list, const CmdListCallbacks& cb) noexcept
	{
		if (!cb.resourceBarrier || !gRt.cols) return;
		D3D12_RESOURCE_BARRIER b{};
		b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
		b.UAV.pResource = gRt.cols.Get();
		gInternalBarrier = true;
		cb.resourceBarrier(list, 1u, &b);
		gInternalBarrier = false;
	}

	// The motion map of a kind of warp, from XeFG's splat or from the one by columns. Null: there is none
	ID3D12PipelineState* MotionMapFor(const OpticalD3d12Policy::WarpKind& kind, bool columns) noexcept
	{
		if (kind.fullMotion)
			return columns ? nullptr : gRt.psoMotionMapFull.Get(); // nothing is looked for there, so nothing to save
		if (columns)
			return (kind.normalDepth ? gRt.psoMotionMapColumnsNormal : gRt.psoMotionMapColumns).Get();
		return (kind.normalDepth ? gRt.psoMotionMapNormal : gRt.psoMotionMap).Get();
	}

	ID3D12PipelineState* WarpFor(const OpticalD3d12Policy::WarpKind& kind, bool hdr) noexcept
	{
		if (kind.model16)
			return (hdr ? gRt.psoWarpMap16Hdr : gRt.psoWarpMap16).Get();
		return (hdr ? gRt.psoWarpMapHdr : gRt.psoWarpMap).Get();
	}

	// Why the splat by columns isn't for the last warp, null if it is. Model 16 has another splat of its own
	const char* NoColumnsReason() noexcept
	{
		if (gRt.lastKind.model16)
			return "model16";
		if (gRt.lastKind.fullMotion)
			return "mv_same_size_as_output";
		if (gRt.lastKind.normalDepth && gRt.colSplatPsosReady.load(std::memory_order_acquire) && !gRt.psoMotionMapColumnsNormal)
			return "needs_inverted_depth";
		return nullptr;
	}

	bool HasKernelsFor(const OpticalD3d12Policy::WarpKind& kind) noexcept
	{
		return MotionMapFor(kind, false) && WarpFor(kind, false) && WarpFor(kind, true) && (!kind.model16 || (gRt.flowRs && gRt.psoFlowMap));
	}

	// XeFG's own warp runs, and why: for the menu, and once for each in the log
	void NoteStockWarp(uint32_t program, const char* reason) noexcept
	{
		static constexpr const char* passing[] = { "compiling", "measure_suspended", "second_warp", "ring_full" };
		if (std::any_of(std::begin(passing), std::end(passing), [&](const char* r) { return std::strcmp(r, reason) == 0; }))
			return;
		gRt.seenWarpProgram = program;
		gRt.seenWarpReason = reason;
		if (gRt.loggedSkipReasons.insert(std::to_string(program) + reason).second)
			EmitLog("optical_compose_d3d12_warp", R"({"program":)" + std::to_string(program) + R"(,"reason":")" + reason + R"("})");
	}

	bool NeedsColumnSplatLocked() noexcept
	{
		if (gRt.deviceInitialized)
			return gRt.enabled && (gRt.columnSplatEnabled || gRt.sharpMotionEnabled);
		return Requested() && (RequestedColumnSplat() || RequestedSharpMotion());
	}

	bool FindRts0RegisterBinding(
		const D3d12ColumnPolicy::Rts0TableLayout& layout,
		uint8_t rangeType,
		uint32_t regIndex,
		uint8_t& outParamIndex,
		uint32_t& outOffsetInTable) noexcept
	{
		for (uint32_t i = 0; i < layout.rangeCount; ++i)
		{
			const auto& r = layout.ranges[i];
			if (r.rangeType == rangeType && r.registerSpace == 0u &&
			    regIndex >= r.baseRegister && regIndex < r.baseRegister + r.numDescriptors)
			{
				outParamIndex = r.paramIndex;
				outOffsetInTable = r.offsetInTable + (regIndex - r.baseRegister);
				return true;
			}
		}
		return false;
	}

	void CheckOtherReaderDispatchLocked(
		ID3D12PipelineState* currentPso,
		ID3D12DescriptorHeap* heap,
		const xefg_unet_chain::ComputeRootState& hostRootState) noexcept
	{
		if (!NeedsColumnSplatLocked())
			return;
		if (gRt.colTracker.IsSessionDisabled() ||
		    gRt.colTracker.GetLearnState() == D3d12ColumnPolicy::LearnState::Disabled)
			return;

		D3d12ColumnPolicy::Rts0TableLayout layout{};
		const bool hasRts0 = QueryPsoRts0(currentPso, layout);
		bool unresolvedTable = (!hasRts0 || !layout.valid || layout.hasUnboundedOrOverflow);
		bool readsSplat = false;

		const uint64_t watchRes = (gRt.colTracker.LearnedKey().resource != 0ull)
			? gRt.colTracker.LearnedKey().resource
			: gRt.execLastSplatResource;

		if (!unresolvedTable && watchRes != 0ull && heap && gRt.device)
		{
			for (uint32_t rIdx = 0; rIdx < layout.rangeCount && !readsSplat && !unresolvedTable; ++rIdx)
			{
				const auto& r = layout.ranges[rIdx];
				if (r.paramIndex >= xefg_unet_chain::ComputeRootState::kMaxParams ||
				    hostRootState.params[r.paramIndex].kind != xefg_unet_chain::ComputeRootState::Kind::Table)
				{
					unresolvedTable = true;
					break;
				}
				const D3D12_GPU_DESCRIPTOR_HANDLE tbl = hostRootState.params[r.paramIndex].table;
				for (uint32_t d = 0; d < r.numDescriptors; ++d)
				{
					OpticalD3d12Policy::D3d12DescriptorInfo info{};
					if (xefg_provider_desc::ResolveGpuHandle(gRt.device, heap, tbl, r.offsetInTable + d, info) &&
					    info.resource == watchRes)
					{
						readsSplat = true;
						break;
					}
				}
			}
		}

		const auto prevLearn = gRt.colTracker.GetLearnState();
		const uint64_t prevBoth = gRt.colTracker.BothCount();
		gRt.colTracker.OnOtherDispatch(readsSplat, unresolvedTable, gRt.sm.MutableRing());

		// If an already-committed slot switched to `both` mode mid-flight, sync its triplets immediately.
		if (gRt.colTracker.BothCount() != prevBoth && gRt.colTracker.HasActiveSlot())
			SyncAllSlotTriplets(gRt.colTracker.ActiveSlot());

		if (prevLearn != D3d12ColumnPolicy::LearnState::Disabled &&
		    gRt.colTracker.GetLearnState() == D3d12ColumnPolicy::LearnState::Disabled &&
		    !gRt.loggedColOff)
		{
			gRt.loggedColOff = true;
			EmitLog("column_splat_d3d12",
				std::string(R"({"state":"off","reason":")") + gRt.colTracker.LearnReason() + R"("})");
		}
	}
#endif
} // namespace

void SetLog(LogFunction log) noexcept
{
	gLog.store(log, std::memory_order_release);
}

void Configure(
	bool iniEnabled,
	bool isVulkanRoute,
	const std::filesystem::path& deltaFgDir,
	const std::filesystem::path& latchDir,
	bool iniColumnSplat,
	bool iniSharpMotion,
	bool iniCleanerUiRequested,
	bool iniCleanerUiLayer,
	bool iniComposeWave32) noexcept
{
#if defined(_WIN32) || defined(XEFG_LINUX_SYNTAX_CHECK)
	std::lock_guard lock(gRt.mutex);
	gRt.configured = true;
	gRt.iniEnabled = iniEnabled;
	gRt.iniColumnSplat = iniColumnSplat;
	gRt.iniSharpMotion = iniSharpMotion;
	gRt.iniCleanerUiRequested = iniCleanerUiRequested;
	gRt.iniCleanerUiLayer = iniCleanerUiLayer;
	gRt.iniComposeWave32 = iniComposeWave32;
	gRt.isVulkanRoute = isVulkanRoute;
	gRt.deltaFgDir = deltaFgDir;
	gRt.latchPath = latchDir / "optical_compose_d3d12_crash_latch.txt";
	gRt.cleanerUiLatchPath = latchDir / "cleaner_ui_d3d12_crash_latch.txt";
	gRt.probeActive = xefg_provider_desc::ProbeEnvEnabled();
#else
	(void)iniEnabled; (void)isVulkanRoute; (void)deltaFgDir; (void)latchDir;
	(void)iniColumnSplat; (void)iniSharpMotion; (void)iniCleanerUiRequested; (void)iniCleanerUiLayer; (void)iniComposeWave32;
#endif
}

Status GetStatus() noexcept
{
	Status s{};
#if defined(_WIN32) || defined(XEFG_LINUX_SYNTAX_CHECK)
	std::lock_guard lock(gRt.mutex);
	s.enabled = gRt.enabled;
	s.active = gRt.enabled && gRt.psosReady.load(std::memory_order_acquire) &&
	           !gRt.sm.IsSessionDisabled() && !gRt.sm.IsNeverMatched() && gRt.seenWarpReason.empty();
	s.compiling = gRt.psosCompiling.load(std::memory_order_acquire);
	s.probeActive = gRt.probeActive;
	s.measureSuspended = gMeasureSuspended.load(std::memory_order_acquire);
	s.warps = gRt.sm.WarpCount();
	s.committed = gRt.sm.CommittedCount();
	s.abandoned = gRt.sm.AbandonedCount();
	s.quads = gRt.sm.QuadsCount();
	s.hdr = gRt.sm.HdrCount();
	s.reason = gRt.gateReason;
	s.lastReason = gRt.sm.LastReason();

	s.warpProgram = gRt.seenWarpProgram;
	s.stockWarpReason = gRt.seenWarpReason;
	s.onlyForCleanerUi = gRt.enabled && gRt.onlyForCleanerUi;
	s.heldBack = s.onlyForCleanerUi && gRt.latchedNotNeeded;

	// ColumnSplat status (usable is independent of M1 suspend flag per Spec §7.1)
	const bool colReady = gRt.colSplatPsosReady.load(std::memory_order_acquire);
	const bool colCompiling = gRt.colSharpCompiling.load(std::memory_order_acquire);
	const auto learnState = gRt.colTracker.GetLearnState();
	const char* const noColumns = NoColumnsReason();
	const bool columnsCan = colReady && !noColumns && !gRt.colTracker.IsSessionDisabled();
	s.columnSplatEnabled = gRt.columnSplatEnabled;
	s.columnSplatCompiling = gRt.columnSplatEnabled && colCompiling;
	s.columnSplatLearning = gRt.columnSplatEnabled && columnsCan &&
	                        learnState == D3d12ColumnPolicy::LearnState::Learning;
	s.columnSplatActive = gRt.columnSplatEnabled && s.active && columnsCan &&
	                      learnState == D3d12ColumnPolicy::LearnState::Learned;
	s.columnSplatUsable = gRt.columnSplatEnabled && s.active && columnsCan &&
	                      gRt.colTracker.IsUsableForMeasure();
	s.columnSplatMeasureSuspended = gColumnSplatMeasureSuspended.load(std::memory_order_acquire);
	s.columnSplatColumns = gRt.colTracker.ColumnsCount();
	s.columnSplatStock = gRt.colTracker.StockCount();
	s.columnSplatBoth = gRt.colTracker.BothCount();
	if (!gRt.columnSplatEnabled)
		s.columnSplatReason = gRt.columnSplatGateReason;
	else if (gRt.colTracker.IsSessionDisabled())
		s.columnSplatReason = gRt.colTracker.SessionReason();
	else if (colCompiling || !colReady)
		s.columnSplatReason = "compiling";
	else if (noColumns)
		s.columnSplatReason = noColumns;
	else if (learnState == D3d12ColumnPolicy::LearnState::Learning)
		s.columnSplatReason = "learning";
	else if (learnState == D3d12ColumnPolicy::LearnState::Disabled)
		s.columnSplatReason = gRt.colTracker.LearnReason();
	else
		s.columnSplatReason = gRt.colTracker.LastReason();

	// SharpMotion status (usable is independent of M1 suspend flag per Spec §7.1). It goes by the columns, or by the splat of XeFG's warp
	const bool sharpReady = gRt.sharpPsosReady.load(std::memory_order_acquire);
	s.sharpMotionEnabled = gRt.sharpMotionEnabled;
	s.sharpMotionUsable = gRt.sharpMotionEnabled && s.active && sharpReady && gRt.lastComposeSharp;
	s.sharpMotionActive = s.sharpMotionUsable;
	s.sharpMotionMeasureSuspended = gSharpMotionMeasureSuspended.load(std::memory_order_acquire);
	s.sharpMotionColumns = gRt.sharpColumnsCount;
	s.sharpMotionPlain = gRt.sharpPlainCount;
	if (!gRt.sharpMotionEnabled)
		s.sharpMotionReason = gRt.sharpMotionGateReason;
	else if (colCompiling || !sharpReady)
		s.sharpMotionReason = "compiling";
	else
		s.sharpMotionReason = (gRt.sharpLastReason == "none") ? "waiting" : gRt.sharpLastReason;

	// Tier 4 Cleaner UI status (usable is independent of M1 suspend flag per Spec §7.1)
	const bool t4F1Ready = gRt.tier4F1PsosReady.load(std::memory_order_acquire);
	const bool t4F2Ready = gRt.tier4F2PsosReady.load(std::memory_order_acquire);
	const bool t4Compiling = gRt.tier4Compiling.load(std::memory_order_acquire);
	const bool t4Failed = gRt.cleanerUiPsoLaunchRequested && !t4F1Ready && !t4Compiling;
	OpticalD3d12Policy::CleanerUiGateInputs cIn{};
	cIn.opticalEnabled = gRt.enabled;
	cIn.opticalActive = s.active;
	// 60 real frames at the most of 6x. Held back for a measurement isn't gone
	cIn.opticalCommitting = s.committed != 0u && (gRt.latchedSuspend || gRt.execSeq - gRt.lastOpticalCommitExec <= 300u);
	cIn.quads = !gRt.lastComposeKnown || gRt.lastComposeUseQuads || gRt.lastComposeOwnUi;
	cIn.oddSize = gRt.lastOutputOdd;
	cIn.crashLatched = gRt.cleanerUiLatchedOff;
	cIn.f1ProgramsValid = gRt.blobs.tier4F1Valid && !t4Failed && (t4F1Ready || t4Compiling || !gRt.cleanerUiPsoLaunchRequested);
	cIn.f2ProgramsValid = gRt.blobs.tier4F2Valid && t4F2Ready;
	cIn.compiling = t4Compiling || (gRt.enabled && !t4F1Ready && !t4Failed && gRt.blobs.tier4F1Valid && gRt.cleanerUiAsked);
	cIn.measureSuspended = gCleanerUiMeasureSuspended.load(std::memory_order_acquire);
	cIn.forceDisableForMeasure = gForceDisableCleanerUiForMeasure.load(std::memory_order_acquire);
	cIn.layerRequested = gRt.iniCleanerUiLayer;
	const auto cGate = OpticalD3d12Policy::EvaluateCleanerUiGate(cIn);
	s.composedIntoOutput = gRt.composedIntoOutput;
	s.cleanerUiEnabled = gRt.enabled && gRt.blobs.tier4F1Valid && !gRt.cleanerUiLatchedOff && !t4Failed;
	s.cleanerUiCompiling = t4Compiling;
	s.cleanerUiUsable = cGate.usable && t4F1Ready;
	s.cleanerUiFrames = gRt.cleanerUiCommits + gRt.cleanerUiNothings;
	s.cleanerUiActive = s.cleanerUiUsable && cGate.active && s.cleanerUiFrames > 0;
	s.cleanerUiLayerActive = s.cleanerUiActive && cGate.layerUsable && gRt.cleanerUiLayerCommits > 0;
	s.cleanerUiMeasureSuspended = cIn.measureSuspended;
	s.cleanerUiLayerFrames = gRt.cleanerUiLayerCommits;
	s.cleanerUiLastHudPct = gRt.cleanerUiLastHudPct;
	s.cleanerUiLastDragPct = gRt.cleanerUiLastDragPct;
	s.cleanerUiLastLayerPct = gRt.cleanerUiLastLayerPct;
	// They are made with the others: up to then as far as it's known
	s.cleanerUiByPicture = t4F1Ready ? gRt.tier4BarePsosReady.load(std::memory_order_acquire) : s.cleanerUiEnabled && gRt.blobs.tier4BareValid;
	s.cleanerUiBy = gRt.cleanerUiBy;
	s.cleanerUiJudges = s.cleanerUiByPicture && !gRt.watchedByAlpha && gHudColors.Judges(gRt.bareWatch.By());
	s.cleanerUiCanFeed = s.cleanerUiActive && gRt.cleanerUiCanFeed;
	if (t4Failed)
		s.cleanerUiReason = gRt.cleanerUiGateReason;
	else if (!t4F1Ready && !t4Compiling && gRt.blobs.tier4F1Valid && gRt.enabled && !gRt.cleanerUiLatchedOff)
		s.cleanerUiReason = "waiting";
	else
		s.cleanerUiReason = cGate.reason;

	// DX-W status (usable is independent of M1 suspend flag per Spec §7.1)
	s.composeWave32Enabled = gRt.composeWave32;
	s.composeWave32Usable = gRt.composeWave32 && s.active && gRt.lastComposeHasWave32;
	s.composeWave32Commits = gRt.composeWave32Commits;
	if (!gRt.composeWave32)
		s.composeWave32Reason = gRt.composeWave32Reason;
	else if (s.composeWave32Usable)
		s.composeWave32Reason = "ok";
	else if (colCompiling || t4Compiling)
		s.composeWave32Reason = "compiling";
	else
		s.composeWave32Reason = "not_used"; // neither Sharper motion nor Cleaner UI is composing, or the pipeline couldn't be made
#endif
	return s;
}

bool IsEnabledOrProbe() noexcept
{
#if defined(_WIN32) || defined(XEFG_LINUX_SYNTAX_CHECK)
	std::lock_guard lock(gRt.mutex);
	return gRt.enabled || gRt.probeActive;
#else
	return false;
#endif
}

bool NeedsColumnSplat() noexcept
{
#if defined(_WIN32) || defined(XEFG_LINUX_SYNTAX_CHECK)
	std::lock_guard lock(gRt.mutex);
	return NeedsColumnSplatLocked();
#else
	return false;
#endif
}

bool WantsColumnSplat() noexcept
{
#if defined(_WIN32) || defined(XEFG_LINUX_SYNTAX_CHECK)
	std::lock_guard lock(gRt.mutex);
	return gRt.deviceInitialized ? gRt.enabled && gRt.columnSplatEnabled && !gRt.colTracker.IsSessionDisabled() : Requested() && RequestedColumnSplat();
#else
	return false;
#endif
}

void SetMeasureSuspended(bool suspended) noexcept
{
	gMeasureSuspended.store(suspended, std::memory_order_release);
}

void SetDebugLines(bool on) noexcept
{
	gDebugLines.store(on, std::memory_order_release);
}

bool IsMeasureSuspended() noexcept
{
	return gMeasureSuspended.load(std::memory_order_acquire);
}

void SetColumnSplatMeasureSuspended(bool suspended) noexcept
{
	gColumnSplatMeasureSuspended.store(suspended, std::memory_order_release);
}

bool IsColumnSplatMeasureSuspended() noexcept
{
	return gColumnSplatMeasureSuspended.load(std::memory_order_acquire);
}

void SetSharpMotionMeasureSuspended(bool suspended) noexcept
{
	gSharpMotionMeasureSuspended.store(suspended, std::memory_order_release);
}

bool IsSharpMotionMeasureSuspended() noexcept
{
	return gSharpMotionMeasureSuspended.load(std::memory_order_acquire);
}

void SetForceDisableSharpForMeasure(bool forceDisable) noexcept
{
	gForceDisableSharpForMeasure.store(forceDisable, std::memory_order_release);
}

void SetCleanerUiMeasureSuspended(bool suspended) noexcept
{
	gCleanerUiMeasureSuspended.store(suspended, std::memory_order_release);
}

bool IsCleanerUiMeasureSuspended() noexcept
{
	return gCleanerUiMeasureSuspended.load(std::memory_order_acquire);
}

void SetForceDisableCleanerUiForMeasure(bool forceDisable) noexcept
{
	gForceDisableCleanerUiForMeasure.store(forceDisable, std::memory_order_release);
}

void SetCleanerUiNeedsComposition(bool needs) noexcept
{
	gCleanerUiNeedsIt.store(needs, std::memory_order_release);
}

void SetIntoOutputMeasureSuspended(bool suspended) noexcept
{
	gIntoOutputMeasureSuspended.store(suspended, std::memory_order_release);
}

void SetComposeWave32MeasureSuspended(bool suspended) noexcept
{
	gComposeWave32MeasureSuspended.store(suspended, std::memory_order_release);
}

void EnsureCleanerUiPsosStarted() noexcept
{
#if defined(_WIN32) || defined(XEFG_LINUX_SYNTAX_CHECK)
	std::lock_guard lock(gRt.mutex);
	gRt.cleanerUiAsked = true;
	if (gRt.enabled && gRt.psosReady.load(std::memory_order_acquire))
		StartTier4PsosLocked();
#endif
}

bool ConsumeCleanerUiStats(CleanerUiStatsSample& out) noexcept
{
#if defined(_WIN32) || defined(XEFG_LINUX_SYNTAX_CHECK)
	std::lock_guard lock(gRt.mutex);
	if (gRt.pendingStatsSamples.empty())
		return false;
	out = gRt.pendingStatsSamples.front();
	gRt.pendingStatsSamples.erase(gRt.pendingStatsSamples.begin());
	return true;
#else
	(void)out;
	return false;
#endif
}

void OnCleanShutdown(bool deviceLost) noexcept
{
#if defined(_WIN32) || defined(XEFG_LINUX_SYNTAX_CHECK)
	std::lock_guard lock(gRt.mutex);
	if (gRt.latchArmed && !gRt.latchCleared && !deviceLost)
		ClearCrashLatchLocked(/*markCleared=*/false);
	if (gRt.cleanerUiLatchArmed && !gRt.cleanerUiLatchCleared && !deviceLost)
		ClearCleanerUiLatchLocked(/*markCleared=*/false);
#else
	(void)deviceLost;
#endif
}

#if defined(_WIN32) || defined(XEFG_LINUX_SYNTAX_CHECK)

bool IsInternalPsoCreation() noexcept
{
	return gInternalPsoCreate;
}

void InitForDevice(ID3D12Device* device) noexcept
{
	if (!device) return;
	std::lock_guard lock(gRt.mutex);
	if (gRt.deviceInitialized)
		return;
	gRt.deviceInitialized = true;
	gRt.device = device;

	D3D12_FEATURE_DATA_SHADER_MODEL sm{ D3D_SHADER_MODEL_6_4 };
	const uint32_t highestSm = SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof(sm)))
		? static_cast<uint32_t>(sm.HighestShaderModel) : 0u;

	D3D12_FEATURE_DATA_D3D12_OPTIONS1 opt1{};
	const bool hasOpt1 = SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, &opt1, sizeof(opt1)));
	const uint32_t waveMin = hasOpt1 ? opt1.WaveLaneCountMin : 0u;
	const uint32_t waveMax = hasOpt1 ? opt1.WaveLaneCountMax : 0u;

	bool latched = false;
	if (Requested() && !gRt.latchPath.empty())
	{
		xefg_crash_latch::CrashLatchRecord stored{};
		if (std::ifstream in(gRt.latchPath); in)
		{
			std::ostringstream ss;
			ss << in.rdbuf();
			stored = xefg_crash_latch::ParseCrashLatchRecord(ss.str());
		}
		const auto decLatch = gRt.crashLatch.Begin(stored, BuildLatchKey(device), /*force=*/false);
		latched = (decLatch == xefg_crash_latch::CrashLatchDecision::LatchedOff);
	}
	if (Requested() && !gRt.cleanerUiLatchPath.empty())
	{
		xefg_crash_latch::CrashLatchRecord stored{};
		if (std::ifstream in(gRt.cleanerUiLatchPath); in)
		{
			std::ostringstream ss;
			ss << in.rdbuf();
			stored = xefg_crash_latch::ParseCrashLatchRecord(ss.str());
		}
		const auto decHudLatch = gRt.cleanerUiCrashLatch.Begin(stored, BuildLatchKey(device), /*force=*/false);
		gRt.cleanerUiLatchedOff = (decHudLatch == xefg_crash_latch::CrashLatchDecision::LatchedOff);
		if (gRt.cleanerUiLatchedOff)
		{
			gRt.cleanerUiGateReason = "latched";
			EmitLog("cleaner_ui", R"({"state":"off","reason":"latched"})");
		}
	}

	// Read once and only when asked for: the worker below uses these bytes without the lock.
	if (Requested())
		LoadShaderBlobs(gRt.deltaFgDir, RequestedComposeWave32(), gRt.blobs);

	OpticalD3d12Policy::OpticalD3d12GateInputs in{};
	in.envOverride = ReadEnvSwitch(L"XEFG_OPTICAL_COMPOSE_D3D12");
	in.iniEnabled = gRt.iniEnabled || gRt.iniCleanerUiRequested;
	in.isVulkanRoute = gRt.isVulkanRoute;
	in.shaderModel = highestSm;
	in.waveLaneMin = waveMin;
	in.waveLaneMax = waveMax;
	in.crashLatched = latched;
	in.programsValid = gRt.blobs.valid;
	in.dispatchDumpEnabled = xefg_provider_desc::DispatchDumpEnvEnabled();
	in.d3d12OpticalVerified = gRt.blobs.verified;

	const auto dec = OpticalD3d12Policy::EvaluateOpticalD3d12Gate(in);
	gRt.enabled = dec.enabled;
	gRt.gateReason = dec.reason;
	EmitLog("optical_compose_d3d12",
		std::string(R"({"state":")") + (dec.enabled ? "on" : "off") + R"(","reason":")" + dec.reason + R"("})");

	// Evaluate ColumnSplat & SharpMotion gates (require W1d enabled + respective blobs).
	const bool wantColSplat = RequestedColumnSplat();
	const bool wantSharp = RequestedSharpMotion();
	if (!gRt.enabled)
	{
		gRt.columnSplatEnabled = false;
		gRt.columnSplatGateReason = wantColSplat ? "no_optical" : "off";
		gRt.sharpMotionEnabled = false;
		gRt.sharpMotionGateReason = wantSharp ? "no_optical" : "off";
	}
	else
	{
		if (!wantColSplat)
		{
			gRt.columnSplatEnabled = false;
			gRt.columnSplatGateReason = "off";
		}
		else if (!gRt.blobs.colSplatValid)
		{
			gRt.columnSplatEnabled = false;
			gRt.columnSplatGateReason = "no_program";
			EmitLog("column_splat_d3d12", R"({"state":"off","reason":"no_program"})");
		}
		else
		{
			gRt.columnSplatEnabled = true;
			gRt.columnSplatGateReason = gRt.blobs.colSharpVerified ? "learning" : "on_unverified";
		}

		if (!wantSharp)
		{
			gRt.sharpMotionEnabled = false;
			gRt.sharpMotionGateReason = "off";
		}
		else if (!gRt.blobs.sharpValid)
		{
			gRt.sharpMotionEnabled = false;
			gRt.sharpMotionGateReason = "no_program";
			EmitLog("sharp_motion", R"({"state":"off","reason":"no_program"})");
		}
		else
		{
			gRt.sharpMotionEnabled = true;
			gRt.sharpMotionGateReason = gRt.blobs.colSharpVerified ? "waiting" : "on_unverified";
		}
	}
	gRt.onlyForCleanerUi = gRt.enabled && !RequestedByOption() && !gRt.columnSplatEnabled && !gRt.sharpMotionEnabled;

	if (RequestedComposeWave32())
	{
		// Asked with 6.6 in a call of its own: a runtime that doesn't know it refuses the whole question
		D3D12_FEATURE_DATA_SHADER_MODEL sm66{ D3D_SHADER_MODEL_6_6 };
		OpticalD3d12Policy::ComposeWave32Inputs w{};
		w.envOverride = ReadEnvSwitch(L"XEFG_COMPOSE_WAVE32");
		w.iniEnabled = gRt.iniComposeWave32;
		w.isRdna2 = adapter_arch::ClassifyAdapter(device->GetAdapterLuid()) == VulkanPolicy::AmdArch::Rdna2;
		w.shaderModel = SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm66, sizeof(sm66)))
			? static_cast<uint32_t>(sm66.HighestShaderModel) : 0u;
		w.waveOps = hasOpt1 && opt1.WaveOps;
		w.waveLaneMin = waveMin;
		w.waveLaneMax = waveMax;
		w.programsValid = !gRt.blobs.sharpQuadsW32.empty() || !gRt.blobs.sharpQuadsListW32.empty() ||
			!gRt.blobs.sharpQuadsHudW32.empty() || !gRt.blobs.composeQuadsLayerW32.empty();
		const auto wDec = OpticalD3d12Policy::EvaluateComposeWave32Gate(w);
		gRt.composeWave32 = gRt.enabled && wDec.enabled;
		gRt.composeWave32Reason = !wDec.enabled ? wDec.reason : (gRt.enabled ? "ok" : "no_optical");
		if (!gRt.composeWave32)
			EmitLog("compose_wave32", R"({"state":"off","reason":")" + gRt.composeWave32Reason + R"("})");
	}

	// Spec §3.2: install descriptor/placed hooks ONLY when W1d or probe is enabled at startup.
	if (gRt.enabled || gRt.probeActive)
	{
		if (!xefg_provider_desc::InstallDeviceHooks(device, gRt.enabled, gRt.probeActive))
		{
			if (gRt.enabled)
			{
				TurnOff("hook_failed");
			}
			return;
		}
	}

	if (!gRt.enabled)
		return;

	D3D12_INDIRECT_ARGUMENT_DESC arg{};
	arg.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH;
	D3D12_COMMAND_SIGNATURE_DESC sigDesc{};
	sigDesc.ByteStride = sizeof(D3D12_DISPATCH_ARGUMENTS);
	sigDesc.NumArgumentDescs = 1;
	sigDesc.pArgumentDescs = &arg;
	if (FAILED(device->CreateCommandSignature(&sigDesc, nullptr, IID_PPV_ARGS(&gRt.dispatchSig))) ||
	    !EnsureUploadRing(device))
	{
		TurnOff("init_failed");
		return;
	}

	if ((gRt.columnSplatEnabled || gRt.sharpMotionEnabled) && !EnsureDummyBuffer(device))
	{
		gRt.columnSplatEnabled = false;
		gRt.columnSplatGateReason = "alloc_failed";
		gRt.sharpMotionEnabled = false;
		gRt.sharpMotionGateReason = "alloc_failed";
	}

	if (FAILED(gRt.uploadRing->GetDevice(IID_PPV_ARGS(&gRt.ringDevice))))
	{
		TurnOff("init_failed");
		return;
	}

	// W16 lesson: arm crash latch before PSO creation, clear immediately when PSO creation finishes.
	ArmCrashLatchLocked();

	gRt.psosCompiling.store(true, std::memory_order_release);
	try
	{
		std::thread([keep = ComPtr<ID3D12Device>(device)]() { BuildPsosWorker(keep.Get()); }).detach();
	}
	catch (...)
	{
		ClearCrashLatchLocked(/*markCleared=*/false);
		gRt.psosCompiling.store(false, std::memory_order_release);
		TurnOff("init_failed");
	}
}

void TagProviderComputePso(ID3D12PipelineState* pso, const void* bytecode, SIZE_T bytecodeBytes) noexcept
{
	if (!pso || !bytecode || IsInternalPsoCreation())
		return;

	// Attach RTS0 table layout when ColumnSplat or SharpMotion is active/requested.
	if (NeedsColumnSplat())
	{
		const auto layout = D3d12ColumnPolicy::ParseDxbcRts0Tables(
			static_cast<const uint8_t*>(bytecode), bytecodeBytes);
		pso->SetPrivateData(kOpticalPsoRts0Guid, sizeof(layout), &layout);
	}

	uint32_t tag = 0u;
	if (OpticalD3d12Policy::IsWarpSize(bytecodeBytes) || bytecodeBytes == kComposeBytecodeSize || bytecodeBytes == kComposePackedBytecodeSize ||
	    bytecodeBytes == kSplatInvertedBytecodeSize || bytecodeBytes == kSplatStandardBytecodeSize)
	{
		const std::string sha = Sha256Hex(static_cast<const uint8_t*>(bytecode), bytecodeBytes);
		if (const auto kind = OpticalD3d12Policy::FindWarpKind(bytecodeBytes, sha); kind.program != 0u)
			tag = kPsoTagWarp | (kind.program << 8);
		else if (bytecodeBytes == kComposeBytecodeSize && sha.rfind("efc1536e", 0) == 0)
			tag = kPsoTagCompose;
		else if (bytecodeBytes == kComposePackedBytecodeSize && sha.rfind("cd506291", 0) == 0)
			tag = kPsoTagComposePacked;
		else if (bytecodeBytes == kSplatInvertedBytecodeSize && sha == kSplatInvertedSha256)
			tag = kPsoTagSplatInverted;
		else if (bytecodeBytes == kSplatStandardBytecodeSize && sha == kSplatStandardSha256)
			tag = kPsoTagSplatStandard;
	}

	if (tag != 0u)
		pso->SetPrivateData(kOpticalPsoTagGuid, sizeof(tag), &tag);
}

bool IsTaggedPso(ID3D12PipelineState* pso) noexcept
{
	return QueryPsoTag(pso) != 0u;
}

bool IsCompositionPso(ID3D12PipelineState* pso) noexcept
{
	const uint32_t tag = QueryPsoTag(pso);
	return tag == kPsoTagCompose || tag == kPsoTagComposePacked;
}

bool ComposesPlainly() noexcept
{
	std::lock_guard lock(gRt.mutex);
	return gRt.enabled && gRt.device && gRt.armedKind.model16 && gRt.sm.State() == OpticalD3d12Policy::WindowState::Armed &&
	       gRt.lastComposeKnown && gRt.lastComposeUseQuads && !gRt.armedHudActive && !gRt.armedFed &&
	       (!gRt.lastComposeSharp || gRt.latchedSharpSuspend || gRt.latchedForceDisableSharp) &&
	       !InterfaceShown::gOn.load(std::memory_order_relaxed);
}

void BeginExecute(
	void* contextKey,
	ID3D12Device* device,
	ID3D12GraphicsCommandList* /*list*/,
	ID3D12DescriptorHeap* fallbackHeap,
	uint32_t frameIndex,
	uint64_t completedFence,
	const char* routeName,
	uint32_t realPair,
	bool pairReset,
	bool runCleanerUi,
	bool runCleanerUiProbe,
	bool cleanerUiLayer) noexcept
{
	std::lock_guard lock(gRt.mutex);
	if (!gRt.enabled && !gRt.probeActive)
		return;
	if (device && !gRt.device)
		gRt.device = device;
	// The game made its device again: our objects belong to the old one.
	if (gRt.enabled && device && gRt.ringDevice)
	{
		ComPtr<IUnknown> ours, theirs;
		if (SUCCEEDED(gRt.ringDevice.As(&ours)) &&
		    SUCCEEDED(device->QueryInterface(IID_PPV_ARGS(&theirs))) && ours.Get() != theirs.Get())
		{
			TurnOff("device_changed");
			return;
		}
	}
	if (gRt.execContextKey != contextKey)
	{
		gRt.sm.OnContextChanged();
		gRt.colTracker.OnContextChanged();
		gRt.loggedColOn = false;
		gRt.loggedColOff = false;
		gRt.hudCommittedPair = gRt.bareCommittedPair = 0;
		gRt.pictureOf[0] = gRt.pictureOf[1] = {};
		gRt.shownView = 0;
		gRt.shownViews = {};
		gRt.lastComposeKnown = false;
		gRt.lastOutputOdd = false;
		gRt.lastComposeUseQuads = true;
		gRt.lastComposeOwnUi = false;
		gRt.pendingStatsSamples.clear();
		for (auto& rb : gRt.statsRb)
			rb.pending = false;
	}
	gRt.execContextKey = contextKey;
	const uint64_t seq = ++gRt.execSeq;
	std::erase_if(gRt.retiredMaps, [seq](const auto& m) { return m.execSeq + kRetiredMapExecutes < seq; });
	gRt.execCompletedFence = (completedFence != 0) ? completedFence : (seq > 16ull ? seq - 16ull : 0ull);
	gRt.fallbackHeap = fallbackHeap;
	gRt.boundHeap = fallbackHeap;
	gRt.routeName = routeName ? routeName : "stock";
	gRt.execLastSplatResource = 0ull;

	// Poll completed GPU tile-stats readback slots
	for (auto& rb : gRt.statsRb)
	{
		if (rb.pending && rb.mapped && rb.retireSeq <= gRt.execCompletedFence)
		{
			const uint32_t hudTiles = rb.mapped[0];
			const uint32_t dragTiles = rb.mapped[1];
			const uint32_t totalTiles = rb.mapped[2];
			const uint32_t movingTiles = rb.mapped[3];
			const uint32_t layerTiles = rb.mapped[4];
			if (rb.bare)
				std::memcpy(gRt.bareCounts, rb.mapped + kReadbackBareAt / 4u, sizeof(gRt.bareCounts));
			if (rb.stats && totalTiles > 0u)
			{
				gRt.cleanerUiLastHudPct = 100.0f * float(hudTiles) / float(totalTiles);
				gRt.cleanerUiLastDragPct = 100.0f * float(dragTiles) / float(totalTiles);
				gRt.cleanerUiLastLayerPct = 100.0f * float(layerTiles) / float(totalTiles);
				if (gRt.pendingStatsSamples.size() < 16u)
				{
					gRt.pendingStatsSamples.push_back(
						{ rb.realPair, rb.consecutivePair, hudTiles, dragTiles, totalTiles, movingTiles, layerTiles });
				}
			}
			rb.pending = false;
		}
	}

	gRt.execRealPair = realPair;
	gRt.execPairReset = pairReset;
	gRt.execRunCleanerUi = runCleanerUi;
	gRt.execRunCleanerUiProbe = runCleanerUiProbe;
	gRt.execCleanerUiLayer = cleanerUiLayer;
	gRt.armedHudActive = false;
	gRt.armedHudProbe = false;
	gRt.armedHudFirstOfPair = false;
	gRt.armedHudUseLayer = false;
	gRt.armedHudRbSlot = -1;
	gRt.armedHudRbCommitted = gRt.armedHudRbStats = gRt.armedHudRbBare = false;
	gRt.armedBare = gRt.armedBareLook = gRt.armedMade = gRt.armedNothing = false;
	gRt.armedFed = gRt.cleanerUiCanFeed = false;

	if ((runCleanerUi || runCleanerUiProbe) && gRt.enabled && gRt.psosReady.load(std::memory_order_acquire) &&
	    !gRt.tier4F1PsosReady.load(std::memory_order_acquire))
	{
		StartTier4PsosLocked();
	}

	// Spec §7.1: M1 suspend flags are read at Begin on real-frame boundaries only.
	if (frameIndex <= 1u)
	{
		// On for Cleaner UI alone, XeFG's own passes stay as they are where that one has nothing to do
		gRt.latchedNotNeeded = gRt.onlyForCleanerUi && !gCleanerUiNeedsIt.load(std::memory_order_acquire);
		gRt.latchedSuspend = gMeasureSuspended.load(std::memory_order_acquire) || gRt.latchedNotNeeded || gDebugLines.load(std::memory_order_acquire);
		gRt.latchedColSuspend = gColumnSplatMeasureSuspended.load(std::memory_order_acquire);
		gRt.latchedSharpSuspend = gSharpMotionMeasureSuspended.load(std::memory_order_acquire);
		gRt.latchedForceDisableSharp = gForceDisableSharpForMeasure.load(std::memory_order_acquire);
		gRt.latchedCleanerUiSuspend = gCleanerUiMeasureSuspended.load(std::memory_order_acquire);
		gRt.latchedForceDisableCleanerUi = gForceDisableCleanerUiForMeasure.load(std::memory_order_acquire);
		gRt.latchedWave32Suspend = gComposeWave32MeasureSuspended.load(std::memory_order_acquire);
	}

	gRt.sm.BeginExecute(gRt.latchedSuspend, reinterpret_cast<uint64_t>(gRt.boundHeap));
	if (NeedsColumnSplatLocked())
	{
		// Suspend ColumnSplat if either W1d itself is suspended or ColumnSplat M1 suspend is set (unless SharpMotion requires cols).
		const bool colSuspended = gRt.latchedSuspend || (gRt.latchedColSuspend && !gRt.sharpMotionEnabled);
		gRt.colTracker.BeginExecute(colSuspended);
	}
	gRt.probeArmed = false;
	gRt.probeBetween = 0;
	gRt.probeSrcTrans = 0;
	gRt.probeAliasing = 0;
	gRt.probeHeapChanged = false;
	gRt.probePlacedOverlap = false;
}

OpticalD3d12Policy::HudColorsLink& CleanerUiColors() noexcept { return gHudColors; }

bool IsCleanerUiPicture(const xefgd_resource_t& picture, uint32_t width, uint32_t height) noexcept
{
	if (!picture.pResource || picture.base.x != 0u || picture.base.y != 0u || picture.size.x != width || picture.size.y != height)
		return false;
	const D3D12_RESOURCE_DESC d = picture.pResource->GetDesc();
	return d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && d.Width == width && d.Height == height && d.DepthOrArraySize == 1u &&
		d.SampleDesc.Count == 1u && OpticalD3d12Policy::HudPictureOf(static_cast<uint32_t>(d.Format)) != OpticalD3d12Policy::HudPicture::None;
}

void SetCleanerUiPictures(ID3D12Resource* older, ID3D12Resource* newer, ID3D12Resource* olderShown, ID3D12Resource* newerShown, bool byAlpha) noexcept
{
	std::lock_guard lock(gRt.mutex);
	const bool both = older && newer, shown = olderShown && newerShown;
	gRt.cleanerUiPictures[0] = both ? older : nullptr;
	gRt.cleanerUiPictures[1] = both ? newer : nullptr;
	gRt.picturesByAlpha = both && byAlpha;
	gRt.cleanerUiShown[0] = shown ? olderShown : nullptr;
	gRt.cleanerUiShown[1] = shown ? newerShown : nullptr;
}

void OfferOutput(ID3D12Resource* output) noexcept
{
	gOffered = Offered{ output, false };
}

bool TakeOutputWritten() noexcept
{
	return std::exchange(gOffered, Offered{}).written;
}

void EndExecute(ID3D12GraphicsCommandList* /*list*/, bool /*succeeded*/, uint64_t /*completedFence*/, uint64_t signalFence) noexcept
{
	std::lock_guard lock(gRt.mutex);
	if (!gRt.enabled && !gRt.probeActive)
		return;
	const uint64_t effSignal = (signalFence != 0) ? signalFence : gRt.execSeq;
	gRt.sm.EndExecute(effSignal);

	if (NeedsColumnSplatLocked())
	{
		const auto prevLearn = gRt.colTracker.GetLearnState();
		gRt.colTracker.EndExecute();
		if (prevLearn == D3d12ColumnPolicy::LearnState::Learning &&
		    gRt.colTracker.GetLearnState() == D3d12ColumnPolicy::LearnState::Learned &&
		    !gRt.loggedColOn)
		{
			gRt.loggedColOn = true;
			const uint32_t lw = gRt.colTracker.LearnedW();
			const uint32_t lh = gRt.colTracker.LearnedH();
			char buf[256]{};
			std::snprintf(buf, sizeof(buf),
				R"({"state":"on","grid":"%ux%u","stock_bytes":%llu,"column_bytes":%llu,"clear_bytes":%llu})",
				lw, lh,
				static_cast<unsigned long long>(D3d12ColumnPolicy::StockSplatBytes(lw, lh)),
				static_cast<unsigned long long>(D3d12ColumnPolicy::ColumnSplatBytes(lw, lh)),
				static_cast<unsigned long long>(D3d12ColumnPolicy::StockSplatBytes(lw, lh)));
			EmitLog("column_splat_d3d12", buf);
		}
	}

	// The numbers of the tiles are only right if the passes ran. What is counted of the pictures goes on from pair to pair, whether or not
	if (gRt.armedHudRbSlot >= 0 && (gRt.armedHudRbCommitted || gRt.armedHudRbBare))
	{
		auto& rb = gRt.statsRb[static_cast<size_t>(gRt.armedHudRbSlot)];
		rb.pending = true;
		rb.stats = gRt.armedHudRbStats && gRt.armedHudRbCommitted;
		rb.bare = gRt.armedHudRbBare;
		rb.retireSeq = effSignal;
		rb.realPair = gRt.execRealPair;
		rb.consecutivePair = gRt.armedHudConsecutive;
	}
	gRt.armedHudRbSlot = -1;
	gRt.armedHudRbCommitted = gRt.armedHudRbStats = gRt.armedHudRbBare = false;

	if (gRt.enabled && gRt.latchArmed && !gRt.latchCleared &&
	    gRt.sm.CommittedCount() >= OpticalD3d12Policy::kOpticalD3d12CrashLatchClearCommits)
	{
		ClearCrashLatchLocked(/*markCleared=*/true);
	}
	if (gRt.enabled && gRt.cleanerUiLatchArmed && !gRt.cleanerUiLatchCleared &&
	    gRt.cleanerUiCommits >= OpticalD3d12Policy::kOpticalD3d12CrashLatchClearCommits)
	{
		ClearCleanerUiLatchLocked(/*markCleared=*/true);
	}
	if (OpticalD3d12Policy::CrashLatchIdle(gRt.latchArmed, gRt.latchCleared,
	    gRt.psosCompiling.load(std::memory_order_acquire) || gRt.colSharpCompiling.load(std::memory_order_acquire),
	    gRt.sm.CommittedCount(), gRt.execSeq, gRt.lastOpticalCommitExec))
	{
		ClearCrashLatchLocked(/*markCleared=*/false, /*keepRetry=*/true);
	}
	if (OpticalD3d12Policy::CrashLatchIdle(gRt.cleanerUiLatchArmed, gRt.cleanerUiLatchCleared, gRt.tier4Compiling.load(std::memory_order_acquire),
	    gRt.cleanerUiCommits, gRt.execSeq, gRt.lastCleanerUiCommitExec))
	{
		ClearCleanerUiLatchLocked(/*markCleared=*/false, /*keepRetry=*/true);
	}

	if (gRt.enabled && gRt.sm.WarpCount() >= gRt.lastStatsWarp + OpticalD3d12Policy::kOpticalD3d12StatsInterval)
	{
		gRt.lastStatsWarp = gRt.sm.WarpCount();
		char buf[256]{};
		std::snprintf(buf, sizeof(buf),
			R"({"committed":%llu,"abandoned":%llu,"last_reason":"%s","quads":%llu,"hdr":%llu})",
			static_cast<unsigned long long>(gRt.sm.CommittedCount()),
			static_cast<unsigned long long>(gRt.sm.AbandonedCount()),
			gRt.sm.LastReason(),
			static_cast<unsigned long long>(gRt.sm.QuadsCount()),
			static_cast<unsigned long long>(gRt.sm.HdrCount()));
		EmitLog("optical_compose_d3d12_stats", buf);
	}

	if (gRt.enabled && NeedsColumnSplatLocked() &&
	    gRt.sm.WarpCount() >= gRt.lastColStatsWarp + OpticalD3d12Policy::kOpticalD3d12StatsInterval)
	{
		gRt.lastColStatsWarp = gRt.sm.WarpCount();
		char buf[256]{};
		std::snprintf(buf, sizeof(buf),
			R"({"columns":%llu,"stock":%llu,"both":%llu,"last_reason":"%s"})",
			static_cast<unsigned long long>(gRt.colTracker.ColumnsCount()),
			static_cast<unsigned long long>(gRt.colTracker.StockCount()),
			static_cast<unsigned long long>(gRt.colTracker.BothCount()),
			gRt.colTracker.LastReason());
		EmitLog("column_splat_d3d12_stats", buf);
	}

	if (gRt.enabled && gRt.sharpMotionEnabled &&
	    gRt.sm.WarpCount() >= gRt.lastSharpStatsWarp + OpticalD3d12Policy::kOpticalD3d12StatsInterval)
	{
		gRt.lastSharpStatsWarp = gRt.sm.WarpCount();
		char buf[256]{};
		std::snprintf(buf, sizeof(buf),
			R"({"state":"on","columns":%llu,"plain":%llu,"reason":"%s"})",
			static_cast<unsigned long long>(gRt.sharpColumnsCount),
			static_cast<unsigned long long>(gRt.sharpPlainCount),
			gRt.sharpLastReason.c_str());
		EmitLog("sharp_motion", buf);
	}

	if (gRt.enabled && gRt.cleanerUiCommits >= gRt.lastCleanerUiLogCommits + OpticalD3d12Policy::kOpticalD3d12StatsInterval)
	{
		gRt.lastCleanerUiLogCommits = gRt.cleanerUiCommits;
		char buf[256]{};
		std::snprintf(buf, sizeof(buf),
			R"({"state":"active","reason":"ok","hud_tiles":%.1f,"drag":%.1f,"frames":%llu,"layer_frames":%llu,"layer_tiles":%.1f})",
			gRt.cleanerUiLastHudPct,
			gRt.cleanerUiLastDragPct,
			static_cast<unsigned long long>(gRt.cleanerUiCommits),
			static_cast<unsigned long long>(gRt.cleanerUiLayerCommits),
			gRt.cleanerUiLastLayerPct);
		EmitLog("cleaner_ui", buf);
	}
}

void OnSetDescriptorHeap(ID3D12GraphicsCommandList* /*list*/, ID3D12DescriptorHeap* cbvSrvUavHeap) noexcept
{
	if (!cbvSrvUavHeap) return;
	std::lock_guard lock(gRt.mutex);
	if (!gRt.enabled && !gRt.probeActive) return;
	if (gRt.probeArmed && cbvSrvUavHeap != gRt.boundHeap)
		gRt.probeHeapChanged = true;
	gRt.boundHeap = cbvSrvUavHeap;
	gRt.sm.OnSetDescriptorHeap(reinterpret_cast<uint64_t>(cbvSrvUavHeap));
}

void OnResourceBarrier(ID3D12GraphicsCommandList* /*list*/, UINT numBarriers, const D3D12_RESOURCE_BARRIER* barriers) noexcept
{
	if (gInternalBarrier || !barriers || numBarriers == 0u)
		return;
	std::lock_guard lock(gRt.mutex);
	if (!gRt.enabled && !gRt.probeActive) return;
	const bool trackCol = NeedsColumnSplatLocked();
	for (UINT i = 0; i < numBarriers; ++i)
	{
		const auto& b = barriers[i];
		if (b.Type == D3D12_RESOURCE_BARRIER_TYPE_TRANSITION)
		{
			const uint64_t r = reinterpret_cast<uint64_t>(b.Transition.pResource);
			const uint32_t before = static_cast<uint32_t>(b.Transition.StateBefore);
			const uint32_t after = static_cast<uint32_t>(b.Transition.StateAfter);
			if (gRt.probeArmed &&
			    (r == gRt.armedFlow.resource || r == gRt.armedFrameA.resource || r == gRt.armedFrameB.resource ||
			     r == gRt.armedMotion.resource || r == gRt.armedNoise.resource) &&
			    (after & OpticalD3d12Policy::kStateNonPixelShaderResource) == 0u)
			{
				++gRt.probeSrcTrans;
			}
			gRt.sm.OnBarrierTransition(r, before, after, false);
			if (r == gRt.armedSplat.resource && (after & OpticalD3d12Policy::kStateNonPixelShaderResource) == 0u)
				gRt.armedSplatUntouched = false;
			if (trackCol)
			{
				const bool toUav = (after & static_cast<uint32_t>(D3D12_RESOURCE_STATE_UNORDERED_ACCESS)) != 0u;
				gRt.colTracker.OnBarrierAfterSplat(r, false, toUav, false);
			}
		}
		else if (b.Type == D3D12_RESOURCE_BARRIER_TYPE_UAV)
		{
			const uint64_t r = reinterpret_cast<uint64_t>(b.UAV.pResource);
			gRt.sm.OnBarrierUav(r, false);
		}
		else if (b.Type == D3D12_RESOURCE_BARRIER_TYPE_ALIASING)
		{
			if (gRt.probeArmed) ++gRt.probeAliasing;
			gRt.sm.OnBarrierAliasing(false);
			if (trackCol)
				gRt.colTracker.OnBarrierAfterSplat(0ull, true, false, false);
		}
	}
}

void OnResetOrClearOrBundle(ID3D12GraphicsCommandList* /*list*/) noexcept
{
	std::lock_guard lock(gRt.mutex);
	if (!gRt.enabled && !gRt.probeActive) return;
	gRt.sm.OnResetOrClearOrBundle();
	if (NeedsColumnSplatLocked())
		gRt.colTracker.OnOpticalAbandon();
	gRt.probeArmed = false;
}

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
	const D3D12_RECT* /*pRects*/) noexcept
{
	if (!list || !pResource)
		return false;
	std::lock_guard lock(gRt.mutex);
	if (!gRt.enabled || !NeedsColumnSplatLocked())
		return false;

	ID3D12DescriptorHeap* heap = gRt.boundHeap ? gRt.boundHeap : gRt.fallbackHeap;
	OpticalD3d12Policy::D3d12DescriptorInfo dClear{};
	bool resolved = false;
	if (heap && gRt.device)
		resolved = xefg_provider_desc::ResolveGpuHandle(gRt.device, heap, viewGpuHandleInCurrentHeap, 0u, dClear);
	if (!resolved)
		resolved = xefg_provider_desc::ResolveCpuHandle(viewCpuHandle, dClear);
	if (!resolved || !dClear.isBuffer || dClear.resource != reinterpret_cast<uint64_t>(pResource))
		return false;

	const D3d12ColumnPolicy::SplatBufferKey key{ dClear.resource, dClear.byteOffset };
	const bool allZero = values && values[0] == 0u && values[1] == 0u && values[2] == 0u && values[3] == 0u;
	const bool opticalActive = gRt.enabled && gRt.psosReady.load(std::memory_order_acquire) &&
	                           !gRt.sm.IsSessionDisabled() && !gRt.sm.IsNeverMatched();
	const bool programsReady = gRt.colSplatPsosReady.load(std::memory_order_acquire) && !NoColumnsReason() &&
	                           gRt.splatRs && gRt.psoSplatClear && gRt.dummyBuf;

	const auto act = gRt.colTracker.OnClearUavUint(
		key,
		allZero,
		numRects,
		/*viewByteOffset=*/0ull,
		dClear.bytes,
		/*featureEnabled=*/true,
		opticalActive,
		programsReady,
		gRt.sm.MutableRing(),
		gRt.execCompletedFence);

	if (!act.replace)
		return false;

	if (!EnsureColsBuffer(gRt.device, gRt.colTracker.LearnedW(), gRt.colTracker.LearnedH()))
	{
		gRt.colTracker.OnOpticalAbandon();
		return false;
	}

	// Write initial slot triplets (ClearStock=real, ClearCols=0) into upload ring.
	const uint64_t slotOffset = uint64_t(act.slot) * kSlotStrideBytes;
	SyncAllSlotTriplets(act.slot);

	uint32_t clearStockConsts[12]{};
	uint32_t clearColsConsts[12]{};
	uint32_t dummyGx = 0, dummyGy = 0;
	OpticalD3d12Policy::PackD3d12SplatClearConstants(act.stockClearBytes, dummyGx, dummyGy, clearStockConsts);
	OpticalD3d12Policy::PackD3d12SplatClearConstants(act.colClearBytes, dummyGx, dummyGy, clearColsConsts);

	const D3D12_GPU_VIRTUAL_ADDRESS stockUavGpu = pResource->GetGPUVirtualAddress() + dClear.byteOffset;
	const D3D12_GPU_VIRTUAL_ADDRESS colsUavGpu = gRt.cols->GetGPUVirtualAddress();

	// Spec §4.2: emit ClearStock + ClearCols via ExecuteIndirect; restore only what XeFG had bound.
	cb.setRootSig(list, gRt.splatRs.Get());
	cb.setPso(list, gRt.psoSplatClear.Get());
	cb.setRootConsts(list, 2u, 12u, clearStockConsts, 0u);
	cb.setRootUav(list, 3u, stockUavGpu);
	cb.executeIndirect(list, gRt.dispatchSig.Get(), 1u, gRt.uploadRing.Get(),
		slotOffset + kOffArgsBase + OpticalD3d12Policy::SlotTripletByteOffset(OpticalD3d12Policy::SlotTriplet::ClearStock),
		nullptr, 0u);

	cb.setRootConsts(list, 2u, 12u, clearColsConsts, 0u);
	cb.setRootUav(list, 3u, colsUavGpu);
	cb.executeIndirect(list, gRt.dispatchSig.Get(), 1u, gRt.uploadRing.Get(),
		slotOffset + kOffArgsBase + OpticalD3d12Policy::SlotTripletByteOffset(OpticalD3d12Policy::SlotTriplet::ClearCols),
		nullptr, 0u);

	if (hostRootState.rootSig)
		ReplayRootState(list, cb, hostRootState);
	if (currentPso)
		cb.setPso(list, currentPso);
	return true;
}

bool OnDispatch(
	ID3D12GraphicsCommandList* list,
	const CmdListCallbacks& cb,
	ID3D12PipelineState* currentPso,
	const xefg_unet_chain::ComputeRootState& hostRootState,
	UINT x, UINT y, UINT z,
	bool paddedSplatActive) noexcept
{
	if (!list || !currentPso)
		return false;
	std::lock_guard lock(gRt.mutex);
	if (!gRt.enabled && !gRt.probeActive)
		return false;

	const uint32_t tag = QueryPsoTag(currentPso);
	ID3D12DescriptorHeap* heap = gRt.boundHeap ? gRt.boundHeap : gRt.fallbackHeap;

	if (tag == 0u)
	{
		if (gRt.probeArmed) ++gRt.probeBetween;
		CheckOtherReaderDispatchLocked(currentPso, heap, hostRootState);
		return false;
	}

	if (!heap || !gRt.device)
		return false;

	// DX-C: Splat dispatch (4004B inverted or 4000B standard)
	if (tag == kPsoTagSplatInverted || tag == kPsoTagSplatStandard)
	{
		if (!gRt.enabled || !NeedsColumnSplatLocked())
			return false;

		D3d12ColumnPolicy::Rts0TableLayout layout{};
		if (!QueryPsoRts0(currentPso, layout) || !layout.valid)
			return false;

		uint8_t t0Param = 0, t1Param = 0, u0Param = 0;
		uint32_t t0Off = 0, t1Off = 0, u0Off = 0;
		if (!FindRts0RegisterBinding(layout, 0u, 0u, t0Param, t0Off) ||
		    !FindRts0RegisterBinding(layout, 0u, 1u, t1Param, t1Off) ||
		    !FindRts0RegisterBinding(layout, 1u, 0u, u0Param, u0Off))
			return false;

		if (hostRootState.params[t0Param].kind != xefg_unet_chain::ComputeRootState::Kind::Table ||
		    hostRootState.params[t1Param].kind != xefg_unet_chain::ComputeRootState::Kind::Table ||
		    hostRootState.params[u0Param].kind != xefg_unet_chain::ComputeRootState::Kind::Table)
			return false;

		OpticalD3d12Policy::D3d12DescriptorInfo dSplatU0{};
		if (!xefg_provider_desc::ResolveGpuHandle(gRt.device, heap, hostRootState.params[u0Param].table, u0Off, dSplatU0) ||
		    !dSplatU0.isBuffer)
			return false;

		// Locate root constants parameter (XeFG splat passes 10 words; need at least 8)
		uint32_t splatWords[12]{};
		uint32_t pushWordCount = 0u;
		for (UINT p = 0; p < xefg_unet_chain::ComputeRootState::kMaxParams; ++p)
		{
			if (hostRootState.params[p].kind == xefg_unet_chain::ComputeRootState::Kind::Constants)
			{
				const uint64_t mask = hostRootState.params[p].validMask;
				uint32_t cnt = 0u;
				while (cnt < 12u && ((mask & (1ull << cnt)) != 0ull))
				{
					splatWords[cnt] = hostRootState.params[p].words[cnt];
					++cnt;
				}
				if (cnt > pushWordCount)
					pushWordCount = cnt;
			}
		}

		gRt.execLastSplatResource = dSplatU0.resource;

		D3d12ColumnPolicy::SplatCheckInputs sIn{};
		sIn.featureEnabled = true;
		sIn.suspended = gRt.latchedSuspend || (gRt.latchedColSuspend && !gRt.sharpMotionEnabled);
		sIn.opticalActive = gRt.enabled && gRt.psosReady.load(std::memory_order_acquire) &&
		                    !gRt.sm.IsSessionDisabled() && !gRt.sm.IsNeverMatched();
		sIn.programsReady = gRt.colSplatPsosReady.load(std::memory_order_acquire) && !NoColumnsReason() &&
		                    gRt.splatRs && gRt.psoSplatInverted && gRt.psoSplatStandard &&
		                    gRt.warp2Rs && gRt.psoMotionMapColumns && gRt.cols && gRt.dummyBuf;
		sIn.paddedSplatActive = paddedSplatActive;
		sIn.pushWordCount = pushWordCount;
		sIn.inW = splatWords[0];
		sIn.inH = splatWords[1];
		sIn.outW = splatWords[2];
		sIn.outH = splatWords[3];
		sIn.key = { dSplatU0.resource, dSplatU0.byteOffset };
		sIn.groupX = x;
		sIn.groupY = y;
		sIn.groupZ = z;
		sIn.ringHasSlot = gRt.colTracker.HasActiveSlot();

		const auto sAct = gRt.colTracker.OnSplatDispatch(sIn, gRt.sm.MutableRing());
		if (!sAct.replace)
			return false;

		const UINT descInc = gRt.device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
		D3D12_GPU_DESCRIPTOR_HANDLE t0Handle = hostRootState.params[t0Param].table;
		t0Handle.ptr += uint64_t(t0Off) * descInc;
		D3D12_GPU_DESCRIPTOR_HANDLE t1Handle = hostRootState.params[t1Param].table;
		t1Handle.ptr += uint64_t(t1Off) * descInc;

		const uint64_t slotOffset = uint64_t(sAct.slot) * kSlotStrideBytes;
		SyncAllSlotTriplets(sAct.slot);

		// Spec §4.3:
		//   UAV barrier on cols -> I splatCols -> restore host root + PSO -> I splatStock (stock splat LAST
		//   so XeFG's downstream barrier remains valid!).
		EmitColsUavBarrier(list, cb);
		cb.setRootSig(list, gRt.splatRs.Get());
		cb.setRootTable(list, 0u, t0Handle);
		cb.setRootTable(list, 1u, t1Handle);
		cb.setRootConsts(list, 2u, 12u, splatWords, 0u);
		cb.setRootUav(list, 3u, gRt.cols->GetGPUVirtualAddress());
		cb.setPso(list, (tag == kPsoTagSplatInverted) ? gRt.psoSplatInverted.Get() : gRt.psoSplatStandard.Get());
		cb.executeIndirect(list, gRt.dispatchSig.Get(), 1u, gRt.uploadRing.Get(),
			slotOffset + kOffArgsBase + OpticalD3d12Policy::SlotTripletByteOffset(OpticalD3d12Policy::SlotTriplet::SplatCols),
			nullptr, 0u);

		ReplayRootState(list, cb, hostRootState);
		cb.setPso(list, currentPso);
		cb.executeIndirect(list, gRt.dispatchSig.Get(), 1u, gRt.uploadRing.Get(),
			slotOffset + kOffArgsBase + OpticalD3d12Policy::SlotTripletByteOffset(OpticalD3d12Policy::SlotTriplet::SplatStock),
			nullptr, 0u);
		return true;
	}

	if (PsoRole(tag) == kPsoTagWarp)
	{
		const auto kind = OpticalD3d12Policy::FindWarpKind(PsoProgram(tag));
		// Extract 51 root constants from param 6
		const auto& cParam = hostRootState.params[6];
		if (cParam.kind != xefg_unet_chain::ComputeRootState::Kind::Constants)
			return false;
		const uint64_t needMask = (1ull << 51u) - 1ull;
		if ((cParam.validMask & needMask) != needMask)
			return false;

		uint32_t w[51]{};
		OpticalD3d12Policy::NormalizeWarpWords(kind, cParam.words.data(), w);

		// Resolve descriptor tables 0..5
		D3D12_GPU_DESCRIPTOR_HANDLE tbl[6]{};
		for (UINT i = 0; i < 6; ++i)
		{
			if (hostRootState.params[i].kind != xefg_unet_chain::ComputeRootState::Kind::Table)
			{
				if (i != 4u || !kind.fullMotion)
					return false;
				tbl[i] = tbl[3]; // that warp has no depth, and its motion map doesn't look at any
				continue;
			}
			tbl[i] = hostRootState.params[i].table;
		}

		// Of model 16 there's t9 in between, the flow moved to the time of the frame
		const uint32_t u0At = kind.model16 ? 3u : 2u;
		OpticalD3d12Policy::D3d12DescriptorInfo dFlow{}, dT8{}, dMoved{}, dU0{}, dU[4]{}, dFrameA{}, dFrameB{}, dMotion{}, dDepth{}, dNoise{};
		xefg_provider_desc::ResolveGpuHandle(gRt.device, heap, tbl[0], 0u, dFlow);
		xefg_provider_desc::ResolveGpuHandle(gRt.device, heap, tbl[0], 1u, dT8);
		if (kind.model16)
			xefg_provider_desc::ResolveGpuHandle(gRt.device, heap, tbl[0], 2u, dMoved);
		xefg_provider_desc::ResolveGpuHandle(gRt.device, heap, tbl[0], u0At, dU0);
		for (uint32_t i = 0; i < (kind.packed ? 3u : 4u); ++i)
			xefg_provider_desc::ResolveGpuHandle(gRt.device, heap, tbl[0], u0At + 1u + i, dU[i]);
		xefg_provider_desc::ResolveGpuHandle(gRt.device, heap, tbl[1], 0u, dFrameA);
		xefg_provider_desc::ResolveGpuHandle(gRt.device, heap, tbl[2], 0u, dFrameB);
		xefg_provider_desc::ResolveGpuHandle(gRt.device, heap, tbl[3], 0u, dMotion);
		xefg_provider_desc::ResolveGpuHandle(gRt.device, heap, tbl[4], 0u, dDepth);
		xefg_provider_desc::ResolveGpuHandle(gRt.device, heap, tbl[5], 4u, dNoise);

		VulkanPolicy::OpticalWarpInputs wIn{};
		wIn.x = x; wIn.y = y; wIn.z = z;
		wIn.w = w; wIn.pushWords = 51u;
		wIn.flow = OpticalD3d12Policy::ToOpticalResourceDesc(dFlow);
		wIn.frameA = OpticalD3d12Policy::ToOpticalResourceDesc(dFrameA);
		wIn.frameB = OpticalD3d12Policy::ToOpticalResourceDesc(dFrameB);
		wIn.u0 = OpticalD3d12Policy::ToOpticalResourceDesc(dU0);
		wIn.packed = kind.packed;
		wIn.anySize = true;
		wIn.flowCopied = kind.model16;
		for (int i = 0; i < 4; ++i) {
			wIn.u[i] = OpticalD3d12Policy::ToOpticalResourceDesc(dU[i]);
			// XeFG's own images even when it did not place them in a heap (committed)
			wIn.u[i].external = dU[i].resource == dFrameA.resource || dU[i].resource == dFrameB.resource;
		}

		// Past the checks below there's room for all that these numbers ask for: they are the size of XeFG's own buffers
		const bool sane = w[12] <= w[38] && w[13] <= w[39] && w[38] <= 16384u && w[39] <= 16384u && w[36] <= w[38] && w[37] <= w[39];
		const uint64_t flowBytes = OpticalD3d12Policy::FlowMapBytes(w[36], w[37]); // the moved one has two words in a cell too
		const bool flowReady = !kind.model16 || (sane && OpticalD3d12Policy::FlowMapGridAllowed(w[36], w[37]) && dMoved.isBuffer &&
			dMoved.firstElement == 0u && dMoved.bytes >= flowBytes && (!gRt.enabled || EnsureFlowMapBuffer(gRt.device, w[36], w[37])));
		const bool mapReady = sane && (gRt.enabled ? EnsureMapBuffers(gRt.device, w[12], w[13]) : true);
		VulkanPolicy::OpticalMotionMapInputs mIn{};
		mIn.w = w; mIn.pushWords = 51u;
		mIn.pipelinesReady = gRt.enabled ? gRt.psosReady.load(std::memory_order_acquire) : true;
		mIn.mapImagesReady = mapReady;
		mIn.motion = OpticalD3d12Policy::ToOpticalResourceDesc(dMotion);
		mIn.depth = OpticalD3d12Policy::ToOpticalResourceDesc(dDepth);
		mIn.noise = OpticalD3d12Policy::ToOpticalResourceDesc(dNoise);
		mIn.proj = OpticalD3d12Policy::ToOpticalResourceDesc(dT8);
		mIn.fullMotion = kind.fullMotion;

		// What the composition reads again later. Model 16's flow it takes from the flow map
		const bool srcAliased = (!kind.model16 && xefg_provider_desc::HasPlacedOverlap(dFlow.resource)) ||
		                        xefg_provider_desc::HasPlacedOverlap(dNoise.resource) ||
		                        xefg_provider_desc::HasPlacedOverlap(dT8.resource);

		const auto keepForComposition = [&] {
			gRt.armedKind = kind;
			gRt.armedFlow = kind.model16 ? OpticalD3d12Policy::D3d12DescriptorInfo{} : dFlow;
			gRt.armedFrameA = dFrameA; gRt.armedFrameB = dFrameB;
			gRt.armedMotion = dMotion; gRt.armedNoise = dNoise;
			gRt.armedSplat = dT8;
			gRt.armedSplatUntouched = true;
			std::copy_n(cParam.words.data() + 22, 2, gRt.armedJitter);
			for (int i = 0; i < 4; ++i) gRt.armedWarpU[i] = dU[i];
		};

		// Probe-only path (Spec §3.5)
		if (gRt.probeActive && !gRt.enabled)
		{
			const auto wr = VulkanPolicy::CheckOpticalWarp(wIn);
			const auto mr = VulkanPolicy::CheckMotionMap(mIn);
			gRt.probeWarpStatus = wr.reason;
			gRt.probeMapStatus = mr.reason;
			gRt.probeFmt = dFrameA.viewFormat;
			gRt.probeW = w[38];
			gRt.probeH = w[39];
			gRt.probePlacedOverlap = srcAliased;
			gRt.probeBetween = 0;
			gRt.probeSrcTrans = 0;
			gRt.probeAliasing = 0;
			gRt.probeHeapChanged = false;
			gRt.probeArmed = true;
			keepForComposition();
			return false;
		}

		if (!gRt.enabled)
			return false;

		const bool fed = gRt.cleanerUiShown[0] != nullptr;
		if (!fed)
			gRt.shownView = dFrameA.viewFormat == dFrameB.viewFormat ? dFrameA.viewFormat : 0u;
		const bool compiling = gRt.psosCompiling.load(std::memory_order_acquire) || !gRt.psosReady.load(std::memory_order_acquire);
		const char* missing = nullptr;
		if (!compiling && !HasKernelsFor(kind))
			missing = "no_kernel";
		else if (kind.model16 && !flowReady)
			missing = "flow_buffers";
		else if (!kind.model16 && dFlow.gpuVa == 0u)
			missing = "flow_address";
		else if (!compiling && fed && !ShownViewsLocked(heap, w[38], w[39]))
			missing = "shown_pictures"; // the caller puts the interface over what XeFG makes
		if (missing)
		{
			if (NeedsColumnSplatLocked())
				gRt.colTracker.OnOpticalAbandon();
			NoteStockWarp(kind.program, missing);
			return false;
		}

		// DX-C: notify ColumnSplatTracker before W1d OnWarp so preAcquiredSlot is reused.
		D3d12ColumnPolicy::WarpSplatAction colWarpAct{};
		if (NeedsColumnSplatLocked() && !kind.model16)
		{
			const D3d12ColumnPolicy::SplatBufferKey t8Key{ dT8.resource, dT8.byteOffset };
			colWarpAct = gRt.colTracker.OnWarp(t8Key, w[16], w[17]);
			if (colWarpAct.staleSplatTripped && !gRt.execSplatStaleTrippedLogged)
			{
				gRt.execSplatStaleTrippedLogged = true;
				EmitLog("column_splat_d3d12", R"({"state":"off","reason":"stale_splat"})");
			}
			else if (gRt.colTracker.GetLearnState() == D3d12ColumnPolicy::LearnState::Disabled && !gRt.loggedColOff)
			{
				gRt.loggedColOff = true;
				EmitLog("column_splat_d3d12",
					std::string(R"({"state":"off","reason":")") + gRt.colTracker.LearnReason() + R"("})");
			}
			if (colWarpAct.useColumnsMotionMap && !compiling && !MotionMapFor(kind, /*columns=*/true))
			{
				gRt.colTracker.OnOpticalAbandon(); // XeFG's own splat stays, for its warp and for a motion map from it
				colWarpAct = {};
			}
		}
		gRt.lastKind = kind;

		const uint32_t preSlot = colWarpAct.useColumnsMotionMap ? colWarpAct.slot : ~0u;
		const auto act = gRt.sm.OnWarp(wIn, mIn, gRt.execCompletedFence, compiling, srcAliased, preSlot);
		if (!act.emitIndirect)
		{
			if (NeedsColumnSplatLocked())
				gRt.colTracker.OnOpticalAbandon();
			NoteStockWarp(kind.program, act.skipReason);
			return false;
		}
		gRt.seenWarpProgram = kind.program;
		gRt.seenWarpReason.clear();

		// Sync all 11 slot triplets (preserves Clear/Splat triplets if preAcquiredSlot was used).
		const uint64_t slotOffset = uint64_t(act.slot) * kSlotStrideBytes;
		uint8_t* slotBase = gRt.uploadPtr + slotOffset;
		SyncAllSlotTriplets(act.slot);

		uint32_t cbMotion[64]{};
		uint32_t cbWarp[64]{};
		OpticalD3d12Policy::PackD3d12MotionMapCbv(w, cbMotion);
		OpticalD3d12Policy::PackD3d12WarpMapCbv(w, cbWarp, kind.model16);
		cbWarp[OpticalD3d12Policy::kTurnAt] = CurvedFrames::Word();
		cbWarp[OpticalD3d12Policy::kSharperEdgeAt] = SharperEdge::Word();
		std::memcpy(slotBase + kOffCbvWarp, cbMotion, sizeof(cbMotion));
		std::memcpy(slotBase + kOffCbvWarpMap, cbWarp, sizeof(cbWarp));

		keepForComposition();
		std::memcpy(gRt.armedWarpWords, w, sizeof(w));
		for (UINT i = 0; i < 6; ++i) gRt.armedWarpTables[i] = tbl[i];
		gRt.armedFed = fed;
		for (UINT i = 0; i < 2; ++i) gRt.armedShown[i] = fed ? gRt.shownViews.tables[i] : tbl[1 + i];

		const D3D12_GPU_VIRTUAL_ADDRESS ringGpu = gRt.uploadRing->GetGPUVirtualAddress() + slotOffset;
		const D3D12_GPU_VIRTUAL_ADDRESS map0Gpu = gRt.map0->GetGPUVirtualAddress();
		const D3D12_GPU_VIRTUAL_ADDRESS map1Gpu = gRt.map1->GetGPUVirtualAddress();

		const bool useColsMap = colWarpAct.useColumnsMotionMap &&
		                        gRt.warp2Rs && MotionMapFor(kind, /*columns=*/true) && gRt.cols && gRt.dummyBuf;

		// Model 16: its flow, for everything from here on. Not taken back when XeFG's own warp runs after all, as nobody else reads it
		gRt.armedFlowVa = dFlow.gpuVa;
		if (kind.model16)
		{
			uint32_t cbFlow[64]{};
			OpticalD3d12Policy::PackD3d12FlowMapCbv(w, cbFlow);
			std::memcpy(slotBase + kOffCbvFlowMap, cbFlow, sizeof(cbFlow));
			uint32_t gx = 0, gy = 0;
			OpticalD3d12Policy::FlowMapGroups(w[36], w[37], gx, gy);
			cb.setRootSig(list, gRt.flowRs.Get());
			cb.setRootTable(list, 0u, tbl[0]);
			cb.setRootCbv(list, 1u, ringGpu + kOffCbvFlowMap);
			gRt.armedFlowVa = gRt.flowMap->GetGPUVirtualAddress();
			cb.setRootUav(list, 2u, gRt.armedFlowVa);
			cb.setPso(list, gRt.psoFlowMap.Get());
			cb.dispatch(list, gx, gy, 1u);
			EmitResourceTransition(list, cb, gRt.flowMap.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
		}

		const auto setWarpRoot = [&] {
			D3D12_GPU_DESCRIPTOR_HANDLE u0Table = tbl[0];
			u0Table.ptr += UINT64(u0At) * gRt.device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
			cb.setRootSig(list, gRt.warpRs.Get());
			for (UINT i = 0; i < 6; ++i) cb.setRootTable(list, i, tbl[i]);
			cb.setRootUav(list, 7, map0Gpu);
			cb.setRootUav(list, 8, map1Gpu);
			cb.setRootTable(list, 9, u0Table);
			cb.setRootSrv(list, 10, gRt.armedFlowVa); // of model 16. Model 18's warp has it by XeFG's descriptor
		};

		// DX-F1/F2 (r3 #8 & r4): check quads compatibility & Tier 4 readiness BEFORE recording mask.
		gRt.armedHudActive = false;
		gRt.armedHudProbe = false;
		gRt.armedHudFirstOfPair = false;
		gRt.armedHudUseLayer = false;
		gRt.armedHudConsecutive = false;
		gRt.armedHudRbSlot = -1;
		gRt.armedHudRbCommitted = gRt.armedHudRbStats = gRt.armedHudRbBare = false;
		gRt.armedHudMadeArgs = {};
		gRt.armedBare = gRt.armedBareLook = gRt.armedMade = gRt.armedNothing = false;

		const bool wantCleanerUiActive = gRt.execRunCleanerUi && !gRt.latchedSuspend &&
		                                 !gRt.latchedCleanerUiSuspend && !gRt.latchedForceDisableCleanerUi;
		const bool wantCleanerUiProbe = !wantCleanerUiActive && gRt.execRunCleanerUiProbe &&
		                                !gRt.latchedSuspend && !gRt.latchedCleanerUiSuspend &&
		                                !gRt.latchedForceDisableCleanerUi;
		gRt.lastOutputOdd = ((w[38] | w[39]) & 1u) != 0u;
		const bool quadsCompatible = (!gRt.lastComposeKnown || gRt.lastComposeUseQuads) && !gRt.lastOutputOdd;
		const bool tier4PsosOk = gRt.tier4F1PsosReady.load(std::memory_order_acquire) &&
		                         gRt.hudResetRs && gRt.hudWarpRs && gRt.hudComposeRs &&
		                         gRt.psoHudResetLists && gRt.psoHudMask && gRt.psoHudTiles &&
		                         gRt.psoComposeQuadsList && gRt.psoComposeQuadsHud;

		bool runHudPasses = false;
		bool hudUseLayer = false;
		uint32_t hudPrevParity = 0u;
		uint32_t hudCurrParity = 0u;
		bool hudWantStats = false;
		bool hudMade = false, hudMadeOlderRaw = false; // by a picture made here, and whether the older frame's isn't there from the pair before

		const uint32_t hudTilesX = (w[38] + 15u) / 16u, hudTilesY = (w[39] + 15u) / 16u;
		// Cleaner UI by the game's pictures without interface: the first generated frame of the pair with them
		bool bareFirst = false;

		if ((wantCleanerUiActive || wantCleanerUiProbe) && quadsCompatible && tier4PsosOk &&
		    w[38] > 0u && w[39] > 0u)
		{
			const auto picture = wantCleanerUiActive && cb.copyTextureRegion && cb.copyBufferRegion && gRt.execRealPair != 0u
				? PicturesLocked(w[38], w[39], fed ? gRt.shownView : dFrameA.viewFormat, fed ? gRt.shownView : dFrameB.viewFormat) : OpticalD3d12Policy::HudPicture::None;
			const bool given = picture != OpticalD3d12Policy::HudPicture::None;
			auto& watch = gRt.bareWatch;
			const bool byAlpha = given && gRt.picturesByAlpha;
			if (given && std::exchange(gRt.watchedByAlpha, byAlpha) != byAlpha)
				watch.Restart();
			if (given && gRt.bareWatchedPair != gRt.execRealPair)
			{
				gRt.bareWatchedPair = gRt.execRealPair;
				const bool news = watch.Pair(gRt.bareCounts, hudTilesX * hudTilesY, 
					!byAlpha && gHudColors.Now() == OpticalD3d12Policy::HudColorsLink::State::Matched, !byAlpha && gHudColors.Alone(), gRt.execRealPair);
				if (news && !byAlpha)
					gHudColors.Judged(watch);
				if (news && (!watch.Refused() || std::has_single_bit(watch.Refusals()))) // each one at first, then less and less often
				{
					char buf[160]{};
					std::snprintf(buf, sizeof(buf), R"({"state":"%s","differs":%u,"as_frame_before":%u,"as_frame_after":%u,"with_the_scene":%u})",
						HudTier::CleanerUiByName(byAlpha ? watch.ByAlpha() : watch.By()), watch.Share(), watch.Late(), watch.Early(), watch.Along());
					EmitLog("cleaner_ui_image", buf);
				}
			}
			// Where the game's picture is the only way, looking at one that wasn't of use goes the same way as using it: nothing is cleaned by it
			// By the shown one's alpha it's the other way around: until it's known to be of use, the interface is found without it
			const bool alone = wantCleanerUiActive && !byAlpha && gHudColors.Alone();
			const bool byPicture = given && (byAlpha ? watch.Use() && watch.Known() : watch.Use() || (alone && watch.Look()));
			const bool look = given && !byPicture && (watch.Look() || (byAlpha && watch.Use()));
			gRt.armedAlpha = byAlpha && byPicture;
			const bool nothing = alone && !byPicture;
			gRt.armedBy = nothing || (alone && !watch.Use()) ? HudTier::CleanerUiBy::HudlessTurnedDown : 
				byAlpha ? watch.ByAlpha() : given ? watch.By() : HudTier::CleanerUiBy::Itself;

			const bool wantLayer = wantCleanerUiActive && !byPicture && !nothing && gRt.execCleanerUiLayer &&
			                       gRt.tier4F2PsosReady.load(std::memory_order_acquire) &&
			                       gRt.psoHudGrow && gRt.psoHudNear && gRt.psoHudLayer && gRt.psoComposeQuadsLayer;
			const bool wantMade = wantLayer && gRt.tier4MadePsosReady.load(std::memory_order_acquire) &&
				(fed ? OpticalD3d12Policy::HudShownFormat(gRt.shownView) :
					OpticalD3d12Policy::HudShownFormat(dFrameA.viewFormat) && OpticalD3d12Policy::HudShownFormat(dFrameB.viewFormat));
			const bool ready = !nothing && EnsureDummyBuffer(gRt.device) && EnsureHudSupportBuffers(gRt.device) &&
				EnsureHudBuffers(gRt.device, w[38], w[39], /*byItself=*/!byPicture, wantLayer, /*byPictures=*/byPicture || look, wantMade);
			gRt.armedNothing = nothing;
			if (ready && (byPicture || look))
			{
				bareFirst = gRt.execRealPair != gRt.bareCommittedPair;
				const bool follows = !gRt.execPairReset && gRt.bareCommittedPair != 0u && gRt.bareCommittedPair + 1u == gRt.execRealPair;
				gRt.armedBare = byPicture;
				gRt.armedBareLook = look;
				gRt.armedBareParity = bareFirst ? gRt.bareParity ^ 1u : gRt.bareParity;
				gRt.armedPicture = picture;
				uint32_t cbBare[64]{};
				OpticalD3d12Policy::PackD3d12HudWarpCbv(w, 0u, false, cbBare, kind.model16);
				OpticalD3d12Policy::SetHudPicture(w[38], picture, cbBare);
				OpticalD3d12Policy::SetHudBare(gRt.armedBareParity, byPicture, bareFirst, watch.Known(),
					VulkanPolicy::DeltaHudStamp(gRt.execRealPair, follows), cbBare);
				std::memcpy(slotBase + kOffCbvBare, cbBare, sizeof(cbBare));
				gRt.armedHudMaskArgs = bareFirst ? OpticalD3d12Policy::DispatchArgs{ hudTilesX, hudTilesY, 1u } : OpticalD3d12Policy::DispatchArgs{};
				// D12HudDrawn's, since there's nothing to grow here. The pictures by the alpha have none: that one tells all of the interface
				gRt.armedHudGrowArgs = bareFirst && byPicture && !gRt.armedAlpha ? OpticalD3d12Policy::DispatchArgs{ hudTilesX, (hudTilesY + 3u) / 4u, 1u }
				                                                                 : OpticalD3d12Policy::DispatchArgs{};
				gRt.armedHudTilesArgs = OpticalD3d12Policy::DispatchArgs{ (hudTilesX + 7u) / 8u, (hudTilesY + 7u) / 8u, 1u };
				gRt.armedHudNearArgs = bareFirst ? gRt.armedHudTilesArgs : OpticalD3d12Policy::DispatchArgs{};
				gRt.armedHudActive = true;
			}
			if (ready && !byPicture)
			{
				const bool firstOfPair = (gRt.execRealPair == 0u) || (gRt.execRealPair != gRt.hudCommittedPair);
				const uint32_t candStamp = firstOfPair ? OpticalD3d12Policy::NextHudStamp(gRt.hudStamp) : gRt.hudStamp;
				const uint32_t candParity = firstOfPair ? (gRt.hudParity ^ 1u) : gRt.hudParity;
				// The frames of a pair go by what its first one left: no layer appears halfway
				hudUseLayer = wantLayer && gRt.hudF2Allocated && (firstOfPair || gRt.hudCommittedLayer);
				const bool prevConsecutive = !gRt.execPairReset &&
					OpticalD3d12Policy::HudHistoryValid(gRt.execRealPair, gRt.hudCommittedPair, gRt.hudCommittedLayer, hudUseLayer);
				hudMade = wantMade && hudUseLayer && gRt.hudMadeAllocated && (firstOfPair || gRt.hudCommittedMade);
				hudMadeOlderRaw = !prevConsecutive || !gRt.hudCommittedMade;
				const uint32_t pairStamp = candStamp | (prevConsecutive ? 256u : 0u);
				hudPrevParity = candParity ^ 1u;
				hudCurrParity = candParity;

				uint32_t cbHud[64]{};
				OpticalD3d12Policy::PackD3d12HudWarpCbv(w, pairStamp, hudUseLayer, cbHud, kind.model16);
				if (hudMade)
					OpticalD3d12Policy::SetHudMade(w[38], hudCurrParity, cbHud);
				gRt.armedMade = hudMade;
				gRt.armedHudMadeArgs = firstOfPair && hudMade ? OpticalD3d12Policy::DispatchArgs{ (w[38] + 7u) / 8u, (w[39] + 7u) / 8u, 1u }
				                                              : OpticalD3d12Policy::DispatchArgs{};
				std::memcpy(slotBase + kOffCbvHud, cbHud, sizeof(cbHud));

				const uint32_t tx = hudTilesX;
				const uint32_t ty = hudTilesY;
				const uint32_t wideW = (w[38] + 3u) / 4u;
				const uint32_t wideH = (w[39] + 3u) / 4u;
				gRt.armedHudMaskArgs = (firstOfPair || bareFirst) ? OpticalD3d12Policy::DispatchArgs{ tx, ty, 1u }
				                                                  : OpticalD3d12Policy::DispatchArgs{ 0u, 0u, 0u };
				gRt.armedHudGrowArgs = (firstOfPair && hudUseLayer)
				                           ? OpticalD3d12Policy::DispatchArgs{ (wideW + 7u) / 8u, (wideH + 7u) / 8u, 1u }
				                           : OpticalD3d12Policy::DispatchArgs{ 0u, 0u, 0u };
				gRt.armedHudNearArgs = (firstOfPair && hudUseLayer)
				                           ? OpticalD3d12Policy::DispatchArgs{ (tx + 7u) / 8u, (ty + 7u) / 8u, 1u }
				                           : OpticalD3d12Policy::DispatchArgs{ 0u, 0u, 0u };
				gRt.armedHudTilesArgs = OpticalD3d12Policy::DispatchArgs{ (tx + 7u) / 8u, (ty + 7u) / 8u, 1u };

				gRt.armedHudActive = wantCleanerUiActive;
				gRt.armedHudProbe = wantCleanerUiProbe;
				gRt.armedHudFirstOfPair = firstOfPair;
				gRt.armedHudUseLayer = hudUseLayer;
				gRt.armedHudConsecutive = prevConsecutive;
				gRt.armedHudCandStamp = candStamp;
				gRt.armedHudCandParity = candParity;
				runHudPasses = true;
			}
			// Collect tile stats on first frame of each pair when readback slot is free, and what is known of the pictures
			const bool stats = runHudPasses && gRt.armedHudFirstOfPair && gRt.psoHudTilesStats && cb.copyBufferRegion && gRt.hudStatsBuf;
			for (uint32_t s = 0; (stats || bareFirst) && s < 4u; ++s)
			{
				const uint32_t idx = (gRt.statsRbCursor + s) & 3u;
				if (!gRt.statsRb[idx].pending && gRt.statsRb[idx].res && gRt.statsRb[idx].mapped)
				{
					gRt.armedHudRbSlot = static_cast<int32_t>(idx);
					gRt.statsRbCursor = (idx + 1u) & 3u;
					hudWantStats = gRt.armedHudRbStats = stats;
					gRt.armedHudRbBare = bareFirst;
					break;
				}
			}
		}

		// Spec r4: Reset tile lists via direct Dispatch(1,1,1) BEFORE map (runs even if window is abandoned).
		if (runHudPasses || gRt.armedBare)
		{
			cb.setRootSig(list, gRt.hudResetRs.Get());
			cb.setRootUav(list, 0u, gRt.hudLists->GetGPUVirtualAddress());
			cb.setRootUav(list, 1u, gRt.hudStatsBuf->GetGPUVirtualAddress());
			cb.setPso(list, gRt.psoHudResetLists.Get());
			cb.dispatch(list, 1u, 1u, 1u);
			if (hudMade)
			{
				cb.setRootUav(list, 0u, gRt.hudMadeLists->GetGPUVirtualAddress());
				cb.setRootUav(list, 1u, gRt.dummyBuf->GetGPUVirtualAddress());
				cb.dispatch(list, 1u, 1u, 1u);
			}
		}

		if (useColsMap)
		{
			// Spec §4.3: UAV barrier on cols + map0/map1, bind warp2Rs + D12MotionMapColumns.
			EmitColsUavBarrier(list, cb);
			EmitMapUavBarrier(list, cb);
			cb.setRootSig(list, gRt.warp2Rs.Get());
			for (UINT i = 0; i < 6; ++i) cb.setRootTable(list, i, tbl[i]);
			cb.setRootCbv(list, 6, ringGpu + kOffCbvWarp);
			cb.setRootUav(list, 7, map0Gpu);
			cb.setRootUav(list, 8, map1Gpu);
			cb.setRootUav(list, 9, gRt.cols->GetGPUVirtualAddress());
			const D3D12_GPU_VIRTUAL_ADDRESS dummyGpu = gRt.dummyBuf->GetGPUVirtualAddress();
			for (UINT u = 10u; u <= 20u; ++u) cb.setRootUav(list, u, dummyGpu);
			cb.setPso(list, MotionMapFor(kind, /*columns=*/true));
			cb.executeIndirect(list, gRt.dispatchSig.Get(), 1u, gRt.uploadRing.Get(),
				slotOffset + kOffArgsBase + OpticalD3d12Policy::SlotTripletByteOffset(OpticalD3d12Policy::SlotTriplet::Map),
				nullptr, 0u);
		}
		else
		{
			EmitMapUavBarrier(list, cb);
			setWarpRoot();
			cb.setRootCbv(list, 6, ringGpu + kOffCbvWarp);
			cb.setPso(list, MotionMapFor(kind, /*columns=*/false));
			cb.executeIndirect(list, gRt.dispatchSig.Get(), 1u, gRt.uploadRing.Get(),
				slotOffset + kOffArgsBase + OpticalD3d12Policy::SlotTripletByteOffset(OpticalD3d12Policy::SlotTriplet::Map),
				nullptr, 0u);
		}

		// Cleaner UI's passes by the game's pictures without interface, after xefg-FakeMichau-tuned-by-Valarck's TunedNative.inl (GPL-3.0). While
		// they are only looked at, just the first one
		const auto recordBare = [&] {
			const D3D12_GPU_VIRTUAL_ADDRESS dummyGpu = gRt.dummyBuf->GetGPUVirtualAddress();
			const D3D12_GPU_VIRTUAL_ADDRESS dummySrvGpu = gRt.dummySrvBuf->GetGPUVirtualAddress();
			const D3D12_GPU_VIRTUAL_ADDRESS listsGpu = gRt.hudLists->GetGPUVirtualAddress();
			const uint32_t now = gRt.armedBareParity, was = now ^ 1u;
			const auto run = [&](const ComPtr<ID3D12PipelineState>& pso, OpticalD3d12Policy::SlotTriplet args) {
				cb.setPso(list, pso.Get());
				cb.executeIndirect(list, gRt.dispatchSig.Get(), 1u, gRt.uploadRing.Get(),
					slotOffset + kOffArgsBase + OpticalD3d12Policy::SlotTripletByteOffset(args), nullptr, 0u);
			};

			EmitMapUavBarrier(list, cb);
			EmitSingleUavBarrier(list, cb, gRt.hudLists.Get());
			if (gRt.armedHudRbBare)
			{
				// What the GPU has counted by now. The CPU reads it some frames later
				EmitResourceTransition(list, cb, gRt.hudLists.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
				cb.copyBufferRegion(list, gRt.statsRb[static_cast<size_t>(gRt.armedHudRbSlot)].res.Get(), kReadbackBareAt,
					gRt.hudLists.Get(), OpticalD3d12Policy::HudCountsAt(hudTilesX, hudTilesY), VulkanPolicy::kHudBareCounts * 4u);
				EmitResourceTransition(list, cb, gRt.hudLists.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
			}
			if (bareFirst)
				CopyPicturesLocked(list, cb, w[38], w[39], gRt.execRealPair, now);

			cb.setRootSig(list, gRt.hudWarpRs.Get());
			for (UINT i = 0; i < 6; ++i) cb.setRootTable(list, i, i == 1u || i == 2u ? gRt.armedShown[i - 1u] : tbl[i]);
			cb.setRootCbv(list, 6u, ringGpu + kOffCbvBare);
			cb.setRootUav(list, 7u, map0Gpu);
			cb.setRootUav(list, 8u, map1Gpu);
			cb.setRootUav(list, 9u, dummyGpu);
			cb.setRootUav(list, 10u, gRt.bareSmall[was]->GetGPUVirtualAddress());
			cb.setRootUav(list, 11u, gRt.bareSmall[now]->GetGPUVirtualAddress());
			cb.setRootUav(list, 12u, dummyGpu);
			cb.setRootUav(list, 13u, listsGpu);
			cb.setRootUav(list, 14u, dummyGpu);
			cb.setRootUav(list, 15u, gRt.bareSway[0]->GetGPUVirtualAddress());
			cb.setRootUav(list, 16u, dummyGpu);
			cb.setRootUav(list, 17u, gRt.bareTiles[was]->GetGPUVirtualAddress());
			cb.setRootUav(list, 18u, gRt.bareTiles[now]->GetGPUVirtualAddress());
			cb.setRootUav(list, 19u, gRt.barePicture[was]->GetGPUVirtualAddress());
			cb.setRootUav(list, 20u, gRt.barePicture[now]->GetGPUVirtualAddress());
			cb.setRootSrv(list, 21u, dummySrvGpu);
			cb.setRootUav(list, 22u, dummyGpu);
			cb.setRootSrv(list, 23u, gRt.armedFlowVa);

			if (bareFirst)
			{
				// The tiles where the shown picture isn't as the one without interface
				run(gRt.psoBare.bare, OpticalD3d12Policy::SlotTriplet::Mask);
				EmitSingleUavBarrier(list, cb, gRt.bareTiles[now].Get());
				EmitSingleUavBarrier(list, cb, gRt.bareSmall[now].Get());
			}
			if (bareFirst && gRt.armedBare && !gRt.armedAlpha)
			{
				// What the game draws in its picture too, as the lines of a scope
				EmitSingleUavBarrier(list, cb, gRt.hudLists.Get());
				run(gRt.psoBare.drawn, OpticalD3d12Policy::SlotTriplet::Grow);
			}
			if (bareFirst && gRt.armedBare)
			{
				// How far the interface that moves went: roughly, to a part of a pixel, and by the tiles around
				EmitResourceTransition(list, cb, gRt.hudLists.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, kHudListsRead);
				cb.setRootUav(list, 13u, dummyGpu);
				cb.setRootSrv(list, 21u, listsGpu);
				cb.setRootUav(list, 15u, dummyGpu);
				cb.setRootUav(list, 16u, gRt.bareSway[0]->GetGPUVirtualAddress());
				cb.setPso(list, gRt.psoBare.coarse.Get());
				cb.executeIndirect(list, gRt.dispatchSig.Get(), 1u, gRt.hudLists.Get(), 48u, nullptr, 0u);
				EmitSingleUavBarrier(list, cb, gRt.bareSway[0].Get());
				cb.setRootUav(list, 15u, gRt.bareSway[0]->GetGPUVirtualAddress());
				cb.setRootUav(list, 16u, gRt.bareSway[1]->GetGPUVirtualAddress());
				cb.setPso(list, gRt.psoBare.fine.Get());
				cb.executeIndirect(list, gRt.dispatchSig.Get(), 1u, gRt.hudLists.Get(), 48u, nullptr, 0u);
				EmitSingleUavBarrier(list, cb, gRt.bareSway[0].Get());
				EmitSingleUavBarrier(list, cb, gRt.bareSway[1].Get());
				cb.setRootUav(list, 15u, gRt.bareSway[1]->GetGPUVirtualAddress());
				cb.setRootUav(list, 16u, gRt.bareSway[0]->GetGPUVirtualAddress());
				run(gRt.psoBare.spread, OpticalD3d12Policy::SlotTriplet::Near);
				EmitSingleUavBarrier(list, cb, gRt.bareSway[0].Get());
				EmitResourceTransition(list, cb, gRt.hudLists.Get(), kHudListsRead, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
				cb.setRootUav(list, 13u, listsGpu);
				cb.setRootSrv(list, 21u, dummySrvGpu);
				cb.setRootUav(list, 15u, gRt.bareSway[0]->GetGPUVirtualAddress());
				cb.setRootUav(list, 16u, dummyGpu);
			}
			if (gRt.armedBare)
				run(gRt.psoBare.tiles, OpticalD3d12Policy::SlotTriplet::Tiles); // which tiles each composition of this frame gets
		};
		if (gRt.armedBare)
			recordBare();

		// Spec r4: map -> mask [-> grow -> near -> layer(indirect list 3)] -> tiles/tilesStats
		if (runHudPasses)
		{
			const D3D12_GPU_VIRTUAL_ADDRESS dummyGpu = gRt.dummyBuf->GetGPUVirtualAddress();
			const D3D12_GPU_VIRTUAL_ADDRESS dummySrvGpu = gRt.dummySrvBuf->GetGPUVirtualAddress();
			const D3D12_GPU_VIRTUAL_ADDRESS listsGpu = gRt.hudLists->GetGPUVirtualAddress();

			EmitMapUavBarrier(list, cb);
			EmitSingleUavBarrier(list, cb, gRt.hudLists.Get());
			EmitSingleUavBarrier(list, cb, gRt.hudStatsBuf.Get());

			cb.setRootSig(list, gRt.hudWarpRs.Get());
			for (UINT i = 0; i < 6; ++i) cb.setRootTable(list, i, i == 1u || i == 2u ? gRt.armedShown[i - 1u] : tbl[i]);
			cb.setRootCbv(list, 6u, ringGpu + kOffCbvHud);
			cb.setRootUav(list, 7u, map0Gpu);
			cb.setRootUav(list, 8u, map1Gpu);
			cb.setRootUav(list, 9u, useColsMap ? gRt.cols->GetGPUVirtualAddress() : dummyGpu);
			cb.setRootUav(list, 10u, gRt.hudMask[hudPrevParity]->GetGPUVirtualAddress());
			cb.setRootUav(list, 11u, gRt.hudMask[hudCurrParity]->GetGPUVirtualAddress());
			cb.setRootUav(list, 12u, gRt.hudTileStamps->GetGPUVirtualAddress());
			cb.setRootUav(list, 13u, listsGpu);
			cb.setRootUav(list, 14u, gRt.hudStatsBuf->GetGPUVirtualAddress());
			cb.setRootUav(list, 15u, hudUseLayer ? gRt.hudWide[hudPrevParity]->GetGPUVirtualAddress() : dummyGpu);
			cb.setRootUav(list, 16u, hudUseLayer ? gRt.hudWide[hudCurrParity]->GetGPUVirtualAddress() : dummyGpu);
			cb.setRootUav(list, 17u, hudUseLayer ? gRt.hudWays[hudPrevParity]->GetGPUVirtualAddress() : dummyGpu);
			cb.setRootUav(list, 18u, hudUseLayer ? gRt.hudWays[hudCurrParity]->GetGPUVirtualAddress() : dummyGpu);
			cb.setRootUav(list, 19u, hudUseLayer ? gRt.hudLayer[hudPrevParity]->GetGPUVirtualAddress() : dummyGpu);
			cb.setRootUav(list, 20u, hudUseLayer ? gRt.hudLayer[hudCurrParity]->GetGPUVirtualAddress() : dummyGpu);
			cb.setRootSrv(list, 21u, dummySrvGpu);
			cb.setRootUav(list, 22u, hudUseLayer ? gRt.hudScenes->GetGPUVirtualAddress() : dummyGpu);
			cb.setRootSrv(list, 23u, gRt.armedFlowVa);

			if (gRt.armedHudFirstOfPair)
			{
				cb.setPso(list, gRt.psoHudMask.Get());
				cb.executeIndirect(list, gRt.dispatchSig.Get(), 1u, gRt.uploadRing.Get(),
					slotOffset + kOffArgsBase + OpticalD3d12Policy::SlotTripletByteOffset(OpticalD3d12Policy::SlotTriplet::Mask),
					nullptr, 0u);

				if (hudMade)
				{
					// The frames as they are, for the passes that take the interface off them
					cb.setPso(list, gRt.psoMade.raw.Get());
					cb.setRootUav(list, 18u, gRt.hudMade[hudCurrParity]->GetGPUVirtualAddress());
					cb.executeIndirect(list, gRt.dispatchSig.Get(), 1u, gRt.uploadRing.Get(),
						slotOffset + kOffArgsBase + OpticalD3d12Policy::SlotTripletByteOffset(OpticalD3d12Policy::SlotTriplet::Made), nullptr, 0u);
					if (hudMadeOlderRaw)
					{
						cb.setRootTable(list, 2u, gRt.armedShown[0]); // t3 has the one to copy
						cb.setRootUav(list, 18u, gRt.hudMade[hudPrevParity]->GetGPUVirtualAddress());
						cb.executeIndirect(list, gRt.dispatchSig.Get(), 1u, gRt.uploadRing.Get(),
							slotOffset + kOffArgsBase + OpticalD3d12Policy::SlotTripletByteOffset(OpticalD3d12Policy::SlotTriplet::Made), nullptr, 0u);
						cb.setRootTable(list, 2u, gRt.armedShown[1]);
					}
					cb.setRootUav(list, 18u, gRt.hudWays[hudCurrParity]->GetGPUVirtualAddress());
				}

				EmitSingleUavBarrier(list, cb, gRt.hudTileStamps.Get()); // read by grow and tiles
				if (hudUseLayer)
				{
					EmitSingleUavBarrier(list, cb, gRt.hudMask[hudCurrParity].Get());
					EmitResourceTransition(list, cb, gRt.hudLists.Get(),
						D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
						kHudListsRead);
					cb.setRootUav(list, 13u, dummyGpu);
					cb.setRootSrv(list, 21u, listsGpu);

					cb.setPso(list, gRt.psoHudGrow.Get());
					cb.executeIndirect(list, gRt.dispatchSig.Get(), 1u, gRt.uploadRing.Get(),
						slotOffset + kOffArgsBase + OpticalD3d12Policy::SlotTripletByteOffset(OpticalD3d12Policy::SlotTriplet::Grow),
						nullptr, 0u);

					EmitSingleUavBarrier(list, cb, gRt.hudWide[hudCurrParity].Get());
					EmitResourceTransition(list, cb, gRt.hudLists.Get(),
						kHudListsRead,
						D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
					cb.setRootUav(list, 13u, listsGpu);
					cb.setRootSrv(list, 21u, dummySrvGpu);

					cb.setPso(list, gRt.psoHudNear.Get());
					cb.executeIndirect(list, gRt.dispatchSig.Get(), 1u, gRt.uploadRing.Get(),
						slotOffset + kOffArgsBase + OpticalD3d12Policy::SlotTripletByteOffset(OpticalD3d12Policy::SlotTriplet::Near),
						nullptr, 0u);

					EmitSingleUavBarrier(list, cb, gRt.hudWays[hudCurrParity].Get());
					EmitResourceTransition(list, cb, gRt.hudLists.Get(),
						D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
						kHudListsRead);
					cb.setRootUav(list, 13u, dummyGpu);
					cb.setRootSrv(list, 21u, listsGpu);

					cb.setPso(list, gRt.psoHudLayer.Get());
					cb.executeIndirect(list, gRt.dispatchSig.Get(), 1u, gRt.hudLists.Get(), 48u, nullptr, 0u);

					EmitSingleUavBarrier(list, cb, gRt.hudLayer[hudCurrParity].Get());
					EmitSingleUavBarrier(list, cb, gRt.hudWays[hudCurrParity].Get());
					EmitSingleUavBarrier(list, cb, gRt.hudScenes.Get()); // for the next pair, which goes on in it
					if (hudMade)
					{
						// The interface off the newer frame, and then off the older one by what is known now
						ID3D12Resource* const older = gRt.hudMade[hudPrevParity].Get();
						ID3D12Resource* const newer = gRt.hudMade[hudCurrParity].Get();
						EmitSingleUavBarrier(list, cb, older);
						EmitSingleUavBarrier(list, cb, newer);
						cb.setPso(list, gRt.psoMade.made.Get());
						cb.setRootUav(list, 17u, older->GetGPUVirtualAddress());
						cb.setRootUav(list, 18u, newer->GetGPUVirtualAddress());
						cb.executeIndirect(list, gRt.dispatchSig.Get(), 1u, gRt.hudLists.Get(), 48u, nullptr, 0u);
						EmitSingleUavBarrier(list, cb, newer);
						if (gRt.armedHudConsecutive)
						{
							cb.setPso(list, gRt.psoMade.older.Get());
							cb.setRootUav(list, 17u, newer->GetGPUVirtualAddress());
							cb.setRootUav(list, 18u, older->GetGPUVirtualAddress());
							cb.executeIndirect(list, gRt.dispatchSig.Get(), 1u, gRt.hudLists.Get(), 48u, nullptr, 0u);
							EmitSingleUavBarrier(list, cb, older);
						}
					}
					EmitResourceTransition(list, cb, gRt.hudLists.Get(),
						kHudListsRead,
						D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
					cb.setRootUav(list, 13u, listsGpu);
					cb.setRootSrv(list, 21u, dummySrvGpu);
				}
				else
				{
					EmitSingleUavBarrier(list, cb, gRt.hudMask[hudCurrParity].Get());
					EmitSingleUavBarrier(list, cb, gRt.hudLists.Get());
				}
			}

			if (!hudMade || hudWantStats) // with the made pictures only for what it counts
			{
				cb.setRootUav(list, 17u, hudUseLayer ? gRt.hudWays[hudPrevParity]->GetGPUVirtualAddress() : dummyGpu);
				cb.setRootUav(list, 18u, hudUseLayer ? gRt.hudWays[hudCurrParity]->GetGPUVirtualAddress() : dummyGpu);
				cb.setPso(list, hudWantStats ? gRt.psoHudTilesStats.Get() : gRt.psoHudTiles.Get());
				cb.executeIndirect(list, gRt.dispatchSig.Get(), 1u, gRt.uploadRing.Get(),
					slotOffset + kOffArgsBase + OpticalD3d12Policy::SlotTripletByteOffset(OpticalD3d12Policy::SlotTriplet::Tiles),
					nullptr, 0u);
			}
			if (hudMade)
			{
				// The tiles where the frames aren't as the ones without interface, and which ones each composition gets
				ID3D12Resource* const tiles = gRt.hudMadeTiles[hudCurrParity].Get();
				ID3D12Resource* const smalls = gRt.hudMadeSmall[hudCurrParity].Get();
				EmitSingleUavBarrier(list, cb, gRt.hudMadeLists.Get());
				cb.setRootUav(list, 10u, gRt.hudMadeSmall[hudPrevParity]->GetGPUVirtualAddress());
				cb.setRootUav(list, 11u, smalls->GetGPUVirtualAddress());
				cb.setRootUav(list, 12u, gRt.hudWays[hudCurrParity]->GetGPUVirtualAddress());
				cb.setRootUav(list, 13u, gRt.hudMadeLists->GetGPUVirtualAddress());
				cb.setRootUav(list, 14u, dummyGpu);
				cb.setRootUav(list, 15u, dummyGpu);
				cb.setRootUav(list, 16u, dummyGpu);
				cb.setRootUav(list, 17u, gRt.hudMadeTiles[hudPrevParity]->GetGPUVirtualAddress());
				cb.setRootUav(list, 18u, tiles->GetGPUVirtualAddress());
				cb.setRootUav(list, 19u, gRt.hudMade[hudPrevParity]->GetGPUVirtualAddress());
				cb.setRootUav(list, 20u, gRt.hudMade[hudCurrParity]->GetGPUVirtualAddress());
				cb.setRootUav(list, 22u, dummyGpu);
				if (gRt.armedHudFirstOfPair)
				{
					cb.setPso(list, gRt.psoMade.bare.Get());
					cb.executeIndirect(list, gRt.dispatchSig.Get(), 1u, gRt.uploadRing.Get(),
						slotOffset + kOffArgsBase + OpticalD3d12Policy::SlotTripletByteOffset(OpticalD3d12Policy::SlotTriplet::Mask), nullptr, 0u);
					EmitSingleUavBarrier(list, cb, tiles);
					EmitSingleUavBarrier(list, cb, smalls);
					EmitSingleUavBarrier(list, cb, gRt.hudMadeLists.Get());
				}
				cb.setPso(list, gRt.psoBare.tiles.Get());
				cb.executeIndirect(list, gRt.dispatchSig.Get(), 1u, gRt.uploadRing.Get(),
					slotOffset + kOffArgsBase + OpticalD3d12Policy::SlotTripletByteOffset(OpticalD3d12Policy::SlotTriplet::Tiles), nullptr, 0u);
			}

			if (hudWantStats)
			{
				EmitResourceTransition(list, cb, gRt.hudStatsBuf.Get(),
					D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
				cb.copyBufferRegion(list, gRt.statsRb[static_cast<size_t>(gRt.armedHudRbSlot)].res.Get(),
					0u, gRt.hudStatsBuf.Get(), 0u, 20u);
				EmitResourceTransition(list, cb, gRt.hudStatsBuf.Get(),
					D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
			}
			if (gRt.armedBareLook)
				recordBare();
		}

		// warpNew keeps stock warpRs
		EmitMapUavBarrier(list, cb);
		if (useColsMap || runHudPasses || gRt.armedBare) // else it's still bound from the map
			setWarpRoot();
		cb.setRootCbv(list, 6, ringGpu + kOffCbvWarpMap);
		cb.setPso(list, WarpFor(kind, act.hdr));
		cb.executeIndirect(list, gRt.dispatchSig.Get(), 1u, gRt.uploadRing.Get(),
			slotOffset + kOffArgsBase + OpticalD3d12Policy::SlotTripletByteOffset(OpticalD3d12Policy::SlotTriplet::WarpNew),
			nullptr, 0u);
		if (kind.model16)
			EmitResourceTransition(list, cb, gRt.flowMap.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

		// Restore host root state (all 51 words!) + stock/W1b warp PSO and emit warpOld via ExecuteIndirect
		ReplayRootState(list, cb, hostRootState);
		cb.setPso(list, currentPso);
		cb.executeIndirect(list, gRt.dispatchSig.Get(), 1u, gRt.uploadRing.Get(),
			slotOffset + kOffArgsBase + OpticalD3d12Policy::SlotTripletByteOffset(OpticalD3d12Policy::SlotTriplet::WarpOld),
			nullptr, 0u);
		return true;
	}

	if (tag == kPsoTagCompose || tag == kPsoTagComposePacked)
	{
		// Composition has 8 descriptor tables (0..7) and 18 root constants at param 8
		const auto& cParam = hostRootState.params[8];
		if (cParam.kind != xefg_unet_chain::ComputeRootState::Kind::Constants)
			return false;
		const uint64_t needC = (1ull << 18u) - 1ull;
		if ((cParam.validMask & needC) != needC)
			return false;

		uint32_t c[18]{};
		std::memcpy(c, cParam.words.data(), sizeof(c));
		D3D12_GPU_DESCRIPTOR_HANDLE cTbl[8]{};
		for (UINT i = 0; i < 8; ++i)
		{
			if (hostRootState.params[i].kind != xefg_unet_chain::ComputeRootState::Kind::Table)
				return false;
			cTbl[i] = hostRootState.params[i].table;
		}

		const bool packed = tag == kPsoTagComposePacked;
		OpticalD3d12Policy::D3d12DescriptorInfo dCompT[4]{}, dOutU0{}, dT0{};
		xefg_provider_desc::ResolveGpuHandle(gRt.device, heap, cTbl[0], 0u, dT0);
		for (uint32_t i = 0; i < (packed ? 3u : 4u); ++i)
			xefg_provider_desc::ResolveGpuHandle(gRt.device, heap, cTbl[0], 1u + i, dCompT[i]);
		xefg_provider_desc::ResolveGpuHandle(gRt.device, heap, cTbl[2], 0u, dOutU0);

		VulkanPolicy::OpticalComposeInputs cIn{};
		cIn.x = x; cIn.y = y; cIn.z = z;
		cIn.c = c; cIn.pushWords = 18u;
		cIn.warpW = gRt.armedWarpWords[38];
		cIn.warpH = gRt.armedWarpWords[39];
		for (int i = 0; i < 4; ++i)
		{
			cIn.warpU[i] = OpticalD3d12Policy::ToOpticalResourceDesc(gRt.armedWarpU[i]);
			cIn.compT[i] = OpticalD3d12Policy::ToOpticalResourceDesc(dCompT[i]);
		}
		cIn.outU0 = OpticalD3d12Policy::ToOpticalResourceDesc(dOutU0);
		cIn.flow = OpticalD3d12Policy::ToOpticalResourceDesc(gRt.armedFlow);
		cIn.frameA = OpticalD3d12Policy::ToOpticalResourceDesc(gRt.armedFrameA);
		cIn.frameB = OpticalD3d12Policy::ToOpticalResourceDesc(gRt.armedFrameB);
		cIn.motion = OpticalD3d12Policy::ToOpticalResourceDesc(gRt.armedMotion);
		cIn.noise = OpticalD3d12Policy::ToOpticalResourceDesc(gRt.armedNoise);
		cIn.useMap = true;
		cIn.packed = packed;
		cIn.otherBindingsValid = packed == gRt.armedKind.packed; // the composition that goes with the warp

		// Probe-only output (Spec §3.5: max 8 lines per context)
		if (gRt.probeActive && !gRt.enabled)
		{
			if (gRt.probeArmed)
			{
				auto& cnt = gRt.probeLines[gRt.execContextKey];
				if (cnt < OpticalD3d12Policy::kOpticalD3d12ProbeMaxLinesPerContext)
				{
					++cnt;
					cIn.t0WrittenInWindow = true;
					const auto cr = VulkanPolicy::CheckOpticalComposition(cIn);
					const char* listType = (list->GetType() == D3D12_COMMAND_LIST_TYPE_COMPUTE) ? "compute" : "direct";
					char buf[512]{};
					std::snprintf(buf, sizeof(buf),
						R"({"warp":"%s","map":"%s","compose":"%s","fmt":%u,"w":%u,"h":%u,"between":%u,"src_transitions":%u,"aliasing":%u,"heap_changed":%u,"placed_overlap":%u,"route":"%s","list":"%s"})",
						gRt.probeWarpStatus.c_str(), gRt.probeMapStatus.c_str(), cr.reason,
						dOutU0.viewFormat, gRt.probeW, gRt.probeH,
						gRt.probeBetween, gRt.probeSrcTrans, gRt.probeAliasing,
						gRt.probeHeapChanged ? 1u : 0u, gRt.probePlacedOverlap ? 1u : 0u,
						gRt.routeName.c_str(), listType);
					EmitLog("optical_d3d12_probe", buf);
				}
				gRt.probeArmed = false;
			}
			return false;
		}

		if (!gRt.enabled)
			return false;

		const auto act = gRt.sm.OnCompose(cIn, dT0.resource);
		if (!act.emitNewCompose)
		{
			if (NeedsColumnSplatLocked())
				gRt.colTracker.OnOpticalAbandon();
			LogSkipOnce(act.skipReason);
			return false;
		}

		// Spec §4.5 step 3 exact order:
		// 1. Write compose CBV
		const uint64_t slotOffset = uint64_t(act.slot) * kSlotStrideBytes;
		uint8_t* slotBase = gRt.uploadPtr + slotOffset;
		uint32_t cbComp[64]{};
		const bool model16 = gRt.armedKind.model16;
		OpticalD3d12Policy::PackD3d12ComposeMapCbv(c, gRt.armedWarpWords, cbComp, model16);
		cbComp[OpticalD3d12Policy::kTurnAt] = CurvedFrames::Word();
		cbComp[OpticalD3d12Policy::kStillShadowsAt] = StillShadows::Word();
		cbComp[OpticalD3d12Policy::kSharperEdgeAt] = SharperEdge::Word();
		CurvedFrames::Count();

		// Sharper motion goes by the columns of this mod's splat, or by the one that XeFG's warp has read: with the padded splat, model 16 or
		// motion vectors of the output's size there are no columns
		const bool sharpKernels = gRt.sharpMotionEnabled && gRt.sharpPsosReady.load(std::memory_order_acquire) &&
		                          gRt.compose2Rs && gRt.psoSharpQuads && gRt.dummyBuf;
		const bool byColumns = sharpKernels && gRt.cols && gRt.colTracker.IsBound();
		const auto& sharpXefg = gRt.psoSharpXefg[gRt.armedKind.fullMotion ? 1 : 0];
		const char* splatReason = !sharpKernels || byColumns ? "ok" : !gRt.compose2XefgRs || !sharpXefg.quads ? "no_kernel" :
			OpticalD3d12Policy::CheckXefgSplat(gRt.armedWarpWords, gRt.armedSplat, gRt.armedSplatUntouched);
		const bool byXefg = sharpKernels && !byColumns && std::strcmp(splatReason, "ok") == 0;
		if (byXefg)
			OpticalD3d12Policy::SetXefgSplat(gRt.armedWarpWords, gRt.armedJitter, cbComp);
		const bool showsInterface = InterfaceShown::gOn.load(std::memory_order_relaxed);
		cbComp[55] = showsInterface ? gRt.armedBare || gRt.armedMade ? 2u : 1u : 0u; // InterfaceShown.hlsl
		if (gRt.armedBare || gRt.armedMade)
		{
			OpticalD3d12Policy::SetHudPicture(gRt.armedWarpWords[38], gRt.armedBare ? gRt.armedPicture : OpticalD3d12Policy::HudPicture::Rgb10A2, cbComp);
			cbComp[54] = gRt.armedBare && gRt.armedAlpha ? 1u : 0u; // bareExact
		}
		std::memcpy(slotBase + kOffCbvCompose, cbComp, sizeof(cbComp));

		gRt.lastComposeKnown = true;
		gRt.lastComposeUseQuads = act.useQuads;
		gRt.lastComposeOwnUi = VulkanPolicy::OpticalComposeOwnInterface(c[14]);
		if (model16)
			EmitResourceTransition(list, cb, gRt.flowMap.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

		// 2. Bind compose root sig, 13 tables, CBV, root UAVs, PSO (Spec §4.3 & r4)
		const D3D12_GPU_VIRTUAL_ADDRESS ringGpu = gRt.uploadRing->GetGPUVirtualAddress() + slotOffset;
		const bool sharpNow = !gRt.latchedSharpSuspend && !gRt.latchedForceDisableSharp;
		const bool canSharpQuads = act.useQuads && (byColumns || byXefg);
		const bool canSharpHudless = act.addsInterface && (byColumns ? gRt.psoSharpQuadsHudless.Get() : byXefg ? sharpXefg.hudless.Get() : nullptr);
		gRt.lastComposeSharp = canSharpQuads || canSharpHudless;
		const bool useSharpQuads = canSharpQuads && sharpNow;
		const bool useSharpHudless = canSharpHudless && sharpNow;

		const bool useHudCompose = gRt.armedHudActive && act.useQuads &&
		                           gRt.hudComposeRs && gRt.psoComposeQuadsList && gRt.psoComposeQuadsHud &&
		                           gRt.hudLists && gRt.dummyBuf;

		// XeFG's tables, but the output (u0) the game's, where the caller has offered it, and the frames (t11, t12) the shown ones
		const bool intoGame = cb.resourceBarrier && OfferedViewLocked(heap, dOutU0, cTbl[2]);
		const auto setTables = [&] {
			for (UINT i = 0; i < 8; ++i) cb.setRootTable(list, i, gRt.armedFed && i >= 6u ? gRt.armedShown[i - 6u] : cTbl[i]);
		};

		// The U-Net's last step and this one by one kernel, if that step was left out for it. Where another composition runs, the step is recorded here first
		const auto acoCalls = AcoCalls(cb);
		xefg_aco::Composition both{};
		const bool plain = act.useQuads && !useHudCompose && !useSharpQuads && !useSharpHudless && !gRt.armedFed && !showsInterface && model16 &&
		                   AcoCompositionLocked(list, heap, cTbl, cbComp, dT0.resource, dOutU0, both);
		if (plain)
			EmitMapUavBarrier(list, cb);
		const bool byAco = xefg_aco::TheCompose().Record(list, acoCalls, plain ? &both : nullptr);

		gRt.lastComposeHasWave32 = false;
		if (byAco)
		{
		}
		else if (useHudCompose)
		{
			const bool useSharpList = useSharpQuads && gRt.tier4SharpPsosReady.load(std::memory_order_acquire) &&
			                          (byXefg ? gRt.hudComposeXefgRs && sharpXefg.list && sharpXefg.hud : gRt.psoSharpQuadsList && gRt.psoSharpQuadsHud);
			const bool byPicture = gRt.armedBare, byMade = gRt.armedMade;
			ID3D12Resource* const lists = byMade ? gRt.hudMadeLists.Get() : gRt.hudLists.Get();
			const uint32_t currParity = gRt.armedHudCandParity;
			const uint32_t prevParity = currParity ^ 1u;
			const D3D12_GPU_VIRTUAL_ADDRESS dummyGpu = gRt.dummyBuf->GetGPUVirtualAddress();

			if (useSharpList && byColumns)
				EmitColsUavBarrier(list, cb);
			EmitMapUavBarrier(list, cb);
			if (!byPicture)
				EmitSingleUavBarrier(list, cb, gRt.hudMask[currParity].Get());
			if (gRt.armedHudUseLayer)
			{
				EmitSingleUavBarrier(list, cb, gRt.hudWide[currParity].Get());
				EmitSingleUavBarrier(list, cb, gRt.hudLayer[currParity].Get());
			}
			EmitResourceTransition(list, cb, lists,
				D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
				kHudListsRead);

			const auto bind = [&](bool xefgSplat) {
				cb.setRootSig(list, xefgSplat ? gRt.hudComposeXefgRs.Get() : gRt.hudComposeRs.Get());
				setTables();
				cb.setRootSrv(list, 8u, gRt.armedFlowVa);
				cb.setRootTable(list, 9u, gRt.armedShown[0]);
				cb.setRootTable(list, 10u, gRt.armedShown[1]);
				cb.setRootTable(list, 11u, gRt.armedWarpTables[3]);
				cb.setRootTable(list, 12u, gRt.armedWarpTables[5]);
				cb.setRootCbv(list, 13u, ringGpu + kOffCbvCompose);
				cb.setRootUav(list, 14u, gRt.map0->GetGPUVirtualAddress());
				cb.setRootUav(list, 15u, gRt.map1->GetGPUVirtualAddress());
				if (xefgSplat) cb.setRootSrv(list, 16u, gRt.armedSplat.gpuVa);
				else cb.setRootUav(list, 16u, useSharpList && byColumns ? gRt.cols->GetGPUVirtualAddress() : dummyGpu);
				cb.setRootUav(list, 17u, (byPicture ? gRt.bareSway[0] : gRt.hudMask[currParity])->GetGPUVirtualAddress());
				cb.setRootUav(list, 18u, dummyGpu);
				cb.setRootUav(list, 19u, gRt.armedHudUseLayer ? gRt.hudWide[currParity]->GetGPUVirtualAddress() : dummyGpu);
				cb.setRootUav(list, 20u, byPicture ? gRt.barePicture[gRt.armedBareParity ^ 1u]->GetGPUVirtualAddress() :
					byMade ? gRt.hudMade[prevParity]->GetGPUVirtualAddress() :
					gRt.armedHudUseLayer ? gRt.hudLayer[prevParity]->GetGPUVirtualAddress() : dummyGpu);
				cb.setRootUav(list, 21u, byPicture ? gRt.barePicture[gRt.armedBareParity]->GetGPUVirtualAddress() :
					byMade ? gRt.hudMade[currParity]->GetGPUVirtualAddress() :
					gRt.armedHudUseLayer ? gRt.hudLayer[currParity]->GetGPUVirtualAddress() : dummyGpu);
				cb.setRootSrv(list, 22u, lists->GetGPUVirtualAddress());
			};
			const bool listByXefg = useSharpList && byXefg;
			bind(listByXefg);

			// 3 disjoint indirect dispatches (plain=0, mask=16, layer=32), no barrier needed between them. By the game's pictures, the mask's list
			// are the tiles that interface goes through on its way, and the layer's the ones where it stays. By the made ones there are only the latter
			cb.setPso(list, listByXefg ? sharpXefg.list.Get() : useSharpList ? InWaves(gRt.psoSharpQuadsListW32, gRt.psoSharpQuadsList) : gRt.psoComposeQuadsList.Get());
			cb.executeIndirect(list, gRt.dispatchSig.Get(), 1u, lists, 0u, nullptr, 0u);

			if ((byPicture || byMade) && listByXefg)
				bind(false); // these read no splat
			if (byPicture)
				cb.setPso(list, gRt.psoBare.composeSway.Get());
			else if (!byMade)
				cb.setPso(list, listByXefg ? sharpXefg.hud.Get() : useSharpList ? InWaves(gRt.psoSharpQuadsHudW32, gRt.psoSharpQuadsHud) : gRt.psoComposeQuadsHud.Get());
			if (!byMade)
				cb.executeIndirect(list, gRt.dispatchSig.Get(), 1u, lists, 16u, nullptr, 0u);

			if (byPicture || byMade)
			{
				// The ones by the alpha say as well where the scene behind the interface isn't known
				const bool tells = byMade || (gRt.armedAlpha && gRt.tier4MadePsosReady.load(std::memory_order_acquire));
				cb.setPso(list, tells ? gRt.psoMade.compose.Get() : gRt.psoBare.compose.Get());
				cb.executeIndirect(list, gRt.dispatchSig.Get(), 1u, lists, 32u, nullptr, 0u);
				// The ones without interface that read from those
				cb.setPso(list, tells ? gRt.psoMade.composeReads.Get() : gRt.psoBare.composeReads.Get());
				cb.executeIndirect(list, gRt.dispatchSig.Get(), 1u, lists, VulkanPolicy::DeltaHudListAt(VulkanPolicy::kHudListReads), nullptr, 0u);
				if (byPicture && !gRt.armedAlpha)
				{
					// The ones with what the game draws in both of its pictures, next to interface and without any
					cb.setPso(list, gRt.psoBare.composeDrawn.Get());
					cb.executeIndirect(list, gRt.dispatchSig.Get(), 1u, lists, VulkanPolicy::DeltaHudListAt(VulkanPolicy::kHudListDrawn), nullptr, 0u);
					cb.setPso(list, gRt.psoBare.composeMarks.Get());
					cb.executeIndirect(list, gRt.dispatchSig.Get(), 1u, lists, VulkanPolicy::DeltaHudListAt(VulkanPolicy::kHudListMarks), nullptr, 0u);
				}
			}
			else if (gRt.armedHudUseLayer && gRt.psoComposeQuadsLayer)
			{
				if (listByXefg)
					bind(false); // the one by the layer reads no splat, and has the other root signature
				cb.setPso(list, InWaves(gRt.psoComposeQuadsLayerW32, gRt.psoComposeQuadsLayer));
				cb.executeIndirect(list, gRt.dispatchSig.Get(), 1u, lists, 32u, nullptr, 0u);
			}

			if (showsInterface && EnsureInterfaceShownLocked())
			{
				bind(false);
				cb.setPso(list, gRt.psoInterfaceShown.Get());
				EmitAllUavBarrier(list, cb); // over what the compositions have written
				cb.dispatch(list, (cbComp[12] + 7u) / 8u, (cbComp[13] + 7u) / 8u, 1u);
			}

			EmitResourceTransition(list, cb, lists,
				kHudListsRead,
				D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

			if (useSharpList)
				NoteSharpLocked(byColumns);
		}
		else if (useSharpQuads || useSharpHudless)
		{
			cb.setRootSig(list, byXefg ? gRt.compose2XefgRs.Get() : gRt.compose2Rs.Get());
			setTables();
			cb.setRootSrv(list, 8, gRt.armedFlowVa);           // t17 flow
			cb.setRootTable(list, 9, gRt.armedShown[0]);       // t20 frame A
			cb.setRootTable(list, 10, gRt.armedShown[1]);      // t21 frame B
			cb.setRootTable(list, 11, gRt.armedWarpTables[3]); // t29 motion
			cb.setRootTable(list, 12, gRt.armedWarpTables[5]); // t31 noise (offset 4)
			cb.setRootCbv(list, 13, ringGpu + kOffCbvCompose);
			cb.setRootUav(list, 14, gRt.map0->GetGPUVirtualAddress());
			cb.setRootUav(list, 15, gRt.map1->GetGPUVirtualAddress());
			if (byXefg) cb.setRootSrv(list, 16, gRt.armedSplat.gpuVa);
			else cb.setRootUav(list, 16, gRt.cols->GetGPUVirtualAddress());
			const D3D12_GPU_VIRTUAL_ADDRESS dummyGpu = gRt.dummyBuf->GetGPUVirtualAddress();
			for (UINT u = 17u; u <= 21u; ++u) cb.setRootUav(list, u, dummyGpu);
			if (byXefg) cb.setPso(list, useSharpHudless ? sharpXefg.hudless.Get() : sharpXefg.quads.Get());
			else cb.setPso(list, useSharpHudless ? InWaves(gRt.psoSharpQuadsHudlessW32, gRt.psoSharpQuadsHudless) : InWaves(gRt.psoSharpQuadsW32, gRt.psoSharpQuads));

			if (byColumns)
				EmitColsUavBarrier(list, cb);
			EmitMapUavBarrier(list, cb);
			cb.dispatch(list, act.quadArgs.x, act.quadArgs.y, act.quadArgs.z);
			NoteSharpLocked(byColumns);
		}
		else
		{
			if (gRt.sharpMotionEnabled)
			{
				++gRt.sharpPlainCount;
				if (!act.useQuads && !act.addsInterface)
				{
					gRt.sharpLastReason = "not_quads";
					if (!gRt.loggedSharpNotQuads)
					{
						gRt.loggedSharpNotQuads = true;
						EmitLog("sharp_motion", R"({"state":"off","reason":"not_quads"})");
					}
				}
				else if (sharpKernels && !gRt.lastComposeSharp)
				{
					gRt.sharpLastReason = byColumns || byXefg ? "no_kernel" : splatReason; // the first: with the interface added
					if (!gRt.loggedSharpNoSplat)
					{
						gRt.loggedSharpNoSplat = true;
						EmitLog("sharp_motion", R"({"state":"off","reason":")" + gRt.sharpLastReason + R"("})");
					}
				}
			}
			const auto bind = [&](D3D12_GPU_DESCRIPTOR_HANDLE picture) {
				cb.setRootSig(list, gRt.composeRs.Get());
				setTables();
				if (picture.ptr != cTbl[2].ptr)
					cb.setRootTable(list, 2, picture);
				cb.setRootSrv(list, 8, gRt.armedFlowVa);           // t17 flow
				cb.setRootTable(list, 9, gRt.armedShown[0]);       // t20 frame A
				cb.setRootTable(list, 10, gRt.armedShown[1]);      // t21 frame B
				cb.setRootTable(list, 11, gRt.armedWarpTables[3]); // t29 motion
				cb.setRootTable(list, 12, gRt.armedWarpTables[5]); // t31 noise (offset 4)
				cb.setRootCbv(list, 13, ringGpu + kOffCbvCompose);
				cb.setRootUav(list, 14, gRt.map0->GetGPUVirtualAddress());
				cb.setRootUav(list, 15, gRt.map1->GetGPUVirtualAddress());
				cb.setPso(list, act.useQuads ? gRt.psoComposeQuads.Get() : gRt.psoComposeMap.Get());
			};
			bind(cTbl[2]);

			// 3. UAV barrier(map0, map1) + Dispatch new composition
			EmitMapUavBarrier(list, cb);
			cb.dispatch(list, act.composeArgs.x, act.composeArgs.y, act.composeArgs.z);
			if (plain)
				xefg_aco::TheCompose().Try(list, acoCalls, &both, [&](D3D12_GPU_DESCRIPTOR_HANDLE picture) {
					bind(picture);
					cb.dispatch(list, act.composeArgs.x, act.composeArgs.y, act.composeArgs.z);
				});
		}

		if (model16)
			EmitResourceTransition(list, cb, gRt.flowMap.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
		if (intoGame)
		{
			EmitSingleUavBarrier(list, cb, gOffered.resource); // for what is drawn on it next. XeFG's own barrier is for its output
			gOffered.written = true;
			if (gRt.composedIntoOutput++ == 0u)
				EmitLog("compose_into_output", R"({"state":"on"})");
		}

		// 4. ONLY AFTER new composition dispatch: patch slot triplets (map/warpNew/warpOld + Clear/Splat + HUD)
		gRt.lastOpticalCommitExec = gRt.execSeq;
		gRt.sm.CommitAfterNewComposeDispatch(act.useQuads);
		if (NeedsColumnSplatLocked())
			gRt.colTracker.OnOpticalCommit(gRt.sm.MutableRing());
		if ((useHudCompose || (gRt.armedHudProbe && act.useQuads)))
		{
			gRt.sm.MutableRing().CommitHud(
				act.slot,
				gRt.armedHudMaskArgs,
				gRt.armedHudGrowArgs,
				gRt.armedHudNearArgs,
				gRt.armedHudTilesArgs,
				gRt.armedHudMadeArgs);
			if (!gRt.armedBare)
			{
				gRt.hudCommittedPair = gRt.execRealPair;
				gRt.hudCommittedLayer = gRt.armedHudUseLayer;
				gRt.hudCommittedMade = gRt.armedMade;
				gRt.hudStamp = gRt.armedHudCandStamp;
				gRt.hudParity = gRt.armedHudCandParity;
			}
			if (gRt.armedBare || gRt.armedBareLook)
			{
				gRt.bareCommittedPair = gRt.execRealPair;
				gRt.bareParity = gRt.armedBareParity;
			}
			if (gRt.armedHudRbSlot >= 0)
				gRt.armedHudRbCommitted = true;
			if (useHudCompose)
			{
				gRt.lastCleanerUiCommitExec = gRt.execSeq;
				gRt.cleanerUiBy = gRt.armedBy;
				D3D12_CPU_DESCRIPTOR_HANDLE cpu{};
				D3D12_GPU_DESCRIPTOR_HANDLE gpu{};
				gRt.cleanerUiCanFeed = gRt.armedBare && HudTier::GoesByHudless(gRt.armedBy) && gRt.shownView != 0u &&
					xefg_provider_desc::OwnDescriptor(gRt.device, heap, 0u, cpu, gpu);
				if (gRt.armedFed && !gRt.loggedFed)
				{
					gRt.loggedFed = true;
					EmitLog("cleaner_ui_scene", R"({"state":"on"})");
				}
				if (gRt.cleanerUiCommits++ == 0u)
					EmitLog("cleaner_ui", std::string(R"({"state":"active","reason":"first_commit","layer":)") + (gRt.armedHudUseLayer ? "true" : "false") +
						(gRt.armedAlpha ? R"(,"by":"alpha"})" : gRt.armedBare ? R"(,"by":"hudless"})" : gRt.armedMade ? R"(,"by":"made"})" : R"(,"by":"itself"})"));
				if (gRt.armedHudUseLayer)
					++gRt.cleanerUiLayerCommits;
				if (!gRt.cleanerUiLatchArmed && !gRt.cleanerUiLatchCleared)
					ArmCleanerUiLatchLocked();
			}
		}
		else if (gRt.armedNothing)
		{
			// As it should be: whoever waits for Cleaner UI isn't to take it for one that can't run
			++gRt.cleanerUiNothings;
			gRt.lastCleanerUiCommitExec = gRt.execSeq;
			gRt.cleanerUiBy = gRt.armedBy;
			gRt.cleanerUiCanFeed = false;
		}
		SyncAllSlotTriplets(act.slot);

		// W16 lesson: re-arm crash latch on first Execute commit (cleared after 600 commits or clean exit).
		if (!gRt.latchArmed && !gRt.latchCleared)
			ArmCrashLatchLocked();

		// 5. Restore host root state & stock composition PSO
		ReplayRootState(list, cb, hostRootState);
		cb.setPso(list, currentPso);
		return true;
	}

	return false;
}

#endif // _WIN32 || XEFG_LINUX_SYNTAX_CHECK

} // namespace xefg_optical_d3d12
