#pragma once
// xvk: the minimal D3D12-on-Vulkan layer that runs Intel's unmodified XeSS-FG/XeLL CPU code on a game's own Vulkan
// device (XeMFG on Vulkan). It implements only the D3D12/DXGI subset XeFG uses and fails closed on anything else.
// Compute programs come from embedded SPIR-V, translated from the exact DXIL and matched by the DXIL's SHA-256
// (xess/vulkan/generate_xvk_programs.py).
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#ifndef VK_USE_PLATFORM_WIN32_KHR
#define VK_USE_PLATFORM_WIN32_KHR
#endif
#include <vulkan/vulkan.h>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include "../MfgPort/FallbackFlowScalePolicy.h"
#include "../MfgPort/Dp4aPerformancePolicy.h"
#include "../HudTierPolicy.h"
#include "VulkanDp4aPolicy.h"

namespace xvk
{
struct QueueId
{
    uint32_t family;
    uint32_t index;
};

struct DeviceDesc
{
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;                   // created with the extensions and features PrepareDevice adds
    PFN_vkGetInstanceProcAddr getInstanceProcAddr = nullptr;   // the loader's own entry, never an interposed one
    uint32_t queueCount = 0;                            // queues only the layer submits to, all in one family;
    const QueueId* queues = nullptr;                    // the last one presents, the others back D3D12 queues
    HMODULE programModule = nullptr;                    // module holding the embedded program set
    bool presentIds = false;                            // VK_KHR_present_id with its presentId feature on
    // Optional: device functions to use instead of vkGetDeviceProcAddr's (a host whose swap chain and present
    // entries are hooked passes its originals, so the layer's own calls never re-enter its hooks). Null = loader's.
    PFN_vkVoidFunction (VKAPI_PTR* deviceProcOverride)(void* user, const char* name) = nullptr;
    void* deviceProcOverrideUser = nullptr;
    // vkprov.1: a recorded device has no queues of its own (queueCount 0). Every D3D12 command list records into the
    // command buffer given to BeginRecording, D3D12 queue submissions and fence signals complete at once, and objects
    // released meanwhile are destroyed once the GPU has run that command buffer. `recordedFamily` is the queue family
    // of the command buffers it records into.
    bool recorded = false;
    uint32_t recordedFamily = 0;
    // Explicit extension enablement: a non-null device entry point does not prove enablement.
    bool tensorExtensions = false;
    uint32_t binaryImportSpec = 0;
    uint32_t imageViewHandleSpec = 0;
    // VK_KHR_cooperative_matrix enablement (AMD WMMA / Intel XMX)
    bool coopMatrixExtensions = false;
    uint32_t coopMatrixSpec = 0;
    // Optional VK_KHR_pipeline_executable_properties (zero-runtime-cost init ISA stats logging)
    bool pipelineExecutableProperties = false;
    // Optional VK_EXT_memory_priority (priority=1.0 on device-local allocations to resist WDDM eviction)
    bool memoryPriority = false;
    // Vulkan 1.3 subgroupSizeControl / computeFullSubgroups enabled on VkDevice (required for DP4A dot kernels)
    bool subgroupSizeControlEnabled = false;
    bool computeFullSubgroupsEnabled = false;
    // Vulkan 1.0 shaderInt16 enabled on VkDevice (the U-Net's upsample in 16-bit lanes)
    bool shaderInt16Enabled = false;
    // Optional dedicated queue for synchronous startup self-test (null = use xvk queue or deferred recorded epoch)
    VkQueue selfTestQueue = VK_NULL_HANDLE;
    // Vulkan 1.0 shaderStorageImageWriteWithoutFormat enabled on VkDevice (required for W1 DeltaWarp)
    bool storageImageWriteWithoutFormatEnabled = false;
    // INI RewrittenWarp setting (default true; overridden by XEFG_DELTA_WARP)
    bool rewrittenWarpEnabled = true;
    // INI VulkanWarpAnyAmd: the warp and composition rewrites also on AMD drivers and GPUs nobody measured
    bool warpAnyAmd = false;
    // Vulkan 1.0 shaderStorageImageExtendedFormats enabled on VkDevice (required for W1c OpticalCompose)
    bool storageImageExtendedFormatsEnabled = false;
    // INI OpticalCompose setting (default true; overridden by XEFG_OPTICAL_COMPOSE)
    bool opticalComposeEnabled = true;
    // Cross-session crash latch status for W1c OpticalCompose (read by VulkanRuntime before device creation)
    bool opticalComposeCrashLatched = false;
    // W16: INI RewrittenWarpAll setting (default false; overridden by XEFG_DELTA_WARP_ALL)
    bool rewrittenWarpAllEnabled = false;
};

struct TensorOptions
{
    bool fullBarriers = false;
    // V0 matrix selectors. No product caller enables the route before equivalence is established.
    bool texturing64 = true;
    bool elfModule = false;
    bool argumentParams = false;
};

enum class MatCLayout : uint8_t
{
    Unknown = 0,
    Gfx11Reg = 1, // RDNA 3 Wave32 16x16x16: C[g + i*2][p] (verified 256/256)
    Gfx12Reg = 2, // RDNA 4 Wave32 16x16x16: C[g*8 + i][p] (verified 256/256)
    Emulated = 3, // Non-Wave32 or emulated coopmat (e.g. RDNA 2 len=16, heavy VGPR spill)
};

struct CoopMatrixOptions
{
    bool fullBarriers = false;
    MatCLayout matCLayout = MatCLayout::Unknown;
    uint8_t rdna3RegMode = 0; // 0=all_reg (default), 1=sacc4, 2=sacc7, 3=all_sacc, 4=measured (overridden by XEFG_COOP_MATRIX_RDNA3_REG_MODE)
    bool subgroupSizeControlEnabled = true;
    bool computeFullSubgroupsEnabled = true;
    bool coopMatTune = false; // Opt-in tuning (XEFG_COOPMAT_TUNE / CoopMatTune): WG_SWIZZLE + Flow tile_h + parity check
    uint32_t wgSwizzle = 8u;  // Specialization constant WG_SWIZZLE (0=linear, 2..32=band width)
    bool rdna2OptIn = false;  // Opt-in RDNA 2 coopmat (XEFG_RDNA2_COOPMAT=1) with automatic DP4a parity guard
};

bool InstallTensorCores(ID3D12Device*, const void* fatbin, size_t bytes, const TensorOptions&, std::string& reason) noexcept;
void SetTensorCoresEnabled(ID3D12Device*, bool enabled) noexcept;

bool InstallCoopMatrix(ID3D12Device*, const wchar_t* moduleDir, const CoopMatrixOptions&, std::string& reason) noexcept;
void SetCoopMatrixEnabled(ID3D12Device*, bool enabled) noexcept;
// ACO's kernels for the model-16 U-Net (AcoVulkan.h), where the game's device has what they need. null, or why they can't be had. Nothing runs until the
// option is on. Forget: their memory and pipelines go, and the next picture starts from the beginning
struct AcoOptions
{
    std::filesystem::path pack;     // aco_unet.bin
    std::filesystem::path standIns; // only on a device that is the CPU: a folder with step0.spv to step11.spv, which run in place of the machine code
    uint32_t wrong = 0;             // and a fault that those make
    void (*log)(const char*, const std::string&) noexcept = nullptr;
    bool (*begin)() noexcept = nullptr;   // before the driver gets anything of this. False: a game crashed on it before
    void (*settled)() noexcept = nullptr; // it has run for a while
};
const char* InstallAco(ID3D12Device*, const AcoOptions&) noexcept;
void ForgetAco(ID3D12Device*) noexcept;
// The pipelines that are new are kept for the next start, by another thread (WriteSoon.h). Where all of a context's are made
void FlushPipelineCaches(ID3D12Device*) noexcept;
bool HasCoopMatrixStride5(ID3D12Device*) noexcept;
void ResetCoopMatrixBatchStride(ID3D12Device*) noexcept;
void ConsumeCoopMatrixBatchStride(ID3D12Device*, uint32_t& outStride4, uint32_t& outStride5, uint32_t& outFallbacks) noexcept;

// Optional per-layer GPU timestamps of the cooperative-matrix route (diagnostic, XEFG_COOP_MATRIX_LAYER_BENCH=1). The
// caller owns the query pool and a range of capacity queries starting at firstQuery, reset on the command buffer before
// recording. While installed, every cooperative-matrix launch is bracketed by two BOTTOM_OF_PIPE timestamps and its layer
// id (1-based) recorded; launches past the range are counted in dropped. Install before XeFG records into the command
// buffer and uninstall (nullptr) right after, on the recording thread.
struct CoopMatrixLayerTimestamps
{
    static constexpr uint32_t kMaxPairs = 256;
    VkQueryPool pool = VK_NULL_HANDLE;
    uint32_t firstQuery = 0;
    uint32_t capacity = 0; // queries, at most 2 * kMaxPairs
    uint32_t used = 0;     // queries written, always even
    uint32_t dropped = 0;
    uint8_t layer[kMaxPairs]{};
    uint16_t outW[kMaxPairs]{};
    uint16_t outH[kMaxPairs]{};
    uint16_t outSlices[kMaxPairs]{};
    uint16_t gridX[kMaxPairs]{};
    uint16_t gridY[kMaxPairs]{};
    uint16_t gridZ[kMaxPairs]{};
    // Rdna3RegMode::Measured: what the times depend on besides the shader, from the caller, and whose turn it was for each layer, which the route fills
    // in when this is installed
    uint64_t size = 0;
    uint32_t turn[17]{};
};
// Whether it has layers to time, for which every batch needs timestamps. And what they took in one batch, 0 where there is no time
bool WantsCoopMatrixTimes(ID3D12Device*) noexcept;
void TookCoopMatrixTimes(ID3D12Device*, const CoopMatrixLayerTimestamps& timestamps, const double (&seconds)[17]) noexcept;
void SetCoopMatrixLayerTimestamps(ID3D12Device*, CoopMatrixLayerTimestamps* timestamps) noexcept;
void SetCoopMatrixParitySlot(ID3D12Device*, uint32_t slot) noexcept;
void PollCoopMatrixParity(ID3D12Device*, uint32_t completedSlot) noexcept;

// Optional per-pass GPU timestamps of everything else XeFG records (diagnostic, XEFG_NON_WMMA_PASS_BENCH=1): every
// regular Dispatch (cooperative-matrix launches excluded, a layer that falls back to its stock program included), copy and
// UAV clear on an xvk command list is bracketed by two ALL_COMMANDS timestamps. program holds the first 16 hex digits of
// the program's SHA-256 (0 for copies and clears), kind is VulkanPolicy::PassKind. Same ownership rules as above.
struct PassTimestamps
{
    static constexpr uint32_t kMaxPairs = 1024;
    VkQueryPool pool = VK_NULL_HANDLE;
    uint32_t firstQuery = 0;
    uint32_t capacity = 0; // queries, at most 2 * kMaxPairs
    uint32_t used = 0;     // queries written, always even
    uint32_t dropped = 0;
    uint64_t program[kMaxPairs]{};
    uint8_t kind[kMaxPairs]{};
    uint16_t gridX[kMaxPairs]{};
    uint16_t gridY[kMaxPairs]{};
    uint16_t gridZ[kMaxPairs]{};
};
void SetPassTimestamps(ID3D12Device*, PassTimestamps* timestamps) noexcept;

// What the device needs. The SPIR-V is version 1.6, so the device must run at Vulkan 1.3 or later.
constexpr uint32_t kRequiredApiVersion = VK_API_VERSION_1_3;

HRESULT CreateDevice(const DeviceDesc& desc, REFIID riid, void** device) noexcept;
HRESULT CreateFactory(ID3D12Device* device, REFIID riid, void** factory) noexcept;
// The game's surface for a window: swap chains the layer creates on that window use it and never destroy it.
// `exclusive` is the game's VK_EXT_full_screen_exclusive mode for it (DEFAULT: none asked for); the
// layer's swap chains on the surface are created with it. `presentMode` is the mode the game asked for; a
// game on MAILBOX keeps it for XeFG's tearing presents (otherwise IMMEDIATE).
void RegisterSurface(ID3D12Device* device, HWND window, VkSurfaceKHR surface,
                     VkFullScreenExclusiveEXT exclusive = VK_FULL_SCREEN_EXCLUSIVE_DEFAULT_EXT,
                     VkPresentModeKHR presentMode = VK_PRESENT_MODE_IMMEDIATE_KHR) noexcept;
void ForgetSurface(HWND window) noexcept;
// A layer swap chain on the registered surface could not create its VkSwapchainKHR (its frames are dropped).
bool SurfaceBroken(HWND window) noexcept;
// Successful vkQueuePresentKHR calls by every layer swap chain.
uint64_t PresentCount() noexcept;
// Programs the embedded set holds, and how many creations failed closed for a missing program.
size_t EmbeddedProgramCount(HMODULE module) noexcept;
uint64_t MissingProgramCount() noexcept;

// NVIDIA Reflex (VK_NV_low_latency2) on the layer's swap chains and AMD Anti-Lag 2 (VK_AMD_anti_lag) on its
// device, for the host's low-latency output. While Reflex is on, a layer swap chain created on a device with the
// extension's functions gets low latency mode; the sleep mode goes to every such chain, now and when one is created,
// and its presents carry out-of-band present markers (the real frame also its present id) for the batch's frame.
struct ReflexMode
{
    bool on = false;
    bool lowLatency = false;
    bool boost = false;
    uint32_t minimumIntervalUs = 0;   // the FPS limit, as the base frame interval
    bool operator==(const ReflexMode&) const = default;
};
void SetReflexMode(ID3D12Device* device, const ReflexMode& mode) noexcept;
// Reflex's sleep for the next frame on the window's low-latency swap chain, waited for at most `timeoutNs`; false when
// the window has none (the caller sleeps another way).
bool ReflexSleep(HWND window, uint64_t timeoutNs) noexcept;
void ReflexMarker(HWND window, uint64_t frame, VkLatencyMarkerNV marker) noexcept;
// The host's frame id of XeFG's first frame on the window's next layer swap chain: XeFG numbers its frames from 0 per
// context (the low 32 bits of its present's frame), the host's ids run on across the game's swap chains.
void SetFrameBase(HWND window, uint64_t base) noexcept;
// Anti-Lag 2's input or present stage for `frame` (maxFps 0: no limit); false without the extension's function.
bool AntiLagUpdate(ID3D12Device* device, bool on, uint32_t maxFps, VkAntiLagStageAMD stage, uint64_t frame) noexcept;

// vkprov.1, recorded devices only. Between BeginRecording and EndRecording every D3D12 command list records into
// `commandBuffer` (recording state, the caller's; it is never begun, ended or submitted here). EndRecording records
// an event at its end; the device learns from it when the GPU has run that work. False: not a recorded device, or
// a recording is already open.
bool BeginRecording(ID3D12Device* device, VkCommandBuffer commandBuffer) noexcept;
void EndRecording(ID3D12Device* device) noexcept;
// Closes an open recording that will never be submitted (e.g. failed init/execute) without pushing an
// unsubmitted VkEvent epoch, clamping in-flight graves to the last submitted epoch and collecting ready ones.
void CancelRecording(ID3D12Device* device) noexcept;
// Reverts the most recent EndRecording() epoch when the caller failed to submit that command buffer
// (e.g. vkEndCommandBuffer / vkCreateFence / vkQueueSubmit2 failed), preventing permanent grave/VRAM leaks.
void DiscardLastRecording(ID3D12Device* device) noexcept;
// Waits (bounded) until the GPU has run every recording ended so far; false on timeout or a recording never
// submitted.
bool WaitRecordedIdle(ID3D12Device* device, uint64_t timeoutNs) noexcept;
// Schedules a Vulkan cleanup callback on the xvk device's grave queue so it runs once every
// currently-submitted, open, or pending-init recording epoch completes (or when ~Device() drains).
// Returns false if device is null, already abandoned, or destroy is empty (caller may destroy directly).
bool DeferDestroyAfterRecorded(ID3D12Device* device, std::function<void()> destroy) noexcept;
// Marks the underlying xvk device as abandoned (after vkDestroyInstance or VK_ERROR_DEVICE_LOST) so
// subsequent Resource destructors, DeferDestroy(), Collect(), and WaitIdle() skip all Vulkan ICD calls.
void AbandonDevice(ID3D12Device* device) noexcept;
// The VkImage behind an xvk texture (null for buffers and foreign objects). Its layout is GENERAL.
VkImage ImageOf(ID3D12Resource* resource) noexcept;
// Wraps an externally-owned VkImage (for example an imported D3D12 shared texture) as an xvk ID3D12Resource
// with zero copy. The caller retains ownership of the VkImage and manages its layout transitions.
HRESULT WrapExternalImage(ID3D12Device* device, const D3D12_RESOURCE_DESC& desc, VkImage image,
                          VkFormat imageFormat, REFIID riid, void** resource) noexcept;
struct AllocStats
{
    uint64_t deviceLocalBytes = 0;
    uint64_t nonLocalBytes = 0;
    uint64_t stagingBytes = 0;
};
AllocStats QueryAllocStats() noexcept;

struct FlowShareRecording
{
    FallbackFlowScale::VulkanShareBatchState batch{};
    uint32_t firstSpan = 0;
    bool loggedSpanMismatch = false;
};
void SetCommandListFlowShare(ID3D12GraphicsCommandList* list, FlowShareRecording* recording) noexcept;
bool IsFlowUpReady(ID3D12Device* device) noexcept;
bool HasFlowUpProgram(ID3D12Device* device) noexcept;
xefg_dp4a_perf::DotSupportLevel DotSupport(ID3D12Device* device, uint32_t* outWaveSize = nullptr) noexcept;
const char* DotSupportReason(ID3D12Device* device) noexcept;
VulkanDp4aPolicy::SelfTestState DotSelfTestState(ID3D12Device* device) noexcept;
bool HasDotPayload(ID3D12Device* device) noexcept;
bool BeginDotPort(ID3D12GraphicsCommandList* list, uint32_t waveSize, int32_t model) noexcept;
// Which of a pair's generated frames is recorded first, from 1 on, and how many there are: the side frames' U-Net may be a smaller one. Before BeginDotPort
void SetPairFrames(uint32_t first, uint32_t count) noexcept;
// Right after it: XeFG's context, the view of both of the game's pictures, and whether there's a cut between them (xefg_dp4a_port::DescribePair)
void DescribePair(const void* context, const float before[16], const float now[16], bool cut) noexcept;
void EndDotPort(ID3D12GraphicsCommandList* list) noexcept;
uint32_t DotPortedParts() noexcept;
bool IsXvkDevice(ID3D12Device* device) noexcept;
bool IsDeltaWarpActive(ID3D12Device* device) noexcept;
std::string DeltaWarpReason(ID3D12Device* device);

struct OpticalComposeStats
{
    bool active = false;
    bool mapActive = false;
    bool gpuVerified = false;
    std::string reason;
    std::string path;
    std::string compose;
    std::string lastFlush;
    uint64_t committed = 0;
    uint64_t mapCommitted = 0;
    uint64_t flushed = 0;
};
bool IsOpticalComposeActive(ID3D12Device* device) noexcept;
uint64_t OpticalComposeCommitCount(ID3D12Device* device) noexcept;
bool IsDeltaWarpUntested(ID3D12Device* device) noexcept;
uint64_t DeltaWarpSeenCount(ID3D12Device* device) noexcept;
OpticalComposeStats GetOpticalComposeStats(ID3D12Device* device);
void SetOpticalComposeMeasureSuspended(ID3D12Device* device, bool off) noexcept;
void SetDebugLines(ID3D12Device* device, bool on) noexcept; // which only XeFG's own last pass draws
void SetDeltaWarpMeasureSuspended(ID3D12Device* device, bool off) noexcept;
bool HasStockWarpFallback(ID3D12Device* device) noexcept;
void SetSkipWaitsEnabled(ID3D12Device* device, bool on) noexcept;
void SetSkipWaitsMeasureSuspended(ID3D12Device* device, bool off) noexcept;
// Sharper motion and Cleaner UI (Delta-FG's) in OpticalCompose's composition by quads
struct SharpHudStats
{
    bool sharpReady = false; // its pipelines are there
    bool sharpActive = false; // in the last composition
    bool sharpStraight = false; // in the form for AMD's Windows driver
    std::string sharpReason = "off";
    uint64_t sharpFrames = 0;
    bool cleanerUiReady = false;
    bool cleanerUiActive = false;
    bool cleanerUiRuns = false; // the same but for a frame or two without it, for the menu
    bool cleanerUiByImage = false; // it can go by the game's pictures without interface
    HudTier::CleanerUiBy cleanerUiBy = HudTier::CleanerUiBy::Itself; // and whether the last composition did
    std::string cleanerUiReason = "off";
    uint64_t cleanerUiFrames = 0;
};
void SetSharperMotionEnabled(ID3D12Device* device, bool on, bool forced) noexcept;
bool SharperMotionIsRight(ID3D12Device* device, bool forced) noexcept; // whether its driver makes the right thing of it, or that doesn't matter
void SetCleanerUiWanted(ID3D12Device* device, bool on) noexcept;
// The game's own picture for the one frame that the next Execute generates, by a view that a shader may write through: a composition of this mod's own
// writes there and not into XeFG's output. Null: none. TakeOffered tells whether one did, and that the picture isn't offered any more
void OfferOutput(ID3D12Device* device, VkImageView view, VkFormat format, uint32_t width, uint32_t height) noexcept;
bool TakeOffered(ID3D12Device* device) noexcept;
// The pair of real frames that the next recordings are for, as OpticalD3d12Policy::NextHudPair counts them. 0: no Cleaner UI. older, newer: the
// game's pictures without interface for the two, whole and of the output's size, or null. olderShown, newerShown: the shown ones, if XeFG has
// those without interface in their place: the compositions go on with these. They are only read until the next call.
// alone: Cleaner UI goes by the game's pictures or not at all (OpticalD3d12Policy::HudColorsLink::SetAlone)
// byAlpha: they aren't the game's, but made of the shown ones' alphas (src/HudByAlpha.h)
// grained: the game's, with the film grain of the shown ones (src/HudGrain.h). Without it nothing was alike, so they are looked at anew
void SetCleanerUiPair(ID3D12Device* device, uint32_t pair, ID3D12Resource* older = nullptr, ID3D12Resource* newer = nullptr,
                      ID3D12Resource* olderShown = nullptr, ID3D12Resource* newerShown = nullptr, bool alone = false, bool byAlpha = false,
                      bool grained = false) noexcept;
void SetSharpHudCrashLatched(ID3D12Device* device, bool latched) noexcept;
// Before XeFG makes a context's pipelines: the bits of its output's colours, 1 if its depth is reversed, 0 if not, and its model. OpticalCompose
// then only makes its own for that. 0 and -1: not known, all of them
void SetOpticalOutput(ID3D12Device* device, uint32_t bits, int32_t depthInverted, int32_t model) noexcept;
void SetSharperMotionMeasureSuspended(ID3D12Device* device, bool off) noexcept;
void SetCleanerUiMeasureSuspended(ID3D12Device* device, bool off) noexcept;
void SetSharpHudForcedOff(ID3D12Device* device, bool off) noexcept; // both, while M1 measures what they go in
SharpHudStats GetSharpHudStats(ID3D12Device* device);
struct SkipWaitsStats
{
    bool active = false;
    uint32_t lastAsked = 0;
    uint32_t lastSkipped = 0;
};
SkipWaitsStats GetSkipWaitsStats(ID3D12Device* device) noexcept;
struct FastNetworksStats
{
    bool active = false;
    std::string reason = "off_in_menu";
    bool others = false; // a card that isn't RDNA 2
};
void SetFastNetworksEnabled(ID3D12Device* device, bool on) noexcept;
void SetFastNetworksEnvOverride(ID3D12Device* device, bool set, bool val) noexcept;
void SetFastNetworksMeasureSuspended(ID3D12Device* device, bool off) noexcept;
FastNetworksStats GetFastNetworksStats(ID3D12Device* device) noexcept;
bool AreFastNetworksReadyForMeasure(ID3D12Device* device) noexcept;
struct ColumnSplatStats
{
    bool active = false;
    bool usable = false; // as active, but M1 holding it back doesn't count
    std::string reason = "off";
    uint32_t gridW = 0;
    uint32_t gridH = 0;
    uint64_t splats = 0;
    uint64_t stock = 0;
    uint64_t undone = 0;
    std::string lastUndo;
};
// Pads the edges of what moves, in place of XeFG's own motion vector splat. IsSplatPadded: and there is a shader for that
void SetSplatPadded(ID3D12Device* device, bool on) noexcept;
bool IsSplatPadded(ID3D12Device* device) noexcept;
bool HasPaddedSplat(ID3D12Device* device) noexcept; // whether it's on or not
void SetColumnSplatEnabled(ID3D12Device* device, bool on) noexcept;
void SetColumnSplatMeasureSuspended(ID3D12Device* device, bool off) noexcept;
ColumnSplatStats GetColumnSplatStats(ID3D12Device* device);
}
