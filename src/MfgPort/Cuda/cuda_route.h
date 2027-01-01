#pragma once
#include <atomic>
#include <cstdint>
// Ported from MFG-Unlocker source/native/xess/cuda/cuda_route.h, MIT licensed, see NOTICE.md.
// The tensor-core route for XeFG's ported MFG model (V1.5.1).
//
// On an NVIDIA adapter with compute capability 7.5 (RTX 20; not the Turing parts without tensor
// cores), 8.6 (RTX 30), 8.9 (RTX 40) or 12.0 (RTX 50), each Dispatch of a
// recognized int8 conv layer program becomes a launch of the equivalent CUDA kernel
// (xefg_cuda_layers.cu) in the same D3D12 command list, through NvAPI_D3D12_LaunchCubinShader:
// no CUDA context, no second queue, no fence. The kernel reads and writes the layer's own
// descriptors (the tables XeFG bound for that Dispatch), and its output is byte-identical to the
// Intel program's (tests/xess_cuda).
//
// Recognition is exact: a pipeline state counts only when the provider image created it from a
// program whose SHA-256 is in the layer table: directly, through the wrapper of its device, or
// (psorefused.1) through a module that hooks pipeline creation in between, the provider's image then
// being a frame of a bounded stack walk above that module. A Dispatch is replaced only when its recording
// state is complete on the recording thread and every handle resolves; anything else keeps the
// Dispatch, which runs the DXIL port as before.
//
// Only the provider's own command lists are hooked: the lists its image creates (the device's
// CreateCommandList/CreateCommandList1) get their first Reset there and the hooks go into the table
// each list then keeps. Agility SDK runtimes give every list its own table on that Reset; the
// runtime's shared tables, copied into every game list's, are not written.
#include <Windows.h>
#include <d3d12.h>
#include <cstdint>
#include <span>
#include <string>
#include <vector>
#include "../ProviderDescriptors.h"

namespace xefg_cuda
{
using LogFunction = void (*)(const char* stage, const std::string& fields) noexcept;
void SetLog(LogFunction log) noexcept;

enum class State : uint32_t { NotAttempted = 0, Active = 1, Unavailable = 2, Disabled = 3 };

// Before the provider creates its pipeline states and command lists (its first context), under the
// caller's lock.
// providerModule: the libxess_fg image whose CreateComputePipelineState calls are recognized.
// fatbin: the kernels (embedded RCDATA, verified by the caller). Idempotent on the same device;
// a later different device is refused (its contexts keep the DXIL port). A device another module
// wraps (ReShade, Streamline, Special K) is resolved to the runtime's device under it; the route then
// works on that device's own lists and tables, which the wrapper forwards the provider's calls to, and
// never writes the wrapper's. A wrapper it cannot see through is refused ("wrapped_device").
bool Install(ID3D12Device* device, HMODULE providerModule, std::span<const unsigned char> fatbin,
    std::string& reason) noexcept;

// Installs only the lightweight DX12 compute PSO blob cache hooks (CreateRootSignature + CreateComputePipelineState)
// with disk persistence for non-CUDA GPUs (AMD, Intel, or NVIDIA with Tensor Cores disabled).
bool InstallBlobCacheOnly(ID3D12Device* device, HMODULE providerModule) noexcept;

// W1d-B: conditionally installs provider descriptor/placed-resource hooks (slots 18, 19, 23, 24, 29).
bool InstallProviderDescriptorHooks(ID3D12Device* device) noexcept;

// The configuration turned the route off (OptiScaler.ini [XeFG] XeFGTensorCores = off).
void Disable(const char* reason) noexcept;

// Dispatch gate: the hooks stay installed and keep recognizing the provider's lists and pipeline states, but every
// Dispatch passes through while disabled, so a context can switch between the CUDA and DXIL paths without restarting.
void SetEnabled(bool enabled) noexcept;
bool Enabled() noexcept;
bool Installed() noexcept;
// v17r113 (X0-CUDA): in-game A/B route override & per-pass GPU timestamp hooks (default OFF).
using AbPassBeginFn = void (*)(void* user, ID3D12GraphicsCommandList* list, const char* passName) noexcept;
using AbPassEndFn = void (*)(void* user, ID3D12GraphicsCommandList* list) noexcept;
void SetAbPairState(bool active, bool launchCuda,
    void* passUser = nullptr, AbPassBeginFn beginPass = nullptr, AbPassEndFn endPass = nullptr) noexcept;

// The command list the provider's Execute records into (the caller's list): adopt its current table if the route
// has not hooked it yet. No-op for a table that is already hooked.
void Adopt(ID3D12GraphicsCommandList* list) noexcept;
// Scopes one XeFG::Execute call on the calling thread so HookSetPipelineState swaps padded splat PSOs only during active evals.
// context: XeFG's, whose weights the U-Net's chain keeps repacked (nullptr: no chain in this Execute)
void BeginEval(ID3D12GraphicsCommandList* list, bool padSplat, const void* context = nullptr) noexcept;
void EndEval() noexcept;
// For what is put over this route's hooks after BeginEval: from here on it times the passes of this Execute, if any are timed, and not this route.
void HandOverPassTiming(void*& user, AbPassBeginFn& beginPass, AbPassEndFn& endPass) noexcept;
// The U-Net as one chain of kernels in buffers of its own (CudaChain.h), OptiScaler.ini CudaChain: "off", "starting",
// "checking", "on (sm_120)" or "off: " and the reason
std::string ChainStatus();
// The layers' own kernels for a while, with the chain kept ready (the menu's measurement)
void SetChainMeasureSuspended(bool off) noexcept;

// P2 (7b98268): process-wide counter for this mod's own XeFG Init / BuildPipelines windows.
// PSO recognition runs only while the counter is > 0 so a second libxess_fg.dll or external caller
// creating pipelines outside our Init never pollutes our layer table or overrides.
// Header-only so every translation unit that wraps XeFG's Init (XeFG.cpp, also built into the extract tools
// without cuda_route.cpp) shares the one counter of the image it is linked into.
inline std::atomic<uint32_t> gXeFgInitDepth{0};
inline void BeginXeFgInit() noexcept
{
    uint32_t cur = gXeFgInitDepth.load(std::memory_order_acquire);
    while (cur != 0xFFFFFFFFu && !gXeFgInitDepth.compare_exchange_weak(
        cur, cur + 1u, std::memory_order_acq_rel, std::memory_order_acquire))
    {}
}
inline void EndXeFgInit() noexcept
{
    uint32_t cur = gXeFgInitDepth.load(std::memory_order_acquire);
    while (cur > 0u && !gXeFgInitDepth.compare_exchange_weak(
        cur, cur - 1u, std::memory_order_acq_rel, std::memory_order_acquire))
    {}
}
inline bool IsXeFgInitActive() noexcept
{
    return gXeFgInitDepth.load(std::memory_order_acquire) > 0u;
}
void NotifySecondXeFgModule() noexcept;
bool SecondXeFgModuleDetected() noexcept;
struct ScopedXeFgInit
{
    bool active = false;
    explicit ScopedXeFgInit(bool enable = true) noexcept : active(enable)
    {
        if (active)
        {
            BeginXeFgInit();
            if (!xefg_provider_desc::IsInProviderCall()) xefg_provider_desc::BeginProviderInit();
            xefg_provider_desc::EnterProviderCall();
        }
    }
    ~ScopedXeFgInit() noexcept
    {
        if (active)
        {
            xefg_provider_desc::LeaveProviderCall();
            EndXeFgInit();
        }
    }
    ScopedXeFgInit(const ScopedXeFgInit&) = delete;
    ScopedXeFgInit& operator=(const ScopedXeFgInit&) = delete;
};

// psorefused.1 (tests): false restores the caller rule pipeline states had before (the provider is the caller, or the
// first frame after the wrapper's), which lists always keep. On by default.
void SetStackRecognition(bool enabled) noexcept;

// No provider context remains: release the recognized pipeline states, give the provider's own list
// tables their originals back and release those lists. The device hooks (and a shared table of a
// system runtime) stay installed and pass every call through until new layers appear.
void ForgetLayers() noexcept;
// Invalidate thread-local descriptor/replay caches on context teardown or recreation.
void InvalidateCache() noexcept;
// Notify CUDA pipeline table & DX12 PSO blob cache when a XeFG context is retired (MFG-Unlocker V1.7.2 #174).
void ContextRetired() noexcept;
// Keeps the pipelines that are new for the next start. soon: by another thread (WriteSoon.h), as the game goes on
void FlushBlobCache(bool soon = false) noexcept;
// Clears an armed cross-session CUDA crash-latch on clean process exit (v17r64).
void NotifyCleanExit() noexcept;
struct PipelineCacheCounters
{
    uint64_t hits{};
    uint64_t misses{};
};
PipelineCacheCounters PipelineCacheStats() noexcept;

struct PsoHookStats
{
    uint64_t calls{};
    uint64_t providerStrict{};
    uint64_t providerLayered{};
    uint64_t other{};
    std::vector<std::string> otherCallers;
    uint64_t originProviderHits{};
    int32_t maxOriginFrames{-1};
    uint64_t streamCalls{};
    uint64_t streamCompute{};
    uint64_t streamProvider{};
    uint64_t streamRefused{};
    uint64_t outsideInit{};
};
void ResetPsoHookStats() noexcept;
// A method of the device as it is without this dll's hooks
const void* DeviceMethodBefore(ID3D12Device* device, int slot) noexcept;
PsoHookStats GetPsoHookStats() noexcept;

// v17r106: ID3D12Device1::SetResidencyPriority telemetry and XEFG_RESIDENCY_PRIORITY control (keep|normal|skip).
struct ResidencyPriorityStats
{
    uint8_t mode = 0; // xefg_cuda_policy::ResidencyPriorityMode
    uint64_t calls = 0;
    uint64_t objects = 0;
    uint64_t high = 0;
    uint32_t maxRequested = 0;
};
void ResetResidencyPriorityStats() noexcept;
ResidencyPriorityStats GetResidencyPriorityStats() noexcept;
std::string WrappedOwner();

struct Status
{
    State state{};
    int major{}, minor{};
    uint32_t layers{};        // recognized pipeline states
    uint64_t launches{}, fallbacks{};
    uint64_t binds{};         // binds of a recognized layer pipeline state

    std::string reason;
};
Status Snapshot() noexcept;
// The architecture gate (tests): compute capability major.minor of the adapter and its CUDA device name.
bool SupportedArchitecture(int major, int minor, const std::string& name) noexcept;
// Lock-free: the route is active and a layer has run on tensor cores (OptiScaler's "XeFG model" line).
bool Launched() noexcept;

// The Vulkan route (src/vulkan/xvk_tensor.cpp, MFG-Unlocker 1.7.1). It runs the same layer table (cuda_layers.h) and the
// same kernels, launched through VK_NVX_binary_import in the layer's own command buffer instead of
// NvAPI_D3D12_LaunchCubinShader. MFG-Unlocker's cuda_route.cpp shares these between its two routes; here the D3D12
// route's Snapshot() and Launched() above stay as they were and the Vulkan route has a status of its own.
// The log line of the route, the same sink SetLog gave the D3D12 route
void Report(const char* stage, const std::string& fields) noexcept;
// Compute capability and CUDA device name of the adapter with this LUID, through nvcuda.dll without a context
bool AdapterCapability(const LUID& luid, int& major, int& minor, std::string& name) noexcept;
// Diagnosis: bit n - 1 lets layer n launch, the default is every layer. Read by the Vulkan route only
void SetLayerMask(uint32_t mask) noexcept;
bool LayerEnabled(uint8_t layerId) noexcept;
// The Vulkan route's own status: what it installed, and how many layers it launched or left to the SPIR-V program
void ReportVulkan(State state, int major, int minor, uint32_t layers, const char* reason) noexcept;
void CountVulkan(uint64_t launches, uint64_t fallbacks) noexcept;
Status VulkanSnapshot() noexcept;
// Lock-free: the Vulkan route is installed and hasn't turned itself off, and the same once a layer has run on tensor cores
bool VulkanActive() noexcept;
bool VulkanLaunched() noexcept;

// VK_KHR_cooperative_matrix route on Vulkan (src/vulkan/xvk_coopmat.cpp): hardware WMMA (AMD RDNA3/RDNA4) and XMX
// (Intel Arc) acceleration for the same 17 int8 layers of cuda_layers.h.
void SetCoopMatrixLayerMask(uint32_t mask) noexcept;
bool CoopMatrixLayerEnabled(uint8_t layerId) noexcept;
void ReportCoopMatrix(State state, uint32_t tileM, uint32_t tileN, uint32_t tileK, uint32_t layers, const char* reason) noexcept;
void CountCoopMatrix(uint64_t launches, uint64_t fallbacks) noexcept;
Status CoopMatrixSnapshot() noexcept;
bool CoopMatrixActive() noexcept;
bool CoopMatrixLaunched() noexcept;

// Layer table and kernel names (tests). ownSha256 (unet.1): RTXMFG's own DXIL for the same layer, which ShaderPort
// swaps in for Intel's program; the provider then creates the pipeline from those bytes (nullptr when there is none).
struct LayerInfo { const char* program; const char* sha256; const char* kernel; const char* ownSha256 = nullptr; };
ID3D12DescriptorHeap* NativeHeap(ID3D12DescriptorHeap* heap) noexcept;
std::span<const LayerInfo> Layers() noexcept;

// W1b: Delta-FG HLSL rewritten warp shader (DXIL 4d0dee8a) on D3D12 / vkd3d-proton.
struct DeltaWarpD3d12Status
{
    bool evaluated = false;
    bool active = false;
    std::string reason;
};
void SetDeltaWarpD3d12Config(bool iniEnabled, bool isXmxPort, const wchar_t* programsDir, bool iniAllEnabled = false) noexcept;
void SetDeltaWarpD3d12XmxPort(bool isXmxPort) noexcept;
void NoteDeltaWarpD3d12Execute() noexcept;
// Crash latch of the W16 warps (RewrittenWarpAll), shared by native D3D12 and the WMMA bridge.
bool DeltaWarpAllRequested() noexcept;
// WarpConstantWeights with XEFG_WARP_CONSTANT_WEIGHTS over it (WarpTimes.h)
bool WarpConstantWeightsRequested() noexcept;
bool BeginDeltaWarpAllLatch(ID3D12Device* device) noexcept; // true: it crashed the last time, leave them off
bool ArmDeltaWarpAllLatch() noexcept;                       // before a pipeline is built; true when this call armed it
void EndDeltaWarpAllLatchBuild(bool armedHere, bool built) noexcept;
void NoteDeltaWarpAllCleanShutdown(bool deviceLost) noexcept;
DeltaWarpD3d12Status GetDeltaWarpD3d12Status() noexcept;
}
