#pragma once
// AMD model routes: scoped D3D12 dot4 on RDNA 2 and Vulkan cooperative matrices on RDNA 3/4.
#include <d3d12.h>
#if defined(_WIN32) || defined(XEFG_LINUX_SYNTAX_CHECK)
#include "../../XeFG.h"
#endif
#include <cstdint>
#include <filesystem>
#include <string>

namespace xefg_wmma
{
enum class State : uint8_t { NotAttempted, Disabled, Unavailable, Active };
enum class Arch : uint8_t { Unknown, Rdna2, Rdna3, Rdna4, Nvidia }; // Nvidia: v17r81 SM 6.10 LinAlg 16x32x8

struct Status
{
    State state{State::NotAttempted};
    Arch arch{Arch::Unknown};
    uint32_t vendorId{};
    uint32_t deviceId{};
    uint32_t dxgiVendorId{};
    uint32_t dxgiDeviceId{};
    bool dxgiSpoofed{false};
    bool isRdna3Igpu{false};
    bool preferD3D12Dot4{false};
    bool rdna2Dot4OptIn{false};
    bool nativeWmmaActive{false};
    bool nvidiaLinAlgDeferred{false};
    uint8_t nativeWmmaBackend{0}; // VulkanPolicy::D3D12NativeWmmaBackend
    uint8_t amdExtLayout{0};      // xefg_wmma::AmdExtWmmaLayout
    bool nativeDegraded{false};
    uint64_t nativePsoFailures{0};
    bool unetChainReady{false};
    bool unetChainActive{false};
    bool unetChainVerified{false};
    bool unetChainOptInAvailable{false};
    uint8_t unetChainState{0}; // xefg_unet_chain::ChainInstallState
    uint32_t unetChainKernelsDone{0};
    uint32_t unetChainKernelsTotal{0};
    uint32_t waveMmaTier{};
    uint32_t layers{};
    uint32_t overrideLayers{};
    uint64_t launches{};
    uint64_t fallbacks{};
    uint64_t binds{};
    std::string gpuName;
    std::string probeSource;
    std::string reason;
};

using LogFunction = void (*)(const char* stage, const std::string& fields);
void SetLog(LogFunction log) noexcept;

bool Install(ID3D12Device* device, HMODULE providerModule, const std::filesystem::path& wmmaDir, std::string& reason, int32_t nativeWmmaUiMode = -1, bool deferNvidiaLinAlg = false) noexcept;
// Completes deferred NVIDIA SM 6.10 LinAlg K32 shader load, mandatory selftest, and 17-PSO precreate.
// Idempotent and thread-safe; sets *ranNowOut = true only on the single call that runs the deferred init.
bool EnsureNvidiaLinAlgReady(ID3D12Device* device, bool* ranNowOut = nullptr) noexcept;
bool IsNvidiaLinAlgDeferred() noexcept;
void Disable(const char* reason) noexcept;
void SetEnabled(bool enabled) noexcept;
bool Enabled() noexcept;
bool ValidateContextBeforeInit(uint32_t outputW, uint32_t outputH) noexcept;
void SetActiveResolution(uint32_t width, uint32_t height) noexcept;

// v17r56b: in-game A/B hot-swap & pass-timing hooks (latched strictly at frame 1 of each real-frame pair).
using AbPassBeginFn = void (*)(void* user, ID3D12GraphicsCommandList* list, const char* passName) noexcept;
using AbPassEndFn = void (*)(void* user, ID3D12GraphicsCommandList* list) noexcept;
// routeMode: 0=Stock, 1=Dot4, 2=Native, 4=Hybrid.
void SetAbPairState(bool active, uint8_t routeMode, bool chainEnabled,
                    void* passUser = nullptr, AbPassBeginFn beginPass = nullptr, AbPassEndFn endPass = nullptr,
                    uint32_t hybridW32Mask = 0u, uint32_t hybridW64Mask = 0u) noexcept;
bool CheckAbSetReadiness(uint8_t routeMode, bool chainEnabled, bool& unavailableOut, bool requireFlowScale = false) noexcept;
bool Supported() noexcept;
bool IsRdna4() noexcept;
bool IsRdna2() noexcept;
bool HasAmdMatrixCores() noexcept; // RDNA 3 and 4
bool MatrixNetworksRun() noexcept; // and the networks do run by them on Direct3D 12. They don't on RDNA 3's integrated graphics, nor where the driver has no way to them
bool IsRdna3() noexcept;
bool IsRdna3Igpu() noexcept;
bool PrefersD3D12Dot4() noexcept;
bool NativeWmmaActive() noexcept;
uint8_t NativeWmmaBackend() noexcept;
bool NativeWmmaDegraded() noexcept;
uint64_t NativeWmmaPsoFailures() noexcept;
bool UsesD3D12Dot4Override() noexcept;
bool Dot4SplitActive() noexcept;
bool Dot4Wave64Active() noexcept;
bool Rdna2DefaultStockActive() noexcept;
bool Rdna2HybridActive() noexcept;
uint64_t MaskedStockDispatches() noexcept;
bool UNetChainReady() noexcept;
bool UNetChainActive() noexcept;
bool UNetChainFailed() noexcept;
bool Rdna3PerLayerForceEnv() noexcept;
bool UNetChainVerified() noexcept;
uint8_t UNetChainState() noexcept;
uint32_t UNetChainKernelsDone() noexcept;
uint32_t UNetChainKernelsTotal() noexcept;
// That chain on ACO's machine code instead of XeFG's shaders (Aco/AcoUNetRuntime.h), OptiScaler.ini AcoUNet. Off by default. byHand: the player just turned it
// on, so it's tried again even where it failed before
void SetAcoUNet(bool on, bool byHand = false) noexcept;
void SetAcoUNetMeasureSuspended(bool suspended) noexcept;
void NoteAcoUNetCleanShutdown(bool deviceLost) noexcept;
std::string AcoUNetStatus(); // for the menu. Begins with "on" while its frames are shown
// The same option in a Vulkan game (src/vulkan/AcoVulkan.h). Wanted: when the game makes its device, for then is when the driver has to give what it needs
bool AcoVulkanWanted() noexcept;
bool AcoVulkanTest() noexcept; // XEFG_ACO_VULKAN_TEST: stand-ins for the kernels, only on a device that is the CPU
void BeginAcoVulkan(const LUID& adapter, uint32_t deviceId, const char* whyNot) noexcept; // the game's device is there. whyNot: a string that stays, or null
bool AcoVulkanHere() noexcept; // and its card is one that the menu has it for
bool ArmAcoVulkan() noexcept;  // false: a game crashed on it before
void DisarmAcoVulkan() noexcept;
// And that network's last step together with the composition, as one of those kernels (Aco/AcoCompose.h), OptiScaler.ini AcoCompose. Off by default
void SetAcoCompose(bool on, bool byHand = false) noexcept;
void SetAcoComposeMeasureSuspended(bool suspended) noexcept;
std::string AcoComposeStatus();
// P3 (upstream FakeMichau): release padded splat PSO pairs owned by `device` (or all when nullptr).
void ReleasePaddedSplats(ID3D12Device* device) noexcept;

#if defined(_WIN32) || defined(XEFG_LINUX_SYNTAX_CHECK)
struct RsOverrideStats
{
    uint64_t applied{0};
    uint64_t skippedRouteOff{0};
};
void ResetRsOverrideStats() noexcept;
RsOverrideStats GetRsOverrideStats() noexcept;
uint64_t GetDot4TaggedLayerCount() noexcept;
using CreateRootSigFn = HRESULT(STDMETHODCALLTYPE*)(ID3D12Device*, UINT, const void*, SIZE_T, REFIID, void**);
bool TryCreateOverrideRootSignature(ID3D12Device* device, UINT nodeMask, const void* blob, SIZE_T blobBytes, REFIID iid, void** out, CreateRootSigFn origCreate, const void** usedBlob = nullptr, SIZE_T* usedBytes = nullptr) noexcept;
using CreateComputePsoFn = HRESULT(STDMETHODCALLTYPE*)(ID3D12Device*, const D3D12_COMPUTE_PIPELINE_STATE_DESC*, REFIID, void**);
void OnCreateComputePipelineState(ID3D12Device* device, const D3D12_COMPUTE_PIPELINE_STATE_DESC* desc, REFIID iid, void* stockPso, CreateComputePsoFn origCreate) noexcept;
void OnCreateProviderComputePsoForDump(const D3D12_COMPUTE_PIPELINE_STATE_DESC* desc, REFIID iid, void* stockPso) noexcept;
// v17r113 (X0-CUDA): lock-free lookup of the static pass name interned on a provider compute PSO.
const char* LookupPassName(ID3D12PipelineState* pso) noexcept;
void TagPassName(ID3D12PipelineState* pso, uint64_t fnv, uint32_t byteSize, const char* preferredName) noexcept;
void OnCreateFallbackFlowPipelineState(ID3D12Device* device, const D3D12_COMPUTE_PIPELINE_STATE_DESC* desc, REFIID iid, void* stockPso, CreateComputePsoFn origCreate) noexcept;
void ResetFallbackFlowShaderSetLog() noexcept;
void InitPaddedSplatPrograms(const std::filesystem::path& programsRoot) noexcept;
bool PaddedSplatReady() noexcept;
bool PaddedSplatReadyFor(int32_t model) noexcept;
ID3D12PipelineState* PaddedSplatReplacementFor(ID3D12PipelineState* pso) noexcept;
bool FallbackFlowUpReady() noexcept;
bool FallbackFlowUpFailed() noexcept;
bool ShareFlowsOff() noexcept;
void BeginDot4(xefgd_handle_t context, ID3D12GraphicsCommandList* list, const xefgd_exec_params_t& params,
               float flowTime = 0.0f, uint32_t frameIndex = 0u, uint32_t frameCount = 0u,
               bool padSplat = false, bool opticalD3d12 = false,
               uint32_t realPair = 0u, bool pairReset = false,
               bool runCleanerUi = false, bool runCleanerUiProbe = false,
               bool cleanerUiLayer = true, bool networkPort = false, uint32_t dotWaveSize = 32u,
               uint8_t portBackend = 1u, uint8_t linAlgShape = 0u, bool linAlgRtx50 = false) noexcept;
void EndDot4(xefgd_result_t result, bool& usedDot4, const char*& skipReason) noexcept;
void BeginFallbackFlowScale(xefgd_handle_t context, ID3D12GraphicsCommandList* list, float flowTime,
                            uint32_t frameIndex = 0u, uint32_t frameCount = 0u,
                            bool shareFlows = false, uint64_t shareGeneration = 0ull,
                            bool perBatch = false, bool padSplat = false,
                            bool dp4aDotPort = false, uint32_t dp4aDotWaveSize = 32u,
                            uint8_t dp4aPortBackend = 1u, uint8_t dp4aLinAlgShape = 0u,
                            bool dp4aLinAlgRtx50 = false, bool opticalD3d12 = false,
                            uint32_t realPair = 0u, bool pairReset = false,
                            bool runCleanerUi = false, bool runCleanerUiProbe = false,
                            bool cleanerUiLayer = true, const char* route = "d3d12_fallback") noexcept;
void EndFallbackFlowScale(xefgd_result_t result) noexcept;
// Only the passes of OpticalD3d12.cpp, over the CUDA route's hooks. After xefg_cuda::BeginEval; EndFallbackFlowScale before EndEval.
void BeginOverCuda(xefgd_handle_t context, ID3D12GraphicsCommandList* list, uint32_t frameIndex, uint32_t frameCount,
                   uint32_t realPair, bool pairReset, bool runCleanerUi, bool runCleanerUiProbe, bool cleanerUiLayer) noexcept;
xefgd_result_t ExecuteDot4(xefgd_handle_t context, ID3D12GraphicsCommandList* list, const xefgd_exec_params_t& params,
                           float interpolationTime, bool& usedDot4, const char*& skipReason, float flowTime = 0.0f,
                           uint32_t frameIndex = 0u, uint32_t frameCount = 0u);
xefgd_result_t ExecuteFallbackFlowScale(xefgd_handle_t context, ID3D12GraphicsCommandList* list, const xefgd_exec_params_t& params,
                                        float interpolationTime, float flowTime,
                                        uint32_t frameIndex = 0u, uint32_t frameCount = 0u,
                                        bool shareFlows = false, uint64_t shareGeneration = 0ull);
void InvalidateShareFlows(xefgd_handle_t context = nullptr) noexcept;
using RetireResourceFn = void (*)(ID3D12Resource* res) noexcept;
void SetRetireResourceCallback(RetireResourceFn fn) noexcept;
void OnContextDestroyed(xefgd_handle_t context) noexcept;
#endif
Status Snapshot() noexcept;
} // namespace xefg_wmma
