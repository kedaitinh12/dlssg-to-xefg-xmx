#pragma once
// VK_KHR_cooperative_matrix (SPV_KHR_cooperative_matrix) acceleration route for the 17 INT8 conv layers of the ported
// XeFG model on Vulkan (AMD RDNA3/RDNA4 WMMA and Intel Arc/Battlemage XMX).
//
// Like TensorRoute (xvk_tensor.h) on NVIDIA RTX GPUs, CoopMatrixRoute replaces recognized INT8 conv layer dispatches
// in-place inside the game's own VkCommandBuffer, reading and writing the exact descriptors XeFG bound for that layer
// (t0, [t4,] u0, t1, t2, t3, root constants b0) with zero queue switches and zero layout copies. Any layer without a
// compiled cooperative-matrix SPIR-V module or with an unsupported shape/binding stays on its SPV_KHR_integer_dot_product
// pipeline in the same frame.
#include "xvk.h"
#include "../MfgPort/Cuda/xefg_cuda_params.h"
#include "../MfgPort/KernelTrialPolicy.h"
#include <array>
#include <atomic>
#include <filesystem>
#include <mutex>
#include <set>
#include <span>
#include <string>
#include <vector>

namespace xvk
{
class Device;
class PipelineState;
struct Descriptor;

class CoopMatrixRoute
{
public:
    CoopMatrixRoute() = default;
    ~CoopMatrixRoute();
    CoopMatrixRoute(const CoopMatrixRoute&) = delete;
    CoopMatrixRoute& operator=(const CoopMatrixRoute&) = delete;

    static bool SelectTile(const VkCooperativeMatrixPropertiesKHR* properties, uint32_t count,
                           uint32_t& m, uint32_t& n, uint32_t& k, bool prefer16x16x32 = false) noexcept;

    bool Install(Device& owner, const DeviceDesc& desc, const std::filesystem::path& usualDir,
                 const CoopMatrixOptions& options, std::string& reason) noexcept;

    // Pre-compiles a cooperative-matrix VkPipeline ahead of first Dispatch (called during background XeFG::Init).
    void PrecompileLayer(Device& device, uint8_t layerIdx, PipelineState& basePso) noexcept;
    // Persists the VkPipelineCache to disk if new pipelines were compiled.
    void SavePipelineCache(bool soon = false) noexcept; // soon: by another thread, WriteSoon.h

    bool TryLaunch(Device& device, VkCommandBuffer buffer, uint8_t layer, PipelineState& basePso,
                   const std::array<const Descriptor*, 64>& tables,
                   const std::array<std::array<uint32_t, 64>, 16>& constants,
                   const std::array<uint32_t, 16>& constantMasks,
                   UINT x, UINT y, UINT z) noexcept;

    void Enable(bool on) noexcept { enabled_.store(on, std::memory_order_relaxed); }
    bool active() const noexcept { return active_.load(std::memory_order_acquire) && enabled_.load(std::memory_order_relaxed); }
    uint32_t tileM() const noexcept { return tileM_; }
    uint32_t tileN() const noexcept { return tileN_; }
    uint32_t tileK() const noexcept { return tileK_; }
    uint32_t installedLayers() const noexcept { return installedLayers_; }
    bool hasStride5() const noexcept { return hasStride5_; }
    void ResetBatchStrideCounters() noexcept
    {
        batchStride4_.store(0u, std::memory_order_relaxed);
        batchStride5_.store(0u, std::memory_order_relaxed);
        batchFallbacks_.store(0u, std::memory_order_relaxed);
    }
    // Per-layer timestamps for the batch being recorded (see xvk.h); nullptr turns them off. Recording thread only.
    void SetLayerTimestamps(CoopMatrixLayerTimestamps* timestamps) noexcept;
    // Rdna3RegMode::Measured, on the thread that records
    bool WantsTimes() const noexcept;
    void TookTimes(const CoopMatrixLayerTimestamps& timestamps, const double (&seconds)[17]) noexcept;
    // Polls completed byte-for-byte parity readbacks (call after GPU fence signals).
    // Parity readbacks are tied to the ring slot whose batch recorded them: only that slot's completed fence makes
    // the staging copy readable (the bridge keeps several batches in flight).
    void SetParitySlot(uint32_t slot) noexcept { paritySlot_.store(slot, std::memory_order_relaxed); }
    void PollParityResults(uint32_t completedSlot) noexcept;
    void ConsumeBatchStrideCounters(uint32_t& outStride4, uint32_t& outStride5, uint32_t& outFallbacks) noexcept
    {
        outStride4 = batchStride4_.exchange(0u, std::memory_order_relaxed);
        outStride5 = batchStride5_.exchange(0u, std::memory_order_relaxed);
        outFallbacks = batchFallbacks_.exchange(0u, std::memory_order_relaxed);
    }

private:
    enum class GpuArch : uint8_t { Generic, Rdna3, Rdna4, IntelDg2, IntelXeLpgPlus, IntelXe2, IntelXe3 };
    uint32_t SelectWorkgroupSize(size_t layerIdx) const noexcept;
    void LogPipelineStats(size_t layerIdx, uint32_t localSizeX, VkPipeline pipeline, uint32_t strideVal, const char* flowModeTag = nullptr, uint32_t tileHVal = 0u, uint32_t swizzleVal = 8u) const noexcept;
    bool EnsureLayerPipeline(Device& device, uint8_t layerIdx, PipelineState& basePso, bool useStride5 = false, uint8_t flowAbMode = 0, bool useUpSkipCache = false, uint8_t flowThIdx = 0, bool other = false) noexcept;
    bool EnsureParityBasePipeline(Device& device, uint8_t layerIdx, PipelineState& basePso) noexcept;
    bool EnsureParityBuffer(size_t layerIdx, VkFormat fmt, uint32_t w, uint32_t h, uint32_t slices) noexcept;
    void ReleaseParityBuffer(size_t layerIdx) noexcept;

    VkDevice device_ = VK_NULL_HANDLE;
    VkPhysicalDevice physicalDevice_ = VK_NULL_HANDLE;
    PFN_vkGetPhysicalDeviceMemoryProperties getPhysMemProps_{};
    PFN_vkCreateBuffer createBuffer_{};
    PFN_vkDestroyBuffer destroyBuffer_{};
    PFN_vkGetBufferMemoryRequirements getBufMemReq_{};
    PFN_vkAllocateMemory allocateMemory_{};
    PFN_vkFreeMemory freeMemory_{};
    PFN_vkBindBufferMemory bindBufMem_{};
    PFN_vkMapMemory mapMemory_{};
    PFN_vkUnmapMemory unmapMemory_{};
    PFN_vkCmdCopyImageToBuffer copyImageToBuffer_{};
    PFN_vkCreateShaderModule createShaderModule_{};
    PFN_vkDestroyShaderModule destroyShaderModule_{};
    PFN_vkCreateComputePipelines createComputePipelines_{};
    PFN_vkDestroyPipeline destroyPipeline_{};
    PFN_vkCreatePipelineCache createPipelineCache_{};
    PFN_vkDestroyPipelineCache destroyPipelineCache_{};
    PFN_vkGetPipelineCacheData getPipelineCacheData_{};
    VkPipelineCache pipelineCache_ = VK_NULL_HANDLE;
    std::filesystem::path cachePath_;
    std::atomic<bool> cacheDirty_{false};
    PFN_vkCmdBindPipeline bindPipeline_{};
    PFN_vkCmdPushDescriptorSetKHR pushDescriptorSet_{};
    PFN_vkCmdPushConstants pushConstants_{};
    PFN_vkCmdDispatch dispatch_{};
    PFN_vkCmdWriteTimestamp writeTimestamp_{};
    CoopMatrixLayerTimestamps* layerTimestamps_ = nullptr;
    PFN_vkCmdPipelineBarrier2 barrier_{};
    PFN_vkGetPipelineExecutablePropertiesKHR getPipelineExecProps_{};
    PFN_vkGetPipelineExecutableStatisticsKHR getPipelineExecStats_{};
    bool pipelineExecStats_{false};

    CoopMatrixOptions options_{};
    uint32_t tileM_{}, tileN_{}, tileK_{};
    uint32_t subgroupSize_{};
    bool requireSubgroupSize_{};
    bool requireFullSubgroups_{};
    GpuArch gpuArch_{GpuArch::Generic};
    bool rdna3LegacyLlpc_ = false;
    uint32_t installedLayers_{};
    std::array<std::vector<uint32_t>, 17> spirvModules_{};
    std::array<VkPipeline, 17> pipelines_{};
    std::array<std::atomic<bool>, 17> pipelineReady_{};
    std::array<std::atomic<bool>, 17> pipelineFailed_{};
    bool hasStride5_{false};
    std::array<std::vector<uint32_t>, 17> spirvModulesStride5_{};
    std::array<VkPipeline, 17> pipelinesStride5_{};
    std::array<std::atomic<bool>, 17> pipelineReadyStride5_{};
    std::array<std::atomic<bool>, 17> pipelineFailedStride5_{};
    static constexpr size_t kFlowAbVariantCount = 3; // 0=SingleWin(flow_sw), 1=SingleWsm(flow_swgt), 2=SingleBoth(flow_ss)
    std::array<bool, kFlowAbVariantCount> hasFlowAb_{};
    std::array<std::array<std::vector<uint32_t>, 17>, kFlowAbVariantCount> spirvModulesFlowAb_{};
    std::array<std::array<VkPipeline, 17>, kFlowAbVariantCount> pipelinesFlowAb_{};
    std::array<std::array<std::atomic<bool>, 17>, kFlowAbVariantCount> pipelineReadyFlowAb_{};
    std::array<std::array<std::atomic<bool>, 17>, kFlowAbVariantCount> pipelineFailedFlowAb_{};
    bool isRdna3Discrete_{false};
    std::atomic<uint8_t> lastReportedFlowMode_{ 0xFFu };
    bool hasUpSkipCache_{false};
    std::array<std::vector<uint32_t>, 17> spirvModulesUpSkipCache_{};
    std::array<VkPipeline, 17> pipelinesUpSkipCache_{};
    std::array<std::atomic<bool>, 17> pipelineReadyUpSkipCache_{};
    std::array<std::atomic<bool>, 17> pipelineFailedUpSkipCache_{};
    std::atomic<uint8_t> lastReportedUpSkipCache_{ 0xFFu };
    static constexpr size_t kFlowThVariantCount = 2; // 0=flow_th4 (tile_h=4), 1=flow_th16 (tile_h=16)
    std::array<bool, kFlowThVariantCount> hasFlowTh_{};
    std::array<std::array<std::vector<uint32_t>, 17>, kFlowThVariantCount> spirvModulesFlowTh_{};
    std::array<std::array<VkPipeline, 17>, kFlowThVariantCount> pipelinesFlowTh_{};
    std::array<std::array<std::atomic<bool>, 17>, kFlowThVariantCount> pipelineReadyFlowTh_{};
    std::array<std::array<std::atomic<bool>, 17>, kFlowThVariantCount> pipelineFailedFlowTh_{};
    // Base un-tuned reference pipelines (tile_h=8, WG_SWIZZLE=8) used for parity check and auto-fallback on mismatch
    std::array<VkPipeline, 17> pipelinesParityBase_{};
    std::array<std::atomic<bool>, 17> pipelineReadyParityBase_{};
    std::array<std::atomic<bool>, 17> pipelineFailedParityBase_{};
    std::array<std::atomic<bool>, 17> tuneDisabled_{};
    // Rdna3RegMode::Measured: every layer once more, with its sums in shared memory and not in registers. On RDNA 4 (lean_) some layers once more, with less
    // of a group's memory (VulkanPolicy::LeanKernelOf). First both write the same picture three times and
    // their bytes are compared, one layer after the other because of the memory for it. Then they take turns
    struct OtherLayer
    {
        uint8_t flowAb = 0u;  // the variant of the layer that this is another one of
        bool upCache = false;
        bool proven = false, off = false, said = false;
        bool runs = false;    // in the batch that is being recorded
        xefg_dp4a_perf::KernelTrial trial;
    };
    bool measured_{false}, lean_{false};
    uint8_t comparing_{0}; // which layer, 1-based
    std::array<OtherLayer, 17> others_{};
    std::array<std::vector<uint32_t>, 17> spirvModulesOther_{};
    std::array<VkPipeline, 17> pipelinesOther_{};
    std::array<std::atomic<bool>, 17> pipelineReadyOther_{};
    std::array<std::atomic<bool>, 17> pipelineFailedOther_{};
    static constexpr uint32_t kParityCheckFrames = 3u;
    struct ParityState
    {
        uint32_t passed = 0;
        bool done = false;
        bool pending = false;
        uint32_t slot = UINT32_MAX;
        uint32_t testedTileH = 8u;
        uint32_t testedSwizzle = 8u;
        VkDeviceSize halfBytes = 0;
        VkBuffer stagingBuf = VK_NULL_HANDLE;
        VkDeviceMemory stagingMem = VK_NULL_HANDLE;
        void* mapped = nullptr;
    };
    std::array<ParityState, 17> parity_{};
    std::mutex parityMutex_;
    std::atomic<uint32_t> paritySlot_{UINT32_MAX};
    bool rdna2OptInActive_{false};
    std::atomic<bool> rdna2MismatchLogged_{false};
    std::array<std::atomic<bool>, 17> seen_{};
    std::atomic<bool> active_{};
    std::atomic<bool> enabled_{true};
    std::atomic<uint64_t> launches_{}, fallbacks_{};
    std::atomic<uint32_t> batchStride4_{0};
    std::atomic<uint32_t> batchStride5_{0};
    std::atomic<uint32_t> batchFallbacks_{0};
    std::atomic<bool> stride5MissingWarned_{false};
    std::mutex pipelineMutex_;
    std::mutex reasonsMutex_;
    std::set<std::string> reasons_;
};
} // namespace xvk
