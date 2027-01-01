#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// ACO's kernels for the model-16 U-Net in a Vulkan game, on AMD's own driver for Windows. AcoVulkanDriver.h is how the driver takes them, and AcoUNetRuntime.h what each
// picture does with them, as in a Direct3D 12 game: compared, timed, then used where they are faster. Here the U-Net isn't one chain but twelve dispatches of
// XeFG's whose tensors are images. So this goes by their order (xefg_unet_chain::kUNetDefs):
//
//   1. One picture is watched: the sizes, the images, and the weights, which go to the CPU, are put in the kernels' order there, and come back once.
//   2. From then on the steps have tensors of their own, in one buffer. A picture that runs on ACO's kernels reads XeFG's image in step 0 and writes one in
//      step 11, and nothing between them gets to XeFG's images.
//   3. To compare a step, its inputs are copied from XeFG's images, and its output is held against the image that the ordinary kernel makes.
//
// Should the order break in the middle of a picture, the images get what the steps before it made, and the ordinary kernels go on.
// Off by default, and then no list asks anything here but one number.

#include "xvk_internal.h"
#include "AcoVulkanDriver.h"
#include "../MfgPort/Aco/AcoUNetRuntime.h"
#include "../MfgPort/Aco/AcoVulkanSide.h"
#include "../MfgPort/Wmma/MfgUNetChainPolicy.h"

#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace xvk
{

class AcoChain
{
public:
    explicit AcoChain(Device& device) noexcept : device_(device) {}
    ~AcoChain();
    // Null, or why this device can't. Nothing is given to the driver's compiler yet
    const char* Install(const AcoOptions& options);

    // One of the U-Net's dispatches, as it is about to be recorded
    struct Call
    {
        CommandList& list;
        VkCommandBuffer buffer;
        const PipelineState& pso;
        const std::array<const Descriptor*, 64>& tables;
        const std::array<std::array<uint32_t, 64>, 16>& constants;
        const std::array<uint32_t, 16>& constantMasks;
    };
    void Rest() noexcept; // when the game is through with XeFG
    bool Watches(uint8_t layer) const noexcept
    {
        return layer >= 1u && layer <= 11u && (open_ || xefg_aco::TheVulkan().wanted.load(std::memory_order_acquire) != xefg_aco::Mode::Off);
    }
    // True: it's recorded, and the ordinary kernel isn't needed. Otherwise that has to be recorded, and After called
    bool Before(const Call& call) noexcept;
    void After(const Call& call) noexcept;

private:
    static constexpr uint32_t kSteps = xefg_unet_chain::kUNetSteps, kLast = kSteps - 1u;
    static constexpr uint32_t kSets = 256u;      // of each of the two
    static constexpr uint32_t kPatience = 600u;  // pictures until what was copied isn't waited for any more
    static constexpr uint32_t kTail = 65536u;    // behind each tensor, as in MfgUNetChainRuntime.h

    struct Image
    {
        VkImage image = VK_NULL_HANDLE;
        uint32_t layer = 0, layers = 0, width = 0, height = 0;
        Resource* resource = nullptr;
    };
    struct Source
    {
        VkBuffer buffer = VK_NULL_HANDLE;
        uint64_t offset = 0, bytes = 0;
        bool operator==(const Source&) const = default;
    };
    struct Step
    {
        uint32_t width = 0, height = 0; // XeFG's constants
        Image read, skip, written;
        Source sources[3]; // weights, scales, biases
    };
    struct Buffer
    {
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        uint64_t address = 0, bytes = 0;
    };
    struct Place
    {
        uint64_t at = 0, bytes = 0;
    };
    enum class Has : uint8_t { Nothing, Copying, Uploading, Ready };

    const char* Gather(const Call& call, uint32_t step, Step& s) const noexcept;
    bool Prepare(const Call& call) noexcept; // once the watched picture is whole
    void Advance(VkCommandBuffer buffer) noexcept; // the weights' way
    void Repack() noexcept;
    bool Matches(const Step& s, uint32_t step) const noexcept;
    void Begin(const Call& call) noexcept;
    void Break(const Call* call, const char* why) noexcept;
    void Finish(const Call& call) noexcept;
    void Forget() noexcept;
    bool Ready() noexcept;
    bool Record(VkCommandBuffer buffer, uint32_t step, uint64_t out) noexcept;
    void Hazard(VkCommandBuffer buffer) const noexcept;
    void CopyToTensor(VkCommandBuffer buffer, const Image& image, uint32_t step, VkBuffer to, uint64_t at) const noexcept;
    bool Allocate(uint64_t bytes, Buffer& made) noexcept;
    xefg_aco::Tensor TensorOf(uint32_t step, uint64_t at) const noexcept;
    HRESULT MakePipeline(const xefg_aco::Chip& chip, std::span<const uint8_t> elf, ID3D12PipelineState** made) noexcept;
    static HRESULT MakeHook(ID3D12Device* device, const xefg_aco::Chip& chip, std::span<const uint8_t> elf, uint32_t threads, ID3D12PipelineState** made) noexcept;
    void Say(const std::string& fields) const noexcept;

    Device& device_;
    AcoOptions options_;
    std::mutex mutex_;
    xefg_aco::vk::Functions functions_;
    xefg_aco::vk::Driver driver_;
    xefg_aco::Chip chip_{};
    xefg_aco::Route route_;
    bool asked_ = false;
    uint32_t serial_ = 0;
    PFN_vkGetBufferDeviceAddress bufferAddress_ = nullptr;
    PFN_vkCreateDescriptorPool createPool_ = nullptr;
    PFN_vkDestroyDescriptorPool destroyPool_ = nullptr;
    PFN_vkAllocateDescriptorSets allocateSets_ = nullptr;
    PFN_vkUpdateDescriptorSets updateSets_ = nullptr;
    PFN_vkCmdBindDescriptorSets bindSets_ = nullptr;
    VkDescriptorSetLayout setLayouts_[2]{};
    VkPipelineLayout layout_ = VK_NULL_HANDLE;
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    std::vector<VkDescriptorSet> sets_; // read, written, read, written...
    uint32_t nextSet_ = 0, set_ = 0;

    // What was learned of the U-Net
    Has has_ = Has::Nothing;
    std::array<Step, kSteps> steps_{};
    uint32_t baseW_ = 0, baseH_ = 0, outW_[kSteps]{}, outH_[kSteps]{};
    Buffer net_;
    std::array<Place, kSteps> weights_{}, params_{}, tensors_{};
    Place scratch_[2]; // ACO's, the ordinary kernel's
    Microsoft::WRL::ComPtr<ID3D12Resource> staging_;
    uint8_t* staged_ = nullptr;
    uint64_t stagedBytes_ = 0; // the marker is behind them
    uint32_t waited_ = 0, rests_ = 0;
    uint32_t told_ = 0; // lines in the log about a U-Net that couldn't be followed
    xefg_aco::Size size_;

    // The picture that is being recorded
    bool open_ = false, learning_ = false;
    uint32_t next_ = 0;
    xefg_aco::Turn turn_;
    uint32_t timed_ = xefg_dp4a_perf::KernelTimes::kNone;
    std::array<Step, kSteps> now_{};
    bool sent_ = false; // this step's output waits to be compared
};

} // namespace xvk
