// SPDX-License-Identifier: GPL-3.0-or-later
#include "AcoVulkan.h"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <iterator>

namespace xvk
{
namespace
{
using xefg_unet_chain::kUNetDefs;
using xefg_unet_chain::UNetKind;

constexpr uint32_t kWatchAgain = 300u; // pictures until a U-Net that couldn't be followed is looked at again
constexpr uint32_t kCopied = 0x0AC00001u, kUploaded = 0x0AC00002u;
constexpr uint32_t kUnwrittenWord = xefg_aco::kUnwritten * 0x01010101u;

uint64_t WeightBytes(uint32_t step) noexcept { return uint64_t(kUNetDefs[step].cout) * 9u * kUNetDefs[step].cin; }
uint64_t ParamBytes(uint32_t step) noexcept { return uint64_t(kUNetDefs[step].cout) * 8u; }

class AcoPipeline final : public DeviceChild<ID3D12PipelineState>
{
public:
    AcoPipeline(Device* device, VkPipeline pipeline) : DeviceChild(device), pipeline_(pipeline) {}
    ~AcoPipeline() override
    {
        Device* const owner = device_;
        owner->DeferDestroy([owner, pipeline = pipeline_] { owner->vk().vkDestroyPipeline(owner->vkDevice(), pipeline, nullptr); });
    }
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** out) override
    {
        return QueryAs<ID3D12PipelineState, IUnknown, ID3D12Object, ID3D12DeviceChild, ID3D12Pageable, ID3D12PipelineState>(this, riid, out);
    }
    HRESULT STDMETHODCALLTYPE GetCachedBlob(ID3DBlob**) override { return E_NOTIMPL; }
    VkPipeline pipeline() const noexcept { return pipeline_; }

private:
    VkPipeline pipeline_;
};
} // namespace

AcoChain::~AcoChain()
{
    Forget();
    route_.Reset();
    Device* const owner = &device_;
    owner->DeferDestroy([owner, destroyPool = destroyPool_, pool = pool_, layout = layout_, first = setLayouts_[0], second = setLayouts_[1]] {
        const auto& vk = owner->vk();
        const VkDevice device = owner->vkDevice();
        if (pool) destroyPool(device, pool, nullptr);
        if (layout) vk.vkDestroyPipelineLayout(device, layout, nullptr);
        if (first) vk.vkDestroyDescriptorSetLayout(device, first, nullptr);
        if (second) vk.vkDestroyDescriptorSetLayout(device, second, nullptr);
    });
}

void AcoChain::Say(const std::string& fields) const noexcept
{
    if (options_.log) options_.log("aco_unet_vulkan", fields);
}

const char* AcoChain::Install(const AcoOptions& options)
{
    options_ = options;
    const auto& vk = device_.vk();
    const VkDevice device = device_.vkDevice();
    const auto load = [&](const char* name) { return vk.vkGetDeviceProcAddr(device, name); };
    const auto& limits = device_.properties().limits;
    if (limits.maxPushConstantsSize < xefg_aco::vk::kPushBytes) return "push_constants";
    if (options_.standIns.empty() && !functions_.From(load)) return "pipeline_binary";
    bufferAddress_ = reinterpret_cast<PFN_vkGetBufferDeviceAddress>(load("vkGetBufferDeviceAddress"));
    createPool_ = reinterpret_cast<PFN_vkCreateDescriptorPool>(load("vkCreateDescriptorPool"));
    destroyPool_ = reinterpret_cast<PFN_vkDestroyDescriptorPool>(load("vkDestroyDescriptorPool"));
    allocateSets_ = reinterpret_cast<PFN_vkAllocateDescriptorSets>(load("vkAllocateDescriptorSets"));
    updateSets_ = reinterpret_cast<PFN_vkUpdateDescriptorSets>(load("vkUpdateDescriptorSets"));
    bindSets_ = reinterpret_cast<PFN_vkCmdBindDescriptorSets>(load("vkCmdBindDescriptorSets"));
    if (!bufferAddress_ || !createPool_ || !destroyPool_ || !allocateSets_ || !updateSets_ || !bindSets_) return "functions";

    constexpr VkDescriptorType types[2]{ VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE };
    VkDescriptorPoolSize sizes[2]{};
    for (uint32_t i = 0; i < 2u; ++i) {
        VkDescriptorSetLayoutBinding binding{};
        binding.descriptorType = types[i];
        binding.descriptorCount = 1;
        binding.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        VkDescriptorSetLayoutCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        info.bindingCount = 1;
        info.pBindings = &binding;
        if (vk.vkCreateDescriptorSetLayout(device, &info, nullptr, &setLayouts_[i]) != VK_SUCCESS) return "layout";
        sizes[i].type = types[i];
        sizes[i].descriptorCount = kSets;
    }
    VkPushConstantRange range{};
    range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    range.size = xefg_aco::vk::kPushBytes;
    VkPipelineLayoutCreateInfo layout{};
    layout.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layout.setLayoutCount = 2;
    layout.pSetLayouts = setLayouts_;
    layout.pushConstantRangeCount = 1;
    layout.pPushConstantRanges = &range;
    if (vk.vkCreatePipelineLayout(device, &layout, nullptr, &layout_) != VK_SUCCESS) return "layout";

    VkDescriptorPoolCreateInfo pool{};
    pool.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pool.maxSets = 2u * kSets;
    pool.poolSizeCount = 2;
    pool.pPoolSizes = sizes;
    if (createPool_(device, &pool, nullptr, &pool_) != VK_SUCCESS) return "descriptors";
    std::vector<VkDescriptorSetLayout> all(2u * kSets);
    for (uint32_t i = 0; i < all.size(); ++i) all[i] = setLayouts_[i % 2u];
    sets_.resize(all.size());
    VkDescriptorSetAllocateInfo sets{};
    sets.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    sets.descriptorPool = pool_;
    sets.descriptorSetCount = static_cast<uint32_t>(all.size());
    sets.pSetLayouts = all.data();
    if (allocateSets_(device, &sets, sets_.data()) != VK_SUCCESS) return "descriptors";

    xefg_aco::Hooks hooks;
    hooks.make = nullptr; // until the driver has said what it compiles for
    hooks.withRoot = nullptr;
    route_.Install(hooks, options_.pack, options_.log);
    return nullptr;
}

void AcoChain::Rest() noexcept
{
    std::lock_guard lock(mutex_);
    Forget();
    route_.Reset();
    asked_ = false;
    rests_ = 0;
}

// The driver is asked once there is a U-Net to run, and after a refusal when the player turns the option on again
bool AcoChain::Ready() noexcept
{
    if (asked_) return !route_.Refused();
    asked_ = true;
    using xefg_aco::Refusal;
    if (options_.begin && !options_.begin()) {
        route_.Refuse(Refusal::Crashed);
        return false;
    }
    const auto refuse = [&](Refusal why, const std::string& more) {
        route_.Refuse(why, more);
        if (options_.settled) options_.settled();
        return false;
    };
    if (!options_.standIns.empty())
        chip_ = { 0x4eu, xefg_aco::Family::Rdna4, "none, stand-ins" };
    else {
        driver_.Use(functions_, device_.vkDevice(), layout_);
        if (const char* const why = driver_.Ask()) return refuse(Refusal::Driver, std::string(",\"kernel\":\"shell\",\"why\":\"") + why + "\"");
        chip_ = xefg_aco::pal::ChipOfMachine(driver_.Machine());
        if (!chip_) return refuse(Refusal::Card, ",\"machine\":" + std::to_string(driver_.Machine()));
        const auto& places = driver_.Places();
        Say(std::string("\"state\":\"shells\",\"chip\":\"") + chip_.name + "\",\"read\":" + std::to_string(places.read) + ",\"written\":" + std::to_string(places.written) +
            ",\"constants\":" + std::to_string(places.push));
    }
    xefg_aco::Hooks hooks;
    hooks.chip = chip_;
    hooks.make = &MakeHook;
    hooks.withRoot = nullptr;
    hooks.settled = options_.settled;
    hooks.bare = true;
    route_.Install(hooks, options_.pack, options_.log);
    return true;
}

HRESULT AcoChain::MakeHook(ID3D12Device* device, const xefg_aco::Chip& chip, std::span<const uint8_t> elf, uint32_t, ID3D12PipelineState** made) noexcept
{
    AcoChain* const chain = Own<Device>(device)->aco();
    return chain ? chain->MakePipeline(chip, elf, made) : E_FAIL;
}

HRESULT AcoChain::MakePipeline(const xefg_aco::Chip& chip, std::span<const uint8_t> elf, ID3D12PipelineState** made) noexcept
{
    VkPipeline pipeline = VK_NULL_HANDLE;
    try {
        if (options_.standIns.empty()) {
            if (const char* const why = driver_.Make(elf, ++serial_, pipeline)) {
                Say(std::string("\"state\":\"pipeline_refused\",\"why\":\"") + why + "\"");
                return E_FAIL;
            }
        } else {
            // The route makes them in the steps' order
            uint32_t step = 0;
            while (step < kLast && route_.Pipeline(xefg_aco::KernelOf(chip.family, step, baseW_))) ++step;
            std::ifstream in(options_.standIns / ("step" + std::to_string(step) + ".spv"), std::ios::binary);
            const std::vector<char> bytes{ std::istreambuf_iterator<char>(in), {} };
            std::vector<uint32_t> code(bytes.size() / 4u);
            if (code.empty()) return E_FAIL;
            std::memcpy(code.data(), bytes.data(), code.size() * 4u);
            const auto& vk = device_.vk();
            VkShaderModuleCreateInfo module{};
            module.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
            module.codeSize = code.size() * 4u;
            module.pCode = code.data();
            VkComputePipelineCreateInfo info{};
            info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
            info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            info.stage.pName = "main";
            info.layout = layout_;
            if (vk.vkCreateShaderModule(device_.vkDevice(), &module, nullptr, &info.stage.module) != VK_SUCCESS) return E_FAIL;
            const VkResult result = vk.vkCreateComputePipelines(device_.vkDevice(), VK_NULL_HANDLE, 1, &info, nullptr, &pipeline);
            vk.vkDestroyShaderModule(device_.vkDevice(), info.stage.module, nullptr);
            if (result != VK_SUCCESS || !pipeline) return E_FAIL;
        }
        *made = new AcoPipeline(&device_, pipeline);
        return S_OK;
    }
    catch (...) {
        if (pipeline) device_.vk().vkDestroyPipeline(device_.vkDevice(), pipeline, nullptr);
        return E_OUTOFMEMORY;
    }
}

// What a dispatch of XeFG's has. Null, or what is missing
const char* AcoChain::Gather(const Call& call, uint32_t step, Step& s) const noexcept
{
    s = {};
    const auto& def = kUNetDefs[step];
    if ((call.constantMasks[2] & 3u) != 3u) return "constants";
    s.width = call.constants[2][0];
    s.height = call.constants[2][1];

    // By their order in the tables: 0 has t0, t4 where there is one, and u0, and 1 has t1 to t3
    struct Found { uint32_t offset; const Descriptor* d; };
    Found images[2]{}, buffers[3]{};
    uint32_t imageCount = 0, bufferCount = 0;
    const Descriptor* written = nullptr;
    const auto put = [](Found* all, uint32_t& count, uint32_t most, Found f) {
        if (count == most) return false;
        uint32_t i = count++;
        for (; i > 0u && all[i - 1u].offset > f.offset; --i) all[i] = all[i - 1u];
        all[i] = f;
        return true;
    };
    for (const BoundRange& r : call.pso.ranges()) {
        const Descriptor* const table = call.tables[r.parameter];
        if (!table) return "table";
        const Descriptor* const d = table + r.offset;
        if (!d->resource) return "resource";
        switch (r.type) {
        case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
            if (r.parameter != 0u || d->kind != DescriptorKind::SrvImage || !put(images, imageCount, 2u, { r.offset, d })) return "image";
            break;
        case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
            if (r.parameter != 0u || d->kind != DescriptorKind::UavImage || written) return "image";
            written = d;
            break;
        case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
            if (r.parameter != 1u || d->kind != DescriptorKind::SrvBuffer || !put(buffers, bufferCount, 3u, { r.offset, d })) return "buffer";
            break;
        default:
            break; // constants in a buffer, samplers: not the network's
        }
    }
    const bool up = def.kind == UNetKind::Up;
    if (imageCount != (up ? 2u : 1u) || !written || bufferCount != 3u) return "bindings";

    const auto image = [](const Descriptor& d, uint32_t layers, Image& out) {
        const auto& desc = d.resource->desc();
        if (d.resource->IsBuffer() || !d.resource->image() || desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || d.baseMip != 0u ||
            d.viewFormat != VK_FORMAT_R32G32B32A32_UINT || d.baseLayer + layers > desc.DepthOrArraySize)
            return false;
        out.image = d.resource->image();
        out.layer = d.baseLayer;
        out.layers = layers;
        out.width = static_cast<uint32_t>(desc.Width);
        out.height = desc.Height;
        out.resource = d.resource;
        return true;
    };
    const uint32_t other = up && def.skip >= 0 ? kUNetDefs[def.skip].cout : 16u;
    if (!image(*images[0].d, def.cin / 16u, s.read) || (up && !image(*images[1].d, other / 16u, s.skip)) || !image(*written, def.cout / 16u, s.written)) return "image_shape";
    const uint64_t needs[3]{ WeightBytes(step), ParamBytes(step) / 2u, ParamBytes(step) / 2u };
    for (uint32_t i = 0; i < 3u; ++i) {
        const Descriptor& d = *buffers[i].d;
        if (d.buffer.offset > d.resource->size() || needs[i] > d.resource->size() - d.buffer.offset || needs[i] > d.buffer.range) return "weights";
        s.sources[i] = { d.buffer.buffer, d.buffer.offset, needs[i] };
    }
    return nullptr;
}

bool AcoChain::Matches(const Step& s, uint32_t step) const noexcept
{
    const Step& was = steps_[step];
    const auto& def = kUNetDefs[step];
    const auto same = [](const Image& a, const Image& b) { return a.image == b.image && a.layer == b.layer; };
    return s.width == was.width && s.height == was.height && std::equal(std::begin(s.sources), std::end(s.sources), std::begin(was.sources)) &&
           s.written.width >= outW_[step] && s.written.height >= outH_[step] &&
           // Each reads what the ones before it have written
           (step == 0u || same(s.read, now_[step - 1u].written)) &&
           (def.kind != UNetKind::Up || def.skip < 0 || same(s.skip, now_[def.skip].written));
}

void AcoChain::Hazard(VkCommandBuffer buffer) const noexcept
{
    VkMemoryBarrier2 memory{};
    memory.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    memory.srcStageMask = memory.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
    memory.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
    memory.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    VkDependencyInfo dependency{};
    dependency.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dependency.memoryBarrierCount = 1;
    dependency.pMemoryBarriers = &memory;
    device_.vk().vkCmdPipelineBarrier2(buffer, &dependency);
}

bool AcoChain::Allocate(uint64_t bytes, Buffer& made) noexcept
{
    const auto& vk = device_.vk();
    const VkDevice device = device_.vkDevice();
    VkBufferCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    info.size = bytes;
    info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vk.vkCreateBuffer(device, &info, nullptr, &made.buffer) != VK_SUCCESS) return false;
    made.bytes = bytes;
    VkMemoryRequirements needs{};
    vk.vkGetBufferMemoryRequirements(device, made.buffer, &needs);
    VkMemoryAllocateFlagsInfo flags{};
    flags.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
    flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateInfo memory{};
    memory.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    memory.pNext = &flags;
    memory.allocationSize = needs.size;
    if (!device_.FindMemoryType(needs.memoryTypeBits, D3D12_HEAP_TYPE_DEFAULT, memory.memoryTypeIndex) ||
        vk.vkAllocateMemory(device, &memory, nullptr, &made.memory) != VK_SUCCESS || vk.vkBindBufferMemory(device, made.buffer, made.memory, 0) != VK_SUCCESS)
        return false;
    VkBufferDeviceAddressInfo of{};
    of.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    of.buffer = made.buffer;
    made.address = bufferAddress_(device, &of);
    return made.address != 0u;
}

// Another U-Net, or none any more
void AcoChain::Forget() noexcept
{
    has_ = Has::Nothing;
    open_ = false;
    waited_ = 0;
    route_.Drop(size_);
    size_.back.Reset();
    staged_ = nullptr;
    staging_.Reset();
    if (net_.buffer || net_.memory) {
        Device* const owner = &device_;
        owner->DeferDestroy([owner, buffer = net_.buffer, memory = net_.memory] {
            if (buffer) owner->vk().vkDestroyBuffer(owner->vkDevice(), buffer, nullptr);
            if (memory) owner->vk().vkFreeMemory(owner->vkDevice(), memory, nullptr);
        });
    }
    net_ = {};
}

xefg_aco::Tensor AcoChain::TensorOf(uint32_t step, uint64_t at) const noexcept
{
    xefg_aco::Tensor t;
    t.width = outW_[step];
    t.height = outH_[step];
    t.channels = kUNetDefs[step].cout;
    t.padded = (t.width + 15u) / 16u * 16u + 18u;
    t.rows = t.height + 4u;
    t.memory = { net_.address + at, uint64_t(t.channels / 16u) * t.rows * t.padded * 16u + kTail };
    return t;
}

// The watched picture is whole: memory for it, and the weights to the CPU
bool AcoChain::Prepare(const Call& call) noexcept
{
    const auto refuse = [&](const char* why) {
        if (told_ < 8u) ++told_, Say(std::string("\"state\":\"not_followed\",\"reason\":\"") + why + "\"");
        Forget();
        rests_ = kWatchAgain;
        return false;
    };
    uint8_t layers[kSteps];
    uint32_t w[kSteps], h[kSteps];
    for (uint32_t i = 0; i < kSteps; ++i) layers[i] = kUNetDefs[i].layerIdx, w[i] = now_[i].width, h[i] = now_[i].height;
    const auto valid = xefg_unet_chain::ValidateUNetChainDetailed(layers, w, h, outW_, outH_);
    if (!valid.ok) return refuse(xefg_unet_chain::UNetValidateReasonName(valid.reason));
    baseW_ = w[0];
    baseH_ = h[0];
    steps_ = now_;
    for (uint32_t i = 0; i < kSteps; ++i)
        if (!Matches(now_[i], i)) return refuse("images");

    uint64_t bytes = 0, staged = 0, most = uint64_t(outW_[kLast]) * outH_[kLast] * 16u;
    const auto place = [&bytes](uint64_t size) {
        const Place p{ bytes, size };
        bytes += (size + 255u) & ~uint64_t(255);
        return p;
    };
    for (uint32_t i = 0; i < kSteps; ++i) {
        weights_[i] = place(WeightBytes(i));
        params_[i] = place(ParamBytes(i));
    }
    staged = bytes; // the weights' places are the same in both
    for (uint32_t i = 0; i < kLast; ++i) {
        const auto t = TensorOf(i, 0);
        tensors_[i] = place(t.memory.bytes);
        most = (std::max)(most, t.memory.bytes);
    }
    scratch_[0] = place(most);
    scratch_[1] = place(most);
    if (!Allocate(bytes, net_)) return refuse("memory");

    D3D12_HEAP_PROPERTIES heap{};
    heap.Type = D3D12_HEAP_TYPE_READBACK;
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = staged + 4u;
    desc.Height = desc.DepthOrArraySize = desc.MipLevels = 1;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    void* at = nullptr;
    if (FAILED(device_.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(staging_.ReleaseAndGetAddressOf()))) ||
        FAILED(staging_->Map(0, nullptr, &at)))
        return refuse("memory");
    staged_ = static_cast<uint8_t*>(at);
    stagedBytes_ = staged;
    std::memset(staged_ + staged, 0, 4);

    const auto& vk = device_.vk();
    const VkBuffer to = Own<Resource>(staging_.Get())->buffer();
    Hazard(call.buffer);
    for (uint32_t i = 0; i < kSteps; ++i) {
        const uint64_t places[3]{ weights_[i].at, params_[i].at, params_[i].at + ParamBytes(i) / 2u };
        for (uint32_t k = 0; k < 3u; ++k) {
            const Source& from = now_[i].sources[k];
            const VkBufferCopy region{ from.offset, places[k], from.bytes };
            vk.vkCmdCopyBuffer(call.buffer, from.buffer, to, 1, &region);
        }
    }
    vk.vkCmdFillBuffer(call.buffer, to, staged, 4, kCopied); // a recording can be thrown away: only this says that it ran
    call.list.PublishCopiesToHost();
    has_ = Has::Copying;
    waited_ = 0;
    Say("\"state\":\"followed\",\"size\":\"" + std::to_string(baseW_) + "x" + std::to_string(baseH_) + "\",\"picture\":\"" + std::to_string(outW_[kLast]) + "x" +
        std::to_string(outH_[kLast]) + "\",\"megabytes\":" + std::to_string(bytes >> 20u));
    for (uint32_t i = 0; i < kSteps; ++i)
        Say("\"step\":" + std::to_string(i) + ",\"out\":\"" + std::to_string(outW_[i]) + "x" + std::to_string(outH_[i]) + "\",\"written\":\"" + std::to_string(now_[i].written.width) + "x" + std::to_string(now_[i].written.height) +
            "\",\"read\":\"" + std::to_string(now_[i].read.width) + "x" + std::to_string(now_[i].read.height) + "\",\"skip\":\"" + std::to_string(now_[i].skip.width) + "x" + std::to_string(now_[i].skip.height) + "\"");
    return true;
}

// XeFG's weights in the order of the kernels, as KIND 16 of PortCoarse.hlsl. The scales and the biases behind them are already as the kernels want them
void AcoChain::Repack() noexcept
{
    std::vector<uint8_t> from;
    for (uint32_t step = 0; step < kSteps; ++step) {
        uint8_t* const to = staged_ + weights_[step].at;
        from.assign(to, to + WeightBytes(step));
        const uint32_t isl = kUNetDefs[step].cin / 16u, dwords = static_cast<uint32_t>(from.size() / 4u);
        for (uint32_t i = 0; i < dwords; ++i) {
            const uint32_t tile = i / 64u, ocl = i % 64u / 4u, d = i % 4u, os = tile / (9u * isl), tap = tile / isl % 9u, is = tile % isl;
            std::memcpy(to + 4u * i, from.data() + 4u * ((((os * isl + is) * 9u + tap) * 16u + d * 4u + ocl / 4u) * 4u + ocl % 4u), 4u);
        }
    }
}

void AcoChain::Advance(VkCommandBuffer buffer) noexcept
{
    uint32_t marker = 0;
    std::memcpy(&marker, staged_ + stagedBytes_, sizeof(marker));
    if (marker != (has_ == Has::Copying ? kCopied : kUploaded)) {
        if (++waited_ > kPatience) Forget();
        return;
    }
    waited_ = 0;
    if (has_ == Has::Uploading) {
        staged_ = nullptr;
        staging_.Reset();
        has_ = Has::Ready;
        return;
    }
    Repack();
    const auto& vk = device_.vk();
    const VkBuffer from = Own<Resource>(staging_.Get())->buffer();
    vk.vkCmdFillBuffer(buffer, net_.buffer, 0, VK_WHOLE_SIZE, 0);
    Hazard(buffer);
    const VkBufferCopy region{ 0, 0, stagedBytes_ };
    vk.vkCmdCopyBuffer(buffer, from, net_.buffer, 1, &region);
    vk.vkCmdFillBuffer(buffer, from, stagedBytes_, 4, kUploaded);
    Hazard(buffer);
    has_ = Has::Uploading;
}

// A new picture
void AcoChain::Begin(const Call& call) noexcept
{
    auto& side = xefg_aco::TheVulkan();
    next_ = 0;
    turn_ = {};
    timed_ = xefg_dp4a_perf::KernelTimes::kNone;
    learning_ = sent_ = false;
    set_ = ~0u;
    route_.Want(side.wanted.load(std::memory_order_acquire));
    if (side.again.exchange(false, std::memory_order_acq_rel) && route_.Refused()) {
        route_.Again();
        asked_ = false;
    }
    if (route_.Willing()) {
        if (has_ == Has::Copying || has_ == Has::Uploading) {
            Advance(call.buffer);
            if (has_ == Has::Uploading) call.list.PublishCopiesToHost();
        }
        if (has_ == Has::Nothing) {
            if (rests_ != 0u) --rests_;
            else open_ = learning_ = true;
        }
        else if (has_ == Has::Ready && Gather(call, 0, now_[0]) != nullptr) Forget();
        else if (has_ == Has::Ready && !Matches(now_[0], 0)) { // another size, or XeFG was made again
            Forget();
            open_ = learning_ = true;
        }
        else if (has_ == Has::Ready && Ready()) {
            turn_ = route_.Take(&device_, size_, baseW_, 0, kLast, 0, false, 0, 0, true);
            // What is compared is shown by the ordinary kernels
            if (turn_.compare < kSteps) turn_.fast = false, turn_.tag = 0;
            if (turn_.tag != 0u) timed_ = route_.BeginTime(&call.list, size_, turn_.tag);
            open_ = turn_.fast || turn_.compare < kSteps || turn_.tag != 0u;
        }
    }
    side.status.store(route_.Is(), std::memory_order_release);
}

// The picture isn't the U-Net that was learned. The ordinary kernels go on with the images, which have nothing of the steps that ACO's ran
void AcoChain::Break(const Call* call, const char* why) noexcept
{
    if (call && turn_.fast) {
        for (uint32_t i = 0; i < next_ && i < kLast; ++i) {
            const auto t = TensorOf(i, 0);
            const Image& image = now_[i].written;
            VkBufferImageCopy region{};
            region.bufferOffset = tensors_[i].at + (uint64_t(t.padded) + 1u) * 16u;
            region.bufferRowLength = t.padded;
            region.bufferImageHeight = t.rows;
            region.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, image.layer, image.layers };
            region.imageExtent = { t.width, t.height, 1 };
            device_.vk().vkCmdCopyBufferToImage(call->buffer, net_.buffer, image.image, VK_IMAGE_LAYOUT_GENERAL, 1, &region);
        }
        Hazard(call->buffer);
    }
    if (told_ < 8u) ++told_, Say(std::string("\"state\":\"order\",\"reason\":\"") + why + "\",\"step\":" + std::to_string(next_) + ",\"in_use\":" + (turn_.fast ? "true" : "false"));
    Forget();
    rests_ = kWatchAgain;
}

void AcoChain::Finish(const Call& call) noexcept
{
    if (turn_.tag != 0u) route_.EndTime(&call.list, timed_);
    open_ = false;
}

// XeFG's image -> where a tensor has it, without what is around it
void AcoChain::CopyToTensor(VkCommandBuffer buffer, const Image& image, uint32_t step, VkBuffer to, uint64_t at) const noexcept
{
    const auto t = TensorOf(step, 0);
    VkBufferImageCopy region{};
    region.bufferOffset = at;
    if (step != kLast) {
        region.bufferOffset += (uint64_t(t.padded) + 1u) * 16u;
        region.bufferRowLength = t.padded;
        region.bufferImageHeight = t.rows;
    }
    region.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, image.layer, t.channels / 16u };
    region.imageExtent = { t.width, t.height, 1 };
    device_.vk().vkCmdCopyImageToBuffer(buffer, image.image, VK_IMAGE_LAYOUT_GENERAL, to, 1, &region);
}

// Step 11 writes XeFG's image. out: of the others, in net_
bool AcoChain::Record(VkCommandBuffer buffer, uint32_t step, uint64_t out) noexcept
{
    const auto& def = kUNetDefs[step];
    const xefg_aco::Memory w{ net_.address + weights_[step].at, weights_[step].bytes }, p{ net_.address + params_[step].at, params_[step].bytes };
    const auto in = step > 0u ? TensorOf(step - 1u, tensors_[step - 1u].at) : xefg_aco::Tensor{};
    const auto skip = def.skip >= 0 && def.kind == UNetKind::Up ? TensorOf(def.skip, tensors_[def.skip].at) : xefg_aco::Tensor{};
    const auto pass = step < kLast ? xefg_aco::StepPass(chip_, step, baseW_, baseH_, step > 0u ? &in : nullptr, skip.memory.va ? &skip : nullptr, TensorOf(step, out), w, p)
                                   : xefg_aco::LastPass(chip_, baseW_, outW_[step], outH_[step], in, w, p);
    auto* const pipeline = static_cast<AcoPipeline*>(route_.Pipeline(pass.kernel));
    if (!pass.Valid() || !pipeline) return false;

    const auto& vk = device_.vk();
    if (set_ == ~0u || step == kLast) {
        const Image &read = step == kLast ? now_[step].skip : now_[0].read, &written = step == kLast ? now_[step].written : now_[0].written;
        VkDescriptorImageInfo views[2]{};
        views[0].imageView = read.resource->View(VK_FORMAT_R32G32B32A32_UINT, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, read.layer, 1, VK_IMAGE_USAGE_SAMPLED_BIT);
        views[1].imageView = written.resource->View(VK_FORMAT_R32G32B32A32_UINT, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, written.layer, 1, VK_IMAGE_USAGE_STORAGE_BIT);
        if (!views[0].imageView || !views[1].imageView) return false;
        set_ = nextSet_++ % kSets;
        VkWriteDescriptorSet writes[2]{};
        for (uint32_t i = 0; i < 2u; ++i) {
            views[i].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = sets_[2u * set_ + i];
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = i == 0u ? VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            writes[i].pImageInfo = &views[i];
        }
        updateSets_(device_.vkDevice(), 2, writes, 0, nullptr);
    }
    uint32_t words[48];
    static_assert(sizeof(words) == sizeof(pass.words) && sizeof(words) == xefg_aco::vk::kPushBytes);
    std::memcpy(words, pass.words, sizeof(words));
    uint32_t groups[3]{ pass.x, pass.y, pass.z };
    if (!options_.standIns.empty()) {
        words[47] = options_.wrong;
        groups[0] = (outW_[step] + 7u) / 8u, groups[1] = (outH_[step] + 7u) / 8u, groups[2] = def.cout / 16u;
    }
    vk.vkCmdBindPipeline(buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline->pipeline());
    bindSets_(buffer, VK_PIPELINE_BIND_POINT_COMPUTE, layout_, 0, 2, &sets_[2u * set_], 0, nullptr);
    vk.vkCmdPushConstants(buffer, layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(words), words);
    vk.vkCmdDispatch(buffer, groups[0], groups[1], groups[2]);
    Hazard(buffer);
    return true;
}

bool AcoChain::Before(const Call& call) noexcept
{
    std::lock_guard lock(mutex_);
    try {
        const uint8_t layer = call.pso.tensorLayer();
        if (layer == kUNetDefs[0].layerIdx) {
            if (open_ && next_ != 0u) Break(&call, "restarted");
            Begin(call);
        }
        if (!open_) return false;
        const uint32_t step = next_;
        if (layer != kUNetDefs[step].layerIdx) {
            Break(&call, "layer");
            return false;
        }
        Step& s = now_[step];
        if (const char* const why = Gather(call, step, s)) {
            Break(&call, why);
            return false;
        }
        if (learning_) return false;
        if (!Matches(s, step)) {
            Break(&call, "changed");
            rests_ = 0; // that's how it is with another size
            return false;
        }
        const auto failed = [&] {
            route_.Refuse(xefg_aco::Refusal::Memory, ",\"step\":" + std::to_string(step));
            xefg_aco::TheVulkan().status.store(route_.Is(), std::memory_order_release);
            Break(&call, "not_recorded");
            return false;
        };
        if (turn_.fast) {
            if (!Record(call.buffer, step, step < kLast ? tensors_[step].at : 0)) return failed();
            if (step == kLast) s.written.resource->NoteWrite();
            if (options_.wrong == 8u && step < kLast) {
                const auto t = TensorOf(step, 0);
                VkBufferImageCopy region{};
                region.bufferOffset = tensors_[step].at + (uint64_t(t.padded) + 1u) * 16u;
                region.bufferRowLength = t.padded;
                region.bufferImageHeight = t.rows;
                region.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, s.written.layer, s.written.layers };
                region.imageExtent = { t.width, t.height, 1 };
                device_.vk().vkCmdCopyBufferToImage(call.buffer, net_.buffer, s.written.image, VK_IMAGE_LAYOUT_GENERAL, 1, &region);
                Hazard(call.buffer);
            }
            if (++next_ == kSteps) Finish(call);
            return true;
        }
        if (turn_.compare != step) return false;

        // What it reads, as the ordinary kernels made it, and a place that shows what isn't written. XeFG's own barriers don't know of copies, before or after
        Hazard(call.buffer);
        const auto& def = kUNetDefs[step];
        const auto& vk = device_.vk();
        const uint64_t bytes = step == kLast ? uint64_t(outW_[step]) * outH_[step] * 16u : tensors_[step].bytes;
        for (const Place& place : scratch_) vk.vkCmdFillBuffer(call.buffer, net_.buffer, place.at, bytes, kUnwrittenWord);
        if (step > 0u) CopyToTensor(call.buffer, s.read, step - 1u, net_.buffer, tensors_[step - 1u].at);
        if (def.kind == UNetKind::Up && def.skip >= 0) CopyToTensor(call.buffer, s.skip, def.skip, net_.buffer, tensors_[def.skip].at);
        if (step == kLast && s.written.width == outW_[step] && s.written.height == outH_[step]) {
            VkClearColorValue empty{};
            for (uint32_t& word : empty.uint32) word = kUnwrittenWord;
            const VkImageSubresourceRange all{ VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, s.written.layer, 1 };
            vk.vkCmdClearColorImage(call.buffer, s.written.image, VK_IMAGE_LAYOUT_GENERAL, &empty, 1, &all);
        }
        Hazard(call.buffer);
        if (!Record(call.buffer, step, scratch_[0].at)) return failed();
        if (step == kLast) {
            CopyToTensor(call.buffer, s.written, step, net_.buffer, scratch_[0].at);
            Hazard(call.buffer);
        }
        sent_ = true;
    }
    catch (...) {
        Forget();
        rests_ = kWatchAgain;
    }
    return false;
}

void AcoChain::After(const Call& call) noexcept
{
    std::lock_guard lock(mutex_);
    if (!open_) return;
    try {
        const uint32_t step = next_++;
        if (sent_) {
            sent_ = false;
            const auto& vk = device_.vk();
            Hazard(call.buffer);
            CopyToTensor(call.buffer, now_[step].written, step, net_.buffer, scratch_[1].at);
            Hazard(call.buffer);
            const auto shape = step == kLast ? xefg_aco::ShapeOfPicture(outW_[step], outH_[step]) : xefg_aco::ShapeOf(TensorOf(step, 0));
            const auto window = route_.Send(size_, step, shape);
            const VkBuffer back = Own<Resource>(size_.back.Get())->buffer();
            const uint32_t place = route_.BeginTime(&call.list, size_, 0);
            const VkBufferCopy regions[2]{ { scratch_[1].at + window.offset, 0, window.bytes },
                                           { scratch_[0].at + window.offset, xefg_aco::Check::kPiece, window.bytes } };
            vk.vkCmdCopyBuffer(call.buffer, net_.buffer, back, 2, regions);
            route_.EndTime(&call.list, place);
            call.list.PublishCopiesToHost();
            Hazard(call.buffer);
        }
        if (next_ < kSteps) return;
        if (learning_) {
            open_ = learning_ = false;
            (void)Prepare(call);
        }
        else
            Finish(call);
    }
    catch (...) {
        Forget();
        rests_ = kWatchAgain;
    }
}

} // namespace xvk
