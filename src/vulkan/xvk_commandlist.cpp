#include "xvk_internal.h"
#include "../Log.h"
#include "../MfgPort/Dp4aNetworkPort.h"

namespace xvk {

namespace {
Descriptor* At(D3D12_CPU_DESCRIPTOR_HANDLE handle) { return reinterpret_cast<Descriptor*>(handle.ptr); }

VkImageSubresourceLayers Layers(Resource* resource, UINT subresource)
{
    const auto& desc = resource->desc();
    const UINT mips = desc.MipLevels ? desc.MipLevels : 1;
    const FormatInfo format = Format(desc.Format, (desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) != 0);
    VkImageAspectFlags aspect = format.aspect;
    const UINT layers = desc.DepthOrArraySize;
    UINT plane = subresource / (mips * layers);
    subresource %= mips * layers;
    if (format.depth && aspect == (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT))
        aspect = plane ? VK_IMAGE_ASPECT_STENCIL_BIT : VK_IMAGE_ASPECT_DEPTH_BIT;
    return {aspect, subresource % mips, subresource / mips, 1};
}

VkExtent3D MipExtent(Resource* resource, uint32_t mip)
{
    const auto& desc = resource->desc();
    return {std::max<uint32_t>(1, uint32_t(desc.Width >> mip)), std::max<uint32_t>(1, desc.Height >> mip), 1};
}
// Diagnostic per-pass timing (PassTimestamps, xvk.h): brackets one recorded command with two ALL_COMMANDS timestamps.
// kind values match VulkanPolicy::PassKind: 0 dispatch, 1 cooperative-matrix fallback, 2 copy buffer, 3 copy resource,
// 4 copy texture, 5 UAV clear.
class PassStampScope
{
public:
    PassStampScope(Device& device, VkCommandBuffer buffer, uint64_t program, uint32_t kind, uint32_t gx = 0, uint32_t gy = 0, uint32_t gz = 0)
        : vk_(device.vk()), buffer_(buffer), stamps_(device.passTimestamps())
    {
        if (!stamps_) return;
        if (!stamps_->pool || !vk_.vkCmdWriteTimestamp2 || stamps_->used + 2u > stamps_->capacity ||
            stamps_->used / 2u >= PassTimestamps::kMaxPairs) {
            ++stamps_->dropped;
            stamps_ = nullptr;
            return;
        }
        const uint32_t pair = stamps_->used / 2u;
        stamps_->program[pair] = program;
        stamps_->kind[pair] = uint8_t(kind);
        stamps_->gridX[pair] = uint16_t(gx > 0xFFFFu ? 0xFFFFu : gx);
        stamps_->gridY[pair] = uint16_t(gy > 0xFFFFu ? 0xFFFFu : gy);
        stamps_->gridZ[pair] = uint16_t(gz > 0xFFFFu ? 0xFFFFu : gz);
        vk_.vkCmdWriteTimestamp2(buffer_, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, stamps_->pool, stamps_->firstQuery + stamps_->used);
    }
    ~PassStampScope()
    {
        if (!stamps_) return;
        vk_.vkCmdWriteTimestamp2(buffer_, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, stamps_->pool, stamps_->firstQuery + stamps_->used + 1u);
        stamps_->used += 2u;
    }
    PassStampScope(const PassStampScope&) = delete;
    PassStampScope& operator=(const PassStampScope&) = delete;
private:
    const VkFns& vk_;
    VkCommandBuffer buffer_;
    PassTimestamps* stamps_;
};
} // namespace

CommandList::~CommandList() = default;

HRESULT STDMETHODCALLTYPE CommandList::QueryInterface(REFIID riid, void** out)
{
    return QueryAs<ID3D12GraphicsCommandList, IUnknown, ID3D12Object, ID3D12DeviceChild, ID3D12CommandList, ID3D12GraphicsCommandList>(this, riid, out);
}

void CommandList::Fail(const char* what)
{
    if (!failed_) Log("command list error: %s", what);
    failed_ = true;
}

HRESULT CommandList::Begin(CommandAllocator* allocator)
{
    if (!allocator) return E_INVALIDARG;
    if (device_->recorded()) {
        // vkprov.1: straight into the open recording (begun and ended by its owner, never here).
        buffer_ = device_->RecordingBuffer();
        if (!buffer_) {
            static std::atomic<int> logged{0};
            if (logged++ < 8) Log("CommandList::Begin: no recording open on the recorded device");
            return E_FAIL;
        }
    } else {
        buffer_ = allocator->Allocate();
        if (!buffer_) return E_OUTOFMEMORY;
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
        if (device_->vk().vkBeginCommandBuffer(buffer_, &begin) != VK_SUCCESS) return E_FAIL;
    }
    // D3D12 makes earlier ExecuteCommandLists work on the queue visible to the next list (state decay); Vulkan
    // has no implicit dependency between submissions. Recorded devices run pure compute+transfer batches so
    // scoping to COMPUTE|TRANSFER avoids stalling graphics pipelines on shared GFX queues.
    if (device_->recorded()) {
        VkMemoryBarrier2 memory{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        memory.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
        memory.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
        memory.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
        memory.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                               VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_READ_BIT |
                               VK_ACCESS_2_TRANSFER_WRITE_BIT;
        VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dependency.memoryBarrierCount = 1;
        dependency.pMemoryBarriers = &memory;
        device_->vk().vkCmdPipelineBarrier2(buffer_, &dependency);
    } else {
        Barrier();
    }
    recording_ = true;
    failed_ = false;
    ClearState(nullptr);
    return S_OK;
}

HRESULT STDMETHODCALLTYPE CommandList::Close()
{
    if (!recording_) return E_FAIL;
    recording_ = false;
    if (!device_->recorded() && device_->vk().vkEndCommandBuffer(buffer_) != VK_SUCCESS) Fail("vkEndCommandBuffer");
    return failed_ ? E_INVALIDARG : S_OK;
}

HRESULT STDMETHODCALLTYPE CommandList::Reset(ID3D12CommandAllocator* allocator, ID3D12PipelineState* initial)
{
    if (recording_) return E_FAIL;
    const HRESULT hr = Begin(Own<CommandAllocator>(allocator));
    if (SUCCEEDED(hr)) {
        if (dotPortActive_ && !inDotPortCallback_) xefg_dp4a_port::OnResetOrClear();
        if (initial) SetPipelineState(initial);
    }
    return hr;
}

void STDMETHODCALLTYPE CommandList::ClearState(ID3D12PipelineState* pso)
{
    pso_ = nullptr;
    rootSignature_ = nullptr;
    boundPipeline_ = VK_NULL_HANDLE;
    tables_.fill(nullptr);
    rootVa_.fill(0);
    constantMasks_.fill(0);
    constantsDirty_ = 0xFFFFu;
    skippedDispatches_.clear();
    if (dotPortActive_ && !inDotPortCallback_) xefg_dp4a_port::OnResetOrClear();
    if (pso) SetPipelineState(pso);
}

void STDMETHODCALLTYPE CommandList::SetPipelineState(ID3D12PipelineState* pso)
{
    pso_ = Own<PipelineState>(pso);
    if (dotPortActive_ && !inDotPortCallback_) xefg_dp4a_port::OnSetPipelineState(pso);
}

void STDMETHODCALLTYPE CommandList::SetComputeRootSignature(ID3D12RootSignature* rootSignature)
{
    RootSignature* next = Own<RootSignature>(rootSignature);
    if (next != rootSignature_) {
        // D3D12: changing the root signature invalidates all root arguments.
        tables_.fill(nullptr);
        rootVa_.fill(0);
        constantMasks_.fill(0);
        constantsDirty_ = 0xFFFFu;
        rootSignature_ = next;
    }
    if (dotPortActive_ && !inDotPortCallback_) xefg_dp4a_port::OnSetRootSignature(rootSignature);
}

void STDMETHODCALLTYPE CommandList::SetComputeRootDescriptorTable(UINT parameter, D3D12_GPU_DESCRIPTOR_HANDLE base)
{
    if (parameter >= tables_.size()) { Fail("root parameter index"); return; }
    tables_[parameter] = reinterpret_cast<const Descriptor*>(base.ptr);
    if (dotPortActive_ && !inDotPortCallback_) xefg_dp4a_port::OnSetTable(parameter, base);
}

void STDMETHODCALLTYPE CommandList::SetComputeRoot32BitConstant(UINT parameter, UINT value, UINT offset)
{
    if (parameter >= constants_.size() || offset >= constants_[0].size()) { Fail("root constant index"); return; }
    constants_[parameter][offset] = value;
    if (offset < 32) constantMasks_[parameter] |= 1u << offset;
    constantsDirty_ |= uint16_t(1u << parameter);
    if (dotPortActive_ && !inDotPortCallback_) xefg_dp4a_port::OnSetConstant(parameter, value, offset);
}

void STDMETHODCALLTYPE CommandList::SetComputeRoot32BitConstants(UINT parameter, UINT count, const void* data, UINT offset)
{
    if (parameter >= constants_.size() || offset + count > constants_[0].size()) { Fail("root constants range"); return; }
    memcpy(constants_[parameter].data() + offset, data, size_t(count) * 4);
    for (UINT i = offset; i < std::min<UINT>(offset + count, 32); ++i) constantMasks_[parameter] |= 1u << i;
    constantsDirty_ |= uint16_t(1u << parameter);
    if (dotPortActive_ && !inDotPortCallback_) xefg_dp4a_port::OnSetConstants(parameter, count, data, offset);
}

void STDMETHODCALLTYPE CommandList::SetComputeRootConstantBufferView(UINT parameter, D3D12_GPU_VIRTUAL_ADDRESS va)
{
    if (parameter >= rootVa_.size()) { Fail("root CBV parameter index"); return; }
    rootVa_[parameter] = va;
    if (dotPortActive_ && !inDotPortCallback_) xefg_dp4a_port::OnSetCbv(parameter, va);
}

void STDMETHODCALLTYPE CommandList::SetComputeRootShaderResourceView(UINT parameter, D3D12_GPU_VIRTUAL_ADDRESS va)
{
    if (parameter >= rootVa_.size()) { Fail("root SRV parameter index"); return; }
    rootVa_[parameter] = va;
    if (dotPortActive_ && !inDotPortCallback_) xefg_dp4a_port::OnSetSrv(parameter, va);
}

void STDMETHODCALLTYPE CommandList::SetComputeRootUnorderedAccessView(UINT parameter, D3D12_GPU_VIRTUAL_ADDRESS va)
{
    if (parameter >= rootVa_.size()) { Fail("root UAV parameter index"); return; }
    rootVa_[parameter] = va;
    if (dotPortActive_ && !inDotPortCallback_) xefg_dp4a_port::OnSetUav(parameter, va);
}

void STDMETHODCALLTYPE CommandList::Dispatch(UINT x, UINT y, UINT z)
{
    if (!recording_ || failed_) return;
    if (!pso_) { Fail("Dispatch without a pipeline state"); return; }
    if (flowShare_) {
        auto& batch = flowShare_->batch;
        const auto kind = pso_->flowKind();
        const auto shareAction = (batch.dispatch.mode != FallbackFlowScale::ShareMode::Off)
            ? FallbackFlowScale::StepShareDispatch(batch.dispatch, kind)
            : FallbackFlowScale::ShareDispatchAction::PassThrough;
        if (shareAction == FallbackFlowScale::ShareDispatchAction::CaptureSkip) {
            SkippedDispatch cap{};
            cap.pso = pso_;
            cap.tables = tables_;
            cap.rootVa_ = rootVa_;
            cap.constants = constants_;
            cap.constantMasks = constantMasks_;
            cap.x = x; cap.y = y; cap.z = z;
            skippedDispatches_.push_back(std::move(cap));
            return;
        }
        if (shareAction == FallbackFlowScale::ShareDispatchAction::UnshareAndPassThrough) {
            PipelineState* savedPso = pso_;
            const auto savedTables = tables_;
            const auto savedRootVa = rootVa_;
            const auto savedConstants = constants_;
            const auto savedMasks = constantMasks_;
            VkMemoryBarrier2 mem{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
            mem.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            mem.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            mem.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            mem.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            for (const auto& cap : skippedDispatches_) {
                pso_ = cap.pso;
                tables_ = cap.tables;
                rootVa_ = cap.rootVa_;
                constants_ = cap.constants;
                constantMasks_ = cap.constantMasks;
                constantsDirty_ = 0xFFFFu;
                DispatchRaw(cap.x, cap.y, cap.z);
                EmitOrDeferBarrier(mem, false);
            }
            skippedDispatches_.clear();
            pso_ = savedPso;
            tables_ = savedTables;
            rootVa_ = savedRootVa;
            constants_ = savedConstants;
            constantMasks_ = savedMasks;
            constantsDirty_ = 0xFFFFu;
            batch.unshared = true;
            batch.dispatch.mode = FallbackFlowScale::ShareMode::Off;
        } else if (shareAction == FallbackFlowScale::ShareDispatchAction::EndSkipFlowUp) {
            batch.retimed = 2u;
            skippedDispatches_.clear();
        }
        if (batch.dispatch.mode != FallbackFlowScale::ShareMode::Off) {
            if (kind == FallbackFlowScale::ShaderKind::CoarseIn || kind == FallbackFlowScale::ShaderKind::RefineIn) {
                const int param = pso_->constantsParameter();
                if (param >= 0 && pso_->pushConstantBytes() == FallbackFlowScale::kNetRootConstantsDwords * 4u) {
                    if (FallbackFlowScale::TryPatchNetConstants(constants_[param].data(),
                            FallbackFlowScale::kNetRootConstantsDwords, batch.flowTime, batch.retimed)) {
                        constantsDirty_ |= uint16_t(1u << param);
                        if (dotPortActive_ && !inDotPortCallback_)
                            xefg_dp4a_port::OnSetConstants(UINT(param), FallbackFlowScale::kNetRootConstantsDwords,
                                constants_[param].data(), 0u);
                    }
                }
            } else if (kind == FallbackFlowScale::ShaderKind::FlowUp) {
                PipelineState* flowUpPso = pso_->flowUpReplacement();
                const int param = flowUpPso ? flowUpPso->constantsParameter() : -1;
                if (batch.retimed == 2u && flowUpPso && param >= 0 &&
                    flowUpPso->pushConstantBytes() == FallbackFlowScale::kFlowUpRootConstantsDwords * 4u &&
                    FallbackFlowScale::TryPatchFlowUpConstants(constants_[param].data(),
                        FallbackFlowScale::kFlowUpRootConstantsDwords, batch.flowTime, batch.retimed)) {
                    constantsDirty_ |= uint16_t(1u << param);
                    batch.flowScaled = true;
                    PipelineState* origPso = pso_;
                    pso_ = flowUpPso;
                    boundPipeline_ = VK_NULL_HANDLE;
                    DispatchRaw(x, y, z);
                    pso_ = origPso;
                    boundPipeline_ = VK_NULL_HANDLE;
                    if (flowShare_->firstSpan == 0u && batch.dispatch.mode == FallbackFlowScale::ShareMode::Record &&
                        batch.dispatch.completed)
                        flowShare_->firstSpan = batch.dispatch.recordedSpan;
                    FallbackFlowScale::AdvanceVulkanShareSubFrame(batch);
                    return;
                }
                FallbackFlowScale::AdvanceVulkanShareSubFrame(batch);
            }
        }
    }
    if (dotPortActive_ && !inDotPortCallback_ && xefg_dp4a_port::OnDispatch(this, x, y, z))
        return;
    DispatchRaw(x, y, z);
}

void CommandList::DispatchFromDotPort(UINT x, UINT y, UINT z)
{
    if (!recording_ || failed_) return;
    if (!pso_) { Fail("DispatchFromDotPort without a pipeline state"); return; }
    DispatchRaw(x, y, z);
}

bool CommandList::ResolveDispatch(UINT x, UINT y, UINT z, ResolvedDispatch& out)
{
    out.pipeline = pso_->pipeline();
    out.layout = pso_->layout();
    out.x = x;
    out.y = y;
    out.z = z;
    out.programKey = pso_->programKey();
    out.stampKind = pso_->tensorLayer() ? 1u : 0u;

    const auto& ranges = pso_->ranges();
    const auto& roots = pso_->rootDescriptors();
    const auto& samplers = pso_->staticSamplers();
    if (ranges.size() + roots.size() + samplers.size() > out.bindings.size()) {
        Fail("too many bindings");
        return false;
    }

    uint32_t count = 0;
    for (size_t i = 0; i < ranges.size(); ++i, ++count) {
        const BoundRange& r = ranges[i];
        const Descriptor* table = tables_[r.parameter];
        if (!table) { Fail("descriptor table not set before Dispatch"); return false; }
        const Descriptor& d = table[r.offset];
        BindingValue& bv = out.bindings[count];
        bv.binding = r.binding;
        bv.type = r.type;
        bv.isUav = false;
        switch (r.type) {
        case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
            if (d.kind != DescriptorKind::SrvImage) { Fail("binding expects a texture SRV"); return false; }
            bv.isImage = true;
            bv.image = d.image;
            out.resources[count] = d.resource;
            break;
        case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
            if (d.kind != DescriptorKind::UavImage) { Fail("binding expects a texture UAV"); return false; }
            bv.isImage = true;
            bv.isUav = true;
            bv.image = d.image;
            out.resources[count] = d.resource;
            break;
        case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
            if (d.kind != DescriptorKind::SrvBuffer && d.kind != DescriptorKind::UavBuffer) { Fail("binding expects a buffer view"); return false; }
            bv.isImage = false;
            bv.isUav = (d.kind == DescriptorKind::UavBuffer);
            bv.buffer = d.buffer;
            out.resources[count] = d.resource;
            break;
        case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
            if (d.kind != DescriptorKind::Cbv) { Fail("binding expects a CBV"); return false; }
            bv.isImage = false;
            bv.buffer = d.buffer;
            out.resources[count] = d.resource;
            break;
        case VK_DESCRIPTOR_TYPE_SAMPLER:
            if (d.kind != DescriptorKind::Sampler) { Fail("binding expects a sampler"); return false; }
            bv.isImage = true;
            bv.image = d.image;
            out.resources[count] = nullptr;
            break;
        default:
            Fail("descriptor type");
            return false;
        }
    }

    const auto& limits = device_->properties().limits;
    for (const auto& rd : roots) {
        const D3D12_GPU_VIRTUAL_ADDRESS va = rootVa_[rd.parameter];
        uint64_t offset = 0;
        Resource* res = va ? device_->ResolveVa(va, offset) : nullptr;
        if (!res || !res->IsBuffer() || res->buffer() == VK_NULL_HANDLE) {
            Log("DispatchRaw: root descriptor param %u (binding %u) VA 0x%llx unresolved or not a buffer",
                rd.parameter, rd.binding, static_cast<unsigned long long>(va));
            Fail("unresolved root descriptor VA");
            return false;
        }
        const uint64_t minAlign = (rd.type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER)
            ? limits.minUniformBufferOffsetAlignment
            : limits.minStorageBufferOffsetAlignment;
        const auto alignCheck = VulkanDp4aPolicy::CheckRootOffsetAlignment(offset, res->size(), minAlign);
        if (!alignCheck.ok) {
            Log("DispatchRaw: root descriptor param %u (binding %u) offset %llu size %llu align %llu failed (%s)",
                rd.parameter, rd.binding,
                static_cast<unsigned long long>(offset),
                static_cast<unsigned long long>(res->size()),
                static_cast<unsigned long long>(minAlign),
                alignCheck.reason);
            Fail("misaligned root descriptor offset");
            return false;
        }
        BindingValue& bv = out.bindings[count];
        bv.binding = rd.binding;
        bv.type = rd.type;
        bv.isImage = false;
        bv.isUav = rd.isUav;
        bv.buffer = {res->buffer(), offset, alignCheck.range};
        out.resources[count] = res;
        ++count;
    }

    for (size_t s = 0; s < samplers.size(); ++s, ++count) {
        BindingValue& bv = out.bindings[count];
        bv.binding = pso_->staticBindings()[s];
        bv.type = VK_DESCRIPTOR_TYPE_SAMPLER;
        bv.isImage = true;
        bv.isUav = false;
        bv.image = {samplers[s], VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
        out.resources[count] = nullptr;
    }

    out.bindingCount = count;
    out.pushBytes = pso_->pushConstantBytes();
    out.constantsParameter = pso_->constantsParameter();
    if (out.pushBytes) {
        const size_t copyBytes = std::min<size_t>(out.pushBytes, out.push.size() * sizeof(uint32_t));
        memcpy(out.push.data(), constants_[out.constantsParameter].data(), copyBytes);
    }

    for (uint32_t i = 0; i < count; ++i) {
        if (out.bindings[i].isUav && !out.bindings[i].isImage && out.resources[i])
            out.resources[i]->NoteWrite();
    }
    return true;
}

void CommandList::EmitDispatch(const ResolvedDispatch& rd, bool forceState)
{
    const auto& vk = device_->vk();
    PassStampScope passStamp(*device_, buffer_, rd.programKey, rd.stampKind, rd.x, rd.y, rd.z);
    if (forceState || boundPipeline_ != rd.pipeline) {
        vk.vkCmdBindPipeline(buffer_, VK_PIPELINE_BIND_POINT_COMPUTE, rd.pipeline);
        boundPipeline_ = rd.pipeline;
        constantsDirty_ = 0xFFFFu;
    }
    std::array<VkWriteDescriptorSet, 64> writes;
    std::array<VkDescriptorImageInfo, 64> images;
    std::array<VkDescriptorBufferInfo, 64> buffers;
    for (uint32_t i = 0; i < rd.bindingCount; ++i) {
        const BindingValue& bv = rd.bindings[i];
        VkWriteDescriptorSet& w = writes[i];
        w = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, bv.binding, 0, 1, bv.type};
        if (bv.isImage) {
            images[i] = bv.image;
            w.pImageInfo = &images[i];
        } else {
            buffers[i] = bv.buffer;
            w.pBufferInfo = &buffers[i];
        }
    }
    if (rd.bindingCount)
        vk.vkCmdPushDescriptorSetKHR(buffer_, VK_PIPELINE_BIND_POINT_COMPUTE, rd.layout, 0, rd.bindingCount, writes.data());
    if (rd.pushBytes) {
        if (forceState || rd.constantsParameter < 0) {
            vk.vkCmdPushConstants(buffer_, rd.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, rd.pushBytes, rd.push.data());
        } else {
            const uint16_t paramBit = uint16_t(1u << rd.constantsParameter);
            if (constantsDirty_ & paramBit) {
                vk.vkCmdPushConstants(buffer_, rd.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, rd.pushBytes, rd.push.data());
                constantsDirty_ &= ~paramBit;
            }
        }
    }
    vk.vkCmdDispatch(buffer_, rd.x, rd.y, rd.z);
}

void CommandList::EmitBarrier(const VkMemoryBarrier2& memory, bool lockRecording)
{
    auto recLock = lockRecording ? device_->LockRecording() : std::unique_lock<std::recursive_mutex>{};
    VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dependency.memoryBarrierCount = 1;
    dependency.pMemoryBarriers = &memory;
    device_->vk().vkCmdPipelineBarrier2(buffer_, &dependency);
}

void CommandList::EmitOrDeferBarrier(const VkMemoryBarrier2& memory, bool lockRecording)
{
    if (window_.IsOpen()) {
        if (!window_.Push(DeferredBarrier{memory, lockRecording})) {
            FlushWindow("too_long");
            EmitBarrier(memory, lockRecording);
        }
        return;
    }
    EmitBarrier(memory, lockRecording);
}

void CommandList::FlushWindow(const char* /*reason*/)
{
    if (!window_.IsOpen()) return;
    struct FlushSink
    {
        CommandList* self;
        void EmitDispatch(const ResolvedDispatch& rd) { self->EmitDispatch(rd, /*forceState=*/true); }
        void EmitBarrier(const DeferredBarrier& b) { self->EmitBarrier(b.memory, b.lockRecording); }
    } sink{this};
    window_.Flush(sink);
    boundPipeline_ = VK_NULL_HANDLE;
    constantsDirty_ = 0xFFFFu;
}

void CommandList::DispatchRaw(UINT x, UINT y, UINT z)
{
    if (device_->tensor().TryLaunch(*device_, buffer_, pso_->tensorLayer(), tables_[0], tables_[1], constants_[2].data(), constantMasks_[2], x, y, z))
    { boundPipeline_ = VK_NULL_HANDLE; return; }
    if (device_->coopmat().TryLaunch(*device_, buffer_, pso_->tensorLayer(), *pso_, tables_, constants_, constantMasks_, x, y, z))
    {
        boundPipeline_ = VK_NULL_HANDLE;
        for (const auto& range : pso_->ranges())
            if (const auto* table = tables_[range.parameter]; table && table[range.offset].kind == DescriptorKind::UavBuffer && table[range.offset].resource)
                table[range.offset].resource->NoteWrite();
        return;
    }
    ResolvedDispatch rd;
    if (!ResolveDispatch(x, y, z, rd)) return;
    EmitDispatch(rd, /*forceState=*/false);
}

void CommandList::Barrier()
{
    VkMemoryBarrier2 memory{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    memory.srcStageMask = memory.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    memory.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
    memory.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    EmitOrDeferBarrier(memory, /*lockRecording=*/true);
}

namespace {
struct Scope
{
    VkPipelineStageFlags2 stage = 0;
    VkAccessFlags2 access = 0;
    bool write = false;
};

// Stages and accesses a D3D12 resource state implies (compute/copy usage; graphics states map conservatively).
Scope FromState(D3D12_RESOURCE_STATES state)
{
    constexpr VkPipelineStageFlags2 kAll = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    if (state == D3D12_RESOURCE_STATE_COMMON) return {kAll, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT, true};
    Scope s;
    UINT rest = UINT(state);
    auto take = [&](UINT bit, VkPipelineStageFlags2 stage, VkAccessFlags2 access, bool write) {
        if (!(rest & bit)) return;
        rest &= ~bit;
        s.stage |= stage;
        s.access |= access;
        s.write |= write;
    };
    constexpr VkPipelineStageFlags2 kShaders = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT;
    take(D3D12_RESOURCE_STATE_UNORDERED_ACCESS, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
         VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT, true);
    // xvk executes pure compute + transfer workloads; scoping NON_PIXEL_SHADER_RESOURCE to COMPUTE_SHADER_BIT avoids
    // stalling the host game's graphics pipeline on every inter-layer barrier in Fallback (DP4a) and XMX Port (DP4a).
    take(D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_UNIFORM_READ_BIT, false);
    take(D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, kShaders, VK_ACCESS_2_SHADER_READ_BIT, false);
    take(D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER, kShaders, VK_ACCESS_2_UNIFORM_READ_BIT | VK_ACCESS_2_SHADER_READ_BIT, false);
    take(D3D12_RESOURCE_STATE_INDEX_BUFFER, VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT, VK_ACCESS_2_INDEX_READ_BIT, false);
    take(D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT, VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT, false);
    take(D3D12_RESOURCE_STATE_COPY_SOURCE, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT, false);
    take(D3D12_RESOURCE_STATE_COPY_DEST, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, true);
    take(D3D12_RESOURCE_STATE_RESOLVE_SOURCE, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT, false);
    take(D3D12_RESOURCE_STATE_RESOLVE_DEST, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, true);
    if (rest) return {kAll, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT, true};   // render target, depth, video...
    return s;
}
} // namespace

void STDMETHODCALLTYPE CommandList::ResourceBarrier(UINT count, const D3D12_RESOURCE_BARRIER* barriers)
{
    // Images stay in GENERAL, so barriers only order and publish memory. Each call becomes at most one
    // VkMemoryBarrier2 covering exactly the stages and accesses its states imply; read -> read transitions need none.
    if (!recording_ || failed_ || !count || !barriers) return;
    VkMemoryBarrier2 memory{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    bool needed = false;
    for (UINT i = 0; i < count; ++i) {
        const auto& b = barriers[i];
        switch (b.Type) {
        case D3D12_RESOURCE_BARRIER_TYPE_TRANSITION: {
            const Scope before = FromState(b.Transition.StateBefore), after = FromState(b.Transition.StateAfter);
            if (!before.write && !after.write) break;   // read -> read: no hazard
            memory.srcStageMask |= before.stage;
            memory.srcAccessMask |= before.write ? (before.access & ~(VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_UNIFORM_READ_BIT |
                                                                       VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT))
                                                 : 0;
            memory.dstStageMask |= after.stage;
            memory.dstAccessMask |= after.access;
            needed = true;
            break;
        }
        case D3D12_RESOURCE_BARRIER_TYPE_UAV:
            memory.srcStageMask |= VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
            memory.srcAccessMask |= VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
            memory.dstStageMask |= VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
            memory.dstAccessMask |= VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
                                    VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
            needed = true;
            break;
        default:   // aliasing: everything
            memory.srcStageMask |= VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            memory.srcAccessMask |= VK_ACCESS_2_MEMORY_WRITE_BIT;
            memory.dstStageMask |= VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            memory.dstAccessMask |= VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
            needed = true;
            break;
        }
    }
    if (!needed) return;
    EmitOrDeferBarrier(memory, /*lockRecording=*/false);
}

void STDMETHODCALLTYPE CommandList::CopyBufferRegion(ID3D12Resource* dst, UINT64 dstOffset, ID3D12Resource* src, UINT64 srcOffset, UINT64 bytes)
{
    if (!recording_ || failed_) return;
    auto* d = Own<Resource>(dst);
    auto* s = Own<Resource>(src);
    if (!d->IsBuffer() || !s->IsBuffer()) { Fail("CopyBufferRegion on a texture"); return; }
    d->NoteWrite();
    PassStampScope passStamp(*device_, buffer_, 0, 2u);
    VkBufferCopy region{srcOffset, dstOffset, bytes};
    device_->vk().vkCmdCopyBuffer(buffer_, s->buffer(), d->buffer(), 1, &region);
}

void STDMETHODCALLTYPE CommandList::CopyResource(ID3D12Resource* dst, ID3D12Resource* src)
{
    if (!recording_ || failed_) return;
    auto* d = Own<Resource>(dst);
    auto* s = Own<Resource>(src);
    const auto& vk = device_->vk();
    if (d->IsBuffer() != s->IsBuffer()) { Fail("CopyResource between a buffer and a texture"); return; }
    PassStampScope passStamp(*device_, buffer_, 0, 3u);
    if (d->IsBuffer()) {
        d->NoteWrite();
        VkBufferCopy region{0, 0, std::min(d->size(), s->size())};
        vk.vkCmdCopyBuffer(buffer_, s->buffer(), d->buffer(), 1, &region);
        return;
    }
    const auto& desc = d->desc();
    const UINT mips = desc.MipLevels ? desc.MipLevels : 1;
    const FormatInfo format = Format(desc.Format, (desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) != 0);
    std::vector<VkImageCopy> regions;
    std::vector<VkImageAspectFlags> aspects;
    if (format.depth && format.aspect == (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) aspects = {VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_ASPECT_STENCIL_BIT};
    else aspects = {format.aspect};
    for (VkImageAspectFlags aspect : aspects)
        for (UINT mip = 0; mip < mips; ++mip) {
            VkImageCopy region{};
            region.srcSubresource = region.dstSubresource = {aspect, mip, 0, desc.DepthOrArraySize};
            region.extent = MipExtent(d, mip);
            regions.push_back(region);
        }
    vk.vkCmdCopyImage(buffer_, s->image(), VK_IMAGE_LAYOUT_GENERAL, d->image(), VK_IMAGE_LAYOUT_GENERAL, uint32_t(regions.size()), regions.data());
}

void STDMETHODCALLTYPE CommandList::CopyTextureRegion(const D3D12_TEXTURE_COPY_LOCATION* dst, UINT x, UINT y, UINT z,
    const D3D12_TEXTURE_COPY_LOCATION* src, const D3D12_BOX* box)
{
    if (!recording_ || failed_) return;
    if (!dst || !src) { Fail("CopyTextureRegion arguments"); return; }
    auto* d = Own<Resource>(dst->pResource);
    auto* s = Own<Resource>(src->pResource);
    const auto& vk = device_->vk();
    PassStampScope passStamp(*device_, buffer_, 0, 4u);
    if (dst->Type == D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX && src->Type == D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT) {
        const auto& f = src->PlacedFootprint;
        const FormatInfo format = Format(f.Footprint.Format);
        if (!format.bytes) { Fail("footprint format"); return; }
        VkBufferImageCopy region{};
        region.bufferOffset = f.Offset;
        region.bufferRowLength = f.Footprint.RowPitch / format.bytes;
        region.bufferImageHeight = f.Footprint.Height;
        region.imageSubresource = Layers(d, dst->SubresourceIndex);
        region.imageOffset = {int32_t(x), int32_t(y), int32_t(z)};
        region.imageExtent = {f.Footprint.Width, f.Footprint.Height, f.Footprint.Depth};
        if (box) {
            region.bufferOffset += uint64_t(box->front) * f.Footprint.RowPitch * f.Footprint.Height + uint64_t(box->top) * f.Footprint.RowPitch +
                                   uint64_t(box->left) * format.bytes;
            region.imageExtent = {box->right - box->left, box->bottom - box->top, box->back - box->front};
        }
        vk.vkCmdCopyBufferToImage(buffer_, s->buffer(), d->image(), VK_IMAGE_LAYOUT_GENERAL, 1, &region);
        return;
    }
    if (dst->Type == D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT && src->Type == D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX) {
        const auto& f = dst->PlacedFootprint;
        const FormatInfo format = Format(f.Footprint.Format);
        if (!format.bytes) { Fail("footprint format"); return; }
        VkBufferImageCopy region{};
        region.bufferOffset = f.Offset + uint64_t(z) * f.Footprint.RowPitch * f.Footprint.Height + uint64_t(y) * f.Footprint.RowPitch +
                              uint64_t(x) * format.bytes;
        region.bufferRowLength = f.Footprint.RowPitch / format.bytes;
        region.bufferImageHeight = f.Footprint.Height;
        region.imageSubresource = Layers(s, src->SubresourceIndex);
        const VkExtent3D full = MipExtent(s, region.imageSubresource.mipLevel);
        region.imageExtent = box ? VkExtent3D{box->right - box->left, box->bottom - box->top, box->back - box->front} : full;
        if (box) region.imageOffset = {int32_t(box->left), int32_t(box->top), int32_t(box->front)};
        d->NoteWrite();
        vk.vkCmdCopyImageToBuffer(buffer_, s->image(), VK_IMAGE_LAYOUT_GENERAL, d->buffer(), 1, &region);
        return;
    }
    if (dst->Type == D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX && src->Type == D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX) {
        VkImageCopy region{};
        region.srcSubresource = Layers(s, src->SubresourceIndex);
        region.dstSubresource = Layers(d, dst->SubresourceIndex);
        region.dstOffset = {int32_t(x), int32_t(y), int32_t(z)};
        region.extent = MipExtent(s, region.srcSubresource.mipLevel);
        if (box) {
            region.srcOffset = {int32_t(box->left), int32_t(box->top), int32_t(box->front)};
            region.extent = {box->right - box->left, box->bottom - box->top, box->back - box->front};
        }
        vk.vkCmdCopyImage(buffer_, s->image(), VK_IMAGE_LAYOUT_GENERAL, d->image(), VK_IMAGE_LAYOUT_GENERAL, 1, &region);
        return;
    }
    Fail("CopyTextureRegion between two footprints");
}

void CommandList::ClearUav(Resource* resource, D3D12_CPU_DESCRIPTOR_HANDLE cpu, const VkClearColorValue& value, uint32_t fillValue)
{
    const Descriptor& d = *At(cpu);
    const auto& vk = device_->vk();
    PassStampScope passStamp(*device_, buffer_, 0, 5u);
    if (d.kind == DescriptorKind::UavBuffer) {
        if (resource) resource->NoteWrite();
        vk.vkCmdFillBuffer(buffer_, d.buffer.buffer, d.buffer.offset, d.buffer.range, fillValue);
        return;
    }
    if (d.kind != DescriptorKind::UavImage || !resource || resource->IsBuffer()) { Fail("ClearUnorderedAccessView descriptor"); return; }
    const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
    vk.vkCmdClearColorImage(buffer_, resource->image(), VK_IMAGE_LAYOUT_GENERAL, &value, 1, &range);
}

void STDMETHODCALLTYPE CommandList::ClearUnorderedAccessViewUint(D3D12_GPU_DESCRIPTOR_HANDLE, D3D12_CPU_DESCRIPTOR_HANDLE cpu, ID3D12Resource* resource,
    const UINT values[4], UINT rects, const D3D12_RECT*)
{
    if (!recording_ || failed_) return;
    if (rects) Unimplemented("ClearUnorderedAccessViewUint with rects (whole view cleared)");
    VkClearColorValue value{};
    memcpy(value.uint32, values, sizeof(value.uint32));
    ClearUav(Own<Resource>(resource), cpu, value, values[0]);
}

void STDMETHODCALLTYPE CommandList::ClearUnorderedAccessViewFloat(D3D12_GPU_DESCRIPTOR_HANDLE, D3D12_CPU_DESCRIPTOR_HANDLE cpu, ID3D12Resource* resource,
    const FLOAT values[4], UINT rects, const D3D12_RECT*)
{
    if (!recording_ || failed_) return;
    if (rects) Unimplemented("ClearUnorderedAccessViewFloat with rects (whole view cleared)");
    VkClearColorValue value{};
    memcpy(value.float32, values, sizeof(value.float32));
    uint32_t bits = 0;
    memcpy(&bits, &values[0], 4);
    ClearUav(Own<Resource>(resource), cpu, value, bits);
}

void STDMETHODCALLTYPE CommandList::EndQuery(ID3D12QueryHeap* heap, D3D12_QUERY_TYPE type, UINT index)
{
    if (!recording_ || failed_) return;
    if (type != D3D12_QUERY_TYPE_TIMESTAMP) { Unimplemented("EndQuery(non-timestamp)"); return; }
    const VkQueryPool pool = Own<QueryHeap>(heap)->pool();
    device_->vk().vkCmdResetQueryPool(buffer_, pool, index, 1);
    device_->vk().vkCmdWriteTimestamp2(buffer_, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, pool, index);
}

void STDMETHODCALLTYPE CommandList::ResolveQueryData(ID3D12QueryHeap* heap, D3D12_QUERY_TYPE type, UINT start, UINT count, ID3D12Resource* dst,
    UINT64 offset)
{
    if (!recording_ || failed_) return;
    if (type != D3D12_QUERY_TYPE_TIMESTAMP) { Unimplemented("ResolveQueryData(non-timestamp)"); return; }
    device_->vk().vkCmdCopyQueryPoolResults(buffer_, Own<QueryHeap>(heap)->pool(), start, count, Own<Resource>(dst)->buffer(), offset, 8,
                                            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
}

namespace {

struct ScopedDotPortCallback
{
    CommandList* list = nullptr;
    bool prev = false;
    explicit ScopedDotPortCallback(CommandList* l) noexcept : list(l), prev(l ? l->inDotPortCallback() : false)
    {
        if (list) list->SetInDotPortCallback(true);
    }
    ~ScopedDotPortCallback() noexcept
    {
        if (list) list->SetInDotPortCallback(prev);
    }
};

void STDMETHODCALLTYPE DotPortBind(ID3D12GraphicsCommandList* l, ID3D12PipelineState* pso)
{
    auto* own = Own<CommandList>(l);
    if (!own) return;
    ScopedDotPortCallback guard(own);
    own->SetPipelineState(pso);
}

void STDMETHODCALLTYPE DotPortSetRootSig(ID3D12GraphicsCommandList* l, ID3D12RootSignature* rs)
{
    auto* own = Own<CommandList>(l);
    if (!own) return;
    ScopedDotPortCallback guard(own);
    own->SetComputeRootSignature(rs);
}

void STDMETHODCALLTYPE DotPortSetRootTable(ID3D12GraphicsCommandList* l, UINT param, D3D12_GPU_DESCRIPTOR_HANDLE h)
{
    auto* own = Own<CommandList>(l);
    if (!own) return;
    ScopedDotPortCallback guard(own);
    own->SetComputeRootDescriptorTable(param, h);
}

void STDMETHODCALLTYPE DotPortSetConstant(ID3D12GraphicsCommandList* l, UINT param, UINT val, UINT off)
{
    auto* own = Own<CommandList>(l);
    if (!own) return;
    ScopedDotPortCallback guard(own);
    own->SetComputeRoot32BitConstant(param, val, off);
}

void STDMETHODCALLTYPE DotPortSetConstants(ID3D12GraphicsCommandList* l, UINT param, UINT count, const void* data, UINT off)
{
    auto* own = Own<CommandList>(l);
    if (!own) return;
    ScopedDotPortCallback guard(own);
    own->SetComputeRoot32BitConstants(param, count, data, off);
}

void STDMETHODCALLTYPE DotPortSetRootCbv(ID3D12GraphicsCommandList* l, UINT param, D3D12_GPU_VIRTUAL_ADDRESS va)
{
    auto* own = Own<CommandList>(l);
    if (!own) return;
    ScopedDotPortCallback guard(own);
    own->SetComputeRootConstantBufferView(param, va);
}

void STDMETHODCALLTYPE DotPortSetRootSrv(ID3D12GraphicsCommandList* l, UINT param, D3D12_GPU_VIRTUAL_ADDRESS va)
{
    auto* own = Own<CommandList>(l);
    if (!own) return;
    ScopedDotPortCallback guard(own);
    own->SetComputeRootShaderResourceView(param, va);
}

void STDMETHODCALLTYPE DotPortSetRootUav(ID3D12GraphicsCommandList* l, UINT param, D3D12_GPU_VIRTUAL_ADDRESS va)
{
    auto* own = Own<CommandList>(l);
    if (!own) return;
    ScopedDotPortCallback guard(own);
    own->SetComputeRootUnorderedAccessView(param, va);
}

void STDMETHODCALLTYPE DotPortDispatch(ID3D12GraphicsCommandList* l, UINT x, UINT y, UINT z)
{
    auto* own = Own<CommandList>(l);
    if (!own) return;
    ScopedDotPortCallback guard(own);
    own->DispatchFromDotPort(x, y, z);
}

void STDMETHODCALLTYPE DotPortResourceBarrier(ID3D12GraphicsCommandList* l, UINT count, const D3D12_RESOURCE_BARRIER* barriers)
{
    auto* own = Own<CommandList>(l);
    if (!own) return;
    ScopedDotPortCallback guard(own);
    own->ResourceBarrier(count, barriers);
}

void VulkanDotPortLog(const char* stage, const std::string& fields) noexcept
{
    try {
        if (!stage) return;
        std::string msg(stage);
        if (!fields.empty()) {
            msg.push_back(' ');
            msg += fields;
        }
        ::Log::Write("info", msg);
    } catch (...) {
    }
}

bool ReadVulkanDotVariant(ID3D12Device* device, const char* variantName,
                          std::vector<uint32_t>& outSpv, std::vector<uint8_t>& outRs, uint32_t& outLanes) noexcept
{
    auto* own = Own<Device>(device);
    if (!own || !variantName || !*variantName) return false;
    try {
        return own->programs().ReadDotVariant(variantName, outSpv, outRs, outLanes);
    } catch (...) {
        outSpv.clear();
        outRs.clear();
        outLanes = 0u;
        return false;
    }
}

} // namespace

bool BeginDotPort(ID3D12GraphicsCommandList* list, uint32_t waveSize) noexcept
{
    auto* own = Own<CommandList>(list);
    if (!own || !own->ownerDevice()) return false;
    Device* dev = own->ownerDevice();
    if (!dev->HasDotPayload() || (waveSize != 32u && waveSize != 64u)) return false;

    xefg_dp4a_port::SetLog(&VulkanDotPortLog);

    xefg_dp4a_port::CmdListOrig orig{};
    orig.bind = &DotPortBind;
    orig.setRootSig = &DotPortSetRootSig;
    orig.setRootTable = &DotPortSetRootTable;
    orig.setConstant = &DotPortSetConstant;
    orig.setConstants = &DotPortSetConstants;
    orig.setRootCbv = &DotPortSetRootCbv;
    orig.setRootSrv = &DotPortSetRootSrv;
    orig.setRootUav = &DotPortSetRootUav;
    orig.dispatch = &DotPortDispatch;
    orig.resourceBarrier = &DotPortResourceBarrier;

    xefg_dp4a_port::RunConfig cfg{};
    cfg.backend = xefg_network_port::NetworkPortBackend::DotProduct;
    cfg.dotWaveSize = waveSize;
    cfg.vulkan = true;
    cfg.vulkanTables = &dev->programs().DotTables();
    cfg.readVulkanVariant = &ReadVulkanDotVariant;

    own->SetDotPortActive(true);
    xefg_dp4a_port::Begin(list, orig, cfg);
    return true;
}

void EndDotPort(ID3D12GraphicsCommandList* list) noexcept
{
    xefg_dp4a_port::End();
    if (auto* own = Own<CommandList>(list)) {
        own->SetDotPortActive(false);
        own->SetInDotPortCallback(false);
    }
}

uint32_t DotPortedParts() noexcept
{
    return xefg_dp4a_port::PortedParts();
}

} // namespace xvk
