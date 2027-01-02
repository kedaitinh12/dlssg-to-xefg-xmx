#include "xvk_internal.h"
#include "AcoVulkan.h"
#include "../Log.h"
#include "../MfgPort/Dp4aNetworkPort.h"
#include "../MfgPort/OpticalD3d12Policy.h"
#include "../MfgPort/Cuda/cuda_route.h"
#include "../CurvedFrames.h"
#include "../InterfaceShown.h"
#include "../SharperEdge.h"
#include "../StillShadows.h"
#include <bit>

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

CommandList::~CommandList()
{
    ReleaseSavedColumnSplat();
    colTracker_.Reset();
    ReleaseWindowRefs();
    ReleaseOpticalMapImages();
    if (edgeSteps_) edgeSteps_->Release();
    ReleaseHudImages();
    if (device_) {
        device_->ClearRecordingList(this);
        device_->ClearActiveWindowList(this);
    }
}

HRESULT STDMETHODCALLTYPE CommandList::QueryInterface(REFIID riid, void** out)
{
    return QueryAs<ID3D12GraphicsCommandList, IUnknown, ID3D12Object, ID3D12DeviceChild, ID3D12CommandList, ID3D12GraphicsCommandList>(this, riid, out);
}

void CommandList::Fail(const char* what)
{
    FlushWindow("fail");
    ReleaseSavedColumnSplat();
    colTracker_.Reset();
    SettleSkipper();
    if (!failed_) Log("command list error: %s", what);
    failed_ = true;
}

HRESULT CommandList::Begin(CommandAllocator* allocator)
{
    if (!allocator) return E_INVALIDARG;
    if (window_.IsOpen()) DiscardWindow("stale_begin");
    ReleaseSavedColumnSplat();
    colTracker_.Reset();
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
    device_->SetRecordingList(this);
    {
        const bool skipOn = !device_->IsSkipWaitsSuspended() && device_->IsSkipWaitsEnabled();
        pendingBarrier_ = {VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        hasPendingBarrier_ = false;
        skipper_.Begin(skipOn);
    }
    ClearState(nullptr);
    return S_OK;
}

HRESULT STDMETHODCALLTYPE CommandList::Close()
{
    if (!recording_) return E_FAIL;
    FlushWindow("close");
    {
        xvk_columns::BufferKey markDev{};
        if (colTracker_.OnClose(&markDev)) {
            UndoColumns("close");
        } else if (markDev.Valid()) {
            device_->MarkDeviceColumnarBuffer(reinterpret_cast<VkBuffer>(uintptr_t(markDev.buffer)));
            ReleaseSavedColumnSplat();
        }
    }
    SettleSkipper();
    device_->RecordSkipWaitsStats(skipper_.on, skipper_.asked, skipper_.skipped);
    device_->ClearRecordingList(this);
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
    if (!window_.IsOpen()) launches_.clear();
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
    const bool asked = dotPortActive_ && !inDotPortCallback_;
    if (asked && xefg_dp4a_port::OnDispatch(this, x, y, z))
        return;
    DispatchRaw(x, y, z);
    if (asked)
        xefg_dp4a_port::AfterDispatch(); // it may be timing the dispatches that it leaves alone
}

void CommandList::DispatchFromDotPort(UINT x, UINT y, UINT z)
{
    if (!recording_ || failed_) return;
    if (!pso_) { Fail("DispatchFromDotPort without a pipeline state"); return; }
    DispatchRaw(x, y, z);
}

bool CommandList::ResolveDispatch(UINT x, UINT y, UINT z, ResolvedDispatch& out)
{
    const PipelineState* dispatchPso = pso_;
    if (pso_->opticalRole() == PipelineState::OpticalRole::Warp7423 &&
        device_->IsDeltaWarpSuspended() && pso_->stockWarpFallback()) {
        dispatchPso = pso_->stockWarpFallback();
    }
    out.pipeline = dispatchPso->pipeline();
    out.layout = dispatchPso->layout();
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
            if (r.arrayed && d.cudaArrayView) bv.image.imageView = d.cudaArrayView;
            bv.viewFormat = d.viewFormat;
            bv.viewType = d.viewType;
            bv.baseMip = d.baseMip;
            bv.baseLayer = d.baseLayer;
            bv.defaultSwizzle = d.defaultSwizzle;
            out.resources[count] = d.resource;
            break;
        case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
            if (d.kind != DescriptorKind::UavImage) { Fail("binding expects a texture UAV"); return false; }
            bv.isImage = true;
            bv.isUav = true;
            bv.image = d.image;
            if (r.arrayed && d.cudaArrayView) bv.image.imageView = d.cudaArrayView;
            bv.viewFormat = d.viewFormat;
            bv.viewType = d.viewType;
            bv.baseMip = d.baseMip;
            bv.baseLayer = d.baseLayer;
            bv.defaultSwizzle = d.defaultSwizzle;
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

// True: it's recorded, one way or the other
template <class Ordinary>
bool CommandList::WithAco(const SkippedDispatch& layer, Ordinary&& ordinary)
{
    AcoChain* const aco = device_->aco();
    if (withAco_ || !aco || !aco->Watches(layer.pso->tensorLayer())) return false;
    const AcoChain::Call call{*this, buffer_, *layer.pso, layer.tables, layer.constants, layer.constantMasks};
    auto recLock = device_->LockRecording();
    const auto settle = [this] {
        SettleSkipper();
        MarkSkipperUnknown();
        boundPipeline_ = VK_NULL_HANDLE;
        constantsDirty_ = 0xFFFFu;
    };
    settle();
    const bool done = aco->Before(call);
    settle();
    if (done) return true;
    withAco_ = true;
    ordinary();
    withAco_ = false;
    settle();
    aco->After(call);
    settle();
    return true;
}

void CommandList::EmitDispatch(const ResolvedDispatch& rd, bool forceState)
{
    if (!withAco_ && device_->aco() && rd.launch != 0u && rd.launch <= launches_.size() &&
        WithAco(launches_[rd.launch - 1u], [&] { EmitDispatch(rd, /*forceState=*/true); })) {
        CheckAndUpdateStaleOnDispatch(rd);
        return;
    }
    CheckColumnSplatConflictOnDispatch(rd);
    if (rd.launch != 0u && rd.launch <= launches_.size()) {
        const SkippedDispatch& s = launches_[rd.launch - 1u];
        if (Launch(*s.pso, s.tables, s.constants, s.constantMasks, s.x, s.y, s.z)) {
            CheckAndUpdateStaleOnDispatch(rd);
            return;
        }
    }
    std::vector<xvk_waits::Memory> touched;
    bool markUnknown = false;
    if (skipper_.on) {
        touched.reserve(rd.bindingCount);
        for (uint32_t i = 0; i < rd.bindingCount; ++i) {
            const BindingValue& bv = rd.bindings[i];
            if (bv.type == VK_DESCRIPTOR_TYPE_SAMPLER) continue;
            Resource* res = rd.resources[i];
            if (!res) { markUnknown = true; continue; }
            if (bv.isUav && res->isExternalImage()) { markUnknown = true; continue; }
            xvk_waits::Memory mem{};
            mem.handle = res->IsBuffer()
                ? uint64_t(reinterpret_cast<uintptr_t>(res->buffer()))
                : uint64_t(reinterpret_cast<uintptr_t>(res->image()));
            mem.heap = res->heap();
            mem.offset = res->heapOffset();
            mem.size = res->memorySize();
            mem.write = bv.isUav;
            touched.push_back(mem);
        }
        if (markUnknown || skipper_.Needed(touched))
            SettleSkipper();
    }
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
    if (rd.indirect)
        vk.vkCmdDispatchIndirect(buffer_, rd.indirect, rd.indirectOffset);
    else
        vk.vkCmdDispatch(buffer_, rd.x, rd.y, rd.z);
    if (skipper_.on) {
        if (markUnknown) MarkSkipperUnknown();
        else skipper_.Add(touched);
    }
    // It was resolved when it was asked for. Out of the window it is written only now, and a launch before it may have copied the old one since
    if (forceState)
        for (uint32_t i = 0; i < rd.bindingCount; ++i)
            if (rd.bindings[i].isUav && !rd.bindings[i].isImage && rd.resources[i]) rd.resources[i]->NoteWrite();
    CheckAndUpdateStaleOnDispatch(rd);
}

// A layer of the network by CUDA or by cooperative matrices, where that is on. False: its own shader has to run it
bool CommandList::Launch(PipelineState& pso, const std::array<const Descriptor*, 64>& tables, const std::array<std::array<uint32_t, 64>, 16>& constants,
                         const std::array<uint32_t, 16>& constantMasks, UINT x, UINT y, UINT z)
{
    SettleSkipper();
    MarkSkipperUnknown();
    const uint8_t layer = pso.tensorLayer();
    if (!device_->tensor().TryLaunch(*device_, buffer_, layer, tables[0], tables[1], constants[2].data(), constantMasks[2], x, y, z) &&
        !device_->coopmat().TryLaunch(*device_, buffer_, layer, pso, tables, constants, constantMasks, x, y, z))
        return false;
    MarkSkipperUnknown();
    boundPipeline_ = VK_NULL_HANDLE;
    return true;
}

// BarrierSkipper.h is Vulkan-free so it can be tested alone; its bits must be the real ones.
static_assert(xvk_waits::kWidenStageCompute == VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT &&
              xvk_waits::kWidenStageAllTransfer == VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT &&
              xvk_waits::kWidenAccessShaderStorageRead == VK_ACCESS_2_SHADER_STORAGE_READ_BIT &&
              xvk_waits::kWidenAccessShaderStorageWrite == VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT &&
              xvk_waits::kWidenAccessShaderSampledRead == VK_ACCESS_2_SHADER_SAMPLED_READ_BIT &&
              xvk_waits::kWidenAccessUniformRead == VK_ACCESS_2_UNIFORM_READ_BIT &&
              xvk_waits::kWidenAccessTransferRead == VK_ACCESS_2_TRANSFER_READ_BIT &&
              xvk_waits::kWidenAccessTransferWrite == VK_ACCESS_2_TRANSFER_WRITE_BIT);

void CommandList::MarkSkipperUnknown()
{
    skipper_.Unknown();
}

void CommandList::SettleSkipper(bool lockRecording)
{
    if (!hasPendingBarrier_) return;
    const VkMemoryBarrier2 out = pendingBarrier_;
    hasPendingBarrier_ = false;
    pendingBarrier_ = {VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    EmitBarrier(out, lockRecording, /*settle=*/true);
}

void CommandList::EmitBarrier(const VkMemoryBarrier2& memory, bool lockRecording, bool settle)
{
    constexpr VkPipelineStageFlags2 kComputeTransfer =
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
    const bool deferrable = !settle && skipper_.on && device_->passTimestamps() == nullptr &&
        ((memory.srcStageMask & ~kComputeTransfer) == 0) &&
        ((memory.dstStageMask & ~kComputeTransfer) == 0);
    if (deferrable && skipper_.Settled()) return;
    if (deferrable && skipper_.Defer()) {
        pendingBarrier_.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
        pendingBarrier_.srcStageMask |= memory.srcStageMask;
        pendingBarrier_.dstStageMask |= memory.dstStageMask;
        pendingBarrier_.srcAccessMask |= memory.srcAccessMask;
        pendingBarrier_.dstAccessMask |= memory.dstAccessMask;
        hasPendingBarrier_ = true;
        return;
    }
    VkMemoryBarrier2 out = memory;
    if (hasPendingBarrier_) {
        out.srcStageMask |= pendingBarrier_.srcStageMask;
        out.dstStageMask |= pendingBarrier_.dstStageMask;
        out.srcAccessMask |= pendingBarrier_.srcAccessMask;
        out.dstAccessMask |= pendingBarrier_.dstAccessMask;
        hasPendingBarrier_ = false;
        pendingBarrier_ = {VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    }
    if (skipper_.on) {
        const auto w = xvk_waits::WidenBarrierMasks({out.srcStageMask, out.dstStageMask, out.srcAccessMask, out.dstAccessMask});
        out.srcStageMask = w.srcStage;
        out.dstStageMask = w.dstStage;
        out.srcAccessMask = w.srcAccess;
        out.dstAccessMask = w.dstAccess;
    }
    auto recLock = lockRecording ? device_->LockRecording() : std::unique_lock<std::recursive_mutex>{};
    VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dependency.memoryBarrierCount = 1;
    dependency.pMemoryBarriers = &out;
    device_->vk().vkCmdPipelineBarrier2(buffer_, &dependency);
    if (skipper_.on) skipper_.Recorded();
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

namespace {
VulkanPolicy::OpticalResourceDesc MakeOpticalResourceDesc(const Resource* res,
    VkFormat viewFormat = VK_FORMAT_UNDEFINED,
    VkImageViewType viewType = VK_IMAGE_VIEW_TYPE_MAX_ENUM,
    uint32_t baseMip = 0, uint32_t baseLayer = 0, bool defaultSwizzle = true) noexcept
{
    VulkanPolicy::OpticalResourceDesc d{};
    if (!res) return d;
    if (res->IsBuffer()) {
        d.handle = res->buffer() ? reinterpret_cast<uint64_t>(res->buffer()) : reinterpret_cast<uint64_t>(res);
        d.isBuffer = true;
    } else {
        d.handle = res->image() ? reinterpret_cast<uint64_t>(res->image()) : reinterpret_cast<uint64_t>(res);
        d.isBuffer = false;
        d.width = static_cast<uint32_t>(res->desc().Width);
        d.height = res->desc().Height;
        d.vkFormat = static_cast<uint32_t>(viewFormat != VK_FORMAT_UNDEFINED ? viewFormat : res->imageFormat());
        d.viewType2d = (viewType == VK_IMAGE_VIEW_TYPE_2D);
        d.baseMip = baseMip;
        d.baseLayer = baseLayer;
        d.defaultSwizzle = defaultSwizzle;
        d.external = res->isExternalImage();
    }
    d.heap = res->heap() ? reinterpret_cast<uint64_t>(res->heap()) : 0ull;
    d.heapOffset = res->heapOffset();
    d.memorySize = res->memorySize();
    return d;
}

// Where XeFG's warp has the depth and the pattern that it dithers by: with model 16, one further
constexpr uint32_t OpticalDepthBinding(const VulkanPolicy::OpticalMode& mode) noexcept { return mode.model16 ? 6u : 5u; }
constexpr uint32_t OpticalNoiseBinding(const VulkanPolicy::OpticalMode& mode) noexcept { return mode.model16 ? 7u : 6u; }

template <class Rd>
int FindBindingIndex(const Rd& rd, uint32_t binding) noexcept
{
    for (uint32_t i = 0; i < rd.bindingCount; ++i) {
        if (rd.bindings[i].binding == binding) return static_cast<int>(i);
    }
    return -1;
}
} // namespace

void CommandList::ReleaseWindowRefs() noexcept
{
    auto releaseRes = [](Resource*& r) {
        if (r) { r->Release(); r = nullptr; }
    };
    if (optWin_.warpPso) { optWin_.warpPso->Release(); optWin_.warpPso = nullptr; }
    releaseRes(optWin_.flow);
    releaseRes(optWin_.frameA);
    releaseRes(optWin_.frameB);
    releaseRes(optWin_.motion);
    releaseRes(optWin_.noise);
    releaseRes(optWin_.splat);
    optWin_.splatIntact = false;
    for (int i = 0; i < 4; ++i) releaseRes(optWin_.u[i]);
    releaseRes(optWin_.map0);
    releaseRes(optWin_.map1);
    optWin_.hasMap = false;
    optWin_.warpW = 0;
    optWin_.warpH = 0;
    optWin_.writtenImages.clear();
}

void CommandList::DiscardWindow(const char* reason)
{
    if (!window_.IsOpen()) return;
    Log("optical_compose: discarding open window (%s, steps=%zu)", reason ? reason : "unknown", window_.Size());
    window_.Discard();
    ReleaseWindowRefs();
    device_->ClearActiveWindowList(this);
    device_->NoteOpticalFlush(reason ? reason : "discard");
    boundPipeline_ = VK_NULL_HANDLE;
    constantsDirty_ = 0xFFFFu;
}

void CommandList::FlushWindow(const char* reason)
{
    if (!window_.IsOpen()) return;
    struct FlushSink
    {
        CommandList* self;
        void EmitDispatch(const ResolvedDispatch& rd) { self->EmitDispatch(rd, /*forceState=*/true); }
        void EmitBarrier(const DeferredBarrier& b) { self->EmitBarrier(b.memory, b.lockRecording); }
    } sink{this};
    window_.Flush(sink);
    ReleaseWindowRefs();
    device_->ClearActiveWindowList(this);
    device_->NoteOpticalFlush(reason);
    boundPipeline_ = VK_NULL_HANDLE;
    constantsDirty_ = 0xFFFFu;
}

void CommandList::CheckAndUpdateStaleOnDispatch(const ResolvedDispatch& rd)
{
    if (!device_->IsOpticalComposeActive()) return;
    for (uint32_t i = 0; i < rd.bindingCount; ++i) {
        const auto& bv = rd.bindings[i];
        Resource* res = rd.resources[i];
        if (!bv.isImage || !res || res->IsBuffer() || !res->image()) continue;
        if (bv.isUav) {
            device_->ClearOpticalStaleImage(res->image());
        } else if (bv.type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE) {
            if (device_->IsOpticalStaleImage(res->image())) {
                device_->DisableOpticalCompose("stale_read", rd.programKey);
                return;
            }
        }
    }
}

void CommandList::ReleaseOpticalMapImages() noexcept
{
    if (flowMap_) { flowMap_->Release(); flowMap_ = nullptr; }
    if (opticalMap0_) { opticalMap0_->Release(); opticalMap0_ = nullptr; }
    if (opticalMap1_) { opticalMap1_->Release(); opticalMap1_ = nullptr; }
    opticalMapW_ = opticalMapH_ = 0;
}

Resource* CommandList::MakeStorageImage(uint32_t w, uint32_t h, DXGI_FORMAT format)
{
    D3D12_HEAP_PROPERTIES hp{};
    hp.Type = D3D12_HEAP_TYPE_DEFAULT;
    hp.CreationNodeMask = hp.VisibleNodeMask = 1;
    D3D12_RESOURCE_DESC d{};
    d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    d.Width = w;
    d.Height = h;
    d.DepthOrArraySize = 1;
    d.MipLevels = 1;
    d.Format = format;
    d.SampleDesc = {1, 0};
    d.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
    d.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    ID3D12Resource* raw = nullptr;
    if (FAILED(device_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&raw))) || !raw)
        return nullptr;
    return Own<Resource>(raw);
}

// For SharperEdge.h: a texture like the one of XeFG's thresholds, with the lowest one everywhere
Resource* CommandList::EdgeSteps()
{
    if (!edgeSteps_ && (edgeSteps_ = MakeStorageImage(32u, 32u, DXGI_FORMAT_R32_FLOAT)) != nullptr)
        device_->InitializeResource(edgeSteps_->image(), VK_IMAGE_ASPECT_COLOR_BIT, VK_NULL_HANDLE, SharperEdge::kLeast);
    return edgeSteps_;
}

// For what the GPU tells the CPU. It stays mapped
Resource* CommandList::MakeReadbackBuffer(uint64_t bytes)
{
    D3D12_HEAP_PROPERTIES hp{};
    hp.Type = D3D12_HEAP_TYPE_READBACK;
    hp.CreationNodeMask = hp.VisibleNodeMask = 1;
    D3D12_RESOURCE_DESC d{};
    d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    d.Width = bytes;
    d.Height = d.DepthOrArraySize = d.MipLevels = 1;
    d.Format = DXGI_FORMAT_UNKNOWN;
    d.SampleDesc = {1, 0};
    d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    auto* buffer = new Resource(device_, d, hp, D3D12_HEAP_FLAG_NONE);
    if (SUCCEEDED(buffer->Init(nullptr, 0))) return buffer;
    buffer->Release();
    return nullptr;
}

Resource* CommandList::MakeStorageBuffer(uint64_t bytes, bool indirect)
{
    D3D12_HEAP_PROPERTIES hp{};
    hp.Type = D3D12_HEAP_TYPE_DEFAULT;
    hp.CreationNodeMask = hp.VisibleNodeMask = 1;
    D3D12_RESOURCE_DESC d{};
    d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    d.Width = bytes;
    d.Height = 1;
    d.DepthOrArraySize = 1;
    d.MipLevels = 1;
    d.Format = DXGI_FORMAT_UNKNOWN;
    d.SampleDesc = {1, 0};
    d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    d.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    auto* buffer = new Resource(device_, d, hp, D3D12_HEAP_FLAG_NONE);
    if (indirect) buffer->AllowIndirect();
    if (SUCCEEDED(buffer->Init(nullptr, 0))) return buffer;
    buffer->Release();
    return nullptr;
}

// Model 16's flow, for DeltaFlowMap to write. Before a window opens, as the map's images: making one flushes it
bool CommandList::EnsureFlowMap(uint64_t bytes)
{
    if (flowMap_ && flowMap_->size() >= bytes) return true;
    Resource* made = MakeStorageBuffer(bytes);
    if (!made) return false;
    if (flowMap_) flowMap_->Release();
    flowMap_ = made;
    return true;
}

void CommandList::ReleaseHudImages() noexcept
{
    const auto release = [](Resource*& r) { if (r) { r->Release(); r = nullptr; } };
    for (uint32_t i = 0; i < 2u; ++i) {
        release(hud_.masks[i]);
        release(hud_.wides[i]);
        release(hud_.ways[i]);
        release(hud_.layers[i]);
    }
    release(hud_.scenes);
    release(hud_.tiles);
    release(hud_.lists);
    for (uint32_t i = 0; i < 2u; ++i) {
        release(hud_.bareTiles[i]);
        release(hud_.smalls[i]);
        release(hud_.sways[i]);
    }
    for (uint32_t i = 0; i < 2u; ++i) {
        release(hud_.mades[i]);
        release(hud_.madeTiles[i]);
        release(hud_.madeSmalls[i]);
    }
    release(hud_.madeLists);
    release(hud_.counts);
    hud_.counted = nullptr;
    hud_.w = hud_.h = 0;
    hud_.pair = hud_.barePair = hud_.madePair = 0; // nothing in the next ones yet
    hud_.made = false;
}

// How this pair of real frames finds the interface, by the game's pictures without it or by itself, and Cleaner UI's images for that and an
// output of w x h. canMake: with a picture without it that is made here, where the game gives none. Before a window opens, as the map's: making one
// flushes it
bool CommandList::EnsureHudImages(uint32_t w, uint32_t h, uint32_t pair, bool canMake)
{
    if (hud_.failed) return false;
    if (hud_.w != w || hud_.h != h) ReleaseHudImages();
    const uint32_t tilesX = VulkanPolicy::DeltaHudGroups(w, 16u), tilesY = VulkanPolicy::DeltaHudGroups(h, 16u);
    const auto make = [&](Resource*& r, uint32_t pixels, DXGI_FORMAT format) {
        r = MakeStorageImage(VulkanPolicy::DeltaHudGroups(w, pixels), VulkanPolicy::DeltaHudGroups(h, pixels), format);
        return r != nullptr;
    };
    bool ok = true;
    if (!hud_.lists) {
        hud_.lists = MakeStorageBuffer(VulkanPolicy::DeltaHudListsBytes(w, h), /*indirect=*/true);
        ok = hud_.lists != nullptr;
        hud_.w = w;
        hud_.h = h;
    }
    const auto whole = [&](const Resource* image) { return image && image->image() && image->desc().Width == w && image->desc().Height == h; };
    const bool given = device_->IsCleanerUiByImageReady() && whole(device_->CleanerUiImage(0)) && whole(device_->CleanerUiImage(1));
    if (ok && given && !hud_.counts) {
        for (uint32_t i = 0; i < 2u && ok; ++i)
            ok = make(hud_.bareTiles[i], 16u, DXGI_FORMAT_R8G8_UNORM) && make(hud_.smalls[i], 4u, DXGI_FORMAT_R8_UNORM) &&
                 make(hud_.sways[i], 16u, DXGI_FORMAT_R16G16B16A16_FLOAT);
        if (ok) {
            void* mapped = nullptr;
            hud_.counts = MakeReadbackBuffer(VulkanPolicy::kHudBareCounts * sizeof(uint32_t));
            ok = hud_.counts && SUCCEEDED(hud_.counts->Map(0, nullptr, &mapped));
            hud_.counted = static_cast<const volatile uint32_t*>(mapped);
        }
    }
    const bool byAlpha = given && device_->IsCleanerUiByAlpha();
    const bool grained = given && device_->IsCleanerUiGrained();
    if (given && (std::exchange(hud_.watchedByAlpha, byAlpha) != byAlpha) | (std::exchange(hud_.watchedGrained, grained) != grained)) hud_.watch.Restart();
    if (ok && given && hud_.watched != pair) {
        hud_.watched = pair;
        const auto& watch = hud_.watch;
        if (hud_.watch.Pair(hud_.counted, tilesX * tilesY, /*matched=*/false, !byAlpha && device_->IsCleanerUiAlone(), pair) && (!watch.Refused() || std::has_single_bit(watch.Refusals())))
            Log("cleaner_ui_image {\"state\":\"%s\",\"differs\":%u,\"as_frame_before\":%u,\"as_frame_after\":%u,\"with_the_scene\":%u}",
                HudTier::CleanerUiByName(byAlpha ? watch.ByAlpha() : watch.By()), watch.Share(), watch.Late(), watch.Early(), watch.Along());
    }
    // Where the game's picture is the only way, looking at one that wasn't of use goes the same way as using it: nothing is cleaned by it
    // By the shown one's alpha it's the other way around: until it's known to be of use, the interface is found without it
    const bool alone = !byAlpha && device_->IsCleanerUiAlone();
    hud_.byImage = ok && given && (byAlpha ? hud_.watch.Use() && hud_.watch.Known() : hud_.watch.Use() || (alone && hud_.watch.Look()));
    hud_.byAlpha = byAlpha && hud_.byImage;
    hud_.nothing = ok && alone && !hud_.byImage;
    hud_.by = hud_.nothing || (alone && !hud_.watch.Use()) ? HudTier::CleanerUiBy::HudlessTurnedDown :
        ok && byAlpha ? hud_.watch.ByAlpha() : ok && given ? hud_.watch.By() : HudTier::CleanerUiBy::Itself;
    hud_.look = ok && given && !hud_.byImage && (hud_.watch.Look() || (byAlpha && hud_.watch.Use()));
    if (ok && !hud_.byImage && !hud_.nothing && !hud_.scenes) {
        for (uint32_t i = 0; i < 2u && ok; ++i)
            ok = make(hud_.masks[i], 2u, DXGI_FORMAT_R8G8_UNORM) && make(hud_.wides[i], 4u, DXGI_FORMAT_R8G8_UNORM) &&
                 make(hud_.ways[i], 16u, DXGI_FORMAT_R8G8_UNORM) && make(hud_.layers[i], 1u, DXGI_FORMAT_R16G16B16A16_FLOAT);
        ok = ok && make(hud_.tiles, 16u, DXGI_FORMAT_R8_UNORM) && make(hud_.scenes, 1u, DXGI_FORMAT_R32_UINT);
    }
    if (ok && canMake && hud_.scenes && !hud_.madeLists) {
        // The frames as whole numbers, which every GPU can write: a pass reads what it writes. The others see them as RGB10A2
        for (uint32_t i = 0; i < 2u && ok; ++i)
            ok = make(hud_.mades[i], 1u, DXGI_FORMAT_R32_UINT) && make(hud_.madeTiles[i], 16u, DXGI_FORMAT_R8G8_UNORM) &&
                 make(hud_.madeSmalls[i], 4u, DXGI_FORMAT_R8_UNORM);
        if (ok) hud_.madeLists = MakeStorageBuffer(VulkanPolicy::DeltaHudListsBytes(w, h, false), /*indirect=*/true);
        ok = hud_.madeLists != nullptr;
    }
    hud_.made = ok && canMake && !hud_.byImage && !hud_.nothing;
    if (!ok) {
        Log("sharp_hud: no memory for Cleaner UI's images (%ux%u)", w, h);
        ReleaseHudImages();
        hud_.failed = true;
    }
    return ok;
}

// What the GPU has counted by now, for the CPU, which reads it some frames later
void CommandList::CopyHudCounts()
{
    SettleSkipper();
    const VkBufferCopy counts{VulkanPolicy::DeltaHudCountsAt(hud_.w, hud_.h), 0, VulkanPolicy::kHudBareCounts * sizeof(uint32_t)};
    device_->vk().vkCmdCopyBuffer(buffer_, hud_.lists->buffer(), hud_.counts->buffer(), 1, &counts);
    MarkSkipperUnknown();
}

// How each list of tiles starts. The layer's pass and the compositions take their groups from them
void CommandList::ResetHudLists()
{
    SettleSkipper();
    uint32_t start[VulkanPolicy::kHudLists][4];
    for (auto& list : start) memcpy(list, VulkanPolicy::kHudListStart, sizeof(list));
    device_->vk().vkCmdUpdateBuffer(buffer_, hud_.lists->buffer(), 0, sizeof(start), start);
    if (hud_.made) device_->vk().vkCmdUpdateBuffer(buffer_, hud_.madeLists->buffer(), 0, sizeof(start), start);
    MarkSkipperUnknown();
    // DeltaHudBare fills them before the next barrier of the window's
    VkMemoryBarrier2 written{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    written.srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
    written.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    written.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    written.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    EmitBarrier(written, false, /*settle=*/true);
}

bool CommandList::EnsureOpticalMapImages(uint32_t mW, uint32_t mH, Resource*& outMap0, Resource*& outMap1)
{
    outMap0 = nullptr;
    outMap1 = nullptr;
    if (!device_->IsOpticalMapEnabled()) return false;
    const uint32_t needW = mW + 2u;
    const uint32_t needH = mH + 2u;
    if (opticalMap0_ && opticalMap1_ && opticalMapW_ >= needW && opticalMapH_ >= needH) {
        outMap0 = opticalMap0_;
        outMap1 = opticalMap1_;
        return true;
    }
    const uint32_t newW = std::max(opticalMapW_, needW);
    const uint32_t newH = std::max(opticalMapH_, needH);

    Resource* img0 = MakeStorageImage(newW, newH, DXGI_FORMAT_R32_UINT);
    Resource* img1 = img0 ? MakeStorageImage(newW, newH, DXGI_FORMAT_R32G32_UINT) : nullptr;
    if (!img0 || !img1) {
        if (img0) img0->Release();
        if (img1) img1->Release();
        device_->MarkOpticalMapFailed();
        return false;
    }
    ReleaseOpticalMapImages();
    opticalMap0_ = img0;
    opticalMap1_ = img1;
    opticalMapW_ = newW;
    opticalMapH_ = newH;
    outMap0 = opticalMap0_;
    outMap1 = opticalMap1_;
    return true;
}

bool CommandList::TryOpenOpticalWindow(const ResolvedDispatch& rd)
{
    if (device_->IsOpticalComposeSuspended() || device_->IsDeltaWarpSuspended())
        return false;
    auto* variants = pso_->opticalVariants();
    if (!variants || !(variants->mode.Base() ? variants->motionWarp.valid() : variants->mapWarp.valid())) return false;
    const auto& mode = variants->mode;
    const int images = VulkanPolicy::OpticalWarpImages(mode.packed);

    const int iFlow = FindBindingIndex(rd, 0);
    const int iFrameA = FindBindingIndex(rd, 2);
    const int iFrameB = FindBindingIndex(rd, 3);
    const int iMv = FindBindingIndex(rd, 4);
    const int iDepth = FindBindingIndex(rd, OpticalDepthBinding(mode));
    const int iNoise = FindBindingIndex(rd, OpticalNoiseBinding(mode));
    const int iProj = FindBindingIndex(rd, 8);
    const int iU0 = FindBindingIndex(rd, 64);
    const int iU[4] = {
        FindBindingIndex(rd, 65),
        FindBindingIndex(rd, 66),
        FindBindingIndex(rd, 67),
        images > 3 ? FindBindingIndex(rd, 68) : -1,
    };
    const int iS0 = FindBindingIndex(rd, 192);
    if (iFlow < 0 || iFrameA < 0 || iFrameB < 0 || iU0 < 0 || iS0 < 0 ||
        iU[0] < 0 || iU[1] < 0 || iU[2] < 0 || (iU[3] < 0 && images > 3)) {
        device_->LogOpticalSkipOnce("warp", "missing_binding");
        return false;
    }

    auto descOf = [&](int idx) -> VulkanPolicy::OpticalResourceDesc {
        if (idx < 0) return {};
        const auto& bv = rd.bindings[idx];
        return MakeOpticalResourceDesc(rd.resources[idx], bv.viewFormat, bv.viewType,
                                       bv.baseMip, bv.baseLayer, bv.defaultSwizzle);
    };

    VulkanPolicy::OpticalWarpInputs win{};
    win.x = rd.x; win.y = rd.y; win.z = rd.z;
    win.w = rd.push.data();
    win.pushWords = rd.pushBytes / 4u;
    win.flow = descOf(iFlow);
    win.frameA = descOf(iFrameA);
    win.frameB = descOf(iFrameB);
    win.u0 = descOf(iU0);
    for (int i = 0; i < 4; ++i) win.u[i] = descOf(iU[i]);
    win.anySize = true;
    win.packed = mode.packed;

    const auto warpCheck = VulkanPolicy::CheckOpticalWarp(win);
    if (!warpCheck.ok) {
        device_->LogOpticalSkipOnce("warp", warpCheck.reason);
        return false;
    }

    // Check optional motion map path and allocate map images BEFORE opening the window (W1c-B §4).
    bool useMap = false;
    Resource* map0 = nullptr;
    Resource* map1 = nullptr;
    VkDescriptorImageInfo map0Srv{}, map1Srv{}, map0Uav{}, map1Uav{}, stepsSrv{};
    const bool mapPipelinesReady = device_->IsOpticalMapEnabled() &&
        variants->motionMap.valid() && variants->mapWarp.valid() &&
        variants->mapWarpHdr.valid() && variants->mapClampSampler != VK_NULL_HANDLE;

    VulkanPolicy::OpticalMotionMapInputs minp{};
    uint32_t warpWords[51];
    VulkanPolicy::OpticalWarpWords(rd.push.data(), mode.full, warpWords, mode.model16);
    minp.w = warpWords;
    minp.pushWords = rd.pushBytes / 4u;
    minp.pipelinesReady = mapPipelinesReady;
    minp.mapImagesReady = true; // checked after EnsureOpticalMapImages
    minp.motion = descOf(iMv);
    minp.depth = descOf(iDepth);
    minp.noise = descOf(iNoise);
    minp.proj = descOf(iProj);
    minp.fullMotion = mode.full;

    const auto mapPreCheck = VulkanPolicy::CheckMotionMap(minp);
    if (mapPreCheck.ok) {
        if (EnsureOpticalMapImages(rd.push[12], rd.push[13], map0, map1) && map0 && map1) {
            VkImageView m0s = map0->View(VK_FORMAT_R32_UINT, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1, VK_IMAGE_USAGE_SAMPLED_BIT);
            VkImageView m0u = map0->View(VK_FORMAT_R32_UINT, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1, VK_IMAGE_USAGE_STORAGE_BIT);
            VkImageView m1s = map1->View(VK_FORMAT_R32G32_UINT, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1, VK_IMAGE_USAGE_SAMPLED_BIT);
            VkImageView m1u = map1->View(VK_FORMAT_R32G32_UINT, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1, VK_IMAGE_USAGE_STORAGE_BIT);
            if (m0s && m0u && m1s && m1u) {
                map0Srv = {VK_NULL_HANDLE, m0s, VK_IMAGE_LAYOUT_GENERAL};
                map0Uav = {VK_NULL_HANDLE, m0u, VK_IMAGE_LAYOUT_GENERAL};
                map1Srv = {VK_NULL_HANDLE, m1s, VK_IMAGE_LAYOUT_GENERAL};
                map1Uav = {VK_NULL_HANDLE, m1u, VK_IMAGE_LAYOUT_GENERAL};
                useMap = true;
                if (Resource* steps = SharperEdge::Word() != 0u ? EdgeSteps() : nullptr)
                    stepsSrv = {VK_NULL_HANDLE, steps->View(VK_FORMAT_R32_SFLOAT, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1, VK_IMAGE_USAGE_SAMPLED_BIT), VK_IMAGE_LAYOUT_GENERAL};
            } else {
                device_->MarkOpticalMapFailed();
                device_->LogOpticalSkipOnce("map", "map_view_failed");
            }
        } else {
            device_->LogOpticalSkipOnce("map", "no_map_images");
        }
    } else {
        device_->LogOpticalSkipOnce("map", mapPreCheck.reason);
    }
    if (useMap && mode.model16) {
        // Its flow is worked out in a pass of its own, from two buffers
        const int iMoved = FindBindingIndex(rd, 9);
        const uint64_t bytes = VulkanPolicy::FlowMapBytes(warpWords[36], warpWords[37]);
        const char* const reason = iMoved < 0 || rd.bindings[iMoved].isImage || !rd.resources[iMoved] ? "missing_binding" :
            !VulkanPolicy::FlowMapGridAllowed(warpWords[36], warpWords[37]) || rd.bindings[iMoved].buffer.range < bytes ? "flow_size" :
            !EnsureFlowMap(bytes) ? "no_memory" : nullptr;
        if (reason) {
            device_->LogOpticalSkipOnce("flow", reason);
            return false;
        }
    }
    if (!useMap && !mode.Base()) return false; // XeFG's own passes, which store what the composition needs

    // Cleaner UI's images as well: without them the composition goes without it
    if (useMap && device_->CleanerUiPair() != 0u && device_->IsCleanerUiReady())
        EnsureHudImages(rd.push[38], rd.push[39], device_->CleanerUiPair(), device_->IsCleanerUiMade());

    if (!window_.Open(rd)) return false;

    launches_.clear();
    optWin_.warpPso = pso_;
    optWin_.warpPso->AddRef();
    optWin_.hasMap = useMap;
    optWin_.mode = mode;
    optWin_.warpW = rd.push[38];
    optWin_.warpH = rd.push[39];
    optWin_.flow = rd.resources[iFlow]; optWin_.flow->AddRef();
    optWin_.frameA = rd.resources[iFrameA]; optWin_.frameA->AddRef();
    optWin_.frameB = rd.resources[iFrameB]; optWin_.frameB->AddRef();
    optWin_.flowDesc = win.flow;
    optWin_.frameADesc = win.frameA;
    optWin_.frameBDesc = win.frameB;
    for (int i = 0; i < images; ++i) {
        optWin_.u[i] = rd.resources[iU[i]];
        optWin_.u[i]->AddRef();
        optWin_.uDesc[i] = win.u[i];
    }
    if (useMap) {
        optWin_.motion = rd.resources[iMv]; optWin_.motion->AddRef();
        optWin_.noise = rd.resources[iNoise]; optWin_.noise->AddRef();
        optWin_.motionDesc = minp.motion;
        optWin_.noiseDesc = minp.noise;
        optWin_.map0 = map0; optWin_.map0->AddRef();
        optWin_.map1 = map1; optWin_.map1->AddRef();
        optWin_.map0Desc = MakeOpticalResourceDesc(map0);
        optWin_.map1Desc = MakeOpticalResourceDesc(map1);
        optWin_.map0Srv = map0Srv;
        optWin_.map1Srv = map1Srv;
        optWin_.map0Uav = map0Uav;
        optWin_.map1Uav = map1Uav;
        optWin_.stepsSrv = stepsSrv;
    }
    optWin_.writtenImages.clear();
    if (const int iSplat = FindBindingIndex(rd, 8); useMap && iSplat >= 0 && rd.resources[iSplat]) {
        optWin_.splat = rd.resources[iSplat]; optWin_.splat->AddRef();
        optWin_.splatIntact = true;
    }
    device_->SetActiveWindowList(this);
    return true;
}

bool CommandList::CheckWindowDispatchConflict(const ResolvedDispatch& rd)
{
    for (uint32_t i = 0; i < rd.bindingCount; ++i) {
        const auto& bv = rd.bindings[i];
        if (bv.type == VK_DESCRIPTOR_TYPE_SAMPLER) continue;
        Resource* res = rd.resources[i];
        if (!res) {
            FlushWindow("conflict_unknown");
            return true;
        }
        // Any access to u1..u4
        for (int u = 0; u < 4; ++u) {
            if (Overlaps(res, optWin_.u[u])) {
                FlushWindow("conflict_warp_image");
                return true;
            }
        }
        // Any access to map images
        if (optWin_.hasMap && (Overlaps(res, optWin_.map0) || Overlaps(res, optWin_.map1))) {
            FlushWindow("conflict_unknown");
            return true;
        }
        // UAV writes to flow, frameA, frameB
        if (bv.isUav) {
            // Of model 16's flow the composition reads what DeltaFlowMap made of it, which is before all of this
            if ((!optWin_.mode.model16 && Overlaps(res, optWin_.flow)) || Overlaps(res, optWin_.frameA) || Overlaps(res, optWin_.frameB)) {
                FlushWindow("conflict_source");
                return true;
            }
            // Only Sharper motion's composition reads the splat that late
            if (optWin_.splatIntact && Overlaps(res, optWin_.splat)) optWin_.splatIntact = false;
            // UAV writes to motion or noise: drop map path, keep window open (W1c-B §5.2)
            if (optWin_.hasMap && (Overlaps(res, optWin_.motion) || Overlaps(res, optWin_.noise))) {
                optWin_.hasMap = false;
            }
        }
    }
    return false;
}

void CommandList::ReleaseSavedColumnSplat() noexcept
{
    if (!savedColSplat_.valid) return;
    if (savedColSplat_.pso) savedColSplat_.pso->Release();
    for (uint32_t i = 0; i < savedColSplat_.origRd.bindingCount; ++i) {
        if (savedColSplat_.origRd.resources[i])
            savedColSplat_.origRd.resources[i]->Release();
    }
    savedColSplat_ = {};
}

bool CommandList::TryColumnSplat(const ResolvedDispatch& rd)
{
    int splatIdx = -1;
    Resource* splatRes = nullptr;
    Resource* motionRes = nullptr;
    Resource* depthRes = nullptr;
    for (uint32_t i = 0; i < rd.bindingCount; ++i) {
        const auto& bv = rd.bindings[i];
        if (bv.binding == 64u && !bv.isImage && bv.isUav) {
            splatIdx = static_cast<int>(i);
            splatRes = rd.resources[i];
        } else if (bv.binding == 0u) {
            motionRes = rd.resources[i];
        } else if (bv.binding == 1u) {
            depthRes = rd.resources[i];
        }
    }

    const auto* sv = pso_ ? pso_->opticalVariants() : nullptr;
    const bool progReady = sv && sv->columnSplat.valid() && device_->IsColumnSplatMapReady();

    xvk_columns::SplatCheckInput in{};
    in.enabled = device_->IsColumnSplatEnabled();
    in.suspended = device_->IsColumnSplatSuspended() || device_->IsOpticalComposeSuspended() || device_->IsDeltaWarpSuspended();
    in.opticalActive = device_->IsOpticalComposeActive() && device_->IsOpticalMapEnabled();
    in.programReady = progReady && splatIdx >= 0 && splatRes && splatRes->IsBuffer() &&
                      rd.bindings[splatIdx].buffer.buffer != VK_NULL_HANDLE;
    in.undoneStreak = device_->ColumnSplatUndoneStreak();
    in.mapped = device_->IsColumnSplatMapped();
    in.pushWords = rd.pushBytes / 4u;
    if (in.pushWords >= 4u) {
        in.inW = rd.push[0];
        in.inH = rd.push[1];
        in.outW = rd.push[2];
        in.outH = rd.push[3];
    }
    if (splatIdx >= 0) {
        const auto& bi = rd.bindings[splatIdx].buffer;
        in.key = {uint64_t(reinterpret_cast<uintptr_t>(bi.buffer)), bi.offset};
        in.clearedBytes = colTracker_.ClearedBytesFor(in.key);
    }
    in.groupX = rd.x;
    in.groupY = rd.y;
    in.groupZ = rd.z;
    in.windowOpen = window_.IsOpen();

    const auto dec = device_->CheckColumnSplat(in);
    if (!dec.ok) {
        device_->NoteColumnSplatStock(dec.reason);
        return false;
    }

    if (colTracker_.state != xvk_columns::ListState::Idle && !DropConsumedColumns())
        UndoColumns("second_splat");

    ResolvedDispatch repl = rd;
    repl.pipeline = sv->columnSplat.pipeline;
    repl.layout = sv->columnSplat.layout;
    repl.x = (in.outW + 15u) / 16u;
    repl.y = (in.outH + 7u) / 8u;
    repl.z = 1u;
    repl.constantsParameter = -1;
    repl.splatLayout = xvk_columns::SplatLayout::Columns;
    repl.bindings[splatIdx].buffer.range = xvk_columns::ColumnBytes(in.outW, in.outH);

    ReleaseSavedColumnSplat();
    savedColSplat_.valid = true;
    savedColSplat_.pso = pso_;
    if (savedColSplat_.pso) savedColSplat_.pso->AddRef();
    savedColSplat_.origRd = rd;
    for (uint32_t i = 0; i < rd.bindingCount; ++i) {
        if (rd.resources[i]) rd.resources[i]->AddRef();
    }
    savedColSplat_.splatRes = splatRes;
    savedColSplat_.motionRes = motionRes;
    savedColSplat_.depthRes = depthRes;
    savedColSplat_.w = in.outW;
    savedColSplat_.h = in.outH;

    EmitDispatch(repl, /*forceState=*/true);
    colTracker_.OnColumnSplatEmitted(in.key, in.outW, in.outH);
    device_->NoteColumnSplatEmitted(in.outW, in.outH);
    return true;
}

// The motion map has read the columns and nothing reads XeFG's splat after it: no need to put XeFG's back when the list
// moves on to another splat, or when the memory goes to another resource. Writing there would even destroy what the
// new owner holds. The buffer stays marked: a reader that comes after all turns the feature off.
bool CommandList::DropConsumedColumns() noexcept
{
    xvk_columns::BufferKey dropped{};
    if (!colTracker_.DropConsumed(&dropped)) return false;
    device_->MarkDeviceColumnarBuffer(reinterpret_cast<VkBuffer>(uintptr_t(dropped.buffer)));
    ReleaseSavedColumnSplat();
    return true;
}

void CommandList::UndoColumns(const char* reason)
{
    if (!savedColSplat_.valid || colTracker_.state == xvk_columns::ListState::Idle || !savedColSplat_.splatRes) {
        colTracker_.BeginUndo();
        ReleaseSavedColumnSplat();
        return;
    }

    const ResolvedDispatch origRd = savedColSplat_.origRd;
    const VkBuffer buf = savedColSplat_.splatRes->buffer();
    const uint64_t offset = colTracker_.activeKey.offset;
    const uint64_t colBytes = colTracker_.activeColBytes;

    // §3.4: Transition state to Idle BEFORE EmitDispatch to prevent recursive undo.
    colTracker_.BeginUndo();

    SettleSkipper();
    const auto& vk = device_->vk();
    auto emitRawBarrier = [&](VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess,
                              VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess) {
        VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        mb.srcStageMask = srcStage;
        mb.srcAccessMask = srcAccess;
        mb.dstStageMask = dstStage;
        mb.dstAccessMask = dstAccess;
        EmitBarrier(mb, /*lockRecording=*/false, /*settle=*/true);
    };

    emitRawBarrier(
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
        VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT);

    vk.vkCmdFillBuffer(buffer_, buf, offset, colBytes, 0u);

    emitRawBarrier(
        VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
        VK_ACCESS_2_TRANSFER_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

    EmitDispatch(origRd, /*forceState=*/true);

    emitRawBarrier(
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
        VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
        VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT);

    MarkSkipperUnknown();
    boundPipeline_ = VK_NULL_HANDLE;
    constantsDirty_ = 0xFFFFu;
    device_->ClearDeviceColumnarBuffer(buf);
    ReleaseSavedColumnSplat();
    device_->NoteColumnSplatUndone(reason);
}

void CommandList::CheckColumnSplatConflictOnDispatch(const ResolvedDispatch& rd)
{
    for (uint32_t i = 0; i < rd.bindingCount; ++i) {
        const auto& bv = rd.bindings[i];
        if (bv.type == VK_DESCRIPTOR_TYPE_SAMPLER) continue;
        Resource* res = rd.resources[i];
        if (!res) continue;

        if (res->IsBuffer() && res->buffer()) {
            const uint64_t bufHandle = uint64_t(reinterpret_cast<uintptr_t>(res->buffer()));
            if (device_->IsDeviceColumnarBuffer(res->buffer())) {
                device_->DisableColumnSplatStaleRead();
                device_->ClearDeviceColumnarBuffer(res->buffer());
            }
            if (colTracker_.state != xvk_columns::ListState::Idle) {
                const bool sameBuffer =
                    res == savedColSplat_.splatRes || bufHandle == colTracker_.activeKey.buffer;
                if (sameBuffer && rd.splatLayout != xvk_columns::SplatLayout::Columns) {
                    UndoColumns("other_reader");
                    return;
                }
            }
            if (bv.isUav && rd.splatLayout != xvk_columns::SplatLayout::Columns) {
                colTracker_.InvalidateClear(bufHandle);
            }
        }

        // Another resource in the same memory
        if (colTracker_.state != xvk_columns::ListState::Idle && res != savedColSplat_.splatRes &&
            !(res->IsBuffer() && res->buffer() == savedColSplat_.splatRes->buffer()) &&
            Overlaps(res, savedColSplat_.splatRes)) {
            if (!DropConsumedColumns()) UndoColumns("other_reader");
            return;
        }

        if (colTracker_.state == xvk_columns::ListState::Columnar && bv.isUav) {
            if ((savedColSplat_.motionRes && (res == savedColSplat_.motionRes || Overlaps(res, savedColSplat_.motionRes))) ||
                (savedColSplat_.depthRes && (res == savedColSplat_.depthRes || Overlaps(res, savedColSplat_.depthRes)))) {
                UndoColumns("input_overwrite");
                return;
            }
        }
    }
}

void CommandList::CheckColumnSplatConflictOnResource(Resource* res, const char* reason)
{
    if (!res) return;
    if (res->IsBuffer() && res->buffer() && device_->IsDeviceColumnarBuffer(res->buffer())) {
        device_->DisableColumnSplatStaleRead();
        device_->ClearDeviceColumnarBuffer(res->buffer());
    }
    if (colTracker_.state == xvk_columns::ListState::Idle) return;
    const bool sameBuffer =
        res == savedColSplat_.splatRes ||
        (res->IsBuffer() && uint64_t(reinterpret_cast<uintptr_t>(res->buffer())) == colTracker_.activeKey.buffer);
    if (sameBuffer || (Overlaps(res, savedColSplat_.splatRes) && !DropConsumedColumns())) {
        UndoColumns(reason ? reason : "copy");
    }
}

void CommandList::CheckColumnSplatConflictOnPsoTables(const char* reason)
{
    if (!pso_) return;
    for (const auto& range : pso_->ranges()) {
        if (const auto* table = tables_[range.parameter]) {
            if (Resource* res = table[range.offset].resource)
                CheckColumnSplatConflictOnResource(res, reason);
        }
    }
    for (const auto& root : pso_->rootDescriptors()) {
        if (const uint64_t va = rootVa_[root.parameter]) {
            uint64_t off = 0;
            if (Resource* res = device_->ResolveVa(va, off))
                CheckColumnSplatConflictOnResource(res, reason);
        }
    }
}

// A dispatch of pipe with what its set has, out of pool
bool CommandList::FillFrom(ResolvedDispatch& dst, const PipelineState::OpticalPipeline& pipe, const ResolvedDispatch& pool)
{
    if (!pipe.valid() || !pipe.program || pipe.program->bindings.size() > dst.bindings.size()) return false;
    dst.pipeline = pipe.pipeline;
    dst.layout = pipe.layout;
    dst.pushBytes = pipe.pushConstantBytes;
    dst.constantsParameter = -1;
    dst.bindingCount = 0;
    for (const auto& b : pipe.program->bindings) {
        const int idx = FindBindingIndex(pool, b.binding);
        if (idx < 0 || pool.bindings[idx].type != b.type) return false;
        dst.bindings[dst.bindingCount] = pool.bindings[idx];
        dst.resources[dst.bindingCount] = pool.resources[idx];
        ++dst.bindingCount;
    }
    return true;
}

// Cleaner UI's passes and compositions for this frame (Delta-FG's OpticalDispatch, DeltaOptical.inl, and the ones by the game's pictures
// without interface of xefg-FakeMichau-tuned-by-Valarck, TunedOptical.inl), into hud_.passes. pool: what the compositions read, which gets
// Cleaner UI's own. composition: the one by quads that this frame would have without, for its constants. firstOfPair, firstByImage: whether
// the pair's own passes are still to be done, those that find the interface by themselves and those that find it by the pictures
bool CommandList::PrepareCleanerUi(ResolvedDispatch& pool, const PipelineState::OpticalVariants& variants, const PipelineState::OpticalPipeline& plain,
                                   const PipelineState::OpticalPipeline& masked, const ResolvedDispatch& composition, bool firstOfPair, bool firstByImage)
{
    using namespace VulkanPolicy;
    const uint32_t w = optWin_.warpW, h = optWin_.warpH;
    if (!hud_.lists || hud_.w != w || hud_.h != h || !(hud_.byImage ? hud_.counts : hud_.scenes) || (hud_.made && !hud_.madeLists)) return false;
    const uint32_t pair = device_->CleanerUiPair();
    const uint32_t now = firstOfPair ? hud_.current ^ 1u : hud_.current, before = now ^ 1u;
    const uint32_t bareNow = firstByImage ? hud_.bareCurrent ^ 1u : hud_.bareCurrent, bareBefore = bareNow ^ 1u;

    const auto addImage = [&](ResolvedDispatch& to, uint32_t binding, Resource* res, VkFormat format, bool write) {
        const VkImageView view = res->View(format, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1,
                                           write ? VK_IMAGE_USAGE_STORAGE_BIT : VK_IMAGE_USAGE_SAMPLED_BIT);
        if (!view || to.bindingCount >= to.bindings.size()) return false;
        auto& bv = to.bindings[to.bindingCount];
        bv = {};
        bv.binding = binding;
        bv.type = write ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        bv.isImage = true;
        bv.isUav = write;
        bv.image = {VK_NULL_HANDLE, view, VK_IMAGE_LAYOUT_GENERAL};
        to.resources[to.bindingCount++] = res;
        return true;
    };
    const auto addListsOf = [&](Resource* lists, ResolvedDispatch& to, bool write) {
        if (to.bindingCount >= to.bindings.size()) return false;
        auto& bv = to.bindings[to.bindingCount];
        bv = {};
        bv.binding = 32;
        bv.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bv.isUav = write;
        bv.buffer = {lists->buffer(), 0, lists->size()};
        to.resources[to.bindingCount++] = lists;
        return true;
    };
    const auto addLists = [&](ResolvedDispatch& to, bool write) { return addListsOf(hud_.lists, to, write); };
    const auto share = [&](ResolvedDispatch& to, std::initializer_list<uint32_t> bindings) {
        for (const uint32_t b : bindings) {
            const int idx = FindBindingIndex(pool, b);
            if (idx < 0 || to.bindingCount >= to.bindings.size()) return false;
            to.bindings[to.bindingCount] = pool.bindings[idx];
            to.resources[to.bindingCount++] = pool.resources[idx];
        }
        return true;
    };
    constexpr VkFormat kTwo = VK_FORMAT_R8G8_UNORM, kLayer = VK_FORMAT_R16G16B16A16_SFLOAT, kTile = VK_FORMAT_R8_UNORM;
    constexpr VkFormat kMade = VK_FORMAT_A2B10G10R10_UNORM_PACK32, kWhole = VK_FORMAT_R32_UINT; // the made pictures, read and written
    const bool byMade = hud_.made;
    if (byMade && !variants.cleanerUiMade) return false; // another mode's pipelines, for a frame
    const auto addPictures = [&](ResolvedDispatch& to) { // the older frame without interface and the newer one
        for (uint32_t i = 0; i < 2u; ++i) {
            Resource* picture = device_->CleanerUiImage(i);
            if (!picture || !addImage(to, 3u + i, picture, picture->imageFormat(), false)) return false;
        }
        return true;
    };

    if (!hud_.passes) hud_.passes = std::make_unique<OpticalWindow::HudPasses>();
    auto& passes = *hud_.passes;
    passes.hasMask = passes.hasBare = passes.hasShown = false;
    passes.frameCount = passes.passCount = passes.composeCount = 0;
    const bool remembered = firstOfPair && OpticalD3d12Policy::HudHistoryValid(pair, hud_.pair, true, true);
    // What a pass reads and writes, before it goes into its place
    ResolvedDispatch use{};
    const auto finish = [&](ResolvedDispatch& pass, uint32_t shader, uint32_t x, uint32_t y) {
        if (!FillFrom(pass, variants.sharpHud[shader], use)) return false;
        memcpy(pass.push.data(), composition.push.data(), pass.pushBytes);
        pass.push[31] = DeltaHudStamp(pair, remembered);
        pass.x = x;
        pass.y = y;
        pass.z = 1u;
        pass.indirect = VK_NULL_HANDLE;
        pass.programKey = 0x4448554430303030ull + shader; // DHUD, for the pass timing
        pass.stampKind = 0u;
        pass.splatLayout = xvk_columns::SplatLayout::Stock;
        use.bindingCount = 0;
        return true;
    };
    const uint32_t tilesX = DeltaHudGroups(w, 16u), tilesY = DeltaHudGroups(h, 16u);
    const auto finishByImage = [&](ResolvedDispatch& pass, uint32_t shader, uint32_t x, uint32_t y) {
        if (!finish(pass, shader, x, y)) return false;
        // Which of the counts of two pairs are this one's. Whether there's a list of the tiles whose interface moves, whether it's the pair's
        // first frame, which counts, and whether the picture is known to be of use
        pass.push[0] = 2u * bareNow;
        pass.push[1] = hud_.byImage ? 1u | (firstByImage ? 2u : 0u) | (hud_.watch.Known() ? 4u : 0u) : 0u;
        pass.push[31] = DeltaHudStamp(pair, hud_.barePair != 0u && hud_.barePair + 1u == pair); // the pair right before, or none
        return true;
    };
    const auto ofTrials = [&](ResolvedDispatch& pass) {
        pass.indirect = hud_.lists->buffer();
        pass.indirectOffset = DeltaHudListAt(kHudListTrial);
    };

    if (firstByImage) {
        // The tiles where the shown picture isn't as the one without interface
        if (!share(use, {20u, 21u}) || !addPictures(use) || !addLists(use, true) ||
            !addImage(use, 11, hud_.bareTiles[bareBefore], kTwo, false) || !addImage(use, 64, hud_.bareTiles[bareNow], kTwo, true) ||
            !addImage(use, 80, hud_.smalls[bareNow], kTile, true) || !finishByImage(passes.bare, kHudBare, tilesX, tilesY))
            return false;
        passes.hasBare = true;
    }
    if (firstByImage && hud_.byImage) {
        // What the game draws in its picture too, as the lines of a scope. The ones by the alpha have none: that one tells all of the interface
        if (!hud_.byAlpha && (!share(use, {20u, 21u, 27u, 28u, 192u}) || !addPictures(use) || !addLists(use, true) ||
                              !finishByImage(passes.passes[passes.passCount++], kHudDrawn, tilesX, DeltaHudGroups(tilesY, 4u))))
            return false;
        // How far the interface that moves went: roughly, to a part of a pixel, and by the tiles around
        auto& coarse = passes.passes[passes.passCount++];
        if (!share(use, {27u, 28u}) || !addLists(use, false) || !addImage(use, 8, hud_.smalls[bareBefore], kTile, false) ||
            !addImage(use, 9, hud_.smalls[bareNow], kTile, false) || !addImage(use, 64, hud_.sways[0], kLayer, true) || !finishByImage(coarse, kSwayCoarse, 0u, 0u))
            return false;
        ofTrials(coarse);
        auto& fine = passes.passes[passes.passCount++];
        if (!share(use, {20u, 21u, 192u}) || !addPictures(use) || !addLists(use, false) ||
            !addImage(use, 8, hud_.smalls[bareBefore], kTile, false) || !addImage(use, 9, hud_.smalls[bareNow], kTile, false) ||
            !addImage(use, 13, hud_.sways[0], kLayer, false) || !addImage(use, 15, hud_.bareTiles[bareNow], kTwo, false) ||
            !addImage(use, 64, hud_.sways[1], kLayer, true) || !finishByImage(fine, kSwayFine, 0u, 0u))
            return false;
        ofTrials(fine);
        if (!addLists(use, false) || !addImage(use, 13, hud_.sways[1], kLayer, false) || !addImage(use, 15, hud_.bareTiles[bareNow], kTwo, false) ||
            !addImage(use, 64, hud_.sways[0], kLayer, true) ||
            !finishByImage(passes.passes[passes.passCount++], kSwaySpread, DeltaHudGroups(tilesX, 8u), DeltaHudGroups(tilesY, 8u)))
            return false;
    }
    if (firstOfPair) {
        if (!share(use, {20u, 21u, 29u, 192u}) || !addLists(use, true) ||
            !addImage(use, 8, hud_.layers[before], kLayer, false) || !addImage(use, 13, hud_.masks[before], kTwo, false) ||
            !addImage(use, 64, hud_.masks[now], kTwo, true) || !addImage(use, 80, hud_.tiles, kTile, true) ||
            !finish(passes.mask, kHudMask, tilesX, tilesY))
            return false;
        passes.hasMask = true;
        if (byMade) {
            // The newer frame as it is, and the older one if there isn't one made with the pair right before
            const bool older = !remembered || hud_.madePair != hud_.pair;
            for (uint32_t i = 0; i < (older ? 2u : 1u); ++i) {
                const int from = FindBindingIndex(pool, i ? 20u : 21u);
                if (from < 0) return false;
                use.bindings[0] = pool.bindings[from];
                use.bindings[0].binding = 21; // the one to copy
                use.resources[0] = pool.resources[from];
                use.bindingCount = 1;
                if (!addImage(use, 64, hud_.mades[i ? before : now], kWhole, true) ||
                    !finish(passes.frames[passes.frameCount++], kHudMadeRaw, DeltaHudGroups(w, 8u), DeltaHudGroups(h, 8u)))
                    return false;
            }
        }
        if (!share(use, {192u}) || !addLists(use, true) ||
            !addImage(use, 8, hud_.wides[before], kTwo, false) || !addImage(use, 11, hud_.ways[before], kTwo, false) ||
            !addImage(use, 13, hud_.masks[now], kTwo, false) || !addImage(use, 64, hud_.wides[now], kTwo, true) ||
            !addImage(use, 15, hud_.tiles, kTile, false) ||
            !finish(passes.passes[passes.passCount++], kHudGrow, DeltaHudGroups(w, 32u), DeltaHudGroups(h, 32u)))
            return false;
        if (!addLists(use, true) || !addImage(use, 11, hud_.ways[before], kTwo, false) ||
            !addImage(use, 13, hud_.wides[now], kTwo, false) || !addImage(use, 80, hud_.ways[now], kTwo, true) ||
            !finish(passes.passes[passes.passCount++], kHudNear, DeltaHudGroups(tilesX, 8u), DeltaHudGroups(tilesY, 8u)))
            return false;
        auto& layer = passes.passes[passes.passCount++];
        if (!share(use, {20u, 21u, 29u, 192u}) || !addLists(use, false) ||
            !addImage(use, 8, hud_.layers[before], kLayer, false) || !addImage(use, 11, hud_.ways[before], kTwo, false) ||
            !addImage(use, 13, hud_.wides[now], kTwo, false) || !addImage(use, 64, hud_.layers[now], kLayer, true) ||
            !addImage(use, 15, hud_.masks[now], kTwo, false) || !addImage(use, 80, hud_.ways[now], kTwo, true) ||
            !addImage(use, 97, hud_.scenes, VK_FORMAT_R32_UINT, true) || !finish(layer, kHudLayer, 0u, 0u))
            return false;
        ofTrials(layer);
        if (byMade) {
            // The interface off the newer frame, and then off the older one by what is known now
            for (uint32_t i = 0; i < (remembered ? 2u : 1u); ++i) {
                auto& made = passes.passes[passes.passCount++];
                const uint32_t to = i ? before : now;
                if (!share(use, {20u, 21u, 29u, 192u}) || !addLists(use, false) || (i && !addImage(use, 8, hud_.layers[before], kLayer, false)) ||
                    !addImage(use, 9, hud_.layers[now], kLayer, false) || !addImage(use, 10, hud_.mades[to ^ 1u], kMade, false) ||
                    !addImage(use, 15, hud_.masks[now], kTwo, false) || !addImage(use, 64, hud_.mades[to], kWhole, true) ||
                    !addImage(use, 97, hud_.scenes, VK_FORMAT_R32_UINT, true) || !finish(made, i ? kHudMadeOlder : kHudMade, 0u, 0u))
                    return false;
                ofTrials(made);
            }
            // The tiles where the frames aren't as the ones without it
            auto& found = passes.passes[passes.passCount++];
            if (!share(use, {20u, 21u, 192u}) || !addListsOf(hud_.madeLists, use, true) || !addImage(use, 2, hud_.ways[now], kTwo, false) ||
                !addImage(use, 3, hud_.mades[before], kMade, false) || !addImage(use, 4, hud_.mades[now], kMade, false) ||
                !addImage(use, 11, hud_.madeTiles[before], kTwo, false) || !addImage(use, 64, hud_.madeTiles[now], kTwo, true) ||
                !addImage(use, 80, hud_.madeSmalls[now], kTile, true) || !finish(found, kHudBareMade, tilesX, tilesY))
                return false;
            found.push[0] = 2u * now;
            found.push[1] = 4u; // they are known to be of use
        }
    }
    // Which tiles each composition of this frame gets
    if (hud_.byImage) {
        if (!share(use, {17u, 27u, 28u, 192u}) || !addLists(use, true) || !addImage(use, 8, hud_.smalls[bareBefore], kTile, false) ||
            !addImage(use, 9, hud_.smalls[bareNow], kTile, false) || !addImage(use, 13, hud_.sways[0], kLayer, false) ||
            !addImage(use, 15, hud_.bareTiles[bareNow], kTwo, false) ||
            !finishByImage(passes.passes[passes.passCount++], kHudTilesBare, DeltaHudGroups(tilesX, 8u), DeltaHudGroups(tilesY, 8u)))
            return false;
        if (!addPictures(pool) || !addImage(pool, 13, hud_.sways[0], kLayer, false) || !addLists(pool, false)) return false;
    } else if (byMade) {
        // Nothing of it sways: none of the tiles is in the mask's list, and there's nothing in the image that would say how far
        auto& tiles = passes.passes[passes.passCount++];
        if (!share(use, {17u, 27u, 28u, 192u}) || !addListsOf(hud_.madeLists, use, true) || !addImage(use, 8, hud_.madeSmalls[before], kTile, false) ||
            !addImage(use, 9, hud_.madeSmalls[now], kTile, false) || !addImage(use, 13, hud_.madeTiles[before], kTwo, false) ||
            !addImage(use, 15, hud_.madeTiles[now], kTwo, false) ||
            !finish(tiles, kHudTilesBare, DeltaHudGroups(tilesX, 8u), DeltaHudGroups(tilesY, 8u)))
            return false;
        tiles.push[0] = 2u * now;
        tiles.push[1] = 4u;
        if (!addImage(pool, 3, hud_.mades[before], kMade, false) || !addImage(pool, 4, hud_.mades[now], kMade, false) ||
            !addListsOf(hud_.madeLists, pool, false))
            return false;
    } else {
        if (!share(use, {17u, 27u, 192u}) || !addLists(use, true) ||
            !addImage(use, 11, hud_.ways[now], kTwo, false) || !addImage(use, 15, hud_.tiles, kTile, false) ||
            !finish(passes.passes[passes.passCount++], kHudTiles, DeltaHudGroups(tilesX, 8u), DeltaHudGroups(tilesY, 8u)))
            return false;
        if (!addImage(pool, 2, hud_.wides[now], kTwo, false) || !addImage(pool, 3, hud_.layers[before], kLayer, false) ||
            !addImage(pool, 4, hud_.layers[now], kLayer, false) || !addImage(pool, 13, hud_.masks[now], kTwo, false) || !addLists(pool, false))
            return false;
    }
    // By the game's pictures, the mask's list are the tiles that interface goes through on its way, and the layer's the ones where it stays, and
    // the ones without any that read from those are apart. The last two are the ones with what the game draws in both of its pictures
    // The ones by the alpha say as well where the scene behind the interface isn't known
    const bool tells = hud_.byAlpha && variants.cleanerUiMade;
    for (const auto [pipe, list] : {std::pair{&plain, uint32_t(kHudListPlain)},
                                    std::pair{hud_.byImage ? &variants.sharpHud[kQuadsSway] : &masked, uint32_t(kHudListMask)},
                                    std::pair{&variants.sharpHud[tells ? kQuadsMade : hud_.byImage ? kQuadsBare : byMade ? kQuadsMade : kQuadsLayer], uint32_t(kHudListLayer)},
                                    std::pair{&variants.sharpHud[hud_.byImage && !tells ? kQuadsReads : kQuadsReadsMade], uint32_t(kHudListReads)},
                                    std::pair{&variants.sharpHud[kQuadsDrawn], uint32_t(kHudListDrawn)},
                                    std::pair{&variants.sharpHud[kQuadsMarks], uint32_t(kHudListMarks)}}) {
        if (byMade && list == kHudListMask) continue;
        if (!hud_.byImage && (list == kHudListReads ? !byMade : list >= kHudListDrawn)) continue;
        if (hud_.byAlpha && (list == kHudListDrawn || list == kHudListMarks)) continue;
        auto& c = passes.compositions[passes.composeCount++];
        if (!FillFrom(c, *pipe, pool)) return false;
        memcpy(c.push.data(), composition.push.data(), c.pushBytes);
        if (list == kHudListLayer || list == kHudListReads) c.push[0] = tells ? 1u : 0u; // known for sure, which only the ones with MADE read
        c.x = c.y = c.z = 0u;
        c.indirect = (byMade ? hud_.madeLists : hud_.lists)->buffer();
        c.indirectOffset = DeltaHudListAt(list);
        c.programKey = composition.programKey;
        c.stampKind = composition.stampKind;
        c.splatLayout = composition.splatLayout;
    }
    if (InterfaceShown::gOn.load(std::memory_order_relaxed)) {
        // Over all of them, for a screenshot. Without it the frame is as it would be
        const auto* const shows = device_->InterfaceShownPipeline(variants.mode.packed);
        use.bindingCount = 0;
        if (shows && share(use, {20u, 21u, 64u, 192u}) &&
            (hud_.byImage ? addPictures(use)
                          : addImage(use, 3, byMade ? hud_.mades[before] : hud_.layers[before], byMade ? kMade : kLayer, false) &&
                            addImage(use, 4, byMade ? hud_.mades[now] : hud_.layers[now], byMade ? kMade : kLayer, false)) &&
            addImage(use, 13, hud_.byImage ? hud_.sways[0] : hud_.masks[now], hud_.byImage ? kLayer : kTwo, false) &&
            addListsOf(byMade ? hud_.madeLists : hud_.lists, use, false) && FillFrom(passes.shown, *shows, use)) {
            memcpy(passes.shown.push.data(), composition.push.data(), passes.shown.pushBytes);
            passes.shown.push[31] = hud_.byImage ? 2u : byMade ? 3u : 1u;
            passes.shown.x = DeltaHudGroups(w, 8u);
            passes.shown.y = DeltaHudGroups(h, 8u);
            passes.shown.z = 1u;
            passes.shown.indirect = VK_NULL_HANDLE;
            passes.shown.programKey = 0x494E545348303031ull; // INTSH001
            passes.shown.stampKind = 0u;
            passes.shown.splatLayout = xvk_columns::SplatLayout::Stock;
            passes.hasShown = true;
        }
        use.bindingCount = 0;
    }
    // The network's passes, the layer's groups and the compositions' come from what the ones before wrote
    auto& between = passes.between.memory;
    between = {VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    between.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    between.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    if (passes.hasBare) { // its counts are copied, which DeltaHudTiles.comp adds to
        between.srcStageMask |= VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
        between.srcAccessMask |= VK_ACCESS_2_TRANSFER_WRITE_BIT;
    }
    between.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
    between.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT;
    if (passes.hasBare) {
        between.dstStageMask |= VK_PIPELINE_STAGE_2_HOST_BIT;
        between.dstAccessMask |= VK_ACCESS_2_HOST_READ_BIT;
    }
    passes.between.lockRecording = false;
    return true;
}

bool CommandList::TryCommitOpticalComposition(const ResolvedDispatch& rd)
{
    auto* compVar = pso_->opticalVariants();
    auto* warpVar = optWin_.warpPso ? optWin_.warpPso->opticalVariants() : nullptr;
    const auto& mode = optWin_.mode;
    const bool base = mode.Base(); // the only one that goes without the motion map
    if (!compVar || !warpVar || !(base ? compVar->compose.valid() && warpVar->motionWarp.valid() : compVar->composeMap.valid())) {
        device_->LogOpticalSkipOnce("composition", "no_pipeline");
        return false;
    }
    if (compVar->mode.packed != mode.packed || compVar->mode.model16 != mode.model16) {
        device_->LogOpticalSkipOnce("composition", compVar->mode.packed != mode.packed ? "other_output" : "other_model");
        return false;
    }

    const int iT0 = FindBindingIndex(rd, 0);
    const int iT[4] = {
        FindBindingIndex(rd, 1),
        FindBindingIndex(rd, 2),
        FindBindingIndex(rd, 3),
        mode.packed ? -1 : FindBindingIndex(rd, 4),
    };
    const int iOut = FindBindingIndex(rd, 64);
    if (iT0 < 0 || iOut < 0 || iT[0] < 0 || iT[1] < 0 || iT[2] < 0 || (iT[3] < 0 && !mode.packed)) {
        device_->LogOpticalSkipOnce("composition", "missing_binding");
        return false;
    }

    auto descOf = [&](int idx) -> VulkanPolicy::OpticalResourceDesc {
        if (idx < 0) return {};
        const auto& bv = rd.bindings[idx];
        return MakeOpticalResourceDesc(rd.resources[idx], bv.viewFormat, bv.viewType,
                                       bv.baseMip, bv.baseLayer, bv.defaultSwizzle);
    };

    bool t0Written = false;
    if (Resource* t0Res = rd.resources[iT0]; t0Res && !t0Res->IsBuffer() && t0Res->image()) {
        const VkImage img = t0Res->image();
        for (VkImage w : optWin_.writtenImages) {
            if (w == img) { t0Written = true; break; }
        }
    }

    bool useMap = optWin_.hasMap && compVar->composeMap.valid();
    if (useMap && device_->opticalForceRounded() && !compVar->composeMapRounded.valid())
        useMap = false;
    if (!useMap && !base) {
        device_->LogOpticalSkipOnce("composition", "no_map");
        return false;
    }

    VulkanPolicy::OpticalComposeInputs cinp{};
    cinp.x = rd.x; cinp.y = rd.y; cinp.z = rd.z;
    cinp.c = rd.push.data();
    cinp.pushWords = rd.pushBytes / 4u;
    cinp.warpW = optWin_.warpW;
    cinp.warpH = optWin_.warpH;
    for (int i = 0; i < 4; ++i) {
        cinp.warpU[i] = optWin_.uDesc[i];
        cinp.compT[i] = descOf(iT[i]);
    }
    cinp.t0WrittenInWindow = t0Written;
    cinp.outU0 = descOf(iOut);
    if (!mode.model16) cinp.flow = optWin_.flowDesc; // of that one it has a copy
    cinp.frameA = optWin_.frameADesc;
    cinp.frameB = optWin_.frameBDesc;
    cinp.motion = optWin_.motionDesc;
    cinp.noise = optWin_.noiseDesc;
    cinp.map0 = optWin_.map0Desc;
    cinp.map1 = optWin_.map1Desc;
    cinp.useMap = useMap;
    cinp.packed = mode.packed;

    // Verify all required composition bindings exist in rd.
    const uint32_t reqComp[] = {0, 5, 6, 7, 8, 9, 10, 11, 12, 64};
    bool allValid = true;
    for (uint32_t b : reqComp) {
        const int idx = FindBindingIndex(rd, b);
        if (idx < 0 || !rd.resources[idx]) { allValid = false; break; }
    }
    cinp.otherBindingsValid = allValid;

    const auto compCheck = VulkanPolicy::CheckOpticalComposition(cinp);
    if (!compCheck.ok) {
        device_->LogOpticalSkipOnce("composition", compCheck.reason);
        return false;
    }

    const ResolvedDispatch& origWarp = window_.WarpDispatch();
    uint32_t warpWords[51];
    VulkanPolicy::OpticalWarpWords(origWarp.push.data(), mode.full, warpWords, mode.model16);
    auto copyFrom = [](ResolvedDispatch& dst, const ResolvedDispatch& src, uint32_t srcBind, uint32_t dstBind) -> bool {
        const int idx = FindBindingIndex(src, srcBind);
        if (idx < 0 || dst.bindingCount >= dst.bindings.size()) return false;
        dst.bindings[dst.bindingCount] = src.bindings[idx];
        dst.bindings[dst.bindingCount].binding = dstBind;
        dst.resources[dst.bindingCount] = src.resources[idx];
        ++dst.bindingCount;
        return true;
    };
    auto addImg = [](ResolvedDispatch& dst, uint32_t bind, VkDescriptorType type, bool isUav,
                     const VkDescriptorImageInfo& info, Resource* res) {
        if (dst.bindingCount >= dst.bindings.size()) return;
        auto& bv = dst.bindings[dst.bindingCount];
        bv = {};
        bv.binding = bind;
        bv.type = type;
        bv.isImage = true;
        bv.isUav = isUav;
        bv.image = info;
        dst.resources[dst.bindingCount] = res;
        ++dst.bindingCount;
    };
    // From which step on a pixel near the picture's edge drops its vector: XeFG's thresholds, or the same one for all
    auto addSteps = [&](ResolvedDispatch& dst, uint32_t bind) -> bool {
        if (!optWin_.stepsSrv.imageView) return copyFrom(dst, origWarp, OpticalNoiseBinding(mode), bind);
        addImg(dst, bind, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, false, optWin_.stepsSrv, edgeSteps_);
        return true;
    };
    // The game's picture in the place of XeFG's output, where the caller has offered one of the same kind. It's no resource of this device's, and no
    // pass of XeFG's reads what its composition wrote
    const VkImageView gamePicture = device_->OfferedFor(rd.bindings[iOut].viewFormat, rd.resources[iOut]->desc().Width, rd.resources[iOut]->desc().Height);
    const auto intoGame = [&](ResolvedDispatch& to) {
        if (const int idx = gamePicture ? FindBindingIndex(to, 64) : -1; idx >= 0) {
            to.bindings[idx].image = {VK_NULL_HANDLE, gamePicture, VK_IMAGE_LAYOUT_GENERAL};
            to.resources[idx] = nullptr;
        }
    };
    // The optical flow, for a pass that reads it: XeFG's own, or what DeltaFlowMap made of model 16's
    auto addFlow = [&](ResolvedDispatch& dst, uint32_t bind, bool write = false) -> bool {
        if (!mode.model16) return copyFrom(dst, origWarp, 0, bind);
        if (!flowMap_ || dst.bindingCount >= dst.bindings.size()) return false;
        auto& bv = dst.bindings[dst.bindingCount];
        bv = {};
        bv.binding = bind;
        bv.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bv.isUav = write;
        bv.buffer = {flowMap_->buffer(), 0, flowMap_->size()};
        dst.resources[dst.bindingCount++] = flowMap_;
        return true;
    };

    // XeFG's networks have the pictures without interface in this pair: what the composition makes is still of the shown ones
    const auto showInstead = [&](ResolvedDispatch& to) {
        for (const auto [binding, which] : {std::pair{11u, 0u}, {12u, 1u}, {20u, 0u}, {21u, 1u}}) {
            Resource* const shown = device_->CleanerUiShown(which);
            if (!shown) return true;
            const int idx = FindBindingIndex(to, binding);
            const VkImageView view = shown->View(shown->imageFormat(), VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1, VK_IMAGE_USAGE_SAMPLED_BIT);
            if (idx < 0 || !view) return false;
            to.bindings[idx].image = {VK_NULL_HANDLE, view, VK_IMAGE_LAYOUT_GENERAL};
            to.resources[idx] = shown;
        }
        return true;
    };

    DeferredWindow<ResolvedDispatch, DeferredBarrier>::Replacement rep{};
    rep.hasMap = useMap;
    const bool hdr = (warpWords[48] == 1u);
    const char* composeMode = "pixels";
    bool useColMap = false;
    bool sharp = false, cleanerUi = false, firstOfPair = false, firstByImage = false, byQuads = false, nothing = false;
    // XeFG has the interface, by what the game gives. It doesn't once Cleaner UI has it, and then the composition is one that this goes in
    const bool ownInterface = VulkanPolicy::OpticalComposeOwnInterface(rd.push[14]);
    const uint32_t uiPair = device_->CleanerUiPair();
    const char* sharpReason = "no_map";
    const char* cleanerUiReason = "no_map";
    xvk_columns::KnownGrid learnedGrid{};
    bool turned = false; // the pair goes along the camera's turn

    if (useMap) {
        VkMemoryBarrier2 mapBar{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        mapBar.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        mapBar.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        mapBar.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        mapBar.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                               VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        rep.preMapBarrier = DeferredBarrier{mapBar, false};
        rep.postMapBarrier = DeferredBarrier{mapBar, false};

        // 1) DeltaMotionMap (or DeltaMotionMapColumns when splat buffer is Columnar/Consumed for this grid)
        rep.motionMap.pipeline = warpVar->motionMap.pipeline;
        rep.motionMap.layout = warpVar->motionMap.layout;
        rep.motionMap.programKey = 0x444D4D4150303031ull; // distinct key for DeltaMotionMap
        rep.motionMap.stampKind = 0u;
        VulkanPolicy::OpticalMotionMapGroups(origWarp.push[12], origWarp.push[13], rep.motionMap.x, rep.motionMap.y);
        rep.motionMap.z = 1u;
        rep.motionMap.pushBytes = 204u;
        rep.motionMap.constantsParameter = -1;
        memcpy(rep.motionMap.push.data(), warpWords, 204u);
        // With motion vectors of the output's size XeFG's warp has no depth, and the map doesn't read what stands in for it
        if (!copyFrom(rep.motionMap, origWarp, 4, 4) ||
            !copyFrom(rep.motionMap, origWarp, mode.full ? 4 : OpticalDepthBinding(mode), 5) ||
            !copyFrom(rep.motionMap, origWarp, 8, 8)) {
            return false;
        }
        {
            const uint32_t b8Idx = rep.motionMap.bindingCount - 1u;
            const auto& b8 = rep.motionMap.bindings[b8Idx];
            Resource* splatRes = rep.motionMap.resources[b8Idx];
            if (!b8.isImage && splatRes && splatRes->IsBuffer() && b8.buffer.buffer != VK_NULL_HANDLE) {
                const uint32_t gridW = origWarp.push[16];
                const uint32_t gridH = origWarp.push[17];
                const xvk_columns::BufferKey b8Key{uint64_t(reinterpret_cast<uintptr_t>(b8.buffer.buffer)), b8.buffer.offset};
                learnedGrid = {b8Key, gridW, gridH, b8.buffer.range, splatRes->size()};
                if (warpVar->motionMapColumns.valid() && colTracker_.CanReadAsColumns(b8Key, gridW, gridH)) {
                    useColMap = true;
                    rep.motionMap.pipeline = warpVar->motionMapColumns.pipeline;
                    rep.motionMap.layout = warpVar->motionMapColumns.layout;
                    rep.motionMap.splatLayout = xvk_columns::SplatLayout::Columns;
                    rep.motionMap.bindings[b8Idx].buffer.range = xvk_columns::ColumnBytes(gridW, gridH);
                }
            }
        }
        addImg(rep.motionMap, 95, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, true, optWin_.map0Uav, optWin_.map0);
        addImg(rep.motionMap, 96, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, true, optWin_.map1Uav, optWin_.map1);

        if (mode.model16) {
            // DeltaFlowMap, next to it
            rep.hasFlowMap = true;
            rep.flowMap.pipeline = warpVar->flowMap.pipeline;
            rep.flowMap.layout = warpVar->flowMap.layout;
            rep.flowMap.programKey = 0x44464D4150303031ull;
            rep.flowMap.stampKind = 0u;
            VulkanPolicy::FlowMapGroups(warpWords[36], warpWords[37], rep.flowMap.x, rep.flowMap.y);
            rep.flowMap.z = 1u;
            rep.flowMap.pushBytes = warpVar->flowMap.pushConstantBytes;
            rep.flowMap.constantsParameter = -1;
            VulkanPolicy::PackFlowMapConstants(warpWords, rep.flowMap.push.data());
            if (!copyFrom(rep.flowMap, origWarp, 0, 0) || !copyFrom(rep.flowMap, origWarp, 9, 9) || !addFlow(rep.flowMap, 80, /*write=*/true))
                return false;
        }

        // How the camera turned, for the warp and the composition alike: 0 unless both are the ones that know what to do with it
        const uint32_t turn = warpVar->turns && compVar->turns && !device_->opticalForceRounded() ? CurvedFrames::Word() : 0u;

        // 2) DeltaWarpMap / DeltaWarpMapHdr
        const auto& mwPipe = hdr ? warpVar->mapWarpHdr : warpVar->mapWarp;
        rep.warp.pipeline = mwPipe.pipeline;
        rep.warp.layout = mwPipe.layout;
        rep.warp.programKey = origWarp.programKey;
        rep.warp.stampKind = origWarp.stampKind;
        rep.warp.x = origWarp.x; rep.warp.y = origWarp.y; rep.warp.z = origWarp.z;
        rep.warp.pushBytes = 128u;
        rep.warp.constantsParameter = -1;
        VulkanPolicy::PackMapWarpConstants(warpWords, rep.warp.push.data());
        if (mode.model16) VulkanPolicy::PackFlowMapReader(warpWords, rep.warp.push.data() + 8, rep.warp.push.data() + 12);
        rep.warp.push[15] = turn;
        turned = turn != 0u;
        for (uint32_t b : {2u, 3u, 4u, 64u, 130u, 131u, 132u}) {
            if (!copyFrom(rep.warp, origWarp, b, b)) return false;
        }
        if (!addFlow(rep.warp, 0) || !addSteps(rep.warp, 6)) return false;
        addImg(rep.warp, 27, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, false, optWin_.map0Srv, optWin_.map0);
        addImg(rep.warp, 28, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, false, optWin_.map1Srv, optWin_.map1);
        addImg(rep.warp, 192, VK_DESCRIPTOR_TYPE_SAMPLER, false, {warpVar->mapClampSampler, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED}, nullptr);

        // 3) DeltaComposeMap / DeltaComposeQuads / DeltaComposeMapRounded
        const bool forceRounded = device_->opticalForceRounded();
        const bool quadOk = !forceRounded &&
            VulkanPolicy::OpticalComposeQuadAllowed(rd.push[14], rd.push[15], optWin_.warpW, optWin_.warpH, true) &&
            compVar->composeQuads.valid();
        byQuads = quadOk;
        // Sharper motion also has one by quads that adds the game's interface
        const bool hudless = !forceRounded &&
            VulkanPolicy::OpticalComposeAddsInterface(rd.push[14], rd.push[15], optWin_.warpW, optWin_.warpH, true);
        const int iSplat = FindBindingIndex(origWarp, 8);
        sharpReason = !device_->IsSharperMotionOn() ? "off" : !compVar->sharpReady ? "restart_needed" :
            mode.full && !compVar->sharpFullReady ? "no_program" : !quadOk && !hudless ? "not_quads" :
            mode.model16 && (warpWords[16] != warpWords[12] || warpWords[17] != warpWords[13]) ? "splat" :
            !optWin_.splatIntact || iSplat < 0 || origWarp.bindings[iSplat].isImage ||
            origWarp.bindings[iSplat].buffer.range < VulkanPolicy::SharpSplatBytes(origWarp.push.data(), false) ? "splat" : "ok";
        sharp = std::string_view(sharpReason) == "ok";
        cleanerUiReason = !uiPair ? "off" : !compVar->cleanerUiReady ? "restart_needed" : !quadOk ? "not_quads" : "ok";
        nothing = std::string_view(cleanerUiReason) == "ok" && hud_.nothing;
        if (nothing) cleanerUiReason = "nothing_cleaned";
        cleanerUi = std::string_view(cleanerUiReason) == "ok";
        const PipelineState::OpticalPipeline* cPipe = &compVar->composeMap;
        uint32_t cx = rd.x, cy = rd.y;
        bool isQuads = false;
        if (forceRounded && compVar->composeMapRounded.valid()) {
            cPipe = &compVar->composeMapRounded;
            composeMode = "rounded";
        } else if (quadOk) {
            cPipe = &compVar->composeQuads;
            VulkanPolicy::OpticalComposeQuadGroups(rd.x, rd.y, cx, cy);
            composeMode = "quads";
            isQuads = true;
        } else {
            cPipe = &compVar->composeMap;
            composeMode = "pixels";
        }
        rep.compose.pipeline = cPipe->pipeline;
        rep.compose.layout = cPipe->layout;
        rep.compose.programKey = rd.programKey;
        rep.compose.stampKind = rd.stampKind;
        rep.compose.x = cx; rep.compose.y = cy; rep.compose.z = 1u;
        rep.compose.pushBytes = 192u;
        rep.compose.constantsParameter = -1;
        // own: Delta-FG's own compositions, as Sharper motion's and Cleaner UI's. Model 16's by quads is one of them
        const auto packComposition = [&](bool own, uint32_t* to) {
            if (own) VulkanPolicy::PackDeltaCompositionConstants(rd.push.data(), warpWords, to);
            else VulkanPolicy::PackOpticalComposeMapConstants(rd.push.data(), warpWords, to);
            if (mode.model16) VulkanPolicy::PackFlowMapReader(warpWords, to + 24, to + 28);
            to[31] = turn; // Cleaner UI's own passes have the pair's stamp there
        };
        packComposition(isQuads && mode.model16, rep.compose.push.data());
        for (uint32_t b : {0u, 5u, 6u, 7u, 11u, 12u, 64u}) {
            if (!copyFrom(rep.compose, rd, b, b)) return false;
        }
        intoGame(rep.compose);
        if (!isQuads) {
            for (uint32_t b : {8u, 9u, 10u}) {
                if (!copyFrom(rep.compose, rd, b, b)) return false;
            }
        }
        if (!addFlow(rep.compose, 17) ||
            !copyFrom(rep.compose, origWarp, 2, 20) ||
            !copyFrom(rep.compose, origWarp, 3, 21) ||
            !copyFrom(rep.compose, origWarp, 4, 29) ||
            !addSteps(rep.compose, 31) || !showInstead(rep.compose)) {
            return false;
        }
        addImg(rep.compose, 27, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, false, optWin_.map0Srv, optWin_.map0);
        addImg(rep.compose, 28, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, false, optWin_.map1Srv, optWin_.map1);
        addImg(rep.compose, 192, VK_DESCRIPTOR_TYPE_SAMPLER, false, {warpVar->mapClampSampler, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED}, nullptr);

        // 4) Sharper motion and Cleaner UI: Delta-FG's own compositions in place of that one
        if (sharp || cleanerUi) {
            ResolvedDispatch pool = rep.compose; // everything that any of them reads
            if (sharp && copyFrom(pool, origWarp, 8, 18) && useColMap)
                pool.bindings[pool.bindingCount - 1u].buffer.range = VulkanPolicy::SharpSplatBytes(origWarp.push.data(), true);
            ResolvedDispatch own = rep.compose;
            VulkanPolicy::OpticalComposeQuadGroups(rd.x, rd.y, own.x, own.y);
            packComposition(true, own.push.data());
            if (sharp) VulkanPolicy::SetSharpSplat(origWarp.push.data(), useColMap, own.push.data());
            if (sharp) own.push[2] = compVar->turns ? StillShadows::Word() : 0u;
            if (sharp && mode.full) VulkanPolicy::SetSharpJitter(origWarp.push.data(), own.push.data());
            own.splatLayout = sharp && useColMap ? xvk_columns::SplatLayout::Columns : xvk_columns::SplatLayout::Stock;
            const uint32_t columns = useColMap ? 1u : 0u;
            const auto sharper = [&](uint32_t plain, uint32_t full) -> const PipelineState::OpticalPipeline& {
                return mode.full ? compVar->sharpFull[full][columns] : compVar->sharpHud[plain + columns];
            };
            firstOfPair = !hud_.byImage && hud_.pair != uiPair;
            firstByImage = (hud_.byImage || hud_.look) && hud_.barePair != uiPair;
            if (cleanerUi && !PrepareCleanerUi(pool, *compVar,
                                               sharp ? sharper(VulkanPolicy::kSharpQuadsList, VulkanPolicy::kModeSharpFullList) : compVar->sharpHud[VulkanPolicy::kQuadsList],
                                               sharp ? sharper(VulkanPolicy::kSharpQuadsHud, VulkanPolicy::kModeSharpFullHud) : compVar->sharpHud[VulkanPolicy::kQuadsHud],
                                               own, firstOfPair, firstByImage)) {
                cleanerUi = false;
                cleanerUiReason = hud_.failed ? "no_memory" : "waiting";
            }
            if (cleanerUi) {
                rep.hud = hud_.passes.get();
                composeMode = hud_.byImage ? (sharp ? "sharp_ui_by_hudless" : "ui_by_hudless") : sharp ? "sharp_ui" : "ui";
                if (hud_.byImage && !hud_.watch.Known()) cleanerUiReason = "looking"; // whether the picture is of use: until then all is XeFG's
            } else if (sharp) {
                sharp = FillFrom(own, hudless ? sharper(VulkanPolicy::kSharpQuadsHudless, VulkanPolicy::kModeSharpFullHudless)
                                              : sharper(VulkanPolicy::kSharpQuads, VulkanPolicy::kModeSharpFull), pool);
                if (sharp) {
                    rep.compose = own;
                    composeMode = hudless ? "sharp_hudless" : "sharp";
                } else {
                    sharpReason = "missing_binding";
                }
            }
            if (cleanerUi) {
                // The lists are read by the frame before's compositions, and the update isn't a shader's
                for (auto* barrier : {&rep.preMapBarrier.memory, &rep.postMapBarrier.memory}) {
                    barrier->srcStageMask |= VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
                    barrier->srcAccessMask |= VK_ACCESS_2_TRANSFER_WRITE_BIT;
                    barrier->dstStageMask |= VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
                    barrier->dstAccessMask |= VK_ACCESS_2_TRANSFER_WRITE_BIT;
                }
                if (firstByImage) { // its counts are copied, and the next passes' groups come from its list
                    rep.postMapBarrier.memory.dstStageMask |= VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
                    rep.postMapBarrier.memory.dstAccessMask |= VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT;
                }
            }
        }
    } else {
        // Motion-only path: DeltaWarpMotion + DeltaCompose
        rep.warp.pipeline = warpVar->motionWarp.pipeline;
        rep.warp.layout = warpVar->motionWarp.layout;
        rep.warp.programKey = origWarp.programKey;
        rep.warp.stampKind = origWarp.stampKind;
        rep.warp.x = origWarp.x; rep.warp.y = origWarp.y; rep.warp.z = origWarp.z;
        rep.warp.pushBytes = 204u;
        rep.warp.constantsParameter = -1;
        memcpy(rep.warp.push.data(), origWarp.push.data(), 204u);
        for (uint32_t b : {0u, 2u, 3u, 4u, 5u, 6u, 8u, 64u, 67u, 68u, 130u, 131u, 132u, 192u}) {
            if (!copyFrom(rep.warp, origWarp, b, b)) return false;
        }

        rep.compose.pipeline = compVar->compose.pipeline;
        rep.compose.layout = compVar->compose.layout;
        rep.compose.programKey = rd.programKey;
        rep.compose.stampKind = rd.stampKind;
        rep.compose.x = rd.x; rep.compose.y = rd.y; rep.compose.z = 1u;
        rep.compose.pushBytes = 160u;
        rep.compose.constantsParameter = -1;
        VulkanPolicy::PackOpticalComposeConstants(rd.push.data(), origWarp.push.data(), rep.compose.push.data());
        for (uint32_t b : {0u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 10u, 11u, 12u, 64u}) {
            if (!copyFrom(rep.compose, rd, b, b)) return false;
        }
        intoGame(rep.compose);
        if (!copyFrom(rep.compose, origWarp, 0, 17) ||
            !copyFrom(rep.compose, origWarp, 2, 20) ||
            !copyFrom(rep.compose, origWarp, 3, 21) ||
            !copyFrom(rep.compose, origWarp, 192, 192) || !showInstead(rep.compose)) {
            return false;
        }
        composeMode = "pixels";
    }

    const uint32_t stepCount = static_cast<uint32_t>(window_.Size());
    const uint32_t commitW = optWin_.warpW;
    const uint32_t commitH = optWin_.warpH;
    const uint32_t commitProgram = mode.program;
    VkImage staleImages[4]{
        optWin_.u[0] ? optWin_.u[0]->image() : VK_NULL_HANDLE,
        optWin_.u[1] ? optWin_.u[1]->image() : VK_NULL_HANDLE,
        useMap && optWin_.u[2] ? optWin_.u[2]->image() : VK_NULL_HANDLE,
        useMap && optWin_.u[3] ? optWin_.u[3]->image() : VK_NULL_HANDLE,
    };

    struct CommitSink
    {
        CommandList* self;
        void EmitDispatch(const ResolvedDispatch& d) { self->EmitDispatch(d, /*forceState=*/true); }
        void EmitBarrier(const DeferredBarrier& b) { self->EmitBarrier(b.memory, b.lockRecording); }
        void EmitHudStart() { self->ResetHudLists(); }
        void EmitHudCounts() { self->CopyHudCounts(); }
    } sink{this};
    window_.Commit(sink, rep);
    if (gamePicture) device_->NoteOfferedWritten();
    if (cleanerUi && firstOfPair) {
        hud_.remembered = OpticalD3d12Policy::HudHistoryValid(uiPair, hud_.pair, true, true);
        hud_.current ^= 1u;
        hud_.pair = uiPair;
        if (hud_.made) hud_.madePair = uiPair;
    }
    if (cleanerUi && firstByImage) {
        hud_.bareCurrent ^= 1u;
        hud_.barePair = uiPair;
    }
    device_->NoteSharpHud(sharp, cleanerUi, hud_.byImage ? hud_.byAlpha || HudTier::KnowsHudless(hud_.by) : hud_.remembered, hud_.by, byQuads || ownInterface,
                          sharpReason, cleanerUiReason, nothing);
    if (useColMap) {
        colTracker_.OnColumnsConsumed();
    }
    if (useMap) {
        device_->NoteColumnSplatMapped();
    }
    if (learnedGrid.key.Valid()) {
        device_->LearnColumnSplatGrid(learnedGrid);
    }
    ReleaseWindowRefs();
    device_->ClearActiveWindowList(this);
    boundPipeline_ = VK_NULL_HANDLE;
    constantsDirty_ = 0xFFFFu;
    device_->MarkOpticalStaleImages(staleImages);
    device_->NoteOpticalCommit(useMap, composeMode, hdr, commitW, commitH, stepCount, commitProgram);
    if (turned) CurvedFrames::Count();
    return true;
}

void CommandList::DispatchRaw(UINT x, UINT y, UINT z)
{
    const uint8_t layer = pso_->tensorLayer();
    const bool aco = device_->aco() && device_->aco()->Watches(layer);
    // Inside a window it waits with the rest of it, until EmitDispatch
    if (aco && !withAco_ && !window_.IsOpen() &&
        WithAco({pso_, tables_, rootVa_, constants_, constantMasks_, x, y, z}, [&] { DispatchRaw(x, y, z); }))
        return;
    const bool cuda = device_->tensor().active() && xefg_cuda::LayerEnabled(layer);
    const bool launches = cuda || (device_->coopmat().active() && xefg_cuda::CoopMatrixLayerEnabled(layer));
    if (launches && !window_.IsOpen()) {
        CheckColumnSplatConflictOnPsoTables(cuda ? "tensor" : "coopmat");
        if (Launch(*pso_, tables_, constants_, constantMasks_, x, y, z)) {
            for (const auto& range : pso_->ranges())
                if (const auto* table = tables_[range.parameter]; table && table[range.offset].kind == DescriptorKind::UavBuffer && table[range.offset].resource)
                    table[range.offset].resource->NoteWrite();
            return;
        }
    }
    ResolvedDispatch rd;
    if (!ResolveDispatch(x, y, z, rd)) return;
    if (const PipelineState* padded = pso_->paddedSplat(); padded && device_->IsSplatPadded()) {
        rd.pipeline = padded->pipeline();
        rd.layout = padded->layout();
    }

    const auto role = pso_->opticalRole();
    if (role == PipelineState::OpticalRole::Splat4004 || role == PipelineState::OpticalRole::Splat4000) {
        if (window_.IsOpen()) FlushWindow("splat");
        if (TryColumnSplat(rd)) return;
        EmitDispatch(rd, /*forceState=*/false);
        return;
    }
    if (role == PipelineState::OpticalRole::Warp7423) {
        if (!device_->IsOpticalComposeSuspended() && !device_->IsDeltaWarpSuspended())
            device_->NoteOpticalWarpSeen();
        if (window_.IsOpen()) FlushWindow("second_warp");
        if (device_->IsOpticalComposeActive() && TryOpenOpticalWindow(rd))
            return;
        EmitDispatch(rd, /*forceState=*/false);
        return;
    }

    if (window_.IsOpen()) {
        if (role == PipelineState::OpticalRole::Compose7475) {
            if (TryCommitOpticalComposition(rd))
                return;
            FlushWindow("no_match");
            EmitDispatch(rd, /*forceState=*/false);
            return;
        }
        if (launches || aco) {
            // Put off like the rest of the window, and launched where its shader would be recorded
            launches_.push_back({pso_, tables_, rootVa_, constants_, constantMasks_, x, y, z});
            rd.launch = static_cast<uint32_t>(launches_.size());
        }
        if (CheckWindowDispatchConflict(rd)) {
            EmitDispatch(rd, /*forceState=*/false);
            return;
        }
        if (!window_.Push(rd)) {
            FlushWindow("too_long");
            EmitDispatch(rd, /*forceState=*/false);
            return;
        }
        for (uint32_t i = 0; i < rd.bindingCount; ++i) {
            if (rd.bindings[i].isImage && rd.bindings[i].isUav && rd.resources[i] &&
                !rd.resources[i]->IsBuffer() && rd.resources[i]->image()) {
                optWin_.writtenImages.push_back(rd.resources[i]->image());
            }
        }
        return;
    }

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
    bool hasAliasing = false;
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
            hasAliasing = true;
            memory.srcStageMask |= VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            memory.srcAccessMask |= VK_ACCESS_2_MEMORY_WRITE_BIT;
            memory.dstStageMask |= VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            memory.dstAccessMask |= VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
            needed = true;
            break;
        }
    }
    if (!needed) return;
    if (hasAliasing) {
        FlushWindow("aliasing");
        if (colTracker_.state != xvk_columns::ListState::Idle && !DropConsumedColumns())
            UndoColumns("aliasing");
    }
    EmitOrDeferBarrier(memory, /*lockRecording=*/false);
}

void STDMETHODCALLTYPE CommandList::CopyBufferRegion(ID3D12Resource* dst, UINT64 dstOffset, ID3D12Resource* src, UINT64 srcOffset, UINT64 bytes)
{
    if (!recording_ || failed_) return;
    FlushWindow("copy");
    SettleSkipper();
    MarkSkipperUnknown();
    auto* d = Own<Resource>(dst);
    auto* s = Own<Resource>(src);
    if (!d->IsBuffer() || !s->IsBuffer()) { Fail("CopyBufferRegion on a texture"); return; }
    CheckColumnSplatConflictOnResource(s, "copy");
    CheckColumnSplatConflictOnResource(d, "copy");
    colTracker_.InvalidateClear(uint64_t(reinterpret_cast<uintptr_t>(d->buffer())));
    d->NoteWrite();
    PassStampScope passStamp(*device_, buffer_, 0, 2u);
    VkBufferCopy region{srcOffset, dstOffset, bytes};
    device_->vk().vkCmdCopyBuffer(buffer_, s->buffer(), d->buffer(), 1, &region);
}

// D3D12 has no state for it: the CPU sees what was copied to a readback buffer once the GPU is done, and Vulkan wants to be told
void CommandList::PublishCopiesToHost()
{
    if (!recording_ || failed_) return;
    VkMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    barrier.srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
    barrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    barrier.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
    barrier.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
    EmitBarrier(barrier, true, true);
}

void STDMETHODCALLTYPE CommandList::CopyResource(ID3D12Resource* dst, ID3D12Resource* src)
{
    if (!recording_ || failed_) return;
    FlushWindow("copy");
    SettleSkipper();
    MarkSkipperUnknown();
    auto* d = Own<Resource>(dst);
    auto* s = Own<Resource>(src);
    const auto& vk = device_->vk();
    if (d->IsBuffer() != s->IsBuffer()) { Fail("CopyResource between a buffer and a texture"); return; }
    CheckColumnSplatConflictOnResource(s, "copy");
    CheckColumnSplatConflictOnResource(d, "copy");
    if (d->IsBuffer() && d->buffer())
        colTracker_.InvalidateClear(uint64_t(reinterpret_cast<uintptr_t>(d->buffer())));
    if (!s->IsBuffer() && s->image() && device_->IsOpticalStaleImage(s->image()))
        device_->DisableOpticalCompose("stale_read", 0);
    if (!d->IsBuffer() && d->image())
        device_->ClearOpticalStaleImage(d->image());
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
    FlushWindow("copy");
    SettleSkipper();
    MarkSkipperUnknown();
    if (!dst || !src) { Fail("CopyTextureRegion arguments"); return; }
    auto* d = Own<Resource>(dst->pResource);
    auto* s = Own<Resource>(src->pResource);
    CheckColumnSplatConflictOnResource(s, "copy");
    CheckColumnSplatConflictOnResource(d, "copy");
    if (d && d->IsBuffer() && d->buffer())
        colTracker_.InvalidateClear(uint64_t(reinterpret_cast<uintptr_t>(d->buffer())));
    if (s && !s->IsBuffer() && s->image() && device_->IsOpticalStaleImage(s->image()))
        device_->DisableOpticalCompose("stale_read", 0);
    if (d && !d->IsBuffer() && d->image())
        device_->ClearOpticalStaleImage(d->image());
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
    FlushWindow("clear");
    SettleSkipper();
    MarkSkipperUnknown();
    const Descriptor& d = *At(cpu);
    if (d.kind == DescriptorKind::UavImage && resource && !resource->IsBuffer() && resource->image())
        device_->ClearOpticalStaleImage(resource->image());
    const auto& vk = device_->vk();
    // A splat buffer that still has columns from a list before: XeFG clears it for its next splat, and reads nothing of them
    if (d.kind == DescriptorKind::UavBuffer)
        device_->ClearDeviceColumnarBuffer(d.buffer.buffer);
    // Another resource in the splat's memory: before it is cleared, not at its first use, which would write over it
    if (resource && !(resource->IsBuffer() && resource->buffer() && savedColSplat_.splatRes &&
                      resource->buffer() == savedColSplat_.splatRes->buffer()))
        CheckColumnSplatConflictOnResource(resource, "clear");
    if (d.kind == DescriptorKind::UavBuffer) {
        const uint64_t bufHandle = uint64_t(reinterpret_cast<uintptr_t>(d.buffer.buffer));
        const xvk_columns::BufferKey key{bufHandle, d.buffer.offset};
        if (colTracker_.OnBeforeClear(key, d.buffer.range)) {
            UndoColumns("partial_clear");
        } else if (colTracker_.state == xvk_columns::ListState::Idle && savedColSplat_.valid) {
            ReleaseSavedColumnSplat();
        }
        uint64_t fillRange = d.buffer.range;
        if (resource) {
            fillRange = device_->ExtendColumnSplatClear(key, d.buffer.range, fillValue, resource->size());
            resource->NoteWrite();
        }
        PassStampScope passStamp(*device_, buffer_, 0, 5u);
        vk.vkCmdFillBuffer(buffer_, d.buffer.buffer, d.buffer.offset, fillRange, fillValue);
        colTracker_.OnAfterClear(key, fillRange, fillValue);
        return;
    }
    PassStampScope passStamp(*device_, buffer_, 0, 5u);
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
    FlushWindow("query");
    SettleSkipper();
    MarkSkipperUnknown();
    if (type != D3D12_QUERY_TYPE_TIMESTAMP) { Unimplemented("EndQuery(non-timestamp)"); return; }
    const VkQueryPool pool = Own<QueryHeap>(heap)->pool();
    device_->vk().vkCmdResetQueryPool(buffer_, pool, index, 1);
    device_->vk().vkCmdWriteTimestamp2(buffer_, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, pool, index);
}

void STDMETHODCALLTYPE CommandList::ResolveQueryData(ID3D12QueryHeap* heap, D3D12_QUERY_TYPE type, UINT start, UINT count, ID3D12Resource* dst,
    UINT64 offset)
{
    if (!recording_ || failed_) return;
    FlushWindow("query");
    SettleSkipper();
    MarkSkipperUnknown();
    if (type != D3D12_QUERY_TYPE_TIMESTAMP) { Unimplemented("ResolveQueryData(non-timestamp)"); return; }
    device_->vk().vkCmdCopyQueryPoolResults(buffer_, Own<QueryHeap>(heap)->pool(), start, count, Own<Resource>(dst)->buffer(), offset, 8,
                                            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    void* mapped = nullptr;
    if (SUCCEEDED(dst->Map(0, nullptr, &mapped)) && mapped) PublishCopiesToHost();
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

void STDMETHODCALLTYPE DotPortCopyBuffer(ID3D12GraphicsCommandList* l, ID3D12Resource* to, UINT64 toOffset, ID3D12Resource* from, UINT64 fromOffset, UINT64 bytes)
{
    auto* own = Own<CommandList>(l);
    if (!own) return;
    ScopedDotPortCallback guard(own);
    own->CopyBufferRegion(to, toOffset, from, fromOffset, bytes);
    void* mapped = nullptr;
    if (SUCCEEDED(to->Map(0, nullptr, &mapped)) && mapped) own->PublishCopiesToHost();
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

void SetPairFrames(uint32_t first, uint32_t count) noexcept
{
    xefg_deep_reuse::Frame frame;
    frame.place = first;
    frame.count = count;
    xefg_dp4a_port::BeginPairFrames(frame);
}

void DescribePair(const void* context, const float before[16], const float now[16], bool cut) noexcept
{
    xefg_dp4a_port::DescribePair(reinterpret_cast<uintptr_t>(context), xefg_deep_reuse::TurnBetween(before, now), cut);
}

bool BeginDotPort(ID3D12GraphicsCommandList* list, uint32_t waveSize, int32_t model) noexcept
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
    orig.copyBuffer = &DotPortCopyBuffer;

    xefg_dp4a_port::RunConfig cfg{};
    cfg.backend = xefg_network_port::NetworkPortBackend::DotProduct;
    cfg.dotWaveSize = waveSize;
    cfg.model = model;
    cfg.vulkan = true;
    if (xefg_dp4a_port::HasFailedVulkanFastVariant())
        dev->DisableFastNetworksPipelineFailed();
    VulkanDp4aPolicy::FastNetworksGateInput fnIn{};
    fnIn.iniEnabled = dev->IsFastNetworksEnabled();
    fnIn.envSet = dev->IsFastNetworksEnvSet();
    fnIn.envValue = dev->IsFastNetworksEnvVal();
    fnIn.isRdna2 = dev->IsRdna2() || dev->DotKernelTest() != 0u;
    fnIn.others = !fnIn.isRdna2;
    fnIn.waveSize = waveSize;
    fnIn.hasFastPayload = dev->programs().FastDotTables().valid;
    fnIn.pipelineFailed = dev->IsFastNetworksPipelineFailed();
    fnIn.llpcKernels = dev->HasLlpcKernels();
    const auto fnDec = VulkanDp4aPolicy::ResolveFastNetworksGate(fnIn);
    const bool useFast = fnDec.enabled && !dev->IsFastNetworksSuspended();
    dev->RecordFastNetworksState(fnDec.enabled, fnDec.reason);
    cfg.vulkanTables = useFast ? &dev->programs().FastDotTables() : &dev->programs().DotTables();
    cfg.vulkanUsualTables = useFast ? &dev->programs().DotTables() : nullptr;
    cfg.timed = dev->DotKernelTest() == 0u; // the workflow looks at the faster kernels then
    if (dev->DotKernelTest() != 0u) {
        cfg.software = true;
        cfg.trialWait = 6u;
        cfg.trialFails = dev->DotKernelTest() == 2u ? ~0u : 0u;
        cfg.takes[1] = dev->DotKernelTest() == 3u ? 2.0 : 0.5;
    }
    cfg.readVulkanVariant = &ReadVulkanDotVariant;
    cfg.shaderInt16 = dev->shaderInt16Enabled();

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
