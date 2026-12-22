#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Phase 0 Dispatch Graph + Per-Dispatch GPU Timing Dumper (v17r51).
// Disabled by default (XEFG_DISPATCH_DUMP=1 enables a single one-shot capture at ExecuteDot4
// call #120, configurable via XEFG_DISPATCH_DUMP_AT=n). Writes dispatch_graph_<W>x<H>_m<model>_<arch>.tsv
// next to the module log after non-blocking timestamp readback, then permanently disarms.

#include "DispatchGraphPolicy.h"
#include "MfgUNetChainRuntime.h"
#include "../AdapterIdentity.h"

#include <d3d12.h>
#include <wrl/client.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace xefg_dispatch_dump
{

using Microsoft::WRL::ComPtr;

// Private data GUID attached to provider compute PSOs when XEFG_DISPATCH_DUMP=1.
inline constexpr GUID kDumpPsoTagGuid = {0xa4e27b19, 0x3c61, 0x4d82, {0x91,0x5a,0x7c,0x0e,0x8b,0x44,0x2f,0x61}};
// Standard D3D12 WKPDID_D3DDebugObjectName / WKPDID_D3DDebugObjectNameW GUIDs (avoid dxguid.lib dependency).
inline constexpr GUID kDebugNameAsciiGuid = {0x429b8c22, 0x9188, 0x4b0c, {0x87,0x42,0xac,0xb0,0xbf,0x85,0xc2,0x00}};
inline constexpr GUID kDebugNameWideGuid  = {0x79819201, 0x87c4, 0x4898, {0x9e,0x43,0x37,0x86,0x1d,0x1d,0x73,0x8a}};

struct DescriptorBinding
{
    uint64_t resourcePtr{0};
    ResourceAccess access{ResourceAccess::Srv};
    std::string debugName;
    uint32_t width{0};
    uint32_t height{0};
    uint32_t format{0};
};

using CreateSrvFn = void(STDMETHODCALLTYPE*)(ID3D12Device*, ID3D12Resource*, const D3D12_SHADER_RESOURCE_VIEW_DESC*, D3D12_CPU_DESCRIPTOR_HANDLE);
using CreateUavFn = void(STDMETHODCALLTYPE*)(ID3D12Device*, ID3D12Resource*, ID3D12Resource*, const D3D12_UNORDERED_ACCESS_VIEW_DESC*, D3D12_CPU_DESCRIPTOR_HANDLE);
using CopyDescFn = void(STDMETHODCALLTYPE*)(ID3D12Device*, UINT, const D3D12_CPU_DESCRIPTOR_HANDLE*, const UINT*, UINT, const D3D12_CPU_DESCRIPTOR_HANDLE*, const UINT*, D3D12_DESCRIPTOR_HEAP_TYPE);
using CopyDescSimpleFn = void(STDMETHODCALLTYPE*)(ID3D12Device*, UINT, D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DESCRIPTOR_HEAP_TYPE);

struct DeviceDescriptorOrig
{
    CreateSrvFn createSrv{};
    CreateUavFn createUav{};
    CopyDescFn copyDesc{};
    CopyDescSimpleFn copyDescSimple{};
};

class Dumper
{
public:
    using LogFn = void (*)(const char* stage, const std::string& fields) noexcept;
    using RetireFn = void (*)(ComPtr<ID3D12Resource>&& res) noexcept;

    bool IsEnabled() const noexcept
    {
        return enabled_.load(std::memory_order_acquire) && !done_.load(std::memory_order_acquire);
    }

    bool IsCapturing() const noexcept
    {
        return capturing_.load(std::memory_order_acquire);
    }

    void Initialize(ID3D12Device* device, const std::filesystem::path& outputDir,
                    const char* archTag, LogFn logFn, RetireFn retireFn) noexcept
    {
        static const bool envEnabled = ReadEnvOn(L"XEFG_DISPATCH_DUMP");
        if (!envEnabled || !device)
            return;

        std::lock_guard lock(mutex_);
        if (initialized_)
            return;
        initialized_ = true;
        device_ = device;
        outputDir_ = outputDir;
        archTag_ = archTag ? archTag : "unknown";
        logFn_ = logFn;
        retireFn_ = retireFn;
        descInc_ = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        dumpAt_ = ReadEnvU32(L"XEFG_DISPATCH_DUMP_AT", kDefaultDumpAt);
        if (dumpAt_ == 0u)
            dumpAt_ = 1u;
        dumpCount_ = std::clamp(ReadEnvU32(L"XEFG_DISPATCH_DUMP_COUNT", 1u), 1u, kMaxDumpCount);

        InstallDeviceDescriptorHooks(device);
        enabled_.store(true, std::memory_order_release);
        if (logFn_)
            logFn_("dispatch_dump", "\"state\":\"armed\",\"dump_at\":" + std::to_string(dumpAt_) + ",\"dump_count\":" + std::to_string(dumpCount_));
    }

    void TagProviderPso(ID3D12PipelineState* pso, const D3D12_COMPUTE_PIPELINE_STATE_DESC* desc) noexcept
    {
        if (!IsEnabled() || !pso || !desc || !desc->CS.pShaderBytecode || desc->CS.BytecodeLength == 0)
            return;
        try
        {
            const uint64_t h = Fnv1a64(desc->CS.pShaderBytecode, desc->CS.BytecodeLength);
            const std::string tag = FormatStockPsoTag(desc->CS.BytecodeLength, h);
            (void)pso->SetPrivateData(kDumpPsoTagGuid, static_cast<UINT>(tag.size() + 1u), tag.c_str());
        }
        catch (...)
        {
        }
    }

    void OnContextReset() noexcept
    {
        if (!IsEnabled())
            return;
        std::lock_guard lock(mutex_);
        if (!readbackPending_ && captures_.empty())
            execCount_ = 0u;
    }

    // Called at top of ExecuteDot4 (before XeFG::Execute).
    // Returns true if this ExecuteDot4 invocation should be captured.
    bool BeginExecute(ID3D12GraphicsCommandList* list, uint32_t outW, uint32_t outH, int32_t model,
                      uint32_t frameIndex = 0u, uint32_t frameCount = 0u) noexcept
    {
        if (!IsEnabled() || !list)
            return false;

        std::lock_guard lock(mutex_);
        if (done_.load(std::memory_order_acquire))
            return false;

        if (readbackPending_)
        {
            PollReadbackUnlocked();
            return false;
        }

        ++execCount_;
        if (!ShouldStartMultiDump(execCount_, dumpAt_, frameIndex, static_cast<uint32_t>(captures_.size()), dumpCount_))
            return false;

        if (captures_.empty() && !PrepareTimestampResourcesUnlocked(list, dumpCount_))
        {
            done_.store(true, std::memory_order_release);
            enabled_.store(false, std::memory_order_release);
            if (logFn_)
                logFn_("dispatch_dump", "\"state\":\"failed\",\"reason\":\"query_heap_alloc\"");
            return false;
        }

        CaptureSlot slot{};
        slot.execCall = execCount_;
        slot.w = outW;
        slot.h = outH;
        slot.model = model;
        slot.frameIndex = frameIndex;
        slot.frameCount = frameCount;
        slot.queryBase = static_cast<uint32_t>(captures_.size()) * kMaxDumpDispatches * 2u;
        slot.records.reserve(128);
        captures_.push_back(std::move(slot));
        barriersSinceLast_ = 0u;
        boundHeapGpuStart_ = 0u;
        boundHeapCpuStart_ = 0u;
        boundHeapDescCount_ = 0u;
        capturing_.store(true, std::memory_order_release);
        return true;
    }

    void OnSetDescriptorHeaps(UINT numHeaps, ID3D12DescriptorHeap* const* heaps) noexcept
    {
        if (!IsCapturing() || !heaps)
            return;
        for (UINT i = 0; i < numHeaps; ++i)
        {
            ID3D12DescriptorHeap* h = heaps[i];
            if (!h)
                continue;
            const auto desc = h->GetDesc();
            if (desc.Type == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
            {
                boundHeapGpuStart_ = h->GetGPUDescriptorHandleForHeapStart().ptr;
                boundHeapCpuStart_ = h->GetCPUDescriptorHandleForHeapStart().ptr;
                boundHeapDescCount_ = desc.NumDescriptors;
                break;
            }
        }
    }

    void OnResourceBarrier(UINT numBarriers) noexcept
    {
        if (!IsCapturing())
            return;
        barriersSinceLast_ += numBarriers;
    }

    // Called immediately BEFORE the dispatch executes. Returns the recorded dispatch index,
    // or UINT32_MAX if capacity was reached.
    uint32_t BeforeDispatch(ID3D12GraphicsCommandList* list,
                            uint8_t layer1Based,
                            DispatchMode mode,
                            const char* layerName,
                            ID3D12PipelineState* currentPso,
                            UINT gx, UINT gy, UINT gz,
                            const xefg_unet_chain::ComputeRootState& hostRootState,
                            uint64_t param0TablePtr,
                            uint64_t param1TablePtr) noexcept
    {
        if (!IsCapturing() || !list)
            return UINT32_MAX;

        std::lock_guard lock(mutex_);
        if (captures_.empty())
            return UINT32_MAX;
        auto& cur = captures_.back();
        const uint32_t idx = static_cast<uint32_t>(cur.records.size());
        if (idx >= kMaxDumpDispatches)
            return UINT32_MAX;

        DispatchRecord rec{};
        rec.index = idx;
        rec.frameIndex = cur.frameIndex;
        rec.frameCount = cur.frameCount;
        rec.layer1Based = layer1Based;
        rec.group = ClassifyLayerGroup(layer1Based);
        rec.mode = mode;
        if (layerName && layerName[0])
        {
            rec.name = layerName;
        }
        else if (currentPso)
        {
            char tagBuf[96]{};
            UINT tagSz = sizeof(tagBuf) - 1u;
            if (SUCCEEDED(currentPso->GetPrivateData(kDumpPsoTagGuid, &tagSz, tagBuf)) && tagSz > 0)
                rec.name = tagBuf;
            else
                rec.name = "stock:untagged";
        }
        else
        {
            rec.name = "stock:null_pso";
        }
        rec.gx = gx;
        rec.gy = gy;
        rec.gz = gz;
        rec.barriersBefore = barriersSinceLast_;
        barriersSinceLast_ = 0u;

        // Collect all root constants currently bound in ComputeRootState.
        for (uint32_t p = 0; p < xefg_unet_chain::ComputeRootState::kMaxParams; ++p)
        {
            const auto& param = hostRootState.params[p];
            if (param.kind == xefg_unet_chain::ComputeRootState::Kind::Constants && param.validMask != 0ull)
            {
                uint32_t highest = 0u;
                for (uint32_t w = 0; w < xefg_unet_chain::ComputeRootState::kMaxConstWords; ++w)
                {
                    if ((param.validMask & (1ull << w)) != 0ull)
                        highest = w + 1u;
                }
                for (uint32_t w = 0; w < highest; ++w)
                    rec.rootConsts.push_back(param.words[w]);
            }
        }

        // Resolve descriptor table slots for param 0 and param 1.
        const uint32_t p0Slots = (layer1Based > 0u) ? 3u : 4u;
        const uint32_t p1Slots = (layer1Based > 0u) ? 3u : 4u;
        AppendTableResourcesUnlocked(0u, param0TablePtr, p0Slots, rec.resources);
        AppendTableResourcesUnlocked(1u, param1TablePtr, p1Slots, rec.resources);

        cur.records.push_back(std::move(rec));

        if (queryHeap_)
            list->EndQuery(queryHeap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, cur.queryBase + idx * 2u);
        return idx;
    }

    void AfterDispatch(ID3D12GraphicsCommandList* list, uint32_t idx) noexcept
    {
        if (!IsCapturing() || !list || idx == UINT32_MAX || idx >= kMaxDumpDispatches)
            return;
        std::lock_guard lock(mutex_);
        if (!captures_.empty() && queryHeap_)
            list->EndQuery(queryHeap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, captures_.back().queryBase + idx * 2u + 1u);
    }

    void EndExecute(ID3D12GraphicsCommandList* list) noexcept
    {
        if (!IsCapturing())
            return;

        std::lock_guard lock(mutex_);
        capturing_.store(false, std::memory_order_release);
        if (!captures_.empty())
        {
            const auto& cur = captures_.back();
            const uint32_t count = static_cast<uint32_t>(cur.records.size());
            if (count > 0u && list && queryHeap_ && readbackBuf_)
            {
                list->ResolveQueryData(queryHeap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP,
                    cur.queryBase, count * 2u, readbackBuf_.Get(), uint64_t(cur.queryBase) * sizeof(uint64_t));
            }
        }
        if (captures_.size() < dumpCount_)
            return;

        bool anyDispatches = false;
        for (const auto& slot : captures_)
            if (!slot.records.empty()) { anyDispatches = true; break; }
        if (anyDispatches && queryHeap_ && readbackBuf_)
        {
            readbackPending_ = true;
            readbackWaitFrames_ = 0u;
        }
        else
        {
            WriteAllDumpFilesUnlocked(/*timedOut=*/false);
            FinishAndDisarmUnlocked();
        }
    }

private:
    static bool ReadEnvOn(const wchar_t* name) noexcept
    {
        wchar_t buf[16]{};
        const DWORD len = GetEnvironmentVariableW(name, buf, static_cast<DWORD>(std::size(buf)));
        return len > 0 && len < std::size(buf) &&
               (buf[0] == L'1' || _wcsicmp(buf, L"on") == 0 || _wcsicmp(buf, L"true") == 0);
    }

    static uint32_t ReadEnvU32(const wchar_t* name, uint32_t fallback) noexcept
    {
        wchar_t buf[24]{};
        const DWORD len = GetEnvironmentVariableW(name, buf, static_cast<DWORD>(std::size(buf)));
        if (len == 0 || len >= std::size(buf))
            return fallback;
        wchar_t* end = nullptr;
        const unsigned long v = wcstoul(buf, &end, 10);
        return (end && end != buf) ? static_cast<uint32_t>(v) : fallback;
    }

    static std::string ReadResourceDebugName(ID3D12Resource* res) noexcept
    {
        if (!res)
            return {};
        try
        {
            wchar_t wbuf[128]{};
            UINT wsz = sizeof(wbuf) - sizeof(wchar_t);
            if (SUCCEEDED(res->GetPrivateData(kDebugNameWideGuid, &wsz, wbuf)) && wsz >= sizeof(wchar_t))
            {
                wbuf[std::min<size_t>(wsz / sizeof(wchar_t), std::size(wbuf) - 1u)] = L'\0';
                return adapter_identity::WideToAsciiJson(wbuf, 64);
            }
            char abuf[128]{};
            UINT asz = sizeof(abuf) - 1u;
            if (SUCCEEDED(res->GetPrivateData(kDebugNameAsciiGuid, &asz, abuf)) && asz > 0u)
            {
                abuf[std::min<size_t>(asz, std::size(abuf) - 1u)] = '\0';
                std::string out;
                for (const char* p = abuf; *p && out.size() < 64; ++p)
                {
                    if (*p >= 0x20 && *p < 0x7F && *p != '\t' && *p != ';' && *p != ',')
                        out.push_back(*p);
                }
                return out;
            }
        }
        catch (...)
        {
        }
        return {};
    }

    static DescriptorBinding MakeBinding(ID3D12Resource* res, ResourceAccess access) noexcept
    {
        DescriptorBinding b{};
        b.access = access;
        if (!res)
            return b;
        b.resourcePtr = reinterpret_cast<uint64_t>(res);
        b.debugName = ReadResourceDebugName(res);
        const auto d = res->GetDesc();
        b.width = static_cast<uint32_t>(d.Width);
        b.height = d.Height;
        b.format = static_cast<uint32_t>(d.Format);
        return b;
    }

    // ---- Device descriptor hooks (installed ONLY when XEFG_DISPATCH_DUMP=1) ----
    static inline std::mutex sDescMutex;
    static inline std::unordered_map<uint64_t, DescriptorBinding> sCpuMap;
    static inline DeviceDescriptorOrig sDevOrig{};
    static inline UINT sDescInc{0};
    static inline void** sPatchedDevVtable{nullptr};

    static void STDMETHODCALLTYPE HookCreateSrv(ID3D12Device* self, ID3D12Resource* res,
                                                const D3D12_SHADER_RESOURCE_VIEW_DESC* desc,
                                                D3D12_CPU_DESCRIPTOR_HANDLE dst)
    {
        sDevOrig.createSrv(self, res, desc, dst);
        if (dst.ptr)
        {
            auto b = MakeBinding(res, ResourceAccess::Srv);
            std::lock_guard lock(sDescMutex);
            if (b.resourcePtr)
                sCpuMap[dst.ptr] = std::move(b);
            else
                sCpuMap.erase(dst.ptr);
        }
    }

    static void STDMETHODCALLTYPE HookCreateUav(ID3D12Device* self, ID3D12Resource* res, ID3D12Resource* counter,
                                                const D3D12_UNORDERED_ACCESS_VIEW_DESC* desc,
                                                D3D12_CPU_DESCRIPTOR_HANDLE dst)
    {
        sDevOrig.createUav(self, res, counter, desc, dst);
        if (dst.ptr)
        {
            auto b = MakeBinding(res, ResourceAccess::Uav);
            std::lock_guard lock(sDescMutex);
            if (b.resourcePtr)
                sCpuMap[dst.ptr] = std::move(b);
            else
                sCpuMap.erase(dst.ptr);
        }
    }

    static void STDMETHODCALLTYPE HookCopyDescriptorsSimple(ID3D12Device* self, UINT num,
                                                            D3D12_CPU_DESCRIPTOR_HANDLE dstStart,
                                                            D3D12_CPU_DESCRIPTOR_HANDLE srcStart,
                                                            D3D12_DESCRIPTOR_HEAP_TYPE type)
    {
        sDevOrig.copyDescSimple(self, num, dstStart, srcStart, type);
        if (type == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV && sDescInc > 0u && num > 0u)
        {
            std::lock_guard lock(sDescMutex);
            for (UINT i = 0; i < num; ++i)
            {
                const uint64_t srcPtr = srcStart.ptr + uint64_t(i) * sDescInc;
                const uint64_t dstPtr = dstStart.ptr + uint64_t(i) * sDescInc;
                auto it = sCpuMap.find(srcPtr);
                if (it != sCpuMap.end())
                    sCpuMap[dstPtr] = it->second;
                else
                    sCpuMap.erase(dstPtr);
            }
        }
    }

    static void STDMETHODCALLTYPE HookCopyDescriptors(ID3D12Device* self,
                                                      UINT numDstRanges, const D3D12_CPU_DESCRIPTOR_HANDLE* dstStarts, const UINT* dstSizes,
                                                      UINT numSrcRanges, const D3D12_CPU_DESCRIPTOR_HANDLE* srcStarts, const UINT* srcSizes,
                                                      D3D12_DESCRIPTOR_HEAP_TYPE type)
    {
        sDevOrig.copyDesc(self, numDstRanges, dstStarts, dstSizes, numSrcRanges, srcStarts, srcSizes, type);
        if (type != D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV || sDescInc == 0u || !dstStarts || !srcStarts)
            return;

        std::lock_guard lock(sDescMutex);
        UINT dstR = 0, dstOff = 0, srcR = 0, srcOff = 0;
        while (dstR < numDstRanges && srcR < numSrcRanges)
        {
            const UINT dstLim = dstSizes ? dstSizes[dstR] : 1u;
            const UINT srcLim = srcSizes ? srcSizes[srcR] : 1u;
            if (dstOff >= dstLim) { ++dstR; dstOff = 0; continue; }
            if (srcOff >= srcLim) { ++srcR; srcOff = 0; continue; }

            const uint64_t srcPtr = srcStarts[srcR].ptr + uint64_t(srcOff) * sDescInc;
            const uint64_t dstPtr = dstStarts[dstR].ptr + uint64_t(dstOff) * sDescInc;
            auto it = sCpuMap.find(srcPtr);
            if (it != sCpuMap.end())
                sCpuMap[dstPtr] = it->second;
            else
                sCpuMap.erase(dstPtr);
            ++dstOff;
            ++srcOff;
        }
    }

    void InstallDeviceDescriptorHooks(ID3D12Device* device) noexcept
    {
        if (!device || descInc_ == 0u)
            return;
        void** vtable = *reinterpret_cast<void***>(device);
        if (!vtable || sPatchedDevVtable == vtable)
            return;

        // ID3D12Device vtable slots: CreateSRV(18), CreateUAV(19), CopyDescriptors(23), CopyDescriptorsSimple(24).
        constexpr size_t kCreateSrv = 18, kCreateUav = 19, kCopyDesc = 23, kCopyDescSimple = 24;
        if (!vtable[kCreateSrv] || !vtable[kCreateUav] || !vtable[kCopyDesc] || !vtable[kCopyDescSimple])
            return;

        sDescInc = descInc_;
        sDevOrig.createSrv = reinterpret_cast<CreateSrvFn>(vtable[kCreateSrv]);
        sDevOrig.createUav = reinterpret_cast<CreateUavFn>(vtable[kCreateUav]);
        sDevOrig.copyDesc = reinterpret_cast<CopyDescFn>(vtable[kCopyDesc]);
        sDevOrig.copyDescSimple = reinterpret_cast<CopyDescSimpleFn>(vtable[kCopyDescSimple]);

        {
            static const bool pinned = []() noexcept {
                HMODULE selfMod = nullptr;
                return GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN,
                    reinterpret_cast<LPCWSTR>(&HookCreateSrv), &selfMod) != 0;
            }();
            (void)pinned;
        }
        DWORD oldProt = 0;
        if (!VirtualProtect(&vtable[kCreateSrv], (kCopyDescSimple - kCreateSrv + 1u) * sizeof(void*), PAGE_READWRITE, &oldProt))
            return;
        vtable[kCreateSrv] = reinterpret_cast<void*>(&HookCreateSrv);
        vtable[kCreateUav] = reinterpret_cast<void*>(&HookCreateUav);
        vtable[kCopyDesc] = reinterpret_cast<void*>(&HookCopyDescriptors);
        vtable[kCopyDescSimple] = reinterpret_cast<void*>(&HookCopyDescriptorsSimple);
        DWORD ignored = 0;
        VirtualProtect(&vtable[kCreateSrv], (kCopyDescSimple - kCreateSrv + 1u) * sizeof(void*), oldProt, &ignored);
        sPatchedDevVtable = vtable;
    }

    void AppendTableResourcesUnlocked(uint8_t tableParam, uint64_t gpuTablePtr, uint32_t maxSlots,
                                      std::vector<ResourceSlotRecord>& out) const noexcept
    {
        if (gpuTablePtr == 0u || boundHeapGpuStart_ == 0u || boundHeapCpuStart_ == 0u || descInc_ == 0u)
            return;
        if (gpuTablePtr < boundHeapGpuStart_)
            return;
        const uint64_t delta = gpuTablePtr - boundHeapGpuStart_;
        if ((delta % descInc_) != 0u)
            return;
        const uint64_t baseIndex = delta / descInc_;
        if (baseIndex >= boundHeapDescCount_)
            return;

        std::lock_guard descLock(sDescMutex);
        for (uint32_t s = 0; s < maxSlots; ++s)
        {
            if (baseIndex + s >= boundHeapDescCount_)
                break;
            const uint64_t cpuPtr = boundHeapCpuStart_ + (baseIndex + s) * descInc_;
            auto it = sCpuMap.find(cpuPtr);
            if (it == sCpuMap.end() || it->second.resourcePtr == 0u)
                continue;
            ResourceSlotRecord rec{};
            rec.tableParam = tableParam;
            rec.slotIndex = static_cast<uint8_t>(s);
            rec.access = it->second.access;
            rec.resourcePtr = it->second.resourcePtr;
            rec.debugName = it->second.debugName;
            rec.width = it->second.width;
            rec.height = it->second.height;
            rec.format = it->second.format;
            out.push_back(std::move(rec));
        }
    }

    bool PrepareTimestampResourcesUnlocked(ID3D12GraphicsCommandList* list, uint32_t slotCount) noexcept
    {
        if (!device_ || !list || slotCount == 0u)
            return false;

        const uint32_t totalQueries = slotCount * kMaxDumpDispatches * 2u;
        D3D12_QUERY_HEAP_DESC qhd{};
        qhd.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
        qhd.Count = totalQueries;
        if (FAILED(device_->CreateQueryHeap(&qhd, IID_PPV_ARGS(&queryHeap_))) || !queryHeap_)
            return false;

        D3D12_HEAP_PROPERTIES hp{};
        hp.Type = D3D12_HEAP_TYPE_READBACK;
        D3D12_RESOURCE_DESC rd{};
        rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        rd.Width = uint64_t(totalQueries) * sizeof(uint64_t);
        rd.Height = 1u;
        rd.DepthOrArraySize = 1u;
        rd.MipLevels = 1u;
        rd.SampleDesc.Count = 1u;
        rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        if (FAILED(device_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd,
                                                    D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                                    IID_PPV_ARGS(&readbackBuf_))) || !readbackBuf_)
        {
            queryHeap_.Reset();
            return false;
        }

        void* ptr = nullptr;
        if (FAILED(readbackBuf_->Map(0, nullptr, &ptr)) || !ptr)
        {
            readbackBuf_.Reset();
            queryHeap_.Reset();
            return false;
        }
        rbMapped_ = static_cast<uint64_t*>(ptr);
        for (uint32_t i = 0; i < totalQueries; ++i)
            rbMapped_[i] = kTimestampSentinel;

        // Query GPU timestamp frequency for the matching command list type (DIRECT vs COMPUTE).
        freqHz_ = 0u;
        D3D12_COMMAND_QUEUE_DESC qd{};
        qd.Type = list->GetType();
        ComPtr<ID3D12CommandQueue> tmpQueue;
        if (SUCCEEDED(device_->CreateCommandQueue(&qd, IID_PPV_ARGS(&tmpQueue))) && tmpQueue)
            (void)tmpQueue->GetTimestampFrequency(&freqHz_);
        return true;
    }

    struct CaptureSlot
    {
        uint32_t execCall{0};
        uint32_t w{0};
        uint32_t h{0};
        int32_t model{0};
        uint32_t frameIndex{0};
        uint32_t frameCount{0};
        uint32_t queryBase{0};
        std::vector<DispatchRecord> records;
    };

    void PollReadbackUnlocked() noexcept
    {
        bool allReady = (rbMapped_ != nullptr);
        for (const auto& slot : captures_)
        {
            const size_t nTicks = slot.records.size() * 2u;
            if (nTicks > 0u && (!rbMapped_ || !AreTimestampsReady(rbMapped_ + slot.queryBase, nTicks)))
            {
                allReady = false;
                break;
            }
        }
        if (allReady)
        {
            for (auto& slot : captures_)
            {
                for (size_t i = 0; i < slot.records.size(); ++i)
                {
                    slot.records[i].startTick = rbMapped_[slot.queryBase + i * 2u];
                    slot.records[i].endTick = rbMapped_[slot.queryBase + i * 2u + 1u];
                }
            }
            WriteAllDumpFilesUnlocked(/*timedOut=*/false);
            FinishAndDisarmUnlocked();
            return;
        }

        ++readbackWaitFrames_;
        if (readbackWaitFrames_ > kReadbackTimeoutFrames)
        {
            WriteAllDumpFilesUnlocked(/*timedOut=*/true);
            FinishAndDisarmUnlocked();
        }
    }

    void WriteAllDumpFilesUnlocked(bool timedOut) noexcept
    {
        try
        {
            for (uint32_t seq = 0u; seq < static_cast<uint32_t>(captures_.size()); ++seq)
            {
                const auto& slot = captures_[seq];
                const std::string fname = FormatDumpFilename(
                    slot.w, slot.h, slot.model, archTag_, slot.frameIndex, slot.frameCount, seq, dumpCount_);
                const auto fullPath = outputDir_.empty() ? std::filesystem::path(fname) : (outputDir_ / fname);

                std::string header = "v17r58b dispatch_graph " + std::to_string(slot.w) + "x" +
                    std::to_string(slot.h) + " model=" + std::to_string(slot.model) +
                    " arch=" + archTag_ + " exec_call=" + std::to_string(slot.execCall) +
                    " frame_index=" + std::to_string(slot.frameIndex) +
                    " frame_count=" + std::to_string(slot.frameCount) +
                    " seq=" + std::to_string(seq) + "/" + std::to_string(dumpCount_) +
                    (timedOut ? " readback=timeout" : " readback=ok");
                const std::string tsv = FormatDispatchGraphTsv(slot.records, freqHz_, header);

                std::ofstream out(fullPath, std::ios::binary | std::ios::trunc);
                if (out.is_open())
                {
                    out.write(tsv.data(), static_cast<std::streamsize>(tsv.size()));
                    out.flush();
                    if (logFn_)
                    {
                        const auto totals = ComputeGroupTotals(slot.records, freqHz_);
                        char fbuf[320]{};
                        std::snprintf(fbuf, sizeof(fbuf),
                            "\"state\":\"written\",\"file\":\"%s\",\"frame_index\":%u,\"frame_count\":%u,\"dispatches\":%u,\"total_us\":%.1f,\"unet_us\":%.1f,\"flow_us\":%.1f,\"stock_us\":%.1f,\"freq_hz\":%llu",
                            fname.c_str(), slot.frameIndex, slot.frameCount, totals.totalCount,
                            totals.totalUs, totals.unetUs, totals.flowUs, totals.stockUs,
                            static_cast<unsigned long long>(freqHz_));
                        logFn_("dispatch_dump", fbuf);
                    }
                }
                else if (logFn_)
                {
                    logFn_("dispatch_dump", std::string("\"state\":\"write_failed\",\"file\":\"") + fname + "\"");
                }
            }
        }
        catch (...)
        {
        }
    }

    void FinishAndDisarmUnlocked() noexcept
    {
        if (readbackBuf_ && rbMapped_)
        {
            readbackBuf_->Unmap(0, nullptr);
            rbMapped_ = nullptr;
        }
        if (readbackBuf_ && retireFn_)
            retireFn_(std::move(readbackBuf_));
        else
            readbackBuf_.Reset();
        queryHeap_.Reset();
        captures_.clear();
        readbackPending_ = false;
        capturing_.store(false, std::memory_order_release);
        done_.store(true, std::memory_order_release);
        enabled_.store(false, std::memory_order_release);
    }

    std::mutex mutex_;
    bool initialized_{false};
    ID3D12Device* device_{nullptr};
    std::filesystem::path outputDir_;
    std::string archTag_{"unknown"};
    LogFn logFn_{nullptr};
    RetireFn retireFn_{nullptr};
    UINT descInc_{0};
    uint32_t dumpAt_{kDefaultDumpAt};
    uint32_t dumpCount_{1};
    uint32_t execCount_{0};
    uint32_t barriersSinceLast_{0};
    uint64_t boundHeapGpuStart_{0};
    uint64_t boundHeapCpuStart_{0};
    UINT boundHeapDescCount_{0};
    uint64_t freqHz_{0};
    bool readbackPending_{false};
    uint32_t readbackWaitFrames_{0};
    ComPtr<ID3D12QueryHeap> queryHeap_;
    ComPtr<ID3D12Resource> readbackBuf_;
    uint64_t* rbMapped_{nullptr};
    std::vector<CaptureSlot> captures_;
    std::atomic<bool> enabled_{false};
    std::atomic<bool> capturing_{false};
    std::atomic<bool> done_{false};
};

} // namespace xefg_dispatch_dump
