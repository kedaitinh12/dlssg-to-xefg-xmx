#include "xvk_internal.h"
#include "AcoVulkan.h"
#include "../Timing/FeatureMeasure.h"
#include "../CurvedFrames.h"
#include "../StillShadows.h"
#include "../WriteSoon.h"
#include "SpirvDotFuse.h"
#include "VulkanPolicy.h"
#include <cstdio>
#include <fstream>
#include "../MfgPort/Cuda/cuda_layers.h"
#include "../MfgPort/Dp4aNetworkPort.h"
#include <dxgi1_4.h>
#include <wrl/client.h>

namespace xvk {

namespace {

template <class T>
HRESULT Hand(T* object, HRESULT init, REFIID riid, void** out)
{
    if (FAILED(init)) { object->Release(); return init; }
    if (!out) { object->Release(); return S_FALSE; }
    const HRESULT hr = object->QueryInterface(riid, out);
    object->Release();
    return hr;
}

VkSamplerAddressMode Address(D3D12_TEXTURE_ADDRESS_MODE mode)
{
    switch (mode) {
    case D3D12_TEXTURE_ADDRESS_MODE_WRAP: return VK_SAMPLER_ADDRESS_MODE_REPEAT;
    case D3D12_TEXTURE_ADDRESS_MODE_MIRROR: return VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
    case D3D12_TEXTURE_ADDRESS_MODE_BORDER: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    case D3D12_TEXTURE_ADDRESS_MODE_MIRROR_ONCE: return VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE;
    default: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    }
}

} // namespace

// Builds a Vulkan sampler description from D3D12 filter/address fields (descriptor and static samplers).
VkSamplerCreateInfo SamplerInfo(D3D12_FILTER filter, D3D12_TEXTURE_ADDRESS_MODE u, D3D12_TEXTURE_ADDRESS_MODE v, D3D12_TEXTURE_ADDRESS_MODE w,
                                float bias, UINT anisotropy, D3D12_COMPARISON_FUNC comparison, VkBorderColor border, float minLod, float maxLod)
{
    VkSamplerCreateInfo info{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    const UINT f = UINT(filter);
    info.minFilter = ((f >> 4) & 3) ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    info.magFilter = ((f >> 2) & 3) ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    info.mipmapMode = (f & 3) ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST;
    if (f & 0x40) { info.anisotropyEnable = VK_TRUE; info.maxAnisotropy = float(anisotropy); info.minFilter = info.magFilter = VK_FILTER_LINEAR; }
    const UINT reduction = (f >> 7) & 3;
    if (reduction == 1) { info.compareEnable = VK_TRUE; info.compareOp = VkCompareOp(UINT(comparison) - 1); }
    info.addressModeU = Address(u);
    info.addressModeV = Address(v);
    info.addressModeW = Address(w);
    info.mipLodBias = bias;
    info.borderColor = border;
    info.minLod = minLod;
    info.maxLod = maxLod;
    return info;
}

void Device::SetAco(std::unique_ptr<AcoChain> chain) noexcept { aco_ = std::move(chain); }

Device::~Device()
{
    const bool abandoned = abandoned_.load(std::memory_order_acquire);
    {
        std::lock_guard lock(waitMutex_);
        stopping_ = true;
        if (!abandoned && wakeSemaphore_) {
            VkSemaphoreSignalInfo signal{VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO, nullptr, wakeSemaphore_, ++wakeValue_};
            vk_.vkSignalSemaphore(device_, &signal);
        }
    }
    waitChanged_.notify_all();
    waitDone_.notify_all();
    if (waiter_.joinable()) waiter_.join();
    if (abandoned) {
        std::lock_guard lock(graveMutex_);
        graves_.clear();
        hasGraves_.store(false, std::memory_order_release);
        return;
    }
    for (auto& slot : slots_) {
        std::lock_guard lock(slot->mutex);
        if (slot->queue) vk_.vkQueueWaitIdle(slot->queue);
    }
    // Destroying one object can defer another (a placed resource releases its heap), so drain until empty.
    while (true) {
        std::vector<Grave> graves;
        {
            std::lock_guard lock(graveMutex_);
            graves.swap(graves_);
        }
        if (graves.empty()) break;
        for (auto& grave : graves) grave.destroy();
    }
    for (auto& slot : slots_)
        if (slot->timeline) vk_.vkDestroySemaphore(device_, slot->timeline, nullptr);
    if (vk_.vkDestroyEvent) {
        for (const Epoch& epoch : epochs_) vk_.vkDestroyEvent(device_, epoch.event, nullptr);
        for (VkEvent event : freeEvents_) vk_.vkDestroyEvent(device_, event, nullptr);
    }
    for (const auto& p : interfaceShown_) {
        if (p.pipeline) vk_.vkDestroyPipeline(device_, p.pipeline, nullptr);
        if (p.layout) vk_.vkDestroyPipelineLayout(device_, p.layout, nullptr);
        if (p.setLayout) vk_.vkDestroyDescriptorSetLayout(device_, p.setLayout, nullptr);
    }
    if (initPool_) vk_.vkDestroyCommandPool(device_, initPool_, nullptr);
    if (initSemaphore_) vk_.vkDestroySemaphore(device_, initSemaphore_, nullptr);
    if (wakeSemaphore_) vk_.vkDestroySemaphore(device_, wakeSemaphore_, nullptr);
    if (latencySemaphore_) vk_.vkDestroySemaphore(device_, latencySemaphore_, nullptr);
    for (auto& [key, sampler] : samplers_) vk_.vkDestroySampler(device_, sampler, nullptr);
    SaveBasePipelineCache();
    if (basePipelineCache_ && vk_.vkDestroyPipelineCache) {
        vk_.vkDestroyPipelineCache(device_, basePipelineCache_, nullptr);
        basePipelineCache_ = VK_NULL_HANDLE;
    }
}

void Device::SaveBasePipelineCache(bool soon) noexcept
{
    if (!device_ || !basePipelineCache_ || !vk_.vkGetPipelineCacheData || baseCachePath_.empty())
        return;
    if (!baseCacheDirty_.exchange(false, std::memory_order_acq_rel))
        return;
    try {
        size_t bytes = 0;
        if (vk_.vkGetPipelineCacheData(device_, basePipelineCache_, &bytes, nullptr) != VK_SUCCESS || !bytes || bytes > 32 * 1024 * 1024)
            return;
        std::vector<uint8_t> blob(bytes);
        if (vk_.vkGetPipelineCacheData(device_, basePipelineCache_, &bytes, blob.data()) != VK_SUCCESS || !bytes)
            return;
        blob.resize(bytes);
        if (soon)
            WriteSoon::Later(baseCachePath_, std::move(blob));
        else
            WriteSoon::Now(baseCachePath_, std::move(blob));
    } catch (...) {
    }
}

VkSemaphore Device::LatencySemaphore()
{
    std::lock_guard lock(latencyMutex_);
    if (!latencySemaphore_) {
        VkSemaphoreTypeCreateInfo timeline{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO, nullptr, VK_SEMAPHORE_TYPE_TIMELINE, 0};
        VkSemaphoreCreateInfo info{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &timeline};
        if (vk_.vkCreateSemaphore(device_, &info, nullptr, &latencySemaphore_) != VK_SUCCESS) latencySemaphore_ = VK_NULL_HANDLE;
    }
    return latencySemaphore_;
}

void Device::NotifyOutOfBand()
{
    if (!vk_.vkQueueNotifyOutOfBandNV || recorded_ || outOfBand_.exchange(true)) return;
    for (auto& slot : slots_) {
        const bool present = slot.get() == PresentSlot();
        VkOutOfBandQueueTypeInfoNV type{VK_STRUCTURE_TYPE_OUT_OF_BAND_QUEUE_TYPE_INFO_NV, nullptr,
                                        present ? VK_OUT_OF_BAND_QUEUE_TYPE_PRESENT_NV : VK_OUT_OF_BAND_QUEUE_TYPE_RENDER_NV};
        std::lock_guard lock(slot->mutex);
        vk_.vkQueueNotifyOutOfBandNV(slot->queue, &type);
    }
    Log("Reflex: %zu queues out of band (%zu render, 1 present)", slots_.size(), slots_.size() - 1);
}

HRESULT Device::Init(const DeviceDesc& desc)
{
    if (!desc.instance || !desc.physicalDevice || !desc.device || !desc.getInstanceProcAddr || !desc.programModule)
        return E_INVALIDARG;
    if (desc.recorded ? desc.queueCount != 0 : desc.queueCount < 2 || !desc.queues) return E_INVALIDARG;
    tensorDesc_ = desc;
    recorded_ = desc.recorded;
    memoryPriority_ = desc.memoryPriority;
    instance_ = desc.instance;
    physical_ = desc.physicalDevice;
    device_ = desc.device;
    gipa_ = desc.getInstanceProcAddr;
#define XVK_LOAD_INSTANCE(name) vk_.name = reinterpret_cast<PFN_##name>(gipa_(instance_, #name));
    XVK_INSTANCE_FNS(XVK_LOAD_INSTANCE)
    XVK_OPTIONAL_INSTANCE_FNS(XVK_LOAD_INSTANCE)
#undef XVK_LOAD_INSTANCE
    if (!vk_.vkGetDeviceProcAddr) return E_FAIL;
    bool complete = true;
    auto resolve = [&](const char* name) {
        PFN_vkVoidFunction function = desc.deviceProcOverride ? desc.deviceProcOverride(desc.deviceProcOverrideUser, name) : nullptr;
        return function ? function : vk_.vkGetDeviceProcAddr(device_, name);
    };
#define XVK_LOAD_DEVICE(name)                                                              \
    vk_.name = reinterpret_cast<PFN_##name>(resolve(#name));                               \
    if (!vk_.name) { Log("missing device function %s", #name); complete = false; }
    XVK_DEVICE_FNS(XVK_LOAD_DEVICE)
#undef XVK_LOAD_DEVICE
#define XVK_LOAD_OPTIONAL(name) vk_.name = reinterpret_cast<PFN_##name>(resolve(#name));
    XVK_OPTIONAL_DEVICE_FNS(XVK_LOAD_OPTIONAL)
#undef XVK_LOAD_OPTIONAL
#define XVK_LOAD_LATENCY(name)                                                             \
    vk_.name = reinterpret_cast<PFN_##name>(desc.deviceProcOverride ? desc.deviceProcOverride(desc.deviceProcOverrideUser, #name) \
                                                                    : vk_.vkGetDeviceProcAddr(device_, #name));
    XVK_LATENCY_DEVICE_FNS(XVK_LOAD_LATENCY)
#undef XVK_LOAD_LATENCY
    if (!complete) return E_FAIL;
    presentIds_ = desc.presentIds;
    Log("low latency: Reflex functions %d, out-of-band queues %d, present ids %d, Anti-Lag 2 %d", int(lowLatency2()),
        int(vk_.vkQueueNotifyOutOfBandNV != nullptr), int(presentIds_), int(vk_.vkAntiLagUpdateAMD != nullptr));

    VkPhysicalDevicePushDescriptorPropertiesKHR pushDescProps{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PUSH_DESCRIPTOR_PROPERTIES_KHR};
    subgroupSizeProps_ = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES, &pushDescProps};
    VkPhysicalDeviceDriverProperties driverProps{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES, &subgroupSizeProps_};
    VkPhysicalDeviceShaderIntegerDotProductProperties dotProps{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES, &driverProps};
    VkPhysicalDeviceIDProperties id{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES, &dotProps};
    VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &id};
    vk_.vkGetPhysicalDeviceProperties2(physical_, &properties);
    properties_ = properties.properties;
    driverId_ = static_cast<uint32_t>(driverProps.driverID);
    if (const uint32_t vendor = VulkanPolicy::DriverVendor(driverId_, properties_.vendorID); vendor != properties_.vendorID)
    {
        Log("the graphics card says it is %04X:%04X, but its driver is of vendor %04X", properties_.vendorID, properties_.deviceID, vendor);
        properties_.vendorID = vendor;
    }
    dot4x8SignedAccel_ = (dotProps.integerDotProduct4x8BitPackedSignedAccelerated == VK_TRUE);
    if (properties_.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) {
        wchar_t test[4]{};
        if (GetEnvironmentVariableW(L"XEFG_FAST_NETWORKS_TEST", test, 4u) == 1u && test[0] >= L'1' && test[0] <= L'3')
            dotKernelTest_ = static_cast<uint32_t>(test[0] - L'0');
    }
    subgroupSizeControlEnabled_ = desc.subgroupSizeControlEnabled;
    computeFullSubgroupsEnabled_ = desc.computeFullSubgroupsEnabled;
    shaderInt16Enabled_ = desc.shaderInt16Enabled;
    storageImageWriteWithoutFormatEnabled_ = desc.storageImageWriteWithoutFormatEnabled;
    rewrittenWarpEnabled_ = desc.rewrittenWarpEnabled;
    rewrittenWarpAllEnabled_ = desc.rewrittenWarpAllEnabled;
    warpAnyAmd_ = desc.warpAnyAmd;
    storageImageExtendedFormatsEnabled_ = desc.storageImageExtendedFormatsEnabled;
    opticalComposeEnabled_ = desc.opticalComposeEnabled;
    opticalComposeCrashLatched_ = desc.opticalComposeCrashLatched;
    maxPushDescriptors_ = pushDescProps.maxPushDescriptors;
    if (id.deviceLUIDValid) memcpy(&luid_, id.deviceLUID, sizeof(LUID));
    else {
        // A software renderer has none. XeFG looks an adapter up by it, and gets the first one
        Microsoft::WRL::ComPtr<IDXGIFactory1> factory;
        Microsoft::WRL::ComPtr<IDXGIAdapter1> adapter;
        DXGI_ADAPTER_DESC1 first{};
        if (properties_.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU || FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory))) ||
            FAILED(factory->EnumAdapters1(0, &adapter)) || FAILED(adapter->GetDesc1(&first))) { Log("physical device has no LUID"); return E_FAIL; }
        luid_ = first.AdapterLuid;
    }
    vk_.vkGetPhysicalDeviceMemoryProperties(physical_, &memory_);

    if (recorded_) {
        // One slot without a VkQueue: its timeline is the progress of the recordings the GPU has run.
        if (!vk_.vkCreateEvent || !vk_.vkDestroyEvent || !vk_.vkCmdSetEvent || !vk_.vkGetEventStatus || !vk_.vkResetEvent) {
            Log("recorded device: event functions missing");
            return E_FAIL;
        }
        queueFamily_ = desc.recordedFamily;
        auto slot = std::make_unique<QueueSlot>();
        slot->family = queueFamily_;
        VkSemaphoreTypeCreateInfo progress{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO, nullptr, VK_SEMAPHORE_TYPE_TIMELINE, 0};
        VkSemaphoreCreateInfo progressInfo{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &progress};
        if (vk_.vkCreateSemaphore(device_, &progressInfo, nullptr, &slot->timeline) != VK_SUCCESS) return E_FAIL;
        slots_.push_back(std::move(slot));
    }
    else queueFamily_ = desc.queues[0].family;
    for (uint32_t i = 0; i < desc.queueCount; ++i) {
        if (desc.queues[i].family != queueFamily_) { Log("queues must share one family"); return E_INVALIDARG; }
        auto slot = std::make_unique<QueueSlot>();
        slot->family = queueFamily_;
        slot->index = i;
        vk_.vkGetDeviceQueue(device_, queueFamily_, desc.queues[i].index, &slot->queue);
        if (!slot->queue) return E_FAIL;
        VkSemaphoreTypeCreateInfo progress{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO, nullptr, VK_SEMAPHORE_TYPE_TIMELINE, 0};
        VkSemaphoreCreateInfo progressInfo{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &progress};
        if (vk_.vkCreateSemaphore(device_, &progressInfo, nullptr, &slot->timeline) != VK_SUCCESS) return E_FAIL;
        slots_.push_back(std::move(slot));
    }
    {
        uint32_t famCount = 0;
        vk_.vkGetPhysicalDeviceQueueFamilyProperties(physical_, &famCount, nullptr);
        if (queueFamily_ < famCount) {
            std::vector<VkQueueFamilyProperties> fams(famCount);
            vk_.vkGetPhysicalDeviceQueueFamilyProperties(physical_, &famCount, fams.data());
            queueHasGraphics_ = (fams[queueFamily_].queueFlags & VK_QUEUE_GRAPHICS_BIT) != 0;
        }
    }
    wchar_t fuseEnvBuf[16]{};
    const DWORD fuseEnvLen = GetEnvironmentVariableW(L"XEFG_VK_FUSE_DOTS", fuseEnvBuf, 16);
    const wchar_t* fuseEnv = (fuseEnvLen > 0 && fuseEnvLen < 16) ? fuseEnvBuf : nullptr;
    const bool accSatSignedAccel =
        dotProps.integerDotProductAccumulatingSaturating4x8BitPackedSignedAccelerated == VK_TRUE;
    const DotFuseDecision fuseDecision = ResolveDotFuse(properties_.vendorID, accSatSignedAccel, fuseEnv);
    programs_.SetFuseDots(fuseDecision.on);
    Log("dot_fuse \"state\":\"%s\",\"reason\":\"%s\",\"vendor\":\"0x%04x\",\"accSatAccel\":%d",
        fuseDecision.on ? "on" : "off", fuseDecision.reason, properties_.vendorID, accSatSignedAccel ? 1 : 0);
    programs_.Load(desc.programModule);

    // Load persistent VkPipelineCache for base SPIR-V shaders (%LOCALAPPDATA%\dlssg-to-xefg)
    if (vk_.vkCreatePipelineCache && vk_.vkDestroyPipelineCache && vk_.vkGetPipelineCacheData) {
        char disableBuf[8]{};
        const DWORD disableLen = GetEnvironmentVariableA("XEFG_DISABLE_PSO_DISK_CACHE", disableBuf, sizeof(disableBuf));
        const bool diskDisabled = (disableLen == 1 && disableBuf[0] == '1');
        std::vector<uint8_t> initialData;
        if (!diskDisabled) {
            wchar_t localAppData[MAX_PATH]{};
            const DWORD envLen = GetEnvironmentVariableW(L"LOCALAPPDATA", localAppData, MAX_PATH);
            if (envLen > 0 && envLen < MAX_PATH) {
                const std::filesystem::path cacheDir = std::filesystem::path(localAppData) / L"dlssg-to-xefg";
                std::error_code ec;
                std::filesystem::create_directories(cacheDir, ec);
                char fname[96]{};
                // Fused SPIR-V gets its own file, so toggling XEFG_VK_FUSE_DOTS never grows one cache past the
                // 32 MiB load limit; unfused devices keep the original file name and their warm cache.
                std::snprintf(fname, sizeof(fname), fuseDecision.on ? "vk_base_cache_v1_%04x_%04x_f1.bin"
                                                                    : "vk_base_cache_v1_%04x_%04x.bin",
                    properties_.vendorID, properties_.deviceID);
                baseCachePath_ = cacheDir / fname;
                const auto sz = std::filesystem::file_size(baseCachePath_, ec);
                if (!ec && sz > 0 && sz <= 32 * 1024 * 1024) {
                    std::ifstream in(baseCachePath_, std::ios::binary);
                    initialData.resize(static_cast<size_t>(sz));
                    if (!in.read(reinterpret_cast<char*>(initialData.data()), static_cast<std::streamsize>(sz)))
                        initialData.clear();
                }
            }
        }
        VkPipelineCacheCreateInfo cacheInfo{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
        cacheInfo.initialDataSize = initialData.size();
        cacheInfo.pInitialData = initialData.empty() ? nullptr : initialData.data();
        if (vk_.vkCreatePipelineCache(device_, &cacheInfo, nullptr, &basePipelineCache_) != VK_SUCCESS)
            basePipelineCache_ = VK_NULL_HANDLE;
    }

    VkCommandPoolCreateInfo pool{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, queueFamily_};
    if (vk_.vkCreateCommandPool(device_, &pool, nullptr, &initPool_) != VK_SUCCESS) return E_FAIL;
    VkSemaphoreTypeCreateInfo timeline{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO, nullptr, VK_SEMAPHORE_TYPE_TIMELINE, 0};
    VkSemaphoreCreateInfo semaphore{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &timeline};
    if (vk_.vkCreateSemaphore(device_, &semaphore, nullptr, &initSemaphore_) != VK_SUCCESS ||
        vk_.vkCreateSemaphore(device_, &semaphore, nullptr, &wakeSemaphore_) != VK_SUCCESS) return E_FAIL;
    waiter_ = std::thread([this] { WaiterThread(); });
    InitDotSupportAndSelfTest(desc.selfTestQueue);
    Log("device ready: %s, %u queues (family %u), %zu programs", properties_.deviceName, desc.queueCount, queueFamily_, programs_.Size());
    return S_OK;
}

HRESULT STDMETHODCALLTYPE Device::QueryInterface(REFIID riid, void** out)
{
    return QueryAs<ID3D12Device1, IUnknown, ID3D12Object, ID3D12Device, ID3D12Device1>(this, riid, out);
}

bool Device::FindMemoryType(uint32_t bits, D3D12_HEAP_TYPE heap, uint32_t& type) const
{
    struct Preference { VkMemoryPropertyFlags required, avoid; };
    std::vector<Preference> order;
    switch (heap) {
    case D3D12_HEAP_TYPE_UPLOAD:
        order = {{VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT},
                 {VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0}};
        break;
    case D3D12_HEAP_TYPE_READBACK:
        order = {{VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, 0},
                 {VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0}};
        break;
    default:
        order = {{VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT}, {VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0}};
        break;
    }
    for (const auto& p : order)
        for (uint32_t i = 0; i < memory_.memoryTypeCount; ++i) {
            const auto flags = memory_.memoryTypes[i].propertyFlags;
            if ((bits & (1u << i)) && (flags & p.required) == p.required && !(flags & p.avoid)) { type = i; return true; }
        }
    return false;
}

D3D12_GPU_VIRTUAL_ADDRESS Device::AllocateVa(uint64_t size, Resource* resource)
{
    std::lock_guard lock(vaMutex_);
    const D3D12_GPU_VIRTUAL_ADDRESS va = nextVa_;
    nextVa_ += AlignUp(size ? size : 1, kPlacementAlignment) + kPlacementAlignment;
    vas_[va] = {size, resource};
    return va;
}

void Device::FreeVa(D3D12_GPU_VIRTUAL_ADDRESS va)
{
    std::lock_guard lock(vaMutex_);
    vas_.erase(va);
}

Resource* Device::ResolveVa(D3D12_GPU_VIRTUAL_ADDRESS va, uint64_t& offset)
{
    std::lock_guard lock(vaMutex_);
    auto it = vas_.upper_bound(va);
    if (it == vas_.begin()) return nullptr;
    --it;
    if (va - it->first >= it->second.first) return nullptr;
    offset = va - it->first;
    return it->second.second;
}

namespace
{
// A new image moves from UNDEFINED to GENERAL and is cleared, a new buffer is zeroed, then one full barrier.
void RecordInitialization(const VkFns& vk, VkCommandBuffer command, VkImage image, VkImageAspectFlags aspect, VkBuffer buffer, bool allowDepthClear, float first)
{
    VkMemoryBarrier2 memory{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    memory.srcStageMask = memory.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    memory.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
    memory.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    if (image) {
        VkImageMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        barrier.srcStageMask = barrier.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        barrier.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
        barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        barrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.image = image;
        barrier.subresourceRange = {aspect, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
        dependency.imageMemoryBarrierCount = 1;
        dependency.pImageMemoryBarriers = &barrier;
        vk.vkCmdPipelineBarrier2(command, &dependency);
        const VkImageSubresourceRange range{aspect, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
        if (aspect & VK_IMAGE_ASPECT_COLOR_BIT) {
            const VkClearColorValue value{{first}};
            vk.vkCmdClearColorImage(command, image, VK_IMAGE_LAYOUT_GENERAL, &value, 1, &range);
        } else if (allowDepthClear) {
            VkClearDepthStencilValue zero{};
            vk.vkCmdClearDepthStencilImage(command, image, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &range);
        }
    }
    if (buffer) vk.vkCmdFillBuffer(command, buffer, 0, VK_WHOLE_SIZE, 0);
    dependency = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dependency.memoryBarrierCount = 1;
    dependency.pMemoryBarriers = &memory;
    vk.vkCmdPipelineBarrier2(command, &dependency);
}
}

void Device::InitializeResource(VkImage image, VkImageAspectFlags aspect, VkBuffer buffer, float first)
{
    if (recorded_) {
        CommandList* toFlush = nullptr;
        {
            std::lock_guard wlock(activeWindowMutex_);
            if (activeWindowList_ && activeWindowThread_ == std::this_thread::get_id())
                toFlush = activeWindowList_;
        }
        if (toFlush)
            toFlush->FlushWindow("resource_init");
        CommandList* recList = nullptr;
        {
            std::lock_guard rlock(recordingListMutex_);
            if (recordingList_ && recordingListThread_ == std::this_thread::get_id())
                recList = recordingList_;
        }
        if (recList) {
            recList->SettleSkipper();
            recList->MarkSkipperUnknown();
        }
        // vkprov.1: into the open recording, ahead of any use (lists record into the same command buffer after this);
        // before the first recording, at its start.
        std::lock_guard lock(recordMutex_);
        if (recording_) RecordInitialization(vk_, recording_, image, aspect, buffer, queueHasGraphics_, first);
        else pendingInit_.push_back([this, image, aspect, buffer, first](VkCommandBuffer command) {
            RecordInitialization(vk_, command, image, aspect, buffer, queueHasGraphics_, first);
        });
        return;
    }
    std::lock_guard lock(initMutex_);
    uint64_t completed = 0;
    vk_.vkGetSemaphoreCounterValue(device_, initSemaphore_, &completed);
    VkCommandBuffer command = VK_NULL_HANDLE;
    for (auto it = initBatches_.begin(); it != initBatches_.end(); ++it)
        if (it->value <= completed) { command = it->buffer; initBatches_.erase(it); break; }
    if (!command) {
        VkCommandBufferAllocateInfo allocate{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, initPool_, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
        if (vk_.vkAllocateCommandBuffers(device_, &allocate, &command) != VK_SUCCESS) { Fault("init command buffer"); return; }
    }
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    if (vk_.vkBeginCommandBuffer(command, &begin) != VK_SUCCESS) { Fault("init begin"); return; }
    RecordInitialization(vk_, command, image, aspect, buffer, queueHasGraphics_, first);
    if (vk_.vkEndCommandBuffer(command) != VK_SUCCESS) { Fault("init end"); return; }
    const uint64_t value = initValue_ + 1;
    VkCommandBufferSubmitInfo commandInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, command};
    QueueSlot& slot = *slots_[0];
    std::lock_guard queueLock(slot.mutex);
    VkSemaphoreSubmitInfo signals[2] = {{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, initSemaphore_, value, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT},
                                        Progress(slot)};
    VkSubmitInfo2 submit{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    submit.commandBufferInfoCount = 1;
    submit.pCommandBufferInfos = &commandInfo;
    submit.signalSemaphoreInfoCount = 2;
    submit.pSignalSemaphoreInfos = signals;
    if (vk_.vkQueueSubmit2(slot.queue, 1, &submit, VK_NULL_HANDLE) != VK_SUCCESS) { Fault("init submit"); return; }
    slot.submitted = signals[1].value;
    initValue_ = value;
    initBatches_.push_back({command, value});
}

void Device::Abandon() noexcept
{
    abandoned_.store(true, std::memory_order_release);
    {
        std::lock_guard lock(graveMutex_);
        graves_.clear();
        hasGraves_.store(false, std::memory_order_release);
    }
    std::vector<PendingWait> pending;
    {
        std::lock_guard lock(waitMutex_);
        stopping_ = true;
        pending.swap(waits_);
    }
    waitChanged_.notify_all();
    waitDone_.notify_all();
    // Match D3D12 device-removed semantics: signal every pending fence wait outside waitMutex_
    // so threads blocked in WaitForSingleObject(..., INFINITE) do not hang on exit.
    for (auto& w : pending) {
        if (w.done) {
            try { w.done(); } catch (...) {}
        }
    }
}

bool Device::DeferDestroy(std::function<void()> destroy)
{
    if (!destroy || abandoned_.load(std::memory_order_acquire)) return false;
    Grave grave{{}, std::move(destroy)};
    // vkprov.1: a recording still open ends as the next epoch, and its work may use the object.
    // Hold recordMutex_ while reading both recording_ and slot->submitted so EndRecording() cannot
    // clear recording_ before advancing slot->submitted (lock order: recordMutex_ -> slot->mutex).
    if (recorded_) {
        std::lock_guard recordLock(recordMutex_);
        const bool open = recording_ != VK_NULL_HANDLE;
        const bool hasPendingInit = !pendingInit_.empty();
        for (auto& slot : slots_) {
            std::lock_guard slotLock(slot->mutex);
            grave.targets.push_back(VulkanPolicy::DeferDestroyTargetEpoch(slot->submitted, open, hasPendingInit));
        }
    } else {
        for (auto& slot : slots_) {
            std::lock_guard slotLock(slot->mutex);
            grave.targets.push_back(slot->submitted);
        }
    }
    {
        std::lock_guard lock(graveMutex_);
        if (abandoned_.load(std::memory_order_acquire)) return false;
        graves_.push_back(std::move(grave));
        hasGraves_.store(true, std::memory_order_release);
    }
    Collect();
    return true;
}

void Device::Collect()
{
    if (abandoned_.load(std::memory_order_acquire) || !hasGraves_.load(std::memory_order_acquire)) return;
    std::vector<uint64_t> done(slots_.size());
    for (size_t i = 0; i < slots_.size(); ++i) vk_.vkGetSemaphoreCounterValue(device_, slots_[i]->timeline, &done[i]);
    std::vector<std::function<void()>> ready;
    {
        std::lock_guard lock(graveMutex_);
        for (auto it = graves_.begin(); it != graves_.end();) {
            bool finished = true;
            for (size_t i = 0; i < done.size() && finished; ++i) finished = done[i] >= it->targets[i];
            if (finished) { ready.push_back(std::move(it->destroy)); it = graves_.erase(it); }
            else ++it;
        }
        if (graves_.empty()) hasGraves_.store(false, std::memory_order_release);
    }
    for (auto& destroy : ready) destroy();
}

void Device::InitWait(VkSemaphore& semaphore, uint64_t& value)
{
    std::lock_guard lock(initMutex_);
    semaphore = initSemaphore_;
    value = initValue_;
}

bool Device::WaitIdle(uint64_t timeoutNs)
{
    if (abandoned_.load(std::memory_order_acquire)) return false;
    if (recorded_) {
        const ULONGLONG deadline = GetTickCount64() + timeoutNs / 1000000;
        while (true) {
            PollRecordings();
            {
                std::lock_guard lock(recordMutex_);
                if (epochs_.empty()) return true;
            }
            if (GetTickCount64() >= deadline) return false;
            Sleep(1);
        }
    }
    std::vector<VkSemaphore> semaphores;
    std::vector<uint64_t> values;
    for (auto& slot : slots_) {
        std::lock_guard lock(slot->mutex);
        semaphores.push_back(slot->timeline);
        values.push_back(slot->submitted);
    }
    VkSemaphoreWaitInfo wait{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, nullptr, 0, uint32_t(semaphores.size()), semaphores.data(), values.data()};
    const VkResult result = vk_.vkWaitSemaphores(device_, &wait, timeoutNs);
    Collect();
    return result == VK_SUCCESS;
}

void Device::Fault(const char* what)
{
    Log("device fault: %s", what);
    removed_.store(DXGI_ERROR_DEVICE_HUNG);
}

VkCommandBuffer Device::RecordingBuffer()
{
    std::lock_guard lock(recordMutex_);
    return recording_;
}

bool Device::BeginRecording(VkCommandBuffer commandBuffer)
{
    if (!recorded_ || !commandBuffer || abandoned_.load(std::memory_order_acquire)) return false;
    PollRecordings();
    std::lock_guard lock(recordMutex_);
    if (recording_) return false;
    recording_ = commandBuffer;
    std::vector<std::function<void(VkCommandBuffer)>> pending;
    pending.swap(pendingInit_);
    for (auto& record : pending) record(commandBuffer);
    return true;
}

void Device::EndRecording()
{
    ClearActiveWindowList(nullptr);
    VkEvent event = VK_NULL_HANDLE;
    {
        std::lock_guard lock(recordMutex_);
        if (!recording_ || abandoned_.load(std::memory_order_acquire)) {
            recording_ = VK_NULL_HANDLE;
            return;
        }
        if (!freeEvents_.empty()) {
            event = freeEvents_.back();
            freeEvents_.pop_back();
        }
    }
    if (!event) {
        VkEventCreateInfo info{VK_STRUCTURE_TYPE_EVENT_CREATE_INFO};
        if (vk_.vkCreateEvent(device_, &info, nullptr, &event) != VK_SUCCESS) {
            {
                std::lock_guard lock(recordMutex_);
                recording_ = VK_NULL_HANDLE;
            }
            Fault("recording event");
            return;
        }
    }
    std::lock_guard lock(recordMutex_);
    VkCommandBuffer command = recording_;
    if (!command || abandoned_.load(std::memory_order_acquire)) {
        recording_ = VK_NULL_HANDLE;
        freeEvents_.push_back(event);
        return;
    }
    // Set once everything recorded before it has run; the epoch's objects are released after that.
    // Keep recordMutex_ across clearing recording_, advancing slot.submitted, and pushing to epochs_
    // so DeferDestroy() and WaitIdle() never observe a gap between recording_ and slot.submitted/epochs_.
    vk_.vkCmdSetEvent(command, event, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT);
    recording_ = VK_NULL_HANDLE;
    QueueSlot& slot = *slots_[0];
    uint64_t value = 0;
    {
        std::lock_guard slotLock(slot.mutex);
        value = ++slot.submitted;
    }
    epochs_.push_back({event, value});
}

void Device::CancelRecording()
{
    ClearActiveWindowList(nullptr);
    if (!recorded_) return;
    {
        std::lock_guard lock(recordMutex_);
        if (!recording_) return;
        recording_ = VK_NULL_HANDLE;
    }
    if (abandoned_.load(std::memory_order_acquire)) return;
    std::vector<uint64_t> submitted(slots_.size());
    for (size_t i = 0; i < slots_.size(); ++i) {
        std::lock_guard lock(slots_[i]->mutex);
        submitted[i] = slots_[i]->submitted;
    }
    {
        std::lock_guard lock(graveMutex_);
        for (auto& grave : graves_) {
            for (size_t i = 0; i < grave.targets.size() && i < submitted.size(); ++i) {
                if (grave.targets[i] > submitted[i])
                    grave.targets[i] = submitted[i];
            }
        }
    }
    PollRecordings();
}

void Device::DiscardLastRecording()
{
    if (!recorded_ || abandoned_.load(std::memory_order_acquire)) return;
    uint64_t droppedValue = 0;
    {
        std::lock_guard lock(recordMutex_);
        if (epochs_.empty()) return;
        const Epoch dropped = epochs_.back();
        epochs_.pop_back();
        freeEvents_.push_back(dropped.event);
        droppedValue = dropped.value;
    }
    uint64_t newSubmitted = 0;
    if (!slots_.empty()) {
        QueueSlot& slot = *slots_[0];
        std::lock_guard lock(slot.mutex);
        if (slot.submitted == droppedValue && slot.submitted > 0)
            --slot.submitted;
        newSubmitted = slot.submitted;
    }
    {
        std::lock_guard lock(graveMutex_);
        for (auto& grave : graves_) {
            if (!grave.targets.empty() && grave.targets[0] > newSubmitted)
                grave.targets[0] = newSubmitted;
        }
    }
    PollRecordings();
}

void Device::PollRecordings()
{
    if (!recorded_ || abandoned_.load(std::memory_order_acquire)) return;
    uint64_t finished = 0;
    {
        std::lock_guard lock(recordMutex_);
        // In order: a recording the caller never submitted holds every later one back, which only delays destruction.
        while (!epochs_.empty() && vk_.vkGetEventStatus(device_, epochs_.front().event) == VK_EVENT_SET) {
            finished = epochs_.front().value;
            vk_.vkResetEvent(device_, epochs_.front().event);
            freeEvents_.push_back(epochs_.front().event);
            epochs_.erase(epochs_.begin());
        }
    }
    if (finished && !abandoned_.load(std::memory_order_acquire)) {
        std::lock_guard signalLock(timelineSignalMutex_);
        uint64_t current = 0;
        vk_.vkGetSemaphoreCounterValue(device_, slots_[0]->timeline, &current);
        if (VulkanPolicy::ShouldSignalMonotonicTimeline(finished, current, hostTimelineSignaled_)) {
            VkSemaphoreSignalInfo signal{VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO, nullptr, slots_[0]->timeline, finished};
            vk_.vkSignalSemaphore(device_, &signal);
        }
    }
    Collect();
}

bool Device::WaitAsync(VkSemaphore semaphore, uint64_t value, HANDLE event)
{
    // The caller may close its event, and the number become another object's, before the waiter gets to it.
    HANDLE copy = nullptr;
    if (!DuplicateHandle(GetCurrentProcess(), event, GetCurrentProcess(), &copy, 0, FALSE, DUPLICATE_SAME_ACCESS)) return false;
    const std::shared_ptr<void> owned(copy, [](void* handle) { CloseHandle(handle); });
    WaitAsync(semaphore, value, [owned] { SetEvent(owned.get()); });
    return true;
}

void Device::WaitAsync(VkSemaphore semaphore, uint64_t value, std::function<void()> done)
{
    if (!semaphore) return;
    if (abandoned_.load(std::memory_order_acquire)) {
        if (done) done();
        return;
    }
    bool completeImmediately = false;
    {
        std::lock_guard lock(waitMutex_);
        if (stopping_ || abandoned_.load(std::memory_order_acquire)) {
            completeImmediately = true;
        } else {
            LARGE_INTEGER now{};
            QueryPerformanceCounter(&now);
            waits_.push_back({semaphore, value, std::move(done), now.QuadPart, false});
            if (wakeSemaphore_) {
                VkSemaphoreSignalInfo signal{VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO, nullptr, wakeSemaphore_, ++wakeValue_};
                vk_.vkSignalSemaphore(device_, &signal);
            }
        }
    }
    if (completeImmediately) {
        if (done) done();
        return;
    }
    waitChanged_.notify_all();
}

void Device::ForgetWaits(VkSemaphore semaphore) noexcept
{
    if (!semaphore) return;
    std::unique_lock lock(waitMutex_);
    waits_.erase(std::remove_if(waits_.begin(), waits_.end(),
        [semaphore](const PendingWait& w) { return w.semaphore == semaphore; }), waits_.end());
    if (stopping_ || abandoned_.load(std::memory_order_acquire)) return;
    if (!waiterInVkWait_) return;
    if (std::this_thread::get_id() == waiter_.get_id()) return;
    const uint64_t targetGen = waitGeneration_;
    if (wakeSemaphore_) {
        VkSemaphoreSignalInfo signal{VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO, nullptr, wakeSemaphore_, ++wakeValue_};
        vk_.vkSignalSemaphore(device_, &signal);
    }
    waitDone_.wait(lock, [&] {
        return stopping_ || abandoned_.load(std::memory_order_acquire) ||
            VulkanPolicy::WaiterCycleCleared(waiterInVkWait_, waitGeneration_, targetGen);
    });
}

void Device::WaiterThread()
{
    std::vector<VkSemaphore> semaphores;
    std::vector<uint64_t> values;
    std::vector<std::function<void()>> completed;
    while (true) {
        {
            std::unique_lock lock(waitMutex_);
            waitChanged_.wait(lock, [&] { return stopping_ || abandoned_.load(std::memory_order_acquire) || !waits_.empty(); });
            if (stopping_ || abandoned_.load(std::memory_order_acquire)) {
                waiterInVkWait_ = false;
                ++waitGeneration_;
                waitDone_.notify_all();
                return;
            }
            semaphores.clear();
            values.clear();
            for (const auto& w : waits_) { semaphores.push_back(w.semaphore); values.push_back(w.value); }
            semaphores.push_back(wakeSemaphore_);
            values.push_back(wakeValue_ + 1);
            waiterInVkWait_ = true;
        }
        VkSemaphoreWaitInfo wait{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, nullptr, VK_SEMAPHORE_WAIT_ANY_BIT, uint32_t(semaphores.size()),
                                 semaphores.data(), values.data()};
        if (vk_.vkWaitSemaphores(device_, &wait, 100'000'000ull) == VK_ERROR_DEVICE_LOST) Fault("vkWaitSemaphores: device lost");
        completed.clear();
        {
            std::lock_guard lock(waitMutex_);
            waiterInVkWait_ = false;
            ++waitGeneration_;
            if (stopping_ || abandoned_.load(std::memory_order_acquire)) {
                waitDone_.notify_all();
                return;
            }
            for (auto it = waits_.begin(); it != waits_.end();) {
                uint64_t current = 0;
                if (vk_.vkGetSemaphoreCounterValue(device_, it->semaphore, &current) != VK_SUCCESS)
                    current = UINT64_MAX; // the device is gone: let whoever waits go on, as Direct3D 12 does
                LARGE_INTEGER now{}, frequency{};
                QueryPerformanceCounter(&now);
                QueryPerformanceFrequency(&frequency);
                const double ms = double(now.QuadPart - it->since) * 1000.0 / double(frequency.QuadPart);
                if (current >= it->value) {
                    if (ms > 500) Log("wait: semaphore %p value %llu completed after %.0f ms", static_cast<void*>(it->semaphore), it->value, ms);
                    completed.push_back(std::move(it->done));
                    it = waits_.erase(it);
                    continue;
                }
                if (ms > 500 && !it->reported) {
                    it->reported = true;
                    Log("wait: semaphore %p value %llu still pending after %.0f ms (counter %llu)", static_cast<void*>(it->semaphore), it->value, ms, current);
                }
                ++it;
            }
        }
        waitDone_.notify_all();
        for (auto& fn : completed) fn();
    }
}

VkSampler Device::Sampler(const VkSamplerCreateInfo& info)
{
    std::array<uint8_t, sizeof(VkSamplerCreateInfo)> key{};
    memcpy(key.data(), &info, sizeof(info));
    std::lock_guard lock(samplerMutex_);
    if (auto it = samplers_.find(key); it != samplers_.end()) return it->second;
    VkSampler sampler = VK_NULL_HANDLE;
    if (vk_.vkCreateSampler(device_, &info, nullptr, &sampler) != VK_SUCCESS) return VK_NULL_HANDLE;
    samplers_[key] = sampler;
    return sampler;
}

void Device::SetBackbufferHint(const BackbufferHint& hint)
{
    std::lock_guard lock(hintMutex_);
    hint_ = hint;
}

bool Device::MatchBackbuffer(const D3D12_RESOURCE_DESC& desc, BackbufferHint& hint)
{
    std::lock_guard lock(hintMutex_);
    if (!hint_.width || desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || !(desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) ||
        desc.Width != hint_.width || desc.Height != hint_.height || desc.Format != hint_.format || desc.DepthOrArraySize != 1 ||
        desc.MipLevels > 1 || desc.SampleDesc.Count > 1)
        return false;
    hint = hint_;
    return true;
}

void Device::SetRetireHint(HWND window, VkSwapchainKHR swapchain)
{
    std::lock_guard lock(hintMutex_);
    if (swapchain) retire_[window] = {swapchain};
    else retire_.erase(window);
}

VkSwapchainKHR Device::DropRetireHint(HWND window)
{
    VkSwapchainKHR orphan = VK_NULL_HANDLE, swapchain = VK_NULL_HANDLE;
    {
        std::lock_guard lock(hintMutex_);
        auto found = retire_.find(window);
        if (found == retire_.end() || found->second.claimed) return VK_NULL_HANDLE;
        (found->second.destroy ? orphan : swapchain) = found->second.swapchain;
        retire_.erase(found);
    }
    // Handed over by the game and never retired: nothing names it any more.
    if (orphan) vk_.vkDestroySwapchainKHR(device_, orphan, nullptr);
    return swapchain;
}

VkSwapchainKHR Device::ClaimRetireHint(HWND window)
{
    std::lock_guard lock(hintMutex_);
    auto found = retire_.find(window);
    if (found == retire_.end() || found->second.claimed) return VK_NULL_HANDLE;
    found->second.claimed = true;
    return found->second.swapchain;
}

void Device::FinishRetire(HWND window)
{
    VkSwapchainKHR orphan = VK_NULL_HANDLE;
    {
        std::lock_guard lock(hintMutex_);
        auto found = retire_.find(window);
        if (found == retire_.end() || !found->second.claimed) return;
        if (found->second.destroy) orphan = found->second.swapchain;
        retire_.erase(found);
    }
    // oldSwapchain is retired even when the creation failed.
    if (orphan) vk_.vkDestroySwapchainKHR(device_, orphan, nullptr);
}

bool Device::DeferRetiredDestroy(VkSwapchainKHR swapchain)
{
    std::lock_guard lock(hintMutex_);
    for (auto& [window, hint] : retire_)
        if (hint.swapchain == swapchain) {
            hint.destroy = true;
            return true;
        }
    return false;
}

bool Device::ImageSupported(VkFormat format, VkImageUsageFlags usage, VkImageCreateFlags flags) const
{
    VkPhysicalDeviceImageFormatInfo2 info{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2, nullptr, format, VK_IMAGE_TYPE_2D,
                                          VK_IMAGE_TILING_OPTIMAL, usage, flags};
    VkImageFormatProperties2 properties{VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2};
    return vk_.vkGetPhysicalDeviceImageFormatProperties2(physical_, &info, &properties) == VK_SUCCESS;
}

// ---------------------------------------------------------------- object creation
HRESULT STDMETHODCALLTYPE Device::CreateCommandQueue(const D3D12_COMMAND_QUEUE_DESC* desc, REFIID riid, void** out)
{
    if (!desc) return E_INVALIDARG;
    if (desc->Type != D3D12_COMMAND_LIST_TYPE_DIRECT && desc->Type != D3D12_COMMAND_LIST_TYPE_COMPUTE && desc->Type != D3D12_COMMAND_LIST_TYPE_COPY)
        return E_INVALIDARG;
    // Each D3D12 queue gets its own VkQueue while there are enough: D3D12 queues wait on each other's fences, and
    // a wait queued ahead of the signal on the same VkQueue would never complete. The last slot presents; a slot
    // whose queue was released is used again.
    const size_t usable = slots_.size() - 1;
    QueueSlot* slot = slots_[0].get();
    for (size_t i = 0; i < usable; ++i)
        if (slots_[i]->users.load() < slot->users.load()) slot = slots_[i].get();
    if (slot->users.load()) Log("CreateCommandQueue: shares VkQueue %u with %u queue(s) (%zu available)", slot->index, slot->users.load(), usable);
    return Hand(new CommandQueue(this, *desc, slot), S_OK, riid, out);
}

HRESULT STDMETHODCALLTYPE Device::CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE type, REFIID riid, void** out)
{
    auto* allocator = new CommandAllocator(this, type);
    return Hand(allocator, allocator->Init(), riid, out);
}

HRESULT STDMETHODCALLTYPE Device::CreateComputePipelineState(const D3D12_COMPUTE_PIPELINE_STATE_DESC* desc, REFIID riid, void** out)
{
    if (!desc || !desc->CS.pShaderBytecode || !desc->CS.BytecodeLength) return E_INVALIDARG;
    if (VulkanDp4aPolicy::IsRawSpirvBytecode(desc->CS.pShaderBytecode, desc->CS.BytecodeLength)) {
        if (!desc->pRootSignature) {
            Log("CreateComputePipelineState: raw SPIR-V requires explicit pRootSignature (%zu bytes)",
                desc->CS.BytecodeLength);
            return E_INVALIDARG;
        }
        const std::string spvSha = Sha256(desc->CS.pShaderBytecode, desc->CS.BytecodeLength);
        // One of the mod's own that reads with a static sampler (src/ssgi). Its bindings are its registers, as those of XeFG's programs, and it has
        // textures, images and samplers alone
        if (const RootLayout& layout = Own<RootSignature>(desc->pRootSignature)->layout(); !layout.samplers.empty()) {
            Program program;
            program.sha256 = spvSha;
            const auto* const words = static_cast<const uint32_t*>(desc->CS.pShaderBytecode);
            program.spirv.assign(words, words + desc->CS.BytecodeLength / sizeof(uint32_t));
            for (const auto& b : VulkanDp4aPolicy::InspectSpirvInterface(program.spirv.data(), program.spirv.size()).bindings)
                program.bindings.push_back({b.binding, b.binding >= kSamplerBase ? VK_DESCRIPTOR_TYPE_SAMPLER
                                                     : b.binding >= kUavBase     ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                                                                                 : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE});
            auto* own = new PipelineState(this);
            return Hand(own, own->Init(Own<RootSignature>(desc->pRootSignature), program), riid, out);
        }
        uint32_t requiredSubgroup = 0u;
        const bool isManifestDot = programs_.FindDotKernelLanes(spvSha, requiredSubgroup);
        const bool requireFullSubgroups = isManifestDot;
        auto* pso = new PipelineState(this);
        const HRESULT hr = pso->InitKernel(
            Own<RootSignature>(desc->pRootSignature),
            static_cast<const uint32_t*>(desc->CS.pShaderBytecode),
            desc->CS.BytecodeLength / sizeof(uint32_t),
            requiredSubgroup,
            requireFullSubgroups,
            spvSha);
        return Hand(pso, hr, riid, out);
    }
    const std::string sha = Sha256(desc->CS.pShaderBytecode, desc->CS.BytecodeLength);
    RootSignature* rootSignature = Own<RootSignature>(desc->pRootSignature);
    ID3D12RootSignature* embedded = nullptr;
    if (!rootSignature) {
        if (FAILED(CreateRootSignature(0, desc->CS.pShaderBytecode, desc->CS.BytecodeLength, IID_PPV_ARGS(&embedded)))) return E_INVALIDARG;
        rootSignature = Own<RootSignature>(embedded);
    }
    const Program* program = programs_.FindForRoot(sha, rootSignature->layout());
    if (!program) program = programs_.Translated(sha, desc->CS.pShaderBytecode, desc->CS.BytecodeLength, rootSignature->layout());
    if (!program) {
        if (embedded) embedded->Release();
        NoteMissingProgram(sha, desc->CS.pShaderBytecode, desc->CS.BytecodeLength);
        return E_INVALIDARG;
    }
    auto* pso = new PipelineState(this);
    pso->SetTensorLayer(xefg_cuda::LayerForSha256(sha));
    const auto flowKind = FallbackFlowScale::ClassifyShader(desc->CS.pShaderBytecode, desc->CS.BytecodeLength);
    pso->SetFlowKind(flowKind);
    if (flowKind != FallbackFlowScale::ShaderKind::None) {
        static std::atomic<uint32_t> sLoggedFlowKinds{0};
        const uint32_t bit = 1u << static_cast<uint32_t>(flowKind);
        if ((sLoggedFlowKinds.fetch_or(bit, std::memory_order_relaxed) & bit) == 0u)
            Log("vk_flow_shader_set kind=%u bytes=%zu", static_cast<unsigned>(flowKind), desc->CS.BytecodeLength);
    }
    HRESULT hr = pso->Init(rootSignature, *program);
    if (FAILED(hr) && program->isDeltaWarp) {
        if (sha == VulkanPolicy::kDeltaWarpDxilSha256) {
            programs_.RemoveOverride(VulkanPolicy::kDeltaWarpDxilSha256);
            const bool wasActive = deltaWarpActive_.exchange(false, std::memory_order_acq_rel);
            {
                std::lock_guard lock(deltaWarpMutex_);
                deltaWarpReason_ = "pipeline_failed";
            }
            if (wasActive) {
                Log("delta_warp {\"state\":\"off\",\"reason\":\"pipeline_failed\",\"program\":7423}");
                Log("delta_warp_variant {\"api\":\"xvk\",\"program\":7423,\"model\":18,\"packed\":0,\"state\":\"off\",\"reason\":\"pipeline_failed\"}");
            }
        } else {
            programs_.RemoveOverride(sha);
            if (const auto* varInfo = VulkanPolicy::FindDeltaWarpVariantBySha256(sha)) {
                Log("delta_warp_variant {\"api\":\"xvk\",\"program\":%u,\"model\":%u,\"packed\":%u,\"state\":\"off\",\"reason\":\"pipeline_failed\"}",
                    varInfo->program, static_cast<unsigned>(varInfo->model), varInfo->packed ? 1u : 0u);
            }
        }
        const Program* stockProgram = programs_.FindForRoot(sha, rootSignature->layout());
        if (!stockProgram) stockProgram = programs_.Translated(sha, desc->CS.pShaderBytecode, desc->CS.BytecodeLength, rootSignature->layout());
        if (stockProgram && !stockProgram->isDeltaWarp) {
            pso->Release();
            pso = new PipelineState(this);
            pso->SetTensorLayer(xefg_cuda::LayerForSha256(sha));
            pso->SetFlowKind(flowKind);
            hr = pso->Init(rootSignature, *stockProgram);
        }
    }
    if (SUCCEEDED(hr) && flowKind == FallbackFlowScale::ShaderKind::FlowUp) {
        const Program* flowUpProg = programs_.FlowUpProgram();
        auto flowUpPso = flowUpProg ? std::make_unique<PipelineState>(this) : nullptr;
        if (flowUpPso && SUCCEEDED(flowUpPso->Init(rootSignature, *flowUpProg))) {
            pso->SetFlowUpReplacement(std::move(flowUpPso));
            flowUpReady_.store(true, std::memory_order_release);
        } else {
            flowUpFailed_.store(true, std::memory_order_release);
            static std::atomic<bool> sLoggedFlowUpFail{false};
            if (!sLoggedFlowUpFail.exchange(true, std::memory_order_relaxed))
                Log("vk_flow_up \"state\":\"failed\"");
        }
    }
    if (SUCCEEDED(hr)) {
        if (const Program* paddedProgram = programs_.PaddedSplat(sha)) {
            auto padded = std::make_unique<PipelineState>(this);
            const bool made = SUCCEEDED(padded->Init(rootSignature, *paddedProgram));
            Log("splat_padded \"state\":\"%s\",\"shader\":\"%s\"", made ? "ready" : "failed", paddedProgram->sha256.c_str());
            if (made) {
                pso->SetPaddedSplat(std::move(padded));
                hasPaddedSplat_.store(true, std::memory_order_release);
            }
        }
    }
    if (SUCCEEDED(hr)) {
        const bool isWarp7423 = (sha == VulkanPolicy::kDeltaWarpDxilSha256);
        const auto* opticalMode = VulkanPolicy::FindOpticalMode(sha);
        const bool isSplat4004 = (sha == VulkanPolicy::kColumnSplat4004DxilSha256);
        const bool isSplat4000 = (sha == VulkanPolicy::kColumnSplat4000DxilSha256);
        if (opticalMode) pso->SetOpticalRole(opticalMode->composition ? PipelineState::OpticalRole::Compose7475 : PipelineState::OpticalRole::Warp7423);
        else if (isSplat4004) pso->SetOpticalRole(PipelineState::OpticalRole::Splat4004);
        else if (isSplat4000) pso->SetOpticalRole(PipelineState::OpticalRole::Splat4000);

        if (isWarp7423 && program->isDeltaWarp && xefg_measure::WantsRewrittenWarpDualPipeline()) {
            const Program* stockProgram = programs_.FindStockForRoot(sha, rootSignature->layout());
            if (!stockProgram) stockProgram = programs_.Translated(sha, desc->CS.pShaderBytecode, desc->CS.BytecodeLength, rootSignature->layout());
            if (stockProgram && !stockProgram->isDeltaWarp) {
                auto stockPso = std::make_unique<PipelineState>(this);
                if (SUCCEEDED(stockPso->Init(rootSignature, *stockProgram))) {
                    pso->SetStockWarpFallback(std::move(stockPso));
                    hasStockWarpFallback_.store(true, std::memory_order_release);
                }
            }
        }

        if (opticalMode && IsOpticalComposeActive() && programs_.opticalPrograms().loaded) {
            if (!VulkanPolicy::OpticalModeExpected(*opticalMode, opticalOutputBits_.load(std::memory_order_acquire),
                                                   opticalDepthInverted_.load(std::memory_order_acquire),
                                                   opticalModel_.load(std::memory_order_acquire))) {
                // Another context's
            } else if (opticalMode->composition) {
                CreateOpticalComposition(*pso, *opticalMode);
            } else {
                CreateOpticalWarp(*pso, *rootSignature, *opticalMode);
            }
        } else if ((isSplat4004 || isSplat4000) && IsOpticalComposeActive() &&
                   programs_.opticalPrograms().loaded && programs_.opticalPrograms().columnsLoaded) {
            const auto& optSet = programs_.opticalPrograms();
            auto variants = std::make_unique<PipelineState::OpticalVariants>();
            variants->owner = this;
            const Program& splatProg = isSplat4004 ? optSet.columnShaders[0] : optSet.columnShaders[1];
            if (CreateOpticalPipeline(splatProg, variants->columnSplat)) {
                pso->SetOpticalVariants(std::move(variants));
            }
        }
    }
    if (SUCCEEDED(hr) && pso->tensorLayer() != 0 && coopmat_.active())
        coopmat_.PrecompileLayer(*this, pso->tensorLayer(), *pso);
    if (SUCCEEDED(hr) && dotBaseDecision_.level != xefg_dp4a_perf::DotSupportLevel::None &&
        !xefg_dp4a_port::IsCreatingKernel())
        xefg_dp4a_port::OnPipeline(pso, desc->CS.pShaderBytecode, desc->CS.BytecodeLength);
    if (embedded) embedded->Release();
    return Hand(pso, hr, riid, out);
}

HRESULT STDMETHODCALLTYPE Device::CreateCommandList(UINT, D3D12_COMMAND_LIST_TYPE type, ID3D12CommandAllocator* allocator,
    ID3D12PipelineState* initial, REFIID riid, void** out)
{
    if (!allocator) return E_INVALIDARG;
    auto* list = new CommandList(this, type);
    HRESULT hr = list->Begin(Own<CommandAllocator>(allocator));
    if (SUCCEEDED(hr) && initial) list->SetPipelineState(initial);
    return Hand(list, hr, riid, out);
}

HRESULT STDMETHODCALLTYPE Device::CreateDescriptorHeap(const D3D12_DESCRIPTOR_HEAP_DESC* desc, REFIID riid, void** out)
{
    if (!desc || !desc->NumDescriptors) return E_INVALIDARG;
    return Hand(new DescriptorHeap(this, *desc), S_OK, riid, out);
}

HRESULT STDMETHODCALLTYPE Device::CreateRootSignature(UINT, const void* blob, SIZE_T size, REFIID riid, void** out)
{
    if (!blob || !size) return E_INVALIDARG;
    RootLayout layout;
    std::string error;
    if (!ParseRootSignature(blob, size, layout, error)) {
        Log("CreateRootSignature: %s", error.c_str());
        return E_INVALIDARG;
    }
    return Hand(new RootSignature(this, std::move(layout)), S_OK, riid, out);
}

HRESULT STDMETHODCALLTYPE Device::CreateCommittedResource(const D3D12_HEAP_PROPERTIES* heap, D3D12_HEAP_FLAGS flags, const D3D12_RESOURCE_DESC* desc,
    D3D12_RESOURCE_STATES, const D3D12_CLEAR_VALUE*, REFIID riid, void** out)
{
    if (!heap || !desc) return E_INVALIDARG;
    auto* resource = new Resource(this, *desc, *heap, flags);
    return Hand(resource, resource->Init(nullptr, 0), riid, out);
}

HRESULT STDMETHODCALLTYPE Device::CreateHeap(const D3D12_HEAP_DESC* desc, REFIID riid, void** out)
{
    if (!desc || !desc->SizeInBytes) return E_INVALIDARG;
    auto* heap = new Heap(this, *desc);
    return Hand(heap, heap->Init(), riid, out);
}

HRESULT STDMETHODCALLTYPE Device::CreatePlacedResource(ID3D12Heap* heap, UINT64 offset, const D3D12_RESOURCE_DESC* desc, D3D12_RESOURCE_STATES,
    const D3D12_CLEAR_VALUE*, REFIID riid, void** out)
{
    if (!heap || !desc) return E_INVALIDARG;
    auto* owner = Own<Heap>(heap);
    const D3D12_HEAP_DESC heapDesc = owner->GetDesc();
    auto* resource = new Resource(this, *desc, heapDesc.Properties, heapDesc.Flags);
    return Hand(resource, resource->Init(owner, offset), riid, out);
}

HRESULT STDMETHODCALLTYPE Device::CreateFence(UINT64 initial, D3D12_FENCE_FLAGS flags, REFIID riid, void** out)
{
    if (flags & (D3D12_FENCE_FLAG_SHARED | D3D12_FENCE_FLAG_SHARED_CROSS_ADAPTER)) XVK_UNIMPLEMENTED_HR("Device::CreateFence(shared)");
    auto* fence = new Fence(this);
    return Hand(fence, fence->Init(initial), riid, out);
}

HRESULT STDMETHODCALLTYPE Device::CreateQueryHeap(const D3D12_QUERY_HEAP_DESC* desc, REFIID riid, void** out)
{
    if (!desc) return E_INVALIDARG;
    if (desc->Type != D3D12_QUERY_HEAP_TYPE_TIMESTAMP) XVK_UNIMPLEMENTED_HR("Device::CreateQueryHeap(non-timestamp)");
    auto* heap = new QueryHeap(this, *desc);
    return Hand(heap, heap->Init(), riid, out);
}

// ---------------------------------------------------------------- feature queries
HRESULT STDMETHODCALLTYPE Device::CheckFeatureSupport(D3D12_FEATURE feature, void* data, UINT size)
{
    if (!data) return E_INVALIDARG;
    switch (feature) {
    case D3D12_FEATURE_D3D12_OPTIONS: {
        if (size != sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS)) return E_INVALIDARG;
        auto* o = static_cast<D3D12_FEATURE_DATA_D3D12_OPTIONS*>(data);
        *o = {};
        o->DoublePrecisionFloatShaderOps = TRUE;
        o->MinPrecisionSupport = D3D12_SHADER_MIN_PRECISION_SUPPORT_16_BIT;
        o->TiledResourcesTier = D3D12_TILED_RESOURCES_TIER_NOT_SUPPORTED;
        o->ResourceBindingTier = D3D12_RESOURCE_BINDING_TIER_3;
        o->TypedUAVLoadAdditionalFormats = TRUE;
        o->MaxGPUVirtualAddressBitsPerResource = 40;
        o->ResourceHeapTier = D3D12_RESOURCE_HEAP_TIER_2;
        return S_OK;
    }
    case D3D12_FEATURE_D3D12_OPTIONS1: {
        if (size != sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS1)) return E_INVALIDARG;
        auto* o = static_cast<D3D12_FEATURE_DATA_D3D12_OPTIONS1*>(data);
        VkPhysicalDeviceSubgroupProperties subgroup{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
        VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &subgroup};
        vk_.vkGetPhysicalDeviceProperties2(physical_, &properties);
        *o = {};
        o->WaveOps = TRUE;
        o->WaveLaneCountMin = o->WaveLaneCountMax = subgroup.subgroupSize;
        o->TotalLaneCount = subgroup.subgroupSize * 64;
        o->ExpandedComputeResourceStates = TRUE;
        o->Int64ShaderOps = TRUE;
        return S_OK;
    }
    case D3D12_FEATURE_SHADER_MODEL: {
        if (size != sizeof(D3D12_FEATURE_DATA_SHADER_MODEL)) return E_INVALIDARG;
        auto* o = static_cast<D3D12_FEATURE_DATA_SHADER_MODEL*>(data);
        if (o->HighestShaderModel > D3D_SHADER_MODEL_6_6) o->HighestShaderModel = D3D_SHADER_MODEL_6_6;
        return S_OK;
    }
    case D3D12_FEATURE_ARCHITECTURE: {
        if (size != sizeof(D3D12_FEATURE_DATA_ARCHITECTURE)) return E_INVALIDARG;
        auto* o = static_cast<D3D12_FEATURE_DATA_ARCHITECTURE*>(data);
        o->TileBasedRenderer = FALSE; o->UMA = FALSE; o->CacheCoherentUMA = FALSE;
        return S_OK;
    }
    case D3D12_FEATURE_ARCHITECTURE1: {
        if (size != sizeof(D3D12_FEATURE_DATA_ARCHITECTURE1)) return E_INVALIDARG;
        auto* o = static_cast<D3D12_FEATURE_DATA_ARCHITECTURE1*>(data);
        o->TileBasedRenderer = FALSE; o->UMA = FALSE; o->CacheCoherentUMA = FALSE; o->IsolatedMMU = TRUE;
        return S_OK;
    }
    case D3D12_FEATURE_FEATURE_LEVELS: {
        if (size != sizeof(D3D12_FEATURE_DATA_FEATURE_LEVELS)) return E_INVALIDARG;
        auto* o = static_cast<D3D12_FEATURE_DATA_FEATURE_LEVELS*>(data);
        o->MaxSupportedFeatureLevel = D3D_FEATURE_LEVEL(0);
        for (UINT i = 0; i < o->NumFeatureLevels; ++i)
            if (o->pFeatureLevelsRequested[i] <= D3D_FEATURE_LEVEL_12_1 && o->pFeatureLevelsRequested[i] > o->MaxSupportedFeatureLevel)
                o->MaxSupportedFeatureLevel = o->pFeatureLevelsRequested[i];
        return S_OK;
    }
    case D3D12_FEATURE_GPU_VIRTUAL_ADDRESS_SUPPORT: {
        if (size != sizeof(D3D12_FEATURE_DATA_GPU_VIRTUAL_ADDRESS_SUPPORT)) return E_INVALIDARG;
        auto* o = static_cast<D3D12_FEATURE_DATA_GPU_VIRTUAL_ADDRESS_SUPPORT*>(data);
        o->MaxGPUVirtualAddressBitsPerProcess = 47; o->MaxGPUVirtualAddressBitsPerResource = 40;
        return S_OK;
    }
    case D3D12_FEATURE_ROOT_SIGNATURE: {
        if (size != sizeof(D3D12_FEATURE_DATA_ROOT_SIGNATURE)) return E_INVALIDARG;
        auto* o = static_cast<D3D12_FEATURE_DATA_ROOT_SIGNATURE*>(data);
        if (o->HighestVersion > D3D_ROOT_SIGNATURE_VERSION_1_1) o->HighestVersion = D3D_ROOT_SIGNATURE_VERSION_1_1;
        return S_OK;
    }
    case D3D12_FEATURE_COMMAND_QUEUE_PRIORITY: {
        if (size != sizeof(D3D12_FEATURE_DATA_COMMAND_QUEUE_PRIORITY)) return E_INVALIDARG;
        auto* o = static_cast<D3D12_FEATURE_DATA_COMMAND_QUEUE_PRIORITY*>(data);
        o->PriorityForTypeIsSupported = o->Priority <= D3D12_COMMAND_QUEUE_PRIORITY_HIGH;
        return S_OK;
    }
    case D3D12_FEATURE_FORMAT_SUPPORT: {
        if (size != sizeof(D3D12_FEATURE_DATA_FORMAT_SUPPORT)) return E_INVALIDARG;
        auto* o = static_cast<D3D12_FEATURE_DATA_FORMAT_SUPPORT*>(data);
        const FormatInfo info = Format(o->Format);
        o->Support1 = D3D12_FORMAT_SUPPORT1_NONE;
        o->Support2 = D3D12_FORMAT_SUPPORT2_NONE;
        if (info.format == VK_FORMAT_UNDEFINED) return E_FAIL;
        VkFormatProperties props{};
        vk_.vkGetPhysicalDeviceFormatProperties(physical_, info.format, &props);
        const auto f = props.optimalTilingFeatures;
        UINT s1 = D3D12_FORMAT_SUPPORT1_BUFFER;
        if (f & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) s1 |= D3D12_FORMAT_SUPPORT1_TEXTURE2D | D3D12_FORMAT_SUPPORT1_SHADER_LOAD | D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE;
        if (f & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) s1 |= D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW;
        if (f & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT) s1 |= D3D12_FORMAT_SUPPORT1_RENDER_TARGET;
        if (f & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) s1 |= D3D12_FORMAT_SUPPORT1_DEPTH_STENCIL;
        UINT s2 = 0;
        if (f & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) s2 |= D3D12_FORMAT_SUPPORT2_UAV_TYPED_LOAD | D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE;
        if (f & VK_FORMAT_FEATURE_STORAGE_IMAGE_ATOMIC_BIT) s2 |= D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_ADD | D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_EXCHANGE;
        o->Support1 = D3D12_FORMAT_SUPPORT1(s1);
        o->Support2 = D3D12_FORMAT_SUPPORT2(s2);
        return S_OK;
    }
    default:
        Unimplemented(("CheckFeatureSupport(" + std::to_string(int(feature)) + ")").c_str());
        return E_INVALIDARG;
    }
}

// ---------------------------------------------------------------- allocation queries
D3D12_RESOURCE_ALLOCATION_INFO STDMETHODCALLTYPE Device::GetResourceAllocationInfo(UINT, UINT count, const D3D12_RESOURCE_DESC* descs)
{
    D3D12_RESOURCE_ALLOCATION_INFO result{0, 0};
    for (UINT i = 0; i < count; ++i) {
        const auto& desc = descs[i];
        VkMemoryRequirements2 requirements{VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2};
        if (desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER) {
            VkBufferCreateInfo info = BufferCreateInfo(desc);
            VkDeviceBufferMemoryRequirements query{VK_STRUCTURE_TYPE_DEVICE_BUFFER_MEMORY_REQUIREMENTS, nullptr, &info};
            vk_.vkGetDeviceBufferMemoryRequirements(device_, &query, &requirements);
            const uint64_t safeAlign = VulkanPolicy::SafeBufferAlignment(
                properties_.vendorID, properties_.deviceID, requirements.memoryRequirements.size, requirements.memoryRequirements.alignment);
            if (safeAlign > requirements.memoryRequirements.alignment) {
                requirements.memoryRequirements.alignment = safeAlign;
                requirements.memoryRequirements.size = AlignUp(requirements.memoryRequirements.size, safeAlign);
            }
        } else {
            VkImageCreateInfo info{};
            FormatInfo format;
            if (!ImageCreateInfo(desc, info, format)) return {UINT64_MAX, 0};
            VkDeviceImageMemoryRequirements query{VK_STRUCTURE_TYPE_DEVICE_IMAGE_MEMORY_REQUIREMENTS, nullptr, &info};
            vk_.vkGetDeviceImageMemoryRequirements(device_, &query, &requirements);
        }
        const uint64_t alignment = std::max<uint64_t>({requirements.memoryRequirements.alignment, desc.Alignment ? desc.Alignment : kPlacementAlignment});
        result.SizeInBytes = AlignUp(result.SizeInBytes, alignment) + AlignUp(requirements.memoryRequirements.size, alignment);
        result.Alignment = std::max(result.Alignment, alignment);
    }
    return result;
}

D3D12_HEAP_PROPERTIES STDMETHODCALLTYPE Device::GetCustomHeapProperties(UINT, D3D12_HEAP_TYPE type)
{
    D3D12_HEAP_PROPERTIES properties{D3D12_HEAP_TYPE_CUSTOM};
    switch (type) {
    case D3D12_HEAP_TYPE_UPLOAD: properties.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE; properties.MemoryPoolPreference = D3D12_MEMORY_POOL_L0; break;
    case D3D12_HEAP_TYPE_READBACK: properties.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_WRITE_BACK; properties.MemoryPoolPreference = D3D12_MEMORY_POOL_L0; break;
    default: properties.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_NOT_AVAILABLE; properties.MemoryPoolPreference = D3D12_MEMORY_POOL_L1; break;
    }
    properties.CreationNodeMask = properties.VisibleNodeMask = 1;
    return properties;
}

void STDMETHODCALLTYPE Device::GetCopyableFootprints(const D3D12_RESOURCE_DESC* desc, UINT first, UINT count, UINT64 base,
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT* layouts, UINT* rows, UINT64* rowSizes, UINT64* total)
{
    if (!desc) return;
    if (desc->Dimension == D3D12_RESOURCE_DIMENSION_BUFFER) {
        if (layouts && count) layouts[0] = {base, {DXGI_FORMAT_UNKNOWN, UINT(desc->Width), 1, 1, UINT(AlignUp(desc->Width, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT))}};
        if (rows && count) rows[0] = 1;
        if (rowSizes && count) rowSizes[0] = desc->Width;
        if (total) *total = desc->Width;
        return;
    }
    const FormatInfo format = Format(desc->Format, (desc->Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) != 0);
    const UINT mips = desc->MipLevels ? desc->MipLevels : 1;
    const UINT layers = desc->Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D ? 1 : desc->DepthOrArraySize;
    uint64_t offset = 0, end = 0;
    for (UINT i = 0; i < count; ++i) {
        const UINT sub = first + i;
        const UINT mip = sub % mips;
        if (sub / mips >= layers) break;
        const UINT w = std::max<UINT>(1, UINT(desc->Width >> mip));
        const UINT h = std::max<UINT>(1, desc->Height >> mip);
        const UINT d = desc->Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D ? std::max<UINT>(1, desc->DepthOrArraySize >> mip) : 1;
        const uint64_t rowSize = uint64_t(w) * format.bytes;
        const uint64_t pitch = AlignUp(rowSize, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
        offset = AlignUp(end, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);
        if (layouts) layouts[i] = {base + offset, {desc->Format, w, h, d, UINT(pitch)}};
        if (rows) rows[i] = h;
        if (rowSizes) rowSizes[i] = rowSize;
        end = offset + pitch * (uint64_t(h) * d - 1) + rowSize;
    }
    if (total) *total = end;
}

// ---------------------------------------------------------------- descriptors
namespace {
Descriptor* At(D3D12_CPU_DESCRIPTOR_HANDLE handle) { return reinterpret_cast<Descriptor*>(handle.ptr); }

// View format against the resource's image: depth images keep their own format and pick an aspect.
void ViewFormat(Resource* resource, DXGI_FORMAT requested, VkFormat& format, VkImageAspectFlags& aspect)
{
    const FormatInfo image = Format(resource->desc().Format, (resource->desc().Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) != 0);
    if (image.depth) {
        format = resource->imageFormat();
        const FormatInfo view = Format(requested == DXGI_FORMAT_UNKNOWN ? resource->desc().Format : requested, true);
        aspect = (view.aspect == VK_IMAGE_ASPECT_STENCIL_BIT) ? VK_IMAGE_ASPECT_STENCIL_BIT : VK_IMAGE_ASPECT_DEPTH_BIT;
        return;
    }
    format = requested == DXGI_FORMAT_UNKNOWN ? resource->imageFormat() : Format(requested).format;
    aspect = VK_IMAGE_ASPECT_COLOR_BIT;
}
} // namespace

void STDMETHODCALLTYPE Device::CreateConstantBufferView(const D3D12_CONSTANT_BUFFER_VIEW_DESC* desc, D3D12_CPU_DESCRIPTOR_HANDLE dest)
{
    Descriptor* d = At(dest);
    *d = {};
    if (!desc) return;
    uint64_t offset = 0;
    Resource* resource = ResolveVa(desc->BufferLocation, offset);
    if (!resource) { Log("CreateConstantBufferView: unknown GPU VA 0x%llx", desc->BufferLocation); return; }
    d->kind = DescriptorKind::Cbv;
    d->resource = resource;
    d->buffer = {resource->buffer(), offset, desc->SizeInBytes};
}

void STDMETHODCALLTYPE Device::CreateShaderResourceView(ID3D12Resource* resourceIn, const D3D12_SHADER_RESOURCE_VIEW_DESC* desc, D3D12_CPU_DESCRIPTOR_HANDLE dest)
{
    Descriptor* d = At(dest);
    *d = {};
    if (!resourceIn) { Unimplemented("CreateShaderResourceView(null resource)"); return; }
    Resource* resource = Own<Resource>(resourceIn);
    d->resource = resource;
    d->defaultSwizzle = (!desc || desc->Shader4ComponentMapping == D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING);
    if (!d->defaultSwizzle) Unimplemented("SRV component mapping");
    if (resource->IsBuffer()) {
        if (!desc || desc->ViewDimension != D3D12_SRV_DIMENSION_BUFFER) { Log("buffer SRV without buffer desc"); return; }
        uint64_t stride = desc->Buffer.StructureByteStride;
        if (desc->Buffer.Flags & D3D12_BUFFER_SRV_FLAG_RAW) stride = 4;
        if (!stride) { Unimplemented("typed buffer SRV"); return; }
        d->stride = uint32_t(stride);
        d->kind = DescriptorKind::SrvBuffer;
        d->buffer = {resource->buffer(), desc->Buffer.FirstElement * stride, uint64_t(desc->Buffer.NumElements) * stride};
        return;
    }
    VkFormat format;
    VkImageAspectFlags aspect;
    ViewFormat(resource, desc ? desc->Format : DXGI_FORMAT_UNKNOWN, format, aspect);
    const auto& rd = resource->desc();
    uint32_t baseMip = 0, mips = rd.MipLevels ? rd.MipLevels : 1, baseLayer = 0, layers = rd.DepthOrArraySize;
    VkImageViewType type = layers > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
    if (desc) {
        switch (desc->ViewDimension) {
        case D3D12_SRV_DIMENSION_TEXTURE2D:
            type = VK_IMAGE_VIEW_TYPE_2D; baseMip = desc->Texture2D.MostDetailedMip; layers = 1;
            mips = desc->Texture2D.MipLevels == UINT(-1) ? mips - baseMip : desc->Texture2D.MipLevels;
            break;
        case D3D12_SRV_DIMENSION_TEXTURE2DARRAY:
            type = VK_IMAGE_VIEW_TYPE_2D_ARRAY; baseMip = desc->Texture2DArray.MostDetailedMip;
            mips = desc->Texture2DArray.MipLevels == UINT(-1) ? mips - baseMip : desc->Texture2DArray.MipLevels;
            baseLayer = desc->Texture2DArray.FirstArraySlice; layers = desc->Texture2DArray.ArraySize;
            break;
        default: Unimplemented("SRV dimension"); return;
        }
    }
    VkImageView view = resource->View(format, type, aspect, baseMip, mips, baseLayer, layers, VK_IMAGE_USAGE_SAMPLED_BIT);
    if (!view) return;
    d->viewType = type;
    d->viewFormat = format;
    d->baseMip = baseMip;
    d->baseLayer = baseLayer;
    d->kind = DescriptorKind::SrvImage;
    d->image = {VK_NULL_HANDLE, view, VK_IMAGE_LAYOUT_GENERAL};
    if (type == VK_IMAGE_VIEW_TYPE_2D)
        d->cudaArrayView = resource->View(format, VK_IMAGE_VIEW_TYPE_2D_ARRAY, aspect, baseMip, mips, baseLayer, 1, VK_IMAGE_USAGE_SAMPLED_BIT);
}

void STDMETHODCALLTYPE Device::CreateUnorderedAccessView(ID3D12Resource* resourceIn, ID3D12Resource* counter, const D3D12_UNORDERED_ACCESS_VIEW_DESC* desc,
    D3D12_CPU_DESCRIPTOR_HANDLE dest)
{
    Descriptor* d = At(dest);
    *d = {};
    if (!resourceIn) { Unimplemented("CreateUnorderedAccessView(null resource)"); return; }
    if (counter) { Unimplemented("UAV counter resource"); return; }
    Resource* resource = Own<Resource>(resourceIn);
    d->resource = resource;
    if (resource->IsBuffer()) {
        if (!desc || desc->ViewDimension != D3D12_UAV_DIMENSION_BUFFER) { Log("buffer UAV without buffer desc"); return; }
        uint64_t stride = desc->Buffer.StructureByteStride;
        if (desc->Buffer.Flags & D3D12_BUFFER_UAV_FLAG_RAW) stride = 4;
        if (!stride) { Unimplemented("typed buffer UAV"); return; }
        d->stride = uint32_t(stride);
        d->kind = DescriptorKind::UavBuffer;
        d->buffer = {resource->buffer(), desc->Buffer.FirstElement * stride, uint64_t(desc->Buffer.NumElements) * stride};
        return;
    }
    VkFormat format;
    VkImageAspectFlags aspect;
    ViewFormat(resource, desc ? desc->Format : DXGI_FORMAT_UNKNOWN, format, aspect);
    const auto& rd = resource->desc();
    uint32_t mip = 0, baseLayer = 0, layers = rd.DepthOrArraySize;
    VkImageViewType type = layers > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
    if (desc) {
        switch (desc->ViewDimension) {
        case D3D12_UAV_DIMENSION_TEXTURE2D: type = VK_IMAGE_VIEW_TYPE_2D; mip = desc->Texture2D.MipSlice; layers = 1; break;
        case D3D12_UAV_DIMENSION_TEXTURE2DARRAY:
            type = VK_IMAGE_VIEW_TYPE_2D_ARRAY; mip = desc->Texture2DArray.MipSlice;
            baseLayer = desc->Texture2DArray.FirstArraySlice; layers = desc->Texture2DArray.ArraySize;
            break;
        default: Unimplemented("UAV dimension"); return;
        }
    }
    VkImageView view = resource->View(format, type, aspect, mip, 1, baseLayer, layers, VK_IMAGE_USAGE_STORAGE_BIT);
    if (!view) return;
    d->viewType = type;
    d->viewFormat = format;
    d->baseMip = mip;
    d->baseLayer = baseLayer;
    d->defaultSwizzle = true;
    d->kind = DescriptorKind::UavImage;
    d->image = {VK_NULL_HANDLE, view, VK_IMAGE_LAYOUT_GENERAL};
    if (type == VK_IMAGE_VIEW_TYPE_2D)
        d->cudaArrayView = resource->View(format, VK_IMAGE_VIEW_TYPE_2D_ARRAY, aspect, mip, 1, baseLayer, 1, VK_IMAGE_USAGE_STORAGE_BIT);
}

void STDMETHODCALLTYPE Device::CreateRenderTargetView(ID3D12Resource* resource, const D3D12_RENDER_TARGET_VIEW_DESC*, D3D12_CPU_DESCRIPTOR_HANDLE dest)
{
    Descriptor* d = At(dest);
    *d = {};
    d->kind = DescriptorKind::Rtv;
    d->resource = Own<Resource>(resource);
}

void STDMETHODCALLTYPE Device::CreateDepthStencilView(ID3D12Resource* resource, const D3D12_DEPTH_STENCIL_VIEW_DESC*, D3D12_CPU_DESCRIPTOR_HANDLE dest)
{
    Descriptor* d = At(dest);
    *d = {};
    d->kind = DescriptorKind::Dsv;
    d->resource = Own<Resource>(resource);
}

VkSamplerCreateInfo SamplerInfo(D3D12_FILTER filter, D3D12_TEXTURE_ADDRESS_MODE u, D3D12_TEXTURE_ADDRESS_MODE v, D3D12_TEXTURE_ADDRESS_MODE w,
                                float bias, UINT anisotropy, D3D12_COMPARISON_FUNC comparison, VkBorderColor border, float minLod, float maxLod);

void STDMETHODCALLTYPE Device::CreateSampler(const D3D12_SAMPLER_DESC* desc, D3D12_CPU_DESCRIPTOR_HANDLE dest)
{
    Descriptor* d = At(dest);
    *d = {};
    if (!desc) return;
    const bool white = desc->BorderColor[0] > 0.5f;
    const bool opaque = desc->BorderColor[3] > 0.5f;
    const VkBorderColor border = white ? VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE : (opaque ? VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK : VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK);
    const VkSamplerCreateInfo info = SamplerInfo(desc->Filter, desc->AddressU, desc->AddressV, desc->AddressW, desc->MipLODBias, desc->MaxAnisotropy,
                                                 desc->ComparisonFunc, border, desc->MinLOD, desc->MaxLOD);
    d->kind = DescriptorKind::Sampler;
    d->image.sampler = Sampler(info);
}

void STDMETHODCALLTYPE Device::CopyDescriptors(UINT destRanges, const D3D12_CPU_DESCRIPTOR_HANDLE* destStarts, const UINT* destSizes,
    UINT srcRanges, const D3D12_CPU_DESCRIPTOR_HANDLE* srcStarts, const UINT* srcSizes, D3D12_DESCRIPTOR_HEAP_TYPE)
{
    UINT di = 0, dOff = 0, si = 0, sOff = 0;
    while (di < destRanges && si < srcRanges) {
        const UINT dSize = destSizes ? destSizes[di] : 1;
        const UINT sSize = srcSizes ? srcSizes[si] : 1;
        At(destStarts[di])[dOff] = At(srcStarts[si])[sOff];
        if (++dOff == dSize) { ++di; dOff = 0; }
        if (++sOff == sSize) { ++si; sOff = 0; }
    }
}

void STDMETHODCALLTYPE Device::CopyDescriptorsSimple(UINT count, D3D12_CPU_DESCRIPTOR_HANDLE dest, D3D12_CPU_DESCRIPTOR_HANDLE src, D3D12_DESCRIPTOR_HEAP_TYPE)
{
    memmove(At(dest), At(src), size_t(count) * sizeof(Descriptor));
}

void SetCommandListFlowShare(ID3D12GraphicsCommandList* list, FlowShareRecording* recording) noexcept
{
    if (!list) return;
    Own<CommandList>(list)->SetFlowShare(recording);
}

bool IsFlowUpReady(ID3D12Device* device) noexcept
{
    if (!device) return false;
    const auto* dev = static_cast<const Device*>(device);
    return dev->flowUpReady() && !dev->flowUpFailed();
}

bool HasFlowUpProgram(ID3D12Device* device) noexcept
{
    if (!device) return false;
    const auto* dev = static_cast<const Device*>(device);
    return dev->hasFlowUpProgram() && !dev->flowUpFailed();
}


bool IsOpticalComposeActive(ID3D12Device* device) noexcept
{
    auto* own = Own<Device>(device);
    return own && own->IsOpticalComposeActive();
}

bool IsDeltaWarpUntested(ID3D12Device* device) noexcept
{
    auto* own = Own<Device>(device);
    return own && own->IsDeltaWarpUntested(); // 7423 or any other: without the first, NVIDIA would have no latch
}

uint64_t DeltaWarpSeenCount(ID3D12Device* device) noexcept
{
    auto* own = Own<Device>(device);
    return own ? own->OpticalWarpSeenCount() : 0u;
}

uint64_t OpticalComposeCommitCount(ID3D12Device* device) noexcept
{
    auto* own = Own<Device>(device);
    return own ? own->OpticalComposeCommitCount() : 0u;
}

OpticalComposeStats GetOpticalComposeStats(ID3D12Device* device)
{
    auto* own = Own<Device>(device);
    return own ? own->GetOpticalComposeStats() : OpticalComposeStats{};
}

} // namespace xvk

// ---------------------------------------------------------------- host entry points
namespace xvk {

namespace {
// The vtable of xvk's Device, recorded when the first one is made. Device is final, so every xvk device has this
// vtable and no other ID3D12Device does; IsXvkDevice compares it without casting a device that may not be ours.
std::atomic<const void*> gDeviceVtable{nullptr};
}

HRESULT CreateDevice(const DeviceDesc& desc, REFIID riid, void** out) noexcept
{
    if (!out) return E_INVALIDARG;
    *out = nullptr;
    try {
        auto* device = new Device();
        gDeviceVtable.store(*reinterpret_cast<const void* const*>(static_cast<ID3D12Device*>(device)), std::memory_order_release);
        const HRESULT hr = device->Init(desc);
        if (FAILED(hr)) { device->Release(); return hr; }
        const HRESULT qi = device->QueryInterface(riid, out);
        device->Release();
        return qi;
    } catch (...) {
        return E_OUTOFMEMORY;
    }
}

// vkprov.1: the device and resources passed here are this layer's own (a recorded device the caller created).
bool BeginRecording(ID3D12Device* d3d, VkCommandBuffer commandBuffer) noexcept
{
    if (!d3d) return false;
    try { return Own<Device>(static_cast<ID3D12Device1*>(d3d))->BeginRecording(commandBuffer); }
    catch (...) { return false; }
}

void EndRecording(ID3D12Device* d3d) noexcept
{
    if (!d3d) return;
    try { Own<Device>(static_cast<ID3D12Device1*>(d3d))->EndRecording(); }
    catch (...) {}
}

void CancelRecording(ID3D12Device* d3d) noexcept
{
    if (!d3d) return;
    try { Own<Device>(static_cast<ID3D12Device1*>(d3d))->CancelRecording(); }
    catch (...) {}
}

void DiscardLastRecording(ID3D12Device* d3d) noexcept
{
    if (!d3d) return;
    try { Own<Device>(static_cast<ID3D12Device1*>(d3d))->DiscardLastRecording(); }
    catch (...) {}
}

bool WaitRecordedIdle(ID3D12Device* d3d, uint64_t timeoutNs) noexcept
{
    if (!d3d) return false;
    try { return Own<Device>(static_cast<ID3D12Device1*>(d3d))->WaitIdle(timeoutNs); }
    catch (...) { return false; }
}

bool DeferDestroyAfterRecorded(ID3D12Device* d3d, std::function<void()> destroy) noexcept
{
    if (!d3d || !destroy) return false;
    try { return Own<Device>(static_cast<ID3D12Device1*>(d3d))->DeferDestroy(std::move(destroy)); }
    catch (...) { return false; }
}

void AbandonDevice(ID3D12Device* d3d) noexcept
{
    if (!d3d) return;
    try { Own<Device>(static_cast<ID3D12Device1*>(d3d))->Abandon(); }
    catch (...) {}
}

VkImage ImageOf(ID3D12Resource* resource) noexcept
{
    if (!resource) return VK_NULL_HANDLE;
    auto* own = Own<Resource>(resource);
    return own->IsBuffer() ? VK_NULL_HANDLE : own->image();
}

HRESULT WrapExternalImage(ID3D12Device* d3d, const D3D12_RESOURCE_DESC& desc, VkImage image,
                          VkFormat imageFormat, REFIID riid, void** out) noexcept
{
    if (!d3d || !image || !out) return E_INVALIDARG;
    try {
        auto* own = Own<Device>(static_cast<ID3D12Device1*>(d3d));
        const D3D12_HEAP_PROPERTIES heap{D3D12_HEAP_TYPE_DEFAULT};
        auto* resource = new Resource(own, desc, heap, D3D12_HEAP_FLAG_NONE);
        return Hand(resource, resource->InitExternalImage(image, imageFormat), riid, out);
    } catch (...) {
        return E_OUTOFMEMORY;
    }
}

bool InstallTensorCores(ID3D12Device* device, const void* fatbin, size_t bytes, const TensorOptions& options, std::string& reason) noexcept
{
    auto* own = Own<Device>(device);
    return own && own->InstallTensor({static_cast<const unsigned char*>(fatbin), bytes}, options, reason);
}
void SetTensorCoresEnabled(ID3D12Device* device, bool enabled) noexcept
{
    if (auto* own = Own<Device>(device)) own->tensor().Enable(enabled);
}

bool InstallCoopMatrix(ID3D12Device* device, const wchar_t* moduleDir, const CoopMatrixOptions& options, std::string& reason) noexcept
{
    auto* own = Own<Device>(device);
    return own && moduleDir && own->InstallCoopMat(std::filesystem::path(moduleDir), options, reason);
}
void SetCoopMatrixEnabled(ID3D12Device* device, bool enabled) noexcept
{
    if (auto* own = Own<Device>(device)) own->coopmat().Enable(enabled);
}
const char* InstallAco(ID3D12Device* device, const AcoOptions& options) noexcept
{
    auto* own = Own<Device>(device);
    if (!own) return "device";
    try {
        auto chain = std::make_unique<AcoChain>(*own);
        const char* const why = chain->Install(options);
        if (!why) own->SetAco(std::move(chain));
        return why;
    }
    catch (...) {
        return "memory";
    }
}
void ForgetAco(ID3D12Device* device) noexcept
{
    if (auto* own = Own<Device>(device); own && own->aco()) own->aco()->Rest();
}
void FlushPipelineCaches(ID3D12Device* device) noexcept
{
    if (auto* own = Own<Device>(device)) {
        own->SaveBasePipelineCache(true);
        own->coopmat().SavePipelineCache(true);
    }
}
bool HasCoopMatrixStride5(ID3D12Device* device) noexcept
{
    auto* own = Own<Device>(device);
    return own && own->coopmat().hasStride5();
}
void ResetCoopMatrixBatchStride(ID3D12Device* device) noexcept
{
    if (auto* own = Own<Device>(device)) own->coopmat().ResetBatchStrideCounters();
}
void SetCoopMatrixLayerTimestamps(ID3D12Device* device, CoopMatrixLayerTimestamps* timestamps) noexcept
{
    if (auto* own = Own<Device>(device)) own->coopmat().SetLayerTimestamps(timestamps);
}
bool WantsCoopMatrixTimes(ID3D12Device* device) noexcept
{
    auto* own = Own<Device>(device);
    return own && own->coopmat().WantsTimes();
}
void TookCoopMatrixTimes(ID3D12Device* device, const CoopMatrixLayerTimestamps& timestamps, const double (&seconds)[17]) noexcept
{
    if (auto* own = Own<Device>(device)) own->coopmat().TookTimes(timestamps, seconds);
}
void SetCoopMatrixParitySlot(ID3D12Device* device, uint32_t slot) noexcept
{
    if (auto* own = Own<Device>(device)) own->coopmat().SetParitySlot(slot);
}
void PollCoopMatrixParity(ID3D12Device* device, uint32_t completedSlot) noexcept
{
    if (auto* own = Own<Device>(device)) own->coopmat().PollParityResults(completedSlot);
}

void SetPassTimestamps(ID3D12Device* device, PassTimestamps* timestamps) noexcept
{
    if (auto* own = Own<Device>(device)) own->SetPassTimestamps(timestamps);
}

void ConsumeCoopMatrixBatchStride(ID3D12Device* device, uint32_t& outStride4, uint32_t& outStride5, uint32_t& outFallbacks) noexcept
{
    if (auto* own = Own<Device>(device))
    {
        own->coopmat().ConsumeBatchStrideCounters(outStride4, outStride5, outFallbacks);
    }
    else
    {
        outStride4 = 0u;
        outStride5 = 0u;
        outFallbacks = 0u;
    }
}

namespace {
std::optional<std::string_view> ReadAsciiEnv(const wchar_t* name, std::string& storage) noexcept
{
    wchar_t buf[64]{};
    const DWORD len = GetEnvironmentVariableW(name, buf, static_cast<DWORD>(std::size(buf)));
    if (len == 0u || len >= std::size(buf)) return std::nullopt;
    storage.clear();
    storage.reserve(len);
    for (DWORD i = 0; i < len; ++i)
        storage.push_back(buf[i] < 0x80 ? static_cast<char>(buf[i]) : '?');
    return std::string_view(storage);
}

struct SelfTestBuf
{
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void* mapped = nullptr;
    VkDeviceSize size = 0;
};

bool CreateHostSelfTestBuffer(Device& dev, VkDeviceSize bytes, const void* initData, SelfTestBuf& out)
{
    const auto& vk = dev.vk();
    const VkDevice vkDev = dev.vkDevice();
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = bytes;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vk.vkCreateBuffer(vkDev, &bci, nullptr, &out.buffer) != VK_SUCCESS) return false;

    VkMemoryRequirements req{};
    vk.vkGetBufferMemoryRequirements(vkDev, out.buffer, &req);
    uint32_t memType = 0;
    if (!dev.FindMemoryType(req.memoryTypeBits, D3D12_HEAP_TYPE_READBACK, memType) &&
        !dev.FindMemoryType(req.memoryTypeBits, D3D12_HEAP_TYPE_UPLOAD, memType))
        return false;

    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = memType;
    if (vk.vkAllocateMemory(vkDev, &mai, nullptr, &out.memory) != VK_SUCCESS) return false;
    if (vk.vkBindBufferMemory(vkDev, out.buffer, out.memory, 0) != VK_SUCCESS) return false;
    if (vk.vkMapMemory(vkDev, out.memory, 0, bytes, 0, &out.mapped) != VK_SUCCESS || !out.mapped) return false;
    if (initData)
        memcpy(out.mapped, initData, static_cast<size_t>(bytes));
    else
        memset(out.mapped, 0xCC, static_cast<size_t>(bytes));
    out.size = bytes;
    return true;
}

void DestroySelfTestBuffer(const VkFns& vk, VkDevice vkDev, SelfTestBuf& b) noexcept
{
    if (b.mapped && b.memory != VK_NULL_HANDLE) {
        vk.vkUnmapMemory(vkDev, b.memory);
        b.mapped = nullptr;
    }
    if (b.buffer != VK_NULL_HANDLE) {
        vk.vkDestroyBuffer(vkDev, b.buffer, nullptr);
        b.buffer = VK_NULL_HANDLE;
    }
    if (b.memory != VK_NULL_HANDLE) {
        vk.vkFreeMemory(vkDev, b.memory, nullptr);
        b.memory = VK_NULL_HANDLE;
    }
}
} // namespace

xefg_dp4a_perf::DotSupportLevel Device::DotSupport(uint32_t* outWaveSize) const noexcept
{
    if (outWaveSize) *outWaveSize = dotBaseDecision_.waveSize;
    const auto st = static_cast<VulkanDp4aPolicy::SelfTestState>(dotSelfTestState_.load(std::memory_order_acquire));
    if (st == VulkanDp4aPolicy::SelfTestState::Failed)
        return xefg_dp4a_perf::DotSupportLevel::None;
    return dotBaseDecision_.level;
}

const char* Device::DotSupportReason() const noexcept
{
    const auto st = static_cast<VulkanDp4aPolicy::SelfTestState>(dotSelfTestState_.load(std::memory_order_acquire));
    if (st == VulkanDp4aPolicy::SelfTestState::Failed)
        return "self_test_failed";
    return dotBaseDecision_.reason ? dotBaseDecision_.reason : "none";
}

std::string Device::DeltaWarpReason() const
{
    std::lock_guard lock(deltaWarpMutex_);
    return deltaWarpReason_;
}

void Device::InitDeltaWarpOverride()
{
    std::string envStorage;
    const auto envOpt = ReadAsciiEnv(L"XEFG_DELTA_WARP", envStorage);

    VulkanPolicy::DeltaWarpGateInput gateIn{};
    gateIn.vendorId = properties_.vendorID;
    gateIn.driverId = driverId_;
    gateIn.apiVersion = properties_.apiVersion;
    gateIn.maxPushConstantsSize = properties_.limits.maxPushConstantsSize;
    gateIn.storageImageWriteWithoutFormat = storageImageWriteWithoutFormatEnabled_;
    gateIn.minSubgroupSize = subgroupSizeProps_.minSubgroupSize;
    gateIn.maxSubgroupSize = subgroupSizeProps_.maxSubgroupSize;
    gateIn.requiredSubgroupComputeStage =
        (subgroupSizeProps_.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0;
    gateIn.dotPreferred = (dotBaseDecision_.level == xefg_dp4a_perf::DotSupportLevel::Preferred);
    gateIn.iniEnabled = rewrittenWarpEnabled_;
    gateIn.allowUntested = warpAnyAmd_;
    gateIn.crashLatched = opticalComposeCrashLatched_;
    gateIn.dotAccelerated = dot4x8SignedAccel_;
    gateIn.softwareDevice = properties_.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU;
    gateIn.envOverride = envOpt ? envStorage.c_str() : nullptr;

    const auto decision = VulkanPolicy::ResolveDeltaWarpGate(gateIn);
    if (!decision.enabled) {
        deltaWarpActive_.store(false, std::memory_order_release);
        {
            std::lock_guard lock(deltaWarpMutex_);
            deltaWarpReason_ = decision.reason ? decision.reason : "unknown";
        }
        Log("delta_warp {\"state\":\"off\",\"reason\":\"%s\",\"program\":7423}",
            decision.reason ? decision.reason : "unknown");
    } else {
        std::string installReason;
        if (programs_.InstallDeltaWarpFromDisk(installReason, true, false, nullptr)) {
            deltaWarpActive_.store(true, std::memory_order_release);
            {
                std::lock_guard lock(deltaWarpMutex_);
                deltaWarpReason_ = decision.reason;
            }
            deltaWarpUntested_.store(std::strcmp(decision.reason, "ok") != 0, std::memory_order_release);
            Log("delta_warp {\"state\":\"on\",\"reason\":\"%s\",\"program\":7423,\"driver_id\":%u,\"device\":\"0x%04x\"}",
                decision.reason, driverId_, properties_.deviceID);
            Log("delta_warp_variant {\"api\":\"xvk\",\"program\":7423,\"model\":18,\"packed\":0,\"state\":\"on\",\"reason\":\"%s\"}",
                decision.reason);
        } else {
            deltaWarpActive_.store(false, std::memory_order_release);
            {
                std::lock_guard lock(deltaWarpMutex_);
                deltaWarpReason_ = installReason;
            }
            Log("delta_warp {\"state\":\"off\",\"reason\":\"%s\",\"program\":7423}",
                installReason.c_str());
            Log("delta_warp_variant {\"api\":\"xvk\",\"program\":7423,\"model\":18,\"packed\":0,\"state\":\"off\",\"reason\":\"%s\"}",
                installReason.c_str());
        }
    }

    // W16: 7 additional warp variants (Model 16 + remaining Model 18), gated by RewrittenWarpAll / XEFG_DELTA_WARP_ALL.
    std::string envAllStorage;
    const auto envAllOpt = ReadAsciiEnv(L"XEFG_DELTA_WARP_ALL", envAllStorage);
    VulkanPolicy::DeltaWarpAllGateInput allIn{};
    allIn.vendorId = properties_.vendorID;
    allIn.driverId = driverId_;
    allIn.apiVersion = properties_.apiVersion;
    allIn.maxPushConstantsSize = properties_.limits.maxPushConstantsSize;
    allIn.storageImageWriteWithoutFormat = storageImageWriteWithoutFormatEnabled_;
    allIn.minSubgroupSize = subgroupSizeProps_.minSubgroupSize;
    allIn.maxSubgroupSize = subgroupSizeProps_.maxSubgroupSize;
    allIn.requiredSubgroupComputeStage =
        (subgroupSizeProps_.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0;
    allIn.dotPreferred = (dotBaseDecision_.level == xefg_dp4a_perf::DotSupportLevel::Preferred);
    allIn.dotAccelerated = dot4x8SignedAccel_;
    allIn.softwareDevice = properties_.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU;
    allIn.allowUntested = warpAnyAmd_;
    allIn.crashLatched = opticalComposeCrashLatched_;
    allIn.iniEnabled = rewrittenWarpAllEnabled_;
    allIn.envOverride = envAllOpt ? envAllStorage.c_str() : nullptr;

    const auto allDecision = VulkanPolicy::ResolveDeltaWarpAllGate(allIn);
    if (!allDecision.enabled) {
        if (rewrittenWarpAllEnabled_ || envAllOpt) {
            Log("delta_warp_variant {\"api\":\"xvk\",\"program\":0,\"model\":0,\"packed\":0,\"state\":\"off\",\"reason\":\"%s\"}",
                allDecision.reason ? allDecision.reason : "unknown");
        }
        return;
    }

    std::string allReason;
    std::vector<ProgramSet::DeltaWarpVariantInstallResult> results;
    const bool anyInstalled = programs_.InstallDeltaWarpFromDisk(allReason, false, true, &results);
    if (results.empty()) {
        Log("delta_warp_variant {\"api\":\"xvk\",\"program\":0,\"model\":0,\"packed\":0,\"state\":\"off\",\"reason\":\"%s\"}",
            allReason.c_str());
        return;
    }
    if (anyInstalled) // nobody has run them, on any driver
        deltaWarpUntested_.store(true, std::memory_order_release);
    for (const auto& r : results) {
        Log("delta_warp_variant {\"api\":\"xvk\",\"program\":%u,\"model\":%u,\"packed\":%u,\"state\":\"%s\",\"reason\":\"%s\"}",
            r.program, static_cast<unsigned>(r.model), r.packed ? 1u : 0u,
            r.installed ? "on" : "off",
            r.installed ? allDecision.reason : r.reason.c_str());
    }
}

VulkanDp4aPolicy::SelfTestState Device::DotSelfTestState() const noexcept
{
    return static_cast<VulkanDp4aPolicy::SelfTestState>(dotSelfTestState_.load(std::memory_order_acquire));
}

bool Device::RunDotSelfTestSync(VkQueue queue, uint32_t waveSize,
                                const std::vector<uint32_t>& convSpv, const std::vector<uint8_t>& convRs,
                                const std::vector<uint32_t>& unetSpv, const std::vector<uint8_t>& unetRs,
                                std::string& outReason)
{
    if (queue == VK_NULL_HANDLE) { outReason = "no_queue"; return false; }

    auto compilePso = [&](const std::vector<uint32_t>& spv, const std::vector<uint8_t>& rs,
                          const char* tag, ID3D12PipelineState*& outPso) -> bool {
        ID3D12RootSignature* rootSigIface = nullptr;
        if (FAILED(CreateRootSignature(0, rs.data(), rs.size(), IID_PPV_ARGS(&rootSigIface))) || !rootSigIface) {
            outReason = std::string(tag) + "_root_sig_create";
            return false;
        }
        D3D12_COMPUTE_PIPELINE_STATE_DESC psoDesc{};
        psoDesc.pRootSignature = rootSigIface;
        psoDesc.CS = {spv.data(), spv.size() * sizeof(uint32_t)};
        const HRESULT psoHr = CreateComputePipelineState(&psoDesc, IID_PPV_ARGS(&outPso));
        rootSigIface->Release();
        if (FAILED(psoHr) || !outPso) {
            outReason = std::string(tag) + "_pipeline_create";
            return false;
        }
        return true;
    };

    ID3D12PipelineState* convPsoIface = nullptr;
    ID3D12PipelineState* unetPsoIface = nullptr;
    if (!compilePso(convSpv, convRs, "conv", convPsoIface))
        return false;
    if (!compilePso(unetSpv, unetRs, "unet", unetPsoIface)) {
        convPsoIface->Release();
        return false;
    }

    const auto convCase = VulkanDp4aPolicy::In64SmallTest::BuildDeterministicCase();
    const auto unetCase = VulkanDp4aPolicy::UNetL10SmallTest::BuildDeterministicCase();
    SelfTestBuf convIn{}, convWt{}, convParam{}, convOut{};
    SelfTestBuf unetIn{}, unetWt{}, unetParam{}, unetOut{};
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;

    auto cleanup = [&]() noexcept {
        if (fence != VK_NULL_HANDLE) vk_.vkDestroyFence(device_, fence, nullptr);
        if (pool != VK_NULL_HANDLE) vk_.vkDestroyCommandPool(device_, pool, nullptr);
        DestroySelfTestBuffer(vk_, device_, unetOut);
        DestroySelfTestBuffer(vk_, device_, unetParam);
        DestroySelfTestBuffer(vk_, device_, unetWt);
        DestroySelfTestBuffer(vk_, device_, unetIn);
        DestroySelfTestBuffer(vk_, device_, convOut);
        DestroySelfTestBuffer(vk_, device_, convParam);
        DestroySelfTestBuffer(vk_, device_, convWt);
        DestroySelfTestBuffer(vk_, device_, convIn);
        if (unetPsoIface) unetPsoIface->Release();
        if (convPsoIface) convPsoIface->Release();
    };

    if (!CreateHostSelfTestBuffer(*this, convCase.input.size() * sizeof(uint32_t), convCase.input.data(), convIn) ||
        !CreateHostSelfTestBuffer(*this, convCase.weights.size() * sizeof(int32_t), convCase.weights.data(), convWt) ||
        !CreateHostSelfTestBuffer(*this, convCase.params.size() * sizeof(int32_t), convCase.params.data(), convParam) ||
        !CreateHostSelfTestBuffer(*this, convCase.expectedOut.size() * sizeof(uint32_t), nullptr, convOut) ||
        !CreateHostSelfTestBuffer(*this, unetCase.input.size() * sizeof(uint32_t), unetCase.input.data(), unetIn) ||
        !CreateHostSelfTestBuffer(*this, unetCase.weights.size() * sizeof(int32_t), unetCase.weights.data(), unetWt) ||
        !CreateHostSelfTestBuffer(*this, unetCase.params.size() * sizeof(float), unetCase.params.data(), unetParam) ||
        !CreateHostSelfTestBuffer(*this, unetCase.expectedOut.size() * sizeof(uint32_t), nullptr, unetOut)) {
        outReason = "buffer_alloc";
        cleanup();
        return false;
    }

    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr,
                                VK_COMMAND_POOL_CREATE_TRANSIENT_BIT, queueFamily_};
    if (vk_.vkCreateCommandPool(device_, &pci, nullptr, &pool) != VK_SUCCESS) {
        outReason = "cmd_pool";
        cleanup();
        return false;
    }
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, pool,
                                     VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    if (vk_.vkAllocateCommandBuffers(device_, &cbai, &cmd) != VK_SUCCESS) {
        outReason = "cmd_alloc";
        cleanup();
        return false;
    }
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    if (vk_.vkCreateFence(device_, &fci, nullptr, &fence) != VK_SUCCESS) {
        outReason = "fence_create";
        cleanup();
        return false;
    }

    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
                                VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    if (vk_.vkBeginCommandBuffer(cmd, &bi) != VK_SUCCESS) {
        outReason = "cmd_begin";
        cleanup();
        return false;
    }

    // 1) PortConvDot (In64Small)
    {
        PipelineState* pso = Own<PipelineState>(convPsoIface);
        vk_.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pso->pipeline());
        VkDescriptorBufferInfo dbis[4] = {
            {convIn.buffer, 0, convIn.size},
            {convWt.buffer, 0, convWt.size},
            {convParam.buffer, 0, convParam.size},
            {convOut.buffer, 0, convOut.size},
        };
        VkWriteDescriptorSet writes[4]{};
        for (uint32_t i = 0; i < 4; ++i) {
            writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE,
                         i + 1u, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbis[i], nullptr};
        }
        vk_.vkCmdPushDescriptorSetKHR(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pso->layout(), 0, 4, writes);
        vk_.vkCmdPushConstants(cmd, pso->layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0,
                               sizeof(convCase.pushConstants), convCase.pushConstants);
        vk_.vkCmdDispatch(cmd,
                          VulkanDp4aPolicy::In64SmallTest::kDispatchX,
                          VulkanDp4aPolicy::In64SmallTest::kDispatchY,
                          VulkanDp4aPolicy::In64SmallTest::kDispatchZ);
    }

    // 2) PortUNetConvDot (L10 Small, including +64 byte root SRV offset on Bias)
    {
        PipelineState* pso = Own<PipelineState>(unetPsoIface);
        vk_.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pso->pipeline());
        constexpr VkDeviceSize kBiasOff = VulkanDp4aPolicy::UNetL10SmallTest::kBiasByteOffset;
        VkDescriptorBufferInfo dbis[5] = {
            {unetIn.buffer, 0, unetIn.size},
            {unetWt.buffer, 0, unetWt.size},
            {unetParam.buffer, 0, kBiasOff},
            {unetParam.buffer, kBiasOff, kBiasOff},
            {unetOut.buffer, 0, unetOut.size},
        };
        VkWriteDescriptorSet writes[5]{};
        for (uint32_t i = 0; i < 5; ++i) {
            writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE,
                         i + 1u, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbis[i], nullptr};
        }
        vk_.vkCmdPushDescriptorSetKHR(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pso->layout(), 0, 5, writes);
        vk_.vkCmdPushConstants(cmd, pso->layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0,
                               sizeof(unetCase.pushConstants), unetCase.pushConstants);
        vk_.vkCmdDispatch(cmd,
                          VulkanDp4aPolicy::UNetL10SmallTest::kDispatchX,
                          VulkanDp4aPolicy::UNetL10SmallTest::kDispatchY,
                          VulkanDp4aPolicy::UNetL10SmallTest::kDispatchZ);
    }

    VkMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    barrier.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    barrier.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    barrier.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
    barrier.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &barrier;
    vk_.vkCmdPipelineBarrier2(cmd, &dep);

    if (vk_.vkEndCommandBuffer(cmd) != VK_SUCCESS) {
        outReason = "cmd_end";
        cleanup();
        return false;
    }

    VkCommandBufferSubmitInfo cbsi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, cmd, 0};
    VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    si.commandBufferInfoCount = 1;
    si.pCommandBufferInfos = &cbsi;
    if (vk_.vkQueueSubmit2(queue, 1, &si, fence) != VK_SUCCESS) {
        outReason = "queue_submit";
        cleanup();
        return false;
    }
    if (vk_.vkWaitForFences(device_, 1, &fence, VK_TRUE, 2'000'000'000ull) != VK_SUCCESS) {
        outReason = "fence_timeout";
        cleanup();
        return false;
    }

    const auto convCmp = VulkanDp4aPolicy::In64SmallTest::CompareOutput(
        static_cast<const uint32_t*>(convOut.mapped),
        convCase.expectedOut.size(),
        convCase.expectedOut);
    const auto unetCmp = VulkanDp4aPolicy::UNetL10SmallTest::CompareOutput(
        static_cast<const uint32_t*>(unetOut.mapped),
        unetCase.expectedOut.size(),
        unetCase.expectedOut);
    cleanup();
    if (!convCmp.ok) {
        char buf[112]{};
        std::snprintf(buf, sizeof(buf), "conv_mismatch_%u_of_%u_at_%u_exp_0x%08x_got_0x%08x",
                      convCmp.mismatches, convCmp.checkedWords, convCmp.firstMismatchWord, convCmp.expected, convCmp.actual);
        outReason = buf;
        return false;
    }
    if (!unetCmp.ok) {
        char buf[112]{};
        std::snprintf(buf, sizeof(buf), "unet_mismatch_%u_of_%u_at_%u_exp_0x%08x_got_0x%08x",
                      unetCmp.mismatches, unetCmp.checkedWords, unetCmp.firstMismatchWord, unetCmp.expected, unetCmp.actual);
        outReason = buf;
        return false;
    }
    outReason = "ok";
    (void)waveSize;
    return true;
}

void Device::QueueDotSelfTestRecorded(uint32_t waveSize,
                                      const std::vector<uint32_t>& convSpv, const std::vector<uint8_t>& convRs,
                                      const std::vector<uint32_t>& unetSpv, const std::vector<uint8_t>& unetRs)
{
    // Compile both Conv and UNet probes during Init to fail closed immediately if subgroup control or SPIR-V compilation fails,
    // then release before queuing into pendingInit_ so pendingInit_ never holds a Device ref-count cycle.
    auto probeCompile = [&](const std::vector<uint32_t>& spv, const std::vector<uint8_t>& rs, const char* tag) -> bool {
        ID3D12RootSignature* probeRs = nullptr;
        if (FAILED(CreateRootSignature(0, rs.data(), rs.size(), IID_PPV_ARGS(&probeRs))) || !probeRs) {
            dotSelfTestState_.store(static_cast<uint8_t>(VulkanDp4aPolicy::SelfTestState::Failed), std::memory_order_release);
            Log("vk_dot_kernel \"state\":\"failed\",\"reason\":\"%s_root_sig_create\",\"wave\":%u", tag, waveSize);
            return false;
        }
        D3D12_COMPUTE_PIPELINE_STATE_DESC probeDesc{};
        probeDesc.pRootSignature = probeRs;
        probeDesc.CS = {spv.data(), spv.size() * sizeof(uint32_t)};
        ID3D12PipelineState* probePso = nullptr;
        const HRESULT probeHr = CreateComputePipelineState(&probeDesc, IID_PPV_ARGS(&probePso));
        probeRs->Release();
        if (FAILED(probeHr) || !probePso) {
            dotSelfTestState_.store(static_cast<uint8_t>(VulkanDp4aPolicy::SelfTestState::Failed), std::memory_order_release);
            Log("vk_dot_kernel \"state\":\"failed\",\"reason\":\"%s_pipeline_create\",\"wave\":%u", tag, waveSize);
            return false;
        }
        probePso->Release();
        return true;
    };
    if (!probeCompile(convSpv, convRs, "conv") || !probeCompile(unetSpv, unetRs, "unet"))
        return;

    dotSelfTestState_.store(static_cast<uint8_t>(VulkanDp4aPolicy::SelfTestState::Pending), std::memory_order_release);
    std::lock_guard lock(recordMutex_);
    pendingInit_.push_back([this, waveSize, convSpv, convRs, unetSpv, unetRs](VkCommandBuffer cmd) {
        auto compileRec = [&](const std::vector<uint32_t>& spv, const std::vector<uint8_t>& rs,
                              const char* tag, ID3D12PipelineState*& outPso) -> bool {
            ID3D12RootSignature* rootSigIface = nullptr;
            if (FAILED(CreateRootSignature(0, rs.data(), rs.size(), IID_PPV_ARGS(&rootSigIface))) || !rootSigIface) {
                dotSelfTestState_.store(static_cast<uint8_t>(VulkanDp4aPolicy::SelfTestState::Failed), std::memory_order_release);
                Log("vk_dot_kernel \"state\":\"failed\",\"reason\":\"%s_root_sig_create\",\"wave\":%u", tag, waveSize);
                return false;
            }
            D3D12_COMPUTE_PIPELINE_STATE_DESC psoDesc{};
            psoDesc.pRootSignature = rootSigIface;
            psoDesc.CS = {spv.data(), spv.size() * sizeof(uint32_t)};
            const HRESULT psoHr = CreateComputePipelineState(&psoDesc, IID_PPV_ARGS(&outPso));
            rootSigIface->Release();
            if (FAILED(psoHr) || !outPso) {
                dotSelfTestState_.store(static_cast<uint8_t>(VulkanDp4aPolicy::SelfTestState::Failed), std::memory_order_release);
                Log("vk_dot_kernel \"state\":\"failed\",\"reason\":\"%s_pipeline_create\",\"wave\":%u", tag, waveSize);
                return false;
            }
            return true;
        };

        ID3D12PipelineState* convPsoIface = nullptr;
        ID3D12PipelineState* unetPsoIface = nullptr;
        if (!compileRec(convSpv, convRs, "conv", convPsoIface))
            return;
        if (!compileRec(unetSpv, unetRs, "unet", unetPsoIface)) {
            convPsoIface->Release();
            return;
        }

        struct RecordedSelfTestState
        {
            ID3D12PipelineState* convPsoIface = nullptr;
            ID3D12PipelineState* unetPsoIface = nullptr;
            VulkanDp4aPolicy::In64SmallTest::Buffers convCase;
            VulkanDp4aPolicy::UNetL10SmallTest::Buffers unetCase;
            SelfTestBuf convIn{}, convWt{}, convParam{}, convOut{};
            SelfTestBuf unetIn{}, unetWt{}, unetParam{}, unetOut{};
            uint32_t waveSize = 32u;
        };
        auto st = std::make_shared<RecordedSelfTestState>();
        st->convPsoIface = convPsoIface;
        st->unetPsoIface = unetPsoIface;
        st->waveSize = waveSize;
        st->convCase = VulkanDp4aPolicy::In64SmallTest::BuildDeterministicCase();
        st->unetCase = VulkanDp4aPolicy::UNetL10SmallTest::BuildDeterministicCase();

        if (!CreateHostSelfTestBuffer(*this, st->convCase.input.size() * sizeof(uint32_t), st->convCase.input.data(), st->convIn) ||
            !CreateHostSelfTestBuffer(*this, st->convCase.weights.size() * sizeof(int32_t), st->convCase.weights.data(), st->convWt) ||
            !CreateHostSelfTestBuffer(*this, st->convCase.params.size() * sizeof(int32_t), st->convCase.params.data(), st->convParam) ||
            !CreateHostSelfTestBuffer(*this, st->convCase.expectedOut.size() * sizeof(uint32_t), nullptr, st->convOut) ||
            !CreateHostSelfTestBuffer(*this, st->unetCase.input.size() * sizeof(uint32_t), st->unetCase.input.data(), st->unetIn) ||
            !CreateHostSelfTestBuffer(*this, st->unetCase.weights.size() * sizeof(int32_t), st->unetCase.weights.data(), st->unetWt) ||
            !CreateHostSelfTestBuffer(*this, st->unetCase.params.size() * sizeof(float), st->unetCase.params.data(), st->unetParam) ||
            !CreateHostSelfTestBuffer(*this, st->unetCase.expectedOut.size() * sizeof(uint32_t), nullptr, st->unetOut)) {
            DestroySelfTestBuffer(vk_, device_, st->unetOut);
            DestroySelfTestBuffer(vk_, device_, st->unetParam);
            DestroySelfTestBuffer(vk_, device_, st->unetWt);
            DestroySelfTestBuffer(vk_, device_, st->unetIn);
            DestroySelfTestBuffer(vk_, device_, st->convOut);
            DestroySelfTestBuffer(vk_, device_, st->convParam);
            DestroySelfTestBuffer(vk_, device_, st->convWt);
            DestroySelfTestBuffer(vk_, device_, st->convIn);
            unetPsoIface->Release();
            convPsoIface->Release();
            dotSelfTestState_.store(static_cast<uint8_t>(VulkanDp4aPolicy::SelfTestState::Failed), std::memory_order_release);
            Log("vk_dot_kernel \"state\":\"failed\",\"reason\":\"buffer_alloc\",\"wave\":%u", waveSize);
            return;
        }

        // 1) PortConvDot (In64Small)
        {
            PipelineState* pso = Own<PipelineState>(st->convPsoIface);
            vk_.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pso->pipeline());
            VkDescriptorBufferInfo dbis[4] = {
                {st->convIn.buffer, 0, st->convIn.size},
                {st->convWt.buffer, 0, st->convWt.size},
                {st->convParam.buffer, 0, st->convParam.size},
                {st->convOut.buffer, 0, st->convOut.size},
            };
            VkWriteDescriptorSet writes[4]{};
            for (uint32_t i = 0; i < 4; ++i) {
                writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE,
                             i + 1u, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbis[i], nullptr};
            }
            vk_.vkCmdPushDescriptorSetKHR(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pso->layout(), 0, 4, writes);
            vk_.vkCmdPushConstants(cmd, pso->layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                   sizeof(st->convCase.pushConstants), st->convCase.pushConstants);
            vk_.vkCmdDispatch(cmd,
                              VulkanDp4aPolicy::In64SmallTest::kDispatchX,
                              VulkanDp4aPolicy::In64SmallTest::kDispatchY,
                              VulkanDp4aPolicy::In64SmallTest::kDispatchZ);
        }

        // 2) PortUNetConvDot (L10 Small, including +64 byte root SRV offset on Bias)
        {
            PipelineState* pso = Own<PipelineState>(st->unetPsoIface);
            vk_.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pso->pipeline());
            constexpr VkDeviceSize kBiasOff = VulkanDp4aPolicy::UNetL10SmallTest::kBiasByteOffset;
            VkDescriptorBufferInfo dbis[5] = {
                {st->unetIn.buffer, 0, st->unetIn.size},
                {st->unetWt.buffer, 0, st->unetWt.size},
                {st->unetParam.buffer, 0, kBiasOff},
                {st->unetParam.buffer, kBiasOff, kBiasOff},
                {st->unetOut.buffer, 0, st->unetOut.size},
            };
            VkWriteDescriptorSet writes[5]{};
            for (uint32_t i = 0; i < 5; ++i) {
                writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE,
                             i + 1u, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbis[i], nullptr};
            }
            vk_.vkCmdPushDescriptorSetKHR(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pso->layout(), 0, 5, writes);
            vk_.vkCmdPushConstants(cmd, pso->layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                   sizeof(st->unetCase.pushConstants), st->unetCase.pushConstants);
            vk_.vkCmdDispatch(cmd,
                              VulkanDp4aPolicy::UNetL10SmallTest::kDispatchX,
                              VulkanDp4aPolicy::UNetL10SmallTest::kDispatchY,
                              VulkanDp4aPolicy::UNetL10SmallTest::kDispatchZ);
        }

        VkMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        barrier.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        barrier.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        barrier.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
        barrier.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep.memoryBarrierCount = 1;
        dep.pMemoryBarriers = &barrier;
        vk_.vkCmdPipelineBarrier2(cmd, &dep);

        DeferDestroy([this, st]() {
            if (!abandoned()) {
                const auto convCmp = VulkanDp4aPolicy::In64SmallTest::CompareOutput(
                    static_cast<const uint32_t*>(st->convOut.mapped),
                    st->convCase.expectedOut.size(),
                    st->convCase.expectedOut);
                const auto unetCmp = VulkanDp4aPolicy::UNetL10SmallTest::CompareOutput(
                    static_cast<const uint32_t*>(st->unetOut.mapped),
                    st->unetCase.expectedOut.size(),
                    st->unetCase.expectedOut);
                if (convCmp.ok && unetCmp.ok) {
                    dotSelfTestState_.store(static_cast<uint8_t>(VulkanDp4aPolicy::SelfTestState::Passed), std::memory_order_release);
                    Log("vk_dot_kernel \"state\":\"ok\",\"tests\":\"conv+unet\",\"wave\":%u,\"conv_words\":%u,\"unet_words\":%u",
                        st->waveSize, convCmp.checkedWords, unetCmp.checkedWords);
                } else if (!convCmp.ok) {
                    dotSelfTestState_.store(static_cast<uint8_t>(VulkanDp4aPolicy::SelfTestState::Failed), std::memory_order_release);
                    Log("vk_dot_kernel \"state\":\"failed\",\"reason\":\"conv_mismatch_%u_of_%u_at_%u_exp_0x%08x_got_0x%08x\",\"wave\":%u",
                        convCmp.mismatches, convCmp.checkedWords, convCmp.firstMismatchWord, convCmp.expected, convCmp.actual, st->waveSize);
                } else {
                    dotSelfTestState_.store(static_cast<uint8_t>(VulkanDp4aPolicy::SelfTestState::Failed), std::memory_order_release);
                    Log("vk_dot_kernel \"state\":\"failed\",\"reason\":\"unet_mismatch_%u_of_%u_at_%u_exp_0x%08x_got_0x%08x\",\"wave\":%u",
                        unetCmp.mismatches, unetCmp.checkedWords, unetCmp.firstMismatchWord, unetCmp.expected, unetCmp.actual, st->waveSize);
                }
                DestroySelfTestBuffer(vk_, device_, st->unetOut);
                DestroySelfTestBuffer(vk_, device_, st->unetParam);
                DestroySelfTestBuffer(vk_, device_, st->unetWt);
                DestroySelfTestBuffer(vk_, device_, st->unetIn);
                DestroySelfTestBuffer(vk_, device_, st->convOut);
                DestroySelfTestBuffer(vk_, device_, st->convParam);
                DestroySelfTestBuffer(vk_, device_, st->convWt);
                DestroySelfTestBuffer(vk_, device_, st->convIn);
            }
            if (st->unetPsoIface) {
                st->unetPsoIface->Release();
                st->unetPsoIface = nullptr;
            }
            if (st->convPsoIface) {
                st->convPsoIface->Release();
                st->convPsoIface = nullptr;
            }
        });
    });
}

void Device::InitDotSupportAndSelfTest(VkQueue selfTestQueue)
{
    VulkanDp4aPolicy::VulkanDotSupportInput in{};
    in.hasDevice = true;
    in.dot4x8SignedAccelerated = dot4x8SignedAccel_ || dotKernelTest_ != 0u;
    in.subgroupSizeControl = subgroupSizeControlEnabled_;
    in.computeFullSubgroups = computeFullSubgroupsEnabled_;
    in.requiredSubgroupComputeStage = (subgroupSizeProps_.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0;
    in.minSubgroupSize = subgroupSizeProps_.minSubgroupSize;
    in.maxSubgroupSize = dotKernelTest_ != 0u ? (std::max)(subgroupSizeProps_.maxSubgroupSize, 32u) : subgroupSizeProps_.maxSubgroupSize;
    in.vendorId = properties_.vendorID;
    in.deviceId = properties_.deviceID;
    in.amdArch = VulkanPolicy::ClassifyAmdArch(properties_.vendorID, properties_.deviceID, properties_.deviceName, false);
    in.minStorageBufferOffsetAlignment = properties_.limits.minStorageBufferOffsetAlignment;
    in.payloadReady = programs_.Dp4aPayloadReady() && programs_.DotTables().valid;
    in.selfTestState = VulkanDp4aPolicy::SelfTestState::NotRun;

    std::string primaryStorage, aliasStorage, waveStorage, llpcStorage;
    in.llpcKernels = VulkanDp4aPolicy::UsesLlpcKernels(driverId_, in.minSubgroupSize, in.maxSubgroupSize, ReadAsciiEnv(L"XEFG_DP4A_LLPC", llpcStorage)) && programs_.TakeLlpcDotTables();
    llpcKernels_ = in.llpcKernels;
    in.primaryEnv = ReadAsciiEnv(L"XEFG_DOT_PORT", primaryStorage);
    in.aliasEnv = ReadAsciiEnv(L"DLSSG_TO_XEFG_DOT", aliasStorage);
    in.waveEnv = ReadAsciiEnv(L"DLSSG_TO_XEFG_DOT_WAVE", waveStorage);

    dotBaseDecision_ = VulkanDp4aPolicy::ResolveVulkanDotSupport(in);
    InitDeltaWarpOverride();
    InitOpticalCompose();
    if (dotBaseDecision_.level == xefg_dp4a_perf::DotSupportLevel::None) {
        Log("vk_dot_kernel \"state\":\"skipped\",\"reason\":\"%s\",\"payload\":\"%s\"",
            dotBaseDecision_.reason, programs_.Dp4aPayloadReason().c_str());
        return;
    }

    const uint32_t waveSize = dotBaseDecision_.waveSize;
    const size_t waveIdx = (waveSize == 64u) ? 1u : 0u;
    // Of LLPC's the one for the size above, as it makes 16 output channels in a group like the usual one that the test is laid out for
    const auto& llpcConv = programs_.DotTables().conv[0][3][1];
    const bool llpc = in.llpcKernels && waveSize == 32u && llpcConv.OC == 16u;
    const char* convVariant = llpc ? llpcConv.variant.c_str() : VulkanDp4aPolicy::In64SmallTest::VariantNameForWave(waveSize);
    Log("vk_dot_kernel \"kernels\":\"%s\",\"driver\":%u,\"wave\":%u", in.llpcKernels ? "llpc" : "usual", driverId_, waveSize);
    const std::string& unetVariant = programs_.DotTables()
        .unet[waveIdx][VulkanDp4aPolicy::UNetL10SmallTest::kSizeClass][VulkanDp4aPolicy::UNetL10SmallTest::kLayerIndex].variant;
    std::vector<uint32_t> convSpv, unetSpv;
    std::vector<uint8_t> convRs, unetRs;
    uint32_t convLanes = 0u, unetLanes = 0u;
    if (!programs_.ReadDotVariant(convVariant, convSpv, convRs, convLanes)) {
        dotSelfTestState_.store(static_cast<uint8_t>(VulkanDp4aPolicy::SelfTestState::Failed), std::memory_order_release);
        Log("vk_dot_kernel \"state\":\"failed\",\"reason\":\"missing_variant_%s\"", convVariant);
        return;
    }
    if (unetVariant.empty() || !programs_.ReadDotVariant(unetVariant, unetSpv, unetRs, unetLanes)) {
        dotSelfTestState_.store(static_cast<uint8_t>(VulkanDp4aPolicy::SelfTestState::Failed), std::memory_order_release);
        Log("vk_dot_kernel \"state\":\"failed\",\"reason\":\"missing_variant_%s\"", unetVariant.c_str());
        return;
    }

    if (selfTestQueue != VK_NULL_HANDLE) {
        std::string reason;
        const bool ok = RunDotSelfTestSync(selfTestQueue, waveSize, convSpv, convRs, unetSpv, unetRs, reason);
        dotSelfTestState_.store(
            static_cast<uint8_t>(ok ? VulkanDp4aPolicy::SelfTestState::Passed : VulkanDp4aPolicy::SelfTestState::Failed),
            std::memory_order_release);
        Log("vk_dot_kernel \"state\":\"%s\",\"reason\":\"%s\",\"tests\":\"conv+unet\",\"wave\":%u",
            ok ? "ok" : "failed", reason.c_str(), waveSize);
        return;
    }

    if (!recorded_ && !slots_.empty() && slots_[0]->queue != VK_NULL_HANDLE) {
        std::string reason;
        bool ok = false;
        {
            std::lock_guard qLock(slots_[0]->mutex);
            ok = RunDotSelfTestSync(slots_[0]->queue, waveSize, convSpv, convRs, unetSpv, unetRs, reason);
        }
        dotSelfTestState_.store(
            static_cast<uint8_t>(ok ? VulkanDp4aPolicy::SelfTestState::Passed : VulkanDp4aPolicy::SelfTestState::Failed),
            std::memory_order_release);
        Log("vk_dot_kernel \"state\":\"%s\",\"reason\":\"%s\",\"tests\":\"conv+unet\",\"wave\":%u",
            ok ? "ok" : "failed", reason.c_str(), waveSize);
        return;
    }

    // Recorded mode with no dedicated queue: compile pipelines now and run GPU verification on the first BeginRecording epoch.
    QueueDotSelfTestRecorded(waveSize, convSpv, convRs, unetSpv, unetRs);
}

xefg_dp4a_perf::DotSupportLevel DotSupport(ID3D12Device* device, uint32_t* outWaveSize) noexcept
{
    auto* own = Own<Device>(device);
    if (!own) {
        if (outWaveSize) *outWaveSize = 0u;
        return xefg_dp4a_perf::DotSupportLevel::None;
    }
    return own->DotSupport(outWaveSize);
}

const char* DotSupportReason(ID3D12Device* device) noexcept
{
    auto* own = Own<Device>(device);
    return own ? own->DotSupportReason() : "no_device";
}

VulkanDp4aPolicy::SelfTestState DotSelfTestState(ID3D12Device* device) noexcept
{
    auto* own = Own<Device>(device);
    return own ? own->DotSelfTestState() : VulkanDp4aPolicy::SelfTestState::NotRun;
}

bool HasDotPayload(ID3D12Device* device) noexcept
{
    auto* own = Own<Device>(device);
    return own && own->HasDotPayload();
}

bool IsXvkDevice(ID3D12Device* device) noexcept
{
    if (!device) return false;
    const void* vtable = gDeviceVtable.load(std::memory_order_acquire);
    return vtable && *reinterpret_cast<const void* const*>(device) == vtable;
}

bool IsDeltaWarpActive(ID3D12Device* device) noexcept
{
    auto* own = Own<Device>(device);
    return own && own->IsDeltaWarpActive();
}

void Device::InitOpticalCompose()
{
    std::string envStorage;
    const auto envOpt = ReadAsciiEnv(L"XEFG_OPTICAL_COMPOSE", envStorage);
    int envVal = -1;
    if (envOpt) {
        if (envStorage == "0" || envStorage == "off" || envStorage == "false") envVal = 0;
        else if (envStorage == "1" || envStorage == "on" || envStorage == "true") envVal = 1;
    }

    std::string roundStorage;
    if (ReadAsciiEnv(L"XEFG_OPTICAL_ROUNDED", roundStorage)) {
        opticalForceRounded_ = (roundStorage == "1" || roundStorage == "on" || roundStorage == "true");
    }

    VulkanPolicy::OpticalGateInputs in{};
    in.envOverride = envVal;
    in.iniEnabled = opticalComposeEnabled_;
    in.warpActive = deltaWarpActive_.load(std::memory_order_acquire);
    in.crashLatched = opticalComposeCrashLatched_;
    in.allowUntested = warpAnyAmd_;
    in.extendedFormatsEnabled = storageImageExtendedFormatsEnabled_;
    in.maxPushDescriptors = maxPushDescriptors_;
    in.maxPushConstantsSize = properties_.limits.maxPushConstantsSize;
    in.programsValid = true;
    in.deviceId = properties_.deviceID;

    // The files are only read on a device every other condition lets through
    auto dec = VulkanPolicy::EvaluateOpticalComposeGate(in);
    if (dec.enabled) {
        std::string loadReason;
        in.programsValid = programs_.LoadOpticalFromDisk(loadReason);
        opticalGpuVerified_ = in.programsValid && programs_.opticalPrograms().gpuVerified;
        in.gpuVerified = opticalGpuVerified_;
        if (!in.programsValid) Log("optical_compose: shaders not loaded (%s)", loadReason.c_str());
        dec = VulkanPolicy::EvaluateOpticalComposeGate(in);
    }
    opticalComposeActive_.store(dec.enabled, std::memory_order_release);
    {
        std::lock_guard lock(opticalMutex_);
        opticalReason_ = dec.reason ? dec.reason : "unknown";
    }
    Log("optical_compose {\"state\":\"%s\",\"reason\":\"%s\",\"gpu_verified\":%d}",
        dec.enabled ? "on" : "off",
        dec.reason ? dec.reason : "unknown",
        dec.gpuVerified ? 1 : 0);
}

void Device::DisableOpticalCompose(const char* reason, uint64_t programKey)
{
    const bool wasActive = opticalComposeActive_.exchange(false, std::memory_order_acq_rel);
    {
        std::lock_guard lock(opticalMutex_);
        opticalReason_ = reason ? reason : "disabled";
    }
    if (wasActive) {
        if (programKey) {
            Log("optical_compose {\"state\":\"off\",\"reason\":\"%s\",\"program\":\"%016llx\",\"gpu_verified\":%d}",
                reason ? reason : "disabled",
                static_cast<unsigned long long>(programKey),
                opticalGpuVerified_ ? 1 : 0);
        } else {
            Log("optical_compose {\"state\":\"off\",\"reason\":\"%s\",\"gpu_verified\":%d}",
                reason ? reason : "disabled",
                opticalGpuVerified_ ? 1 : 0);
        }
    }
}

bool Device::CreateOpticalPipeline(const Program& prog, PipelineState::OpticalPipeline& out,
                                   std::initializer_list<uint32_t> constants, bool anyFormat)
{
    out = {};
    if (prog.spirv.empty() || prog.bindings.empty()) return false;
    std::vector<VkDescriptorSetLayoutBinding> bindings;
    bindings.reserve(prog.bindings.size());
    for (const auto& b : prog.bindings)
        bindings.push_back({b.binding, b.type, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});

    VkDescriptorSetLayoutCreateInfo setInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    setInfo.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
    setInfo.bindingCount = uint32_t(bindings.size());
    setInfo.pBindings = bindings.data();
    if (vk_.vkCreateDescriptorSetLayout(device_, &setInfo, nullptr, &out.setLayout) != VK_SUCCESS)
        return false;

    VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, prog.pushConstantBytes};
    VkPipelineLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    layoutInfo.setLayoutCount = 1;
    layoutInfo.pSetLayouts = &out.setLayout;
    layoutInfo.pushConstantRangeCount = prog.pushConstantBytes ? 1 : 0;
    layoutInfo.pPushConstantRanges = &push;
    if (vk_.vkCreatePipelineLayout(device_, &layoutInfo, nullptr, &out.layout) != VK_SUCCESS) {
        vk_.vkDestroyDescriptorSetLayout(device_, out.setLayout, nullptr);
        out = {};
        return false;
    }

    const std::vector<uint32_t> rewritten = anyFormat ? VulkanPolicy::OpticalAnyFormat(prog.spirv) : std::vector<uint32_t>{};
    const std::vector<uint32_t>& code = anyFormat ? rewritten : prog.spirv;
    VkShaderModuleCreateInfo moduleInfo{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    moduleInfo.codeSize = code.size() * sizeof(uint32_t);
    moduleInfo.pCode = code.data();
    VkShaderModule mod = VK_NULL_HANDLE;
    if (vk_.vkCreateShaderModule(device_, &moduleInfo, nullptr, &mod) != VK_SUCCESS) {
        vk_.vkDestroyPipelineLayout(device_, out.layout, nullptr);
        vk_.vkDestroyDescriptorSetLayout(device_, out.setLayout, nullptr);
        out = {};
        return false;
    }

    VkComputePipelineCreateInfo info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    info.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, mod, "main"};
    info.layout = out.layout;
    std::vector<VkSpecializationMapEntry> entries;
    for (uint32_t i = 0; i < constants.size(); ++i) entries.push_back({i, i * 4u, 4u});
    const VkSpecializationInfo specialization{uint32_t(entries.size()), entries.data(), entries.size() * 4u, constants.begin()};
    if (!entries.empty()) info.stage.pSpecializationInfo = &specialization;
    const VkResult res = VulkanPolicy::CreateComputePipeline(vk_.vkCreateComputePipelines, device_, basePipelineCache_, info, &out.pipeline);
    vk_.vkDestroyShaderModule(device_, mod, nullptr);
    if (res != VK_SUCCESS) {
        vk_.vkDestroyPipelineLayout(device_, out.layout, nullptr);
        vk_.vkDestroyDescriptorSetLayout(device_, out.setLayout, nullptr);
        out = {};
        return false;
    }
    out.pushConstantBytes = prog.pushConstantBytes;
    out.program = &prog;
    MarkBasePipelineCacheDirty();
    return true;
}

const PipelineState::OpticalPipeline* Device::InterfaceShownPipeline(bool packed)
{
    std::lock_guard lock(interfaceShownMutex_);
    const uint32_t which = packed ? 1u : 0u;
    if (!interfaceShownTried_[which]) {
        interfaceShownTried_[which] = true;
        const char* why = "ready";
        if (interfaceShownProgram_.spirv.empty() && !ProgramSet::LoadInterfaceShown(interfaceShownProgram_)) why = "no_program";
        else if (maxPushDescriptors_ < interfaceShownProgram_.bindings.size()) why = "push_descriptors";
        else if (!CreateOpticalPipeline(interfaceShownProgram_, interfaceShown_[which], {}, packed)) why = "pipeline_failed";
        Log("interface_shown {\"state\":\"%s\"}", why);
    }
    return interfaceShown_[which].valid() ? &interfaceShown_[which] : nullptr;
}

// The one along the camera's turn, if it's wanted and there's one
static const Program& OfTurns(const Program& program, bool turns) noexcept
{
    return turns && program.turned ? *program.turned : program;
}

// XEFG_SHARP_STRAIGHT=1 has them with every driver, for the tests, and 0 has none, to compare
bool Device::SharperMotionStraight() const noexcept
{
    static const int env = [] {
        wchar_t text[4]{};
        return GetEnvironmentVariableW(L"XEFG_SHARP_STRAIGHT", text, 4u) == 1u && (text[0] == L'0' || text[0] == L'1') ? text[0] - L'0' : -1;
    }();
    return env >= 0 ? env == 1 : driverId_ == VulkanPolicy::kDriverAmdProprietary;
}

// What goes in place of one of XeFG's warps. Every mode has the motion map, the same warp by it and the splat by columns; only the first
// one also goes without the map. Model 16's have a warp of their own, which goes by a map of the optical flow as well, and no columns
void Device::CreateOpticalWarp(PipelineState& pso, const RootSignature& rootSignature, const VulkanPolicy::OpticalMode& mode)
{
    const auto& optSet = programs_.opticalPrograms();
    auto variants = std::make_unique<PipelineState::OpticalVariants>();
    variants->owner = this;
    variants->mode = mode;
    variants->turns = optSet.turnsLoaded && (CurvedFrames::gOn.load(std::memory_order_relaxed) || StillShadows::gOn.load(std::memory_order_relaxed));
    if (mode.Base() && !CreateOpticalPipeline(optSet.shaders[0], variants->motionWarp)) {
        DisableOpticalCompose("pipeline_failed");
        return;
    }
    const bool others = mode.normal || mode.full; // of the map: an 8-bit output changes nothing in it
    const auto map = [&](bool columns, PipelineState::OpticalPipeline& out) {
        if (others) return optSet.modesLoaded && CreateOpticalPipeline(optSet.modeShaders[VulkanPolicy::kModeMotionMap], out,
                                                                       {mode.normal ? 1u : 0u, mode.full ? 1u : 0u, columns ? 1u : 0u});
        return columns ? optSet.columnsLoaded && CreateOpticalPipeline(optSet.columnShaders[2], out) : CreateOpticalPipeline(optSet.shaders[1], out);
    };
    const Program* const warps = mode.model16 ? &optSet.model16Shaders[VulkanPolicy::kM16Warp] : &optSet.shaders[2]; // and the one for HDR after it
    const bool there = (!mode.model16 || optSet.model16Loaded) && (!others || optSet.modesLoaded);
    bool mapOk = there && map(false, variants->motionMap) && CreateOpticalPipeline(OfTurns(warps[0], variants->turns), variants->mapWarp) &&
        CreateOpticalPipeline(OfTurns(warps[1], variants->turns), variants->mapWarpHdr) &&
        (!mode.model16 || CreateOpticalPipeline(optSet.model16Shaders[VulkanPolicy::kM16FlowMap], variants->flowMap));
    // W1c-B §0.2: copy s0 static sampler desc and clamp all 3 axes for map shaders.
    VkSamplerCreateInfo clampInfo = SamplerInfo(
        D3D12_FILTER_MIN_MAG_MIP_LINEAR,
        D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        0.0f, 1u, D3D12_COMPARISON_FUNC_NEVER,
        VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK, 0.0f, 1000.0f);
    for (const auto& st : rootSignature.layout().samplers) {
        if (st.desc.ShaderRegister == 0 && st.desc.RegisterSpace == 0) {
            const VkBorderColor border =
                (st.desc.BorderColor == D3D12_STATIC_BORDER_COLOR_OPAQUE_WHITE) ? VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE :
                (st.desc.BorderColor == D3D12_STATIC_BORDER_COLOR_OPAQUE_BLACK) ? VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK :
                VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
            clampInfo = SamplerInfo(
                st.desc.Filter,
                D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                st.desc.MipLODBias, st.desc.MaxAnisotropy,
                st.desc.ComparisonFunc, border, st.desc.MinLOD, st.desc.MaxLOD);
            break;
        }
    }
    variants->mapClampSampler = Sampler(clampInfo);
    mapOk = mapOk && variants->mapClampSampler;
    if (!mapOk && !mode.Base()) {
        // XeFG's own passes stay for this mode, and the others are as they were
        Log("optical_mode {\"program\":%u,\"state\":\"off\",\"reason\":\"%s\"}", mode.program, there ? "pipeline_failed" : "no_program");
        return;
    }
    if (!mapOk) MarkOpticalMapFailed();
    // Optional ColumnSplat motionMapColumns variant; failure only disables ColumnSplat, never W1c.
    if (!mode.model16 && map(true, variants->motionMapColumns)) SetColumnSplatMapReady();
    if (!mode.Base()) Log("optical_mode {\"program\":%u,\"state\":\"ready\"}", mode.program);
    pso.SetOpticalVariants(std::move(variants));
}

// And in place of XeFG's composition, of which there's one for 10-bit outputs and one for 8-bit ones, for either of its models
void Device::CreateOpticalComposition(PipelineState& pso, const VulkanPolicy::OpticalMode& ofOutput)
{
    const auto& optSet = programs_.opticalPrograms();
    auto variants = std::make_unique<PipelineState::OpticalVariants>();
    VulkanPolicy::OpticalMode mode = ofOutput;
    mode.model16 = opticalModel_.load(std::memory_order_acquire) == 16;
    variants->owner = this;
    variants->mode = mode;
    variants->turns = optSet.turnsLoaded && (CurvedFrames::gOn.load(std::memory_order_relaxed) || StillShadows::gOn.load(std::memory_order_relaxed));
    if (mode.model16) {
        const bool ready = optSet.model16Loaded &&
            CreateOpticalPipeline(OfTurns(optSet.model16Shaders[VulkanPolicy::kM16Compose], variants->turns), variants->composeMap, {}, mode.packed) &&
            CreateOpticalPipeline(OfTurns(optSet.model16Shaders[VulkanPolicy::kM16Quads], variants->turns), variants->composeQuads, {}, mode.packed);
        Log("optical_mode {\"program\":%u,\"model\":16,\"state\":\"%s\"}", mode.program, ready ? "ready" : optSet.model16Loaded ? "pipeline_failed" : "no_program");
        if (!ready) return;
        CreateSharpHudPipelines(*variants);
        pso.SetOpticalVariants(std::move(variants));
        return;
    }
    if (mode.Base() && !CreateOpticalPipeline(optSet.shaders[4], variants->compose)) {
        DisableOpticalCompose("pipeline_failed");
        return;
    }
    // The rounded one gives XeFG's own rounding of the warps it stores, in 10 bits
    const bool mapOk = CreateOpticalPipeline(OfTurns(optSet.shaders[5], variants->turns), variants->composeMap, {}, mode.packed) &&
        CreateOpticalPipeline(OfTurns(optSet.shaders[6], variants->turns), variants->composeQuads, {}, mode.packed) &&
        (mode.packed || CreateOpticalPipeline(optSet.shaders[7], variants->composeMapRounded));
    if (!mapOk && !mode.Base()) {
        Log("optical_mode {\"program\":%u,\"state\":\"off\",\"reason\":\"pipeline_failed\"}", mode.program);
        return;
    }
    if (!mapOk) MarkOpticalMapFailed();
    else CreateSharpHudPipelines(*variants);
    if (!mode.Base()) Log("optical_mode {\"program\":%u,\"state\":\"ready\"}", mode.program);
    pso.SetOpticalVariants(std::move(variants));
}

void Device::CreateSharpHudPipelines(PipelineState::OpticalVariants& variants)
{
    const auto& optSet = programs_.opticalPrograms();
    const bool wantSharp = sharperMotion_.load(std::memory_order_acquire), wantHud = cleanerUiWanted_.load(std::memory_order_acquire);
    if (!wantSharp && !wantHud) return;
    const auto off = [&](const char* reason) {
        Log("sharp_hud {\"state\":\"off\",\"reason\":\"%s\",\"sharper_motion\":%d,\"cleaner_ui\":%d}", reason, wantSharp ? 1 : 0, wantHud ? 1 : 0);
        if (wantSharp) sharpReason_.store(reason, std::memory_order_release);
        if (wantHud) cleanerUiReason_.store(reason, std::memory_order_release);
    };
    if (sharpHudCrashLatched_.load(std::memory_order_acquire)) return off("latched");
    if (!optSet.sharpHudLoaded) return off("no_program");
    size_t most = 0;
    for (const auto& prog : optSet.sharpHudShaders) most = std::max(most, prog.bindings.size());
    if (maxPushDescriptors_ < most) return off("push_descriptors");
    const bool model16 = variants.mode.model16, straight = SharperMotionStraight();
    bool byImage = wantHud;
    const auto create = [&](uint32_t i) {
        const uint32_t own = model16 ? VulkanPolicy::Model16ShaderFor(i) : VulkanPolicy::kModel16Shaders;
        const Program& program = own < VulkanPolicy::kModel16Shaders ? optSet.model16Shaders[own] : optSet.sharpHudShaders[i];
        // Cleaner UI's passes write images of their own, which aren't of 10 bits: for them it's the same shader
        if (straight && program.straight
                ? CreateOpticalPipeline(*program.straight, variants.sharpHud[i], {VulkanPolicy::ReadsColumns(i) ? 1u : 0u, variants.turns ? 1u : 0u}, variants.mode.packed)
                : CreateOpticalPipeline(OfTurns(program, variants.turns), variants.sharpHud[i], {}, variants.mode.packed && i <= VulkanPolicy::kQuadsReadsMade)) return true;
        Log("sharp_hud: the driver refused %s", VulkanPolicy::kSharpHudShaderNames[i]);
        return false;
    };
    // The ones that make a picture without interface first: with them there's no need for some of the others
    bool made = wantHud && create(VulkanPolicy::kHudTilesBare);
    for (uint32_t i = 0; made && i < VulkanPolicy::kSharpHudShaders; ++i)
        if (VulkanPolicy::IsMadeShader(i)) made = create(i);
    for (uint32_t i = 0; i < VulkanPolicy::kSharpHudShaders; ++i) {
        if (!VulkanPolicy::NeedsSharpHudShader(i, wantSharp, wantHud) || (model16 && VulkanPolicy::ReadsColumns(i)) || VulkanPolicy::IsMadeShader(i) ||
            (made && VulkanPolicy::InsteadOfMade(i)) || variants.sharpHud[i].valid()) continue;
        if (!create(i)) {
            if (VulkanPolicy::IsBareShader(i)) {
                byImage = false;
                continue;
            }
            // With one of them missing none is used
            sharpReady_.store(false, std::memory_order_release);
            cleanerUiReady_.store(false, std::memory_order_release);
            return off("pipeline_failed");
        }
    }
    // Sharper motion's for motion vectors of the output's size. Which ones a game gives shows with its first warp, so they are there with
    // the others. Without them only that mode goes without the option
    bool full = wantSharp && !model16 && optSet.modesLoaded;
    for (uint32_t i = 0; full && i < VulkanPolicy::kModeShaders; ++i)
        for (uint32_t columns = 0; full && columns < 2u; ++columns)
            if (VulkanPolicy::NeedsModeShader(i, wantSharp, wantHud) && !(made && i == VulkanPolicy::kModeSharpFullHud))
                full = maxPushDescriptors_ >= optSet.modeShaders[i].bindings.size() &&
                    (straight && optSet.modeShaders[i].straight
                        ? CreateOpticalPipeline(*optSet.modeShaders[i].straight, variants.sharpFull[i][columns], {columns, variants.turns ? 1u : 0u}, variants.mode.packed)
                        : CreateOpticalPipeline(OfTurns(optSet.modeShaders[i], variants.turns), variants.sharpFull[i][columns], {columns}, variants.mode.packed));
    if (wantSharp && !full && !model16) Log("sharp_hud: none for motion vectors of the output's size");
    variants.sharpFullReady = full;
    variants.sharpReady = wantSharp;
    variants.cleanerUiReady = wantHud;
    variants.cleanerUiByImage = byImage;
    variants.cleanerUiMade = made;
    const bool isStraight = wantSharp && straight && (model16 ? optSet.model16Shaders[VulkanPolicy::kM16SharpQuads] : optSet.sharpHudShaders[VulkanPolicy::kSharpQuads]).straight;
    sharpStraight_.store(isStraight, std::memory_order_release);
    sharpReady_.store(wantSharp, std::memory_order_release);
    cleanerUiReady_.store(wantHud, std::memory_order_release);
    cleanerUiByImage_.store(byImage, std::memory_order_release);
    cleanerUiMade_.store(made, std::memory_order_release);
    if (wantSharp) sharpReason_.store("waiting", std::memory_order_release);
    if (wantHud) cleanerUiReason_.store("waiting", std::memory_order_release);
    Log("sharp_hud {\"state\":\"ready\",\"sharper_motion\":%d,\"cleaner_ui\":%d,\"by_hudless\":%d,\"makes_hudless\":%d,\"straight\":%d}", wantSharp ? 1 : 0, wantHud ? 1 : 0,
        byImage ? 1 : 0, made ? 1 : 0, isStraight ? 1 : 0);
}

// The menu isn't to say that it's off for a frame or two without it (as Plugin::CleanUiRuns of xefg-FakeMichau-tuned-by-Valarck, v15, GPL-3.0)
static constexpr uint32_t kCleanerUiHeld = 16u;

void Device::NoteSharpHud(bool sharp, bool cleanerUi, bool remembered, HudTier::CleanerUiBy by, bool quads, const char* sharpReason, const char* cleanerUiReason,
                          bool nothing) noexcept
{
    lastByQuads_.store(quads, std::memory_order_release);
    sharpActive_.store(sharp, std::memory_order_release);
    cleanerUiActive_.store(cleanerUi && remembered, std::memory_order_release);
    if (nothing) { // as it should be: whoever waits for Cleaner UI isn't to take it for one that can't run
        cleanerUiBy_.store(by, std::memory_order_release);
        cleanerUiCommitted_.fetch_add(1, std::memory_order_relaxed);
    }
    cleanerUiMissed_.store((cleanerUi && remembered) || nothing ? 0u : (std::min)(cleanerUiMissed_.load(std::memory_order_relaxed) + 1u, kCleanerUiHeld), std::memory_order_release);
    if (cleanerUi) cleanerUiBy_.store(by, std::memory_order_release);
    if (sharp) sharpCommitted_.fetch_add(1, std::memory_order_relaxed);
    if (cleanerUi) cleanerUiCommitted_.fetch_add(1, std::memory_order_relaxed);
    sharpReason_.store(sharpReason, std::memory_order_release);
    cleanerUiReason_.store(cleanerUiReason, std::memory_order_release);
}

SharpHudStats Device::GetSharpHudStats() const
{
    SharpHudStats st{};
    const bool optical = IsOpticalComposeActive() && IsOpticalMapEnabled();
    const bool wantSharp = sharperMotion_.load(std::memory_order_acquire), wantHud = cleanerUiWanted_.load(std::memory_order_acquire);
    st.sharpReady = optical && sharpReady_.load(std::memory_order_acquire);
    const bool hudReady = optical && cleanerUiReady_.load(std::memory_order_acquire), quads = lastByQuads_.load(std::memory_order_acquire);
    st.cleanerUiReady = hudReady && quads;
    st.cleanerUiByImage = st.cleanerUiReady && cleanerUiByImage_.load(std::memory_order_acquire);
    st.cleanerUiBy = cleanerUiBy_.load(std::memory_order_acquire);
    st.sharpActive = st.sharpReady && wantSharp && sharpActive_.load(std::memory_order_acquire);
    st.sharpStraight = st.sharpActive && sharpStraight_.load(std::memory_order_acquire);
    st.cleanerUiActive = st.cleanerUiReady && wantHud && cleanerUiActive_.load(std::memory_order_acquire);
    st.cleanerUiRuns = st.cleanerUiReady && wantHud && cleanerUiCommitted_.load(std::memory_order_relaxed) != 0u &&
        cleanerUiMissed_.load(std::memory_order_acquire) < kCleanerUiHeld;
    st.sharpFrames = sharpCommitted_.load(std::memory_order_relaxed);
    st.cleanerUiFrames = cleanerUiCommitted_.load(std::memory_order_relaxed);
    // Turned on after XeFG's pipelines were made: there are none for it yet
    const auto why = [&](bool wanted, bool ready, const std::atomic<const char*>& reason) -> const char* {
        if (!wanted) return "off";
        if (!optical) return "optical_off";
        const char* r = reason.load(std::memory_order_acquire);
        return !ready && std::string_view(r) == "off" ? "restart_needed" : r;
    };
    st.sharpReason = sharperMotionWrong_.load(std::memory_order_acquire) ? "amd_driver" : why(wantSharp, st.sharpReady, sharpReason_);
    st.cleanerUiReason = wantHud && hudReady && !quads ? "not_quads" : why(wantHud, st.cleanerUiReady, cleanerUiReason_);
    return st;
}

void Device::SetActiveWindowList(CommandList* list) noexcept
{
    std::lock_guard lock(activeWindowMutex_);
    activeWindowList_ = list;
    activeWindowThread_ = std::this_thread::get_id();
}

void Device::ClearActiveWindowList(CommandList* list) noexcept
{
    std::lock_guard lock(activeWindowMutex_);
    if (!list || activeWindowList_ == list) {
        activeWindowList_ = nullptr;
        activeWindowThread_ = std::thread::id{};
    }
}

void Device::FlushActiveWindowOnCurrentThread(const char* reason)
{
    CommandList* toFlush = nullptr;
    {
        std::lock_guard lock(activeWindowMutex_);
        if (activeWindowList_ && activeWindowThread_ == std::this_thread::get_id())
            toFlush = activeWindowList_;
    }
    if (toFlush)
        toFlush->FlushWindow(reason);
}

void Device::OnImageDestroyed(VkImage image) noexcept
{
    if (!image) return;
    std::lock_guard lock(opticalStaleMutex_);
    opticalStale_.ClearOnDestroy(reinterpret_cast<uint64_t>(image));
}

void Device::MarkOpticalStaleImages(const VkImage images[4])
{
    uint64_t handles[4]{};
    for (int i = 0; i < 4; ++i) handles[i] = reinterpret_cast<uint64_t>(images[i]);
    std::lock_guard lock(opticalStaleMutex_);
    opticalStale_.MarkStale(handles);
}

void Device::ClearOpticalStaleImage(VkImage image) noexcept
{
    if (!image) return;
    std::lock_guard lock(opticalStaleMutex_);
    opticalStale_.ClearOnWrite(reinterpret_cast<uint64_t>(image));
}

bool Device::IsOpticalStaleImage(VkImage image) const noexcept
{
    if (!image) return false;
    std::lock_guard lock(opticalStaleMutex_);
    return opticalStale_.IsStale(reinterpret_cast<uint64_t>(image));
}

void Device::LogOpticalSkipOnce(const char* stage, const char* reason)
{
    if (!stage || !reason) return;
    const std::string key = std::string(stage) + ":" + reason;
    {
        std::lock_guard lock(opticalMutex_);
        if (!opticalSkipLogged_.insert(key).second) return;
    }
    Log("optical_compose_skip {\"stage\":\"%s\",\"reason\":\"%s\"}", stage, reason);
}

void Device::NoteOpticalWarpSeen()
{
    const uint64_t seen = opticalWarpSeen_.fetch_add(1, std::memory_order_relaxed) + 1u;
    const uint64_t committed = opticalCommitted_.load(std::memory_order_relaxed);
    if (seen >= VulkanPolicy::kOpticalNeverMatchedLimit && committed == 0u && IsOpticalComposeActive())
        DisableOpticalCompose("never_matched");
    if ((seen % 600u) == 0u) {
        std::string lastFlush;
        {
            std::lock_guard lock(opticalMutex_);
            lastFlush = opticalLastFlush_;
        }
        const auto cs = GetColumnSplatStats();
        const char* csState = cs.active ? "active" : (IsColumnSplatEnabled() ? "inactive" : "off");
        Log("optical_compose_stats {\"committed\":%llu,\"map\":%llu,\"flushed\":%llu,\"last_flush\":\"%s\","
            "\"column_splat\":{\"state\":\"%s\",\"reason\":\"%s\",\"grid\":\"%ux%u\",\"splats\":%llu,\"stock\":%llu,\"undone\":%llu,\"last_undo\":\"%s\"}}",
            static_cast<unsigned long long>(committed),
            static_cast<unsigned long long>(opticalMapCommitted_.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(opticalFlushed_.load(std::memory_order_relaxed)),
            lastFlush.c_str(),
            csState,
            cs.reason.c_str(),
            cs.gridW, cs.gridH,
            static_cast<unsigned long long>(cs.splats),
            static_cast<unsigned long long>(cs.stock),
            static_cast<unsigned long long>(cs.undone),
            cs.lastUndo.c_str());
    }
}

void Device::NoteOpticalFlush(const char* reason)
{
    opticalFlushed_.fetch_add(1, std::memory_order_relaxed);
    std::lock_guard lock(opticalMutex_);
    opticalLastFlush_ = reason ? reason : "unknown";
}

void Device::NoteOpticalCommit(bool usedMap, const char* composeMode, bool hdr, uint32_t w, uint32_t h, uint32_t steps, uint32_t warpProgram)
{
    opticalCommitted_.fetch_add(1, std::memory_order_relaxed);
    if (usedMap) opticalMapCommitted_.fetch_add(1, std::memory_order_relaxed);
    const char* pathStr = usedMap ? "map" : "motion";
    const char* compStr = composeMode ? composeMode : "pixels";
    bool shouldLog = false;
    {
        std::lock_guard lock(opticalMutex_);
        if ((opticalPath_ != pathStr || opticalComposeMode_ != compStr) && opticalPathLogCount_ < 8u) {
            ++opticalPathLogCount_;
            shouldLog = true;
        }
        opticalPath_ = pathStr;
        opticalComposeMode_ = compStr;
    }
    if (shouldLog) {
        Log("optical_compose_path {\"path\":\"%s\",\"compose\":\"%s\",\"hdr\":%d,\"w\":%u,\"h\":%u,\"steps\":%u,\"warp\":%u}",
            pathStr, compStr, hdr ? 1 : 0, w, h, steps, warpProgram);
    }
}

OpticalComposeStats Device::GetOpticalComposeStats() const
{
    OpticalComposeStats st{};
    st.active = opticalComposeActive_.load(std::memory_order_acquire);
    st.mapActive = st.active && !opticalMapFailed_.load(std::memory_order_acquire);
    st.gpuVerified = opticalGpuVerified_;
    st.committed = opticalCommitted_.load(std::memory_order_relaxed);
    st.mapCommitted = opticalMapCommitted_.load(std::memory_order_relaxed);
    st.flushed = opticalFlushed_.load(std::memory_order_relaxed);
    {
        std::lock_guard lock(opticalMutex_);
        st.reason = opticalReason_;
        st.path = opticalPath_;
        st.compose = opticalComposeMode_;
        st.lastFlush = opticalLastFlush_;
    }
    return st;
}

std::string DeltaWarpReason(ID3D12Device* device)
{
    auto* own = Own<Device>(device);
    return own ? own->DeltaWarpReason() : std::string("no_device");
}

void SetOpticalComposeMeasureSuspended(ID3D12Device* device, bool off) noexcept
{
    if (auto* own = Own<Device>(device))
        own->SetOpticalComposeSuspended(off);
}

void SetDebugLines(ID3D12Device* device, bool on) noexcept
{
    if (auto* own = Own<Device>(device))
        own->SetDebugLines(on);
}

void SetSharperMotionEnabled(ID3D12Device* device, bool on, bool forced) noexcept
{
    if (auto* own = Own<Device>(device))
        own->SetSharperMotionEnabled(on, forced);
}

bool SharperMotionIsRight(ID3D12Device* device, bool forced) noexcept
{
    const auto* own = Own<Device>(device);
    return !own || own->SharperMotionIsRight(forced);
}

void SetCleanerUiWanted(ID3D12Device* device, bool on) noexcept
{
    if (auto* own = Own<Device>(device))
        own->SetCleanerUiWanted(on);
}

void OfferOutput(ID3D12Device* device, VkImageView view, VkFormat format, uint32_t width, uint32_t height) noexcept
{
    if (auto* own = Own<Device>(device))
        own->OfferOutput(view, format, width, height);
}

bool TakeOffered(ID3D12Device* device) noexcept
{
    auto* own = Own<Device>(device);
    return own && own->TakeOffered();
}

void SetCleanerUiPair(ID3D12Device* device, uint32_t pair, ID3D12Resource* older, ID3D12Resource* newer, ID3D12Resource* olderShown,
                      ID3D12Resource* newerShown, bool alone, bool byAlpha) noexcept
{
    if (auto* own = Own<Device>(device))
        own->SetCleanerUiPair(pair, Own<Resource>(older), Own<Resource>(newer), Own<Resource>(olderShown), Own<Resource>(newerShown), alone, byAlpha);
}

void SetSharpHudCrashLatched(ID3D12Device* device, bool latched) noexcept
{
    if (auto* own = Own<Device>(device))
        own->SetSharpHudCrashLatched(latched);
}

void SetOpticalOutput(ID3D12Device* device, uint32_t bits, int32_t depthInverted, int32_t model) noexcept
{
    if (auto* own = Own<Device>(device))
        own->SetOpticalOutput(bits, depthInverted, model);
}

void SetSharperMotionMeasureSuspended(ID3D12Device* device, bool off) noexcept
{
    if (auto* own = Own<Device>(device))
        own->SetSharperMotionSuspended(off);
}

void SetCleanerUiMeasureSuspended(ID3D12Device* device, bool off) noexcept
{
    if (auto* own = Own<Device>(device))
        own->SetCleanerUiSuspended(off);
}

void SetSharpHudForcedOff(ID3D12Device* device, bool off) noexcept
{
    if (auto* own = Own<Device>(device))
        own->SetSharpHudForcedOff(off);
}

SharpHudStats GetSharpHudStats(ID3D12Device* device)
{
    auto* own = Own<Device>(device);
    return own ? own->GetSharpHudStats() : SharpHudStats{};
}

void SetDeltaWarpMeasureSuspended(ID3D12Device* device, bool off) noexcept
{
    if (auto* own = Own<Device>(device))
        own->SetDeltaWarpSuspended(off);
}

void Device::SetRecordingList(CommandList* list) noexcept
{
    std::lock_guard lock(recordingListMutex_);
    recordingList_ = list;
    recordingListThread_ = std::this_thread::get_id();
}

// Only the list that is set may clear itself: destroying an idle list must not hide the one being recorded,
// and a list destroyed on another thread must not leave a dangling pointer.
void Device::ClearRecordingList(CommandList* list) noexcept
{
    std::lock_guard lock(recordingListMutex_);
    if (recordingList_ != list) return;
    recordingList_ = nullptr;
    recordingListThread_ = {};
}

void Device::RecordSkipWaitsStats(bool active, uint32_t asked, uint32_t skipped) noexcept
{
    const bool prev = skipWaitsLastActive_.exchange(active, std::memory_order_acq_rel);
    skipWaitsLastAsked_.store(asked, std::memory_order_relaxed);
    skipWaitsLastSkipped_.store(skipped, std::memory_order_relaxed);
    const uint64_t closes = skipWaitsCloseCount_.fetch_add(1u, std::memory_order_relaxed) + 1u;
    if (prev != active || (closes % 600u) == 0u) {
        Log("skip_waits {\"state\":\"%s\",\"asked\":%u,\"skipped\":%u}",
            active ? "on" : "off", asked, skipped);
    }
}

SkipWaitsStats Device::GetSkipWaitsStats() const noexcept
{
    SkipWaitsStats s{};
    s.active = skipWaitsLastActive_.load(std::memory_order_acquire);
    s.lastAsked = skipWaitsLastAsked_.load(std::memory_order_relaxed);
    s.lastSkipped = skipWaitsLastSkipped_.load(std::memory_order_relaxed);
    return s;
}

bool HasStockWarpFallback(ID3D12Device* device) noexcept
{
    if (auto* own = Own<Device>(device))
        return own->HasStockWarpFallback();
    return false;
}

void SetSkipWaitsEnabled(ID3D12Device* device, bool on) noexcept
{
    if (auto* own = Own<Device>(device))
        own->SetSkipWaitsEnabled(on);
}

void SetSkipWaitsMeasureSuspended(ID3D12Device* device, bool off) noexcept
{
    if (auto* own = Own<Device>(device))
        own->SetSkipWaitsSuspended(off);
}

SkipWaitsStats GetSkipWaitsStats(ID3D12Device* device) noexcept
{
    if (auto* own = Own<Device>(device))
        return own->GetSkipWaitsStats();
    return {};
}

void Device::RecordFastNetworksState(bool active, const char* reason) noexcept
{
    const char* r = reason ? reason : "unknown";
    bool changed = false;
    {
        std::lock_guard lock(fastNetworksMutex_);
        if (fastNetworksLastActive_ != active || fastNetworksLastReason_ != r) {
            fastNetworksLastActive_ = active;
            fastNetworksLastReason_ = r;
            changed = true;
        }
    }
    if (changed)
        Log("fast_networks {\"state\":\"%s\",\"reason\":\"%s\"}", active ? "on" : "off", r);
}

FastNetworksStats Device::GetFastNetworksStats() const noexcept
{
    std::lock_guard lock(fastNetworksMutex_);
    return { fastNetworksLastActive_, fastNetworksLastReason_, !IsRdna2() && DotKernelTest() == 0u };
}

// The faster kernels run only after the usual ones gave the same bytes, so both are there then
bool Device::AreFastNetworksReadyForMeasure() const noexcept
{
    return programs_.FastDotTables().valid && programs_.DotTables().valid && xefg_dp4a_port::GetVulkanFastKernels() != xefg_dp4a_port::VulkanFastKernels::Compared;
}

void SetFastNetworksEnabled(ID3D12Device* device, bool on) noexcept
{
    if (auto* own = Own<Device>(device))
        own->SetFastNetworksEnabled(on);
}

void SetFastNetworksEnvOverride(ID3D12Device* device, bool set, bool val) noexcept
{
    if (auto* own = Own<Device>(device))
        own->SetFastNetworksEnvOverride(set, val);
}

void SetFastNetworksMeasureSuspended(ID3D12Device* device, bool off) noexcept
{
    if (auto* own = Own<Device>(device))
        own->SetFastNetworksSuspended(off);
}

FastNetworksStats GetFastNetworksStats(ID3D12Device* device) noexcept
{
    if (auto* own = Own<Device>(device))
        return own->GetFastNetworksStats();
    return {};
}

bool AreFastNetworksReadyForMeasure(ID3D12Device* device) noexcept
{
    if (auto* own = Own<Device>(device))
        return own->AreFastNetworksReadyForMeasure();
    return false;
}

void Device::OnBufferDestroyed(VkBuffer buffer) noexcept
{
    if (buffer == VK_NULL_HANDLE) return;
    const uint64_t handle = uint64_t(reinterpret_cast<uintptr_t>(buffer));
    std::lock_guard lock(columnSplatMutex_);
    columnKnownGrids_.EraseBuffer(handle);
    deviceColumnarBuffers_.erase(handle);
}

void Device::SetColumnSplatEnabled(bool on) noexcept
{
    const bool prev = columnSplatEnabled_.exchange(on, std::memory_order_acq_rel);
    if (on && !prev) {
        columnSplatUndoneStreak_.store(0u, std::memory_order_release);
        columnSplatUndoneSinceEmit_.store(false, std::memory_order_release);
        bool logEnabled = false;
        {
            std::lock_guard lock(columnSplatMutex_);
            columnSplatLoggedUndoneCap_ = false;
            if (!columnSplatLoggedEnabled_) {
                columnSplatLoggedEnabled_ = true;
                logEnabled = true;
            }
        }
        if (logEnabled)
            Log("column_splat {\"state\":\"enabled\"}");
    }
}

void Device::LearnColumnSplatGrid(const xvk_columns::KnownGrid& g) noexcept
{
    std::lock_guard lock(columnSplatMutex_);
    columnKnownGrids_.Learn(g);
}

uint64_t Device::ExtendColumnSplatClear(xvk_columns::BufferKey key, uint64_t range, uint32_t value, uint64_t resourceSize) noexcept
{
    if (!IsColumnSplatEnabled() || IsColumnSplatSuspended() || IsOpticalComposeSuspended() ||
        IsDeltaWarpSuspended() || IsColumnSplatStaleDisabled() ||
        !IsOpticalComposeActive() || !IsOpticalMapEnabled() ||
        ColumnSplatUndoneStreak() >= xvk_columns::kMaxUndone) {
        return range;
    }
    uint64_t extended = range;
    bool logClear = false;
    {
        std::lock_guard lock(columnSplatMutex_);
        extended = xvk_columns::ExtendClear(columnKnownGrids_, key, range, value, resourceSize);
        if (extended > range && !columnSplatLoggedClear_) {
            columnSplatLoggedClear_ = true;
            logClear = true;
        }
    }
    if (logClear) {
        Log("column_splat_clear {\"orig\":%llu,\"extended\":%llu}",
            static_cast<unsigned long long>(range), static_cast<unsigned long long>(extended));
    }
    return extended;
}

xvk_columns::Decision Device::CheckColumnSplat(const xvk_columns::SplatCheckInput& in) const noexcept
{
    if (IsColumnSplatStaleDisabled())
        return {false, "stale_read"};
    std::lock_guard lock(columnSplatMutex_);
    return xvk_columns::CheckSplat(in, columnKnownGrids_);
}

void Device::NoteColumnSplatEmitted(uint32_t w, uint32_t h) noexcept
{
    // A splat that was read and undone afterwards is still twice the work: only one that wasn't undone at all ends the streak
    if (!columnSplatUndoneSinceEmit_.exchange(false, std::memory_order_acq_rel))
        columnSplatUndoneStreak_.store(0u, std::memory_order_release);
    columnSplatCount_.fetch_add(1u, std::memory_order_relaxed);
    columnSplatGridW_.store(w, std::memory_order_relaxed);
    columnSplatGridH_.store(h, std::memory_order_relaxed);
    std::lock_guard lock(columnSplatMutex_);
    columnSplatLastReason_ = "ok";
}

void Device::NoteColumnSplatStock(const char* reason) noexcept
{
    columnSplatStockCount_.fetch_add(1u, std::memory_order_relaxed);
    const char* r = reason ? reason : "unknown";
    {
        std::lock_guard lock(columnSplatMutex_);
        columnSplatLastReason_ = r;
    }
    if (IsColumnSplatEnabled() && std::string_view(r) != "off" && std::string_view(r) != "ok")
        LogOpticalSkipOnce("splat", r);
}

void Device::NoteColumnSplatUndone(const char* reason) noexcept
{
    const char* r = reason ? reason : "unknown";
    columnSplatUndoneSinceEmit_.store(true, std::memory_order_release);
    columnSplatMapped_.store(false, std::memory_order_release);
    const uint32_t streak = columnSplatUndoneStreak_.fetch_add(1u, std::memory_order_acq_rel) + 1u;
    columnSplatUndoneTotal_.fetch_add(1u, std::memory_order_relaxed);
    bool logCap = false;
    {
        std::lock_guard lock(columnSplatMutex_);
        columnSplatLastUndo_ = r;
        if (streak >= xvk_columns::kMaxUndone && !columnSplatLoggedUndoneCap_) {
            columnSplatLoggedUndoneCap_ = true;
            columnSplatLastReason_ = "undone";
            logCap = true;
        }
    }
    if (logCap)
        Log("column_splat {\"state\":\"disabled\",\"reason\":\"undone\",\"last_undo\":\"%s\"}", r);
}

void Device::MarkDeviceColumnarBuffer(VkBuffer buffer) noexcept
{
    if (buffer == VK_NULL_HANDLE) return;
    const uint64_t handle = uint64_t(reinterpret_cast<uintptr_t>(buffer));
    std::lock_guard lock(columnSplatMutex_);
    deviceColumnarBuffers_.insert(handle);
}

void Device::ClearDeviceColumnarBuffer(VkBuffer buffer) noexcept
{
    if (buffer == VK_NULL_HANDLE) return;
    const uint64_t handle = uint64_t(reinterpret_cast<uintptr_t>(buffer));
    std::lock_guard lock(columnSplatMutex_);
    deviceColumnarBuffers_.erase(handle);
}

bool Device::IsDeviceColumnarBuffer(VkBuffer buffer) const noexcept
{
    if (buffer == VK_NULL_HANDLE) return false;
    const uint64_t handle = uint64_t(reinterpret_cast<uintptr_t>(buffer));
    std::lock_guard lock(columnSplatMutex_);
    return deviceColumnarBuffers_.find(handle) != deviceColumnarBuffers_.end();
}

void Device::DisableColumnSplatStaleRead() noexcept
{
    if (!columnSplatStaleDisabled_.exchange(true, std::memory_order_acq_rel)) {
        {
            std::lock_guard lock(columnSplatMutex_);
            columnSplatLastReason_ = "stale_read";
        }
        Log("column_splat {\"state\":\"disabled\",\"reason\":\"stale_read\"}");
    }
}

ColumnSplatStats Device::GetColumnSplatStats() const
{
    ColumnSplatStats st{};
    st.gridW = columnSplatGridW_.load(std::memory_order_relaxed);
    st.gridH = columnSplatGridH_.load(std::memory_order_relaxed);
    st.splats = columnSplatCount_.load(std::memory_order_relaxed);
    st.stock = columnSplatStockCount_.load(std::memory_order_relaxed);
    st.undone = columnSplatUndoneTotal_.load(std::memory_order_relaxed);
    {
        std::lock_guard lock(columnSplatMutex_);
        st.lastUndo = columnSplatLastUndo_;
        st.reason = columnSplatLastReason_;
    }
    const bool enabled = IsColumnSplatEnabled();
    const bool suspended = IsColumnSplatSuspended() || IsOpticalComposeSuspended() || IsDeltaWarpSuspended();
    const bool stale = IsColumnSplatStaleDisabled();
    const bool optOk = IsOpticalComposeActive() && IsOpticalMapEnabled();
    const bool undoneCap = ColumnSplatUndoneStreak() >= xvk_columns::kMaxUndone;
    st.usable = enabled && !stale && IsOpticalComposeActive() && IsOpticalMapEnabled() && !undoneCap && st.splats > 0u;
    if (!enabled) {
        st.active = false;
        st.reason = "off";
    } else if (stale) {
        st.active = false;
        st.reason = "stale_read";
    } else if (suspended) {
        st.active = false;
        st.reason = "suspended";
    } else if (!optOk) {
        st.active = false;
        st.reason = "no_optical";
    } else if (undoneCap) {
        st.active = false;
        st.reason = "undone";
    } else {
        st.active = (st.splats > 0u && st.reason == "ok");
    }
    return st;
}

void SetSplatPadded(ID3D12Device* device, bool on) noexcept
{
    if (auto* own = Own<Device>(device))
        own->SetSplatPadded(on);
}

bool HasPaddedSplat(ID3D12Device* device) noexcept
{
    const auto* own = Own<Device>(device);
    return own && own->hasPaddedSplat();
}

bool IsSplatPadded(ID3D12Device* device) noexcept
{
    const auto* own = Own<Device>(device);
    return own && own->IsSplatPadded() && own->hasPaddedSplat();
}

void SetColumnSplatEnabled(ID3D12Device* device, bool on) noexcept
{
    if (auto* own = Own<Device>(device))
        own->SetColumnSplatEnabled(on);
}

void SetColumnSplatMeasureSuspended(ID3D12Device* device, bool off) noexcept
{
    if (auto* own = Own<Device>(device))
        own->SetColumnSplatSuspended(off);
}

ColumnSplatStats GetColumnSplatStats(ID3D12Device* device)
{
    if (auto* own = Own<Device>(device))
        return own->GetColumnSplatStats();
    return {};
}
} // namespace xvk
