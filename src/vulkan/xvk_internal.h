#pragma once
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include "xvk.h"
#include "DeferredWindow.h"
#include "BarrierSkipper.h"
#include "ColumnSplatPolicy.h"
#include "VulkanPolicy.h"
#include "../MfgPort/OpticalD3d12Policy.h"
#include <set>
#include "VulkanDp4aPolicy.h"
#include "xvk_tensor.h"
#include "xvk_coopmat.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace xvk {

// ------------------------------------------------------------------ logging
void Log(const char* format, ...);
void Unimplemented(const char* what);          // logged once per name
#define XVK_UNIMPLEMENTED_HR(name) do { ::xvk::Unimplemented(name); return E_NOTIMPL; } while (0)
#define XVK_UNIMPLEMENTED_VOID(name) do { ::xvk::Unimplemented(name); return; } while (0)

// ------------------------------------------------------------------ Vulkan entry points
#define XVK_INSTANCE_FNS(X)                                  \
    X(vkGetDeviceProcAddr)                                   \
    X(vkGetPhysicalDeviceProperties2)                        \
    X(vkGetPhysicalDeviceMemoryProperties)                   \
    X(vkGetPhysicalDeviceFormatProperties)                   \
    X(vkGetPhysicalDeviceImageFormatProperties2)             \
    X(vkGetPhysicalDeviceQueueFamilyProperties)
#define XVK_DEVICE_FNS(X)                                    \
    X(vkGetDeviceQueue)                                      \
    X(vkCreateBuffer) X(vkDestroyBuffer)                     \
    X(vkCreateImage) X(vkDestroyImage)                       \
    X(vkGetDeviceBufferMemoryRequirements)                   \
    X(vkGetDeviceImageMemoryRequirements)                    \
    X(vkGetBufferMemoryRequirements) X(vkGetImageMemoryRequirements) \
    X(vkAllocateMemory) X(vkFreeMemory)                      \
    X(vkBindBufferMemory) X(vkBindImageMemory)               \
    X(vkMapMemory) X(vkUnmapMemory)                          \
    X(vkCreateImageView) X(vkDestroyImageView)               \
    X(vkCreateSampler) X(vkDestroySampler)                   \
    X(vkCreateDescriptorSetLayout) X(vkDestroyDescriptorSetLayout) \
    X(vkCreatePipelineLayout) X(vkDestroyPipelineLayout)     \
    X(vkCreateShaderModule) X(vkDestroyShaderModule)         \
    X(vkCreateComputePipelines) X(vkDestroyPipeline)         \
    X(vkCreateCommandPool) X(vkDestroyCommandPool) X(vkResetCommandPool) \
    X(vkAllocateCommandBuffers) X(vkFreeCommandBuffers)      \
    X(vkBeginCommandBuffer) X(vkEndCommandBuffer)            \
    X(vkCmdBindPipeline) X(vkCmdPushDescriptorSetKHR) X(vkCmdPushConstants) \
    X(vkCmdDispatch) X(vkCmdDispatchIndirect) X(vkCmdPipelineBarrier2) \
    X(vkCmdCopyBuffer) X(vkCmdCopyImage) X(vkCmdCopyBufferToImage) X(vkCmdCopyImageToBuffer) \
    X(vkCmdFillBuffer) X(vkCmdUpdateBuffer) X(vkCmdClearColorImage) X(vkCmdClearDepthStencilImage) \
    X(vkCmdResetQueryPool) X(vkCmdWriteTimestamp2) X(vkCmdCopyQueryPoolResults) \
    X(vkCreateQueryPool) X(vkDestroyQueryPool) X(vkGetQueryPoolResults)               \
    X(vkQueueSubmit2) X(vkQueueWaitIdle) X(vkDeviceWaitIdle) \
    X(vkCreateSemaphore) X(vkDestroySemaphore)               \
    X(vkGetSemaphoreCounterValue) X(vkWaitSemaphores) X(vkSignalSemaphore) \
    X(vkCmdBlitImage) X(vkCreateFence) X(vkDestroyFence) X(vkWaitForFences) X(vkResetFences) X(vkGetFenceStatus)
#define XVK_OPTIONAL_INSTANCE_FNS(X)                         \
    X(vkCreateWin32SurfaceKHR) X(vkDestroySurfaceKHR)        \
    X(vkGetPhysicalDeviceSurfaceSupportKHR)                  \
    X(vkGetPhysicalDeviceSurfaceCapabilitiesKHR)             \
    X(vkGetPhysicalDeviceSurfaceFormatsKHR)                  \
    X(vkGetPhysicalDeviceSurfacePresentModesKHR)
#define XVK_OPTIONAL_DEVICE_FNS(X)                           \
    X(vkCreateCuModuleNVX) X(vkCreateCuFunctionNVX) X(vkDestroyCuModuleNVX) X(vkDestroyCuFunctionNVX) \
    X(vkCmdCuLaunchKernelNVX) X(vkGetImageViewHandleNVX) X(vkGetImageViewHandle64NVX) \
    X(vkGetCalibratedTimestampsKHR)                          \
    X(vkGetCalibratedTimestampsEXT)                          \
    X(vkCreateSwapchainKHR) X(vkDestroySwapchainKHR) X(vkGetSwapchainImagesKHR) \
    X(vkAcquireNextImageKHR) X(vkQueuePresentKHR) X(vkSetHdrMetadataEXT) \
    X(vkCreateEvent) X(vkDestroyEvent) X(vkCmdSetEvent) X(vkGetEventStatus) X(vkResetEvent) \
    X(vkCreatePipelineCache) X(vkDestroyPipelineCache) X(vkGetPipelineCacheData)
// The host's low-latency outputs (NVIDIA Reflex, AMD Anti-Lag 2). With a deviceProcOverride they come from
// it alone: OptiScaler's vkGetDeviceProcAddr hands out its own Reflex and Anti-Lag input wrappers for these names.
#define XVK_LATENCY_DEVICE_FNS(X)                            \
    X(vkSetLatencySleepModeNV) X(vkLatencySleepNV) X(vkSetLatencyMarkerNV) X(vkQueueNotifyOutOfBandNV) \
    X(vkGetLatencyTimingsNV) X(vkAntiLagUpdateAMD)

struct VkFns
{
#define XVK_DECLARE(name) PFN_##name name = nullptr;
    XVK_INSTANCE_FNS(XVK_DECLARE)
    XVK_OPTIONAL_INSTANCE_FNS(XVK_DECLARE)
    XVK_DEVICE_FNS(XVK_DECLARE)
    XVK_OPTIONAL_DEVICE_FNS(XVK_DECLARE)
    XVK_LATENCY_DEVICE_FNS(XVK_DECLARE)
#undef XVK_DECLARE
};

// ------------------------------------------------------------------ COM helpers
template <class... I>
inline bool IsIid(REFIID riid) { return (... || (riid == __uuidof(I))); }

// QueryInterface for one interface chain: for the IIDs of I (tested in order) `self` is AddRef'd and comes back as Out.
template <class Out, class... I, class Self>
inline HRESULT QueryAs(Self* self, REFIID riid, void** out)
{
    if (!out) return E_POINTER;
    if (IsIid<I...>(riid)) {
        self->AddRef();
        *out = static_cast<Out*>(self);
        return S_OK;
    }
    *out = nullptr;
    return E_NOINTERFACE;
}

struct GuidLess
{
    bool operator()(const GUID& a, const GUID& b) const { return memcmp(&a, &b, sizeof(GUID)) < 0; }
};

class PrivateData
{
public:
    HRESULT Get(REFGUID guid, UINT* size, void* data);
    HRESULT Set(REFGUID guid, UINT size, const void* data);
    HRESULT SetInterface(REFGUID guid, const IUnknown* object);
    ~PrivateData();
private:
    std::mutex mutex_;
    std::map<GUID, std::vector<uint8_t>, GuidLess> data_;
    std::map<GUID, IUnknown*, GuidLess> interfaces_;
};

// Reference counting and ID3D12Object for one interface chain. Objects that are D3D12 device
// children keep their device alive.
template <class Base>
class D3D12Object : public Base
{
public:
    ULONG STDMETHODCALLTYPE AddRef() override { return ++refs_; }
    ULONG STDMETHODCALLTYPE Release() override
    {
        const ULONG left = --refs_;
        if (!left) delete this;
        return left;
    }
    HRESULT STDMETHODCALLTYPE GetPrivateData(REFGUID guid, UINT* size, void* data) override { return private_.Get(guid, size, data); }
    HRESULT STDMETHODCALLTYPE SetPrivateData(REFGUID guid, UINT size, const void* data) override { return private_.Set(guid, size, data); }
    HRESULT STDMETHODCALLTYPE SetPrivateDataInterface(REFGUID guid, const IUnknown* object) override { return private_.SetInterface(guid, object); }
    HRESULT STDMETHODCALLTYPE SetName(LPCWSTR) override { return S_OK; }
    virtual ~D3D12Object() = default;
protected:
    std::atomic<ULONG> refs_{1};
    PrivateData private_;
};

class Device;
class AcoChain;

template <class Base>
class DeviceChild : public D3D12Object<Base>
{
public:
    explicit DeviceChild(Device* device);
    ~DeviceChild() override;
    HRESULT STDMETHODCALLTYPE GetDevice(REFIID riid, void** out) override;
protected:
    Device* device_;
};

// ------------------------------------------------------------------ formats
struct FormatInfo
{
    VkFormat format = VK_FORMAT_UNDEFINED;   // concrete format used for images and views
    uint32_t bytes = 0;                      // bytes per texel (block)
    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    bool depth = false;
};
FormatInfo Format(DXGI_FORMAT format, bool depthResource = false);

// ------------------------------------------------------------------ root signatures (RTS0)
struct RootRange
{
    D3D12_DESCRIPTOR_RANGE_TYPE type;
    uint32_t baseRegister;
    uint32_t count;
    uint32_t space;
    uint32_t offset;   // descriptors from the table start (APPEND resolved)
};
struct RootParameter
{
    D3D12_ROOT_PARAMETER_TYPE type;
    std::vector<RootRange> ranges;     // tables
    uint32_t shaderRegister = 0;       // constants / root descriptors
    uint32_t space = 0;
    uint32_t num32 = 0;                // constants
};
struct StaticSampler
{
    D3D12_STATIC_SAMPLER_DESC desc;
};
struct RootLayout
{
    std::vector<RootParameter> parameters;
    std::vector<StaticSampler> samplers;
};
// Parses a serialized root signature: a DXBC/DXIL container with an RTS0 part, or a bare RTS0 blob.
bool ParseRootSignature(const void* data, size_t size, RootLayout& out, std::string& error);

// ------------------------------------------------------------------ program set
struct ProgramBinding
{
    uint32_t binding;
    VkDescriptorType type;
};
struct Program
{
    std::string sha256;
    std::vector<uint32_t> spirv;
    std::vector<ProgramBinding> bindings;
    uint32_t pushConstantBytes = 0;
    bool isDeltaWarp = false;
    std::shared_ptr<const Program> turned; // the same along the camera's turn (VulkanPolicy::kTurnShaderNames)
    std::shared_ptr<const Program> straight; // the same for AMD's Windows driver, the camera's turn included (VulkanPolicy::kStraightShaderNames)
};
// The embedded set (RCDATA): a program's SPIR-V is read and its SHA-256 verified on first use.
class ProgramSet
{
public:
    void SetFuseDots(bool enable) noexcept { fuseDots_ = enable; }
    bool FuseDots() const noexcept { return fuseDots_; }
    void Load(HMODULE module);
    const Program* Find(const std::string& sha256);
    const Program* FindForRoot(const std::string& sha256, const RootLayout& root);
    const Program* FindStockForRoot(const std::string& sha256, const RootLayout& root);
    // What none of the files has a translation of is translated here (DxilSpirv.h), from the DXIL that was handed over. XEFG_VULKAN_TRANSLATE=1: XeFG's all are.
    // Null, and said once, if it can't be
    const Program* Translated(const std::string& sha256, const void* dxil, size_t bytes, const RootLayout& root);
    size_t TranslatedCount() const noexcept { return translations_.load(std::memory_order_relaxed); }
    const Program* FlowUpProgram() const noexcept { return flowUpProgram_.get(); }
    // XeFG's motion vector splat with padded edges (src/MfgPort/XeFGSplatPadded.hlsl), in place of the one by that hash. None if it isn't one
    const Program* PaddedSplat(const std::string& sha256) const;
    bool Dp4aPayloadReady() const noexcept { return dp4aPayloadReady_; }
    const std::string& Dp4aPayloadReason() const noexcept { return dp4aPayloadReason_; }
    const VulkanDp4aPolicy::VulkanDotTables& DotTables() const noexcept { return dotTables_; }
    const VulkanDp4aPolicy::VulkanDotTables& FastDotTables() const noexcept { return fastDotTables_; }
    // The kernels for AMD's own driver in place of the others, the faster ones for RADV included. false: they aren't there
    bool TakeLlpcDotTables();
    bool FindDotKernelLanes(const std::string& spvSha256, uint32_t& outLanes);
    bool ReadDotVariant(const std::string& variantName, std::vector<uint32_t>& outSpv,
                        std::vector<uint8_t>& outRs, uint32_t& outLanes);
    struct DeltaWarpVariantInstallResult
    {
        uint32_t program = 0u;
        uint8_t model = 18u;
        bool packed = false;
        bool installed = false;
        std::string reason;
    };
    bool InstallDeltaWarpFromDisk(std::string& outReason,
                                  bool installPrimary7423 = true,
                                  bool installOtherVariants = false,
                                  std::vector<DeltaWarpVariantInstallResult>* outVariantResults = nullptr);
    bool RemoveOverride(const std::string& dxilSha);
    struct OpticalProgramSet
    {
        bool loaded = false;
        bool gpuVerified = false;
        Program shaders[8]{};
        Program columnShaders[3]{};
        bool columnsLoaded = false;
        Program sharpHudShaders[VulkanPolicy::kSharpHudShaders]{};
        bool sharpHudLoaded = false;
        Program modeShaders[VulkanPolicy::kModeShaders]{};
        bool modesLoaded = false;
        Program model16Shaders[VulkanPolicy::kModel16Shaders]{};
        bool model16Loaded = false;
        bool turnsLoaded = false; // every one of those has its Program::turned
    };
    bool LoadOpticalFromDisk(std::string& outReason);
    const OpticalProgramSet& opticalPrograms() const noexcept { return opticalPrograms_; }
    static bool LoadInterfaceShown(Program& to); // shaders/xefg_interface_shown.comp, which this mod's build has beside the HUD's
    size_t Size() const { return index_.size(); }
private:
    struct DotVariantEntry
    {
        std::string spvFile;
        std::string rsFile;
        uint32_t lanes = 0;
    };
    void LoadDp4aManifest();
    const Program* LoadRow(size_t rowIdx, const std::string& key);
    HMODULE module_ = nullptr;
    bool fuseDots_ = false;
    std::mutex mutex_;
    std::unordered_map<std::string, size_t> index_;              // DXIL SHA-256 -> embedded row
    std::vector<std::pair<std::string, std::string>> dynamicAliases_; // runtime DXIL replacement SHA-256 -> native Intel SHA-256
    std::unordered_map<std::string, std::unique_ptr<Program>> overridePrograms_; // optional SPIR-V overrides keyed by native DXIL SHA-256
    std::vector<std::unique_ptr<Program>> retiredOverrides_; // keeps removed overrides alive until ~ProgramSet
    std::unordered_map<std::string, std::unique_ptr<Program>> loaded_;
    std::unordered_map<std::string, std::unique_ptr<Program>> translated_; // null: it can't be
    std::atomic<size_t> translations_{0};
    bool translateAll_ = false;
    std::unique_ptr<Program> flowUpProgram_;
    std::unordered_map<std::string, std::unique_ptr<Program>> paddedSplats_; // by XeFG's
    bool dp4aPayloadReady_ = false;
    std::string dp4aPayloadReason_ = "not_loaded";
    std::filesystem::path dp4aDir_;
    std::unordered_map<std::string, DotVariantEntry> dotVariants_;
    std::unordered_map<std::string, uint32_t> dotSpvShaToLanes_;
    VulkanDp4aPolicy::VulkanDotTables dotTables_{};
    VulkanDp4aPolicy::VulkanDotTables fastDotTables_{};
    VulkanDp4aPolicy::VulkanDotTables llpcDotTables_{};
    OpticalProgramSet opticalPrograms_{};
};
std::string Sha256(const void* data, size_t size);
// Logs (once per program) and counts a pipeline that failed closed for a missing program.
void NoteMissingProgram(const std::string& sha256, const void* dxil, size_t bytes);

// Binding contract (BINDINGS.md)
constexpr uint32_t kSrvBase = 0, kUavBase = 64, kCbvBase = 128, kSamplerBase = 192;

// ------------------------------------------------------------------ descriptors
enum class DescriptorKind : uint32_t { None, SrvBuffer, SrvImage, UavBuffer, UavImage, Cbv, Sampler, Rtv, Dsv };
class Resource;
struct Descriptor
{
    DescriptorKind kind = DescriptorKind::None;
    Resource* resource = nullptr;     // not owned
    VkDescriptorImageInfo image{};    // view (GENERAL) or sampler
    VkDescriptorBufferInfo buffer{};
    VkImageViewType viewType = VK_IMAGE_VIEW_TYPE_MAX_ENUM;
    VkImageView cudaArrayView = VK_NULL_HANDLE; // 2D twin as a one-layer array, also for programs that have it as one; owned/cached by resource
    uint32_t stride = 0;
    VkFormat viewFormat = VK_FORMAT_UNDEFINED;
    uint32_t baseMip = 0;
    uint32_t baseLayer = 0;
    bool defaultSwizzle = true;
};

// ------------------------------------------------------------------ resource descriptions
bool ImageCreateInfo(const D3D12_RESOURCE_DESC& desc, VkImageCreateInfo& info, FormatInfo& format);
VkBufferCreateInfo BufferCreateInfo(const D3D12_RESOURCE_DESC& desc);
constexpr uint64_t kPlacementAlignment = D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT;
inline uint64_t AlignUp(uint64_t value, uint64_t alignment) { return (value + alignment - 1) / alignment * alignment; }

// ------------------------------------------------------------------ objects
class Heap;

class Resource final : public DeviceChild<ID3D12Resource>
{
public:
    Resource(Device* device, const D3D12_RESOURCE_DESC& desc, const D3D12_HEAP_PROPERTIES& heap, D3D12_HEAP_FLAGS flags);
    ~Resource() override;
    HRESULT Init(Heap* placedHeap, UINT64 placedOffset);
    HRESULT InitExternalImage(VkImage image, VkFormat imageFormat);

    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** out) override;
    HRESULT STDMETHODCALLTYPE Map(UINT subresource, const D3D12_RANGE* readRange, void** data) override;
    void STDMETHODCALLTYPE Unmap(UINT subresource, const D3D12_RANGE* writtenRange) override;
#if defined(_MSC_VER) || !defined(_WIN32)
    D3D12_RESOURCE_DESC STDMETHODCALLTYPE GetDesc() override { return desc_; }
#endif
    D3D12_GPU_VIRTUAL_ADDRESS STDMETHODCALLTYPE GetGPUVirtualAddress() override { return va_; }
    HRESULT STDMETHODCALLTYPE WriteToSubresource(UINT, const D3D12_BOX*, const void*, UINT, UINT) override { XVK_UNIMPLEMENTED_HR("Resource::WriteToSubresource"); }
    HRESULT STDMETHODCALLTYPE ReadFromSubresource(void*, UINT, UINT, UINT, const D3D12_BOX*) override { XVK_UNIMPLEMENTED_HR("Resource::ReadFromSubresource"); }
    HRESULT STDMETHODCALLTYPE GetHeapProperties(D3D12_HEAP_PROPERTIES* properties, D3D12_HEAP_FLAGS* flags) override;

    bool IsBuffer() const { return desc_.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER; }
    VkBuffer buffer() const { return buffer_; }
    VkImage image() const { return image_; }
    VkFormat imageFormat() const { return imageFormat_; }
    const D3D12_RESOURCE_DESC& desc() const { return desc_; }
    // Image view for the given D3D12 view parameters (cached per resource).
    VkImageView View(VkFormat format, VkImageViewType type, VkImageAspectFlags aspect, uint32_t baseMip, uint32_t mips,
                     uint32_t baseLayer, uint32_t layers, VkImageUsageFlags usage);
    uint64_t size() const { return size_; }
    Heap* heap() const noexcept { return heap_; }
    uint64_t heapOffset() const noexcept { return heapOffset_; }
    uint64_t memorySize() const noexcept { return memorySize_; }
    bool isExternalImage() const noexcept { return !ownsImage_; }
    void NoteWrite() noexcept { writeGeneration_.fetch_add(1, std::memory_order_relaxed); }
    void AllowIndirect() noexcept { indirect_ = true; } // before Init: a buffer that dispatches take their groups from
    uint64_t CudaHandle(VkImageView view, bool storage, TensorRoute& route);
    uint64_t TensorShadow(VkCommandBuffer, uint64_t offset, uint64_t range, TensorRoute&, std::string& reason);

private:
    D3D12_RESOURCE_DESC desc_;
    D3D12_HEAP_PROPERTIES heapProperties_;
    D3D12_HEAP_FLAGS heapFlags_;
    Heap* heap_ = nullptr;             // placed: referenced heap
    uint64_t heapOffset_ = 0;
    uint64_t memorySize_ = 0;          // VkMemoryRequirements::size (buffers and images)
    VkDeviceMemory ownMemory_ = VK_NULL_HANDLE;
    uint64_t ownMemoryBytes_ = 0;
    uint8_t ownMemoryBucket_ = 0;
    VkBuffer buffer_ = VK_NULL_HANDLE;
    VkImage image_ = VK_NULL_HANDLE;
    bool ownsImage_ = true;
    VkFormat imageFormat_ = VK_FORMAT_UNDEFINED;
    uint64_t size_ = 0;
    bool indirect_ = false;
    D3D12_GPU_VIRTUAL_ADDRESS va_ = 0;
    uint8_t* mapped_ = nullptr;
    std::mutex viewMutex_;
    std::map<std::array<uint32_t, 8>, VkImageView> views_;
    struct Shadow { VkImage image{}; VkDeviceMemory memory{}; uint64_t memoryBytes{}; uint8_t memoryBucket{}; VkImageView view{}; uint64_t handle{}, generation{}; bool initialized{}; };
    std::map<std::pair<uint64_t, uint64_t>, Shadow> shadows_;
    std::map<std::pair<VkImageView, bool>, uint64_t> cudaHandles_;
    std::atomic<uint64_t> writeGeneration_{1};
};

inline bool Overlaps(const Resource* a, const Resource* b) noexcept
{
    if (!a || !b) return false;
    if (a == b) return true;
    if (a->image() && a->image() == b->image()) return true;
    if (a->buffer() && a->buffer() == b->buffer()) return true;
    return a->heap() && a->heap() == b->heap() &&
           a->heapOffset() < b->heapOffset() + b->memorySize() &&
           b->heapOffset() < a->heapOffset() + a->memorySize();
}

class Heap final : public DeviceChild<ID3D12Heap>
{
public:
    Heap(Device* device, const D3D12_HEAP_DESC& desc);
    ~Heap() override;
    HRESULT Init();
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** out) override;
#if defined(_MSC_VER) || !defined(_WIN32)
    D3D12_HEAP_DESC STDMETHODCALLTYPE GetDesc() override { return desc_; }
#endif
    VkDeviceMemory memory() const { return memory_; }
    uint32_t memoryType() const { return memoryType_; }
    uint8_t* mapped() const { return mapped_; }
private:
    D3D12_HEAP_DESC desc_;
    VkDeviceMemory memory_ = VK_NULL_HANDLE;
    uint64_t memoryBytes_ = 0;
    uint8_t memoryBucket_ = 0;
    uint32_t memoryType_ = 0;
    uint8_t* mapped_ = nullptr;
};

class DescriptorHeap final : public DeviceChild<ID3D12DescriptorHeap>
{
public:
    DescriptorHeap(Device* device, const D3D12_DESCRIPTOR_HEAP_DESC& desc);
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** out) override;
#if defined(_MSC_VER) || !defined(_WIN32)
    D3D12_DESCRIPTOR_HEAP_DESC STDMETHODCALLTYPE GetDesc() override { return desc_; }
    D3D12_CPU_DESCRIPTOR_HANDLE STDMETHODCALLTYPE GetCPUDescriptorHandleForHeapStart() override
    {
        return {reinterpret_cast<SIZE_T>(descriptors_.data())};
    }
    D3D12_GPU_DESCRIPTOR_HANDLE STDMETHODCALLTYPE GetGPUDescriptorHandleForHeapStart() override
    {
        return {(desc_.Flags & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE) ? reinterpret_cast<UINT64>(descriptors_.data()) : 0};
    }
#endif
private:
    D3D12_DESCRIPTOR_HEAP_DESC desc_;
    std::vector<Descriptor> descriptors_;
};

class RootSignature final : public DeviceChild<ID3D12RootSignature>
{
public:
    RootSignature(Device* device, RootLayout layout) : DeviceChild(device), layout_(std::move(layout)) {}
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** out) override;
    const RootLayout& layout() const { return layout_; }
private:
    RootLayout layout_;
};

struct BoundRange
{
    uint32_t parameter;
    uint32_t offset;           // descriptor offset in the table
    uint32_t binding;
    VkDescriptorType type;
    bool arrayed = false;      // the program has it as an array of layers
};

struct BoundRoot
{
    uint32_t parameter;
    uint32_t binding;
    VkDescriptorType type;
    bool isUav;
};

class PipelineState final : public DeviceChild<ID3D12PipelineState>
{
public:
    PipelineState(Device* device) : DeviceChild(device) {}
    ~PipelineState() override;
    HRESULT Init(RootSignature* rootSignature, const Program& program);
    HRESULT InitKernel(RootSignature* rootSignature, const uint32_t* spirv, size_t wordCount,
                       uint32_t requiredSubgroupSize, bool requireFullSubgroups, const std::string& label);
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** out) override;
    HRESULT STDMETHODCALLTYPE GetCachedBlob(ID3DBlob**) override { XVK_UNIMPLEMENTED_HR("PipelineState::GetCachedBlob"); }

    void SetTensorLayer(uint8_t layer) noexcept { tensorLayer_ = layer; }
    uint8_t tensorLayer() const noexcept { return tensorLayer_; }
    VkPipeline pipeline() const { return pipeline_; }
    VkPipelineLayout layout() const { return layout_; }
    const std::vector<BoundRange>& ranges() const { return ranges_; }
    const std::vector<BoundRoot>& rootDescriptors() const { return rootDescriptors_; }
    const std::vector<VkSampler>& staticSamplers() const { return samplers_; }
    const std::vector<uint32_t>& staticBindings() const { return staticBindings_; }
    int constantsParameter() const { return constantsParameter_; }
    uint32_t pushConstantBytes() const { return pushConstantBytes_; }
    uint64_t programKey() const noexcept { return programKey_; }
    void SetFlowKind(FallbackFlowScale::ShaderKind kind) noexcept { flowKind_ = kind; }
    FallbackFlowScale::ShaderKind flowKind() const noexcept { return flowKind_; }
    void SetFlowUpReplacement(std::unique_ptr<PipelineState> rep) noexcept { flowUpReplacement_ = std::move(rep); }
    PipelineState* flowUpReplacement() const noexcept { return flowUpReplacement_.get(); }
    void SetPaddedSplat(std::unique_ptr<PipelineState> padded) noexcept { paddedSplat_ = std::move(padded); }
    const PipelineState* paddedSplat() const noexcept { return paddedSplat_.get(); }
    void SetStockWarpFallback(std::unique_ptr<PipelineState> rep) noexcept { stockWarpFallback_ = std::move(rep); }
    PipelineState* stockWarpFallback() const noexcept { return stockWarpFallback_.get(); }

    enum class OpticalRole : uint8_t { None = 0, Warp7423 = 1, Compose7475 = 2, Splat4004 = 3, Splat4000 = 4 };
    struct OpticalPipeline
    {
        VkPipeline pipeline = VK_NULL_HANDLE;
        VkPipelineLayout layout = VK_NULL_HANDLE;
        VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;
        uint32_t pushConstantBytes = 0;
        const Program* program = nullptr; // whose bindings the set has; the device's optical programs stay where they are
        bool valid() const noexcept { return pipeline != VK_NULL_HANDLE && layout != VK_NULL_HANDLE; }
    };
    struct OpticalVariants
    {
        Device* owner = nullptr;
        VulkanPolicy::OpticalMode mode{}; // of XeFG's outputs, depths, motion vectors and models. All but the first one need the motion map
        // 7423 warp variants
        OpticalPipeline motionWarp{};
        OpticalPipeline motionMap{};
        OpticalPipeline mapWarp{};
        OpticalPipeline mapWarpHdr{};
        OpticalPipeline flowMap{}; // only for model 16's
        VkSampler mapClampSampler = VK_NULL_HANDLE; // cached by device
        // 7475 compose variants
        OpticalPipeline compose{};
        OpticalPipeline composeMap{};
        OpticalPipeline composeQuads{};
        OpticalPipeline composeMapRounded{};
        // ColumnSplat variants
        OpticalPipeline columnSplat{};
        OpticalPipeline motionMapColumns{};
        // Sharper motion's and Cleaner UI's, of 7475: only the ones that the settings asked for
        std::array<OpticalPipeline, VulkanPolicy::kSharpHudShaders> sharpHud{};
        // With motion vectors of the output's size, by VulkanPolicy::ModeShader and by whether ColumnSplat wrote them
        std::array<std::array<OpticalPipeline, 2>, VulkanPolicy::kModeShaders> sharpFull{};
        bool sharpFullReady = false;
        bool sharpReady = false;     // all of Sharper motion's are there
        bool cleanerUiReady = false; // and of Cleaner UI's; with both, the ones that do both too
        bool cleanerUiByImage = false; // and of its ones by the game's pictures without interface
        bool cleanerUiMade = false;    // and by the ones that are made here, in place of the copies of the interface
        bool turns = false;            // they are the ones that go along the camera's turn, but for motionWarp, compose and composeMapRounded
        ~OpticalVariants();
    };
    void SetOpticalRole(OpticalRole role) noexcept { opticalRole_ = role; }
    OpticalRole opticalRole() const noexcept { return opticalRole_; }
    void SetOpticalVariants(std::unique_ptr<OpticalVariants> v) noexcept { opticalVariants_ = std::move(v); }
    OpticalVariants* opticalVariants() const noexcept { return opticalVariants_.get(); }
private:
    uint64_t programKey_ = 0; // first 16 hex digits of the program's SHA-256 (pass timing)
    uint8_t tensorLayer_{};
    FallbackFlowScale::ShaderKind flowKind_{FallbackFlowScale::ShaderKind::None};
    std::unique_ptr<PipelineState> flowUpReplacement_;
    std::unique_ptr<PipelineState> paddedSplat_;
    std::unique_ptr<PipelineState> stockWarpFallback_;
    OpticalRole opticalRole_{OpticalRole::None};
    std::unique_ptr<OpticalVariants> opticalVariants_;
    VkPipeline pipeline_ = VK_NULL_HANDLE;
    VkPipelineLayout layout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout setLayout_ = VK_NULL_HANDLE;
    std::vector<VkSampler> samplers_;       // owned by the device sampler cache
    std::vector<uint32_t>& staticSamplersMutable() { return staticBindings_; }
    std::vector<uint32_t> staticBindings_;
    std::vector<BoundRange> ranges_;
    std::vector<BoundRoot> rootDescriptors_;
    int constantsParameter_ = -1;
    uint32_t pushConstantBytes_ = 0;
    std::string program_;
};

class CommandAllocator final : public DeviceChild<ID3D12CommandAllocator>
{
public:
    CommandAllocator(Device* device, D3D12_COMMAND_LIST_TYPE type);
    ~CommandAllocator() override;
    HRESULT Init();
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** out) override;
    HRESULT STDMETHODCALLTYPE Reset() override;
    VkCommandBuffer Allocate();
private:
    D3D12_COMMAND_LIST_TYPE type_;
    std::mutex mutex_;
    VkCommandPool pool_ = VK_NULL_HANDLE;
    std::vector<VkCommandBuffer> free_;
    std::vector<VkCommandBuffer> used_;
};

class QueryHeap final : public DeviceChild<ID3D12QueryHeap>
{
public:
    QueryHeap(Device* device, const D3D12_QUERY_HEAP_DESC& desc) : DeviceChild(device), desc_(desc) {}
    ~QueryHeap() override;
    HRESULT Init();
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** out) override;
    VkQueryPool pool() const { return pool_; }
private:
    D3D12_QUERY_HEAP_DESC desc_;
    VkQueryPool pool_ = VK_NULL_HANDLE;
};

class Fence final : public DeviceChild<ID3D12Fence>
{
public:
    Fence(Device* device) : DeviceChild(device) {}
    ~Fence() override;
    HRESULT Init(UINT64 initial);
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** out) override;
    UINT64 STDMETHODCALLTYPE GetCompletedValue() override;
    HRESULT STDMETHODCALLTYPE SetEventOnCompletion(UINT64 value, HANDLE event) override;
    HRESULT STDMETHODCALLTYPE Signal(UINT64 value) override;
    VkSemaphore semaphore() const { return semaphore_; }
    // D3D12 fences accept a signal of the value they already hold; Vulkan timelines must increase.
    // Returns false when the signal must be skipped (value not above the highest one requested).
    bool ClaimSignal(UINT64 value)
    {
        UINT64 last = requested_.load();
        while (value > last)
            if (requested_.compare_exchange_weak(last, value)) return true;
        return false;
    }
private:
    VkSemaphore semaphore_ = VK_NULL_HANDLE;
    std::atomic<UINT64> requested_{0};
};

struct QueueSlot
{
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t family = 0;
    std::mutex mutex;          // VkQueue is externally synchronized
    VkSemaphore timeline = VK_NULL_HANDLE;   // every submission on this queue signals ++submitted
    uint64_t submitted = 0;
    uint32_t index = 0;                      // position in the device's slot list
    std::atomic<uint32_t> users{0};          // live D3D12 queues on this VkQueue
};

class CommandList;

class CommandQueue final : public DeviceChild<ID3D12CommandQueue>
{
public:
    CommandQueue(Device* device, const D3D12_COMMAND_QUEUE_DESC& desc, QueueSlot* slot) : DeviceChild(device), desc_(desc), slot_(slot) { ++slot_->users; }
    ~CommandQueue() override { --slot_->users; }
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** out) override;
    void STDMETHODCALLTYPE UpdateTileMappings(ID3D12Resource*, UINT, const D3D12_TILED_RESOURCE_COORDINATE*, const D3D12_TILE_REGION_SIZE*,
        ID3D12Heap*, UINT, const D3D12_TILE_RANGE_FLAGS*, const UINT*, const UINT*, D3D12_TILE_MAPPING_FLAGS) override
    { XVK_UNIMPLEMENTED_VOID("CommandQueue::UpdateTileMappings"); }
    void STDMETHODCALLTYPE CopyTileMappings(ID3D12Resource*, const D3D12_TILED_RESOURCE_COORDINATE*, ID3D12Resource*,
        const D3D12_TILED_RESOURCE_COORDINATE*, const D3D12_TILE_REGION_SIZE*, D3D12_TILE_MAPPING_FLAGS) override
    { XVK_UNIMPLEMENTED_VOID("CommandQueue::CopyTileMappings"); }
    void STDMETHODCALLTYPE ExecuteCommandLists(UINT count, ID3D12CommandList* const* lists) override;
    void STDMETHODCALLTYPE SetMarker(UINT, const void*, UINT) override {}
    void STDMETHODCALLTYPE BeginEvent(UINT, const void*, UINT) override {}
    void STDMETHODCALLTYPE EndEvent() override {}
    HRESULT STDMETHODCALLTYPE Signal(ID3D12Fence* fence, UINT64 value) override;
    HRESULT STDMETHODCALLTYPE Wait(ID3D12Fence* fence, UINT64 value) override;
    HRESULT STDMETHODCALLTYPE GetTimestampFrequency(UINT64* frequency) override;
    HRESULT STDMETHODCALLTYPE GetClockCalibration(UINT64* gpu, UINT64* cpu) override;
#if defined(_MSC_VER) || !defined(_WIN32)
    D3D12_COMMAND_QUEUE_DESC STDMETHODCALLTYPE GetDesc() override { return desc_; }
#endif
    QueueSlot* slot() const { return slot_; }
    // The swap chain's staging copy, ordered after earlier work on this queue.
    HRESULT SubmitStageCopy(VkCommandBuffer command, const VkSemaphoreSubmitInfo* signals, uint32_t count, VkFence fence, uint64_t* progress)
    {
        return Submit({command}, VK_NULL_HANDLE, 0, nullptr, 0, signals, count, fence, progress);
    }
    // Host work on this queue (the Vulkan host's acquire signal): ordered after earlier work and after every
    // D3D12 Wait issued on this queue so far, like any submission.
    HRESULT SubmitHost(VkCommandBuffer command, const VkSemaphoreSubmitInfo* waits, uint32_t waitCount,
                       const VkSemaphoreSubmitInfo* signals, uint32_t signalCount, VkFence fence)
    {
        std::vector<VkCommandBuffer> buffers;
        if (command) buffers.push_back(command);
        return Submit(buffers, VK_NULL_HANDLE, 0, waits, waitCount, signals, signalCount, fence, nullptr);
    }
private:
    // Queue waits apply to the next submission on this queue (D3D12 Wait blocks all later work).
    HRESULT Submit(const std::vector<VkCommandBuffer>& buffers, VkSemaphore signal, uint64_t signalValue,
                   const VkSemaphoreSubmitInfo* extraWaits = nullptr, uint32_t extraWaitCount = 0,
                   const VkSemaphoreSubmitInfo* extraSignals = nullptr, uint32_t extraSignalCount = 0, VkFence fence = VK_NULL_HANDLE,
                   uint64_t* progress = nullptr);
    D3D12_COMMAND_QUEUE_DESC desc_;
    QueueSlot* slot_;
    std::mutex pendingMutex_;
    std::vector<std::pair<VkSemaphore, uint64_t>> pendingWaits_;
};

class CommandList final : public DeviceChild<ID3D12GraphicsCommandList>
{
public:
    CommandList(Device* device, D3D12_COMMAND_LIST_TYPE type) : DeviceChild(device), type_(type) {}
    ~CommandList() override;
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** out) override;
    D3D12_COMMAND_LIST_TYPE STDMETHODCALLTYPE GetType() override { return type_; }
    HRESULT STDMETHODCALLTYPE Close() override;
    HRESULT STDMETHODCALLTYPE Reset(ID3D12CommandAllocator* allocator, ID3D12PipelineState* initial) override;
    void STDMETHODCALLTYPE ClearState(ID3D12PipelineState* pso) override;
    void STDMETHODCALLTYPE DrawInstanced(UINT, UINT, UINT, UINT) override { XVK_UNIMPLEMENTED_VOID("CommandList::DrawInstanced"); }
    void STDMETHODCALLTYPE DrawIndexedInstanced(UINT, UINT, UINT, INT, UINT) override { XVK_UNIMPLEMENTED_VOID("CommandList::DrawIndexedInstanced"); }
    void STDMETHODCALLTYPE Dispatch(UINT x, UINT y, UINT z) override;
    void STDMETHODCALLTYPE CopyBufferRegion(ID3D12Resource* dst, UINT64 dstOffset, ID3D12Resource* src, UINT64 srcOffset, UINT64 bytes) override;
    void STDMETHODCALLTYPE CopyTextureRegion(const D3D12_TEXTURE_COPY_LOCATION* dst, UINT x, UINT y, UINT z,
        const D3D12_TEXTURE_COPY_LOCATION* src, const D3D12_BOX* box) override;
    void STDMETHODCALLTYPE CopyResource(ID3D12Resource* dst, ID3D12Resource* src) override;
    void STDMETHODCALLTYPE CopyTiles(ID3D12Resource*, const D3D12_TILED_RESOURCE_COORDINATE*, const D3D12_TILE_REGION_SIZE*, ID3D12Resource*,
        UINT64, D3D12_TILE_COPY_FLAGS) override { XVK_UNIMPLEMENTED_VOID("CommandList::CopyTiles"); }
    void STDMETHODCALLTYPE ResolveSubresource(ID3D12Resource*, UINT, ID3D12Resource*, UINT, DXGI_FORMAT) override
    { XVK_UNIMPLEMENTED_VOID("CommandList::ResolveSubresource"); }
    void STDMETHODCALLTYPE IASetPrimitiveTopology(D3D12_PRIMITIVE_TOPOLOGY) override { XVK_UNIMPLEMENTED_VOID("CommandList::IASetPrimitiveTopology"); }
    void STDMETHODCALLTYPE RSSetViewports(UINT, const D3D12_VIEWPORT*) override { XVK_UNIMPLEMENTED_VOID("CommandList::RSSetViewports"); }
    void STDMETHODCALLTYPE RSSetScissorRects(UINT, const D3D12_RECT*) override { XVK_UNIMPLEMENTED_VOID("CommandList::RSSetScissorRects"); }
    void STDMETHODCALLTYPE OMSetBlendFactor(const FLOAT[4]) override { XVK_UNIMPLEMENTED_VOID("CommandList::OMSetBlendFactor"); }
    void STDMETHODCALLTYPE OMSetStencilRef(UINT) override { XVK_UNIMPLEMENTED_VOID("CommandList::OMSetStencilRef"); }
    void STDMETHODCALLTYPE SetPipelineState(ID3D12PipelineState* pso) override;
    void STDMETHODCALLTYPE ResourceBarrier(UINT count, const D3D12_RESOURCE_BARRIER* barriers) override;
    void STDMETHODCALLTYPE ExecuteBundle(ID3D12GraphicsCommandList*) override { XVK_UNIMPLEMENTED_VOID("CommandList::ExecuteBundle"); }
    void STDMETHODCALLTYPE SetDescriptorHeaps(UINT, ID3D12DescriptorHeap* const*) override {}
    void STDMETHODCALLTYPE SetComputeRootSignature(ID3D12RootSignature* rootSignature) override;
    void STDMETHODCALLTYPE SetGraphicsRootSignature(ID3D12RootSignature*) override { XVK_UNIMPLEMENTED_VOID("CommandList::SetGraphicsRootSignature"); }
    void STDMETHODCALLTYPE SetComputeRootDescriptorTable(UINT parameter, D3D12_GPU_DESCRIPTOR_HANDLE base) override;
    void STDMETHODCALLTYPE SetGraphicsRootDescriptorTable(UINT, D3D12_GPU_DESCRIPTOR_HANDLE) override
    { XVK_UNIMPLEMENTED_VOID("CommandList::SetGraphicsRootDescriptorTable"); }
    void STDMETHODCALLTYPE SetComputeRoot32BitConstant(UINT parameter, UINT value, UINT offset) override;
    void STDMETHODCALLTYPE SetGraphicsRoot32BitConstant(UINT, UINT, UINT) override { XVK_UNIMPLEMENTED_VOID("CommandList::SetGraphicsRoot32BitConstant"); }
    void STDMETHODCALLTYPE SetComputeRoot32BitConstants(UINT parameter, UINT count, const void* data, UINT offset) override;
    void STDMETHODCALLTYPE SetGraphicsRoot32BitConstants(UINT, UINT, const void*, UINT) override
    { XVK_UNIMPLEMENTED_VOID("CommandList::SetGraphicsRoot32BitConstants"); }
    void STDMETHODCALLTYPE SetComputeRootConstantBufferView(UINT parameter, D3D12_GPU_VIRTUAL_ADDRESS va) override;
    void STDMETHODCALLTYPE SetGraphicsRootConstantBufferView(UINT, D3D12_GPU_VIRTUAL_ADDRESS) override
    { XVK_UNIMPLEMENTED_VOID("CommandList::SetGraphicsRootConstantBufferView"); }
    void STDMETHODCALLTYPE SetComputeRootShaderResourceView(UINT parameter, D3D12_GPU_VIRTUAL_ADDRESS va) override;
    void STDMETHODCALLTYPE SetGraphicsRootShaderResourceView(UINT, D3D12_GPU_VIRTUAL_ADDRESS) override
    { XVK_UNIMPLEMENTED_VOID("CommandList::SetGraphicsRootShaderResourceView"); }
    void STDMETHODCALLTYPE SetComputeRootUnorderedAccessView(UINT parameter, D3D12_GPU_VIRTUAL_ADDRESS va) override;
    void STDMETHODCALLTYPE SetGraphicsRootUnorderedAccessView(UINT, D3D12_GPU_VIRTUAL_ADDRESS) override
    { XVK_UNIMPLEMENTED_VOID("CommandList::SetGraphicsRootUnorderedAccessView"); }
    void STDMETHODCALLTYPE IASetIndexBuffer(const D3D12_INDEX_BUFFER_VIEW*) override { XVK_UNIMPLEMENTED_VOID("CommandList::IASetIndexBuffer"); }
    void STDMETHODCALLTYPE IASetVertexBuffers(UINT, UINT, const D3D12_VERTEX_BUFFER_VIEW*) override { XVK_UNIMPLEMENTED_VOID("CommandList::IASetVertexBuffers"); }
    void STDMETHODCALLTYPE SOSetTargets(UINT, UINT, const D3D12_STREAM_OUTPUT_BUFFER_VIEW*) override { XVK_UNIMPLEMENTED_VOID("CommandList::SOSetTargets"); }
    void STDMETHODCALLTYPE OMSetRenderTargets(UINT, const D3D12_CPU_DESCRIPTOR_HANDLE*, BOOL, const D3D12_CPU_DESCRIPTOR_HANDLE*) override
    { XVK_UNIMPLEMENTED_VOID("CommandList::OMSetRenderTargets"); }
    void STDMETHODCALLTYPE ClearDepthStencilView(D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_CLEAR_FLAGS, FLOAT, UINT8, UINT, const D3D12_RECT*) override
    { XVK_UNIMPLEMENTED_VOID("CommandList::ClearDepthStencilView"); }
    void STDMETHODCALLTYPE ClearRenderTargetView(D3D12_CPU_DESCRIPTOR_HANDLE, const FLOAT[4], UINT, const D3D12_RECT*) override
    { XVK_UNIMPLEMENTED_VOID("CommandList::ClearRenderTargetView"); }
    void STDMETHODCALLTYPE ClearUnorderedAccessViewUint(D3D12_GPU_DESCRIPTOR_HANDLE gpu, D3D12_CPU_DESCRIPTOR_HANDLE cpu, ID3D12Resource* resource,
        const UINT values[4], UINT rects, const D3D12_RECT* rectList) override;
    void STDMETHODCALLTYPE ClearUnorderedAccessViewFloat(D3D12_GPU_DESCRIPTOR_HANDLE gpu, D3D12_CPU_DESCRIPTOR_HANDLE cpu, ID3D12Resource* resource,
        const FLOAT values[4], UINT rects, const D3D12_RECT* rectList) override;
    void STDMETHODCALLTYPE DiscardResource(ID3D12Resource*, const D3D12_DISCARD_REGION*) override {}
    void STDMETHODCALLTYPE BeginQuery(ID3D12QueryHeap*, D3D12_QUERY_TYPE, UINT) override { XVK_UNIMPLEMENTED_VOID("CommandList::BeginQuery"); }
    void STDMETHODCALLTYPE EndQuery(ID3D12QueryHeap* heap, D3D12_QUERY_TYPE type, UINT index) override;
    void STDMETHODCALLTYPE ResolveQueryData(ID3D12QueryHeap* heap, D3D12_QUERY_TYPE type, UINT start, UINT count, ID3D12Resource* dst,
        UINT64 offset) override;
    void STDMETHODCALLTYPE SetPredication(ID3D12Resource*, UINT64, D3D12_PREDICATION_OP) override { XVK_UNIMPLEMENTED_VOID("CommandList::SetPredication"); }
    void STDMETHODCALLTYPE SetMarker(UINT, const void*, UINT) override {}
    void STDMETHODCALLTYPE BeginEvent(UINT, const void*, UINT) override {}
    void STDMETHODCALLTYPE EndEvent() override {}
    void STDMETHODCALLTYPE ExecuteIndirect(ID3D12CommandSignature*, UINT, ID3D12Resource*, UINT64, ID3D12Resource*, UINT64) override
    { XVK_UNIMPLEMENTED_VOID("CommandList::ExecuteIndirect"); }

    HRESULT Begin(CommandAllocator* allocator);
    VkCommandBuffer buffer() const { return buffer_; }
    bool closed() const { return !recording_; }
    bool failed() const { return failed_; }
    void SetFlowShare(FlowShareRecording* recording) noexcept { flowShare_ = recording; }
    void SetDotPortActive(bool active) noexcept { dotPortActive_ = active; }
    void PublishCopiesToHost();
    void SetInDotPortCallback(bool inCb) noexcept { inDotPortCallback_ = inCb; }
    bool inDotPortCallback() const noexcept { return inDotPortCallback_; }
    Device* ownerDevice() const noexcept { return device_; }
    void DispatchFromDotPort(UINT x, UINT y, UINT z);
    void FlushWindow(const char* reason);
    void SettleSkipper(bool lockRecording = false);
    void MarkSkipperUnknown();

private:
    struct SkippedDispatch
    {
        PipelineState* pso = nullptr;
        std::array<const Descriptor*, 64> tables{};
        std::array<D3D12_GPU_VIRTUAL_ADDRESS, 64> rootVa_{};
        std::array<std::array<uint32_t, 64>, 16> constants{};
        std::array<uint32_t, 16> constantMasks{};
        UINT x = 0, y = 0, z = 0;
    };
    struct BindingValue
    {
        uint32_t binding = 0;
        VkDescriptorType type = VK_DESCRIPTOR_TYPE_SAMPLER;
        bool isImage = false;
        bool isUav = false;
        VkDescriptorImageInfo image{};
        VkDescriptorBufferInfo buffer{};
        VkFormat viewFormat = VK_FORMAT_UNDEFINED;
        VkImageViewType viewType = VK_IMAGE_VIEW_TYPE_MAX_ENUM;
        uint32_t baseMip = 0;
        uint32_t baseLayer = 0;
        bool defaultSwizzle = true;
    };
    struct ResolvedDispatch
    {
        VkPipeline pipeline = VK_NULL_HANDLE;
        VkPipelineLayout layout = VK_NULL_HANDLE;
        uint32_t bindingCount = 0;
        std::array<BindingValue, 64> bindings{};
        std::array<Resource*, 64> resources{};
        uint32_t pushBytes = 0;
        int constantsParameter = -1;
        std::array<uint32_t, 64> push{};
        uint32_t x = 0, y = 0, z = 0;
        VkBuffer indirect = VK_NULL_HANDLE; // where the groups come from instead of x, y and z
        VkDeviceSize indirectOffset = 0;
        uint64_t programKey = 0;
        uint8_t stampKind = 0;
        xvk_columns::SplatLayout splatLayout = xvk_columns::SplatLayout::Stock;
        uint32_t launch = 0; // a layer that CUDA or cooperative matrices run: its place in launches_, from 1 on
    };
    struct DeferredBarrier
    {
        VkMemoryBarrier2 memory{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        bool lockRecording = false;
    };

    void DispatchRaw(UINT x, UINT y, UINT z);
    bool ResolveDispatch(UINT x, UINT y, UINT z, ResolvedDispatch& out);
    void EmitDispatch(const ResolvedDispatch& rd, bool forceState = false);
    // A layer of the U-Net that ACO's kernels could run, or that is watched or compared for them (AcoVulkan.h). Afterwards is the ordinary one's
    template <class Ordinary> bool WithAco(const SkippedDispatch& layer, Ordinary&& ordinary);
    bool withAco_ = false;
    bool Launch(PipelineState& pso, const std::array<const Descriptor*, 64>& tables, const std::array<std::array<uint32_t, 64>, 16>& constants,
                const std::array<uint32_t, 16>& constantMasks, UINT x, UINT y, UINT z);
    void EmitBarrier(const VkMemoryBarrier2& memory, bool lockRecording = false, bool settle = false);
    void EmitOrDeferBarrier(const VkMemoryBarrier2& memory, bool lockRecording = false);
    void Fail(const char* what);
    void Barrier();
    void ClearUav(Resource* resource, D3D12_CPU_DESCRIPTOR_HANDLE cpu, const VkClearColorValue& value, uint32_t fillValue);
    D3D12_COMMAND_LIST_TYPE type_;
    VkCommandBuffer buffer_ = VK_NULL_HANDLE;
    bool recording_ = false;
    bool failed_ = false;
    PipelineState* pso_ = nullptr;
    RootSignature* rootSignature_ = nullptr;
    VkPipeline boundPipeline_ = VK_NULL_HANDLE;
    std::array<const Descriptor*, 64> tables_{};
    std::array<D3D12_GPU_VIRTUAL_ADDRESS, 64> rootVa_{};
    std::array<std::array<uint32_t, 64>, 16> constants_{};
    std::array<uint32_t, 16> constantMasks_{};
    uint16_t constantsDirty_ = 0xFFFFu;
    FlowShareRecording* flowShare_ = nullptr;
    std::vector<SkippedDispatch> skippedDispatches_;
    std::vector<SkippedDispatch> launches_; // the window's, as they were asked for
    bool dotPortActive_ = false;
    bool inDotPortCallback_ = false;
    void DiscardWindow(const char* reason);
    void ReleaseWindowRefs() noexcept;
    bool TryOpenOpticalWindow(const ResolvedDispatch& rd);
    bool CheckWindowDispatchConflict(const ResolvedDispatch& rd);
    bool TryCommitOpticalComposition(const ResolvedDispatch& rd);
    void CheckAndUpdateStaleOnDispatch(const ResolvedDispatch& rd);
    bool EnsureOpticalMapImages(uint32_t mW, uint32_t mH, Resource*& outMap0, Resource*& outMap1);
    void ReleaseOpticalMapImages() noexcept;
    Resource* EdgeSteps();
    bool EnsureFlowMap(uint64_t bytes);
    Resource* MakeStorageImage(uint32_t w, uint32_t h, DXGI_FORMAT format);
    Resource* MakeStorageBuffer(uint64_t bytes, bool indirect = false);
    Resource* MakeReadbackBuffer(uint64_t bytes);
    bool EnsureHudImages(uint32_t w, uint32_t h, uint32_t pair, bool canMake);
    void ReleaseHudImages() noexcept;
    static bool FillFrom(ResolvedDispatch& dst, const PipelineState::OpticalPipeline& pipe, const ResolvedDispatch& pool);
    bool PrepareCleanerUi(ResolvedDispatch& pool, const PipelineState::OpticalVariants& variants, const PipelineState::OpticalPipeline& plain,
                          const PipelineState::OpticalPipeline& masked, const ResolvedDispatch& composition, bool firstOfPair, bool firstByImage);
    void ResetHudLists();
    void CopyHudCounts();
    bool TryColumnSplat(const ResolvedDispatch& rd);
    void UndoColumns(const char* reason);
    bool DropConsumedColumns() noexcept;
    void ReleaseSavedColumnSplat() noexcept;
    void CheckColumnSplatConflictOnDispatch(const ResolvedDispatch& rd);
    void CheckColumnSplatConflictOnResource(Resource* res, const char* reason);
    void CheckColumnSplatConflictOnPsoTables(const char* reason);
    xvk_columns::ListTracker colTracker_{};
    struct SavedColumnSplat
    {
        bool valid = false;
        PipelineState* pso = nullptr;
        ResolvedDispatch origRd{};
        Resource* splatRes = nullptr;
        Resource* motionRes = nullptr;
        Resource* depthRes = nullptr;
        uint32_t w = 0, h = 0;
    } savedColSplat_{};

    // The motion map's two images. The list owns them, not the Device: a Resource holds a reference to its Device, so a
    // Device that owned one would never be destroyed.
    Resource* opticalMap0_ = nullptr;
    Resource* opticalMap1_ = nullptr;
    uint32_t opticalMapW_ = 0;
    uint32_t opticalMapH_ = 0;
    Resource* flowMap_ = nullptr; // and model 16's flow, a buffer
    Resource* edgeSteps_ = nullptr; // in the threshold texture's place (SharperEdge.h)

    using OpticalWindow = DeferredWindow<ResolvedDispatch, DeferredBarrier>;

    // Cleaner UI's images, which last from one pair of real frames to the next, so they are the list's like the map's. Of two of a kind, one
    // is this pair's and the other what the pair before left. Those of the first group are only made when a pair needs them
    struct HudState
    {
        Resource* masks[2]{};  // a texel for every 2 x 2 pixels
        Resource* wides[2]{};  // 4 x 4
        Resource* ways[2]{};   // 16 x 16
        Resource* layers[2]{}; // a texel for each pixel
        Resource* scenes = nullptr;
        Resource* tiles = nullptr;
        Resource* lists = nullptr; // VulkanPolicy::DeltaHudList
        uint32_t w = 0, h = 0;
        uint32_t current = 0;
        uint32_t pair = 0;     // the last one with a mask, 0 for none
        bool remembered = false; // it went on from what one before had left
        bool failed = false;

        // Where the game gives a picture without its interface
        Resource* bareTiles[2]{}; // 16 x 16
        Resource* smalls[2]{};    // 4 x 4
        Resource* sways[2]{};     // 16 x 16. The first one is the pair's, the other in between
        Resource* counts = nullptr; // what the GPU counts, for the CPU
        const volatile uint32_t* counted = nullptr;
        OpticalD3d12Policy::HudBareWatch watch;
        uint32_t bareCurrent = 0, barePair = 0; // as current and pair
        uint32_t watched = 0;  // the last pair that the watch was told of
        bool byImage = false;  // this pair goes by it
        bool byAlpha = false;  // which is made of the shown one's alpha
        bool watchedByAlpha = false; // and whether the watch was told of one like that
        HudTier::CleanerUiBy by = HudTier::CleanerUiBy::Itself; // and what was seen of it
        bool look = false;     // or only counts whether it could

        // Where it gives none: the two frames without it as they are made here, what is found with them, and its lists
        Resource* mades[2]{};      // a texel for each pixel
        Resource* madeTiles[2]{};  // 16 x 16
        Resource* madeSmalls[2]{}; // 4 x 4
        Resource* madeLists = nullptr;
        uint32_t madePair = 0;     // the last pair with them
        bool made = false;         // this pair goes by them
        bool nothing = false;      // the game's picture is the only way and isn't of use now, so nothing is cleaned
        std::unique_ptr<OpticalWindow::HudPasses> passes; // some 100 KB, only with Cleaner UI
    } hud_;

    OpticalWindow window_;
    xvk_waits::BarrierSkipper skipper_;
    VkMemoryBarrier2 pendingBarrier_{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    bool hasPendingBarrier_ = false;
    struct OpticalWindowState
    {
        PipelineState* warpPso = nullptr; // AddRef'd while open
        bool hasMap = false;
        Resource* flow = nullptr;         // AddRef'd
        Resource* frameA = nullptr;       // AddRef'd
        Resource* frameB = nullptr;       // AddRef'd
        Resource* motion = nullptr;       // AddRef'd (optional)
        Resource* noise = nullptr;        // AddRef'd (optional)
        Resource* splat = nullptr;        // AddRef'd (optional), and whether nothing wrote it since the warp
        bool splatIntact = false;
        Resource* u[4]{};                 // AddRef'd u1..u4
        Resource* map0 = nullptr;         // AddRef'd
        Resource* map1 = nullptr;         // AddRef'd
        VulkanPolicy::OpticalResourceDesc flowDesc{};
        VulkanPolicy::OpticalResourceDesc frameADesc{};
        VulkanPolicy::OpticalResourceDesc frameBDesc{};
        VulkanPolicy::OpticalResourceDesc motionDesc{};
        VulkanPolicy::OpticalResourceDesc noiseDesc{};
        VulkanPolicy::OpticalResourceDesc uDesc[4]{};
        VulkanPolicy::OpticalResourceDesc map0Desc{};
        VulkanPolicy::OpticalResourceDesc map1Desc{};
        VkDescriptorImageInfo map0Srv{};
        VkDescriptorImageInfo map1Srv{};
        VkDescriptorImageInfo map0Uav{};
        VkDescriptorImageInfo map1Uav{};
        VkDescriptorImageInfo stepsSrv{}; // no view: XeFG's thresholds
        uint32_t warpW = 0, warpH = 0;
        VulkanPolicy::OpticalMode mode{};
        std::vector<VkImage> writtenImages;
    } optWin_;
};

// ------------------------------------------------------------------ device
class Device final : public D3D12Object<ID3D12Device1>
{
public:
    Device() = default;
    TensorRoute& tensor() noexcept { return tensor_; }
    CoopMatrixRoute& coopmat() noexcept { return coopmat_; }
    // ACO's kernels for the U-Net (AcoVulkan.h). Null: not in this game. It goes before the device does, for it has things of the device's
    AcoChain* aco() const noexcept { return aco_.get(); }
    void SetAco(std::unique_ptr<AcoChain> chain) noexcept;
    PassTimestamps* passTimestamps() const noexcept { return passTimestamps_; }
    void SetPassTimestamps(PassTimestamps* timestamps) noexcept { passTimestamps_ = timestamps; }
    bool flowUpReady() const noexcept { return flowUpReady_.load(std::memory_order_acquire); }
    bool hasFlowUpProgram() const noexcept { return programs_.FlowUpProgram() != nullptr; }
    bool flowUpFailed() const noexcept { return flowUpFailed_.load(std::memory_order_acquire); }
    // Asked for with each generation: where the motion vectors are smaller than the output
    void SetSplatPadded(bool on) noexcept { splatPadded_.store(on, std::memory_order_release); }
    bool IsSplatPadded() const noexcept { return splatPadded_.load(std::memory_order_acquire); }
    bool hasPaddedSplat() const noexcept { return hasPaddedSplat_.load(std::memory_order_acquire); }
    bool subgroupSizeControlEnabled() const noexcept { return subgroupSizeControlEnabled_; }
    bool computeFullSubgroupsEnabled() const noexcept { return computeFullSubgroupsEnabled_; }
    bool shaderInt16Enabled() const noexcept { return shaderInt16Enabled_; }
    const VkPhysicalDeviceSubgroupSizeControlProperties& subgroupSizeProps() const noexcept { return subgroupSizeProps_; }
    xefg_dp4a_perf::DotSupportLevel DotSupport(uint32_t* outWaveSize = nullptr) const noexcept;
    const char* DotSupportReason() const noexcept;
    bool IsDeltaWarpActive() const noexcept { return deltaWarpActive_.load(std::memory_order_acquire); }
    std::string DeltaWarpReason() const;
    bool IsOpticalComposeActive() const noexcept { return opticalComposeActive_.load(std::memory_order_acquire); }
    void SetOpticalComposeSuspended(bool off) noexcept { opticalComposeSuspended_.store(off, std::memory_order_release); }
    bool IsOpticalComposeSuspended() const noexcept { return opticalComposeSuspended_.load(std::memory_order_acquire) || debugLines_.load(std::memory_order_acquire); }
    void SetDebugLines(bool on) noexcept { debugLines_.store(on, std::memory_order_release); }
    void SetDeltaWarpSuspended(bool off) noexcept { deltaWarpSuspended_.store(off, std::memory_order_release); }
    bool IsDeltaWarpSuspended() const noexcept { return deltaWarpSuspended_.load(std::memory_order_acquire); }
    bool HasStockWarpFallback() const noexcept { return hasStockWarpFallback_.load(std::memory_order_acquire); }
    bool opticalForceRounded() const noexcept { return opticalForceRounded_; }
    bool IsOpticalMapEnabled() const noexcept { return !opticalMapFailed_.load(std::memory_order_acquire); }
    void MarkOpticalMapFailed() noexcept { opticalMapFailed_.store(true, std::memory_order_release); }
    void DisableOpticalCompose(const char* reason, uint64_t programKey = 0);
    // constants: the shader's specialization constants, from 0 on. anyFormat: for outputs that aren't of 10 bits
    // The colors over what Cleaner UI takes for interface (InterfaceShown.h), made when they are asked for first. packed: the output isn't of 10 bits.
    // null: there's no shader for it, or the driver refused it
    const PipelineState::OpticalPipeline* InterfaceShownPipeline(bool packed);
    bool CreateOpticalPipeline(const Program& prog, PipelineState::OpticalPipeline& out,
                               std::initializer_list<uint32_t> constants = {}, bool anyFormat = false);
    void CreateOpticalWarp(PipelineState& pso, const RootSignature& rootSignature, const VulkanPolicy::OpticalMode& mode);
    void CreateOpticalComposition(PipelineState& pso, const VulkanPolicy::OpticalMode& mode);
    void SetOpticalOutput(uint32_t bits, int32_t depthInverted, int32_t model) noexcept
    {
        opticalOutputBits_.store(bits, std::memory_order_release);
        opticalDepthInverted_.store(depthInverted, std::memory_order_release);
        opticalModel_.store(model, std::memory_order_release);
    }
    void SetActiveWindowList(CommandList* list) noexcept;
    void SetRecordingList(CommandList* list) noexcept;
    void ClearRecordingList(CommandList* list) noexcept;
    void SetSkipWaitsEnabled(bool on) noexcept { skipWaitsEnabled_.store(on, std::memory_order_release); }
    bool IsSkipWaitsEnabled() const noexcept { return skipWaitsEnabled_.load(std::memory_order_acquire); }
    void SetSkipWaitsSuspended(bool off) noexcept { skipWaitsSuspended_.store(off, std::memory_order_release); }
    bool IsSkipWaitsSuspended() const noexcept { return skipWaitsSuspended_.load(std::memory_order_acquire); }
    void RecordSkipWaitsStats(bool active, uint32_t asked, uint32_t skipped) noexcept;
    SkipWaitsStats GetSkipWaitsStats() const noexcept;
    void SetFastNetworksEnabled(bool on) noexcept { fastNetworksEnabled_.store(on, std::memory_order_release); }
    bool IsFastNetworksEnabled() const noexcept { return fastNetworksEnabled_.load(std::memory_order_acquire); }
    void SetFastNetworksEnvOverride(bool set, bool val) noexcept {
        fastNetworksEnvSet_.store(set, std::memory_order_release);
        fastNetworksEnvVal_.store(val, std::memory_order_release);
    }
    bool IsFastNetworksEnvSet() const noexcept { return fastNetworksEnvSet_.load(std::memory_order_acquire); }
    bool IsFastNetworksEnvVal() const noexcept { return fastNetworksEnvVal_.load(std::memory_order_acquire); }
    void SetFastNetworksSuspended(bool off) noexcept { fastNetworksSuspended_.store(off, std::memory_order_release); }
    bool IsFastNetworksSuspended() const noexcept { return fastNetworksSuspended_.load(std::memory_order_acquire); }
    void DisableFastNetworksPipelineFailed() noexcept { fastNetworksPipelineFailed_.store(true, std::memory_order_release); }
    bool IsFastNetworksPipelineFailed() const noexcept { return fastNetworksPipelineFailed_.load(std::memory_order_acquire); }
    void RecordFastNetworksState(bool active, const char* reason) noexcept;
    FastNetworksStats GetFastNetworksStats() const noexcept;
    bool AreFastNetworksReadyForMeasure() const noexcept;
    void ClearActiveWindowList(CommandList* list) noexcept;
    void FlushActiveWindowOnCurrentThread(const char* reason);
    void OnImageDestroyed(VkImage image) noexcept;
    void OnBufferDestroyed(VkBuffer buffer) noexcept;
    // Sharper motion and Cleaner UI. Their pipelines are only made with what is on when XeFG's are, so turning one on takes a new context
    // forced: also with the driver that gets them wrong
    void SetSharperMotionEnabled(bool on, bool forced) noexcept
    {
        const bool right = SharperMotionIsRight(forced);
        sharperMotionWrong_.store(on && !right, std::memory_order_release);
        sharperMotion_.store(on && right, std::memory_order_release);
    }
    bool SharperMotionIsRight(bool forced) const noexcept { return VulkanPolicy::SharperMotionIsRight(driverId_, forced); }
    bool SharperMotionStraight() const noexcept; // its compositions are the ones for AMD's Windows driver
    bool IsSharperMotionOn() const noexcept
    {
        return sharperMotion_.load(std::memory_order_acquire) && !sharpSuspended_.load(std::memory_order_acquire) &&
            !sharpHudForcedOff_.load(std::memory_order_acquire);
    }
    void SetCleanerUiWanted(bool on) noexcept { cleanerUiWanted_.store(on, std::memory_order_release); }
    // Only from the thread that records, between two calls of XeFG's
    void OfferOutput(VkImageView view, VkFormat format, uint32_t width, uint32_t height) noexcept { offered_ = {view, format, width, height, false}; }
    bool TakeOffered() noexcept { return std::exchange(offered_, {}).written; }
    // In place of an output that is seen in this format and has this size
    VkImageView OfferedFor(VkFormat format, uint64_t width, uint32_t height) const noexcept
    {
        return offered_.view && offered_.format == format && offered_.width == width && offered_.height == height ? offered_.view : VK_NULL_HANDLE;
    }
    void NoteOfferedWritten() noexcept { offered_.written = true; }
    void SetCleanerUiPair(uint32_t pair, Resource* older, Resource* newer, Resource* olderShown, Resource* newerShown, bool alone, bool byAlpha) noexcept
    {
        cleanerUiAlone_.store(alone, std::memory_order_release);
        const bool both = pair && older && newer, shown = olderShown && newerShown;
        cleanerUiImages_[0].store(both ? older : nullptr, std::memory_order_release);
        cleanerUiImages_[1].store(both ? newer : nullptr, std::memory_order_release);
        cleanerUiShown_[0].store(shown ? olderShown : nullptr, std::memory_order_release);
        cleanerUiShown_[1].store(shown ? newerShown : nullptr, std::memory_order_release);
        cleanerUiByAlpha_.store(both && byAlpha, std::memory_order_release);
        cleanerUiPair_.store(pair, std::memory_order_release);
    }
    Resource* CleanerUiImage(uint32_t which) const noexcept { return cleanerUiImages_[which].load(std::memory_order_acquire); }
    // Not null: XeFG's pictures of this pair are the ones without interface, and this is the shown one
    Resource* CleanerUiShown(uint32_t which) const noexcept { return cleanerUiShown_[which].load(std::memory_order_acquire); }
    bool IsCleanerUiMade() const noexcept { return cleanerUiMade_.load(std::memory_order_acquire); } // it makes them where the game gives none
    bool IsCleanerUiAlone() const noexcept { return cleanerUiAlone_.load(std::memory_order_acquire); } // by those pictures or not at all
    bool IsCleanerUiByAlpha() const noexcept { return cleanerUiByAlpha_.load(std::memory_order_acquire); } // they are made of the shown ones' alphas
    bool IsCleanerUiByImageReady() const noexcept { return cleanerUiByImage_.load(std::memory_order_acquire); }
    bool IsCleanerUiReady() const noexcept { return cleanerUiReady_.load(std::memory_order_acquire); }
    uint32_t CleanerUiPair() const noexcept
    {
        return cleanerUiSuspended_.load(std::memory_order_acquire) || sharpHudForcedOff_.load(std::memory_order_acquire) ? 0u :
            cleanerUiPair_.load(std::memory_order_acquire);
    }
    // For M1: one of them held back, or both while something else is measured
    void SetSharperMotionSuspended(bool off) noexcept { sharpSuspended_.store(off, std::memory_order_release); }
    void SetCleanerUiSuspended(bool off) noexcept { cleanerUiSuspended_.store(off, std::memory_order_release); }
    void SetSharpHudForcedOff(bool off) noexcept { sharpHudForcedOff_.store(off, std::memory_order_release); }
    void SetSharpHudCrashLatched(bool latched) noexcept { sharpHudCrashLatched_.store(latched, std::memory_order_release); }
    void CreateSharpHudPipelines(PipelineState::OpticalVariants& variants);
    void NoteSharpHud(bool sharp, bool cleanerUi, bool remembered, HudTier::CleanerUiBy by, bool quads, const char* sharpReason, const char* cleanerUiReason, bool nothing) noexcept;
    SharpHudStats GetSharpHudStats() const;
    void SetColumnSplatEnabled(bool on) noexcept;
    bool IsColumnSplatEnabled() const noexcept { return columnSplatEnabled_.load(std::memory_order_acquire); }
    void SetColumnSplatSuspended(bool off) noexcept { columnSplatSuspended_.store(off, std::memory_order_release); }
    bool IsColumnSplatSuspended() const noexcept { return columnSplatSuspended_.load(std::memory_order_acquire); }
    bool IsColumnSplatStaleDisabled() const noexcept { return columnSplatStaleDisabled_.load(std::memory_order_acquire); }
    void SetColumnSplatMapReady() noexcept { columnSplatMapReady_.store(true, std::memory_order_release); }
    bool IsColumnSplatMapReady() const noexcept { return columnSplatMapReady_.load(std::memory_order_acquire); }
    // Whatever undid a splat (a composition that isn't ours, pipelines still being made) is likely there in the next pair too, and
    // each undo is a splat done twice: after one, wait for a pair that goes by the motion map up to its composition
    bool IsColumnSplatMapped() const noexcept { return columnSplatMapped_.load(std::memory_order_acquire); }
    void NoteColumnSplatMapped() noexcept { columnSplatMapped_.store(true, std::memory_order_release); }
    uint32_t ColumnSplatUndoneStreak() const noexcept { return columnSplatUndoneStreak_.load(std::memory_order_acquire); }
    void LearnColumnSplatGrid(const xvk_columns::KnownGrid& g) noexcept;
    uint64_t ExtendColumnSplatClear(xvk_columns::BufferKey key, uint64_t range, uint32_t value, uint64_t resourceSize) noexcept;
    xvk_columns::Decision CheckColumnSplat(const xvk_columns::SplatCheckInput& in) const noexcept;
    void NoteColumnSplatEmitted(uint32_t w, uint32_t h) noexcept;
    void NoteColumnSplatStock(const char* reason) noexcept;
    void NoteColumnSplatUndone(const char* reason) noexcept;
    void MarkDeviceColumnarBuffer(VkBuffer buffer) noexcept;
    void ClearDeviceColumnarBuffer(VkBuffer buffer) noexcept;
    bool IsDeviceColumnarBuffer(VkBuffer buffer) const noexcept;
    void DisableColumnSplatStaleRead() noexcept;
    ColumnSplatStats GetColumnSplatStats() const;
    void MarkOpticalStaleImages(const VkImage images[4]);
    void ClearOpticalStaleImage(VkImage image) noexcept;
    bool IsOpticalStaleImage(VkImage image) const noexcept;
    void LogOpticalSkipOnce(const char* stage, const char* reason);
    void NoteOpticalWarpSeen();
    void NoteOpticalFlush(const char* reason);
    void NoteOpticalCommit(bool usedMap, const char* composeMode, bool hdr, uint32_t w, uint32_t h, uint32_t steps, uint32_t warpProgram);
    bool IsDeltaWarpUntested() const noexcept { return deltaWarpUntested_.load(std::memory_order_acquire); }
    uint64_t OpticalWarpSeenCount() const noexcept { return opticalWarpSeen_.load(std::memory_order_relaxed); }
    uint64_t OpticalComposeCommitCount() const noexcept { return opticalCommitted_.load(std::memory_order_relaxed); }
    OpticalComposeStats GetOpticalComposeStats() const;
    VulkanDp4aPolicy::SelfTestState DotSelfTestState() const noexcept;
    ProgramSet& programs() noexcept { return programs_; }
    const ProgramSet& programs() const noexcept { return programs_; }
    bool HasLlpcKernels() const noexcept { return llpcKernels_; } // the ones for AMD's own driver are the ones that run
    bool HasDotPayload() const noexcept { return programs_.Dp4aPayloadReady() && programs_.DotTables().valid; }
    // XEFG_FAST_NETWORKS_TEST, only on a device that is the CPU: it takes the kernels for 32 lanes and RDNA 2, whatever its subgroups are (their code
    // gives the same numbers with any size that divides 32). 2: one of the comparisons of the faster kernels has to fail. 3: they are taken for the slower ones
    uint32_t DotKernelTest() const noexcept { return dotKernelTest_; }
    bool IsRdna2() const noexcept { return VulkanPolicy::ClassifyAmdArch(properties_.vendorID, properties_.deviceID, properties_.deviceName, false) == VulkanPolicy::AmdArch::Rdna2; }
    bool InstallTensor(std::span<const unsigned char> fatbin, const TensorOptions& options, std::string& reason) noexcept
    { return tensor_.Install(tensorDesc_, fatbin, options, reason); }
    bool InstallCoopMat(const std::filesystem::path& moduleDir, const CoopMatrixOptions& options, std::string& reason) noexcept
    { return coopmat_.Install(*this, tensorDesc_, moduleDir, options, reason); }
    ~Device() override;
    HRESULT Init(const DeviceDesc& desc);

    // IUnknown / ID3D12Device
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** out) override;
    UINT STDMETHODCALLTYPE GetNodeCount() override { return 1; }
    HRESULT STDMETHODCALLTYPE CreateCommandQueue(const D3D12_COMMAND_QUEUE_DESC* desc, REFIID riid, void** out) override;
    HRESULT STDMETHODCALLTYPE CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE type, REFIID riid, void** out) override;
    HRESULT STDMETHODCALLTYPE CreateGraphicsPipelineState(const D3D12_GRAPHICS_PIPELINE_STATE_DESC*, REFIID, void**) override
    { XVK_UNIMPLEMENTED_HR("Device::CreateGraphicsPipelineState"); }
    HRESULT STDMETHODCALLTYPE CreateComputePipelineState(const D3D12_COMPUTE_PIPELINE_STATE_DESC* desc, REFIID riid, void** out) override;
    HRESULT STDMETHODCALLTYPE CreateCommandList(UINT nodeMask, D3D12_COMMAND_LIST_TYPE type, ID3D12CommandAllocator* allocator,
        ID3D12PipelineState* initial, REFIID riid, void** out) override;
    HRESULT STDMETHODCALLTYPE CheckFeatureSupport(D3D12_FEATURE feature, void* data, UINT size) override;
    HRESULT STDMETHODCALLTYPE CreateDescriptorHeap(const D3D12_DESCRIPTOR_HEAP_DESC* desc, REFIID riid, void** out) override;
    UINT STDMETHODCALLTYPE GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE) override { return sizeof(Descriptor); }
    HRESULT STDMETHODCALLTYPE CreateRootSignature(UINT nodeMask, const void* blob, SIZE_T size, REFIID riid, void** out) override;
    void STDMETHODCALLTYPE CreateConstantBufferView(const D3D12_CONSTANT_BUFFER_VIEW_DESC* desc, D3D12_CPU_DESCRIPTOR_HANDLE dest) override;
    void STDMETHODCALLTYPE CreateShaderResourceView(ID3D12Resource* resource, const D3D12_SHADER_RESOURCE_VIEW_DESC* desc, D3D12_CPU_DESCRIPTOR_HANDLE dest) override;
    void STDMETHODCALLTYPE CreateUnorderedAccessView(ID3D12Resource* resource, ID3D12Resource* counter, const D3D12_UNORDERED_ACCESS_VIEW_DESC* desc,
        D3D12_CPU_DESCRIPTOR_HANDLE dest) override;
    void STDMETHODCALLTYPE CreateRenderTargetView(ID3D12Resource* resource, const D3D12_RENDER_TARGET_VIEW_DESC*, D3D12_CPU_DESCRIPTOR_HANDLE dest) override;
    void STDMETHODCALLTYPE CreateDepthStencilView(ID3D12Resource* resource, const D3D12_DEPTH_STENCIL_VIEW_DESC*, D3D12_CPU_DESCRIPTOR_HANDLE dest) override;
    void STDMETHODCALLTYPE CreateSampler(const D3D12_SAMPLER_DESC* desc, D3D12_CPU_DESCRIPTOR_HANDLE dest) override;
    void STDMETHODCALLTYPE CopyDescriptors(UINT destRanges, const D3D12_CPU_DESCRIPTOR_HANDLE* destStarts, const UINT* destSizes,
        UINT srcRanges, const D3D12_CPU_DESCRIPTOR_HANDLE* srcStarts, const UINT* srcSizes, D3D12_DESCRIPTOR_HEAP_TYPE type) override;
    void STDMETHODCALLTYPE CopyDescriptorsSimple(UINT count, D3D12_CPU_DESCRIPTOR_HANDLE dest, D3D12_CPU_DESCRIPTOR_HANDLE src,
        D3D12_DESCRIPTOR_HEAP_TYPE type) override;
#if defined(_MSC_VER) || !defined(_WIN32)
    D3D12_RESOURCE_ALLOCATION_INFO STDMETHODCALLTYPE GetResourceAllocationInfo(UINT visibleMask, UINT count, const D3D12_RESOURCE_DESC* descs) override;
    D3D12_HEAP_PROPERTIES STDMETHODCALLTYPE GetCustomHeapProperties(UINT nodeMask, D3D12_HEAP_TYPE type) override;
#endif
    HRESULT STDMETHODCALLTYPE CreateCommittedResource(const D3D12_HEAP_PROPERTIES* heap, D3D12_HEAP_FLAGS flags, const D3D12_RESOURCE_DESC* desc,
        D3D12_RESOURCE_STATES state, const D3D12_CLEAR_VALUE* clear, REFIID riid, void** out) override;
    HRESULT STDMETHODCALLTYPE CreateHeap(const D3D12_HEAP_DESC* desc, REFIID riid, void** out) override;
    HRESULT STDMETHODCALLTYPE CreatePlacedResource(ID3D12Heap* heap, UINT64 offset, const D3D12_RESOURCE_DESC* desc, D3D12_RESOURCE_STATES state,
        const D3D12_CLEAR_VALUE* clear, REFIID riid, void** out) override;
    HRESULT STDMETHODCALLTYPE CreateReservedResource(const D3D12_RESOURCE_DESC*, D3D12_RESOURCE_STATES, const D3D12_CLEAR_VALUE*, REFIID, void**) override
    { XVK_UNIMPLEMENTED_HR("Device::CreateReservedResource"); }
    HRESULT STDMETHODCALLTYPE CreateSharedHandle(ID3D12DeviceChild*, const SECURITY_ATTRIBUTES*, DWORD, LPCWSTR, HANDLE*) override
    { XVK_UNIMPLEMENTED_HR("Device::CreateSharedHandle"); }
    HRESULT STDMETHODCALLTYPE OpenSharedHandle(HANDLE, REFIID, void**) override { XVK_UNIMPLEMENTED_HR("Device::OpenSharedHandle"); }
    HRESULT STDMETHODCALLTYPE OpenSharedHandleByName(LPCWSTR, DWORD, HANDLE*) override { XVK_UNIMPLEMENTED_HR("Device::OpenSharedHandleByName"); }
    HRESULT STDMETHODCALLTYPE MakeResident(UINT, ID3D12Pageable* const*) override { return S_OK; }
    HRESULT STDMETHODCALLTYPE Evict(UINT, ID3D12Pageable* const*) override { return S_OK; }
    HRESULT STDMETHODCALLTYPE CreateFence(UINT64 initial, D3D12_FENCE_FLAGS flags, REFIID riid, void** out) override;
    HRESULT STDMETHODCALLTYPE GetDeviceRemovedReason() override { return removed_.load(); }
    void STDMETHODCALLTYPE GetCopyableFootprints(const D3D12_RESOURCE_DESC* desc, UINT first, UINT count, UINT64 base,
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT* layouts, UINT* rows, UINT64* rowSizes, UINT64* total) override;
    HRESULT STDMETHODCALLTYPE CreateQueryHeap(const D3D12_QUERY_HEAP_DESC* desc, REFIID riid, void** out) override;
    HRESULT STDMETHODCALLTYPE SetStablePowerState(BOOL) override { return S_OK; }
    HRESULT STDMETHODCALLTYPE CreateCommandSignature(const D3D12_COMMAND_SIGNATURE_DESC*, ID3D12RootSignature*, REFIID, void**) override
    { XVK_UNIMPLEMENTED_HR("Device::CreateCommandSignature"); }
    void STDMETHODCALLTYPE GetResourceTiling(ID3D12Resource*, UINT*, D3D12_PACKED_MIP_INFO*, D3D12_TILE_SHAPE*, UINT*, UINT,
        D3D12_SUBRESOURCE_TILING*) override { XVK_UNIMPLEMENTED_VOID("Device::GetResourceTiling"); }
#if defined(_MSC_VER) || !defined(_WIN32)
    LUID STDMETHODCALLTYPE GetAdapterLuid() override { return luid_; }
#endif
    // ID3D12Device1
    HRESULT STDMETHODCALLTYPE CreatePipelineLibrary(const void*, SIZE_T, REFIID, void**) override { XVK_UNIMPLEMENTED_HR("Device::CreatePipelineLibrary"); }
    HRESULT STDMETHODCALLTYPE SetEventOnMultipleFenceCompletion(ID3D12Fence* const*, const UINT64*, UINT, D3D12_MULTIPLE_FENCE_WAIT_FLAGS, HANDLE) override
    { XVK_UNIMPLEMENTED_HR("Device::SetEventOnMultipleFenceCompletion"); }
    HRESULT STDMETHODCALLTYPE SetResidencyPriority(UINT, ID3D12Pageable* const*, const D3D12_RESIDENCY_PRIORITY*) override { return S_OK; }

    // layer internals
    const VkFns& vk() const { return vk_; }
    VkDevice vkDevice() const { return device_; }
    VkPipelineCache basePipelineCache() const noexcept { return basePipelineCache_; }
    void MarkBasePipelineCacheDirty() noexcept { baseCacheDirty_.store(true, std::memory_order_release); }
    void SaveBasePipelineCache(bool soon = false) noexcept;
    VkPhysicalDevice physical() const { return physical_; }
    uint32_t queueFamily() const { return queueFamily_; }
    const VkPhysicalDeviceProperties& properties() const { return properties_; }
    bool FindMemoryType(uint32_t bits, D3D12_HEAP_TYPE heap, uint32_t& type) const;
    bool IsDeviceLocalMemoryType(uint32_t type) const noexcept { return type < memory_.memoryTypeCount && (memory_.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0; }
    D3D12_GPU_VIRTUAL_ADDRESS AllocateVa(uint64_t size, Resource* resource);
    void FreeVa(D3D12_GPU_VIRTUAL_ADDRESS va);
    Resource* ResolveVa(D3D12_GPU_VIRTUAL_ADDRESS va, uint64_t& offset);
    // New images move from UNDEFINED to GENERAL and new resources are zeroed (as D3D12 does) on the
    // init queue; every user submission waits for the last initialization. first: the first channel of an image of floats, and all of its channels
    // are 0 otherwise
    void InitializeResource(VkImage image, VkImageAspectFlags aspect, VkBuffer buffer, float first = 0.0f);
    // Every user submission waits for the last image initialization.
    void InitWait(VkSemaphore& semaphore, uint64_t& value);
    void Fault(const char* what);   // device-removed style failure
    // Waits (bounded) until every queue finished the work submitted so far; false on timeout or device loss.
    bool WaitIdle(uint64_t timeoutNs);
    // Runs `destroy` once every queue has finished the work submitted before this call.
    bool DeferDestroy(std::function<void()> destroy);
    void Collect();
    void Abandon() noexcept;
    bool abandoned() const noexcept { return abandoned_.load(std::memory_order_acquire); }
    // vkprov.1 (DeviceDesc::recorded): the command buffer lists record into while a recording is open (null
    // otherwise), and the recording's bounds (xvk.h BeginRecording / EndRecording).
    bool recorded() const { return recorded_; }
    bool MemoryPriorityEnabled() const noexcept { return memoryPriority_; }
    std::unique_lock<std::recursive_mutex> LockRecording()
    {
        return recorded_ ? std::unique_lock<std::recursive_mutex>(recordMutex_)
                         : std::unique_lock<std::recursive_mutex>();
    }
    VkCommandBuffer RecordingBuffer();
    bool BeginRecording(VkCommandBuffer commandBuffer);
    void EndRecording();
    void CancelRecording();
    void DiscardLastRecording();
    // Marks recordings the GPU has run as finished on the progress timeline (their events are set), then collects.
    void PollRecordings();
    // This queue's progress signal for a submission (caller holds slot.mutex and sets slot.submitted to its value once the submission
    // succeeded: nothing may wait for one that never comes).
    static VkSemaphoreSubmitInfo Progress(const QueueSlot& slot)
    {
        return {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, slot.timeline, slot.submitted + 1, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT};
    }
    // Fence waits that signal Win32 events. False: the event couldn't be kept.
    bool WaitAsync(VkSemaphore semaphore, uint64_t value, HANDLE event);
    void WaitAsync(VkSemaphore semaphore, uint64_t value, std::function<void()> done);
    void ForgetWaits(VkSemaphore semaphore) noexcept;
    PFN_vkGetInstanceProcAddr gipa() const { return gipa_; }
    VkInstance instance() const { return instance_; }
    // Samplers are cached by their create info (descriptor samplers and static samplers).
    VkSampler Sampler(const VkSamplerCreateInfo& info);
    // Swap chains present from their own thread on this queue; D3D12 queues never map to it (when there are two or more).
    QueueSlot* PresentSlot() const { return slots_.back().get(); }
    // VK_NV_low_latency2's functions came with the device (its swap chains can take low latency mode), and
    // VK_KHR_present_id's presentId feature is on (Reflex's present markers name the real frame's present).
    bool lowLatency2() const { return vk_.vkSetLatencySleepModeNV && vk_.vkLatencySleepNV && vk_.vkSetLatencyMarkerNV; }
    bool presentIds() const { return presentIds_; }
    // Reflex's sleep signal (a timeline semaphore, created on first use; null when it could not be), and the value the
    // next sleep signals (never reused: a sleep that timed out still signals its own).
    VkSemaphore LatencySemaphore();
    uint64_t NextLatencyValue() { return ++latencyValue_; }
    // Marks the layer's queues out of band for Reflex, once: XeFG's work as render, the present queue as present.
    void NotifyOutOfBand();
    // The images XeFG creates as the application's back buffers become the game's swap-chain images, so they
    // need the game's image format (an sRGB swap chain keeps sRGB semantics for the game's copies and blits)
    // and the game's swap-chain usage on top of what D3D12 asked for.
    struct BackbufferHint
    {
        UINT width = 0, height = 0;
        DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
        VkFormat imageFormat = VK_FORMAT_UNDEFINED;
        VkImageUsageFlags usage = 0;
    };
    void SetBackbufferHint(const BackbufferHint& hint);
    bool MatchBackbuffer(const D3D12_RESOURCE_DESC& desc, BackbufferHint& hint);
    // Whether this device can create an image with this format, usage and flags (optimal tiling, 2D).
    bool ImageSupported(VkFormat format, VkImageUsageFlags usage, VkImageCreateFlags flags) const;
    // The game's own swap chain on a window. The first layer chain there names it as oldSwapchain when that chain's
    // VkSwapchainKHR is created, at its first present: until XeFG presents, the game's chain is not retired, so a
    // failed XeFG init leaves the game a working window. A game that destroys the chain before then hands it over
    // (DeferRetiredDestroy), and the layer destroys it once it is retired (FinishRetire).
    void SetRetireHint(HWND window, VkSwapchainKHR swapchain);
    // Removes a hint no layer chain claimed: returns the chain (still the game's), or null when it was claimed
    // (then retired) or already handed over and destroyed here.
    VkSwapchainKHR DropRetireHint(HWND window);
    VkSwapchainKHR ClaimRetireHint(HWND window);   // the layer chain's creation; FinishRetire after it
    void FinishRetire(HWND window);
    bool DeferRetiredDestroy(VkSwapchainKHR swapchain);   // true: the layer destroys it after retiring it

private:
    void WaiterThread();
    void InitDotSupportAndSelfTest(VkQueue selfTestQueue);
    void InitDeltaWarpOverride();
    void InitOpticalCompose();
    bool RunDotSelfTestSync(VkQueue queue, uint32_t waveSize,
                            const std::vector<uint32_t>& convSpv, const std::vector<uint8_t>& convRs,
                            const std::vector<uint32_t>& unetSpv, const std::vector<uint8_t>& unetRs,
                            std::string& outReason);
    void QueueDotSelfTestRecorded(uint32_t waveSize,
                                  const std::vector<uint32_t>& convSpv, const std::vector<uint8_t>& convRs,
                                  const std::vector<uint32_t>& unetSpv, const std::vector<uint8_t>& unetRs);
    TensorRoute tensor_;
    CoopMatrixRoute coopmat_;
    std::unique_ptr<AcoChain> aco_;
    PassTimestamps* passTimestamps_ = nullptr; // recording thread only
    DeviceDesc tensorDesc_;
    VkFns vk_;
    VkInstance instance_ = VK_NULL_HANDLE;
    VkPhysicalDevice physical_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    PFN_vkGetInstanceProcAddr gipa_ = nullptr;
    VkPhysicalDeviceProperties properties_{};
    VkPhysicalDeviceMemoryProperties memory_{};
    LUID luid_{};
    uint32_t queueFamily_ = 0;
    std::vector<std::unique_ptr<QueueSlot>> slots_;
    std::atomic<uint32_t> nextSlot_{0};
    ProgramSet programs_;
    bool presentIds_ = false;
    std::mutex latencyMutex_;                       // latencySemaphore_'s creation
    VkSemaphore latencySemaphore_ = VK_NULL_HANDLE;
    std::atomic<uint64_t> latencyValue_{0};
    std::atomic<bool> outOfBand_{false};
    std::atomic<HRESULT> removed_{S_OK};
    std::mutex hintMutex_;
    BackbufferHint hint_;
    struct RetireHint { VkSwapchainKHR swapchain = VK_NULL_HANDLE; bool claimed = false, destroy = false; };
    std::map<HWND, RetireHint> retire_;

    std::mutex vaMutex_;
    std::map<D3D12_GPU_VIRTUAL_ADDRESS, std::pair<uint64_t, Resource*>> vas_;
    D3D12_GPU_VIRTUAL_ADDRESS nextVa_ = 0x100000000000ull;

    std::mutex initMutex_;
    VkCommandPool initPool_ = VK_NULL_HANDLE;
    VkSemaphore initSemaphore_ = VK_NULL_HANDLE;
    uint64_t initValue_ = 0;
    struct InitBatch { VkCommandBuffer buffer; uint64_t value; };
    std::vector<InitBatch> initBatches_;

    struct Grave { std::vector<uint64_t> targets; std::function<void()> destroy; };
    std::mutex graveMutex_;
    std::vector<Grave> graves_;
    std::atomic<bool> hasGraves_{false};
    std::atomic<bool> abandoned_{false};
    std::atomic<bool> flowUpReady_{false};
    std::atomic<bool> flowUpFailed_{false};
    std::atomic<bool> splatPadded_{false};
    std::atomic<bool> hasPaddedSplat_{false};
    bool dot4x8SignedAccel_ = false;
    uint32_t dotKernelTest_ = 0u;
    bool subgroupSizeControlEnabled_ = false;
    bool computeFullSubgroupsEnabled_ = false;
    bool shaderInt16Enabled_ = false;
    VkPhysicalDeviceSubgroupSizeControlProperties subgroupSizeProps_{};
    VulkanDp4aPolicy::VulkanDotSupportDecision dotBaseDecision_{};
    std::atomic<uint8_t> dotSelfTestState_{static_cast<uint8_t>(VulkanDp4aPolicy::SelfTestState::NotRun)};
    uint32_t driverId_ = 0u;
    bool llpcKernels_ = false;
    bool storageImageWriteWithoutFormatEnabled_ = false;
    bool rewrittenWarpEnabled_ = true;
    bool rewrittenWarpAllEnabled_ = false;
    std::atomic<bool> deltaWarpActive_{false};
    std::atomic<bool> deltaWarpUntested_{false};
    bool warpAnyAmd_ = false;
    std::atomic<bool> opticalComposeSuspended_{false}, debugLines_{false};
    std::atomic<bool> deltaWarpSuspended_{false};
    std::atomic<bool> hasStockWarpFallback_{false};
    mutable std::mutex deltaWarpMutex_;
    std::string deltaWarpReason_ = "not_initialized";
    bool storageImageExtendedFormatsEnabled_ = false;
    bool opticalComposeEnabled_ = true;
    bool opticalComposeCrashLatched_ = false;
    bool opticalGpuVerified_ = false;
    bool opticalForceRounded_ = false;
    uint32_t maxPushDescriptors_ = 0u;
    std::atomic<bool> opticalComposeActive_{false};
    std::atomic<bool> opticalMapFailed_{false};
    std::atomic<uint32_t> opticalOutputBits_{0};      // 0 and -1: not told
    std::atomic<int32_t> opticalDepthInverted_{-1};
    std::atomic<int32_t> opticalModel_{0};
    mutable std::mutex opticalMutex_;
    std::string opticalReason_ = "not_initialized";
    std::string opticalPath_;
    std::string opticalComposeMode_;
    std::atomic<bool> sharperMotion_{false};
    std::atomic<bool> sharperMotionWrong_{false}; // asked for, but the driver gets it wrong
    std::atomic<bool> cleanerUiWanted_{false};
    std::atomic<uint32_t> cleanerUiPair_{0u};
    std::atomic<Resource*> cleanerUiImages_[2]{}; // its two frames without interface, the older one first
    std::atomic<Resource*> cleanerUiShown_[2]{};  // and with it, if XeFG has those
    std::atomic<bool> cleanerUiByImage_{false};   // the pipelines for those
    std::atomic<bool> cleanerUiMade_{false};      // and the ones that make them
    std::atomic<bool> cleanerUiByAlpha_{false};
    struct Offered { VkImageView view = VK_NULL_HANDLE; VkFormat format = VK_FORMAT_UNDEFINED; uint32_t width = 0, height = 0; bool written = false; } offered_;
    std::mutex interfaceShownMutex_;
    Program interfaceShownProgram_;
    PipelineState::OpticalPipeline interfaceShown_[2]{}; // for an output of 10 bits and for others
    bool interfaceShownTried_[2]{};
    std::atomic<bool> cleanerUiAlone_{false};
    std::atomic<bool> sharpSuspended_{false};
    std::atomic<bool> cleanerUiSuspended_{false};
    std::atomic<bool> sharpHudForcedOff_{false};
    std::atomic<bool> sharpHudCrashLatched_{false};
    std::atomic<bool> sharpReady_{false};
    std::atomic<bool> cleanerUiReady_{false};
    std::atomic<bool> lastByQuads_{true}; // the last composition, or none yet, or it would be without XeFG's interface: Cleaner UI goes in no other kind
    std::atomic<bool> sharpActive_{false}, sharpStraight_{false};
    std::atomic<bool> cleanerUiActive_{false};
    std::atomic<uint32_t> cleanerUiMissed_{0}; // compositions in a row without it
    std::atomic<HudTier::CleanerUiBy> cleanerUiBy_{HudTier::CleanerUiBy::Itself};
    std::atomic<uint64_t> sharpCommitted_{0u};
    std::atomic<uint64_t> cleanerUiCommitted_{0u};
    std::atomic<const char*> sharpReason_{"off"};
    std::atomic<const char*> cleanerUiReason_{"off"};
    std::string opticalLastFlush_;
    uint32_t opticalPathLogCount_ = 0;
    std::set<std::string> opticalSkipLogged_;
    std::atomic<uint64_t> opticalWarpSeen_{0};
    std::atomic<uint64_t> opticalCommitted_{0};
    std::atomic<uint64_t> opticalMapCommitted_{0};
    std::atomic<uint64_t> opticalFlushed_{0};
    mutable std::mutex opticalStaleMutex_;
    VulkanPolicy::OpticalStaleTracker opticalStale_;
    std::mutex activeWindowMutex_;
    CommandList* activeWindowList_ = nullptr;
    std::thread::id activeWindowThread_{};
    std::mutex recordingListMutex_;
    CommandList* recordingList_ = nullptr;
    std::thread::id recordingListThread_{};
    std::atomic<bool> skipWaitsEnabled_{false};
    std::atomic<bool> skipWaitsSuspended_{false};
    std::atomic<bool> skipWaitsLastActive_{false};
    std::atomic<uint32_t> skipWaitsLastAsked_{0};
    std::atomic<uint32_t> skipWaitsLastSkipped_{0};
    std::atomic<uint64_t> skipWaitsCloseCount_{0};
    std::atomic<bool> fastNetworksEnabled_{false};
    std::atomic<bool> fastNetworksEnvSet_{false};
    std::atomic<bool> fastNetworksEnvVal_{false};
    std::atomic<bool> fastNetworksSuspended_{false};
    std::atomic<bool> fastNetworksPipelineFailed_{false};
    mutable std::mutex fastNetworksMutex_;
    bool fastNetworksLastActive_ = false;
    std::string fastNetworksLastReason_ = "off_in_menu";
    std::atomic<bool> columnSplatEnabled_{false};
    std::atomic<bool> columnSplatSuspended_{false};
    std::atomic<bool> columnSplatStaleDisabled_{false};
    std::atomic<bool> columnSplatMapReady_{false};
    std::atomic<bool> columnSplatMapped_{true};
    std::atomic<uint32_t> columnSplatUndoneStreak_{0};
    std::atomic<bool> columnSplatUndoneSinceEmit_{false};
    std::atomic<uint64_t> columnSplatUndoneTotal_{0};
    std::atomic<uint64_t> columnSplatCount_{0};
    std::atomic<uint64_t> columnSplatStockCount_{0};
    std::atomic<uint32_t> columnSplatGridW_{0};
    std::atomic<uint32_t> columnSplatGridH_{0};
    mutable std::mutex columnSplatMutex_;
    xvk_columns::KnownGridTable columnKnownGrids_{};
    std::unordered_set<uint64_t> deviceColumnarBuffers_;
    std::string columnSplatLastUndo_;
    std::string columnSplatLastReason_ = "off";
    bool columnSplatLoggedEnabled_ = false;
    bool columnSplatLoggedClear_ = false;
    bool columnSplatLoggedUndoneCap_ = false;

    // vkprov.1: recorded mode. One queue-less slot carries the progress timeline; each ended recording is an epoch
    // whose event, set by the GPU at the end of the caller's command buffer, moves the timeline to its value.
    bool recorded_ = false;
    bool memoryPriority_ = false;
    bool queueHasGraphics_ = true;
    std::recursive_mutex recordMutex_;
    VkCommandBuffer recording_ = VK_NULL_HANDLE;
    struct Epoch { VkEvent event; uint64_t value; };
    std::vector<Epoch> epochs_;
    std::vector<VkEvent> freeEvents_;
    std::mutex timelineSignalMutex_;
    uint64_t hostTimelineSignaled_ = 0;
    std::vector<std::function<void(VkCommandBuffer)>> pendingInit_;   // initializations before the first recording

    std::mutex samplerMutex_;
    std::map<std::array<uint8_t, sizeof(VkSamplerCreateInfo)>, VkSampler> samplers_;
    VkPipelineCache basePipelineCache_ = VK_NULL_HANDLE;
    std::filesystem::path baseCachePath_;
    std::atomic<bool> baseCacheDirty_{false};

    std::mutex waitMutex_;
    std::condition_variable waitChanged_;
    std::condition_variable waitDone_;
    struct PendingWait { VkSemaphore semaphore; uint64_t value; std::function<void()> done; int64_t since = 0; bool reported = false; };
    std::vector<PendingWait> waits_;
    VkSemaphore wakeSemaphore_ = VK_NULL_HANDLE;
    uint64_t wakeValue_ = 0;
    uint64_t waitGeneration_ = 0;
    bool waiterInVkWait_ = false;
    bool stopping_ = false;
    std::thread waiter_;
};

// Downcast helpers: objects handed to the layer must be the layer's own (fail closed otherwise).
template <class T, class I>
T* Own(I* object) { return static_cast<T*>(object); }

template <class Base>
DeviceChild<Base>::DeviceChild(Device* device) : device_(device) { device_->AddRef(); }
template <class Base>
DeviceChild<Base>::~DeviceChild() { device_->Release(); }
template <class Base>
HRESULT STDMETHODCALLTYPE DeviceChild<Base>::GetDevice(REFIID riid, void** out) { return device_->QueryInterface(riid, out); }

} // namespace xvk
