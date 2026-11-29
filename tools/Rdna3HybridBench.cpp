// SPDX-License-Identifier: MIT
//
// Standalone offline Vulkan benchmark comparing DP4a (v_dot4_i32_iu8) vs Cooperative Matrix WMMA
// (VK_KHR_cooperative_matrix, both radv_reg and sAcc, local=128 and local=256) across all 17 INT8
// layers of XeFG MfgModel (Model 16) on AMD RDNA 3 / RDNA 4 GPUs — no game required.
//
// Measures real GPU execution time per layer via vkCmdWriteTimestamp, prints VGPR/SGPR/LDS stats
// (VK_KHR_pipeline_executable_properties), optionally verifies bit-exact output parity between
// DP4a and CoopMat, and computes All-DP4a vs All-CoopMat vs Hybrid (per-layer best) frame times
// for 2x / 3x / 4x FG at 1080p, 1440p, and 4K.
//
// Build (Windows MSVC x64):
//   cl /nologo /O2 /EHsc /std:c++20 /DVK_NO_PROTOTYPES /I<vulkan_include> tools\Rdna3HybridBench.cpp /Fe:xefg_rdna3_hybrid_bench.exe
//
// Build (Linux g++):
//   g++ -O2 -std=c++20 -Wall -Wextra -Wno-missing-field-initializers -DVK_NO_PROTOTYPES -I<vulkan_include> tools/Rdna3HybridBench.cpp -ldl -o xefg_rdna3_hybrid_bench

#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include <vulkan/vulkan.h>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

namespace
{

struct LayerSpec
{
    const char* program;
    const char* kernel;
    const char* dp4aSpv;     // relative to <vulkan_dir>, e.g. "7442.spv"
    uint8_t family;          // 0 = PoolConv, 1 = UpSkip Decoder, 2 = Flow
    uint16_t inCh;
    uint16_t outCh;
    bool pool;
    uint16_t scaleDiv;
    bool perFrame;           // true = runs per generated frame; false = runs once per pair (Flow)
    uint16_t intelW;
    uint16_t intelH;
    uint16_t groupsZ;
    uint16_t tileW;
    uint16_t tileH;
    uint16_t gridZ;
    bool outRg32;            // true = 8-ch Flow (VK_FORMAT_R32G32_UINT), false = VK_FORMAT_R32G32B32A32_UINT
};

// All 17 INT8 layers of XeFG MfgModel (Model 16), matching src/MfgPort/Cuda/cuda_layers.h
// and third_party/xefg_mfg_programs/vulkan/programs.tsv.
constexpr LayerSpec kLayers[] = {
    {"aa016078", "L_aa016078",     "7442.spv", 0,  16,  16, true,   4, true,  16, 16,  1,  8, 16, 1, false},
    {"198d6bf8", "L_198d6bf8",     "7455.spv", 0,  16,  32, true,   8, true,   4, 16,  1,  8,  8, 1, false},
    {"dcd8becf", "L_dcd8becf",     "7459.spv", 0,  32,  64, true,  16, true,   4,  8,  1,  8, 16, 2, false},
    {"efbe3788", "L_efbe3788",     "7419.spv", 0,  64, 128, true,  32, true,   8,  4,  1,  8,  8, 4, false},
    {"50f0c205", "L_50f0c205",     "7482.spv", 0, 128,  64, false, 32, true,  16, 16,  1, 16,  4, 4, false},
    {"a3c3caa1", "L_a3c3caa1",     "7426.spv", 0,  64,  32, false, 16, true,  16,  8,  1, 16,  8, 1, false},
    {"9481d452", "L_9481d452",     "7446.spv", 0,  16,  16, false,  4, true,   8,  8,  1, 16, 16, 1, false},
    {"06e97933", "L_06e97933",     "7414.spv", 0,  32,  16, false,  4, true,   8,  8,  1, 16, 16, 1, false},
    {"3ed03daf", "L_3ed03daf",     "7402.spv", 1,  16,  16, false,  4, true,  16, 32,  1, 16, 16, 1, false},
    {"748b0baf", "L_748b0baf",     "7437.spv", 1,  64,  64, false, 16, true,   8, 16,  1, 16,  8, 1, false},
    {"cb391582", "L_cb391582",     "7452.spv", 1,  32,  32, false,  8, true,  32,  8,  1, 16, 16, 1, false},
    {"fc1b8a04", "L_fc1b8a04",     "7441.spv", 2, 224,  56, false, 16, false,  8,  8, 28, 16,  8, 7, true },
    {"3459485",  "L_3459485",      "7425.spv", 2, 224,  56, false,  8, false,  8,  8, 28, 16,  8, 7, true },
    {"3452733",  "L_3452733",      "7476.spv", 2, 224,  56, false,  4, false,  8,  8, 28, 16,  8, 7, true },
    {"55e5d6b9", "L_flow16_acc17", "7403.spv", 2,  64,  32, false,  8, false,  8,  8,  4, 16,  8, 2, false},
    {"34517926", "L_flow16_acc17", "7406.spv", 2,  64,  32, false,  4, false,  8,  8,  4, 16,  8, 2, false},
    {"3453044",  "L_3453044",      "7405.spv", 2,  64,  32, false,  4, false,  8,  8,  4, 16,  8, 2, false},
};

struct Resolution
{
    const char* name;
    uint32_t w;
    uint32_t h;
};

constexpr Resolution kDefaultResolutions[] = {
    {"1080p", 1920, 1080},
    {"1440p", 2560, 1440},
    {"4K",    3840, 2160},
};

struct VkApi
{
#ifdef _WIN32
    HMODULE lib = nullptr;
#else
    void* lib = nullptr;
#endif
    PFN_vkGetInstanceProcAddr getInstProc = nullptr;
    PFN_vkCreateInstance createInstance = nullptr;
    PFN_vkDestroyInstance destroyInstance = nullptr;
    PFN_vkEnumeratePhysicalDevices enumPhysDevs = nullptr;
    PFN_vkGetPhysicalDeviceProperties2 getPhysProps2 = nullptr;
    PFN_vkGetPhysicalDeviceFeatures2 getPhysFeats2 = nullptr;
    PFN_vkGetPhysicalDeviceMemoryProperties getPhysMemProps = nullptr;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties getQueueFamProps = nullptr;
    PFN_vkEnumerateDeviceExtensionProperties enumDevExts = nullptr;
    PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR getCoopMatProps = nullptr;
    PFN_vkCreateDevice createDevice = nullptr;
    PFN_vkGetDeviceProcAddr getDevProc = nullptr;

    PFN_vkDestroyDevice destroyDevice = nullptr;
    PFN_vkGetDeviceQueue getDeviceQueue = nullptr;
    PFN_vkDeviceWaitIdle deviceWaitIdle = nullptr;
    PFN_vkCreateShaderModule createShaderModule = nullptr;
    PFN_vkDestroyShaderModule destroyShaderModule = nullptr;
    PFN_vkCreateDescriptorSetLayout createDsl = nullptr;
    PFN_vkDestroyDescriptorSetLayout destroyDsl = nullptr;
    PFN_vkCreatePipelineLayout createPipeLayout = nullptr;
    PFN_vkDestroyPipelineLayout destroyPipeLayout = nullptr;
    PFN_vkCreateComputePipelines createComputePipelines = nullptr;
    PFN_vkDestroyPipeline destroyPipeline = nullptr;
    PFN_vkCreateCommandPool createCmdPool = nullptr;
    PFN_vkDestroyCommandPool destroyCmdPool = nullptr;
    PFN_vkResetCommandPool resetCmdPool = nullptr;
    PFN_vkAllocateCommandBuffers allocCmdBufs = nullptr;
    PFN_vkBeginCommandBuffer beginCmd = nullptr;
    PFN_vkEndCommandBuffer endCmd = nullptr;
    PFN_vkCmdBindPipeline cmdBindPipeline = nullptr;
    PFN_vkCmdPushDescriptorSetKHR cmdPushDesc = nullptr;
    PFN_vkCmdPushConstants cmdPushConstants = nullptr;
    PFN_vkCmdDispatch cmdDispatch = nullptr;
    PFN_vkCmdPipelineBarrier2 cmdBarrier2 = nullptr;
    PFN_vkCmdCopyBufferToImage cmdCopyBufToImg = nullptr;
    PFN_vkCmdCopyImageToBuffer cmdCopyImgToBuf = nullptr;
    PFN_vkCmdCopyBuffer cmdCopyBuf = nullptr;
    PFN_vkCmdResetQueryPool cmdResetQueryPool = nullptr;
    PFN_vkCmdWriteTimestamp cmdWriteTimestamp = nullptr;
    PFN_vkCreateQueryPool createQueryPool = nullptr;
    PFN_vkDestroyQueryPool destroyQueryPool = nullptr;
    PFN_vkGetQueryPoolResults getQueryPoolResults = nullptr;
    PFN_vkQueueSubmit2 queueSubmit2 = nullptr;
    PFN_vkCreateFence createFence = nullptr;
    PFN_vkDestroyFence destroyFence = nullptr;
    PFN_vkResetFences resetFences = nullptr;
    PFN_vkWaitForFences waitForFences = nullptr;
    PFN_vkCreateBuffer createBuffer = nullptr;
    PFN_vkDestroyBuffer destroyBuffer = nullptr;
    PFN_vkGetBufferMemoryRequirements getBufMemReq = nullptr;
    PFN_vkBindBufferMemory bindBufMem = nullptr;
    PFN_vkCreateImage createImage = nullptr;
    PFN_vkDestroyImage destroyImage = nullptr;
    PFN_vkGetImageMemoryRequirements getImgMemReq = nullptr;
    PFN_vkBindImageMemory bindImgMem = nullptr;
    PFN_vkCreateImageView createImageView = nullptr;
    PFN_vkDestroyImageView destroyImageView = nullptr;
    PFN_vkAllocateMemory allocMem = nullptr;
    PFN_vkFreeMemory freeMem = nullptr;
    PFN_vkMapMemory mapMem = nullptr;
    PFN_vkUnmapMemory unmapMem = nullptr;
    PFN_vkGetPipelineExecutablePropertiesKHR getExecProps = nullptr;
    PFN_vkGetPipelineExecutableStatisticsKHR getExecStats = nullptr;

    bool loadLoader()
    {
#ifdef _WIN32
        lib = LoadLibraryW(L"vulkan-1.dll");
        if (!lib) return false;
        getInstProc = reinterpret_cast<PFN_vkGetInstanceProcAddr>(GetProcAddress(lib, "vkGetInstanceProcAddr"));
#else
        lib = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!lib) lib = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
        if (!lib) return false;
        getInstProc = reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(lib, "vkGetInstanceProcAddr"));
#endif
        if (!getInstProc) return false;
        createInstance = reinterpret_cast<PFN_vkCreateInstance>(getInstProc(VK_NULL_HANDLE, "vkCreateInstance"));
        return createInstance != nullptr;
    }

    bool loadInstance(VkInstance inst)
    {
#define INST_FN(dst, name) dst = reinterpret_cast<PFN_##name>(getInstProc(inst, #name))
        INST_FN(destroyInstance, vkDestroyInstance);
        INST_FN(enumPhysDevs, vkEnumeratePhysicalDevices);
        INST_FN(getPhysProps2, vkGetPhysicalDeviceProperties2);
        INST_FN(getPhysFeats2, vkGetPhysicalDeviceFeatures2);
        INST_FN(getPhysMemProps, vkGetPhysicalDeviceMemoryProperties);
        INST_FN(getQueueFamProps, vkGetPhysicalDeviceQueueFamilyProperties);
        INST_FN(enumDevExts, vkEnumerateDeviceExtensionProperties);
        INST_FN(getCoopMatProps, vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR);
        INST_FN(createDevice, vkCreateDevice);
        INST_FN(getDevProc, vkGetDeviceProcAddr);
#undef INST_FN
        return destroyInstance && enumPhysDevs && getPhysProps2 && getPhysFeats2 &&
               getPhysMemProps && getQueueFamProps && enumDevExts && createDevice && getDevProc;
    }

    bool loadDevice(VkDevice dev)
    {
#define DEV_FN(dst, name) dst = reinterpret_cast<PFN_##name>(getDevProc(dev, #name))
        DEV_FN(destroyDevice, vkDestroyDevice);
        DEV_FN(getDeviceQueue, vkGetDeviceQueue);
        DEV_FN(deviceWaitIdle, vkDeviceWaitIdle);
        DEV_FN(createShaderModule, vkCreateShaderModule);
        DEV_FN(destroyShaderModule, vkDestroyShaderModule);
        DEV_FN(createDsl, vkCreateDescriptorSetLayout);
        DEV_FN(destroyDsl, vkDestroyDescriptorSetLayout);
        DEV_FN(createPipeLayout, vkCreatePipelineLayout);
        DEV_FN(destroyPipeLayout, vkDestroyPipelineLayout);
        DEV_FN(createComputePipelines, vkCreateComputePipelines);
        DEV_FN(destroyPipeline, vkDestroyPipeline);
        DEV_FN(createCmdPool, vkCreateCommandPool);
        DEV_FN(destroyCmdPool, vkDestroyCommandPool);
        DEV_FN(resetCmdPool, vkResetCommandPool);
        DEV_FN(allocCmdBufs, vkAllocateCommandBuffers);
        DEV_FN(beginCmd, vkBeginCommandBuffer);
        DEV_FN(endCmd, vkEndCommandBuffer);
        DEV_FN(cmdBindPipeline, vkCmdBindPipeline);
        DEV_FN(cmdPushDesc, vkCmdPushDescriptorSetKHR);
        DEV_FN(cmdPushConstants, vkCmdPushConstants);
        DEV_FN(cmdDispatch, vkCmdDispatch);
        DEV_FN(cmdBarrier2, vkCmdPipelineBarrier2);
        DEV_FN(cmdCopyBufToImg, vkCmdCopyBufferToImage);
        DEV_FN(cmdCopyImgToBuf, vkCmdCopyImageToBuffer);
        DEV_FN(cmdCopyBuf, vkCmdCopyBuffer);
        DEV_FN(cmdResetQueryPool, vkCmdResetQueryPool);
        DEV_FN(cmdWriteTimestamp, vkCmdWriteTimestamp);
        DEV_FN(createQueryPool, vkCreateQueryPool);
        DEV_FN(destroyQueryPool, vkDestroyQueryPool);
        DEV_FN(getQueryPoolResults, vkGetQueryPoolResults);
        DEV_FN(queueSubmit2, vkQueueSubmit2);
        DEV_FN(createFence, vkCreateFence);
        DEV_FN(destroyFence, vkDestroyFence);
        DEV_FN(resetFences, vkResetFences);
        DEV_FN(waitForFences, vkWaitForFences);
        DEV_FN(createBuffer, vkCreateBuffer);
        DEV_FN(destroyBuffer, vkDestroyBuffer);
        DEV_FN(getBufMemReq, vkGetBufferMemoryRequirements);
        DEV_FN(bindBufMem, vkBindBufferMemory);
        DEV_FN(createImage, vkCreateImage);
        DEV_FN(destroyImage, vkDestroyImage);
        DEV_FN(getImgMemReq, vkGetImageMemoryRequirements);
        DEV_FN(bindImgMem, vkBindImageMemory);
        DEV_FN(createImageView, vkCreateImageView);
        DEV_FN(destroyImageView, vkDestroyImageView);
        DEV_FN(allocMem, vkAllocateMemory);
        DEV_FN(freeMem, vkFreeMemory);
        DEV_FN(mapMem, vkMapMemory);
        DEV_FN(unmapMem, vkUnmapMemory);
        DEV_FN(getExecProps, vkGetPipelineExecutablePropertiesKHR);
        DEV_FN(getExecStats, vkGetPipelineExecutableStatisticsKHR);
#undef DEV_FN
        return destroyDevice && getDeviceQueue && createShaderModule && createDsl && createPipeLayout &&
               createComputePipelines && createCmdPool && allocCmdBufs && beginCmd && endCmd &&
               cmdBindPipeline && cmdPushDesc && cmdPushConstants && cmdDispatch && cmdBarrier2 &&
               cmdCopyBufToImg && cmdCopyImgToBuf && cmdCopyBuf && cmdResetQueryPool && cmdWriteTimestamp &&
               createQueryPool && getQueryPoolResults && queueSubmit2 && createFence && waitForFences &&
               createBuffer && createImage && createImageView && allocMem && mapMem;
    }
};

std::vector<uint32_t> LoadSpv(const std::filesystem::path& path)
{
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return {};
    const auto sz = f.tellg();
    if (sz <= 0 || (sz % 4) != 0) return {};
    std::vector<uint32_t> words(static_cast<size_t>(sz / 4));
    f.seekg(0);
    if (!f.read(reinterpret_cast<char*>(words.data()), sz)) return {};
    return words;
}

uint32_t FindMemType(const VkPhysicalDeviceMemoryProperties& mp, uint32_t bits, VkMemoryPropertyFlags req)
{
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
        if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & req) == req)
            return i;
    return UINT32_MAX;
}

bool HasExt(const std::vector<VkExtensionProperties>& exts, const char* name)
{
    for (const auto& e : exts)
        if (std::strcmp(e.extensionName, name) == 0)
            return true;
    return false;
}

struct BufObj
{
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkDeviceSize size = 0;

    void destroy(const VkApi& vk, VkDevice dev)
    {
        if (buf) vk.destroyBuffer(dev, buf, nullptr);
        if (mem) vk.freeMem(dev, mem, nullptr);
        buf = VK_NULL_HANDLE;
        mem = VK_NULL_HANDLE;
        size = 0;
    }
};

struct ImgObj
{
    VkImage img = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    uint32_t w = 0, h = 0, layers = 0;
    VkFormat format = VK_FORMAT_UNDEFINED;

    void destroy(const VkApi& vk, VkDevice dev)
    {
        if (view) vk.destroyImageView(dev, view, nullptr);
        if (img) vk.destroyImage(dev, img, nullptr);
        if (mem) vk.freeMem(dev, mem, nullptr);
        view = VK_NULL_HANDLE;
        img = VK_NULL_HANDLE;
        mem = VK_NULL_HANDLE;
    }
};

bool CreateBufferObj(const VkApi& vk, VkDevice dev, const VkPhysicalDeviceMemoryProperties& mp,
                     VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags props, BufObj& out)
{
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = size;
    bi.usage = usage;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vk.createBuffer(dev, &bi, nullptr, &out.buf) != VK_SUCCESS) return false;
    VkMemoryRequirements req{};
    vk.getBufMemReq(dev, out.buf, &req);
    uint32_t mt = FindMemType(mp, req.memoryTypeBits, props);
    if (mt == UINT32_MAX) mt = FindMemType(mp, req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
    if (mt == UINT32_MAX) { out.destroy(vk, dev); return false; }
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, req.size, mt};
    if (vk.allocMem(dev, &mai, nullptr, &out.mem) != VK_SUCCESS ||
        vk.bindBufMem(dev, out.buf, out.mem, 0) != VK_SUCCESS)
    {
        out.destroy(vk, dev);
        return false;
    }
    out.size = size;
    return true;
}

bool CreateImageObj(const VkApi& vk, VkDevice dev, const VkPhysicalDeviceMemoryProperties& mp,
                    uint32_t w, uint32_t h, uint32_t layers, VkFormat fmt, VkImageUsageFlags usage, ImgObj& out)
{
    VkImageCreateInfo ii{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ii.imageType = VK_IMAGE_TYPE_2D;
    ii.format = fmt;
    ii.extent = {w, h, 1};
    ii.mipLevels = 1;
    ii.arrayLayers = layers;
    ii.samples = VK_SAMPLE_COUNT_1_BIT;
    ii.tiling = VK_IMAGE_TILING_OPTIMAL;
    ii.usage = usage;
    ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (vk.createImage(dev, &ii, nullptr, &out.img) != VK_SUCCESS) return false;
    VkMemoryRequirements req{};
    vk.getImgMemReq(dev, out.img, &req);
    uint32_t mt = FindMemType(mp, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mt == UINT32_MAX) mt = FindMemType(mp, req.memoryTypeBits, 0);
    if (mt == UINT32_MAX) { out.destroy(vk, dev); return false; }
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, req.size, mt};
    if (vk.allocMem(dev, &mai, nullptr, &out.mem) != VK_SUCCESS ||
        vk.bindImgMem(dev, out.img, out.mem, 0) != VK_SUCCESS)
    {
        out.destroy(vk, dev);
        return false;
    }
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = out.img;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    vi.format = fmt;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, layers};
    if (vk.createImageView(dev, &vi, nullptr, &out.view) != VK_SUCCESS)
    {
        out.destroy(vk, dev);
        return false;
    }
    out.w = w; out.h = h; out.layers = layers; out.format = fmt;
    return true;
}

std::string QueryIsaShort(const VkApi& vk, VkDevice dev, VkPipeline pipe)
{
    if (!vk.getExecProps || !vk.getExecStats || !pipe) return "";
    VkPipelineInfoKHR pi{VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR, nullptr, pipe};
    uint32_t nExec = 0;
    if (vk.getExecProps(dev, &pi, &nExec, nullptr) != VK_SUCCESS || nExec == 0) return "";
    std::vector<VkPipelineExecutablePropertiesKHR> execs(nExec, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR});
    if (vk.getExecProps(dev, &pi, &nExec, execs.data()) != VK_SUCCESS) return "";

    VkPipelineExecutableInfoKHR ei{VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR, nullptr, pipe, 0};
    uint32_t nStats = 0;
    if (vk.getExecStats(dev, &ei, &nStats, nullptr) != VK_SUCCESS || nStats == 0) return "";
    std::vector<VkPipelineExecutableStatisticKHR> stats(nStats, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR});
    if (vk.getExecStats(dev, &ei, &nStats, stats.data()) != VK_SUCCESS) return "";

    int64_t vgpr = -1, sgpr = -1, lds = -1;
    for (const auto& s : stats)
    {
        const int64_t val = (s.format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR)
            ? static_cast<int64_t>(s.value.u64)
            : ((s.format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR) ? s.value.i64 : -1);
        if (std::strstr(s.name, "Vgpr") || std::strstr(s.name, "VGPR")) vgpr = val;
        else if (std::strstr(s.name, "Sgpr") || std::strstr(s.name, "SGPR")) sgpr = val;
        else if (std::strstr(s.name, "ldsUsage") || std::strstr(s.name, "LDS")) lds = val;
    }
    char buf[96]{};
    std::snprintf(buf, sizeof(buf), "w%u V=%lld S=%lld LDS=%lld",
        execs[0].subgroupSize, (long long)vgpr, (long long)sgpr, (long long)lds);
    return buf;
}

enum class MatCLayout { Unknown, Gfx11Reg, Gfx12Reg };

MatCLayout RunMatCProbe(const VkApi& vk, VkDevice dev, VkQueue queue, uint32_t qFam,
                        const VkPhysicalDeviceMemoryProperties& mp, bool reqSubgroup,
                        const std::filesystem::path& probePath)
{
    const auto spv = LoadSpv(probePath);
    if (spv.empty()) return MatCLayout::Unknown;

    VkShaderModule sm = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VkPipeline pipe = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    BufObj buf{};
    MatCLayout layout = MatCLayout::Unknown;

    constexpr VkDeviceSize kBytes = 257u * sizeof(int32_t);
    VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, spv.size() * 4, spv.data()};
    VkDescriptorSetLayoutBinding b{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo dsli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr,
        VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR, 1, &b};
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pli.setLayoutCount = 1;
    VkCommandPoolCreateInfo pooli{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, 0, qFam};

    bool ok = (vk.createShaderModule(dev, &smi, nullptr, &sm) == VK_SUCCESS) &&
              (vk.createDsl(dev, &dsli, nullptr, &dsl) == VK_SUCCESS);
    pli.pSetLayouts = &dsl;
    ok = ok && (vk.createPipeLayout(dev, &pli, nullptr, &pl) == VK_SUCCESS);

    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo subReq{
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, nullptr, 32u};
    VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpi.stage = {
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        reqSubgroup ? &subReq : nullptr,
        reqSubgroup ? VkPipelineShaderStageCreateFlags(VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT) : 0u,
        VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", nullptr
    };
    cpi.layout = pl;
    ok = ok && (vk.createComputePipelines(dev, VK_NULL_HANDLE, 1, &cpi, nullptr, &pipe) == VK_SUCCESS);
    ok = ok && (vk.createCmdPool(dev, &pooli, nullptr, &pool) == VK_SUCCESS);
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    ok = ok && (vk.allocCmdBufs(dev, &cbai, &cmd) == VK_SUCCESS);
    ok = ok && CreateBufferObj(vk, dev, mp, kBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                               VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, buf);
    VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    ok = ok && (vk.createFence(dev, &fi, nullptr, &fence) == VK_SUCCESS);

    if (ok)
    {
        void* ptr = nullptr;
        if (vk.mapMem(dev, buf.mem, 0, kBytes, 0, &ptr) == VK_SUCCESS && ptr)
        {
            std::memset(ptr, 0xFF, static_cast<size_t>(kBytes));
            vk.unmapMem(dev, buf.mem);
        }
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
        vk.beginCmd(cmd, &bi);
        vk.cmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        VkDescriptorBufferInfo dbi{buf.buf, 0, kBytes};
        VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w.dstBinding = 0; w.descriptorCount = 1; w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w.pBufferInfo = &dbi;
        vk.cmdPushDesc(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &w);
        vk.cmdDispatch(cmd, 1, 1, 1);
        vk.endCmd(cmd);
        VkCommandBufferSubmitInfo cbs{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, cmd, 0};
        VkSubmitInfo2 sub{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
        sub.commandBufferInfoCount = 1; sub.pCommandBufferInfos = &cbs;
        if (vk.queueSubmit2(queue, 1, &sub, fence) == VK_SUCCESS &&
            vk.waitForFences(dev, 1, &fence, VK_TRUE, 2'000'000'000ull) == VK_SUCCESS &&
            vk.mapMem(dev, buf.mem, 0, kBytes, 0, &ptr) == VK_SUCCESS && ptr)
        {
            int32_t vals[257]{};
            std::memcpy(vals, ptr, sizeof(vals));
            vk.unmapMem(dev, buf.mem);
            uint32_t m11 = 0, m12 = 0;
            for (uint32_t lane = 0; lane < 32u; ++lane)
            {
                const uint32_t g = lane >> 4u, p = lane & 15u;
                for (uint32_t i = 0; i < 8u; ++i)
                {
                    if (vals[lane * 8u + i] == static_cast<int32_t>((g + i * 2u) * 16u + p)) ++m11;
                    if (vals[lane * 8u + i] == static_cast<int32_t>((g * 8u + i) * 16u + p)) ++m12;
                }
            }
            if (vals[256] == 8 && m11 == 256u) layout = MatCLayout::Gfx11Reg;
            else if (vals[256] == 8 && m12 == 256u) layout = MatCLayout::Gfx12Reg;
        }
    }

    if (fence) vk.destroyFence(dev, fence, nullptr);
    buf.destroy(vk, dev);
    if (pool) vk.destroyCmdPool(dev, pool, nullptr);
    if (pipe) vk.destroyPipeline(dev, pipe, nullptr);
    if (pl) vk.destroyPipeLayout(dev, pl, nullptr);
    if (dsl) vk.destroyDsl(dev, dsl, nullptr);
    if (sm) vk.destroyShaderModule(dev, sm, nullptr);
    return layout;
}

struct BenchVariantResult
{
    bool ok = false;
    double medianUs = 0.0;
    double p10Us = 0.0;
    double p90Us = 0.0;
    std::string label;
    std::string isa;
};

struct LayerBenchResources
{
    ImgObj inputImg{};
    ImgObj skipImg{};
    ImgObj outputImg{};
    BufObj weightsBuf{};
    BufObj scaleBuf{};
    BufObj biasBuf{};
    uint32_t outW = 0, outH = 0, outLayers = 0;
    uint32_t pcWords[12]{};
    uint32_t pcBytes = 16;

    void destroy(const VkApi& vk, VkDevice dev)
    {
        inputImg.destroy(vk, dev);
        skipImg.destroy(vk, dev);
        outputImg.destroy(vk, dev);
        weightsBuf.destroy(vk, dev);
        scaleBuf.destroy(vk, dev);
        biasBuf.destroy(vk, dev);
    }
};

bool BuildLayerResources(const VkApi& vk, VkDevice dev, VkQueue queue, VkCommandPool pool, VkFence fence,
                         const VkPhysicalDeviceMemoryProperties& mp, const LayerSpec& L,
                         uint32_t resW, uint32_t resH, LayerBenchResources& r)
{
    const uint32_t outW = std::max(16u, resW / L.scaleDiv);
    const uint32_t outH = std::max(16u, resH / L.scaleDiv);
    const uint32_t inW = (L.family == 0 && L.pool) ? (outW * 2u) : (L.family == 1 ? std::max(8u, outW / 2u) : outW);
    const uint32_t inH = (L.family == 0 && L.pool) ? (outH * 2u) : (L.family == 1 ? std::max(8u, outH / 2u) : (outH + 2u));
    const uint32_t dstH = (L.family == 2) ? (outH + 2u) : outH;

    const uint32_t inSlices = std::max(1u, (L.inCh + 15u) / 16u);
    const uint32_t outSlices = L.outRg32 ? std::max(1u, (L.outCh + 7u) / 8u) : std::max(1u, (L.outCh + 15u) / 16u);
    const VkFormat outFmt = L.outRg32 ? VK_FORMAT_R32G32_UINT : VK_FORMAT_R32G32B32A32_UINT;

    r.outW = outW;
    r.outH = dstH;
    r.outLayers = outSlices;

    std::memset(r.pcWords, 0, sizeof(r.pcWords));
    if (L.family == 0)
    {
        r.pcBytes = 16;
    }
    else if (L.family == 1)
    {
        r.pcBytes = 16;
        r.pcWords[0] = outW;
        r.pcWords[1] = outH;
    }
    else
    {
        r.pcBytes = 48;
        r.pcWords[2] = outW;
        r.pcWords[3] = outH;
        r.pcWords[4] = outW;
        r.pcWords[5] = outH;
        r.pcWords[9] = 1024u;
        r.pcWords[10] = (10u) | (10u << 8u);
    }

    if (!CreateImageObj(vk, dev, mp, inW, inH, inSlices, VK_FORMAT_R32G32B32A32_UINT,
                        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, r.inputImg))
        return false;

    if (L.family == 1)
    {
        if (!CreateImageObj(vk, dev, mp, outW, outH, inSlices, VK_FORMAT_R32G32B32A32_UINT,
                            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, r.skipImg))
            return false;
    }

    if (!CreateImageObj(vk, dev, mp, outW, dstH, outSlices, outFmt,
                        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                        r.outputImg))
        return false;

    // Generous weight/scale/bias buffer sizes covering all 9-tap 3x3 INT8 layouts (aligned to 16 bytes)
    const VkDeviceSize weightBytes = std::max<VkDeviceSize>(65536u, VkDeviceSize(L.inCh) * L.outCh * 16u);
    const VkDeviceSize paramBytes = std::max<VkDeviceSize>(4096u, VkDeviceSize(L.outCh) * 16u);

    if (!CreateBufferObj(vk, dev, mp, weightBytes,
                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, r.weightsBuf) ||
        !CreateBufferObj(vk, dev, mp, paramBytes,
                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, r.scaleBuf) ||
        !CreateBufferObj(vk, dev, mp, paramBytes,
                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, r.biasBuf))
        return false;

    // Seed deterministic non-zero data via staging buffer (avoids NaN/denorm paths and enables bit-exact check)
    const VkDeviceSize inBytes = VkDeviceSize(inW) * inH * inSlices * 16u;
    const VkDeviceSize skipBytes = (L.family == 1) ? (VkDeviceSize(outW) * outH * inSlices * 16u) : 0u;
    const VkDeviceSize stageBytes = std::max({inBytes, skipBytes, weightBytes, paramBytes});

    BufObj stage{};
    if (!CreateBufferObj(vk, dev, mp, stageBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, stage))
        return false;

    auto uploadBuf = [&](const BufObj& dst, const void* srcData, VkDeviceSize bytes) -> bool {
        void* p = nullptr;
        if (vk.mapMem(dev, stage.mem, 0, bytes, 0, &p) != VK_SUCCESS || !p) return false;
        std::memcpy(p, srcData, static_cast<size_t>(bytes));
        vk.unmapMem(dev, stage.mem);

        VkCommandBuffer cmd = VK_NULL_HANDLE;
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
        if (vk.allocCmdBufs(dev, &ai, &cmd) != VK_SUCCESS) return false;
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
        vk.beginCmd(cmd, &bi);
        VkBufferCopy reg{0, 0, bytes};
        vk.cmdCopyBuf(cmd, stage.buf, dst.buf, 1, &reg);
        vk.endCmd(cmd);
        vk.resetFences(dev, 1, &fence);
        VkCommandBufferSubmitInfo cbs{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, cmd, 0};
        VkSubmitInfo2 sub{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
        sub.commandBufferInfoCount = 1; sub.pCommandBufferInfos = &cbs;
        bool ok = (vk.queueSubmit2(queue, 1, &sub, fence) == VK_SUCCESS) &&
                  (vk.waitForFences(dev, 1, &fence, VK_TRUE, 5'000'000'000ull) == VK_SUCCESS);
        vk.resetCmdPool(dev, pool, 0);
        return ok;
    };

    auto uploadImg = [&](const ImgObj& dst, VkImageLayout finalLayout, bool seedData) -> bool {
        const VkDeviceSize bytes = VkDeviceSize(dst.w) * dst.h * dst.layers * (dst.format == VK_FORMAT_R32G32_UINT ? 8u : 16u);
        if (seedData)
        {
            void* p = nullptr;
            if (vk.mapMem(dev, stage.mem, 0, bytes, 0, &p) != VK_SUCCESS || !p) return false;
            auto* u = static_cast<uint8_t*>(p);
            for (size_t i = 0; i < static_cast<size_t>(bytes); ++i)
                u[i] = static_cast<uint8_t>((i * 37u + 13u) & 0x3Fu);
            vk.unmapMem(dev, stage.mem);
        }
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
        if (vk.allocCmdBufs(dev, &ai, &cmd) != VK_SUCCESS) return false;
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
        vk.beginCmd(cmd, &bi);

        VkImageMemoryBarrier2 b1{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        b1.srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
        b1.dstStageMask = seedData ? VK_PIPELINE_STAGE_2_TRANSFER_BIT : VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        b1.dstAccessMask = seedData ? VK_ACCESS_2_TRANSFER_WRITE_BIT : VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        b1.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b1.newLayout = seedData ? VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL : finalLayout;
        b1.image = dst.img;
        b1.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, dst.layers};
        VkDependencyInfo dep1{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep1.imageMemoryBarrierCount = 1; dep1.pImageMemoryBarriers = &b1;
        vk.cmdBarrier2(cmd, &dep1);

        if (seedData)
        {
            VkBufferImageCopy bic{};
            bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, dst.layers};
            bic.imageExtent = {dst.w, dst.h, 1};
            vk.cmdCopyBufToImg(cmd, stage.buf, dst.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bic);

            VkImageMemoryBarrier2 b2{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
            b2.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            b2.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            b2.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            b2.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
            b2.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            b2.newLayout = finalLayout;
            b2.image = dst.img;
            b2.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, dst.layers};
            VkDependencyInfo dep2{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            dep2.imageMemoryBarrierCount = 1; dep2.pImageMemoryBarriers = &b2;
            vk.cmdBarrier2(cmd, &dep2);
        }

        vk.endCmd(cmd);
        vk.resetFences(dev, 1, &fence);
        VkCommandBufferSubmitInfo cbs{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, cmd, 0};
        VkSubmitInfo2 sub{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
        sub.commandBufferInfoCount = 1; sub.pCommandBufferInfos = &cbs;
        bool ok = (vk.queueSubmit2(queue, 1, &sub, fence) == VK_SUCCESS) &&
                  (vk.waitForFences(dev, 1, &fence, VK_TRUE, 5'000'000'000ull) == VK_SUCCESS);
        vk.resetCmdPool(dev, pool, 0);
        return ok;
    };

    std::vector<uint8_t> wData(static_cast<size_t>(weightBytes));
    for (size_t i = 0; i < wData.size(); ++i)
        wData[i] = static_cast<uint8_t>(static_cast<int8_t>((int(i * 19u + 7u) % 15) - 7));

    std::vector<uint32_t> sData(static_cast<size_t>(paramBytes / 4));
    std::vector<uint32_t> bData(static_cast<size_t>(paramBytes / 4));
    if (L.family == 2)
    {
        for (size_t i = 0; i < sData.size(); ++i) { sData[i] = 0u; bData[i] = 1024u; }
    }
    else
    {
        const float sc = 0.01f;
        const float bi = 0.25f;
        uint32_t scBits = 0, biBits = 0;
        std::memcpy(&scBits, &sc, 4);
        std::memcpy(&biBits, &bi, 4);
        std::fill(sData.begin(), sData.end(), scBits);
        std::fill(bData.begin(), bData.end(), biBits);
    }

    bool ok = uploadBuf(r.weightsBuf, wData.data(), weightBytes) &&
              uploadBuf(r.scaleBuf, sData.data(), paramBytes) &&
              uploadBuf(r.biasBuf, bData.data(), paramBytes) &&
              uploadImg(r.inputImg, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, true) &&
              uploadImg(r.outputImg, VK_IMAGE_LAYOUT_GENERAL, false);
    if (ok && L.family == 1)
        ok = uploadImg(r.skipImg, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, true);

    stage.destroy(vk, dev);
    return ok;
}

bool ReadbackOutput(const VkApi& vk, VkDevice dev, VkQueue queue, VkCommandPool pool, VkFence fence,
                    const VkPhysicalDeviceMemoryProperties& mp, const ImgObj& img, std::vector<uint32_t>& outWords)
{
    const VkDeviceSize bytes = VkDeviceSize(img.w) * img.h * img.layers * (img.format == VK_FORMAT_R32G32_UINT ? 8u : 16u);
    BufObj stage{};
    if (!CreateBufferObj(vk, dev, mp, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, stage))
        return false;

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    bool ok = (vk.allocCmdBufs(dev, &ai, &cmd) == VK_SUCCESS);
    if (ok)
    {
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
        vk.beginCmd(cmd, &bi);

        VkImageMemoryBarrier2 b1{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        b1.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        b1.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        b1.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        b1.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
        b1.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        b1.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        b1.image = img.img;
        b1.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, img.layers};
        VkDependencyInfo dep1{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep1.imageMemoryBarrierCount = 1; dep1.pImageMemoryBarriers = &b1;
        vk.cmdBarrier2(cmd, &dep1);

        VkBufferImageCopy bic{};
        bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, img.layers};
        bic.imageExtent = {img.w, img.h, 1};
        vk.cmdCopyImgToBuf(cmd, img.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, stage.buf, 1, &bic);

        VkImageMemoryBarrier2 b2{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        b2.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        b2.srcAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
        b2.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        b2.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        b2.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        b2.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        b2.image = img.img;
        b2.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, img.layers};
        VkDependencyInfo dep2{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep2.imageMemoryBarrierCount = 1; dep2.pImageMemoryBarriers = &b2;
        vk.cmdBarrier2(cmd, &dep2);

        vk.endCmd(cmd);
        vk.resetFences(dev, 1, &fence);
        VkCommandBufferSubmitInfo cbs{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, cmd, 0};
        VkSubmitInfo2 sub{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
        sub.commandBufferInfoCount = 1; sub.pCommandBufferInfos = &cbs;
        ok = (vk.queueSubmit2(queue, 1, &sub, fence) == VK_SUCCESS) &&
             (vk.waitForFences(dev, 1, &fence, VK_TRUE, 5'000'000'000ull) == VK_SUCCESS);
        vk.resetCmdPool(dev, pool, 0);
    }

    if (ok)
    {
        void* p = nullptr;
        if (vk.mapMem(dev, stage.mem, 0, bytes, 0, &p) == VK_SUCCESS && p)
        {
            outWords.resize(static_cast<size_t>(bytes / 4));
            std::memcpy(outWords.data(), p, static_cast<size_t>(bytes));
            vk.unmapMem(dev, stage.mem);
        }
        else ok = false;
    }

    stage.destroy(vk, dev);
    return ok;
}

BenchVariantResult TimePipeline(const VkApi& vk, VkDevice dev, VkQueue queue, VkCommandPool pool, VkFence fence,
                                VkQueryPool qpool, double timestampPeriodNs,
                                VkPipelineLayout pl, VkPipeline pipe, const LayerSpec& L,
                                const LayerBenchResources& r, uint32_t gx, uint32_t gy, uint32_t gz,
                                uint32_t warmup, uint32_t iters, const std::string& label, bool captureIsa)
{
    BenchVariantResult out{};
    out.label = label;
    if (!pipe) return out;
    if (captureIsa) out.isa = QueryIsaShort(vk, dev, pipe);

    VkDescriptorImageInfo inInfo{VK_NULL_HANDLE, r.inputImg.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorBufferInfo wInfo{r.weightsBuf.buf, 0, r.weightsBuf.size};
    VkDescriptorBufferInfo sInfo{r.scaleBuf.buf, 0, r.scaleBuf.size};
    VkDescriptorBufferInfo bInfo{r.biasBuf.buf, 0, r.biasBuf.size};
    VkDescriptorImageInfo skipInfo{VK_NULL_HANDLE, r.skipImg.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo dstInfo{VK_NULL_HANDLE, r.outputImg.view, VK_IMAGE_LAYOUT_GENERAL};

    std::vector<VkWriteDescriptorSet> writes;
    auto addImg = [&](uint32_t binding, VkDescriptorType type, const VkDescriptorImageInfo* info) {
        VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w.dstBinding = binding; w.descriptorCount = 1; w.descriptorType = type; w.pImageInfo = info;
        writes.push_back(w);
    };
    auto addBuf = [&](uint32_t binding, const VkDescriptorBufferInfo* info) {
        VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w.dstBinding = binding; w.descriptorCount = 1; w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w.pBufferInfo = info;
        writes.push_back(w);
    };

    addImg(0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &inInfo);
    addBuf(1, &wInfo);
    addBuf(2, &sInfo);
    addBuf(3, &bInfo);
    if (L.family == 1) addImg(4, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &skipInfo);
    addImg(64, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &dstInfo);

    VkMemoryBarrier2 fullBarrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    fullBarrier.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    fullBarrier.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    fullBarrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    fullBarrier.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_READ_BIT;
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.memoryBarrierCount = 1; dep.pMemoryBarriers = &fullBarrier;

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    if (vk.allocCmdBufs(dev, &ai, &cmd) != VK_SUCCESS) return out;

    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
    vk.beginCmd(cmd, &bi);
    vk.cmdResetQueryPool(cmd, qpool, 0, iters * 2u);
    vk.cmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vk.cmdPushDesc(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, static_cast<uint32_t>(writes.size()), writes.data());
    vk.cmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, r.pcBytes, r.pcWords);

    for (uint32_t i = 0; i < warmup; ++i)
    {
        vk.cmdDispatch(cmd, gx, gy, gz);
        vk.cmdBarrier2(cmd, &dep);
    }

    for (uint32_t i = 0; i < iters; ++i)
    {
        vk.cmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool, i * 2u);
        vk.cmdDispatch(cmd, gx, gy, gz);
        vk.cmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, i * 2u + 1u);
        vk.cmdBarrier2(cmd, &dep);
    }
    vk.endCmd(cmd);

    vk.resetFences(dev, 1, &fence);
    VkCommandBufferSubmitInfo cbs{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, cmd, 0};
    VkSubmitInfo2 sub{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    sub.commandBufferInfoCount = 1; sub.pCommandBufferInfos = &cbs;
    if (vk.queueSubmit2(queue, 1, &sub, fence) != VK_SUCCESS ||
        vk.waitForFences(dev, 1, &fence, VK_TRUE, 15'000'000'000ull) != VK_SUCCESS)
    {
        vk.resetCmdPool(dev, pool, 0);
        return out;
    }

    std::vector<uint64_t> ts(iters * 2u, 0);
    if (vk.getQueryPoolResults(dev, qpool, 0, iters * 2u, ts.size() * sizeof(uint64_t), ts.data(),
                               sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS)
    {
        std::vector<double> samples;
        samples.reserve(iters);
        for (uint32_t i = 0; i < iters; ++i)
        {
            if (ts[i * 2u + 1u] >= ts[i * 2u])
                samples.push_back(double(ts[i * 2u + 1u] - ts[i * 2u]) * timestampPeriodNs / 1000.0);
        }
        if (!samples.empty())
        {
            std::sort(samples.begin(), samples.end());
            out.medianUs = samples[samples.size() / 2];
            out.p10Us = samples[samples.size() / 10];
            out.p90Us = samples[(samples.size() * 9) / 10];
            out.ok = true;
        }
    }

    vk.resetCmdPool(dev, pool, 0);
    return out;
}

VkPipeline CreateLayerPipeline(const VkApi& vk, VkDevice dev, VkPipelineLayout pl,
                               const std::vector<uint32_t>& spv, bool isCoopMat, uint32_t localX,
                               bool reqSubgroup, bool captureStats)
{
    if (spv.empty()) return VK_NULL_HANDLE;
    VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, spv.size() * 4, spv.data()};
    VkShaderModule sm = VK_NULL_HANDLE;
    if (vk.createShaderModule(dev, &smi, nullptr, &sm) != VK_SUCCESS || !sm) return VK_NULL_HANDLE;

    const uint32_t specData[5] = {16u, 16u, 16u, 32u, localX};
    const VkSpecializationMapEntry specEntries[5] = {
        {0, 0 * sizeof(uint32_t), sizeof(uint32_t)},
        {1, 1 * sizeof(uint32_t), sizeof(uint32_t)},
        {2, 2 * sizeof(uint32_t), sizeof(uint32_t)},
        {3, 3 * sizeof(uint32_t), sizeof(uint32_t)},
        {4, 4 * sizeof(uint32_t), sizeof(uint32_t)},
    };
    VkSpecializationInfo spec{5, specEntries, sizeof(specData), specData};
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo subReq{
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, nullptr, 32u};

    VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpi.flags = captureStats ? VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR : 0u;
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = sm;
    cpi.stage.pName = "main";
    if (isCoopMat)
    {
        cpi.stage.pSpecializationInfo = &spec;
        if (reqSubgroup)
        {
            cpi.stage.pNext = &subReq;
            cpi.stage.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
        }
    }
    cpi.layout = pl;

    VkPipeline pipe = VK_NULL_HANDLE;
    if (vk.createComputePipelines(dev, VK_NULL_HANDLE, 1, &cpi, nullptr, &pipe) != VK_SUCCESS)
        pipe = VK_NULL_HANDLE;

    vk.destroyShaderModule(dev, sm, nullptr);
    return pipe;
}

} // namespace

int main(int argc, char** argv)
{
    std::filesystem::path vkDir;
    uint32_t warmup = 8;
    uint32_t iters = 40;
    bool verifyParity = true;
    std::vector<Resolution> resolutions;

    for (int i = 1; i < argc; ++i)
    {
        std::string arg = argv[i];
        if (arg == "--iters" && i + 1 < argc) iters = static_cast<uint32_t>(std::max(1, std::atoi(argv[++i])));
        else if (arg == "--warmup" && i + 1 < argc) warmup = static_cast<uint32_t>(std::max(0, std::atoi(argv[++i])));
        else if (arg == "--no-verify") verifyParity = false;
        else if (arg == "--res" && i + 1 < argc)
        {
            std::string rs = argv[++i];
            if (rs == "1080p") resolutions.push_back({"1080p", 1920, 1080});
            else if (rs == "1440p") resolutions.push_back({"1440p", 2560, 1440});
            else if (rs == "4k" || rs == "4K") resolutions.push_back({"4K", 3840, 2160});
        }
        else if (!arg.empty() && arg[0] != '-' && vkDir.empty())
        {
            vkDir = arg;
        }
    }

    if (resolutions.empty())
    {
        for (const auto& r : kDefaultResolutions) resolutions.push_back(r);
    }

    if (vkDir.empty())
    {
        const std::filesystem::path exeDir = std::filesystem::path(argv[0]).parent_path();
        const std::filesystem::path candidates[] = {
            exeDir / "xefg_mfg_programs" / "vulkan",
            std::filesystem::current_path() / "xefg_mfg_programs" / "vulkan",
            std::filesystem::current_path() / "third_party" / "xefg_mfg_programs" / "vulkan",
        };
        for (const auto& c : candidates)
            if (std::filesystem::is_directory(c)) { vkDir = c; break; }
    }

    std::printf("=== XeFG RDNA 3 / RDNA 4 Offline Hybrid Benchmark (DP4a vs CoopMat WMMA) ===\n");
    std::printf("Vulkan programs dir: %s\n", vkDir.empty() ? "(not found)" : vkDir.string().c_str());
    std::printf("Iterations: warmup=%u, timed=%u, verify=%s\n\n", warmup, iters, verifyParity ? "on" : "off");

    if (vkDir.empty() || !std::filesystem::is_directory(vkDir))
    {
        std::printf("[ERROR] Could not find xefg_mfg_programs/vulkan directory.\n");
        return 1;
    }

    VkApi vk{};
    if (!vk.loadLoader())
    {
        std::printf("[ERROR] Failed to load Vulkan loader (vulkan-1.dll / libvulkan.so.1).\n");
        return 1;
    }

    VkApplicationInfo appInfo{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    appInfo.pApplicationName = "XeFG-RDNA3-Hybrid-Bench";
    appInfo.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &appInfo;

    VkInstance inst = VK_NULL_HANDLE;
    if (vk.createInstance(&ici, nullptr, &inst) != VK_SUCCESS || !vk.loadInstance(inst))
    {
        std::printf("[ERROR] vkCreateInstance (Vulkan 1.3) failed.\n");
        return 1;
    }

    uint32_t gpuCount = 0;
    vk.enumPhysDevs(inst, &gpuCount, nullptr);
    std::vector<VkPhysicalDevice> gpus(gpuCount);
    if (gpuCount > 0) vk.enumPhysDevs(inst, &gpuCount, gpus.data());

    if (gpus.empty())
    {
        std::printf("[ERROR] No Vulkan physical devices found.\n");
        vk.destroyInstance(inst, nullptr);
        return 1;
    }

    // Prefer discrete AMD GPU (vendor 0x1002), otherwise first discrete GPU, otherwise GPU #0
    VkPhysicalDevice phys = gpus[0];
    int bestScore = -1;
    for (auto g : gpus)
    {
        VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        vk.getPhysProps2(g, &p2);
        int score = (p2.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 10 : 1) +
                    (p2.properties.vendorID == 0x1002u ? 100 : 0);
        if (score > bestScore) { bestScore = score; phys = g; }
    }

    VkPhysicalDeviceDriverProperties drvProps{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
    VkPhysicalDeviceSubgroupSizeControlProperties subSizeProps{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES, &drvProps};
    VkPhysicalDeviceSubgroupProperties subProps{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES, &subSizeProps};
    VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &subProps};
    vk.getPhysProps2(phys, &p2);

    std::printf("GPU: %s (vendor=0x%04x, device=0x%04x, api=%u.%u.%u)\n",
        p2.properties.deviceName, p2.properties.vendorID, p2.properties.deviceID,
        VK_VERSION_MAJOR(p2.properties.apiVersion), VK_VERSION_MINOR(p2.properties.apiVersion),
        VK_VERSION_PATCH(p2.properties.apiVersion));
    std::printf("Driver: %s (%s)\n", drvProps.driverName, drvProps.driverInfo);
    std::printf("Timestamp period: %.2f ns | Subgroup: default=%u (range %u..%u)\n",
        p2.properties.limits.timestampPeriod, subProps.subgroupSize,
        subSizeProps.minSubgroupSize, subSizeProps.maxSubgroupSize);

    uint32_t extCount = 0;
    vk.enumDevExts(phys, nullptr, &extCount, nullptr);
    std::vector<VkExtensionProperties> exts(extCount);
    if (extCount) vk.enumDevExts(phys, nullptr, &extCount, exts.data());

    const bool hasCoopMat = HasExt(exts, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
    const bool hasPushDesc = HasExt(exts, VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME);
    const bool hasExecProps = HasExt(exts, VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME);
    const bool hasIntDot = HasExt(exts, VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME);
    std::printf("Extensions: coop_matrix=%d, push_descriptor=%d, exec_props=%d, integer_dot_product=%d\n",
        hasCoopMat ? 1 : 0, hasPushDesc ? 1 : 0, hasExecProps ? 1 : 0, hasIntDot ? 1 : 0);

    if (!hasPushDesc)
    {
        std::printf("[ERROR] VK_KHR_push_descriptor is required.\n");
        vk.destroyInstance(inst, nullptr);
        return 1;
    }

    bool hasS8_16x16x16 = false;
    if (hasCoopMat && vk.getCoopMatProps)
    {
        uint32_t cmCount = 0;
        vk.getCoopMatProps(phys, &cmCount, nullptr);
        std::vector<VkCooperativeMatrixPropertiesKHR> cmProps(cmCount, {VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR});
        if (cmCount) vk.getCoopMatProps(phys, &cmCount, cmProps.data());
        for (const auto& m : cmProps)
        {
            if (m.scope == VK_SCOPE_SUBGROUP_KHR && !m.saturatingAccumulation &&
                m.AType == VK_COMPONENT_TYPE_SINT8_KHR && m.BType == VK_COMPONENT_TYPE_SINT8_KHR &&
                m.CType == VK_COMPONENT_TYPE_SINT32_KHR && m.ResultType == VK_COMPONENT_TYPE_SINT32_KHR &&
                m.MSize == 16u && m.NSize == 16u && m.KSize == 16u)
            {
                hasS8_16x16x16 = true;
            }
        }
    }
    std::printf("CoopMat SINT8->SINT32 16x16x16: %s\n", hasS8_16x16x16 ? "SUPPORTED" : "NOT SUPPORTED");

    // Pick compute-capable queue family with timestamp support
    uint32_t qfCount = 0;
    vk.getQueueFamProps(phys, &qfCount, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qfCount);
    vk.getQueueFamProps(phys, &qfCount, qfs.data());
    uint32_t qFam = UINT32_MAX;
    for (uint32_t i = 0; i < qfCount; ++i)
    {
        if ((qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && qfs[i].timestampValidBits > 0)
        {
            qFam = i;
            if (!(qfs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) break; // prefer async compute if available
        }
    }
    if (qFam == UINT32_MAX)
    {
        std::printf("[ERROR] No compute queue family with timestamp support.\n");
        vk.destroyInstance(inst, nullptr);
        return 1;
    }

    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &f13};
    VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &f12};
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR fCoop{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR, &f11};
    VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR fExec{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR, &fCoop};
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, hasExecProps ? (void*)&fExec : (hasCoopMat ? (void*)&fCoop : (void*)&f11)};
    vk.getPhysFeats2(phys, &f2);

    std::vector<const char*> enabledExts = {VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME};
    if (hasCoopMat && hasS8_16x16x16) enabledExts.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
    if (hasExecProps) enabledExts.push_back(VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME);

    VkPhysicalDeviceVulkan13Features en13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    en13.synchronization2 = VK_TRUE;
    en13.subgroupSizeControl = f13.subgroupSizeControl;
    en13.computeFullSubgroups = f13.computeFullSubgroups;
    en13.shaderIntegerDotProduct = f13.shaderIntegerDotProduct;

    VkPhysicalDeviceVulkan12Features en12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &en13};
    en12.vulkanMemoryModel = f12.vulkanMemoryModel;
    en12.vulkanMemoryModelDeviceScope = f12.vulkanMemoryModelDeviceScope;
    en12.shaderInt8 = f12.shaderInt8;
    en12.storageBuffer8BitAccess = f12.storageBuffer8BitAccess;
    en12.shaderFloat16 = f12.shaderFloat16;

    VkPhysicalDeviceVulkan11Features en11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &en12};
    en11.storageBuffer16BitAccess = f11.storageBuffer16BitAccess;

    void* featChain = &en11;
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR enCoop{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR, featChain};
    if (hasCoopMat && hasS8_16x16x16)
    {
        enCoop.cooperativeMatrix = VK_TRUE;
        featChain = &enCoop;
    }
    VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR enExec{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR, featChain};
    if (hasExecProps)
    {
        enExec.pipelineExecutableInfo = VK_TRUE;
        featChain = &enExec;
    }

    float qPrio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, qFam, 1, &qPrio};
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, featChain, 0, 1, &qci, 0, nullptr,
                           static_cast<uint32_t>(enabledExts.size()), enabledExts.data(), nullptr};

    VkDevice dev = VK_NULL_HANDLE;
    if (vk.createDevice(phys, &dci, nullptr, &dev) != VK_SUCCESS || !vk.loadDevice(dev))
    {
        std::printf("[ERROR] vkCreateDevice failed.\n");
        vk.destroyInstance(inst, nullptr);
        return 1;
    }

    VkQueue queue = VK_NULL_HANDLE;
    vk.getDeviceQueue(dev, qFam, 0, &queue);
    VkPhysicalDeviceMemoryProperties mp{};
    vk.getPhysMemProps(phys, &mp);

    const bool reqSubgroup = (en13.subgroupSizeControl == VK_TRUE && en13.computeFullSubgroups == VK_TRUE &&
                              subSizeProps.minSubgroupSize <= 32u && subSizeProps.maxSubgroupSize >= 32u);

    const auto coopDir = vkDir / "coopmat";
    MatCLayout matCLayout = MatCLayout::Unknown;
    if (hasCoopMat && hasS8_16x16x16)
    {
        matCLayout = RunMatCProbe(vk, dev, queue, qFam, mp, reqSubgroup, coopDir / "matc_probe_16x16x16.spv");
        std::printf("matC register layout probe: %s\n",
            matCLayout == MatCLayout::Gfx11Reg ? "radv_match (RDNA 3 / gfx11)" :
            (matCLayout == MatCLayout::Gfx12Reg ? "gfx12_match (RDNA 4 / gfx12)" : "unknown (using sAcc fallback)"));
    }

    const std::filesystem::path regDir =
        (matCLayout == MatCLayout::Gfx11Reg) ? (coopDir / "radv_reg") :
        ((matCLayout == MatCLayout::Gfx12Reg) ? (coopDir / "gfx12_reg") : std::filesystem::path{});
    const bool hasRegDir = !regDir.empty() && std::filesystem::is_directory(regDir);

    // Build shared descriptor set layouts & pipeline layouts for Pool/Flow (5 bindings) and Decoder (6 bindings)
    auto makeLayout = [&](bool hasSkip, uint32_t pcBytes, VkDescriptorSetLayout& dsl, VkPipelineLayout& pl) -> bool {
        std::vector<VkDescriptorSetLayoutBinding> binds = {
            {0,  VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {64, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        };
        if (hasSkip)
            binds.push_back({4, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
        VkDescriptorSetLayoutCreateInfo di{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr,
            VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR, static_cast<uint32_t>(binds.size()), binds.data()};
        if (vk.createDsl(dev, &di, nullptr, &dsl) != VK_SUCCESS) return false;
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, pcBytes};
        VkPipelineLayoutCreateInfo pi{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl, 1, &pcr};
        return vk.createPipeLayout(dev, &pi, nullptr, &pl) == VK_SUCCESS;
    };

    VkDescriptorSetLayout dslPool = VK_NULL_HANDLE, dslDec = VK_NULL_HANDLE, dslFlow = VK_NULL_HANDLE;
    VkPipelineLayout plPool = VK_NULL_HANDLE, plDec = VK_NULL_HANDLE, plFlow = VK_NULL_HANDLE;
    if (!makeLayout(false, 16, dslPool, plPool) ||
        !makeLayout(true,  16, dslDec,  plDec)  ||
        !makeLayout(false, 48, dslFlow, plFlow))
    {
        std::printf("[ERROR] Failed to create pipeline layouts.\n");
        vk.destroyDevice(dev, nullptr);
        vk.destroyInstance(inst, nullptr);
        return 1;
    }

    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandPoolCreateInfo pooli{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, qFam};
    vk.createCmdPool(dev, &pooli, nullptr, &pool);

    VkFence fence = VK_NULL_HANDLE;
    VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    vk.createFence(dev, &fi, nullptr, &fence);

    VkQueryPool qpool = VK_NULL_HANDLE;
    VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0, VK_QUERY_TYPE_TIMESTAMP, iters * 2u, 0};
    vk.createQueryPool(dev, &qpi, nullptr, &qpool);

    const double tsPeriod = double(p2.properties.limits.timestampPeriod);

    // Pre-create pipelines for all 17 layers: DP4a + CoopMat (reg128, reg256, sAcc128, sAcc256)
    struct LayerPipes
    {
        VkPipeline dp4a = VK_NULL_HANDLE;
        VkPipeline reg128 = VK_NULL_HANDLE;
        VkPipeline reg256 = VK_NULL_HANDLE;
        VkPipeline sacc128 = VK_NULL_HANDLE;
        VkPipeline sacc256 = VK_NULL_HANDLE;
    };
    std::array<LayerPipes, std::size(kLayers)> pipes{};
    for (size_t i = 0; i < std::size(kLayers); ++i)
    {
        const auto& L = kLayers[i];
        VkPipelineLayout pl = (L.family == 0) ? plPool : ((L.family == 1) ? plDec : plFlow);
        pipes[i].dp4a = CreateLayerPipeline(vk, dev, pl, LoadSpv(vkDir / L.dp4aSpv), false, 0, false, hasExecProps);
        if (hasCoopMat && hasS8_16x16x16)
        {
            const bool allow256 = (L.family != 2 && L.tileH >= 16u);
            if (hasRegDir)
            {
                const auto spvReg = LoadSpv(regDir / (std::string(L.kernel) + ".spv"));
                pipes[i].reg128 = CreateLayerPipeline(vk, dev, pl, spvReg, true, 128u, reqSubgroup, hasExecProps);
                if (allow256)
                    pipes[i].reg256 = CreateLayerPipeline(vk, dev, pl, spvReg, true, 256u, reqSubgroup, hasExecProps);
            }
            const auto spvSacc = LoadSpv(coopDir / (std::string(L.kernel) + ".spv"));
            pipes[i].sacc128 = CreateLayerPipeline(vk, dev, pl, spvSacc, true, 128u, reqSubgroup, hasExecProps);
            if (allow256)
                pipes[i].sacc256 = CreateLayerPipeline(vk, dev, pl, spvSacc, true, 256u, reqSubgroup, hasExecProps);
        }
    }

    for (size_t ri = 0; ri < resolutions.size(); ++ri)
    {
        const auto& res = resolutions[ri];
        const bool doVerify = verifyParity && (ri == 0);
        std::printf("\n=========================================================================================================\n");
        std::printf("Resolution: %s (%ux%u) | Median GPU time (us) over %u timed dispatches\n",
            res.name, res.w, res.h, iters);
        std::printf("=========================================================================================================\n");
        std::printf("%-9s %-14s %-4s | %9s | %9s %-9s | %7s | %-8s | %s\n",
            "Program", "Kernel", "Fam", "DP4a(us)", "Coop(us)", "Variant", "Ratio", "Winner",
            doVerify ? "Parity" : "ISA(best)");
        std::printf("---------------------------------------------------------------------------------------------------------\n");

        struct Totals { double perFrame = 0.0; double perPair = 0.0; };
        Totals totDp4a{}, totCoop{}, totHybrid{};
        std::vector<std::string> coopWinners, dp4aWinners;

        for (size_t i = 0; i < std::size(kLayers); ++i)
        {
            const auto& L = kLayers[i];
            VkPipelineLayout pl = (L.family == 0) ? plPool : ((L.family == 1) ? plDec : plFlow);
            const char* famStr = (L.family == 0) ? "Pool" : ((L.family == 1) ? "Dec" : "Flow");

            LayerBenchResources r{};
            if (!BuildLayerResources(vk, dev, queue, pool, fence, mp, L, res.w, res.h, r))
            {
                std::printf("%-9s %-14s %-4s | [RESOURCE ALLOC FAILED]\n", L.program, L.kernel, famStr);
                r.destroy(vk, dev);
                continue;
            }

            const uint32_t outW = std::max(16u, res.w / L.scaleDiv);
            const uint32_t outH = std::max(16u, res.h / L.scaleDiv);
            const uint32_t dp4aGx = (outW + L.intelW - 1u) / L.intelW;
            const uint32_t dp4aGy = (outH + L.intelH - 1u) / L.intelH;
            const uint32_t coopGx = (outW + L.tileW - 1u) / L.tileW;
            const uint32_t coopGy = (outH + L.tileH - 1u) / L.tileH;

            auto resDp4a = TimePipeline(vk, dev, queue, pool, fence, qpool, tsPeriod, pl, pipes[i].dp4a,
                                        L, r, dp4aGx, dp4aGy, L.groupsZ, warmup, iters, "dp4a", ri == 0);
            std::vector<uint32_t> dp4aOut;
            if (doVerify && resDp4a.ok)
                ReadbackOutput(vk, dev, queue, pool, fence, mp, r.outputImg, dp4aOut);

            BenchVariantResult bestCoop{};
            bestCoop.medianUs = std::numeric_limits<double>::infinity();
            VkPipeline bestCoopPipe = VK_NULL_HANDLE;

            auto tryCoop = [&](VkPipeline p, const char* lbl) {
                if (!p) return;
                auto resC = TimePipeline(vk, dev, queue, pool, fence, qpool, tsPeriod, pl, p,
                                         L, r, coopGx, coopGy, L.gridZ, warmup, iters, lbl, ri == 0);
                if (resC.ok && resC.medianUs < bestCoop.medianUs)
                {
                    bestCoop = resC;
                    bestCoopPipe = p;
                }
            };

            tryCoop(pipes[i].reg128,  "reg_128");
            tryCoop(pipes[i].reg256,  "reg_256");
            tryCoop(pipes[i].sacc128, "sAcc_128");
            tryCoop(pipes[i].sacc256, "sAcc_256");

            std::string parityStr = "-";
            if (doVerify && resDp4a.ok && bestCoop.ok && bestCoopPipe)
            {
                // Run bestCoop once and read back output to verify against DP4a
                TimePipeline(vk, dev, queue, pool, fence, qpool, tsPeriod, pl, bestCoopPipe,
                             L, r, coopGx, coopGy, L.gridZ, 0, 1, "verify", false);
                std::vector<uint32_t> coopOut;
                if (ReadbackOutput(vk, dev, queue, pool, fence, mp, r.outputImg, coopOut) &&
                    coopOut.size() == dp4aOut.size() && !dp4aOut.empty())
                {
                    size_t diffs = 0;
                    for (size_t k = 0; k < dp4aOut.size(); ++k)
                        if (dp4aOut[k] != coopOut[k]) ++diffs;
                    if (diffs == 0) parityStr = "EXACT";
                    else
                    {
                        char b[48]{};
                        std::snprintf(b, sizeof(b), "DIFF(%zu/%zu)", diffs, dp4aOut.size());
                        parityStr = b;
                    }
                }
            }

            const double dUs = resDp4a.ok ? resDp4a.medianUs : 0.0;
            const double cUs = bestCoop.ok ? bestCoop.medianUs : dUs;
            const double ratio = (bestCoop.ok && cUs > 0.0) ? (dUs / cUs) : 0.0;
            const bool coopWins = bestCoop.ok && resDp4a.ok && (cUs < dUs);
            const double hUs = coopWins ? cUs : dUs;

            if (L.perFrame) { totDp4a.perFrame += dUs; totCoop.perFrame += cUs; totHybrid.perFrame += hUs; }
            else            { totDp4a.perPair  += dUs; totCoop.perPair  += cUs; totHybrid.perPair  += hUs; }

            if (coopWins) coopWinners.push_back(std::string(L.program) + "(" + bestCoop.label + ")");
            else          dp4aWinners.push_back(L.program);

            std::printf("%-9s %-14s %-4s | %9.1f | %9.1f %-9s | %6.2fx | %-8s | %s\n",
                L.program, L.kernel, famStr,
                dUs, bestCoop.ok ? cUs : -1.0, bestCoop.ok ? bestCoop.label.c_str() : "n/a",
                ratio, coopWins ? "CoopMat" : "DP4a",
                doVerify ? parityStr.c_str() : (coopWins ? bestCoop.isa.c_str() : resDp4a.isa.c_str()));

            r.destroy(vk, dev);
        }

        std::printf("---------------------------------------------------------------------------------------------------------\n");
        for (int mult : {2, 3, 4})
        {
            const int gen = mult - 1;
            const double msDp4a   = (totDp4a.perPair   + gen * totDp4a.perFrame)   / 1000.0;
            const double msCoop   = (totCoop.perPair   + gen * totCoop.perFrame)   / 1000.0;
            const double msHybrid = (totHybrid.perPair + gen * totHybrid.perFrame) / 1000.0;
            const double gainVsDp4a = (msHybrid > 0.0) ? ((msDp4a - msHybrid) / msDp4a * 100.0) : 0.0;
            const double gainVsCoop = (msHybrid > 0.0) ? ((msCoop - msHybrid) / msCoop * 100.0) : 0.0;
            std::printf("Total %dx FG (%d gen/pair): All-DP4a = %6.3f ms | All-CoopMat = %6.3f ms | Hybrid = %6.3f ms (Hybrid %+.1f%% vs DP4a, %+.1f%% vs CoopMat)\n",
                mult, gen, msDp4a, msCoop, msHybrid, gainVsDp4a, gainVsCoop);
        }
        std::printf("Hybrid -> CoopMat (%zu layers):", coopWinners.size());
        for (const auto& s : coopWinners) std::printf(" %s", s.c_str());
        std::printf("\nHybrid -> DP4a    (%zu layers):", dp4aWinners.size());
        for (const auto& s : dp4aWinners) std::printf(" %s", s.c_str());
        std::printf("\n");
    }

    for (auto& lp : pipes)
    {
        if (lp.dp4a) vk.destroyPipeline(dev, lp.dp4a, nullptr);
        if (lp.reg128) vk.destroyPipeline(dev, lp.reg128, nullptr);
        if (lp.reg256) vk.destroyPipeline(dev, lp.reg256, nullptr);
        if (lp.sacc128) vk.destroyPipeline(dev, lp.sacc128, nullptr);
        if (lp.sacc256) vk.destroyPipeline(dev, lp.sacc256, nullptr);
    }
    vk.destroyQueryPool(dev, qpool, nullptr);
    vk.destroyFence(dev, fence, nullptr);
    vk.destroyCmdPool(dev, pool, nullptr);
    vk.destroyPipeLayout(dev, plPool, nullptr);
    vk.destroyPipeLayout(dev, plDec, nullptr);
    vk.destroyPipeLayout(dev, plFlow, nullptr);
    vk.destroyDsl(dev, dslPool, nullptr);
    vk.destroyDsl(dev, dslDec, nullptr);
    vk.destroyDsl(dev, dslFlow, nullptr);
    vk.destroyDevice(dev, nullptr);
    vk.destroyInstance(inst, nullptr);
    return 0;
}
