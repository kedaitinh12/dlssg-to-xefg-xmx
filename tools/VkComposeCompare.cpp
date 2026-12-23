// W1c Vulkan compare harness: compares stock 7423 -> 7475 against:
//   1. DeltaWarpMotion -> DeltaCompose (non-map path)
//   2. DeltaMotionMap -> DeltaWarpMap[Hdr] -> DeltaComposeMapRounded (map rounded path; bit-exact on llvmpipe)
//   3. DeltaComposeMap (unrounded map path; --max-diff 1 default on llvmpipe, --max-diff 4 on RDNA 2)
//   4. DeltaComposeQuads vs DeltaComposeMap (exact 0 diff when quads allowed)
// Also runs two consecutive generated frames sharing the motion map in a single command buffer (W1c-B §8).
//
// Build (Linux):
//   g++ -std=c++20 -O2 -I src tools/VkComposeCompare.cpp -lvulkan -o VkComposeCompare
// Run:
//   ./VkComposeCompare third_party/xefg_mfg_programs/vulkan third_party/delta_fg [--max-diff 1] [--full-res] [--no-validation]

#include "vulkan/VulkanPolicy.h"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace
{

uint32_t FloatBits(float f)
{
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

uint16_t FloatToHalf(float f)
{
    uint32_t x = FloatBits(f);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = int32_t((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0)
    {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant = (mant | 0x800000u) >> (1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x1000u) >> 13));
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (uint32_t(exp) << 10) | ((mant + 0x1000u) >> 13));
}

uint32_t PackRgb10A2(float r, float g, float b, float a)
{
    auto q10 = [](float v) -> uint32_t {
        float c = std::clamp(v, 0.0f, 1.0f);
        return static_cast<uint32_t>(std::lround(c * 1023.0f)) & 0x3FFu;
    };
    auto q2 = [](float v) -> uint32_t {
        float c = std::clamp(v, 0.0f, 1.0f);
        return static_cast<uint32_t>(std::lround(c * 3.0f)) & 0x3u;
    };
    return q10(r) | (q10(g) << 10) | (q10(b) << 20) | (q2(a) << 30);
}

std::vector<uint32_t> LoadSpv(const std::string& path)
{
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) throw std::runtime_error("Failed to open SPIR-V: " + path);
    const auto sz = ifs.tellg();
    if (sz <= 0 || (sz % 4) != 0) throw std::runtime_error("Invalid SPIR-V size: " + path);
    ifs.seekg(0, std::ios::beg);
    std::vector<uint32_t> words(static_cast<size_t>(sz) / 4u);
    ifs.read(reinterpret_cast<char*>(words.data()), sz);
    return words;
}

void VkCheck(VkResult r, const char* what)
{
    if (r != VK_SUCCESS)
    {
        std::fprintf(stderr, "Vulkan error %d at %s\n", int(r), what);
        std::exit(2);
    }
}

struct ImgDiff
{
    uint32_t maxDiff = 0;
    uint64_t diffPixels = 0;
    uint64_t ge2Pixels = 0;
    uint64_t totalPixels = 0;
};

ImgDiff CompareRgb10A2(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b)
{
    ImgDiff d{};
    const size_t n = std::min(a.size(), b.size());
    d.totalPixels = n;
    for (size_t i = 0; i < n; ++i)
    {
        if (a[i] == b[i]) continue;
        const uint32_t va = a[i], vb = b[i];
        const uint32_t dr = (va & 0x3FFu) > (vb & 0x3FFu) ? (va & 0x3FFu) - (vb & 0x3FFu) : (vb & 0x3FFu) - (va & 0x3FFu);
        const uint32_t dg = ((va >> 10) & 0x3FFu) > ((vb >> 10) & 0x3FFu) ? ((va >> 10) & 0x3FFu) - ((vb >> 10) & 0x3FFu) : ((vb >> 10) & 0x3FFu) - ((va >> 10) & 0x3FFu);
        const uint32_t db = ((va >> 20) & 0x3FFu) > ((vb >> 20) & 0x3FFu) ? ((va >> 20) & 0x3FFu) - ((vb >> 20) & 0x3FFu) : ((vb >> 20) & 0x3FFu) - ((va >> 20) & 0x3FFu);
        const uint32_t da = (va >> 30) > (vb >> 30) ? (va >> 30) - (vb >> 30) : (vb >> 30) - (va >> 30);
        const uint32_t m = std::max({dr, dg, db, da});
        if (m > 0)
        {
            ++d.diffPixels;
            if (m >= 2u) ++d.ge2Pixels;
            if (m > d.maxDiff) d.maxDiff = m;
        }
    }
    return d;
}

uint64_t CompareU32Exact(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b)
{
    const size_t n = std::min(a.size(), b.size());
    uint64_t diffs = 0;
    for (size_t i = 0; i < n; ++i)
        if (a[i] != b[i]) ++diffs;
    return diffs;
}

struct NetDiff
{
    uint32_t maxByteDiff = 0;
    uint64_t diffWords = 0;
    uint64_t totalWords = 0;
};

NetDiff CompareU32Bytes(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b)
{
    NetDiff d{};
    const size_t n = std::min(a.size(), b.size());
    d.totalWords = n;
    for (size_t i = 0; i < n; ++i)
    {
        if (a[i] == b[i]) continue;
        ++d.diffWords;
        for (int shift = 0; shift < 32; shift += 8)
        {
            const uint32_t ba = (a[i] >> shift) & 0xFFu;
            const uint32_t bb = (b[i] >> shift) & 0xFFu;
            const uint32_t diff = ba > bb ? ba - bb : bb - ba;
            if (diff > d.maxByteDiff) d.maxByteDiff = diff;
        }
    }
    return d;
}

struct Buf
{
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
};

struct Img
{
    VkImage img = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    uint32_t w = 0, h = 0, layers = 1;
    VkFormat fmt = VK_FORMAT_UNDEFINED;
};

struct Pipe
{
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipe = VK_NULL_HANDLE;
};

struct SceneDesc
{
    const char* name;
    uint32_t seed;
    uint32_t W, H;
    uint32_t mW, mH;
    uint32_t hdr;
    float t;
    float holes;
    float amp;
    float jitX, jitY;
    uint32_t hudMode;
    uint32_t debugMark;
};

struct VkCtx
{
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t queueFamily = 0;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VkDescriptorPool descPool = VK_NULL_HANDLE;
    VkSampler warpSampler = VK_NULL_HANDLE;
    VkSampler mapSampler = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties memProps{};
    bool validationEnabled = false;

    uint32_t FindMemType(uint32_t bits) const
    {
        constexpr VkMemoryPropertyFlags want =
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i)
            if ((bits & (1u << i)) && ((memProps.memoryTypes[i].propertyFlags & want) == want))
                return i;
        throw std::runtime_error("No host-visible coherent memory type");
    }

    Buf CreateBuf(VkDeviceSize sz, VkBufferUsageFlags usage) const
    {
        Buf b{};
        b.size = sz;
        VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        ci.size = sz;
        ci.usage = usage | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VkCheck(vkCreateBuffer(device, &ci, nullptr, &b.buf), "vkCreateBuffer");
        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(device, b.buf, &mr);
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = mr.size;
        ai.memoryTypeIndex = FindMemType(mr.memoryTypeBits);
        VkCheck(vkAllocateMemory(device, &ai, nullptr, &b.mem), "vkAllocateMemory(buf)");
        VkCheck(vkBindBufferMemory(device, b.buf, b.mem, 0), "vkBindBufferMemory");
        return b;
    }

    void DestroyBuf(Buf& b) const
    {
        if (b.buf) vkDestroyBuffer(device, b.buf, nullptr);
        if (b.mem) vkFreeMemory(device, b.mem, nullptr);
        b = {};
    }

    void UploadBuf(const Buf& b, const void* data, size_t sz) const
    {
        void* p = nullptr;
        VkCheck(vkMapMemory(device, b.mem, 0, sz, 0, &p), "vkMapMemory");
        std::memcpy(p, data, sz);
        vkUnmapMemory(device, b.mem);
    }

    Img CreateImg(uint32_t w, uint32_t h, uint32_t layers, VkFormat fmt, VkImageUsageFlags usage, bool forceArrayView = false) const
    {
        Img im{};
        im.w = w; im.h = h; im.layers = layers; im.fmt = fmt;
        VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ci.imageType = VK_IMAGE_TYPE_2D;
        ci.format = fmt;
        ci.extent = {w, h, 1};
        ci.mipLevels = 1;
        ci.arrayLayers = layers;
        ci.samples = VK_SAMPLE_COUNT_1_BIT;
        ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        ci.usage = usage | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VkCheck(vkCreateImage(device, &ci, nullptr, &im.img), "vkCreateImage");
        VkMemoryRequirements mr{};
        vkGetImageMemoryRequirements(device, im.img, &mr);
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = mr.size;
        ai.memoryTypeIndex = FindMemType(mr.memoryTypeBits);
        VkCheck(vkAllocateMemory(device, &ai, nullptr, &im.mem), "vkAllocateMemory(img)");
        VkCheck(vkBindImageMemory(device, im.img, im.mem, 0), "vkBindImageMemory");

        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = im.img;
        vi.viewType = (layers > 1 || forceArrayView) ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
        vi.format = fmt;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, layers};
        VkCheck(vkCreateImageView(device, &vi, nullptr, &im.view), "vkCreateImageView");
        return im;
    }

    void DestroyImg(Img& im) const
    {
        if (im.view) vkDestroyImageView(device, im.view, nullptr);
        if (im.img) vkDestroyImage(device, im.img, nullptr);
        if (im.mem) vkFreeMemory(device, im.mem, nullptr);
        im = {};
    }

    template <class Fn>
    void Submit(const Fn& record) const
    {
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VkCheck(vkBeginCommandBuffer(cb, &bi), "vkBeginCommandBuffer");
        record(cb);
        VkCheck(vkEndCommandBuffer(cb), "vkEndCommandBuffer");
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        VkCheck(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE), "vkQueueSubmit");
        VkCheck(vkQueueWaitIdle(queue), "vkQueueWaitIdle");
    }

    void TransitionToGeneral(VkCommandBuffer cmd, const Img& im) const
    {
        VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        b.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        b.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_MEMORY_READ_BIT;
        b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        b.dstAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_MEMORY_READ_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.image = im.img;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, im.layers};
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep.imageMemoryBarrierCount = 1;
        dep.pImageMemoryBarriers = &b;
        vkCmdPipelineBarrier2(cmd, &dep);
    }

    static void ComputeBarrier(VkCommandBuffer cmd)
    {
        VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        mb.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
                           VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                           VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep.memoryBarrierCount = 1;
        dep.pMemoryBarriers = &mb;
        vkCmdPipelineBarrier2(cmd, &dep);
    }

    void UploadImg(const Img& im, const void* data, size_t sz) const
    {
        Buf stg = CreateBuf(sz, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        UploadBuf(stg, data, sz);
        Submit([&](VkCommandBuffer cmd) {
            TransitionToGeneral(cmd, im);
            VkBufferImageCopy r{};
            r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, im.layers};
            r.imageExtent = {im.w, im.h, 1};
            vkCmdCopyBufferToImage(cmd, stg.buf, im.img, VK_IMAGE_LAYOUT_GENERAL, 1, &r);
            VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
            mb.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            mb.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;
            VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            dep.memoryBarrierCount = 1;
            dep.pMemoryBarriers = &mb;
            vkCmdPipelineBarrier2(cmd, &dep);
        });
        DestroyBuf(stg);
    }

    std::vector<uint32_t> ReadbackImgU32(const Img& im, size_t u32Count) const
    {
        const size_t sz = u32Count * 4u;
        Buf stg = CreateBuf(sz, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        Submit([&](VkCommandBuffer cmd) {
            VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
            mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            mb.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
            mb.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            mb.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
            VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            dep.memoryBarrierCount = 1;
            dep.pMemoryBarriers = &mb;
            vkCmdPipelineBarrier2(cmd, &dep);
            VkBufferImageCopy r{};
            r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, im.layers};
            r.imageExtent = {im.w, im.h, 1};
            vkCmdCopyImageToBuffer(cmd, im.img, VK_IMAGE_LAYOUT_GENERAL, stg.buf, 1, &r);
        });
        std::vector<uint32_t> out(u32Count);
        void* p = nullptr;
        VkCheck(vkMapMemory(device, stg.mem, 0, sz, 0, &p), "vkMapMemory(readback)");
        std::memcpy(out.data(), p, sz);
        vkUnmapMemory(device, stg.mem);
        DestroyBuf(stg);
        return out;
    }

    Pipe CreatePipeline(const std::string& spvPath, const std::vector<VkDescriptorSetLayoutBinding>& bindings, uint32_t pushBytes) const
    {
        Pipe p{};
        VkDescriptorSetLayoutCreateInfo dci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dci.bindingCount = static_cast<uint32_t>(bindings.size());
        dci.pBindings = bindings.data();
        VkCheck(vkCreateDescriptorSetLayout(device, &dci, nullptr, &p.dsl), "vkCreateDescriptorSetLayout");

        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, pushBytes};
        VkPipelineLayoutCreateInfo lci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        lci.setLayoutCount = 1;
        lci.pSetLayouts = &p.dsl;
        lci.pushConstantRangeCount = pushBytes ? 1u : 0u;
        lci.pPushConstantRanges = pushBytes ? &pcr : nullptr;
        VkCheck(vkCreatePipelineLayout(device, &lci, nullptr, &p.layout), "vkCreatePipelineLayout");

        auto code = LoadSpv(spvPath);
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smci.codeSize = code.size() * 4u;
        smci.pCode = code.data();
        VkShaderModule mod = VK_NULL_HANDLE;
        VkCheck(vkCreateShaderModule(device, &smci, nullptr, &mod), "vkCreateShaderModule");

        VkComputePipelineCreateInfo pci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        pci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, mod, "main", nullptr};
        pci.layout = p.layout;
        VkCheck(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pci, nullptr, &p.pipe), "vkCreateComputePipelines");
        vkDestroyShaderModule(device, mod, nullptr);
        return p;
    }

    void DestroyPipe(Pipe& p) const
    {
        if (p.pipe) vkDestroyPipeline(device, p.pipe, nullptr);
        if (p.layout) vkDestroyPipelineLayout(device, p.layout, nullptr);
        if (p.dsl) vkDestroyDescriptorSetLayout(device, p.dsl, nullptr);
        p = {};
    }

    VkDescriptorSet AllocSet(VkDescriptorSetLayout dsl) const
    {
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = descPool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &dsl;
        VkDescriptorSet ds = VK_NULL_HANDLE;
        VkCheck(vkAllocateDescriptorSets(device, &ai, &ds), "vkAllocateDescriptorSets");
        return ds;
    }

    void Init(bool tryValidation)
    {
        uint32_t layerCount = 0;
        vkEnumerateInstanceLayerProperties(&layerCount, nullptr);
        std::vector<VkLayerProperties> layers(layerCount);
        vkEnumerateInstanceLayerProperties(&layerCount, layers.data());
        std::vector<const char*> enabledLayers;
        if (tryValidation)
        {
            for (const auto& l : layers)
            {
                if (std::strcmp(l.layerName, "VK_LAYER_KHRONOS_validation") == 0)
                {
                    enabledLayers.push_back("VK_LAYER_KHRONOS_validation");
                    validationEnabled = true;
                    break;
                }
            }
        }

        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ici.pApplicationInfo = &app;
        ici.enabledLayerCount = static_cast<uint32_t>(enabledLayers.size());
        ici.ppEnabledLayerNames = enabledLayers.empty() ? nullptr : enabledLayers.data();
        VkCheck(vkCreateInstance(&ici, nullptr, &instance), "vkCreateInstance");

        uint32_t pdCount = 0;
        vkEnumeratePhysicalDevices(instance, &pdCount, nullptr);
        if (pdCount == 0) throw std::runtime_error("No Vulkan physical device");
        std::vector<VkPhysicalDevice> pds(pdCount);
        vkEnumeratePhysicalDevices(instance, &pdCount, pds.data());
        phys = pds[0];

        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(phys, &props);
        std::printf("VkComposeCompare device: %s (vendor 0x%04x, device 0x%04x, api %u.%u.%u)\n",
                    props.deviceName, props.vendorID, props.deviceID,
                    VK_API_VERSION_MAJOR(props.apiVersion),
                    VK_API_VERSION_MINOR(props.apiVersion),
                    VK_API_VERSION_PATCH(props.apiVersion));
        if (validationEnabled)
            std::printf("VkComposeCompare validation layer: enabled (VK_LAYER_KHRONOS_validation)\n");
        else
            std::printf("VkComposeCompare validation layer: skipped (not installed)\n");

        vkGetPhysicalDeviceMemoryProperties(phys, &memProps);
        uint32_t qfCount = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &qfCount, nullptr);
        std::vector<VkQueueFamilyProperties> qfs(qfCount);
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &qfCount, qfs.data());
        for (uint32_t i = 0; i < qfCount; ++i)
            if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { queueFamily = i; break; }

        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qci.queueFamilyIndex = queueFamily;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;

        VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
        f13.synchronization2 = VK_TRUE;
        f13.shaderIntegerDotProduct = VK_TRUE;
        VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
        f12.pNext = &f13;
        f12.shaderFloat16 = VK_TRUE;
        f12.shaderInt8 = VK_TRUE;
        VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        f2.pNext = &f12;
        f2.features.shaderStorageImageExtendedFormats = VK_TRUE;
        f2.features.shaderStorageImageWriteWithoutFormat = VK_TRUE;

        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        dci.pNext = &f2;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        VkCheck(vkCreateDevice(phys, &dci, nullptr, &device), "vkCreateDevice");
        vkGetDeviceQueue(device, queueFamily, 0, &queue);

        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cpci.queueFamilyIndex = queueFamily;
        VkCheck(vkCreateCommandPool(device, &cpci, nullptr, &pool), "vkCreateCommandPool");

        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cbai.commandPool = pool;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        VkCheck(vkAllocateCommandBuffers(device, &cbai, &cb), "vkAllocateCommandBuffers");

        VkDescriptorPoolSize sizes[] = {
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 256},
            {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 256},
            {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1024},
            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 512},
            {VK_DESCRIPTOR_TYPE_SAMPLER, 128},
        };
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpci.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
        dpci.maxSets = 256;
        dpci.poolSizeCount = 5;
        dpci.pPoolSizes = sizes;
        VkCheck(vkCreateDescriptorPool(device, &dpci, nullptr, &descPool), "vkCreateDescriptorPool");

        VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        sci.magFilter = VK_FILTER_LINEAR;
        sci.minFilter = VK_FILTER_LINEAR;
        sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
        sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        sci.maxLod = VK_LOD_CLAMP_NONE;
        VkCheck(vkCreateSampler(device, &sci, nullptr, &warpSampler), "vkCreateSampler(warp)");

        sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE; // W1c-B §0.2: clamp all 3 axes
        VkCheck(vkCreateSampler(device, &sci, nullptr, &mapSampler), "vkCreateSampler(map)");
    }

    void Shutdown()
    {
        if (warpSampler) vkDestroySampler(device, warpSampler, nullptr);
        if (mapSampler) vkDestroySampler(device, mapSampler, nullptr);
        if (descPool) vkDestroyDescriptorPool(device, descPool, nullptr);
        if (pool) vkDestroyCommandPool(device, pool, nullptr);
        if (device) vkDestroyDevice(device, nullptr);
        if (instance) vkDestroyInstance(instance, nullptr);
    }
};

VkDescriptorSetLayoutBinding B(uint32_t binding, VkDescriptorType type)
{
    return {binding, type, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
}


static std::vector<uint32_t> ReadbackBufU32(const VkCtx& ctx, const Buf& b, size_t u32Count)
{
    std::vector<uint32_t> out(u32Count);
    void* ptr = nullptr;
    VkCheck(vkMapMemory(ctx.device, b.mem, 0, u32Count * 4u, 0, &ptr), "vkMapMemory(buf readback)");
    std::memcpy(out.data(), ptr, u32Count * 4u);
    vkUnmapMemory(ctx.device, b.mem);
    return out;
}

static int RunColumnSplatHarness(VkCtx& ctx, const std::string& stockDir, const std::string& deltaDir, const Pipe& pMotionMap)
{
    const std::vector<VkDescriptorSetLayoutBinding> bSplat = {
        B(0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE),
        B(1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE),
        B(64, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
    };
    const std::vector<VkDescriptorSetLayoutBinding> bMotionMap = {
        B(4, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE),
        B(5, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE),
        B(8, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
        B(95, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
        B(96, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
    };

    Pipe pStock7456 = ctx.CreatePipeline(stockDir + "/7456.spv", bSplat, 40);
    Pipe pStock7463 = ctx.CreatePipeline(stockDir + "/7463.spv", bSplat, 40);
    Pipe pColInv = ctx.CreatePipeline(deltaDir + "/DeltaSplatInverted.spv", bSplat, 40);
    Pipe pColStd = ctx.CreatePipeline(deltaDir + "/DeltaSplatStandard.spv", bSplat, 40);
    Pipe pMapCol = ctx.CreatePipeline(deltaDir + "/DeltaMotionMapColumns.spv", bMotionMap, 204);

    enum class VecMode : uint8_t {
        Still, PanInt, PanFrac, ZoomIn, ZoomOut, NoiseSmall, Noise900, Opposing, Special2Pct, AllNaN
    };
    struct ColScene {
        const char* name;
        uint32_t w, h;
        VecMode vec;
        float sx, sy;
        int32_t vx, vy, dx, dy;
        bool quantizedDepth;
        bool expectHoles;
    };

    const std::vector<ColScene> cases = {
        {"1205x678_opposing",   1205, 678, VecMode::Opposing,    1.0f,  1.0f,  0, 0, 0, 0, false, true},
        {"853x480_pan_frac",     853, 480, VecMode::PanFrac,     0.37f,-0.71f, 5, 3, 2, 7, true,  false},
        {"333x187_zoom_out",     333, 187, VecMode::ZoomOut,     1.0f,  1.0f,  0, 0, 0, 0, false, true},
        {"64x37_special_2pct",    64,  37, VecMode::Special2Pct, 0.37f,-0.71f, 3, 2, 4, 1, true,  true},
        {"17x9_noise900",         17,   9, VecMode::Noise900,    1.0f,  1.0f,  0, 0, 0, 0, false, true},
        {"9x7_still",              9,   7, VecMode::Still,       1.0f,  1.0f,  2, 1, 1, 3, true,  false},
        {"3x2_pan_int",            3,   2, VecMode::PanInt,      1.0f,  1.0f,  0, 0, 0, 0, false, false},
        {"17x1_zoom_in",          17,   1, VecMode::ZoomIn,      1.0f,  1.0f,  1, 0, 2, 0, false, false},
        {"1x17_noise_small",       1,  17, VecMode::NoiseSmall,  0.37f,-0.71f, 0, 1, 0, 2, true,  false},
        {"1920x1080_pan_frac",  1920,1080, VecMode::PanFrac,     0.37f,-0.71f, 0, 0, 0, 0, false, false},
        {"64x37_all_nan",         64,  37, VecMode::AllNaN,      1.0f,  1.0f,  0, 0, 0, 0, false, true},
    };

    auto hashU32 = [](uint32_t x) -> uint32_t {
        x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
        return x;
    };
    auto rand01 = [&](uint32_t seed) -> float {
        return float(hashU32(seed) & 0x00FFFFFFu) / float(0x01000000u);
    };

    int failures = 0;
    int totalRuns = 0;
    constexpr uint32_t kGuardU32 = 64u; // 256 bytes
    constexpr uint32_t kGuardVal = 0xA5A55A5Au;

    for (const auto& sc : cases)
    {
        const uint32_t W = sc.w, H = sc.h;
        const uint32_t texW = W + uint32_t(std::max(sc.vx, sc.dx)) + 4u;
        const uint32_t texH = H + uint32_t(std::max(sc.vy, sc.dy)) + 4u;

        std::vector<float> mvData(size_t(texW) * texH * 2u, 0.0f);
        std::vector<float> depData(size_t(texW) * texH, 0.5f);

        for (uint32_t y = 0; y < H; ++y)
        {
            for (uint32_t x = 0; x < W; ++x)
            {
                const uint32_t idx = y * W + x;
                const uint32_t s0 = idx * 3u + W * 17u + H * 31u;
                float vx = 0.0f, vy = 0.0f;
                switch (sc.vec)
                {
                case VecMode::Still: vx = 0.0f; vy = 0.0f; break;
                case VecMode::PanInt: vx = 2.0f; vy = -1.0f; break;
                case VecMode::PanFrac: vx = 3.35f; vy = -2.65f; break;
                case VecMode::ZoomIn:
                    vx = (float(x) - 0.5f * float(W)) * -0.15f;
                    vy = (float(y) - 0.5f * float(H)) * -0.15f;
                    break;
                case VecMode::ZoomOut:
                    vx = (float(x) - 0.5f * float(W)) * 1.35f;
                    vy = (float(y) - 0.5f * float(H)) * 1.35f;
                    break;
                case VecMode::NoiseSmall:
                    vx = (rand01(s0) - 0.5f) * 3.0f;
                    vy = (rand01(s0 + 1u) - 0.5f) * 3.0f;
                    break;
                case VecMode::Noise900:
                    vx = (rand01(s0) - 0.5f) * 1800.0f;
                    vy = (rand01(s0 + 1u) - 0.5f) * 1800.0f;
                    break;
                case VecMode::Opposing:
                    if (x > W / 4 && x < (3 * W) / 4 && y > H / 4 && y < (3 * H) / 4)
                    { vx = 14.25f; vy = -9.75f; }
                    else
                    { vx = -11.4f; vy = 7.6f; }
                    break;
                case VecMode::Special2Pct:
                {
                    const uint32_t r = hashU32(s0) % 100u;
                    if (r < 2u)
                    {
                        const uint32_t kind = hashU32(s0 + 7u) % 6u;
                        const float qnan = std::numeric_limits<float>::quiet_NaN();
                        const float inf = std::numeric_limits<float>::infinity();
                        if (kind == 0) { vx = qnan; vy = 1.0f; }
                        else if (kind == 1) { vx = inf; vy = -inf; }
                        else if (kind == 2) { vx = 60000.0f; vy = -60000.0f; }
                        else if (kind == 3) { vx = -0.0f; vy = 0.0f; }
                        else if (kind == 4) { vx = -1.0f; vy = -1.0f; }
                        else { vx = 65504.0f; vy = -65504.0f; }
                    }
                    else
                    {
                        vx = (rand01(s0) - 0.5f) * 24.0f;
                        vy = (rand01(s0 + 1u) - 0.5f) * 24.0f;
                    }
                    break;
                }
                case VecMode::AllNaN:
                    vx = std::numeric_limits<float>::quiet_NaN();
                    vy = std::numeric_limits<float>::quiet_NaN();
                    break;
                }
                const size_t mvPos = (size_t(y + uint32_t(sc.vy)) * texW + (x + uint32_t(sc.vx))) * 2u;
                mvData[mvPos + 0] = vx;
                mvData[mvPos + 1] = vy;

                float z = rand01(s0 + 2u);
                if (sc.quantizedDepth)
                    z = float(hashU32(s0 + 2u) % 4u) / 3.0f;
                const size_t dpPos = size_t(y + uint32_t(sc.dy)) * texW + (x + uint32_t(sc.dx));
                depData[dpPos] = z;
            }
        }

        Img imgMv = ctx.CreateImg(texW, texH, 1, VK_FORMAT_R32G32_SFLOAT, VK_IMAGE_USAGE_SAMPLED_BIT);
        Img imgDep = ctx.CreateImg(texW, texH, 1, VK_FORMAT_R32_SFLOAT, VK_IMAGE_USAGE_SAMPLED_BIT);
        ctx.UploadImg(imgMv, mvData.data(), mvData.size() * sizeof(float));
        ctx.UploadImg(imgDep, depData.data(), depData.size() * sizeof(float));

        const size_t stockU32 = size_t(W) * H * 2u;
        const size_t colU32 = size_t(W + 1u) * H * 2u;
        Buf bufA = ctx.CreateBuf(stockU32 * 4u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        Buf bufB = ctx.CreateBuf((colU32 + kGuardU32) * 4u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);

        const uint32_t mapW = W + 2u, mapH = H + 2u;
        Img map0A = ctx.CreateImg(mapW, mapH, 1, VK_FORMAT_R32_UINT, VK_IMAGE_USAGE_STORAGE_BIT);
        Img map1A = ctx.CreateImg(mapW, mapH, 1, VK_FORMAT_R32G32_UINT, VK_IMAGE_USAGE_STORAGE_BIT);
        Img map0B = ctx.CreateImg(mapW, mapH, 1, VK_FORMAT_R32_UINT, VK_IMAGE_USAGE_STORAGE_BIT);
        Img map1B = ctx.CreateImg(mapW, mapH, 1, VK_FORMAT_R32G32_UINT, VK_IMAGE_USAGE_STORAGE_BIT);

        struct SplatPush {
            uint32_t inW, inH, outW, outH;
            float sx, sy;
            int32_t vx, vy, dx, dy;
        } spc{W, H, W, H, sc.sx, sc.sy, sc.vx, sc.vy, sc.dx, sc.dy};

        uint32_t mapPc[51]{};
        mapPc[10] = FloatBits(1.0f / float(W)); mapPc[11] = FloatBits(1.0f / float(H)); // C[2].zw
        mapPc[12] = W; mapPc[13] = H; // C[3].xy = msz
        mapPc[16] = W; mapPc[17] = H; // C[4].xy = ssz
        mapPc[20] = FloatBits(sc.sx); mapPc[21] = FloatBits(sc.sy); // C[5].xy
        mapPc[26] = FloatBits(float(W)); mapPc[27] = FloatBits(float(H)); // C[6].zw
        mapPc[32] = static_cast<uint32_t>(sc.vx); mapPc[33] = static_cast<uint32_t>(sc.vy); // C[8].xy = mv org
        mapPc[34] = static_cast<uint32_t>(sc.dx); mapPc[35] = static_cast<uint32_t>(sc.dy); // C[8].zw = depth org

        for (int variant = 0; variant < 2; ++variant)
        {
            const bool standard = (variant == 1);
            const Pipe& pStock = standard ? pStock7463 : pStock7456;
            const Pipe& pCol = standard ? pColStd : pColInv;

            std::vector<uint32_t> initA(stockU32, 0u);
            std::vector<uint32_t> initB(colU32 + kGuardU32, 0u);
            for (size_t g = 0; g < kGuardU32; ++g) initB[colU32 + g] = kGuardVal;
            ctx.UploadBuf(bufA, initA.data(), initA.size() * 4u);
            ctx.UploadBuf(bufB, initB.data(), initB.size() * 4u);

            VkDescriptorSet dsStock = ctx.AllocSet(pStock.dsl);
            VkDescriptorSet dsCol = ctx.AllocSet(pCol.dsl);
            VkDescriptorSet dsMapA = ctx.AllocSet(pMotionMap.dsl);
            VkDescriptorSet dsMapB = ctx.AllocSet(pMapCol.dsl);

            VkDescriptorImageInfo iiMv{VK_NULL_HANDLE, imgMv.view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo iiDep{VK_NULL_HANDLE, imgDep.view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorBufferInfo biA{bufA.buf, 0, stockU32 * 4u};
            VkDescriptorBufferInfo biBCol{bufB.buf, 0, (colU32 + kGuardU32) * 4u};
            VkDescriptorBufferInfo biBMap{bufB.buf, 0, colU32 * 4u};
            VkDescriptorImageInfo iiM0A{VK_NULL_HANDLE, map0A.view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo iiM1A{VK_NULL_HANDLE, map1A.view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo iiM0B{VK_NULL_HANDLE, map0B.view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo iiM1B{VK_NULL_HANDLE, map1B.view, VK_IMAGE_LAYOUT_GENERAL};

            auto mkI = [](VkDescriptorSet ds, uint32_t b, VkDescriptorType t, const VkDescriptorImageInfo* p) {
                VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
                w.dstSet = ds; w.dstBinding = b; w.descriptorCount = 1; w.descriptorType = t; w.pImageInfo = p;
                return w;
            };
            auto mkB = [](VkDescriptorSet ds, uint32_t b, const VkDescriptorBufferInfo* p) {
                VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
                w.dstSet = ds; w.dstBinding = b; w.descriptorCount = 1; w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w.pBufferInfo = p;
                return w;
            };
            std::vector<VkWriteDescriptorSet> ws = {
                mkI(dsStock, 0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &iiMv),
                mkI(dsStock, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &iiDep),
                mkB(dsStock, 64, &biA),
                mkI(dsCol, 0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &iiMv),
                mkI(dsCol, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &iiDep),
                mkB(dsCol, 64, &biBCol),
                mkI(dsMapA, 4, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &iiMv),
                mkI(dsMapA, 5, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &iiDep),
                mkB(dsMapA, 8, &biA),
                mkI(dsMapA, 95, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iiM0A),
                mkI(dsMapA, 96, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iiM1A),
                mkI(dsMapB, 4, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &iiMv),
                mkI(dsMapB, 5, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &iiDep),
                mkB(dsMapB, 8, &biBMap),
                mkI(dsMapB, 95, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iiM0B),
                mkI(dsMapB, 96, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iiM1B),
            };
            vkUpdateDescriptorSets(ctx.device, static_cast<uint32_t>(ws.size()), ws.data(), 0, nullptr);

            ctx.Submit([&](VkCommandBuffer cmd) {
                ctx.TransitionToGeneral(cmd, map0A);
                ctx.TransitionToGeneral(cmd, map1A);
                ctx.TransitionToGeneral(cmd, map0B);
                ctx.TransitionToGeneral(cmd, map1B);
                VkClearColorValue zeroClear{};
                VkImageSubresourceRange sub{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                vkCmdClearColorImage(cmd, map0A.img, VK_IMAGE_LAYOUT_GENERAL, &zeroClear, 1, &sub);
                vkCmdClearColorImage(cmd, map1A.img, VK_IMAGE_LAYOUT_GENERAL, &zeroClear, 1, &sub);
                vkCmdClearColorImage(cmd, map0B.img, VK_IMAGE_LAYOUT_GENERAL, &zeroClear, 1, &sub);
                vkCmdClearColorImage(cmd, map1B.img, VK_IMAGE_LAYOUT_GENERAL, &zeroClear, 1, &sub);

                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pStock.pipe);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pStock.layout, 0, 1, &dsStock, 0, nullptr);
                vkCmdPushConstants(cmd, pStock.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 40, &spc);
                vkCmdDispatch(cmd, (W + 7u) / 8u, (H + 7u) / 8u, 1);

                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pCol.pipe);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pCol.layout, 0, 1, &dsCol, 0, nullptr);
                vkCmdPushConstants(cmd, pCol.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 40, &spc);
                vkCmdDispatch(cmd, (W + 15u) / 16u, (H + 7u) / 8u, 1);

                VkCtx::ComputeBarrier(cmd);

                // DeltaMotionMap: local_size 16x16, each thread covers 2x2 cells in [0..mapW-1, 0..mapH-1]
                const uint32_t mgx = (mapW + 15u) / 16u;
                const uint32_t mgy = (mapH + 15u) / 16u;

                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pMotionMap.pipe);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pMotionMap.layout, 0, 1, &dsMapA, 0, nullptr);
                vkCmdPushConstants(cmd, pMotionMap.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 204, mapPc);
                vkCmdDispatch(cmd, mgx, mgy, 1);

                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pMapCol.pipe);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pMapCol.layout, 0, 1, &dsMapB, 0, nullptr);
                vkCmdPushConstants(cmd, pMapCol.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 204, mapPc);
                vkCmdDispatch(cmd, mgx, mgy, 1);
            });

            const auto vecA = ReadbackBufU32(ctx, bufA, stockU32);
            const auto vecB = ReadbackBufU32(ctx, bufB, colU32 + kGuardU32);

            uint64_t splatDiff = 0;
            uint64_t nonZeroCells = 0;
            const size_t planeA = size_t(W) * H;
            const size_t planeB = size_t(W + 1u) * H;
            for (uint32_t y = 0; y < H; ++y)
            {
                for (uint32_t x = 0; x < W; ++x)
                {
                    const size_t ia = size_t(y) * W + x;
                    const size_t ib = size_t(y) * (W + 1u) + x;
                    const uint32_t ax = vecA[ia];
                    const uint32_t ay = vecA[planeA + ia];
                    const uint32_t bx = std::max(vecB[ib], vecB[ib + 1u]);
                    const uint32_t by = std::max(vecB[planeB + ib], vecB[planeB + ib + 1u]);
                    if (ax != bx) ++splatDiff;
                    if (ay != by) ++splatDiff;
                    if (ax != 0u) ++nonZeroCells;
                }
            }

            uint64_t guardDiff = 0;
            for (size_t g = 0; g < kGuardU32; ++g)
                if (vecB[colU32 + g] != kGuardVal) ++guardDiff;

            const auto m0A = ctx.ReadbackImgU32(map0A, size_t(mapW) * mapH);
            const auto m0B = ctx.ReadbackImgU32(map0B, size_t(mapW) * mapH);
            const auto m1A = ctx.ReadbackImgU32(map1A, size_t(mapW) * mapH * 2u);
            const auto m1B = ctx.ReadbackImgU32(map1B, size_t(mapW) * mapH * 2u);
            uint64_t map0Diff = 0, map1Diff = 0;
            for (size_t i = 0; i < m0A.size(); ++i)
                if (m0A[i] != m0B[i]) ++map0Diff;
            for (size_t i = 0; i < m1A.size(); ++i)
                if (m1A[i] != m1B[i]) ++map1Diff;

            const double nzPct = 100.0 * double(nonZeroCells) / double(std::max<size_t>(1, planeA));
            bool antiEmptyOk = true;
            if (sc.vec == VecMode::AllNaN)
                antiEmptyOk = (nonZeroCells == 0);
            else if (sc.vec == VecMode::Noise900)
                antiEmptyOk = (nonZeroCells < planeA);
            else
                antiEmptyOk = (nonZeroCells * 10u >= planeA) && (!sc.expectHoles || nonZeroCells < planeA);

            const bool ok = (splatDiff == 0) && (guardDiff == 0) && (map0Diff == 0) && (map1Diff == 0) && antiEmptyOk;
            if (!ok) ++failures;
            ++totalRuns;
            std::printf("column_splat %-18s [%s]: nz=%.1f%% splatDiff=%llu guardDiff=%llu map0Diff=%llu map1Diff=%llu %s\n",
                        sc.name, standard ? "4000B/std" : "4004B/inv", nzPct,
                        static_cast<unsigned long long>(splatDiff),
                        static_cast<unsigned long long>(guardDiff),
                        static_cast<unsigned long long>(map0Diff),
                        static_cast<unsigned long long>(map1Diff),
                        ok ? "OK" : "FAIL");
            vkResetDescriptorPool(ctx.device, ctx.descPool, 0);
        }

        ctx.DestroyImg(imgMv); ctx.DestroyImg(imgDep);
        ctx.DestroyImg(map0A); ctx.DestroyImg(map1A);
        ctx.DestroyImg(map0B); ctx.DestroyImg(map1B);
        ctx.DestroyBuf(bufA); ctx.DestroyBuf(bufB);
    }

    for (Pipe* p : {&pStock7456, &pStock7463, &pColInv, &pColStd, &pMapCol})
        ctx.DestroyPipe(*p);
    std::printf("ColumnSplat harness summary: %d runs, failures=%d\n", totalRuns, failures);
    return failures;
}

} // namespace

int main(int argc, char** argv)
{
    if (argc < 3)
    {
        std::fprintf(stderr, "Usage: %s <stock_spv_dir> <delta_fg_dir> [--max-diff N] [--full-res] [--no-validation]\n", argv[0]);
        return 2;
    }
    const std::string stockDir = argv[1];
    const std::string deltaDir = argv[2];
    bool fullRes = false;
    bool tryValidation = true;
    uint32_t maxDiff = 1u; // default 1 for llvmpipe; use --max-diff 4 on real RDNA 2 hardware
    for (int i = 3; i < argc; ++i)
    {
        if (std::strcmp(argv[i], "--full-res") == 0) fullRes = true;
        else if (std::strcmp(argv[i], "--no-validation") == 0) tryValidation = false;
        else if (std::strcmp(argv[i], "--max-diff") == 0 && i + 1 < argc)
            maxDiff = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
    }

    VkCtx ctx{};
    ctx.Init(tryValidation);

    const std::vector<VkDescriptorSetLayoutBinding> bWarpAll = {
        B(0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER), B(2, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE),
        B(3, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE),  B(4, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE),
        B(5, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE),  B(6, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE),
        B(8, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER), B(64, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
        B(65, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE), B(66, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
        B(67, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE), B(68, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
        B(130, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER), B(131, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER),
        B(132, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER), B(192, VK_DESCRIPTOR_TYPE_SAMPLER),
    };
    const std::vector<VkDescriptorSetLayoutBinding> bWarpMotion = {
        B(0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER), B(2, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE),
        B(3, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE),  B(4, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE),
        B(5, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE),  B(6, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE),
        B(8, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER), B(64, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
        B(67, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE), B(68, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
        B(130, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER), B(131, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER),
        B(132, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER), B(192, VK_DESCRIPTOR_TYPE_SAMPLER),
    };
    const std::vector<VkDescriptorSetLayoutBinding> bMotionMap = {
        B(4, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE), B(5, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE),
        B(8, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
        B(95, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE), B(96, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
    };
    const std::vector<VkDescriptorSetLayoutBinding> bWarpMap = {
        B(0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER), B(2, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE),
        B(3, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE),  B(4, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE),
        B(6, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE),  B(27, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE),
        B(28, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE), B(64, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
        B(130, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER), B(131, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER),
        B(132, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER), B(192, VK_DESCRIPTOR_TYPE_SAMPLER),
    };
    const std::vector<VkDescriptorSetLayoutBinding> bStock7475 = {
        B(0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE),  B(1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE),
        B(2, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE),  B(3, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE),
        B(4, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE),  B(5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
        B(6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER), B(7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
        B(8, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE),  B(9, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE),
        B(10, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE), B(11, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE),
        B(12, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE), B(64, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
    };
    const std::vector<VkDescriptorSetLayoutBinding> bCompose = {
        B(0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE),  B(3, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE),
        B(4, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE),  B(5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
        B(6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER), B(7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
        B(8, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE),  B(9, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE),
        B(10, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE), B(11, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE),
        B(12, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE), B(17, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
        B(20, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE), B(21, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE),
        B(64, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE), B(192, VK_DESCRIPTOR_TYPE_SAMPLER),
    };
    const std::vector<VkDescriptorSetLayoutBinding> bComposeMap = {
        B(0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE),  B(5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
        B(6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER), B(7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
        B(8, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE),  B(9, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE),
        B(10, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE), B(11, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE),
        B(12, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE), B(17, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
        B(20, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE), B(21, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE),
        B(27, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE), B(28, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE),
        B(29, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE), B(31, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE),
        B(64, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE), B(192, VK_DESCRIPTOR_TYPE_SAMPLER),
    };
    const std::vector<VkDescriptorSetLayoutBinding> bComposeQuads = {
        B(0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE),  B(5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
        B(6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER), B(7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
        B(11, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE), B(12, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE),
        B(17, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
        B(20, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE), B(21, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE),
        B(27, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE), B(28, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE),
        B(29, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE), B(31, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE),
        B(64, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE), B(192, VK_DESCRIPTOR_TYPE_SAMPLER),
    };

    auto pStock7423  = ctx.CreatePipeline(stockDir + "/7423.spv", bWarpAll, 204);
    auto pStock7475  = ctx.CreatePipeline(stockDir + "/7475.spv", bStock7475, 72);
    auto pWarpMotion = ctx.CreatePipeline(deltaDir + "/DeltaWarpMotion.spv", bWarpMotion, 204);
    auto pMotionMap  = ctx.CreatePipeline(deltaDir + "/DeltaMotionMap.spv", bMotionMap, 204);
    auto pWarpMap    = ctx.CreatePipeline(deltaDir + "/DeltaWarpMap.spv", bWarpMap, 128);
    auto pWarpMapHdr = ctx.CreatePipeline(deltaDir + "/DeltaWarpMapHdr.spv", bWarpMap, 128);
    auto pCompose    = ctx.CreatePipeline(deltaDir + "/DeltaCompose.spv", bCompose, 160);
    auto pComposeMap = ctx.CreatePipeline(deltaDir + "/DeltaComposeMap.spv", bComposeMap, 192);
    auto pComposeRnd = ctx.CreatePipeline(deltaDir + "/DeltaComposeMapRounded.spv", bComposeMap, 192);
    auto pComposeQds = ctx.CreatePipeline(deltaDir + "/DeltaComposeQuads.spv", bComposeQuads, 192);

    std::vector<SceneDesc> scenes = {
        {"sdr_t50",        101, 320, 180, 160, 90, 0, 0.5f,          0.03f, 1.0f,  0.20f, -0.20f, 0, 0},
        {"sdr_t25",        102, 320, 180, 160, 90, 0, 0.25f,         0.03f, 1.0f,  0.10f,  0.15f, 0, 0},
        {"sdr_t33",        103, 320, 180, 160, 90, 0, 1.0f / 3.0f,   0.04f, 1.2f, -0.20f,  0.20f, 1, 0},
        {"sdr_t67",        104, 320, 180, 160, 90, 0, 2.0f / 3.0f,   0.04f, 1.2f,  0.20f, -0.20f, 0, 0},
        {"sdr_t75",        105, 320, 180, 160, 90, 0, 0.75f,         0.05f, 1.5f, -0.15f, -0.10f, 0, 0},
        {"large_mv",       106, 320, 180, 160, 90, 0, 0.5f,          0.05f, 6.0f,  0.0f,   0.0f,  0, 0},
        {"hdr_t25",        107, 320, 180, 160, 90, 1, 0.25f,         0.03f, 1.0f,  0.20f, -0.15f, 0, 0},
        {"hdr_t75_holes",  108, 320, 180, 160, 90, 1, 0.75f,         0.15f, 2.0f, -0.20f,  0.20f, 0, 0},
        {"zero_mv",        109, 320, 180, 160, 90, 0, 0.5f,          0.00f, 0.0f,  0.0f,   0.0f,  0, 0},
        {"hud_mode2",      110, 320, 180, 160, 90, 0, 0.5f,          0.03f, 1.0f,  0.10f, -0.10f, 2, 0},
        {"hud_mode3",      111, 320, 180, 160, 90, 0, 0.5f,          0.03f, 1.0f,  0.10f, -0.10f, 3, 0},
        {"hud_mode4",      112, 320, 180, 160, 90, 0, 0.5f,          0.03f, 1.0f,  0.10f, -0.10f, 4, 0},
        {"hud_mode5",      113, 320, 180, 160, 90, 0, 0.5f,          0.03f, 1.0f,  0.10f, -0.10f, 5, 0},
        {"debug_mark",     114, 320, 180, 160, 90, 0, 0.5f,          0.03f, 1.0f,  0.10f, -0.10f, 0, 1},
        {"ratio_15",       205, 960, 540, 640, 360, 0, 0.5f,         0.03f, 3.0f,  0.0f,   0.0f,  0, 0}, // pixels right between two motion vectors
        {"res_1080p",      201, 1920, 1080, 480, 270, 0, 0.5f,       0.03f, 1.0f,  0.10f, -0.10f, 0, 0},
        {"res_1440p",      202, 2560, 1440, 640, 360, 0, 1.0f/3.0f,  0.03f, 1.0f, -0.10f,  0.10f, 0, 0},
        {"res_3440x1440",  203, 3440, 1440, 860, 360, 0, 2.0f/3.0f,  0.03f, 1.0f,  0.05f, -0.05f, 0, 0},
        {"res_4k",         204, 3840, 2160, 960, 540, 1, 0.75f,      0.03f, 1.0f, -0.10f,  0.10f, 0, 0},
    };
    if (fullRes)
    {
        const std::pair<uint32_t, uint32_t> extraRes[] = {{1920,1080},{2560,1440},{3440,1440},{3840,2160}};
        for (const auto& [rw, rh] : extraRes)
            scenes.push_back({"full_hdr", 300 + rw, rw, rh, rw / 4, rh / 4, 1, 0.5f, 0.03f, 1.5f, 0.1f, -0.1f, 0, 0});
    }

    int failures = 0;
    uint32_t worstMotion = 0, worstRounded = 0, worstQuads = 0, worstMap = 0;
    uint64_t totalGe2 = 0;

    auto runScene = [&](const SceneDesc& sc, bool twoFramesSharedMap) {
        std::mt19937 rng(sc.seed);
        std::uniform_real_distribution<float> u01(0.0f, 1.0f);
        std::uniform_real_distribution<float> u11(-1.0f, 1.0f);

        const uint32_t W = sc.W, H = sc.H;
        const uint32_t fW = std::max(4u, W / 4u), fH = std::max(4u, H / 4u);
        const uint32_t fPitch = fW;
        const uint32_t mW = sc.mW, mH = sc.mH;

        // Buffers matching VkWarpCompare binary layouts for 7423
        std::vector<uint32_t> fdData(size_t(fW) * fH * 2u);
        for (uint32_t y = 0; y < fH; ++y)
        {
            for (uint32_t x = 0; x < fW; ++x)
            {
                const float fa = sc.amp * 1.5f * std::sin(float(x) * 0.1f);
                const float fb = sc.amp * 0.7f * std::cos(float(y) * 0.13f);
                const uint16_t a = FloatToHalf(fa), na = FloatToHalf(-fa);
                const uint16_t b = FloatToHalf(fb), nb = FloatToHalf(-fb);
                const size_t idx = (size_t(y) * fW + x) * 2u;
                fdData[idx + 0] = uint32_t(na) | (uint32_t(b) << 16);
                fdData[idx + 1] = uint32_t(a)  | (uint32_t(nb) << 16);
            }
        }
        const size_t mPlane = size_t(mW) * mH;
        std::vector<uint32_t> sdData(mPlane * 2u);
        for (uint32_t y = 0; y < mH; ++y)
        {
            for (uint32_t x = 0; x < mW; ++x)
            {
                const size_t idx = size_t(y) * mW + x;
                const uint32_t dep = (sc.seed & 1u)
                    ? (uint32_t(std::floor(u01(rng) * 40.0f)) * 800u)
                    : uint32_t((1.0f - (0.2f + 0.6f * (0.5f + 0.5f * std::sin(float(x) * 0.09f + float(y) * 0.02f)))) * 32767.0f);
                const uint32_t pr = 0x80000000u | ((dep & 0x7FFFu) << 16);
                const bool isHole = (u01(rng) < sc.holes);
                const uint16_t mx = FloatToHalf(sc.amp * 0.01f * std::sin(float(x) * 0.05f + float(y) * 0.03f));
                const uint16_t my = FloatToHalf(sc.amp * 0.006f * std::cos(float(y) * 0.07f));
                sdData[idx] = isHole ? 0u : (pr | uint32_t(mx));
                uint32_t s1 = isHole ? 0u : (pr | uint32_t(my));
                if (u01(rng) < 0.01f) s1 = 0u;
                sdData[mPlane + idx] = s1;
            }
        }
        std::vector<int8_t> wBytes(320u * 4u);
        for (int8_t& wv : wBytes)
        {
            const float sum3 = u01(rng) + u01(rng) + u01(rng);
            wv = static_cast<int8_t>(std::clamp((sum3 - 1.5f) * 70.0f, -127.0f, 127.0f));
        }
        std::vector<uint32_t> wBufData(80 * 4);
        std::memcpy(wBufData.data(), wBytes.data(), wBytes.size());
        std::vector<float> scaleData(16), biasData(16);
        for (size_t i = 0; i < 16; ++i) { scaleData[i] = 0.002f * (0.7f + 0.6f * u01(rng)); biasData[i] = 20.0f + 20.0f * u01(rng); }

        std::vector<uint32_t> d18Data(80);
        for (auto& v : d18Data) v = rng();
        std::vector<float> d19Data(20), d20Data(20);
        for (size_t i = 0; i < 20; ++i) { d19Data[i] = 0.002f * u11(rng); d20Data[i] = u11(rng) * 0.5f; }

        Buf fdBuf = ctx.CreateBuf(fdData.size() * 4u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        Buf sdBuf = ctx.CreateBuf(sdData.size() * 4u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        Buf wUbo  = ctx.CreateBuf(wBufData.size() * 4u, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
        Buf sUbo  = ctx.CreateBuf(scaleData.size() * 4u, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
        Buf bUbo  = ctx.CreateBuf(biasData.size() * 4u, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
        Buf d18   = ctx.CreateBuf(d18Data.size() * 4u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        Buf d19   = ctx.CreateBuf(d19Data.size() * 4u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        Buf d20   = ctx.CreateBuf(d20Data.size() * 4u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        ctx.UploadBuf(fdBuf, fdData.data(), fdData.size() * 4u);
        ctx.UploadBuf(sdBuf, sdData.data(), sdData.size() * 4u);
        ctx.UploadBuf(wUbo, wBufData.data(), wBufData.size() * 4u);
        ctx.UploadBuf(sUbo, scaleData.data(), scaleData.size() * 4u);
        ctx.UploadBuf(bUbo, biasData.data(), biasData.size() * 4u);
        ctx.UploadBuf(d18, d18Data.data(), d18Data.size() * 4u);
        ctx.UploadBuf(d19, d19Data.data(), d19Data.size() * 4u);
        ctx.UploadBuf(d20, d20Data.data(), d20Data.size() * 4u);

        std::vector<uint32_t> frameAData(size_t(W) * H), frameBData(size_t(W) * H), uiTexData(size_t(W) * H);
        for (size_t i = 0; i < size_t(W) * H; ++i)
        {
            frameAData[i] = PackRgb10A2(u01(rng), u01(rng), u01(rng), 1.0f);
            frameBData[i] = PackRgb10A2(u01(rng), u01(rng), u01(rng), 1.0f);
            uiTexData[i]  = PackRgb10A2(u01(rng), u01(rng), u01(rng), u01(rng));
        }
        std::vector<uint16_t> mvData(size_t(mW) * mH * 2u);
        std::vector<float> depthData(size_t(mW) * mH);
        for (size_t i = 0; i < size_t(mW) * mH; ++i)
        {
            mvData[i * 2 + 0] = FloatToHalf(u11(rng) * 0.02f * sc.amp);
            mvData[i * 2 + 1] = FloatToHalf(u11(rng) * 0.02f * sc.amp);
            depthData[i] = u01(rng);
        }
        std::vector<float> noiseData(32 * 32);
        for (auto& v : noiseData) v = u01(rng);

        std::vector<uint32_t> unetData(size_t(W / 2u) * (H / 2u) * 4u);
        for (auto& v : unetData) v = rng();

        Img imgA     = ctx.CreateImg(W, H, 1, VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_IMAGE_USAGE_SAMPLED_BIT);
        Img imgB     = ctx.CreateImg(W, H, 1, VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_IMAGE_USAGE_SAMPLED_BIT);
        Img imgUi    = ctx.CreateImg(W, H, 1, VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_IMAGE_USAGE_SAMPLED_BIT);
        Img imgMv    = ctx.CreateImg(mW, mH, 1, VK_FORMAT_R16G16_SFLOAT, VK_IMAGE_USAGE_SAMPLED_BIT);
        Img imgDepth = ctx.CreateImg(mW, mH, 1, VK_FORMAT_R32_SFLOAT, VK_IMAGE_USAGE_SAMPLED_BIT);
        Img imgNoise = ctx.CreateImg(32, 32, 1, VK_FORMAT_R32_SFLOAT, VK_IMAGE_USAGE_SAMPLED_BIT);
        Img imgUnet  = ctx.CreateImg(W / 2u, H / 2u, 1, VK_FORMAT_R32G32B32A32_UINT, VK_IMAGE_USAGE_SAMPLED_BIT);
        ctx.UploadImg(imgA, frameAData.data(), frameAData.size() * 4u);
        ctx.UploadImg(imgB, frameBData.data(), frameBData.size() * 4u);
        ctx.UploadImg(imgUi, uiTexData.data(), uiTexData.size() * 4u);
        ctx.UploadImg(imgMv, mvData.data(), mvData.size() * 2u);
        ctx.UploadImg(imgDepth, depthData.data(), depthData.size() * 4u);
        ctx.UploadImg(imgNoise, noiseData.data(), noiseData.size() * 4u);
        ctx.UploadImg(imgUnet, unetData.data(), unetData.size() * 4u);

        Img netInStock  = ctx.CreateImg(W / 2u, H / 2u, 1, VK_FORMAT_R32G32B32A32_UINT, VK_IMAGE_USAGE_STORAGE_BIT, true);
        Img netInTest   = ctx.CreateImg(W / 2u, H / 2u, 1, VK_FORMAT_R32G32B32A32_UINT, VK_IMAGE_USAGE_STORAGE_BIT, true);
        Img optA        = ctx.CreateImg(W, H, 1, VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
        Img optB        = ctx.CreateImg(W, H, 1, VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
        Img warpA       = ctx.CreateImg(W, H, 1, VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
        Img warpB       = ctx.CreateImg(W, H, 1, VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
        Img map0        = ctx.CreateImg(mW + 2u, mH + 2u, 1, VK_FORMAT_R32_UINT, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
        Img map1        = ctx.CreateImg(mW + 2u, mH + 2u, 1, VK_FORMAT_R32G32_UINT, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
        Img outStock    = ctx.CreateImg(W, H, 1, VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_IMAGE_USAGE_STORAGE_BIT);
        Img outTest     = ctx.CreateImg(W, H, 1, VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_IMAGE_USAGE_STORAGE_BIT);

        ctx.Submit([&](VkCommandBuffer cmd) {
            for (const Img* im : {&netInStock, &netInTest, &optA, &optB, &warpA, &warpB, &map0, &map1, &outStock, &outTest})
                ctx.TransitionToGeneral(cmd, *im);
        });

        uint32_t w[51]{};
        w[0] = 0; w[1] = 0; w[2] = W; w[3] = H;
        w[4] = 0; w[5] = 0; w[6] = W; w[7] = H;
        w[8] = W; w[9] = H;
        w[10] = FloatBits(1.0f / float(W)); w[11] = FloatBits(1.0f / float(H));
        w[12] = mW; w[13] = mH;
        w[14] = 0u; w[15] = 0u;
        w[16] = mW; w[17] = mH;
        w[18] = 0u; w[19] = 0u;
        w[20] = FloatBits(1.0f); w[21] = FloatBits(1.0f);
        w[22] = FloatBits(sc.jitX); w[23] = FloatBits(sc.jitY);
        w[26] = FloatBits(float(W)); w[27] = FloatBits(float(H));
        w[28] = (W + 1u) / 2u; w[29] = (H + 1u) / 2u; w[30] = W / 2u; w[31] = H / 2u;
        w[32] = 0; w[33] = 0;
        w[36] = fW; w[37] = fH;
        w[38] = W; w[39] = H;
        w[42] = FloatBits(1.0f / float(W)); w[43] = FloatBits(1.0f / float(H));
        w[44] = FloatBits(1.0f / float(W)); w[45] = FloatBits(1.0f / float(H));
        w[46] = fPitch;
        w[47] = FloatBits(4.0f);
        w[48] = sc.hdr;
        w[49] = 0;
        w[50] = FloatBits(sc.t);

        uint32_t c[18]{};
        c[8] = 0; c[9] = 0; c[12] = W; c[13] = H;
        c[14] = sc.hudMode;
        c[15] = sc.debugMark;

        const uint32_t gxWarp = (w[28] + 7u) / 8u, gyWarp = (w[29] + 15u) / 16u;
        const uint32_t gxComp = (W + 7u) / 8u, gyComp = (H + 7u) / 8u;
        uint32_t gxMap = 0, gyMap = 0, gxQuad = 0, gyQuad = 0;
        VulkanPolicy::OpticalMotionMapGroups(mW, mH, gxMap, gyMap);
        VulkanPolicy::OpticalComposeQuadGroups(gxComp, gyComp, gxQuad, gyQuad);

        auto bindWarp = [&](VkDescriptorSet ds, const Img& netOut, bool includeOpt, bool includeMotion, bool isMap) {
            std::vector<VkWriteDescriptorSet> ws;
            VkDescriptorBufferInfo biFd{fdBuf.buf, 0, fdBuf.size}, biSd{sdBuf.buf, 0, sdBuf.size};
            VkDescriptorBufferInfo biW{wUbo.buf, 0, wUbo.size}, biS{sUbo.buf, 0, sUbo.size}, biB{bUbo.buf, 0, bUbo.size};
            VkDescriptorImageInfo iiA{VK_NULL_HANDLE, imgA.view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo iiB{VK_NULL_HANDLE, imgB.view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo iiMv{VK_NULL_HANDLE, imgMv.view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo iiDp{VK_NULL_HANDLE, imgDepth.view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo iiNs{VK_NULL_HANDLE, imgNoise.view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo iiM0{VK_NULL_HANDLE, map0.view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo iiM1{VK_NULL_HANDLE, map1.view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo iiU0{VK_NULL_HANDLE, netOut.view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo iiU1{VK_NULL_HANDLE, optA.view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo iiU2{VK_NULL_HANDLE, optB.view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo iiU3{VK_NULL_HANDLE, warpA.view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo iiU4{VK_NULL_HANDLE, warpB.view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo iiSmp{isMap ? ctx.mapSampler : ctx.warpSampler, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};

            auto addB = [&](uint32_t b, VkDescriptorType t, const VkDescriptorBufferInfo* p) {
                VkWriteDescriptorSet wd{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
                wd.dstSet = ds; wd.dstBinding = b; wd.descriptorCount = 1; wd.descriptorType = t; wd.pBufferInfo = p;
                ws.push_back(wd);
            };
            auto addI = [&](uint32_t b, VkDescriptorType t, const VkDescriptorImageInfo* p) {
                VkWriteDescriptorSet wd{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
                wd.dstSet = ds; wd.dstBinding = b; wd.descriptorCount = 1; wd.descriptorType = t; wd.pImageInfo = p;
                ws.push_back(wd);
            };
            addB(0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &biFd);
            addI(2, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &iiA);
            addI(3, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &iiB);
            addI(4, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &iiMv);
            if (!isMap) { addI(5, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &iiDp); addB(8, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &biSd); }
            addI(6, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &iiNs);
            if (isMap) { addI(27, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &iiM0); addI(28, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &iiM1); }
            addI(64, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iiU0);
            if (includeOpt) { addI(65, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iiU1); addI(66, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iiU2); }
            if (includeMotion) { addI(67, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iiU3); addI(68, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iiU4); }
            addB(130, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &biW);
            addB(131, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &biS);
            addB(132, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &biB);
            addI(192, VK_DESCRIPTOR_TYPE_SAMPLER, &iiSmp);
            vkUpdateDescriptorSets(ctx.device, static_cast<uint32_t>(ws.size()), ws.data(), 0, nullptr);
        };

        auto bindMapPass = [&](VkDescriptorSet ds) {
            VkDescriptorBufferInfo biSd{sdBuf.buf, 0, sdBuf.size};
            VkDescriptorImageInfo iiMv{VK_NULL_HANDLE, imgMv.view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo iiDp{VK_NULL_HANDLE, imgDepth.view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo iiM0{VK_NULL_HANDLE, map0.view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo iiM1{VK_NULL_HANDLE, map1.view, VK_IMAGE_LAYOUT_GENERAL};
            VkWriteDescriptorSet ws[5]{};
            ws[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 4, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &iiMv};
            ws[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 5, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &iiDp};
            ws[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 8, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &biSd};
            ws[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 95, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iiM0};
            ws[4] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 96, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iiM1};
            vkUpdateDescriptorSets(ctx.device, 5, ws, 0, nullptr);
        };

        auto bindCompose = [&](VkDescriptorSet ds, const Img& outImg, int mode) {
            std::vector<VkWriteDescriptorSet> ws;
            VkDescriptorBufferInfo bi18{d18.buf, 0, d18.size}, bi19{d19.buf, 0, d19.size}, bi20{d20.buf, 0, d20.size};
            VkDescriptorBufferInfo biFd{fdBuf.buf, 0, fdBuf.size};
            VkDescriptorImageInfo iiNet{VK_NULL_HANDLE, imgUnet.view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo iiO1{VK_NULL_HANDLE, optA.view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo iiO2{VK_NULL_HANDLE, optB.view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo iiW1{VK_NULL_HANDLE, warpA.view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo iiW2{VK_NULL_HANDLE, warpB.view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo iiUi{VK_NULL_HANDLE, imgUi.view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo iiA{VK_NULL_HANDLE, imgA.view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo iiB{VK_NULL_HANDLE, imgB.view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo iiM0{VK_NULL_HANDLE, map0.view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo iiM1{VK_NULL_HANDLE, map1.view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo iiMv{VK_NULL_HANDLE, imgMv.view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo iiNs{VK_NULL_HANDLE, imgNoise.view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo iiOut{VK_NULL_HANDLE, outImg.view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo iiSmp{(mode >= 2) ? ctx.mapSampler : ctx.warpSampler, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};

            auto addB = [&](uint32_t b, const VkDescriptorBufferInfo* p) {
                VkWriteDescriptorSet wd{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
                wd.dstSet = ds; wd.dstBinding = b; wd.descriptorCount = 1; wd.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; wd.pBufferInfo = p;
                ws.push_back(wd);
            };
            auto addI = [&](uint32_t b, VkDescriptorType t, const VkDescriptorImageInfo* p) {
                VkWriteDescriptorSet wd{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
                wd.dstSet = ds; wd.dstBinding = b; wd.descriptorCount = 1; wd.descriptorType = t; wd.pImageInfo = p;
                ws.push_back(wd);
            };
            addI(0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &iiNet);
            if (mode == 0) { addI(1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &iiO1); addI(2, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &iiO2); }
            if (mode <= 1) { addI(3, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &iiW1); addI(4, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &iiW2); }
            addB(5, &bi18); addB(6, &bi19); addB(7, &bi20);
            if (mode != 3) {
                addI(8, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &iiUi);
                addI(9, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &iiUi);
                addI(10, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &iiUi);
            }
            addI(11, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &iiA);
            addI(12, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &iiB);
            addI(64, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iiOut);
            if (mode >= 1) {
                addB(17, &biFd);
                addI(20, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &iiA);
                addI(21, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &iiB);
                addI(192, VK_DESCRIPTOR_TYPE_SAMPLER, &iiSmp);
            }
            if (mode >= 2) {
                addI(27, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &iiM0);
                addI(28, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &iiM1);
                addI(29, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &iiMv);
                addI(31, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &iiNs);
            }
            vkUpdateDescriptorSets(ctx.device, static_cast<uint32_t>(ws.size()), ws.data(), 0, nullptr);
        };

        auto dsStockW   = ctx.AllocSet(pStock7423.dsl);  bindWarp(dsStockW, netInStock, true, true, false);
        auto dsStockC   = ctx.AllocSet(pStock7475.dsl);  bindCompose(dsStockC, outStock, 0);
        auto dsMotionW  = ctx.AllocSet(pWarpMotion.dsl); bindWarp(dsMotionW, netInTest, false, true, false);
        auto dsCompose  = ctx.AllocSet(pCompose.dsl);    bindCompose(dsCompose, outTest, 1);
        auto dsMap      = ctx.AllocSet(pMotionMap.dsl);  bindMapPass(dsMap);
        auto dsWarpMap  = ctx.AllocSet(pWarpMap.dsl);    bindWarp(dsWarpMap, netInTest, false, false, true);
        auto dsCompMap  = ctx.AllocSet(pComposeMap.dsl); bindCompose(dsCompMap, outTest, 2);
        auto dsCompQds  = ctx.AllocSet(pComposeQds.dsl); bindCompose(dsCompQds, outTest, 3);

        // 0. Stock 7423 -> 7475
        ctx.Submit([&](VkCommandBuffer cmd) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pStock7423.pipe);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pStock7423.layout, 0, 1, &dsStockW, 0, nullptr);
            vkCmdPushConstants(cmd, pStock7423.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 204, w);
            vkCmdDispatch(cmd, gxWarp, gyWarp, 1);
            VkCtx::ComputeBarrier(cmd);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pStock7475.pipe);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pStock7475.layout, 0, 1, &dsStockC, 0, nullptr);
            vkCmdPushConstants(cmd, pStock7475.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 72, c);
            vkCmdDispatch(cmd, gxComp, gyComp, 1);
        });
        const size_t netU32 = size_t(W / 2u) * (H / 2u) * 4u;
        const auto refNet = ctx.ReadbackImgU32(netInStock, netU32);
        const auto refImg = ctx.ReadbackImgU32(outStock, size_t(W) * H);

        // 1. DeltaWarpMotion -> DeltaCompose
        uint32_t pcComp[40]{};
        VulkanPolicy::PackOpticalComposeConstants(c, w, pcComp);
        ctx.Submit([&](VkCommandBuffer cmd) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pWarpMotion.pipe);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pWarpMotion.layout, 0, 1, &dsMotionW, 0, nullptr);
            vkCmdPushConstants(cmd, pWarpMotion.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 204, w);
            vkCmdDispatch(cmd, gxWarp, gyWarp, 1);
            VkCtx::ComputeBarrier(cmd);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pCompose.pipe);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pCompose.layout, 0, 1, &dsCompose, 0, nullptr);
            vkCmdPushConstants(cmd, pCompose.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 160, pcComp);
            vkCmdDispatch(cmd, gxComp, gyComp, 1);
        });
        const uint64_t u0MotionDiff = CompareU32Exact(refNet, ctx.ReadbackImgU32(netInTest, netU32));
        const ImgDiff imgMotionDiff = CompareRgb10A2(refImg, ctx.ReadbackImgU32(outTest, size_t(W) * H));
        worstMotion = std::max(worstMotion, imgMotionDiff.maxDiff);

        // 2. DeltaMotionMap -> DeltaWarpMap[Hdr] -> DeltaComposeMapRounded (single CB; 2 consecutive frames on sdr_t50)
        uint32_t pcWarpMap[32]{};
        uint32_t pcCompMap[48]{};
        VulkanPolicy::PackMapWarpConstants(w, pcWarpMap);
        VulkanPolicy::PackOpticalComposeMapConstants(c, w, pcCompMap);
        const auto& activeWarpMap = sc.hdr ? pWarpMapHdr : pWarpMap;
        ctx.Submit([&](VkCommandBuffer cmd) {
            const int frames = twoFramesSharedMap ? 2 : 1;
            for (int f = 0; f < frames; ++f)
            {
                VkCtx::ComputeBarrier(cmd);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pMotionMap.pipe);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pMotionMap.layout, 0, 1, &dsMap, 0, nullptr);
                vkCmdPushConstants(cmd, pMotionMap.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 204, w);
                vkCmdDispatch(cmd, gxMap, gyMap, 1);
                VkCtx::ComputeBarrier(cmd);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, activeWarpMap.pipe);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, activeWarpMap.layout, 0, 1, &dsWarpMap, 0, nullptr);
                vkCmdPushConstants(cmd, activeWarpMap.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 128, pcWarpMap);
                vkCmdDispatch(cmd, gxWarp, gyWarp, 1);
                VkCtx::ComputeBarrier(cmd);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pComposeRnd.pipe);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pComposeRnd.layout, 0, 1, &dsCompMap, 0, nullptr);
                vkCmdPushConstants(cmd, pComposeRnd.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 192, pcCompMap);
                vkCmdDispatch(cmd, gxComp, gyComp, 1);
            }
        });
        const NetDiff u0MapDiff = CompareU32Bytes(refNet, ctx.ReadbackImgU32(netInTest, netU32));
        const ImgDiff imgRndDiff = CompareRgb10A2(refImg, ctx.ReadbackImgU32(outTest, size_t(W) * H));
        worstRounded = std::max(worstRounded, imgRndDiff.maxDiff);

        // 3. DeltaComposeMap (unrounded) vs stock
        ctx.Submit([&](VkCommandBuffer cmd) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pComposeMap.pipe);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pComposeMap.layout, 0, 1, &dsCompMap, 0, nullptr);
            vkCmdPushConstants(cmd, pComposeMap.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 192, pcCompMap);
            vkCmdDispatch(cmd, gxComp, gyComp, 1);
        });
        const auto mapUnroundedImg = ctx.ReadbackImgU32(outTest, size_t(W) * H);
        const ImgDiff imgMapDiff = CompareRgb10A2(refImg, mapUnroundedImg);
        worstMap = std::max(worstMap, imgMapDiff.maxDiff);
        totalGe2 += imgMapDiff.ge2Pixels;

        // 4. DeltaComposeQuads vs DeltaComposeMap (must be exact: 0 diff)
        ImgDiff imgQuadDiff{};
        const bool quadOk = VulkanPolicy::OpticalComposeQuadAllowed(c[14], c[15], W, H);
        if (quadOk)
        {
            ctx.Submit([&](VkCommandBuffer cmd) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pComposeQds.pipe);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pComposeQds.layout, 0, 1, &dsCompQds, 0, nullptr);
                vkCmdPushConstants(cmd, pComposeQds.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 192, pcCompMap);
                vkCmdDispatch(cmd, gxQuad, gyQuad, 1);
            });
            imgQuadDiff = CompareRgb10A2(mapUnroundedImg, ctx.ReadbackImgU32(outTest, size_t(W) * H));
            worstQuads = std::max(worstQuads, imgQuadDiff.maxDiff);
        }

        const double u0MapPct = 100.0 * double(u0MapDiff.diffWords) / double(std::max<uint64_t>(1, u0MapDiff.totalWords));
        const bool pass = (u0MotionDiff == 0) && (imgMotionDiff.maxDiff <= 1) && (imgMotionDiff.ge2Pixels == 0) &&
                          (imgMotionDiff.diffPixels * 10000u <= imgMotionDiff.totalPixels) && // same math: a stray pixel at most
                          (u0MapDiff.maxByteDiff <= 1) && (u0MapPct < 0.5) && (imgRndDiff.maxDiff <= maxDiff) &&
                          (imgMapDiff.maxDiff <= maxDiff) && (!quadOk || imgQuadDiff.maxDiff == 0);
        if (!pass) ++failures;

        const double mapPct = 100.0 * double(imgMapDiff.diffPixels) / double(std::max<uint64_t>(1, imgMapDiff.totalPixels));
        std::printf("scene %-14s (%4ux%-4u t=%.2f hdr=%u hud=%u dbg=%u%s): motion(u0=%llu img=%u px=%llu) rnd(u0max=%u %.2f%% img=%u) map(img=%u %.2f%% ge2=%llu) quads(%s) %s\n",
                    sc.name, W, H, sc.t, sc.hdr, sc.hudMode, sc.debugMark, twoFramesSharedMap ? " 2f-cb" : "",
                    static_cast<unsigned long long>(u0MotionDiff), imgMotionDiff.maxDiff,
                    static_cast<unsigned long long>(imgMotionDiff.diffPixels),
                    u0MapDiff.maxByteDiff, u0MapPct, imgRndDiff.maxDiff,
                    imgMapDiff.maxDiff, mapPct, static_cast<unsigned long long>(imgMapDiff.ge2Pixels),
                    quadOk ? (imgQuadDiff.maxDiff == 0 ? "exact" : "DIFF") : "skip",
                    pass ? "OK" : "FAIL");

        vkResetDescriptorPool(ctx.device, ctx.descPool, 0);
        for (Img* im : {&imgA, &imgB, &imgUi, &imgMv, &imgDepth, &imgNoise, &imgUnet,
                        &netInStock, &netInTest, &optA, &optB, &warpA, &warpB, &map0, &map1, &outStock, &outTest})
            ctx.DestroyImg(*im);
        for (Buf* b : {&fdBuf, &sdBuf, &wUbo, &sUbo, &bUbo, &d18, &d19, &d20})
            ctx.DestroyBuf(*b);
    };

    for (size_t i = 0; i < scenes.size(); ++i)
        runScene(scenes[i], i == 0);

    failures += RunColumnSplatHarness(ctx, stockDir, deltaDir, pMotionMap);

    std::printf("VkComposeCompare summary: %zu scenes, failures=%d, max_diff_limit=%u, worst(motion=%u, rounded=%u, quads=%u, map=%u), map_ge2_pixels=%llu\n",
                scenes.size(), failures, maxDiff, worstMotion, worstRounded, worstQuads, worstMap,
                static_cast<unsigned long long>(totalGe2));

    for (Pipe* p : {&pStock7423, &pStock7475, &pWarpMotion, &pMotionMap, &pWarpMap, &pWarpMapHdr,
                    &pCompose, &pComposeMap, &pComposeRnd, &pComposeQds})
        ctx.DestroyPipe(*p);
    ctx.Shutdown();
    return failures == 0 ? 0 : 1;
}
