// W1c Vulkan compare harness: compares stock 7423 -> 7475, and XeFG's other warps with their compositions, against:
//   1. DeltaWarpMotion -> DeltaCompose (non-map path)
//   2. DeltaMotionMap -> DeltaWarpMap[Hdr] -> DeltaComposeMapRounded (map rounded path; bit-exact on llvmpipe)
//   3. DeltaComposeMap (unrounded map path; --max-diff 1 default on llvmpipe, --max-diff 4 on RDNA 2)
//   4. DeltaComposeQuads vs DeltaComposeMap (exact 0 diff when quads allowed)
// XeFG's model 16 (7472, 7445, 7440, 7478) has DeltaFlowMap before them, and its own ones of these. Its quads are of Delta-FG's later source,
// for which the CPU divides: where the time isn't exact, a pixel may be a level off.
// Also runs two consecutive generated frames sharing the motion map in a single command buffer (W1c-B §8), and Sharper motion and
// Cleaner UI over scenes whose image in between is known.
//
// Build (Linux):
//   g++ -std=c++20 -O2 -I src tools/VkComposeCompare.cpp -lvulkan -o VkComposeCompare
// Run:
//   ./VkComposeCompare third_party/xefg_mfg_programs/vulkan third_party/delta_fg [--max-diff 1] [--full-res] [--no-validation]

#include "MfgPort/OpticalD3d12Policy.h"
#include "vulkan/VulkanDp4aPolicy.h"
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
#include <map>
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

// The same colours for an 8-bit output, and an 8-bit image as 10 bits, for what is measured in those
std::vector<uint32_t> ToRgba8(const std::vector<uint32_t>& image)
{
    std::vector<uint32_t> out(image.size());
    for (size_t i = 0; i < image.size(); ++i)
        for (uint32_t k = 0; k < 4u; ++k)
        {
            const uint32_t v = k < 3u ? (image[i] >> (k * 10u)) & 1023u : (image[i] >> 30u) * 341u;
            out[i] |= ((v * 255u + 511u) / 1023u) << (k * 8u);
        }
    return out;
}

std::vector<uint32_t> FromRgba8(const std::vector<uint32_t>& image)
{
    std::vector<uint32_t> out(image.size());
    for (size_t i = 0; i < image.size(); ++i)
    {
        for (uint32_t k = 0; k < 3u; ++k) out[i] |= ((((image[i] >> (k * 8u)) & 255u) * 1023u + 127u) / 255u) << (k * 10u);
        out[i] |= (((image[i] >> 24u) * 3u + 127u) / 255u) << 30u;
    }
    return out;
}

ImgDiff CompareRgba8(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b)
{
    ImgDiff d{};
    d.totalPixels = std::min(a.size(), b.size());
    for (size_t i = 0; i < d.totalPixels; ++i)
    {
        uint32_t m = 0u;
        for (uint32_t k = 0; k < 32u; k += 8u)
            m = std::max(m, static_cast<uint32_t>(std::abs(int32_t((a[i] >> k) & 255u) - int32_t((b[i] >> k) & 255u))));
        d.diffPixels += m > 0u;
        d.ge2Pixels += m >= 2u;
        d.maxDiff = std::max(d.maxDiff, m);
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
    uint32_t warp = 7423u; // XeFG's program, by which VulkanPolicy::kOpticalModes says what output, depth and motion vectors it's for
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

    Img CreateImg(uint32_t w, uint32_t h, uint32_t layers, VkFormat fmt, VkImageUsageFlags usage, bool forceArrayView = false, bool otherViews = false) const
    {
        Img im{};
        im.w = w; im.h = h; im.layers = layers; im.fmt = fmt;
        VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ci.flags = otherViews ? VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT : 0u;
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

    // The same image, looked at in another way: only its view is one's own, for DestroyImg
    Img ReadAs(const Img& of, VkFormat fmt) const
    {
        Img im = of;
        im.img = VK_NULL_HANDLE;
        im.mem = VK_NULL_HANDLE;
        im.fmt = fmt;
        VkImageViewUsageCreateInfo usage{VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO};
        usage.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.pNext = &usage;
        vi.image = of.img;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = fmt;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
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

    // As xvk's Device::CreateOpticalPipeline takes them: the specialization constants from 0 on, and for an output that isn't of 10 bits
    Pipe CreatePipeline(const std::string& spvPath, const std::vector<VkDescriptorSetLayoutBinding>& bindings, uint32_t pushBytes,
                        std::initializer_list<uint32_t> constants = {}, bool anyFormat = false) const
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
        if (anyFormat) code = VulkanPolicy::OpticalAnyFormat(code);
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smci.codeSize = code.size() * 4u;
        smci.pCode = code.data();
        VkShaderModule mod = VK_NULL_HANDLE;
        VkCheck(vkCreateShaderModule(device, &smci, nullptr, &mod), "vkCreateShaderModule");

        VkComputePipelineCreateInfo pci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        pci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, mod, "main", nullptr};
        pci.layout = p.layout;
        std::vector<VkSpecializationMapEntry> entries;
        for (uint32_t i = 0; i < constants.size(); ++i) entries.push_back({i, i * 4u, 4u});
        const VkSpecializationInfo specialization{static_cast<uint32_t>(entries.size()), entries.data(), entries.size() * 4u, constants.begin()};
        if (!entries.empty()) pci.stage.pSpecializationInfo = &specialization;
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
    // The map for depth that isn't reversed, and for motion vectors of the output's size: by XeFG's splat and by the columns
    const auto others = [&](uint32_t normal, uint32_t full, uint32_t columns) {
        return ctx.CreatePipeline(deltaDir + "/DeltaMotionMapOthers.spv", bMotionMap, 204, {normal, full, columns});
    };
    Pipe pNormal[2] = {others(1u, 0u, 0u), others(1u, 0u, 1u)}, pFull[2] = {others(0u, 1u, 0u), others(0u, 1u, 1u)};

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

        for (int variant = 0; variant < 4; ++variant)
        {
            const bool standard = (variant >= 1);
            const Pipe& pMapA = variant == 3 ? pFull[0] : variant == 2 ? pNormal[0] : pMotionMap;
            const Pipe& pMapB = variant == 3 ? pFull[1] : variant == 2 ? pNormal[1] : pMapCol;
            const Pipe& pStock = standard ? pStock7463 : pStock7456;
            const Pipe& pCol = standard ? pColStd : pColInv;

            std::vector<uint32_t> initA(stockU32, 0u);
            std::vector<uint32_t> initB(colU32 + kGuardU32, 0u);
            for (size_t g = 0; g < kGuardU32; ++g) initB[colU32 + g] = kGuardVal;
            ctx.UploadBuf(bufA, initA.data(), initA.size() * 4u);
            ctx.UploadBuf(bufB, initB.data(), initB.size() * 4u);

            VkDescriptorSet dsStock = ctx.AllocSet(pStock.dsl);
            VkDescriptorSet dsCol = ctx.AllocSet(pCol.dsl);
            VkDescriptorSet dsMapA = ctx.AllocSet(pMapA.dsl);
            VkDescriptorSet dsMapB = ctx.AllocSet(pMapB.dsl);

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

                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pMapA.pipe);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pMapA.layout, 0, 1, &dsMapA, 0, nullptr);
                vkCmdPushConstants(cmd, pMapA.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 204, mapPc);
                vkCmdDispatch(cmd, mgx, mgy, 1);

                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pMapB.pipe);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pMapB.layout, 0, 1, &dsMapB, 0, nullptr);
                vkCmdPushConstants(cmd, pMapB.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 204, mapPc);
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
                        sc.name, variant == 3 ? "4000B/full" : variant == 2 ? "4000B/normal" : standard ? "4000B/std" : "4004B/inv", nzPct,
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

    for (Pipe* p : {&pStock7456, &pStock7463, &pColInv, &pColStd, &pMapCol, &pNormal[0], &pNormal[1], &pFull[0], &pFull[1]})
        ctx.DestroyPipe(*p);
    std::printf("ColumnSplat harness summary: %d runs, failures=%d\n", totalRuns, failures);
    return failures;
}

// Sharper motion and Cleaner UI (Delta-FG build 80's own shaders), with the constants, the lists and the order that the mod gives them.
// Their bindings and types come out of the SPIR-V, as they do in the mod.
struct Shader
{
    Pipe p;
    std::vector<VulkanDp4aPolicy::SpirvBinding> bindings;
};

static Shader LoadShader(const VkCtx& ctx, const std::string& path, std::initializer_list<uint32_t> constants = {}, bool anyFormat = false, uint32_t pushBytes = 192)
{
    using VulkanDp4aPolicy::DescriptorType;
    Shader s;
    const auto code = LoadSpv(path);
    const auto iface = VulkanDp4aPolicy::InspectSpirvInterface(code.data(), code.size());
    if (!iface.valid) throw std::runtime_error("Unreadable SPIR-V: " + path);
    s.bindings = iface.bindings;
    std::vector<VkDescriptorSetLayoutBinding> layout;
    for (const auto& b : s.bindings)
        layout.push_back(B(b.binding, b.type == DescriptorType::StorageBuffer ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
            : b.type == DescriptorType::StorageImage ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
            : b.type == DescriptorType::Sampler ? VK_DESCRIPTOR_TYPE_SAMPLER : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE));
    s.p = ctx.CreatePipeline(path, layout, pushBytes, constants, anyFormat);
    return s;
}

// What the shaders of a frame read and write, by binding
struct Pool
{
    std::map<uint32_t, const Img*> images;
    std::map<uint32_t, std::pair<const Buf*, VkDeviceSize>> buffers;
};

static VkDescriptorSet BindFrom(const VkCtx& ctx, const Shader& s, const Pool& pool)
{
    using VulkanDp4aPolicy::DescriptorType;
    const VkDescriptorSet ds = ctx.AllocSet(s.p.dsl);
    std::vector<VkDescriptorImageInfo> ii(s.bindings.size());
    std::vector<VkDescriptorBufferInfo> bi(s.bindings.size());
    std::vector<VkWriteDescriptorSet> ws;
    for (size_t i = 0; i < s.bindings.size(); ++i)
    {
        const auto& b = s.bindings[i];
        VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w.dstSet = ds; w.dstBinding = b.binding; w.descriptorCount = 1;
        if (b.type == DescriptorType::Sampler)
        {
            w.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
            ii[i] = {ctx.mapSampler, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
            w.pImageInfo = &ii[i];
        }
        else if (b.type == DescriptorType::StorageBuffer)
        {
            const auto it = pool.buffers.find(b.binding);
            if (it == pool.buffers.end()) throw std::runtime_error("No buffer for binding " + std::to_string(b.binding));
            w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bi[i] = {it->second.first->buf, 0, it->second.second};
            w.pBufferInfo = &bi[i];
        }
        else
        {
            const auto it = pool.images.find(b.binding);
            if (it == pool.images.end()) throw std::runtime_error("No image for binding " + std::to_string(b.binding));
            w.descriptorType = b.type == DescriptorType::StorageImage ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
            ii[i] = {VK_NULL_HANDLE, it->second->view, VK_IMAGE_LAYOUT_GENERAL};
            w.pImageInfo = &ii[i];
        }
        ws.push_back(w);
    }
    vkUpdateDescriptorSets(ctx.device, static_cast<uint32_t>(ws.size()), ws.data(), 0, nullptr);
    return ds;
}

static void Bind(VkCommandBuffer cmd, const Pipe& p, VkDescriptorSet ds, const void* push, uint32_t pushBytes)
{
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &ds, 0, nullptr);
    vkCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, pushBytes, push);
}

struct SharpHudShaders
{
    Shader all[VulkanPolicy::kSharpHudShaders];
    Shader quads, map[2], splat[2];              // [1]: by the columns of ColumnSplat
    Shader full[VulkanPolicy::kModeShaders][2];  // for motion vectors of the output's size
    Shader flowMap;                              // only with model16
    bool packed = false;                         // the compositions are for an 8-bit output
    bool model16 = false;                        // those that read a flow map are model 16's

    const Shader& Sharp(uint32_t plain, uint32_t ofFull, bool isFull, bool columns) const { return isFull ? full[ofFull][columns] : all[plain + columns]; }
};

// What the optical flow of a scene says, and to whom
struct MovedFlow
{
    float shift = 0.0f;   // the frames' motion, as the vectors say it
    float t = 0.5f;       // when the generated frame is
    bool chosen = false;  // the network takes the warps along the flow and not those along the vectors
    bool model16 = false; // XeFG's model 16 has the motion from one frame to the other, and what it's moved to the time of the generated one
};

// XeFG's constants and buffers for two frames of which the second has moved, at t, with vectors that say so and a network that says
// nothing: the biases choose the warps along the motion vectors, or along the flow, half of each frame
struct MovedScene
{
    uint32_t W = 0, H = 0, mW = 0, mH = 0, fW = 0, fH = 0, fPitch = 0;
    bool model16 = false;
    Img mv, depth, noise, net;
    Buf flow, flowMoved, flowMap, d18, d19, d20; // the two in the middle: only of model 16
};

static MovedScene MakeMovedScene(const VkCtx& ctx, uint32_t W, uint32_t H, uint32_t mW, uint32_t mH, float shift, const MovedFlow& flow = {})
{
    MovedScene s;
    s.W = W; s.H = H; s.mW = mW; s.mH = mH; s.fW = W / 8u; s.fH = H / 8u;
    s.fPitch = s.fW + (flow.model16 ? 3u : 0u);
    s.model16 = flow.model16;
    std::vector<float> mv(size_t(mW) * mH * 2u), depth(size_t(mW) * mH, 0.5f), noise(32u * 32u, 0.5f);
    // From the later frame to the one before it, in cells of their own grid
    for (size_t i = 0; i < mv.size(); i += 2u) mv[i] = -shift * float(mW) / float(W);
    s.mv = ctx.CreateImg(mW, mH, 1, VK_FORMAT_R32G32_SFLOAT, VK_IMAGE_USAGE_SAMPLED_BIT);
    s.depth = ctx.CreateImg(mW, mH, 1, VK_FORMAT_R32_SFLOAT, VK_IMAGE_USAGE_SAMPLED_BIT);
    s.noise = ctx.CreateImg(32, 32, 1, VK_FORMAT_R32_SFLOAT, VK_IMAGE_USAGE_SAMPLED_BIT);
    s.net = ctx.CreateImg((W + 1u) / 2u, (H + 1u) / 2u, 1, VK_FORMAT_R32G32B32A32_UINT, VK_IMAGE_USAGE_SAMPLED_BIT);
    ctx.UploadImg(s.mv, mv.data(), mv.size() * 4u);
    ctx.UploadImg(s.depth, depth.data(), depth.size() * 4u);
    ctx.UploadImg(s.noise, noise.data(), noise.size() * 4u);
    const std::vector<uint32_t> nothing(size_t((W + 1u) / 2u) * ((H + 1u) / 2u) * 4u);
    ctx.UploadImg(s.net, nothing.data(), nothing.size() * 4u);
    const auto make = [&](const std::vector<uint32_t>& data) {
        Buf b = ctx.CreateBuf(data.size() * 4u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        ctx.UploadBuf(b, data.data(), data.size() * 4u);
        return b;
    };
    std::vector<uint32_t> bias(20u);
    for (uint32_t i = 0; i < 4u; ++i)
    {
        bias[4u + i] = FloatBits(flow.chosen ? -10.0f : 10.0f);
        bias[16u + i] = FloatBits(10.0f);
    }
    // In quarters of a pixel (MovedConstants). Model 18's is where the older and the newer frame have what is here at t
    constexpr float kScale = 4.0f;
    std::vector<uint32_t> cells(size_t(s.fPitch) * s.fH * 2u + 16u);
    for (uint32_t y = 0; y < s.fH; ++y)
        for (uint32_t x = 0; x < s.fPitch; ++x)
        {
            uint32_t* const cell = &cells[(size_t(y) * s.fPitch + x) * 2u];
            if (x >= s.fW) cell[0] = cell[1] = 0x7BFFE3FFu; // what is behind a row isn't a part of it
            else if (flow.model16) cell[0] = FloatToHalf(flow.shift / kScale);
            else { cell[0] = FloatToHalf(-flow.shift * flow.t / kScale); cell[1] = FloatToHalf(flow.shift * (1.0f - flow.t) / kScale); }
        }
    s.flow = make(cells);
    if (flow.model16)
    {
        // On every third cell nothing lands, and what the flow itself says is taken there
        std::vector<uint32_t> moved(size_t(s.fW) * s.fH * 2u);
        for (size_t i = 0; i < moved.size() / 2u; ++i)
            if (i % 3u) moved[i] = 0x80000000u | FloatToHalf(flow.shift * flow.t * float(s.fW) / float(W));
        s.flowMoved = make(moved);
        s.flowMap = ctx.CreateBuf(VulkanPolicy::FlowMapBytes(s.fW, s.fH), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    }
    s.d18 = make(std::vector<uint32_t>(80u));
    s.d19 = make(std::vector<uint32_t>(20u));
    s.d20 = make(bias);
    return s;
}

static void DestroyMovedScene(const VkCtx& ctx, MovedScene& s)
{
    for (Img* i : {&s.mv, &s.depth, &s.noise, &s.net}) ctx.DestroyImg(*i);
    for (Buf* b : {&s.flow, &s.flowMoved, &s.flowMap, &s.d18, &s.d19, &s.d20}) ctx.DestroyBuf(*b);
}

static void MovedConstants(const MovedScene& s, float t, uint32_t w[51], uint32_t c[18])
{
    std::memset(w, 0, sizeof(uint32_t) * 51u);
    std::memset(c, 0, sizeof(uint32_t) * 18u);
    w[2] = s.W; w[3] = s.H; w[6] = s.W; w[7] = s.H; w[8] = s.W; w[9] = s.H;
    w[10] = FloatBits(1.0f / float(s.W)); w[11] = FloatBits(1.0f / float(s.H));
    w[12] = w[16] = s.mW; w[13] = w[17] = s.mH;
    w[18] = FloatBits(1.0f / float(s.mW)); w[19] = FloatBits(1.0f / float(s.mH));
    w[20] = w[21] = FloatBits(1.0f - t);
    w[26] = FloatBits(float(s.W) / float(s.mW)); w[27] = FloatBits(float(s.H) / float(s.mH));
    w[28] = w[30] = (s.W + 1u) / 2u; w[29] = w[31] = (s.H + 1u) / 2u;
    w[36] = s.fW; w[37] = s.fH; w[38] = s.W; w[39] = s.H;
    w[42] = w[44] = FloatBits(1.0f / float(s.W)); w[43] = w[45] = FloatBits(1.0f / float(s.H));
    w[46] = s.fPitch; w[47] = FloatBits(4.0f); w[50] = FloatBits(t);
    c[12] = s.W; c[13] = s.H;
}

// The constants of Delta-FG's own compositions, as CommandList::TryCommitOpticalComposition packs them
static void PackOwn(const uint32_t c[18], const uint32_t w[51], bool model16, uint32_t push[48])
{
    VulkanPolicy::PackDeltaCompositionConstants(c, w, push);
    if (model16) VulkanPolicy::PackFlowMapReader(w, push + 24, push + 28);
}

// The projected vectors and the motion map of one generated frame, as XeFG's splat writes them and as ColumnSplat does
struct Motion
{
    Buf splat;
    Img map0, map1;
};

static Motion MakeMotion(const VkCtx& ctx, const MovedScene& s)
{
    Motion m;
    m.splat = ctx.CreateBuf(size_t(s.mW + 1u) * s.mH * 8u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    m.map0 = ctx.CreateImg(s.mW + 2u, s.mH + 2u, 1, VK_FORMAT_R32_UINT, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
    m.map1 = ctx.CreateImg(s.mW + 2u, s.mH + 2u, 1, VK_FORMAT_R32G32_UINT, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
    return m;
}

static void DestroyMotion(const VkCtx& ctx, Motion& m)
{
    ctx.DestroyBuf(m.splat);
    ctx.DestroyImg(m.map0);
    ctx.DestroyImg(m.map1);
}

static void Barrier(VkCommandBuffer cmd)
{
    // As xvk_commandlist.cpp's between Cleaner UI's passes, and for the update of the lists
    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
    mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
    mb.dstStageMask = mb.srcStageMask;
    mb.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
        VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT;
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &mb;
    vkCmdPipelineBarrier2(cmd, &dep);
}

static void RecordSplat(const VkCtx& ctx, VkCommandBuffer cmd, const SharpHudShaders& sh, const MovedScene& s, const Motion& m, float t, bool columns)
{
    vkCmdFillBuffer(cmd, m.splat.buf, 0, VK_WHOLE_SIZE, 0u);
    Barrier(cmd);
    const struct { uint32_t inW, inH, outW, outH; float sx, sy; int32_t offsets[4]; } push{s.mW, s.mH, s.mW, s.mH, 1.0f - t, 1.0f - t, {}};
    Pool pool;
    pool.images = {{0u, &s.mv}, {1u, &s.depth}};
    pool.buffers = {{64u, {&m.splat, m.splat.size}}};
    const Shader& shader = sh.splat[columns];
    Bind(cmd, shader.p, BindFrom(ctx, shader, pool), &push, 40);
    vkCmdDispatch(cmd, columns ? (s.mW + 15u) / 16u : (s.mW + 7u) / 8u, (s.mH + 7u) / 8u, 1);
    Barrier(cmd);
}

static void RecordMap(const VkCtx& ctx, VkCommandBuffer cmd, const SharpHudShaders& sh, const MovedScene& s, const Motion& m, const uint32_t w[51], bool columns)
{
    const bool full = s.mW == s.W;
    Pool pool;
    pool.images = {{4u, &s.mv}, {5u, full ? &s.mv : &s.depth}, {95u, &m.map0}, {96u, &m.map1}};
    pool.buffers = {{8u, {&m.splat, VulkanPolicy::SharpSplatBytes(w, columns)}}};
    const Shader& shader = full ? sh.full[VulkanPolicy::kModeMotionMap][columns] : sh.map[columns];
    uint32_t gx = 0, gy = 0;
    VulkanPolicy::OpticalMotionMapGroups(s.mW, s.mH, gx, gy);
    Bind(cmd, shader.p, BindFrom(ctx, shader, pool), w, 204);
    vkCmdDispatch(cmd, gx, gy, 1);
    if (!s.model16) return;
    // And its flow, which doesn't need the map
    Pool flow;
    flow.buffers = {{0u, {&s.flow, s.flow.size}}, {9u, {&s.flowMoved, s.flowMoved.size}}, {80u, {&s.flowMap, s.flowMap.size}}};
    uint32_t push[VulkanPolicy::kFlowMapWords];
    VulkanPolicy::PackFlowMapConstants(w, push);
    VulkanPolicy::FlowMapGroups(s.fW, s.fH, gx, gy);
    Bind(cmd, sh.flowMap.p, BindFrom(ctx, sh.flowMap, flow), push, sizeof(push));
    vkCmdDispatch(cmd, gx, gy, 1);
}

// What the compositions read that doesn't depend on the option: a the older frame, b the newer one
static Pool ComposePool(const MovedScene& s, const Motion& m, const uint32_t w[51], bool columns, const Img& a, const Img& b, const Img& out)
{
    Pool p;
    p.images = {{0u, &s.net}, {11u, &a}, {12u, &b}, {20u, &a}, {21u, &b}, {27u, &m.map0}, {28u, &m.map1}, {29u, &s.mv}, {31u, &s.noise}, {64u, &out}};
    const Buf& flow = s.model16 ? s.flowMap : s.flow;
    p.buffers = {{5u, {&s.d18, s.d18.size}}, {6u, {&s.d19, s.d19.size}}, {7u, {&s.d20, s.d20.size}}, {17u, {&flow, flow.size}},
        {18u, {&m.splat, VulkanPolicy::SharpSplatBytes(w, columns)}}};
    return p;
}

static float Part(uint32_t v, uint32_t s) { return float((v >> s) & 1023u) / 1023.0f; }

// A pattern that moves by a known amount: the image in between is known too. Still, the sharp composition is the plain one; moving, it has
// to come closer to the real image. D3D12ComposeCompare.cpp has the same for D3D12's
static int RunSharpMotion(const VkCtx& ctx, const SharpHudShaders& sh10, const SharpHudShaders& sh8, const SharpHudShaders& sh16, const SharpHudShaders& sh168)
{
    using namespace VulkanPolicy;
    // full: motion vectors of the output's size, with a jitter that has to stay without effect. packed: an 8-bit output. flow: only the optical
    // flow says how it moves, and the network goes by that: there the sharp composition is the plain one
    struct Case { const char* name; float shift, t; bool full = false, packed = false; uint32_t W = 384, H = 216; bool model16 = false, flow = false; };
    constexpr Case cases[] = {{"still", 0.0f, 0.5f}, {"13px_t25", 13.0f, 0.25f}, {"37px_t50", 37.0f, 0.5f}, {"91px_t75", 91.0f, 0.75f},
        {"8bit_still", 0.0f, 0.5f, false, true}, {"8bit", 37.0f, 0.5f, false, true}, {"full_still", 0.0f, 0.5f, true}, {"full_t25", 13.0f, 0.25f, true},
        {"full_t50", 37.0f, 0.5f, true}, {"8bit_full", 37.0f, 0.5f, true, true}, {"odd", 37.0f, 0.5f, false, false, 385, 217},
        {"odd_full", 37.0f, 0.5f, true, false, 385, 217},
        {"flow_t25", 13.0f, 0.25f, false, false, 384, 216, false, true}, {"flow_t75", 37.0f, 0.75f, false, false, 384, 216, false, true},
        {"16_still", 0.0f, 0.5f, false, false, 384, 216, true}, {"16_13px_t25", 13.0f, 0.25f, false, false, 384, 216, true},
        {"16_91px_t75", 91.0f, 0.75f, false, false, 384, 216, true}, {"16_8bit", 37.0f, 0.5f, false, true, 384, 216, true},
        {"16_odd", 37.0f, 0.5f, false, false, 385, 217, true}, {"16_flow_t25", 13.0f, 0.25f, false, false, 384, 216, true, true},
        {"16_flow_t75", 37.0f, 0.75f, false, false, 384, 216, true, true}, {"16_flow_8bit", 13.0f, 0.5f, false, true, 384, 216, true, true}};
    const auto pattern = [](float x, float y) {
        return PackRgb10A2(0.5f + 0.4f * std::sin(x * 1.7f) * std::cos(y * 0.6f), 0.5f + 0.4f * std::sin((x + y) * 1.3f),
            0.5f + 0.4f * std::cos((x - y * 1.3f) * 1.1f), 1.0f);
    };
    int failures = 0;
    for (const auto& sc : cases)
    {
        const uint32_t W = sc.W, H = sc.H, step = sc.packed ? 5u : 1u; // a level of the output, in 10 bits
        const SharpHudShaders& sh = sc.model16 ? (sc.packed ? sh168 : sh16) : sc.packed ? sh8 : sh10;
        const VkFormat format = sc.packed ? VK_FORMAT_R8G8B8A8_UNORM : VK_FORMAT_A2B10G10R10_UNORM_PACK32;
        std::vector<uint32_t> a(size_t(W) * H), b(a.size()), real(a.size());
        for (uint32_t y = 0; y < H; ++y)
            for (uint32_t x = 0; x < W; ++x)
            {
                const size_t i = size_t(y) * W + x;
                a[i] = pattern(float(x), float(y));
                b[i] = pattern(float(x) - sc.shift, float(y));
                real[i] = pattern(float(x) - sc.shift * sc.t, float(y));
            }
        // The later frame with an interface: a solid panel, and one that is hardly there, which shows in part
        std::vector<uint32_t> full = b;
        for (uint32_t y = 40; y < 100; ++y)
            for (uint32_t x = 110; x < 270; ++x)
            {
                uint32_t& p = full[size_t(y) * W + x];
                if (x < 190) p = PackRgb10A2(0.9f, 0.1f, 0.2f, 1.0f);
                else if (x >= 200) p += 14u | (14u << 10) | (14u << 20); // the pattern stays far below 1
            }
        MovedScene s = MakeMovedScene(ctx, W, H, sc.full ? W : W / 2u, sc.full ? H : H / 2u, sc.flow ? 0.0f : sc.shift, {sc.shift, sc.t, sc.flow, sc.model16});
        const auto frame = [&](std::vector<uint32_t>& data) {
            Img im = ctx.CreateImg(W, H, 1, format, VK_IMAGE_USAGE_SAMPLED_BIT);
            const auto image = sc.packed ? ToRgba8(data) : data;
            ctx.UploadImg(im, image.data(), image.size() * 4u);
            if (sc.packed) data = FromRgba8(image);
            return im;
        };
        Img iA = frame(a), iB = frame(b), iFull = frame(full);
        Motion m = MakeMotion(ctx, s);
        Img out[5]; // plain; sharp by XeFG's splat and by the columns; and both with the interface added
        for (auto& o : out) o = ctx.CreateImg(W, H, 1, format, VK_IMAGE_USAGE_STORAGE_BIT);
        uint32_t given[51], w[51], c[18], plainPush[48], push[48];
        MovedConstants(s, sc.t, given, c);
        if (sc.full) { given[22] = FloatBits(0.4f); given[23] = FloatBits(-0.3f); }
        OpticalWarpWords(given, sc.full, w);
        if (sc.model16) PackOwn(c, w, true, plainPush); // its plain one is of the same source
        else PackOpticalComposeMapConstants(c, w, plainPush);
        PackOwn(c, w, sc.model16, push);
        if (sc.full) SetSharpJitter(given, push);
        uint32_t qx = 0, qy = 0;
        OpticalComposeQuadGroups((W + 7u) / 8u, (H + 7u) / 8u, qx, qy);
        ctx.Submit([&](VkCommandBuffer cmd) {
            for (const auto& o : out) ctx.TransitionToGeneral(cmd, o);
            ctx.TransitionToGeneral(cmd, m.map0);
            ctx.TransitionToGeneral(cmd, m.map1);
            for (const bool columns : {false, true})
            {
                if (columns && sc.model16) break;
                RecordSplat(ctx, cmd, sh, s, m, sc.t, columns);
                RecordMap(ctx, cmd, sh, s, m, w, columns);
                Barrier(cmd);
                if (!columns)
                {
                    Bind(cmd, sh.quads.p, BindFrom(ctx, sh.quads, ComposePool(s, m, w, columns, iA, iB, out[0])), plainPush, 192);
                    vkCmdDispatch(cmd, qx, qy, 1);
                }
                SetSharpSplat(w, columns, push);
                for (uint32_t i = 0; i < 2u; ++i)
                {
                    Pool pool = ComposePool(s, m, w, columns, iA, iB, out[1u + i * 2u + columns]);
                    if (i) { pool.images[8u] = &iB; pool.images[10u] = &iFull; }
                    const Shader& shader = i ? sh.Sharp(kSharpQuadsHudless, kModeSharpFullHudless, sc.full, columns)
                                             : sh.Sharp(kSharpQuads, kModeSharpFull, sc.full, columns);
                    Bind(cmd, shader.p, BindFrom(ctx, shader, pool), push, 192);
                    vkCmdDispatch(cmd, qx, qy, 1);
                }
                Barrier(cmd);
            }
        });
        std::vector<uint32_t> got[5];
        for (int i = 0; i < 5; ++i)
        {
            got[i] = ctx.ReadbackImgU32(out[sc.model16 && i && i % 2 == 0 ? i - 1 : i], size_t(W) * H);
            if (sc.packed) got[i] = FromRgba8(got[i]);
        }
        // XeFG's mode 4 of the sharp image on the CPU. That one is rounded already, so it may be a level or two off. From an 8-bit image it is
        // worked out with the levels that the shader reads, not with those rounded to 10 bits: how much of the interface there is goes by
        // twenty times the distance between two images, and made five levels of that rounding
        const auto level = [&](uint32_t v, uint32_t k) { return sc.packed ? std::round(Part(v, k * 10u) * 255.0f) / 255.0f : Part(v, k * 10u); };
        std::vector<uint32_t> expected(a.size());
        for (size_t i = 0; i < expected.size(); ++i)
        {
            float apart = 0.0f, rgb[3]{};
            for (uint32_t k = 0; k < 3u; ++k) { const float d = level(b[i], k) - level(full[i], k); apart += d * d; }
            const float far = std::clamp(std::sqrt(apart) * 20.0f, 0.0f, 1.0f), share = 1.0f - far * far * (3.0f - 2.0f * far);
            for (uint32_t k = 0; k < 3u; ++k) rgb[k] = share * (level(got[1][i], k) - level(b[i], k)) + level(full[i], k);
            expected[i] = PackRgb10A2(rgb[0], rgb[1], rgb[2], 1.0f);
        }
        const auto away = [&](const std::vector<uint32_t>& image) {
            double sum = 0.0;
            uint64_t n = 0;
            for (uint32_t y = 16; y + 16u < H; ++y)
                for (uint32_t x = 104; x + 104u < W; ++x, n += 3u)
                    for (uint32_t k = 0; k < 30u; k += 10u)
                        sum += std::abs(int32_t((image[size_t(y) * W + x] >> k) & 1023u) - int32_t((real[size_t(y) * W + x] >> k) & 1023u));
            return sum / double(n);
        };
        const double plainAway = away(got[0]), sharpAway = away(got[1]);
        const ImgDiff d = CompareRgb10A2(got[0], got[1]), added = CompareRgb10A2(expected, got[3]), seen = CompareRgb10A2(got[1], got[3]);
        const uint64_t columnsApart = CompareU32Exact(got[1], got[2]) + CompareU32Exact(got[3], got[4]);
        // Both are near the real image, which they are not when a constant is in the wrong place
        const bool ok = columnsApart == 0u && added.maxDiff <= 2u * step && seen.diffPixels > 60u * 80u &&
            (sc.shift == 0.0f ? d.maxDiff <= step && plainAway < 2.0
                : sc.flow ? d.maxDiff <= step && plainAway < 120.0 : sharpAway < plainAway * 0.9 && plainAway < 120.0);
        failures += !ok;
        std::printf("sharp %-12s: from the real image plain=%.2f sharp=%.2f, sharp against plain max=%u, by columns %llu px apart, interface added max=%u (%llu px have it) %s\n",
            sc.name, plainAway, sharpAway, d.maxDiff, static_cast<unsigned long long>(columnsApart), added.maxDiff,
            static_cast<unsigned long long>(seen.diffPixels), ok ? "OK" : "FAIL");
        for (auto& o : out) ctx.DestroyImg(o);
        ctx.DestroyImg(iA); ctx.DestroyImg(iB); ctx.DestroyImg(iFull);
        DestroyMotion(ctx, m);
        DestroyMovedScene(ctx, s);
        vkResetDescriptorPool(ctx.device, ctx.descPool, 0);
    }
    return failures;
}

struct HudCase
{
    const char* name;
    uint32_t W, H, mW, mH;
    std::vector<uint8_t> moves; // of each pair
    bool sharp, columns;
    uint32_t frames;            // generated between a pair
    uint32_t reset = ~0u;       // a pair after which nothing is remembered
    bool packed = false;        // an 8-bit output
    bool map = false;           // with a map in the interface, which scrolls: between two frames neither has it as it is
    bool model16 = false;
    bool flow = false;          // the network goes by the optical flow, which says the same as the vectors. For frames = 1
    bool dot = false;           // no interface but a label and an aiming dot in the middle, where tiles meet, over a bright scene
    bool made = false;          // by the frames without interface that it makes
};

// Cleaner UI over a scene that moves by a known amount with an interface that doesn't: the image in between is known
static bool RunCleanerUiCase(const VkCtx& ctx, const SharpHudShaders& sh, const HudCase& hc)
{
    using namespace VulkanPolicy;
    const bool full = hc.mW == hc.W;
    const VkFormat colour = hc.packed ? VK_FORMAT_B8G8R8A8_UNORM : VK_FORMAT_A2B10G10R10_UNORM_PACK32;
    const auto upload = [&](const Img& to, const std::vector<uint32_t>& image) {
        const auto data = hc.packed ? ToRgba8(image) : image;
        ctx.UploadImg(to, data.data(), data.size() * 4u);
    };
    const auto read = [&](const Img& from) {
        const auto image = ctx.ReadbackImgU32(from, size_t(hc.W) * hc.H);
        return hc.packed ? FromRgba8(image) : image;
    };
    const uint32_t W = hc.W, H = hc.H, tx = DeltaHudGroups(W, 16u), ty = DeltaHudGroups(H, 16u), tiles = tx * ty;
    const uint32_t pairs = static_cast<uint32_t>(hc.moves.size());
    constexpr float Shift = 12.0f;
    const auto scene = [](float x, float y, float* rgb) {
        rgb[0] = 0.45f + 0.18f * std::sin(x * 0.31f + 0.7f * std::sin(y * 0.11f)) + 0.17f * std::sin(x * 0.083f + y * 0.21f);
        rgb[1] = 0.45f + 0.18f * std::sin(x * 0.27f + y * 0.09f) + 0.17f * std::cos(x * 0.071f - y * 0.19f);
        rgb[2] = 0.45f + 0.18f * std::cos(x * 0.23f - y * 0.13f) + 0.17f * std::sin(x * 0.059f + y * 0.15f);
    };
    // The interface: a panel with lines, a translucent one, a thin translucent cross and a cyan mark. 0 where there's none. And with map
    // one that scrolls the other way, a quarter as fast
    const int32_t cx = int32_t(W / 2u), cy = int32_t(H / 2u);
    const auto hud = [&](int32_t x, int32_t y, float* rgb, float offset) -> float {
        if (hc.dot)
        {
            // Something that only an interface can be, elsewhere: a dot alone may as well be of the scene (build80/DeltaHud.comp, v17)
            if (x >= 24 && x < 56 && y >= 24 && y < 40) { rgb[0] = rgb[1] = rgb[2] = (y / 3) % 2 ? 0.95f : 0.05f; return 1.0f; }
            rgb[0] = rgb[1] = rgb[2] = 1.0f;
            return x >= cx - 2 && x < cx + 2 && y >= cy - 2 && y < cy + 2 ? 1.0f : 0.0f;
        }
        if (hc.map && x >= int32_t(W) - 104 && x < int32_t(W) - 40 && y >= int32_t(H) - 72 && y < int32_t(H) - 24)
        {
            const int32_t at = x + int32_t(offset / 4.0f);
            const float street = at % 13 < 2 || (y + at / 26) % 11 < 2 ? 0.85f : (at / 13 + y / 11) % 2 ? 0.3f : 0.18f;
            rgb[0] = street; rgb[1] = street * 0.9f; rgb[2] = street * 0.7f;
            return 1.0f;
        }
        if (x >= 24 && x < 88 && y >= 24 && y < 56) { rgb[0] = rgb[1] = rgb[2] = (y / 3) % 2 ? 0.95f : 0.05f; return 1.0f; }
        if (x >= int32_t(W) - 104 && x < int32_t(W) - 40 && y >= 24 && y < 56) { rgb[0] = rgb[1] = rgb[2] = 0.1f; return 0.5f; }
        if ((x == cx && std::abs(y - cy) <= 12) || (y == cy && std::abs(x - cx) <= 12)) { rgb[0] = rgb[1] = rgb[2] = 1.0f; return 0.6f; }
        if (x >= 40 && x < 52 && std::abs(y - int32_t(H) + 40) < 6) { rgb[0] = 0.0f; rgb[1] = rgb[2] = 1.0f; return 1.0f; }
        return 0.0f;
    };
    std::vector<uint8_t> nearHud(size_t(W) * H);
    for (int32_t y = 0; y < int32_t(H); ++y)
        for (int32_t x = 0; x < int32_t(W); ++x)
        {
            float c[3];
            if (hud(x, y, c, 0.0f) > 0.0f)
                for (int32_t d = -int32_t(Shift); d <= int32_t(Shift); ++d)
                    if (x + d >= 0 && x + d < int32_t(W)) nearHud[size_t(y) * W + size_t(x + d)] = 1u;
        }
    const auto frame = [&](float offset) {
        std::vector<uint32_t> image(size_t(W) * H);
        for (uint32_t y = 0; y < H; ++y)
            for (uint32_t x = 0; x < W; ++x)
            {
                float s[3], u[3];
                scene(float(x) - offset, float(y), s);
                if (hc.dot) for (float& c : s) c = 0.7f + 0.55f * (c - 0.45f);
                const float a = hud(int32_t(x), int32_t(y), u, offset);
                if (a > 0.0f) for (int i = 0; i < 3; ++i) s[i] += (u[i] - s[i]) * a;
                image[size_t(y) * W + x] = PackRgb10A2(s[0], s[1], s[2], 1.0f);
            }
        return image;
    };

    MovedScene still = MakeMovedScene(ctx, W, H, hc.mW, hc.mH, 0.0f, {0.0f, 0.5f, hc.flow, hc.model16}),
        moved = MakeMovedScene(ctx, W, H, hc.mW, hc.mH, Shift, {Shift, 0.5f, hc.flow, hc.model16});
    Motion motion = MakeMotion(ctx, moved);
    // What the mod keeps (CommandList::EnsureHudImages)
    const auto make = [&](uint32_t pixels, VkFormat format) {
        return ctx.CreateImg(DeltaHudGroups(W, pixels), DeltaHudGroups(H, pixels), 1, format, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
    };
    Img masks[2], wides[2], ways[2], layers[2], scenes = make(1u, VK_FORMAT_R32_UINT), tileMarks = make(16u, VK_FORMAT_R8_UNORM);
    for (int i = 0; i < 2; ++i)
    {
        masks[i] = make(2u, VK_FORMAT_R8G8_UNORM);
        wides[i] = make(4u, VK_FORMAT_R8G8_UNORM);
        ways[i] = make(16u, VK_FORMAT_R8G8_UNORM);
        layers[i] = make(1u, VK_FORMAT_R16G16B16A16_SFLOAT);
    }
    // And with the frames without interface that it makes
    Img mades[2], madesRead[2], madeTiles[2], madeSmalls[2];
    for (int i = 0; hc.made && i < 2; ++i)
    {
        mades[i] = ctx.CreateImg(W, H, 1, VK_FORMAT_R32_UINT, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, false, true);
        madesRead[i] = ctx.ReadAs(mades[i], VK_FORMAT_A2B10G10R10_UNORM_PACK32);
        madeTiles[i] = make(16u, VK_FORMAT_R8G8_UNORM);
        madeSmalls[i] = make(4u, VK_FORMAT_R8_UNORM);
    }
    constexpr uint32_t Guard = 64u, GuardValue = 0xA5A55A5Au;
    const uint32_t listWords = static_cast<uint32_t>(DeltaHudListsBytes(W, H) / 4u);
    Buf lists{}, madeLists{};
    for (Buf* b : {&lists, &madeLists})
    {
        *b = ctx.CreateBuf((size_t(listWords) + Guard) * 4u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
        std::vector<uint32_t> zero(size_t(listWords) + Guard);
        std::fill(zero.end() - Guard, zero.end(), GuardValue);
        ctx.UploadBuf(*b, zero.data(), zero.size() * 4u);
    }
    std::vector<Img> on(hc.frames), off(hc.frames);
    for (auto* v : {&on, &off})
        for (auto& i : *v) i = ctx.CreateImg(W, H, 1, colour, VK_IMAGE_USAGE_STORAGE_BIT);
    ctx.Submit([&](VkCommandBuffer cmd) {
        // New images are cleared in the mod
        std::vector<const Img*> all{&scenes, &tileMarks, &motion.map0, &motion.map1};
        for (int i = 0; i < 2; ++i) for (const Img* im : {&masks[i], &wides[i], &ways[i], &layers[i]}) all.push_back(im);
        for (int i = 0; hc.made && i < 2; ++i) for (const Img* im : {&mades[i], &madeTiles[i], &madeSmalls[i]}) all.push_back(im);
        for (auto* v : {&on, &off}) for (auto& i : *v) all.push_back(&i);
        const VkClearColorValue zero{};
        const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        for (const Img* im : all)
        {
            ctx.TransitionToGeneral(cmd, *im);
            vkCmdClearColorImage(cmd, im->img, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &range);
        }
        Barrier(cmd);
    });

    float offset = 0.0f;
    Img frames[2];
    for (auto& f : frames) f = ctx.CreateImg(W, H, 1, colour, VK_IMAGE_USAGE_SAMPLED_BIT);
    upload(frames[0], frame(0.0f));
    uint32_t qx = 0, qy = 0;
    OpticalComposeQuadGroups((W + 7u) / 8u, (H + 7u) / 8u, qx, qy);

    uint64_t lit = 0, shifting = 0, byLayer = 0, badTiles = 0, headers = 0, stillWrong = 0, better = 0, worse = 0, hudCount = 0, past = 0;
    double most[3]{}, hudOff = 0.0, hudOn = 0.0; // tiles of a moving pair, in %: by the mask, by the layer, and of the layer's pass
    bool firstAll = true, forgot = true;
    uint32_t pair = 0, committed = 0, current = 0;
    for (uint32_t p = 0; p < pairs; ++p)
    {
        const bool moves = hc.moves[p] != 0u;
        const MovedScene& s = moves ? moved : still;
        const float from = offset;
        offset += moves ? Shift : 0.0f;
        const Img &older = frames[p & 1u], &newer = frames[(p & 1u) ^ 1u];
        upload(newer, frame(offset));
        pair = OpticalD3d12Policy::NextHudPair(pair, p == hc.reset);
        const bool remembered = OpticalD3d12Policy::HudHistoryValid(pair, committed, true, true);
        // As CommandList::PrepareCleanerUi does it: the passes with the pair's first frame, the lists of the compositions with each
        const uint32_t now = current ^ 1u, before = current;
        const auto shot = [&](uint32_t f) { return float(f + 1u) / float(hc.frames + 1u); };
        ctx.Submit([&](VkCommandBuffer cmd) {
            for (uint32_t f = 0; f < hc.frames; ++f)
            {
                uint32_t w[51], c[18], plainPush[48], push[48], passPush[48];
                MovedConstants(s, shot(f), w, c);
                if (hc.model16) PackOwn(c, w, true, plainPush);
                else PackOpticalComposeMapConstants(c, w, plainPush);
                PackOwn(c, w, hc.model16, push);
                if (hc.sharp) SetSharpSplat(w, hc.columns, push);
                std::memcpy(passPush, push, sizeof(push));
                passPush[31] = DeltaHudStamp(pair, f == 0u && remembered);
                RecordSplat(ctx, cmd, sh, s, motion, shot(f), hc.columns);
                // DeferredWindow::Commit: the lists, the map and the mask, then a pass after the other
                uint32_t start[kHudLists][4];
                for (auto& l : start) std::memcpy(l, kHudListStart, sizeof(l));
                vkCmdUpdateBuffer(cmd, lists.buf, 0, sizeof(start), start);
                vkCmdUpdateBuffer(cmd, madeLists.buf, 0, sizeof(start), start);
                RecordMap(ctx, cmd, sh, s, motion, w, hc.columns);
                const std::pair<const Buf*, VkDeviceSize> listRange{&lists, VkDeviceSize(listWords) * 4u}, madeRange{&madeLists, VkDeviceSize(listWords) * 4u};
                const auto pass = [&](uint32_t shader, std::map<uint32_t, const Img*> images, uint32_t x, uint32_t y, bool byMade = false) {
                    Pool pool = ComposePool(s, motion, w, hc.columns, older, newer, on[f]);
                    pool.buffers[32u] = byMade ? madeRange : listRange;
                    for (const auto& [b, im] : images) pool.images[b] = im;
                    Bind(cmd, sh.all[shader].p, BindFrom(ctx, sh.all[shader], pool), passPush, 192);
                    if (x) vkCmdDispatch(cmd, x, y, 1);
                    else vkCmdDispatchIndirect(cmd, lists.buf, DeltaHudListAt(kHudListTrial));
                };
                if (f == 0u)
                {
                    pass(kHudMask, {{8u, &layers[before]}, {13u, &masks[before]}, {64u, &masks[now]}, {80u, &tileMarks}}, tx, ty);
                    if (hc.made)
                    {
                        pass(kHudMadeRaw, {{64u, &mades[now]}}, DeltaHudGroups(W, 8u), DeltaHudGroups(H, 8u));
                        if (!remembered) pass(kHudMadeRaw, {{21u, &older}, {64u, &mades[before]}}, DeltaHudGroups(W, 8u), DeltaHudGroups(H, 8u));
                    }
                    Barrier(cmd);
                    pass(kHudGrow, {{8u, &wides[before]}, {11u, &ways[before]}, {13u, &masks[now]}, {64u, &wides[now]}, {15u, &tileMarks}},
                        DeltaHudGroups(W, 32u), DeltaHudGroups(H, 32u));
                    Barrier(cmd);
                    pass(kHudNear, {{11u, &ways[before]}, {13u, &wides[now]}, {80u, &ways[now]}}, DeltaHudGroups(tx, 8u), DeltaHudGroups(ty, 8u));
                    Barrier(cmd);
                    pass(kHudLayer, {{8u, &layers[before]}, {11u, &ways[before]}, {13u, &wides[now]}, {64u, &layers[now]}, {15u, &masks[now]}, {80u, &ways[now]}, {97u, &scenes}}, 0u, 0u);
                    for (uint32_t i = 0; hc.made && i < (remembered ? 2u : 1u); ++i)
                    {
                        Barrier(cmd);
                        const uint32_t to = i ? before : now;
                        pass(i ? kHudMadeOlder : kHudMade, {{8u, &layers[before]}, {9u, &layers[now]}, {10u, &madesRead[to ^ 1u]}, {15u, &masks[now]},
                            {64u, &mades[to]}, {97u, &scenes}}, 0u, 0u);
                    }
                }
                Barrier(cmd);
                if (hc.made)
                {
                    passPush[0] = 2u * now; passPush[1] = 4u;
                    if (f == 0u)
                    {
                        pass(kHudBareMade, {{2u, &ways[now]}, {3u, &madesRead[before]}, {4u, &madesRead[now]}, {11u, &madeTiles[before]}, {64u, &madeTiles[now]},
                            {80u, &madeSmalls[now]}}, tx, ty, true);
                        Barrier(cmd);
                    }
                    pass(kHudTilesBare, {{8u, &madeSmalls[before]}, {9u, &madeSmalls[now]}, {13u, &madeTiles[before]}, {15u, &madeTiles[now]}},
                        DeltaHudGroups(tx, 8u), DeltaHudGroups(ty, 8u), true);
                }
                else
                    pass(kHudTiles, {{11u, &ways[now]}, {15u, &tileMarks}}, DeltaHudGroups(tx, 8u), DeltaHudGroups(ty, 8u));
                Barrier(cmd);
                Pool pool = ComposePool(s, motion, w, hc.columns, older, newer, on[f]);
                pool.buffers[32u] = hc.made ? madeRange : listRange;
                pool.images[2u] = &wides[now]; pool.images[3u] = &layers[before]; pool.images[4u] = &layers[now]; pool.images[13u] = &masks[now];
                if (hc.made) { pool.images[3u] = &madesRead[before]; pool.images[4u] = &madesRead[now]; }
                const uint32_t columns = hc.columns ? 1u : 0u;
                for (const auto& [shader, list] : {std::pair{hc.sharp ? &sh.Sharp(kSharpQuadsList, kModeSharpFullList, full, columns) : &sh.all[kQuadsList], uint32_t(kHudListPlain)},
                         std::pair{hc.sharp ? &sh.Sharp(kSharpQuadsHud, kModeSharpFullHud, full, columns) : &sh.all[kQuadsHud], uint32_t(kHudListMask)},
                         std::pair{&sh.all[hc.made ? kQuadsMade : kQuadsLayer], uint32_t(kHudListLayer)},
                         std::pair{&sh.all[kQuadsReadsMade], uint32_t(kHudListReads)}})
                {
                    if (hc.made ? list == kHudListMask : list == kHudListReads) continue; // none of it sways, and the others have none that only read
                    Bind(cmd, shader->p, BindFrom(ctx, *shader, pool), push, 192);
                    vkCmdDispatchIndirect(cmd, (hc.made ? madeLists : lists).buf, DeltaHudListAt(list));
                }
                // Without the option
                const Shader& plain = hc.sharp ? sh.Sharp(kSharpQuads, kModeSharpFull, full, columns) : sh.quads;
                Bind(cmd, plain.p, BindFrom(ctx, plain, ComposePool(s, motion, w, hc.columns, older, newer, off[f])), hc.sharp ? push : plainPush, 192);
                vkCmdDispatch(cmd, qx, qy, 1);
                Barrier(cmd);
            }
        });
        current = now;
        committed = pair;
        vkResetDescriptorPool(ctx.device, ctx.descPool, 0);

        // The lists are the last frame's, but for the trial's, which only the first one writes
        auto L = ReadbackBufU32(ctx, lists, size_t(listWords) + Guard);
        if (hc.made)
        {
            // The compositions' are others, and the trial's isn't in those
            auto own = ReadbackBufU32(ctx, madeLists, size_t(listWords) + Guard);
            std::copy_n(L.begin() + 12, 4, own.begin() + 12);
            for (uint32_t i = 0; i < Guard; ++i) past += L[listWords + i] != GuardValue;
            L = std::move(own);
        }
        std::vector<uint8_t> seen(tiles);
        for (const uint32_t l : {uint32_t(kHudListPlain), uint32_t(kHudListMask), uint32_t(kHudListLayer), uint32_t(kHudListReads)}) // none is drawn in both here
            for (uint32_t i = 0; i < std::min(L[l * 4u + 3u], tiles); ++i)
            {
                // The bits that aren't the tile's are for the ones by the layer: over a light, and with interface that moves. By the frames without
                // it they say other things, and one more does, and the plain ones have them too
                const uint32_t t = L[DeltaHudListAt(kHudLists) / 4u + l * tiles + i], x = t & (hc.made ? 0x3FFFu : 0x7FFFu), y = t >> 16u & 0x7FFFu;
                if (x < tx && y < ty && (l == 2u || hc.made || !(t & 0x80008000u))) ++seen[size_t(y) * tx + x]; else ++badTiles;
                if (l == 2u && !hc.made) { lit += t >> 31u; shifting += t >> 15u & 1u; }
                byLayer += l >= 2u;
            }
        for (const uint8_t n : seen) badTiles += n != 1u;
        for (uint32_t l = 0; l < kHudLists; ++l) headers += L[l * 4u] != 64u || L[l * 4u + 1u] != (L[l * 4u + 3u] + 63u) / 64u || L[l * 4u + 2u] != 1u;
        for (uint32_t i = 0; i < Guard; ++i) past += L[listWords + i] != GuardValue;
        const uint32_t told = L[kHudListLayer * 4u + 3u] + L[kHudListReads * 4u + 3u];
        if (hc.frames == 1u)
        {
            // Nothing known: the layer starts everywhere, and no composition goes by it
            if (p == 0u) firstAll = L[15] == tiles && told == 0u;
            if (p == hc.reset) forgot = L[15] == tiles;
        }
        if (moves)
        {
            most[0] = std::max(most[0], 100.0 * (hc.made ? told : L[7]) / tiles);
            most[1] = std::max(most[1], 100.0 * told / tiles);
            if (p > 1u && p != hc.reset) most[2] = std::max(most[2], 100.0 * L[15] / tiles);
        }
        // It takes some pairs to find it
        const bool known = p >= 6u && hc.moves[p - 4u] && !(p >= hc.reset && p < hc.reset + 6u);
        if (moves && !known) continue;
        for (uint32_t f = 0; f < hc.frames; ++f)
        {
            const auto iOn = read(on[f]), iOff = read(off[f]);
            if (!moves)
            {
                stillWrong += CompareRgb10A2(iOn, iOff).maxDiff > (hc.packed ? 5u : 1u);
                continue;
            }
            const auto real = frame(from + Shift * shot(f));
            const auto away = [&](const std::vector<uint32_t>& image, size_t i) {
                double sum = 0.0;
                for (uint32_t k = 0; k < 30u; k += 10u) sum += std::abs(int32_t((image[i] >> k) & 1023u) - int32_t((real[i] >> k) & 1023u));
                return sum / 3.0;
            };
            for (uint32_t by = 1; by + 1u < H / 8u; ++by)
                for (uint32_t bx = 2; bx + 2u < W / 8u; ++bx)
                {
                    double a = 0.0, b = 0.0;
                    for (uint32_t i = 0; i < 64u; ++i)
                    {
                        const size_t at = size_t(by * 8u + i / 8u) * W + bx * 8u + i % 8u;
                        const double x = away(iOff, at), y = away(iOn, at);
                        a += x; b += y;
                        if (nearHud[at]) { hudOff += x; hudOn += y; ++hudCount; }
                    }
                    if (std::abs(a - b) > 16.0 * 64.0) ++(b < a ? better : worse);
                }
        }
    }

    const double gain = hudOff > 0.0 ? 100.0 * (1.0 - hudOn / hudOff) : 0.0;
    const bool ok = !badTiles && !headers && !past && !stillWrong && firstAll && forgot && most[0] > 0.0 &&
        (!hudCount || (gain >= (hc.map ? 25.0 : 40.0) && worse * (hc.map ? 5u : 10u) <= better && most[1] > 0.0)) && (hc.made || hc.map == (shifting != 0u));
    std::printf("cleaner ui %-13s: pairs=%u frames=%u tiles=%u mask=%.1f%% layer=%.1f%% (%.0f%% over a light, %.0f%% moving) trial=%.1f%% | bad tiles=%llu headers=%llu past=%llu still=%llu first=%d forgot=%d"
        " | interface: off=%.1f on=%.1f (%.0f%% less), blocks better=%llu worse=%llu %s\n",
        hc.name, pairs, hc.frames, tiles, most[0], most[1], 100.0 * double(lit) / double(std::max<uint64_t>(byLayer, 1u)), 100.0 * double(shifting) / double(std::max<uint64_t>(byLayer, 1u)),
        most[2], static_cast<unsigned long long>(badTiles), static_cast<unsigned long long>(headers),
        static_cast<unsigned long long>(past), static_cast<unsigned long long>(stillWrong), firstAll, forgot, hudCount ? hudOff / double(hudCount) : 0.0,
        hudCount ? hudOn / double(hudCount) : 0.0, gain, static_cast<unsigned long long>(better), static_cast<unsigned long long>(worse), ok ? "OK" : "FAIL");
    std::fflush(stdout);

    for (int i = 0; i < 2; ++i) for (Img* im : {&masks[i], &wides[i], &ways[i], &layers[i], &frames[i]}) ctx.DestroyImg(*im);
    for (auto* v : {&on, &off}) for (auto& i : *v) ctx.DestroyImg(i);
    for (int i = 0; i < 2; ++i) for (Img* im : {&madesRead[i], &mades[i], &madeTiles[i], &madeSmalls[i]}) ctx.DestroyImg(*im);
    ctx.DestroyImg(scenes); ctx.DestroyImg(tileMarks);
    ctx.DestroyBuf(lists); ctx.DestroyBuf(madeLists);
    DestroyMotion(ctx, motion);
    DestroyMovedScene(ctx, still); DestroyMovedScene(ctx, moved);
    return ok;
}

static int RunSharpHudHarness(const VkCtx& ctx, const std::string& stockDir, const std::string& deltaDir)
{
    using namespace VulkanPolicy;
    // As Device::CreateSharpHudPipelines makes them, of the composition for outputs of 10 bits and of the one for 8, and of either model
    const auto load = [&](bool packed, bool model16) {
        SharpHudShaders sh;
        sh.packed = packed;
        sh.model16 = model16;
        for (uint32_t i = 0; i < kSharpHudShaders; ++i)
        {
            const uint32_t own = model16 ? Model16ShaderFor(i) : kModel16Shaders;
            sh.all[i] = LoadShader(ctx, deltaDir + "/" + (own < kModel16Shaders ? kModel16ShaderNames[own] : kSharpHudShaderNames[i]) + ".spv", {}, packed && i <= kQuadsReadsMade);
        }
        sh.quads = LoadShader(ctx, deltaDir + "/" + (model16 ? kModel16ShaderNames[kM16Quads] : "DeltaComposeQuads") + ".spv", {}, packed);
        sh.flowMap = LoadShader(ctx, deltaDir + "/" + kModel16ShaderNames[kM16FlowMap] + ".spv", {}, false, kFlowMapWords * 4u);
        for (uint32_t columns = 0; columns < 2u; ++columns)
        {
            sh.map[columns] = LoadShader(ctx, deltaDir + (columns ? "/DeltaMotionMapColumns.spv" : "/DeltaMotionMap.spv"), {}, false, 204);
            sh.splat[columns] = LoadShader(ctx, columns ? deltaDir + "/DeltaSplatStandard.spv" : stockDir + "/7463.spv", {}, false, 40);
            for (uint32_t i = 0; i < kModeShaders; ++i)
            {
                const std::string path = deltaDir + "/" + kModeShaderNames[i] + ".spv";
                sh.full[i][columns] = i == kModeMotionMap ? LoadShader(ctx, path, {0u, 1u, columns}, false, 204) : LoadShader(ctx, path, {columns}, packed);
            }
        }
        return sh;
    };
    SharpHudShaders sh10 = load(false, false), sh8 = load(true, false), sh16 = load(false, true), sh168 = load(true, true);

    int failures = RunSharpMotion(ctx, sh10, sh8, sh16, sh168);
    std::vector<uint8_t> turns(48, 1); // turning, still and turning again
    std::fill(turns.begin() + 20, turns.begin() + 32, uint8_t(0));
    const std::vector<uint8_t> few(3, 1), twelve(12, 1);
    const HudCase cases[] = {
        {"turning", 384, 216, 192, 108, turns, false, false, 1u},
        {"sharp", 384, 216, 192, 108, twelve, true, false, 1u},
        {"columns", 384, 216, 192, 108, twelve, true, true, 1u},
        {"3x", 384, 216, 192, 108, twelve, false, true, 2u},
        {"3x_sharp", 384, 216, 192, 108, twelve, true, true, 2u},
        {"cut", 384, 216, 192, 108, std::vector<uint8_t>(18, 1), false, false, 1u, 9u},
        {"map", 384, 216, 192, 108, turns, false, false, 1u, ~0u, false, true},
        {"map_sharp", 384, 216, 192, 108, turns, true, true, 1u, ~0u, false, true},
        {"1080p", 1920, 1080, 960, 540, few, false, false, 1u},
        {"1440p", 2560, 1440, 1280, 720, few, true, true, 1u},
        {"8bit", 384, 216, 192, 108, twelve, false, false, 1u, ~0u, true},
        {"8bit_sharp", 384, 216, 192, 108, twelve, true, true, 1u, ~0u, true},
        {"full", 384, 216, 384, 216, twelve, false, true, 1u},
        {"full_sharp", 384, 216, 384, 216, twelve, true, false, 1u},
        {"8bit_full", 384, 216, 384, 216, twelve, true, true, 1u, ~0u, true},
        {"odd", 401, 219, 200, 109, twelve, true, true, 1u},
        {"dot", 384, 216, 192, 108, turns, false, false, 1u, ~0u, false, false, false, false, true},
        {"dot_corner", 384, 224, 192, 112, turns, true, true, 1u, ~0u, false, false, false, false, true},
        {"flow", 384, 216, 192, 108, twelve, false, false, 1u, ~0u, false, false, false, true},
        {"16", 384, 216, 192, 108, turns, false, false, 1u, ~0u, false, false, true},
        {"16_sharp", 384, 216, 192, 108, twelve, true, false, 1u, ~0u, false, false, true},
        {"16_3x_sharp", 384, 216, 192, 108, twelve, true, false, 2u, ~0u, false, false, true},
        {"16_map", 384, 216, 192, 108, turns, false, false, 1u, ~0u, false, true, true},
        {"16_8bit", 384, 216, 192, 108, twelve, true, false, 1u, ~0u, true, false, true},
        {"16_odd", 401, 219, 200, 109, twelve, true, false, 1u, ~0u, false, false, true},
        {"16_flow", 384, 216, 192, 108, twelve, false, false, 1u, ~0u, false, false, true, true},
        {"16_flow_sharp", 384, 216, 192, 108, twelve, true, false, 1u, ~0u, false, false, true, true},
        {"16_dot", 384, 224, 192, 112, turns, true, false, 1u, ~0u, false, false, true, false, true},
        // By the frames without interface that it makes, which is how the mod does it. The ones above are for a driver that refuses those pipelines
        {"made", 384, 216, 192, 108, turns, false, false, 1u, ~0u, false, false, false, false, false, true},
        {"made_sharp", 384, 216, 192, 108, twelve, true, false, 1u, ~0u, false, false, false, false, false, true},
        {"made_3x_sharp", 384, 216, 192, 108, twelve, true, true, 2u, ~0u, false, false, false, false, false, true},
        {"made_cut", 384, 216, 192, 108, std::vector<uint8_t>(18, 1), false, false, 1u, 9u, false, false, false, false, false, true},
        {"made_map", 384, 216, 192, 108, turns, false, false, 1u, ~0u, false, true, false, false, false, true},
        {"made_8bit", 384, 216, 192, 108, twelve, false, false, 1u, ~0u, true, false, false, false, false, true},
        {"made_odd", 401, 219, 200, 109, twelve, true, true, 1u, ~0u, false, false, false, false, false, true},
        {"made_dot", 384, 216, 192, 108, turns, false, false, 1u, ~0u, false, false, false, false, true, true},
        {"made_1080p", 1920, 1080, 960, 540, few, false, false, 1u, ~0u, false, false, false, false, false, true},
        {"16_made", 384, 216, 192, 108, turns, false, false, 1u, ~0u, false, false, true, false, false, true},
        {"16_made_flow", 384, 216, 192, 108, twelve, true, false, 1u, ~0u, false, false, true, true, false, true},
    };
    for (const auto& hc : cases) failures += !RunCleanerUiCase(ctx, hc.model16 ? (hc.packed ? sh168 : sh16) : hc.packed ? sh8 : sh10, hc);
    for (SharpHudShaders* sh : {&sh10, &sh8, &sh16, &sh168})
    {
        for (auto& s : sh->all) ctx.DestroyPipe(s.p);
        for (auto& of : sh->full) for (auto& s : of) ctx.DestroyPipe(s.p);
        for (Shader* s : {&sh->quads, &sh->map[0], &sh->map[1], &sh->splat[0], &sh->splat[1], &sh->flowMap}) ctx.DestroyPipe(s->p);
    }
    std::printf("SharpHud harness summary: failures=%d\n", failures);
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

    const auto without = [](std::vector<VkDescriptorSetLayoutBinding> all, std::initializer_list<uint32_t> bindings) {
        std::erase_if(all, [&](const auto& b) { return std::find(bindings.begin(), bindings.end(), b.binding) != bindings.end(); });
        return all;
    };
    // XeFG's own, by VulkanPolicy::kOpticalModes: no depth for motion vectors of the output's size, and an image less for 8-bit outputs.
    // Model 16's has the depth and the noise one further, and the flow that was moved to the time of the frame
    std::map<uint32_t, Pipe> stock;
    for (const auto& m : VulkanPolicy::kOpticalModes)
    {
        auto bindings = m.composition ? bStock7475 : bWarpAll;
        if (m.full || m.model16) bindings = without(bindings, {5u});
        if (m.model16) { bindings.push_back(B(7, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE)); bindings.push_back(B(9, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)); }
        if (m.packed) bindings = without(bindings, {m.composition ? 4u : 68u});
        stock[m.program] = ctx.CreatePipeline(stockDir + "/" + std::to_string(m.program) + ".spv", bindings, m.composition ? 72 : 204);
    }
    auto pWarpMotion = ctx.CreatePipeline(deltaDir + "/DeltaWarpMotion.spv", bWarpMotion, 204);
    auto pMotionMap  = ctx.CreatePipeline(deltaDir + "/DeltaMotionMap.spv", bMotionMap, 204);
    auto pWarpMap    = ctx.CreatePipeline(deltaDir + "/DeltaWarpMap.spv", bWarpMap, 128);
    auto pWarpMapHdr = ctx.CreatePipeline(deltaDir + "/DeltaWarpMapHdr.spv", bWarpMap, 128);
    auto pCompose    = ctx.CreatePipeline(deltaDir + "/DeltaCompose.spv", bCompose, 160);
    auto pComposeMap = ctx.CreatePipeline(deltaDir + "/DeltaComposeMap.spv", bComposeMap, 192);
    auto pComposeRnd = ctx.CreatePipeline(deltaDir + "/DeltaComposeMapRounded.spv", bComposeMap, 192);
    auto pComposeQds = ctx.CreatePipeline(deltaDir + "/DeltaComposeQuads.spv", bComposeQuads, 192);
    // As Device::CreateOpticalWarp and Device::CreateOpticalComposition make them for the other modes
    auto pMapNormal    = ctx.CreatePipeline(deltaDir + "/DeltaMotionMapOthers.spv", bMotionMap, 204, {1u, 0u, 0u});
    auto pMapFull      = ctx.CreatePipeline(deltaDir + "/DeltaMotionMapOthers.spv", bMotionMap, 204, {0u, 1u, 0u});
    auto pComposeMap8  = ctx.CreatePipeline(deltaDir + "/DeltaComposeMap.spv", bComposeMap, 192, {}, true);
    auto pComposeQds8  = ctx.CreatePipeline(deltaDir + "/DeltaComposeQuads.spv", bComposeQuads, 192, {}, true);
    // And for model 16
    const std::vector<VkDescriptorSetLayoutBinding> bFlowMap = {
        B(0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER), B(9, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER), B(80, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
    };
    const auto model16 = [&](uint32_t shader, const std::vector<VkDescriptorSetLayoutBinding>& bindings, uint32_t push, bool anyFormat = false) {
        return ctx.CreatePipeline(deltaDir + "/" + VulkanPolicy::kModel16ShaderNames[shader] + ".spv", bindings, push, {}, anyFormat);
    };
    auto pFlowMap      = model16(VulkanPolicy::kM16FlowMap, bFlowMap, VulkanPolicy::kFlowMapWords * 4u);
    auto pWarpMap16    = model16(VulkanPolicy::kM16Warp, bWarpMap, 128);
    auto pWarpMap16Hdr = model16(VulkanPolicy::kM16WarpHdr, bWarpMap, 128);
    auto pComposeMap16 = model16(VulkanPolicy::kM16Compose, bComposeMap, 192), pComposeMap168 = model16(VulkanPolicy::kM16Compose, bComposeMap, 192, true);
    auto pComposeQds16 = model16(VulkanPolicy::kM16Quads, bComposeQuads, 192), pComposeQds168 = model16(VulkanPolicy::kM16Quads, bComposeQuads, 192, true);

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
        // The rest of XeFG's warps, which only have the way by the motion map
        {"normal",         301, 320, 180, 160, 90, 0, 0.5f,          0.15f, 1.5f,  0.20f, -0.20f, 0, 0, 7417},
        {"normal_hdr",     302, 320, 180, 160, 90, 1, 0.25f,         0.15f, 1.5f, -0.20f,  0.15f, 0, 0, 7417},
        {"normal_mv",      303, 960, 540, 640, 360, 0, 0.75f,        0.05f, 3.0f,  0.10f,  0.10f, 0, 0, 7417},
        {"full",           304, 320, 180, 320, 180, 0, 0.5f,         0.10f, 1.5f,  0.30f, -0.20f, 0, 0, 7430},
        {"full_direct",    305, 320, 180, 320, 180, 0, 0.25f,        0.10f, 3.0f, -0.30f,  0.40f, 0, 0, 7430},
        {"full_hdr",       306, 640, 360, 640, 360, 1, 0.67f,        0.10f, 1.5f,  0.30f,  0.20f, 0, 0, 7430},
        {"8bit",           307, 320, 180, 160, 90, 0, 0.5f,          0.05f, 1.5f,  0.20f, -0.20f, 0, 0, 7444},
        {"8bit_t25",       308, 320, 180, 160, 90, 0, 0.25f,         0.05f, 3.0f, -0.10f,  0.20f, 1, 0, 7444},
        {"8bit_hud2",      309, 320, 180, 160, 90, 0, 0.5f,          0.05f, 1.5f,  0.10f, -0.10f, 2, 0, 7444},
        {"8bit_hud4",      310, 320, 180, 160, 90, 0, 0.5f,          0.05f, 1.5f,  0.10f, -0.10f, 4, 0, 7444},
        {"8bit_debug",     311, 320, 180, 160, 90, 0, 0.5f,          0.05f, 1.5f,  0.10f, -0.10f, 0, 1, 7444},
        {"8bit_normal",    312, 320, 180, 160, 90, 0, 0.75f,         0.15f, 1.5f,  0.20f, -0.20f, 0, 0, 7420},
        {"8bit_full",      313, 320, 180, 320, 180, 0, 0.5f,         0.10f, 1.5f,  0.30f, -0.20f, 0, 0, 7421},
        {"odd",            314, 333, 187, 160, 90, 0, 0.5f,          0.05f, 1.5f,  0.20f, -0.20f, 0, 0},
        {"odd_hud4",       315, 333, 187, 160, 90, 0, 0.5f,          0.05f, 1.5f,  0.20f, -0.20f, 4, 0},
        {"odd_8bit",       316, 333, 187, 160, 90, 0, 0.25f,         0.05f, 1.5f,  0.20f, -0.20f, 0, 0, 7444},
        {"odd_full",       317, 333, 187, 333, 187, 0, 0.5f,         0.05f, 1.5f,  0.20f, -0.20f, 0, 0, 7430},
        {"1366x768",       318, 1366, 768, 683, 384, 0, 0.5f,        0.03f, 1.5f,  0.10f, -0.10f, 0, 0},
        {"8bit_1080p",     319, 1920, 1080, 960, 540, 0, 0.5f,       0.03f, 1.0f,  0.10f, -0.10f, 0, 0, 7444},
        // Model 16
        {"16",             401, 320, 180, 160, 90, 0, 0.5f,          0.05f, 1.5f,  0.20f, -0.20f, 0, 0, 7472},
        {"16_t25",         402, 320, 180, 160, 90, 0, 0.25f,         0.05f, 3.0f, -0.10f,  0.20f, 1, 0, 7472},
        {"16_t33_hdr",     403, 320, 180, 160, 90, 1, 1.0f / 3.0f,   0.15f, 1.5f,  0.10f,  0.10f, 0, 0, 7472},
        {"16_t83",         404, 320, 180, 160, 90, 0, 5.0f / 6.0f,   0.05f, 2.0f, -0.20f,  0.10f, 0, 0, 7472},
        {"16_hud2",        405, 320, 180, 160, 90, 0, 0.5f,          0.05f, 1.5f,  0.10f, -0.10f, 2, 0, 7472},
        {"16_hud4",        406, 320, 180, 160, 90, 0, 0.5f,          0.05f, 1.5f,  0.10f, -0.10f, 4, 0, 7472},
        {"16_debug",       407, 320, 180, 160, 90, 0, 0.5f,          0.05f, 1.5f,  0.10f, -0.10f, 0, 1, 7472},
        {"16_normal",      408, 320, 180, 160, 90, 0, 0.75f,         0.15f, 1.5f,  0.20f, -0.20f, 0, 0, 7445},
        {"16_normal_hdr",  409, 320, 180, 160, 90, 1, 0.25f,         0.15f, 1.5f, -0.20f,  0.15f, 0, 0, 7445},
        {"16_8bit",        410, 320, 180, 160, 90, 0, 0.5f,          0.05f, 1.5f,  0.20f, -0.20f, 0, 0, 7440},
        {"16_8bit_hud4",   411, 320, 180, 160, 90, 0, 0.25f,         0.05f, 1.5f,  0.10f, -0.10f, 4, 0, 7440},
        {"16_8bit_normal", 412, 320, 180, 160, 90, 0, 0.67f,         0.15f, 1.5f,  0.20f, -0.20f, 0, 0, 7478},
        {"16_odd",         413, 333, 187, 160, 90, 0, 0.5f,          0.05f, 1.5f,  0.20f, -0.20f, 0, 0, 7472},
        {"16_odd_8bit",    414, 333, 187, 160, 90, 0, 0.25f,         0.05f, 1.5f,  0.20f, -0.20f, 0, 0, 7440},
        {"16_ratio_15",    415, 960, 540, 640, 360, 0, 0.5f,         0.03f, 3.0f,  0.0f,   0.0f,  0, 0, 7472},
        {"16_1440p",       416, 2560, 1440, 1280, 720, 0, 1.0f / 3.0f, 0.03f, 1.0f, -0.10f, 0.10f, 0, 0, 7472},
        {"16_8bit_1080p",  417, 1920, 1080, 960, 540, 0, 0.5f,       0.03f, 1.0f,  0.10f, -0.10f, 0, 0, 7440},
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

        const uint32_t W = sc.W, H = sc.H, nW = (W + 1u) / 2u, nH = (H + 1u) / 2u;
        const auto& mode = *std::find_if(VulkanPolicy::kOpticalModes.begin(), VulkanPolicy::kOpticalModes.end(), [&](const auto& m) { return m.program == sc.warp; });
        const Pipe &pStockWarp = stock.at(mode.program), &pStockCompose = stock.at(mode.packed ? 7468u : 7475u);
        const Pipe &pMap = mode.full ? pMapFull : mode.normal ? pMapNormal : pMotionMap;
        const Pipe &pMapCompose = mode.model16 ? (mode.packed ? pComposeMap168 : pComposeMap16) : mode.packed ? pComposeMap8 : pComposeMap;
        const Pipe &pQuads = mode.model16 ? (mode.packed ? pComposeQds168 : pComposeQds16) : mode.packed ? pComposeQds8 : pComposeQds;
        const VkFormat colour = !mode.packed ? VK_FORMAT_A2B10G10R10_UNORM_PACK32 : sc.seed & 1u ? VK_FORMAT_B8G8R8A8_UNORM : VK_FORMAT_R8G8B8A8_UNORM;
        const auto compare = [&](const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) { return mode.packed ? CompareRgba8(a, b) : CompareRgb10A2(a, b); };
        const uint32_t fW = std::max(4u, W / 4u), fH = std::max(4u, H / 4u);
        const uint32_t fPitch = fW + (mode.model16 ? 1u + sc.seed % 5u : 0u);
        const uint32_t mW = sc.mW, mH = sc.mH;

        // Buffers matching VkWarpCompare binary layouts for 7423. Behind the cells of a row is something else
        std::vector<uint32_t> fdData(size_t(fPitch) * fH * 2u, 0x7BFFE3FFu);
        for (uint32_t y = 0; y < fH; ++y)
        {
            for (uint32_t x = 0; x < fW; ++x)
            {
                const float fa = sc.amp * 1.5f * std::sin(float(x) * 0.1f);
                const float fb = sc.amp * 0.7f * std::cos(float(y) * 0.13f);
                const uint16_t a = FloatToHalf(fa), na = FloatToHalf(-fa);
                const uint16_t b = FloatToHalf(fb), nb = FloatToHalf(-fb);
                const size_t idx = (size_t(y) * fPitch + x) * 2u;
                fdData[idx + 0] = uint32_t(na) | (uint32_t(b) << 16);
                fdData[idx + 1] = uint32_t(a)  | (uint32_t(nb) << 16);
            }
        }
        // Model 16: the flow moved to the time of the frame, in cells. On some of them nothing lands
        std::vector<uint32_t> movedData(mode.model16 ? size_t(fW) * fH * 2u : 0u);
        for (size_t i = 0; i < movedData.size() / 2u; ++i)
        {
            const float x = float(i % fW), y = float(i / fW);
            if (u01(rng) < 0.3f) continue;
            const uint32_t key = 0x80000000u | (uint32_t(i * 7u) & 0x7FFFu) << 16;
            movedData[i] = key | FloatToHalf(sc.amp * 0.6f * std::sin(x * 0.1f + y * 0.05f));
            movedData[movedData.size() / 2u + i] = u01(rng) < 0.02f ? 0u : (key | FloatToHalf(sc.amp * 0.3f * std::cos(y * 0.13f)));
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
        Buf movedBuf, flowMapBuf;
        if (mode.model16)
        {
            movedBuf = ctx.CreateBuf(movedData.size() * 4u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            ctx.UploadBuf(movedBuf, movedData.data(), movedData.size() * 4u);
            flowMapBuf = ctx.CreateBuf(VulkanPolicy::FlowMapBytes(fW, fH), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        }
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
        if (mode.packed)
            for (auto* image : {&frameAData, &frameBData, &uiTexData}) *image = ToRgba8(*image);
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

        std::vector<uint32_t> unetData(size_t(nW) * nH * 4u);
        for (auto& v : unetData) v = rng();

        Img imgA     = ctx.CreateImg(W, H, 1, colour, VK_IMAGE_USAGE_SAMPLED_BIT);
        Img imgB     = ctx.CreateImg(W, H, 1, colour, VK_IMAGE_USAGE_SAMPLED_BIT);
        Img imgUi    = ctx.CreateImg(W, H, 1, colour, VK_IMAGE_USAGE_SAMPLED_BIT);
        Img imgMv    = ctx.CreateImg(mW, mH, 1, VK_FORMAT_R16G16_SFLOAT, VK_IMAGE_USAGE_SAMPLED_BIT);
        Img imgDepth = ctx.CreateImg(mW, mH, 1, VK_FORMAT_R32_SFLOAT, VK_IMAGE_USAGE_SAMPLED_BIT);
        Img imgNoise = ctx.CreateImg(32, 32, 1, VK_FORMAT_R32_SFLOAT, VK_IMAGE_USAGE_SAMPLED_BIT);
        Img imgUnet  = ctx.CreateImg(nW, nH, 1, VK_FORMAT_R32G32B32A32_UINT, VK_IMAGE_USAGE_SAMPLED_BIT);
        ctx.UploadImg(imgA, frameAData.data(), frameAData.size() * 4u);
        ctx.UploadImg(imgB, frameBData.data(), frameBData.size() * 4u);
        ctx.UploadImg(imgUi, uiTexData.data(), uiTexData.size() * 4u);
        ctx.UploadImg(imgMv, mvData.data(), mvData.size() * 2u);
        ctx.UploadImg(imgDepth, depthData.data(), depthData.size() * 4u);
        ctx.UploadImg(imgNoise, noiseData.data(), noiseData.size() * 4u);
        ctx.UploadImg(imgUnet, unetData.data(), unetData.size() * 4u);

        Img netInStock  = ctx.CreateImg(nW, nH, 1, VK_FORMAT_R32G32B32A32_UINT, VK_IMAGE_USAGE_STORAGE_BIT, true);
        Img netInTest   = ctx.CreateImg(nW, nH, 1, VK_FORMAT_R32G32B32A32_UINT, VK_IMAGE_USAGE_STORAGE_BIT, true);
        Img optA        = ctx.CreateImg(W, H, 1, colour, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
        Img optB        = ctx.CreateImg(W, H, 1, colour, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
        Img warpA       = ctx.CreateImg(W, H, 1, colour, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
        Img warpB       = ctx.CreateImg(W, H, 1, colour, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
        Img map0        = ctx.CreateImg(mW + 2u, mH + 2u, 1, VK_FORMAT_R32_UINT, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
        Img map1        = ctx.CreateImg(mW + 2u, mH + 2u, 1, VK_FORMAT_R32G32_UINT, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
        Img outStock    = ctx.CreateImg(W, H, 1, colour, VK_IMAGE_USAGE_STORAGE_BIT);
        Img outTest     = ctx.CreateImg(W, H, 1, colour, VK_IMAGE_USAGE_STORAGE_BIT);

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
        // What takes a pixel to its cell with motion vectors of the output's size. With w[49] XeFG takes the pixel as it is
        w[18] = mode.full ? FloatBits(1.0f / float(mW)) : 0u; w[19] = mode.full ? FloatBits(1.0f / float(mH)) : 0u;
        w[20] = FloatBits(1.0f); w[21] = FloatBits(1.0f);
        w[22] = FloatBits(sc.jitX); w[23] = FloatBits(sc.jitY);
        w[26] = FloatBits(float(W)); w[27] = FloatBits(float(H));
        w[28] = w[30] = nW; w[29] = w[31] = nH;
        w[32] = 0; w[33] = 0;
        w[36] = fW; w[37] = fH;
        w[38] = W; w[39] = H;
        w[42] = FloatBits(1.0f / float(W)); w[43] = FloatBits(1.0f / float(H));
        w[44] = FloatBits(1.0f / float(W)); w[45] = FloatBits(1.0f / float(H));
        w[46] = fPitch;
        w[47] = FloatBits(4.0f);
        w[48] = sc.hdr;
        w[49] = mode.full && (sc.seed & 1u) ? 1u : 0u;
        w[50] = FloatBits(sc.t);
        if (mode.model16) { w[47] = sc.hdr; w[48] = 0u; w[49] = FloatBits(sc.t); w[50] = FloatBits(4.0f); }
        uint32_t ours[51]; // what CommandList::TryCommitOpticalComposition gives the kernels of it
        VulkanPolicy::OpticalWarpWords(w, mode.full, ours, mode.model16);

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
            const Buf& flow = isMap && mode.model16 ? flowMapBuf : fdBuf;
            VkDescriptorBufferInfo biFd{flow.buf, 0, flow.size}, biSd{sdBuf.buf, 0, sdBuf.size}, biMoved{movedBuf.buf, 0, movedBuf.size};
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
            const uint32_t further = !isMap && mode.model16 ? 1u : 0u;
            if (!isMap && !mode.full) addI(5u + further, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &iiDp);
            if (!isMap) { addB(8, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &biSd); }
            if (further) addB(9, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &biMoved);
            addI(6u + further, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &iiNs);
            if (isMap) { addI(27, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &iiM0); addI(28, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &iiM1); }
            addI(64, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iiU0);
            if (includeOpt) { addI(65, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iiU1); addI(66, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iiU2); }
            if (includeMotion) addI(67, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iiU3);
            if (includeMotion && !mode.packed) addI(68, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iiU4);
            addB(130, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &biW);
            addB(131, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &biS);
            addB(132, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &biB);
            addI(192, VK_DESCRIPTOR_TYPE_SAMPLER, &iiSmp);
            vkUpdateDescriptorSets(ctx.device, static_cast<uint32_t>(ws.size()), ws.data(), 0, nullptr);
        };

        auto bindMapPass = [&](VkDescriptorSet ds) {
            VkDescriptorBufferInfo biSd{sdBuf.buf, 0, sdBuf.size};
            VkDescriptorImageInfo iiMv{VK_NULL_HANDLE, imgMv.view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo iiDp{VK_NULL_HANDLE, mode.full ? imgMv.view : imgDepth.view, VK_IMAGE_LAYOUT_GENERAL};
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

        auto bindCompose = [&](VkDescriptorSet ds, const Img& outImg, int kind) {
            std::vector<VkWriteDescriptorSet> ws;
            VkDescriptorBufferInfo bi18{d18.buf, 0, d18.size}, bi19{d19.buf, 0, d19.size}, bi20{d20.buf, 0, d20.size};
            const Buf& flow = mode.model16 ? flowMapBuf : fdBuf;
            VkDescriptorBufferInfo biFd{flow.buf, 0, flow.size};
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
            VkDescriptorImageInfo iiSmp{(kind >= 2) ? ctx.mapSampler : ctx.warpSampler, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};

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
            if (kind == 0) { addI(1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &iiO1); addI(2, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &iiO2); }
            if (kind <= 1) addI(3, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &iiW1);
            if (kind <= 1 && !mode.packed) addI(4, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &iiW2);
            addB(5, &bi18); addB(6, &bi19); addB(7, &bi20);
            if (kind != 3) {
                addI(8, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &iiUi);
                addI(9, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &iiUi);
                addI(10, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &iiUi);
            }
            addI(11, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &iiA);
            addI(12, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &iiB);
            addI(64, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iiOut);
            if (kind >= 1) {
                addB(17, &biFd);
                addI(20, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &iiA);
                addI(21, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &iiB);
                addI(192, VK_DESCRIPTOR_TYPE_SAMPLER, &iiSmp);
            }
            if (kind >= 2) {
                addI(27, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &iiM0);
                addI(28, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &iiM1);
                addI(29, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &iiMv);
                addI(31, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &iiNs);
            }
            vkUpdateDescriptorSets(ctx.device, static_cast<uint32_t>(ws.size()), ws.data(), 0, nullptr);
        };

        auto dsStockW   = ctx.AllocSet(pStockWarp.dsl);    bindWarp(dsStockW, netInStock, true, true, false);
        auto dsStockC   = ctx.AllocSet(pStockCompose.dsl); bindCompose(dsStockC, outStock, 0);
        VkDescriptorSet dsMotionW = VK_NULL_HANDLE, dsCompose = VK_NULL_HANDLE;
        if (mode.Base())
        {
            dsMotionW = ctx.AllocSet(pWarpMotion.dsl); bindWarp(dsMotionW, netInTest, false, true, false);
            dsCompose = ctx.AllocSet(pCompose.dsl);    bindCompose(dsCompose, outTest, 1);
        }
        auto dsMap      = ctx.AllocSet(pMap.dsl);        bindMapPass(dsMap);
        VkDescriptorSet dsFlowMap = VK_NULL_HANDLE;
        if (mode.model16)
        {
            dsFlowMap = ctx.AllocSet(pFlowMap.dsl);
            const VkDescriptorBufferInfo of[3] = {{fdBuf.buf, 0, fdBuf.size}, {movedBuf.buf, 0, movedBuf.size}, {flowMapBuf.buf, 0, flowMapBuf.size}};
            VkWriteDescriptorSet ws[3]{};
            for (uint32_t i = 0; i < 3u; ++i)
                ws[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsFlowMap, bFlowMap[i].binding, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &of[i]};
            vkUpdateDescriptorSets(ctx.device, 3, ws, 0, nullptr);
        }
        auto dsWarpMap  = ctx.AllocSet(pWarpMap.dsl);    bindWarp(dsWarpMap, netInTest, false, false, true);
        auto dsCompMap  = ctx.AllocSet(pMapCompose.dsl); bindCompose(dsCompMap, outTest, 2);
        auto dsCompQds  = ctx.AllocSet(pQuads.dsl);      bindCompose(dsCompQds, outTest, 3);

        // 0. Stock 7423 -> 7475, or the mode's
        ctx.Submit([&](VkCommandBuffer cmd) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pStockWarp.pipe);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pStockWarp.layout, 0, 1, &dsStockW, 0, nullptr);
            vkCmdPushConstants(cmd, pStockWarp.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 204, w);
            vkCmdDispatch(cmd, gxWarp, gyWarp, 1);
            VkCtx::ComputeBarrier(cmd);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pStockCompose.pipe);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pStockCompose.layout, 0, 1, &dsStockC, 0, nullptr);
            vkCmdPushConstants(cmd, pStockCompose.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 72, c);
            vkCmdDispatch(cmd, gxComp, gyComp, 1);
        });
        const size_t netU32 = size_t(nW) * nH * 4u;
        const auto refNet = ctx.ReadbackImgU32(netInStock, netU32);
        const auto refImg = ctx.ReadbackImgU32(outStock, size_t(W) * H);

        // 1. DeltaWarpMotion -> DeltaCompose, which only the first mode has
        uint32_t pcComp[40]{};
        VulkanPolicy::PackOpticalComposeConstants(c, w, pcComp);
        if (mode.Base()) ctx.Submit([&](VkCommandBuffer cmd) {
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
        const uint64_t u0MotionDiff = mode.Base() ? CompareU32Exact(refNet, ctx.ReadbackImgU32(netInTest, netU32)) : 0u;
        ImgDiff imgMotionDiff{};
        if (mode.Base()) imgMotionDiff = CompareRgb10A2(refImg, ctx.ReadbackImgU32(outTest, size_t(W) * H));
        worstMotion = std::max(worstMotion, imgMotionDiff.maxDiff);

        // 2. DeltaMotionMap -> DeltaWarpMap[Hdr] -> DeltaComposeMapRounded (single CB; 2 consecutive frames on sdr_t50)
        uint32_t pcWarpMap[32]{};
        uint32_t pcCompMap[48]{};
        uint32_t pcQuads[48]{};
        uint32_t pcFlowMap[VulkanPolicy::kFlowMapWords]{};
        uint32_t gxFlow = 0, gyFlow = 0;
        VulkanPolicy::PackMapWarpConstants(ours, pcWarpMap);
        VulkanPolicy::PackOpticalComposeMapConstants(c, ours, pcCompMap);
        if (mode.model16)
        {
            VulkanPolicy::PackFlowMapConstants(ours, pcFlowMap);
            VulkanPolicy::FlowMapGroups(fW, fH, gxFlow, gyFlow);
            VulkanPolicy::PackFlowMapReader(ours, pcWarpMap + 8, pcWarpMap + 12);
            VulkanPolicy::PackFlowMapReader(ours, pcCompMap + 24, pcCompMap + 28);
            PackOwn(c, ours, true, pcQuads);
        }
        else
            std::memcpy(pcQuads, pcCompMap, sizeof(pcQuads));
        // The rounding is that of images of 10 bits, and only for model 18
        const Pipe& pRounded = mode.packed || mode.model16 ? pMapCompose : pComposeRnd;
        const auto& activeWarpMap = mode.model16 ? (sc.hdr ? pWarpMap16Hdr : pWarpMap16) : sc.hdr ? pWarpMapHdr : pWarpMap;
        ctx.Submit([&](VkCommandBuffer cmd) {
            const int frames = twoFramesSharedMap ? 2 : 1;
            for (int f = 0; f < frames; ++f)
            {
                VkCtx::ComputeBarrier(cmd);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pMap.pipe);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pMap.layout, 0, 1, &dsMap, 0, nullptr);
                vkCmdPushConstants(cmd, pMap.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 204, ours);
                vkCmdDispatch(cmd, gxMap, gyMap, 1);
                if (mode.model16)
                {
                    Bind(cmd, pFlowMap, dsFlowMap, pcFlowMap, sizeof(pcFlowMap));
                    vkCmdDispatch(cmd, gxFlow, gyFlow, 1);
                }
                VkCtx::ComputeBarrier(cmd);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, activeWarpMap.pipe);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, activeWarpMap.layout, 0, 1, &dsWarpMap, 0, nullptr);
                vkCmdPushConstants(cmd, activeWarpMap.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 128, pcWarpMap);
                vkCmdDispatch(cmd, gxWarp, gyWarp, 1);
                VkCtx::ComputeBarrier(cmd);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pRounded.pipe);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pRounded.layout, 0, 1, &dsCompMap, 0, nullptr);
                vkCmdPushConstants(cmd, pRounded.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 192, pcCompMap);
                vkCmdDispatch(cmd, gxComp, gyComp, 1);
            }
        });
        // In an odd size the last texels of the network's input also have pixels past the picture's edge. There the kernel leaves what it moved
        // black, as XeFG's other warps do. XeFG's for motion vectors of the output's size has something else there. Neither is a part of the
        // picture, so these words are only counted
        auto net = ctx.ReadbackImgU32(netInTest, netU32);
        uint64_t past = 0;
        if (mode.full && ((W | H) & 1u))
            for (uint32_t y = 0; y < nH; ++y)
                for (uint32_t x = 0; x < nW; ++x)
                    for (uint32_t k = 0; k < 4u; ++k)
                        if (const size_t i = (size_t(y) * nW + x) * 4u + k; (x * 2u + 1u >= W || y * 2u + 1u >= H) && net[i] != refNet[i])
                        {
                            net[i] = refNet[i];
                            ++past;
                        }
        const NetDiff u0MapDiff = CompareU32Bytes(refNet, net);
        const ImgDiff imgRndDiff = compare(refImg, ctx.ReadbackImgU32(outTest, size_t(W) * H));
        worstRounded = std::max(worstRounded, imgRndDiff.maxDiff);

        // 3. DeltaComposeMap (unrounded) vs stock
        ctx.Submit([&](VkCommandBuffer cmd) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pMapCompose.pipe);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pMapCompose.layout, 0, 1, &dsCompMap, 0, nullptr);
            vkCmdPushConstants(cmd, pMapCompose.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 192, pcCompMap);
            vkCmdDispatch(cmd, gxComp, gyComp, 1);
        });
        const auto mapUnroundedImg = ctx.ReadbackImgU32(outTest, size_t(W) * H);
        const ImgDiff imgMapDiff = compare(refImg, mapUnroundedImg);
        worstMap = std::max(worstMap, imgMapDiff.maxDiff);
        totalGe2 += imgMapDiff.ge2Pixels;

        // 4. DeltaComposeQuads vs DeltaComposeMap (must be exact: 0 diff)
        ImgDiff imgQuadDiff{}, quadStockDiff{};
        const bool quadOk = VulkanPolicy::OpticalComposeQuadAllowed(c[14], c[15], W, H, true);
        if (quadOk)
        {
            ctx.Submit([&](VkCommandBuffer cmd) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pQuads.pipe);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pQuads.layout, 0, 1, &dsCompQds, 0, nullptr);
                vkCmdPushConstants(cmd, pQuads.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 192, pcQuads);
                vkCmdDispatch(cmd, gxQuad, gyQuad, 1);
            });
            const auto image = ctx.ReadbackImgU32(outTest, size_t(W) * H);
            imgQuadDiff = compare(mapUnroundedImg, image);
            quadStockDiff = compare(refImg, image);
            worstQuads = std::max(worstQuads, imgQuadDiff.maxDiff);
        }

        const double u0MapPct = 100.0 * double(u0MapDiff.diffWords) / double(std::max<uint64_t>(1, u0MapDiff.totalWords));
        const bool pass = (u0MotionDiff == 0) && (imgMotionDiff.maxDiff <= 1) && (imgMotionDiff.ge2Pixels == 0) &&
                          (imgMotionDiff.diffPixels * 10000u <= imgMotionDiff.totalPixels) && // same math: a stray pixel at most
                          (u0MapDiff.maxByteDiff <= 1) && (u0MapPct < 0.5) && (imgRndDiff.maxDiff <= maxDiff) &&
                          (imgMapDiff.maxDiff <= maxDiff) && (quadStockDiff.maxDiff <= maxDiff) &&
                          (imgQuadDiff.maxDiff == 0 || (mode.model16 && imgQuadDiff.maxDiff == 1 && imgQuadDiff.diffPixels * 1000u <= imgQuadDiff.totalPixels));
        if (!pass) ++failures;

        const double mapPct = 100.0 * double(imgMapDiff.diffPixels) / double(std::max<uint64_t>(1, imgMapDiff.totalPixels));
        std::printf("scene %-14s (%u %4ux%-4u t=%.2f hdr=%u hud=%u dbg=%u%s): motion(u0=%llu img=%u px=%llu) rnd(u0max=%u %.2f%% img=%u) map(img=%u %.2f%% ge2=%llu) quads(%s)%s %s\n",
                    sc.name, sc.warp, W, H, sc.t, sc.hdr, sc.hudMode, sc.debugMark, twoFramesSharedMap ? " 2f-cb" : "",
                    static_cast<unsigned long long>(u0MotionDiff), imgMotionDiff.maxDiff,
                    static_cast<unsigned long long>(imgMotionDiff.diffPixels),
                    u0MapDiff.maxByteDiff, u0MapPct, imgRndDiff.maxDiff,
                    imgMapDiff.maxDiff, mapPct, static_cast<unsigned long long>(imgMapDiff.ge2Pixels),
                    !quadOk ? "skip" : imgQuadDiff.maxDiff == 0 ? "exact" : ("max=" + std::to_string(imgQuadDiff.maxDiff) + " px=" + std::to_string(imgQuadDiff.diffPixels)).c_str(),
                    past ? (" past the edge: " + std::to_string(past) + " words of the network's input").c_str() : "",
                    pass ? "OK" : "FAIL");

        vkResetDescriptorPool(ctx.device, ctx.descPool, 0);
        for (Img* im : {&imgA, &imgB, &imgUi, &imgMv, &imgDepth, &imgNoise, &imgUnet,
                        &netInStock, &netInTest, &optA, &optB, &warpA, &warpB, &map0, &map1, &outStock, &outTest})
            ctx.DestroyImg(*im);
        for (Buf* b : {&fdBuf, &movedBuf, &flowMapBuf, &sdBuf, &wUbo, &sUbo, &bUbo, &d18, &d19, &d20})
            ctx.DestroyBuf(*b);
    };

    for (size_t i = 0; i < scenes.size(); ++i)
        runScene(scenes[i], i == 0);

    failures += RunColumnSplatHarness(ctx, stockDir, deltaDir, pMotionMap);
    failures += RunSharpHudHarness(ctx, stockDir, deltaDir);

    std::printf("VkComposeCompare summary: %zu scenes, failures=%d, max_diff_limit=%u, worst(motion=%u, rounded=%u, quads=%u, map=%u), map_ge2_pixels=%llu\n",
                scenes.size(), failures, maxDiff, worstMotion, worstRounded, worstQuads, worstMap,
                static_cast<unsigned long long>(totalGe2));

    for (Pipe* p : {&pWarpMotion, &pMotionMap, &pWarpMap, &pWarpMapHdr, &pCompose, &pComposeMap, &pComposeRnd, &pComposeQds,
                    &pMapNormal, &pMapFull, &pComposeMap8, &pComposeQds8, &pFlowMap, &pWarpMap16, &pWarpMap16Hdr, &pComposeMap16, &pComposeMap168,
                    &pComposeQds16, &pComposeQds168})
        ctx.DestroyPipe(*p);
    for (auto& [program, pipe] : stock) ctx.DestroyPipe(pipe);
    ctx.Shutdown();
    return failures == 0 ? 0 : 1;
}
