// Standalone Vulkan compute comparison harness (llvmpipe / hardware) for W1, W1b, and W16:
// Compares stock XeFG warp SPIR-V against Delta-FG rewritten warp SPIR-V across all 8
// depth-enabled variants of model 18 (7423, 7417, 7444, 7420) and model 16 (7472, 7445, 7440, 7478), and the
// two of model 18 for motion vectors of the output's size (7430, 7421), which have no depth.
//
// Build (Ubuntu):
//   g++ -std=c++20 -O2 -Wall -Wextra tools/VkWarpCompare.cpp -lvulkan -o VkWarpCompare
// Run:
//   ./VkWarpCompare third_party/xefg_mfg_programs/vulkan/7423.spv third_party/delta_fg/DeltaWarp7423.spv
//   ./VkWarpCompare third_party/xefg_mfg_programs/vulkan/7472.spv third_party/delta_fg/DeltaWarp7472.spv --variant 7472 --max-diff 0

#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{

void VkCheck(VkResult r, const char* what)
{
    if (r != VK_SUCCESS)
    {
        std::fprintf(stderr, "Vulkan error %d at %s\n", int(r), what);
        std::exit(2);
    }
}

std::vector<uint32_t> ReadSpv(const std::string& path)
{
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in)
        throw std::runtime_error("Cannot open SPIR-V: " + path);
    const auto sz = in.tellg();
    if (sz < 20 || (sz % 4) != 0)
        throw std::runtime_error("Invalid SPIR-V size: " + path);
    std::vector<uint32_t> words(static_cast<size_t>(sz) / 4u);
    in.seekg(0, std::ios::beg);
    in.read(reinterpret_cast<char*>(words.data()), sz);
    if (!in || words[0] != 0x07230203u)
        throw std::runtime_error("Invalid SPIR-V magic: " + path);
    return words;
}

uint32_t FloatBits(float f)
{
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return u;
}

uint16_t FloatToHalf(float f)
{
    const uint32_t x = FloatBits(f);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0)
    {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        uint32_t halfMant = mant >> shift;
        if ((mant >> (shift - 1u)) & 1u) halfMant += 1u;
        return static_cast<uint16_t>(sign | halfMant);
    }
    if (exp >= 31)
        return static_cast<uint16_t>(sign | 0x7C00u);
    uint32_t halfMant = (mant + 0x1000u) >> 13;
    if (halfMant >= 0x400u)
    {
        halfMant = 0;
        exp += 1;
        if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | halfMant);
}

struct VariantSpec
{
    uint32_t program = 7423;
    bool model16 = false;
    bool packed = false;
    bool holeMinus = false;
    bool fullMotion = false; // motion vectors of the output's size
};

bool ResolveVariant(uint32_t prog, VariantSpec& out)
{
    switch (prog)
    {
        case 7423: out = {7423, false, false, false}; return true;
        case 7417: out = {7417, false, false, true};  return true;
        case 7444: out = {7444, false, true,  false}; return true;
        case 7420: out = {7420, false, true,  true};  return true;
        case 7430: out = {7430, false, false, false, true}; return true;
        case 7421: out = {7421, false, true,  false, true}; return true;
        case 7472: out = {7472, true,  false, false}; return true;
        case 7445: out = {7445, true,  false, true};  return true;
        case 7440: out = {7440, true,  true,  false}; return true;
        case 7478: out = {7478, true,  true,  true};  return true;
        default: return false;
    }
}

enum class FrameFmt { Rgb10A2, Rgba8, Rgba16F };

struct SceneDesc
{
    const char* name;
    uint32_t seed;
    uint32_t W = 320, H = 180;
    uint32_t mW = 160, mH = 90;
    uint32_t ox = 0, oy = 0;
    uint32_t hdr = 0;
    float t = 0.5f;
    float holes = 0.03f;
    float amp = 1.0f;
    float jitX = 0.25f, jitY = -0.2f;
    FrameFmt fmt = FrameFmt::Rgb10A2;
    bool cluster = false;
    uint32_t pad = 0;
    uint32_t mvoX = 0, mvoY = 0;
    // W16 MODEL16 / depth / flow coverage controls (0 = default W/4, H/4)
    uint32_t fW = 0, fH = 0;
    uint32_t fPitchExtra = 0;
    float t9LandProb = 0.5f;     // fraction of t9 cells with x != 0
    float t9ZeroYProb = 0.05f;   // fraction of landed t9 cells with y == 0
    float flowScale = 4.0f;      // b6 word 50 (raw flow scale in model 16)
    bool depthBoundaryTest = false; // inject z=0, z=1, and adjacent 2^-14 depth pairs
};

struct VkCtx
{
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t queueFamily = 0;
    VkPhysicalDeviceMemoryProperties memProps{};
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout pipeLayout = VK_NULL_HANDLE;
    VkDescriptorPool descPool = VK_NULL_HANDLE;
    VkSampler sampler = VK_NULL_HANDLE;

    uint32_t FindMemType(uint32_t bits) const
    {
        constexpr VkMemoryPropertyFlags want =
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i)
        {
            if ((bits & (1u << i)) && ((memProps.memoryTypes[i].propertyFlags & want) == want))
                return i;
        }
        throw std::runtime_error("No host-visible coherent memory type");
    }

    void Submit(const auto& record) const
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

    static void Barrier(VkCommandBuffer cmd)
    {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
    }
};

struct BufferObj
{
    VkDevice dev = VK_NULL_HANDLE;
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    void* mapped = nullptr;
    VkDeviceSize size = 0;

    BufferObj() = default;
    BufferObj(const VkCtx& ctx, const void* data, size_t bytes) : dev(ctx.device), size(bytes)
    {
        VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        ci.size = bytes;
        ci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
                   VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VkCheck(vkCreateBuffer(dev, &ci, nullptr, &buf), "vkCreateBuffer");
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(dev, buf, &req);
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = ctx.FindMemType(req.memoryTypeBits);
        VkCheck(vkAllocateMemory(dev, &ai, nullptr, &mem), "vkAllocateMemory(buf)");
        VkCheck(vkBindBufferMemory(dev, buf, mem, 0), "vkBindBufferMemory");
        VkCheck(vkMapMemory(dev, mem, 0, bytes, 0, &mapped), "vkMapMemory");
        if (data)
            std::memcpy(mapped, data, bytes);
        else
            std::memset(mapped, 0, bytes);
    }
    BufferObj(BufferObj&& o) noexcept
        : dev(o.dev), buf(o.buf), mem(o.mem), mapped(o.mapped), size(o.size)
    {
        o.dev = VK_NULL_HANDLE; o.buf = VK_NULL_HANDLE; o.mem = VK_NULL_HANDLE; o.mapped = nullptr;
    }
    BufferObj& operator=(BufferObj&& o) noexcept
    {
        if (this != &o) { Reset(); dev = o.dev; buf = o.buf; mem = o.mem; mapped = o.mapped; size = o.size;
            o.dev = VK_NULL_HANDLE; o.buf = VK_NULL_HANDLE; o.mem = VK_NULL_HANDLE; o.mapped = nullptr; }
        return *this;
    }
    void Reset()
    {
        if (dev)
        {
            if (mapped) vkUnmapMemory(dev, mem);
            if (buf) vkDestroyBuffer(dev, buf, nullptr);
            if (mem) vkFreeMemory(dev, mem, nullptr);
        }
        dev = VK_NULL_HANDLE; buf = VK_NULL_HANDLE; mem = VK_NULL_HANDLE; mapped = nullptr;
    }
    ~BufferObj() { Reset(); }
};

struct ImageObj
{
    VkDevice dev = VK_NULL_HANDLE;
    VkImage img = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    BufferObj staging;
    uint32_t w = 0, h = 0, bpp = 0;

    ImageObj() = default;
    ImageObj(const VkCtx& ctx, uint32_t width, uint32_t height, VkFormat fmt, uint32_t bytesPerPixel,
             const void* initData, bool asArray2D)
        : dev(ctx.device), staging(ctx, initData, size_t(width) * height * bytesPerPixel),
          w(width), h(height), bpp(bytesPerPixel)
    {
        VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ci.imageType = VK_IMAGE_TYPE_2D;
        ci.format = fmt;
        ci.extent = {w, h, 1};
        ci.mipLevels = 1;
        ci.arrayLayers = 1;
        ci.samples = VK_SAMPLE_COUNT_1_BIT;
        ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        ci.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                   VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
        ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VkCheck(vkCreateImage(dev, &ci, nullptr, &img), "vkCreateImage");

        VkMemoryRequirements req{};
        vkGetImageMemoryRequirements(dev, img, &req);
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = ctx.FindMemType(req.memoryTypeBits);
        VkCheck(vkAllocateMemory(dev, &ai, nullptr, &mem), "vkAllocateMemory(img)");
        VkCheck(vkBindImageMemory(dev, img, mem, 0), "vkBindImageMemory");

        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = img;
        vi.viewType = asArray2D ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
        vi.format = fmt;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VkCheck(vkCreateImageView(dev, &vi, nullptr, &view), "vkCreateImageView");

        VkBufferImageCopy region{};
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageExtent = {w, h, 1};

        ctx.Submit([&](VkCommandBuffer c) {
            VkImageMemoryBarrier imb{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
            imb.srcAccessMask = 0;
            imb.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            imb.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            imb.newLayout = VK_IMAGE_LAYOUT_GENERAL;
            imb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            imb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            imb.image = img;
            imb.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                 0, 0, nullptr, 0, nullptr, 1, &imb);
            vkCmdCopyBufferToImage(c, staging.buf, img, VK_IMAGE_LAYOUT_GENERAL, 1, &region);
            VkCtx::Barrier(c);
        });
    }
    ImageObj(ImageObj&& o) noexcept
        : dev(o.dev), img(o.img), mem(o.mem), view(o.view), staging(std::move(o.staging)),
          w(o.w), h(o.h), bpp(o.bpp)
    {
        o.dev = VK_NULL_HANDLE; o.img = VK_NULL_HANDLE; o.mem = VK_NULL_HANDLE; o.view = VK_NULL_HANDLE;
    }
    ImageObj& operator=(ImageObj&& o) noexcept
    {
        if (this != &o) { Reset(); dev = o.dev; img = o.img; mem = o.mem; view = o.view;
            staging = std::move(o.staging); w = o.w; h = o.h; bpp = o.bpp;
            o.dev = VK_NULL_HANDLE; o.img = VK_NULL_HANDLE; o.mem = VK_NULL_HANDLE; o.view = VK_NULL_HANDLE; }
        return *this;
    }
    std::vector<uint32_t> ReadU32(const VkCtx& ctx) const
    {
        VkBufferImageCopy region{};
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageExtent = {w, h, 1};
        ctx.Submit([&](VkCommandBuffer c) {
            VkCtx::Barrier(c);
            vkCmdCopyImageToBuffer(c, img, VK_IMAGE_LAYOUT_GENERAL, staging.buf, 1, &region);
            VkCtx::Barrier(c);
        });
        std::vector<uint32_t> out(staging.size / 4u);
        std::memcpy(out.data(), staging.mapped, staging.size);
        return out;
    }
    void Reset()
    {
        if (dev)
        {
            if (view) vkDestroyImageView(dev, view, nullptr);
            if (img) vkDestroyImage(dev, img, nullptr);
            if (mem) vkFreeMemory(dev, mem, nullptr);
        }
        staging.Reset();
        dev = VK_NULL_HANDLE; img = VK_NULL_HANDLE; mem = VK_NULL_HANDLE; view = VK_NULL_HANDLE;
    }
    ~ImageObj() { Reset(); }
};

VkPipeline CreateComputePipe(const VkCtx& ctx, const std::vector<uint32_t>& words)
{
    VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    mi.codeSize = words.size() * 4u;
    mi.pCode = words.data();
    VkShaderModule mod = VK_NULL_HANDLE;
    VkCheck(vkCreateShaderModule(ctx.device, &mi, nullptr, &mod), "vkCreateShaderModule");

    VkComputePipelineCreateInfo pi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    pi.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
                VK_SHADER_STAGE_COMPUTE_BIT, mod, "main", nullptr};
    pi.layout = ctx.pipeLayout;
    pi.basePipelineIndex = -1;
    VkPipeline pipe = VK_NULL_HANDLE;
    VkCheck(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &pi, nullptr, &pipe), "vkCreateComputePipelines");
    vkDestroyShaderModule(ctx.device, mod, nullptr);
    return pipe;
}

struct SceneData
{
    uint32_t W, H, aw, ah;
    std::array<uint32_t, 51> pc{};
    BufferObj bFlow, bProj, bProjFlow, bWeights, bScale, bBias;
    ImageObj iFrameA, iFrameB, iMotion, iDepth, iNoise;
};

SceneData BuildScene(const VkCtx& ctx, SceneDesc s, const VariantSpec& var)
{
    if (var.fullMotion) { s.mW = s.W; s.mH = s.H; }
    std::mt19937 rng(s.seed);
    std::uniform_real_distribution<float> uf(0.0f, 1.0f);

    const uint32_t W = s.W, H = s.H;
    const uint32_t tw = W + s.ox + (s.ox > 0 ? 16u : 0u);
    const uint32_t th = H + s.oy + (s.oy > 0 ? 16u : 0u);
    const uint32_t fW = (s.fW > 0u) ? s.fW : (W / 4u);
    const uint32_t fH = (s.fH > 0u) ? s.fH : (H / 4u);
    const uint32_t fPitch = fW + s.fPitchExtra;
    const uint32_t aw = (W + 1u) / 2u + s.pad;
    const uint32_t ah = (H + 1u) / 2u + s.pad;

    auto makePhoto = [&](float shift) -> std::vector<uint8_t> {
        const uint32_t bpp = (s.fmt == FrameFmt::Rgba16F) ? 8u : 4u;
        std::vector<uint8_t> bytes(size_t(tw) * th * bpp);
        for (uint32_t y = 0; y < th; ++y)
        {
            for (uint32_t x = 0; x < tw; ++x)
            {
                const float v = 0.5f + 0.25f * std::sin((float(x) + shift) * 0.07f)
                              + 0.2f * std::sin(float(y) * 0.11f + (float(x) + shift) * 0.02f)
                              + 0.1f * (uf(rng) - 0.5f);
                const float c0 = std::clamp(v, 0.0f, 1.0f);
                const float c1 = std::clamp(v * 0.8f + 0.1f, 0.0f, 1.0f);
                const float c2 = std::clamp(1.0f - v, 0.0f, 1.0f);
                const size_t idx = size_t(y) * tw + x;
                if (s.fmt == FrameFmt::Rgb10A2)
                {
                    const uint32_t px = (uint32_t(c0 * 1023.0f) & 1023u)
                                      | ((uint32_t(c1 * 1023.0f) & 1023u) << 10)
                                      | ((uint32_t(c2 * 1023.0f) & 1023u) << 20)
                                      | (3u << 30);
                    std::memcpy(bytes.data() + idx * 4u, &px, 4u);
                }
                else if (s.fmt == FrameFmt::Rgba8)
                {
                    const uint32_t px = (uint32_t(c0 * 255.0f) & 255u)
                                      | ((uint32_t(c1 * 255.0f) & 255u) << 8)
                                      | ((uint32_t(c2 * 255.0f) & 255u) << 16)
                                      | (255u << 24);
                    std::memcpy(bytes.data() + idx * 4u, &px, 4u);
                }
                else
                {
                    uint16_t hpx[4] = {
                        FloatToHalf(c0 * 1.3f - 0.1f),
                        FloatToHalf(c1 * 1.2f),
                        FloatToHalf(c2),
                        FloatToHalf(c0)
                    };
                    std::memcpy(bytes.data() + idx * 8u, hpx, 8u);
                }
            }
        }
        return bytes;
    };

    const VkFormat frameVkFmt = (s.fmt == FrameFmt::Rgb10A2) ? VK_FORMAT_A2B10G10R10_UNORM_PACK32
                              : (s.fmt == FrameFmt::Rgba8)   ? VK_FORMAT_R8G8B8A8_UNORM
                                                             : VK_FORMAT_R16G16B16A16_SFLOAT;
    const uint32_t frameBpp = (s.fmt == FrameFmt::Rgba16F) ? 8u : 4u;

    SceneData out{};
    out.W = W; out.H = H; out.aw = aw; out.ah = ah;
    auto photoA = makePhoto(0.0f);
    auto photoB = makePhoto(3.0f);
    out.iFrameA = ImageObj(ctx, tw, th, frameVkFmt, frameBpp, photoA.data(), false);
    out.iFrameB = ImageObj(ctx, tw, th, frameVkFmt, frameBpp, photoB.data(), false);

    const uint32_t dw = s.mW + s.mvoX, dh = s.mH + s.mvoY;
    std::vector<uint32_t> mvData(size_t(dw) * dh);
    std::vector<float> depthData(size_t(dw) * dh);
    for (uint32_t y = 0; y < dh; ++y)
    {
        for (uint32_t x = 0; x < dw; ++x)
        {
            const uint16_t mx = FloatToHalf(s.amp * 0.01f * std::sin(float(x) * 0.05f + float(y) * 0.03f));
            const uint16_t my = FloatToHalf(s.amp * 0.006f * std::cos(float(y) * 0.07f));
            mvData[size_t(y) * dw + x] = uint32_t(mx) | (uint32_t(my) << 16);
            float z = 0.5f + 0.4f * std::sin(float(x) * 0.09f) * std::cos(float(y) * 0.05f);
            if (s.depthBoundaryTest)
            {
                // Exercise z = 0, z = 1, and exact 2^-14 step pairs across neighbors
                const uint32_t pat = (x + y * 3u) & 7u;
                constexpr float kStep = 1.0f / 16384.0f; // 2^-14
                if (pat == 0u) z = 0.0f;
                else if (pat == 1u) z = kStep;
                else if (pat == 2u) z = 1.0f;
                else if (pat == 3u) z = 1.0f - kStep;
                else if (pat == 4u) z = 0.5f;
                else if (pat == 5u) z = 0.5f + kStep;
                else if (pat == 6u) z = 0.5f - kStep;
                else z = 0.25f + float((x ^ y) & 3u) * kStep;
            }
            depthData[size_t(y) * dw + x] = z;
        }
    }
    out.iMotion = ImageObj(ctx, dw, dh, VK_FORMAT_R16G16_SFLOAT, 4u, mvData.data(), false);
    out.iDepth  = ImageObj(ctx, dw, dh, VK_FORMAT_R32_SFLOAT, 4u, depthData.data(), false);

    std::vector<float> noiseData(32u * 32u);
    for (float& v : noiseData) v = uf(rng);
    out.iNoise = ImageObj(ctx, 32u, 32u, VK_FORMAT_R32_SFLOAT, 4u, noiseData.data(), false);

    // Optical flow SSBO (fH * fPitch * 2 uint32)
    std::vector<uint32_t> flData(size_t(fH) * fPitch * 2u, 0u);
    for (uint32_t y = 0; y < fH; ++y)
    {
        for (uint32_t x = 0; x < fW; ++x)
        {
            const float fa = s.amp * 1.5f * std::sin(float(x) * 0.1f + float(y) * 0.03f);
            const float fb = s.amp * 0.7f * std::cos(float(y) * 0.13f - float(x) * 0.02f);
            const uint16_t a = FloatToHalf(fa), na = FloatToHalf(-fa);
            const uint16_t b = FloatToHalf(fb), nb = FloatToHalf(-fb);
            const size_t idx = (size_t(y) * fPitch + x) * 2u;
            flData[idx + 0] = uint32_t(na) | (uint32_t(b) << 16);
            flData[idx + 1] = uint32_t(a)  | (uint32_t(nb) << 16);
        }
        // Fill padding columns with sentinel garbage to ensure pitch is respected
        for (uint32_t x = fW; x < fPitch; ++x)
        {
            const size_t idx = (size_t(y) * fPitch + x) * 2u;
            flData[idx + 0] = 0x7BFFE3FFu;
            flData[idx + 1] = 0x7BFFE3FFu;
        }
    }
    out.bFlow = BufferObj(ctx, flData.data(), flData.size() * 4u);

    // Projected optical flow SSBO t9 for MODEL16 (2 planes of fH * fW uint32)
    const size_t fPlane = size_t(fH) * fW;
    std::vector<uint32_t> pfData(fPlane * 2u, 0u);
    if (var.model16)
    {
        for (uint32_t y = 0; y < fH; ++y)
        {
            for (uint32_t x = 0; x < fW; ++x)
            {
                const size_t idx = size_t(y) * fW + x;
                const bool landed = (s.t9LandProb >= 1.0f) ? true
                                  : (s.t9LandProb <= 0.0f) ? false
                                  : (uf(rng) < s.t9LandProb);
                if (!landed)
                    continue;
                const float fx = s.amp * 0.8f * std::sin(float(x) * 0.17f + float(y) * 0.05f) + 0.05f;
                const float fy = s.amp * 0.6f * std::cos(float(y) * 0.11f - float(x) * 0.04f);
                const uint16_t hx = FloatToHalf(fx);
                const uint16_t hy = FloatToHalf(fy);
                const uint32_t tag = 0x80000000u | ((uint32_t((x * 13u + y * 7u) & 0x7FFFu)) << 16);
                pfData[idx] = tag | uint32_t(hx);
                const bool zeroY = (uf(rng) < s.t9ZeroYProb);
                pfData[fPlane + idx] = zeroY ? 0u : (tag | uint32_t(hy));
            }
        }
    }
    out.bProjFlow = BufferObj(ctx, pfData.data(), std::max<size_t>(pfData.size() * 4u, 16u));

    // Projected MV SSBO t8 (2 planes of mH * mW uint32)
    const size_t mPlane = size_t(s.mH) * s.mW;
    std::vector<uint32_t> spData(mPlane * 2u);
    for (uint32_t y = 0; y < s.mH; ++y)
    {
        for (uint32_t x = 0; x < s.mW; ++x)
        {
            const size_t idx = size_t(y) * s.mW + x;
            const uint32_t dep = (s.seed & 1u)
                ? (uint32_t(std::floor(uf(rng) * 40.0f)) * 800u)
                : uint32_t((1.0f - (0.2f + 0.6f * (0.5f + 0.5f * std::sin(float(x) * 0.09f + float(y) * 0.02f)))) * 32767.0f);
            const uint32_t pr = 0x80000000u | ((dep & 0x7FFFu) << 16);
            const bool isHole = s.depthBoundaryTest ? (uf(rng) < 0.85f)
                              : s.cluster
                                  ? ((std::sin(float(x) * 0.2f) + std::sin(float(y) * 0.17f)) > (2.0f - s.holes * 4.0f))
                                  : (uf(rng) < s.holes);
            const uint16_t mx = FloatToHalf(s.amp * 0.01f * std::sin(float(x) * 0.05f + float(y) * 0.03f));
            const uint16_t my = FloatToHalf(s.amp * 0.006f * std::cos(float(y) * 0.07f));
            spData[idx] = isHole ? 0u : (pr | uint32_t(mx));
            uint32_t s1 = isHole ? 0u : (pr | uint32_t(my));
            if (uf(rng) < 0.01f) s1 = 0u;
            spData[mPlane + idx] = s1;
        }
    }
    out.bProj = BufferObj(ctx, spData.data(), spData.size() * 4u);

    // Weights (320*4 int8 = 1280 B = 80 uvec4), scale (16 float), bias (16 float)
    std::vector<int8_t> weights(320u * 4u);
    for (int8_t& w : weights)
    {
        const float sum3 = uf(rng) + uf(rng) + uf(rng);
        w = static_cast<int8_t>(std::clamp((sum3 - 1.5f) * 70.0f, -127.0f, 127.0f));
    }
    std::vector<float> scale(16u), bias(16u);
    for (uint32_t i = 0; i < 16u; ++i)
    {
        scale[i] = 0.002f * (0.7f + 0.6f * uf(rng));
        bias[i] = 20.0f + 20.0f * uf(rng);
    }
    out.bWeights = BufferObj(ctx, weights.data(), weights.size());
    out.bScale   = BufferObj(ctx, scale.data(), scale.size() * 4u);
    out.bBias    = BufferObj(ctx, bias.data(), bias.size() * 4u);

    // 51 push-constant words (204 B)
    if (var.model16)
    {
        out.pc = {
            s.ox, s.oy, W, H,                                          // C[0]
            s.ox, s.oy, W, H,                                          // C[1]
            W, H, FloatBits(1.0f / float(W)), FloatBits(1.0f / float(H)), // C[2] (8,9 = sizeW,sizeH)
            s.mW, s.mH, 0u, 0u,                                        // C[3]
            s.mW, s.mH, 0u, 0u,                                        // C[4]
            FloatBits(1.0f), FloatBits(1.0f), FloatBits(s.jitX), FloatBits(s.jitY), // C[5]
            0u, 0u, FloatBits(float(W)), FloatBits(float(H)),          // C[6]
            (W + 1u) / 2u, (H + 1u) / 2u, aw, ah,                      // C[7]
            0u, 0u, s.mvoX, s.mvoY,                                    // C[8]
            fW, fH, W, H,                                              // C[9] (36,37=gw,gh; 38,39=W,H)
            0u, 0u, FloatBits(1.0f / float(tw)), FloatBits(1.0f / float(th)), // C[10]
            FloatBits(1.0f / float(tw)), FloatBits(1.0f / float(th)), fPitch, s.hdr, // C[11] (46=pitch, 47=hdr)
            0u, FloatBits(s.t), FloatBits(s.flowScale)                 // 48=unused, 49=t, 50=raw flow scale
        };
    }
    else
    {
        out.pc = {
            s.ox, s.oy, W, H,                                          // C[0]
            s.ox, s.oy, W, H,                                          // C[1]
            W, H, FloatBits(1.0f / float(W)), FloatBits(1.0f / float(H)), // C[2]
            s.mW, s.mH, 0u, 0u,                                        // C[3]
            s.mW, s.mH, 0u, 0u,                                        // C[4]
            FloatBits(1.0f), FloatBits(1.0f), FloatBits(s.jitX), FloatBits(s.jitY), // C[5]
            0u, 0u, FloatBits(float(W)), FloatBits(float(H)),          // C[6]
            (W + 1u) / 2u, (H + 1u) / 2u, aw, ah,                      // C[7]
            0u, 0u, s.mvoX, s.mvoY,                                    // C[8]
            fW, fH, W, H,                                              // C[9]
            0u, 0u, FloatBits(1.0f / float(tw)), FloatBits(1.0f / float(th)), // C[10]
            FloatBits(1.0f / float(tw)), FloatBits(1.0f / float(th)), fPitch, FloatBits(4.0f), // C[11]
            s.hdr, 0u, FloatBits(s.t)                                  // 48=hdr, 49=unused, 50=when
        };
        if (var.fullMotion)
        {
            out.pc[18] = FloatBits(1.0f / float(s.mW));
            out.pc[19] = FloatBits(1.0f / float(s.mH));
            out.pc[49] = s.seed & 1u; // which way it finds a pixel's own vector
        }
    }
    return out;
}

struct RunOutputs
{
    std::vector<uint32_t> uav[5]; // u0..u4 (bindings 64..68; u4 unused when packed)
};

RunOutputs DispatchWarp(const VkCtx& ctx, VkPipeline pipe, const SceneData& sc, const VariantSpec& var)
{
    const VkFormat warpFmt = var.packed ? VK_FORMAT_R8G8B8A8_UNORM : VK_FORMAT_A2B10G10R10_UNORM_PACK32;
    ImageObj u0(ctx, sc.aw, sc.ah, VK_FORMAT_R32G32B32A32_UINT, 16u, nullptr, true);
    ImageObj u1(ctx, sc.W,  sc.H,  warpFmt, 4u, nullptr, false);
    ImageObj u2(ctx, sc.W,  sc.H,  warpFmt, 4u, nullptr, false);
    ImageObj u3(ctx, sc.W,  sc.H,  warpFmt, 4u, nullptr, false);
    ImageObj u4(ctx, sc.W,  sc.H,  warpFmt, 4u, nullptr, false);

    VkDescriptorSet ds = VK_NULL_HANDLE;
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = ctx.descPool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &ctx.dsl;
    VkCheck(vkAllocateDescriptorSets(ctx.device, &dsai, &ds), "vkAllocateDescriptorSets");

    VkDescriptorBufferInfo biFlow{sc.bFlow.buf, 0, sc.bFlow.size};
    VkDescriptorBufferInfo biProj{sc.bProj.buf, 0, sc.bProj.size};
    VkDescriptorBufferInfo biProjFlow{sc.bProjFlow.buf, 0, sc.bProjFlow.size};
    VkDescriptorBufferInfo biW{sc.bWeights.buf, 0, sc.bWeights.size};
    VkDescriptorBufferInfo biS{sc.bScale.buf, 0, sc.bScale.size};
    VkDescriptorBufferInfo biB{sc.bBias.buf, 0, sc.bBias.size};

    VkDescriptorImageInfo iiA{VK_NULL_HANDLE, sc.iFrameA.view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo iiB{VK_NULL_HANDLE, sc.iFrameB.view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo iiM{VK_NULL_HANDLE, sc.iMotion.view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo iiD{VK_NULL_HANDLE, sc.iDepth.view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo iiN{VK_NULL_HANDLE, sc.iNoise.view, VK_IMAGE_LAYOUT_GENERAL};

    VkDescriptorImageInfo iiU0{VK_NULL_HANDLE, u0.view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo iiU1{VK_NULL_HANDLE, u1.view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo iiU2{VK_NULL_HANDLE, u2.view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo iiU3{VK_NULL_HANDLE, u3.view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo iiU4{VK_NULL_HANDLE, u4.view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo iiSmp{ctx.sampler, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};

    auto wBuf = [&](uint32_t b, VkDescriptorType t, const VkDescriptorBufferInfo* info) {
        VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w.dstSet = ds; w.dstBinding = b; w.descriptorCount = 1; w.descriptorType = t; w.pBufferInfo = info;
        return w;
    };
    auto wImg = [&](uint32_t b, VkDescriptorType t, const VkDescriptorImageInfo* info) {
        VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w.dstSet = ds; w.dstBinding = b; w.descriptorCount = 1; w.descriptorType = t; w.pImageInfo = info;
        return w;
    };

    std::vector<VkWriteDescriptorSet> writes;
    writes.push_back(wBuf(0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &biFlow));
    writes.push_back(wBuf(8, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &biProj));
    writes.push_back(wImg(2, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  &iiA));
    writes.push_back(wImg(3, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  &iiB));
    writes.push_back(wImg(4, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  &iiM));
    if (var.model16)
    {
        writes.push_back(wImg(6, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  &iiD));
        writes.push_back(wImg(7, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  &iiN));
        writes.push_back(wBuf(9, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &biProjFlow));
    }
    else
    {
        writes.push_back(wImg(5, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  &iiD));
        writes.push_back(wImg(6, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  &iiN));
    }
    writes.push_back(wImg(64, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iiU0));
    writes.push_back(wImg(65, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iiU1));
    writes.push_back(wImg(66, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iiU2));
    writes.push_back(wImg(67, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iiU3));
    if (!var.packed)
        writes.push_back(wImg(68, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iiU4));
    writes.push_back(wBuf(130, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &biW));
    writes.push_back(wBuf(131, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &biS));
    writes.push_back(wBuf(132, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &biB));
    writes.push_back(wImg(192, VK_DESCRIPTOR_TYPE_SAMPLER,        &iiSmp));

    vkUpdateDescriptorSets(ctx.device, uint32_t(writes.size()), writes.data(), 0, nullptr);

    const uint32_t gx = (sc.aw + 7u) / 8u;
    const uint32_t gy = (sc.ah + 15u) / 16u;
    ctx.Submit([&](VkCommandBuffer c) {
        VkCtx::Barrier(c);
        vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, ctx.pipeLayout, 0, 1, &ds, 0, nullptr);
        vkCmdPushConstants(c, ctx.pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 204u, sc.pc.data());
        vkCmdDispatch(c, gx, gy, 1u);
        VkCtx::Barrier(c);
    });

    RunOutputs res;
    res.uav[0] = u0.ReadU32(ctx);
    res.uav[1] = u1.ReadU32(ctx);
    res.uav[2] = u2.ReadU32(ctx);
    res.uav[3] = u3.ReadU32(ctx);
    if (!var.packed)
        res.uav[4] = u4.ReadU32(ctx);
    vkResetDescriptorPool(ctx.device, ctx.descPool, 0);
    return res;
}

struct UavDiff
{
    uint32_t maxAbsDiff = 0;
    uint64_t diffPixels = 0;
    uint64_t totalPixels = 0;
    uint64_t nonZeroPixels = 0;
    bool hasFirst = false;
    uint32_t firstX = 0, firstY = 0, firstCh = 0;
    int32_t firstRef = 0, firstGot = 0;
};

UavDiff CompareNetIn(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b, uint32_t w, uint32_t h)
{
    UavDiff d{};
    d.totalPixels = uint64_t(w) * h;
    for (uint32_t y = 0; y < h; ++y)
    {
        for (uint32_t x = 0; x < w; ++x)
        {
            const size_t base = (size_t(y) * w + x) * 4u;
            bool pxDiff = false;
            bool pxNonZero = false;
            for (uint32_t word = 0; word < 4u; ++word)
            {
                const uint32_t va = a[base + word], vb = b[base + word];
                if (va != 0u) pxNonZero = true;
                if (va != vb)
                {
                    pxDiff = true;
                    for (uint32_t byte = 0; byte < 4u; ++byte)
                    {
                        const int32_t ca = int32_t((va >> (byte * 8u)) & 0xFFu);
                        const int32_t cb = int32_t((vb >> (byte * 8u)) & 0xFFu);
                        const uint32_t ad = uint32_t(std::abs(ca - cb));
                        if (ad > d.maxAbsDiff) d.maxAbsDiff = ad;
                        if (ad > 0u && !d.hasFirst)
                        {
                            d.hasFirst = true;
                            d.firstX = x; d.firstY = y; d.firstCh = word * 4u + byte;
                            d.firstRef = ca; d.firstGot = cb;
                        }
                    }
                }
            }
            if (pxDiff) ++d.diffPixels;
            if (pxNonZero) ++d.nonZeroPixels;
        }
    }
    return d;
}

UavDiff CompareRgb10A2(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b, uint32_t w, uint32_t h)
{
    UavDiff d{};
    d.totalPixels = uint64_t(w) * h;
    static constexpr uint32_t kShift[4] = {0u, 10u, 20u, 30u};
    static constexpr uint32_t kMask[4]  = {1023u, 1023u, 1023u, 3u};
    for (uint32_t y = 0; y < h; ++y)
    {
        for (uint32_t x = 0; x < w; ++x)
        {
            const size_t idx = size_t(y) * w + x;
            const uint32_t va = a[idx], vb = b[idx];
            if ((va & 0x3FFFFFFFu) != 0u) ++d.nonZeroPixels;
            if (va != vb)
            {
                ++d.diffPixels;
                for (uint32_t ch = 0; ch < 4u; ++ch)
                {
                    const int32_t ca = int32_t((va >> kShift[ch]) & kMask[ch]);
                    const int32_t cb = int32_t((vb >> kShift[ch]) & kMask[ch]);
                    const uint32_t ad = uint32_t(std::abs(ca - cb));
                    if (ad > d.maxAbsDiff) d.maxAbsDiff = ad;
                    if (ad > 0u && !d.hasFirst)
                    {
                        d.hasFirst = true;
                        d.firstX = x; d.firstY = y; d.firstCh = ch;
                        d.firstRef = ca; d.firstGot = cb;
                    }
                }
            }
        }
    }
    return d;
}

UavDiff CompareRgba8(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b, uint32_t w, uint32_t h)
{
    UavDiff d{};
    d.totalPixels = uint64_t(w) * h;
    for (uint32_t y = 0; y < h; ++y)
    {
        for (uint32_t x = 0; x < w; ++x)
        {
            const size_t idx = size_t(y) * w + x;
            const uint32_t va = a[idx], vb = b[idx];
            if (va != 0u) ++d.nonZeroPixels;
            if (va != vb)
            {
                ++d.diffPixels;
                for (uint32_t ch = 0; ch < 4u; ++ch)
                {
                    const int32_t ca = int32_t((va >> (ch * 8u)) & 0xFFu);
                    const int32_t cb = int32_t((vb >> (ch * 8u)) & 0xFFu);
                    const uint32_t ad = uint32_t(std::abs(ca - cb));
                    if (ad > d.maxAbsDiff) d.maxAbsDiff = ad;
                    if (ad > 0u && !d.hasFirst)
                    {
                        d.hasFirst = true;
                        d.firstX = x; d.firstY = y; d.firstCh = ch;
                        d.firstRef = ca; d.firstGot = cb;
                    }
                }
            }
        }
    }
    return d;
}

} // namespace

int main(int argc, char** argv)
{
    if (argc < 3)
    {
        std::fprintf(stderr, "Usage: %s <orig.spv> <delta_warp.spv> [--variant 7423|7417|7444|7420|7430|7421|7472|7445|7440|7478] [--max-diff N] [--u0-max-diff N]\n", argv[0]);
        return 2;
    }
    const std::string origPath = argv[1];
    const std::string deltaPath = argv[2];
    uint32_t variantProg = 7423u;
    uint32_t maxAllowedDiff = 0u;
    bool maxDiffExplicit = false;
    uint32_t u0MaxAllowedDiff = 0u;
    for (int i = 3; i < argc; ++i)
    {
        if (std::strcmp(argv[i], "--variant") == 0 && i + 1 < argc)
            variantProg = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        else if (std::strcmp(argv[i], "--max-diff") == 0 && i + 1 < argc)
        {
            maxAllowedDiff = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
            maxDiffExplicit = true;
        }
        else if (std::strcmp(argv[i], "--u0-max-diff") == 0 && i + 1 < argc)
            u0MaxAllowedDiff = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
    }
    VariantSpec var{};
    if (!ResolveVariant(variantProg, var))
    {
        std::fprintf(stderr, "Unknown --variant %u (expected 7423,7417,7444,7420,7430,7421,7472,7445,7440,7478)\n", variantProg);
        return 2;
    }
    // Keep u0 strict (0) unless explicitly overridden via --u0-max-diff
    const uint32_t warpMaxDiff = maxDiffExplicit ? maxAllowedDiff : 1u;

    const auto origSpv = ReadSpv(origPath);
    const auto deltaSpv = ReadSpv(deltaPath);

    VkCtx ctx{};
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "VkWarpCompare";
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    VkCheck(vkCreateInstance(&ici, nullptr, &ctx.instance), "vkCreateInstance");

    uint32_t devCount = 0;
    VkCheck(vkEnumeratePhysicalDevices(ctx.instance, &devCount, nullptr), "vkEnumeratePhysicalDevices(count)");
    if (devCount == 0)
    {
        std::fprintf(stderr, "No Vulkan physical devices found (is mesa-vulkan-drivers/llvmpipe installed?)\n");
        return 2;
    }
    std::vector<VkPhysicalDevice> physDevs(devCount);
    VkCheck(vkEnumeratePhysicalDevices(ctx.instance, &devCount, physDevs.data()), "vkEnumeratePhysicalDevices");
    ctx.phys = physDevs[0];
    for (VkPhysicalDevice pd : physDevs)
    {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(pd, &props);
        if (std::strstr(props.deviceName, "llvmpipe") != nullptr)
        {
            ctx.phys = pd;
            break;
        }
    }
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(ctx.phys, &props);
    std::printf("VkWarpCompare variant=%u (model=%u packed=%u hole=%s) device: %s (api %u.%u.%u)\n",
                var.program, var.model16 ? 16u : 18u, var.packed ? 1u : 0u,
                var.holeMinus ? "1000-z" : "1000+z",
                props.deviceName,
                VK_API_VERSION_MAJOR(props.apiVersion),
                VK_API_VERSION_MINOR(props.apiVersion),
                VK_API_VERSION_PATCH(props.apiVersion));

    uint32_t qfCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(ctx.phys, &qfCount, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qfCount);
    vkGetPhysicalDeviceQueueFamilyProperties(ctx.phys, &qfCount, qfs.data());
    for (uint32_t i = 0; i < qfCount; ++i)
    {
        if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT)
        {
            ctx.queueFamily = i;
            break;
        }
    }

    float qPrio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = ctx.queueFamily;
    qci.queueCount = 1;
    qci.pQueuePriorities = &qPrio;

    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    f13.shaderIntegerDotProduct = VK_TRUE;
    f13.subgroupSizeControl = VK_TRUE;

    VkPhysicalDeviceFeatures feats{};
    feats.shaderStorageImageExtendedFormats = VK_TRUE;
    feats.robustBufferAccess = VK_TRUE;
    feats.shaderStorageImageWriteWithoutFormat = VK_TRUE;
    feats.shaderImageGatherExtended = VK_TRUE;

    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &f13;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.pEnabledFeatures = &feats;
    VkCheck(vkCreateDevice(ctx.phys, &dci, nullptr, &ctx.device), "vkCreateDevice");

    vkGetDeviceQueue(ctx.device, ctx.queueFamily, 0, &ctx.queue);
    vkGetPhysicalDeviceMemoryProperties(ctx.phys, &ctx.memProps);

    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci.queueFamilyIndex = ctx.queueFamily;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VkCheck(vkCreateCommandPool(ctx.device, &cpci, nullptr, &ctx.pool), "vkCreateCommandPool");

    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = ctx.pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCheck(vkAllocateCommandBuffers(ctx.device, &cbai, &ctx.cb), "vkAllocateCommandBuffers");

    VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sci.magFilter = VK_FILTER_LINEAR;
    sci.minFilter = VK_FILTER_LINEAR;
    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.maxLod = 1000.0f;
    VkCheck(vkCreateSampler(ctx.device, &sci, nullptr, &ctx.sampler), "vkCreateSampler");

    std::vector<VkDescriptorSetLayoutBinding> bindings;
    bindings.push_back({0,   VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
    bindings.push_back({2,   VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
    bindings.push_back({3,   VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
    bindings.push_back({4,   VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
    if (var.model16)
    {
        bindings.push_back({6, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
        bindings.push_back({7, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
        bindings.push_back({8, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
        bindings.push_back({9, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
    }
    else
    {
        bindings.push_back({5, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
        bindings.push_back({6, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
        bindings.push_back({8, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
    }
    bindings.push_back({64,  VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
    bindings.push_back({65,  VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
    bindings.push_back({66,  VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
    bindings.push_back({67,  VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
    if (!var.packed)
        bindings.push_back({68, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
    bindings.push_back({130, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
    bindings.push_back({131, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
    bindings.push_back({132, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
    bindings.push_back({192, VK_DESCRIPTOR_TYPE_SAMPLER,        1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});

    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dslci.bindingCount = uint32_t(bindings.size());
    dslci.pBindings = bindings.data();
    VkCheck(vkCreateDescriptorSetLayout(ctx.device, &dslci, nullptr, &ctx.dsl), "vkCreateDescriptorSetLayout");

    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 204u};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &ctx.dsl;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;
    VkCheck(vkCreatePipelineLayout(ctx.device, &plci, nullptr, &ctx.pipeLayout), "vkCreatePipelineLayout");

    const std::array<VkDescriptorPoolSize, 5> poolSizes = {{
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 128},
        {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  256},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  256},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 128},
        {VK_DESCRIPTOR_TYPE_SAMPLER,        64},
    }};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = 64;
    dpci.poolSizeCount = uint32_t(poolSizes.size());
    dpci.pPoolSizes = poolSizes.data();
    VkCheck(vkCreateDescriptorPool(ctx.device, &dpci, nullptr, &ctx.descPool), "vkCreateDescriptorPool");

    VkPipeline origPipe = CreateComputePipe(ctx, origSpv);
    VkPipeline deltaPipe = CreateComputePipe(ctx, deltaSpv);

    std::vector<SceneDesc> scenes = {
        // Core M18/M16 coverage: t = 1/6, 0.25, 0.5, 0.75; HDR on/off; origin != 0; odd dims; formats; depth 2^-14
        {"sdr_t50",        1, 320, 180, 160,  90, 0,  0, 0, 0.5f,          0.03f,  1.0f,  0.25f, -0.2f, FrameFmt::Rgb10A2, false, 0,  0, 0,  80,  45, 0, 0.50f, 0.10f, 4.0f, false},
        {"sdr_t16",       31, 320, 180, 160,  90, 0,  0, 0, 1.0f / 6.0f,   0.08f,  1.5f,  0.25f, -0.2f, FrameFmt::Rgb10A2, false, 0,  0, 0,  80,  45, 8, 0.40f, 0.10f, 3.0f, false},
        {"sdr_t25",        2, 320, 180, 320, 180, 0,  0, 0, 0.25f,         0.00f,  1.0f,  0.25f, -0.2f, FrameFmt::Rgb10A2, false, 0,  0, 0,  80,  45, 0, 0.50f, 0.05f, 4.0f, false},
        {"sdr_t75",       21, 320, 180, 200, 112, 0,  0, 0, 0.75f,         0.05f,  2.0f,  0.49f,  0.49f,FrameFmt::Rgb10A2, false, 0,  0, 0,  80,  45, 4, 0.65f, 0.08f, 2.5f, false},
        {"hdr_t25",        5, 320, 180, 160,  90, 0,  0, 1, 0.25f,         0.03f,  1.0f,  0.25f, -0.2f, FrameFmt::Rgb10A2, false, 0,  0, 0,  80,  45, 0, 0.50f, 0.05f, 4.0f, false},
        {"hdr_t75_holes",  6, 320, 180, 160,  90, 0,  0, 1, 0.75f,         0.20f,  2.0f,  0.25f, -0.2f, FrameFmt::Rgb10A2, false, 0,  0, 0,  80,  45, 0, 0.35f, 0.15f, 4.0f, false},
        {"edge_origin",    7, 320, 180, 192, 108, 8, 24, 0, 0.5f,          0.03f,  1.5f,  0.25f, -0.2f, FrameFmt::Rgb10A2, false, 5,  0, 0,  80,  45, 6, 0.50f, 0.05f, 4.0f, false},
        {"odd_dims",       8, 321, 179, 160,  90, 0,  0, 0, 0.25f,         0.05f,  2.0f,  0.25f, -0.2f, FrameFmt::Rgb10A2, false, 3,  0, 0,  80,  45, 5, 0.50f, 0.05f, 4.0f, false},
        {"rgba8_in",       9, 320, 180, 256, 144, 0,  0, 0, 0.5f,          0.03f,  1.0f,  0.25f, -0.2f, FrameFmt::Rgba8,   false, 0,  0, 0,  80,  45, 0, 0.50f, 0.05f, 4.0f, false},
        {"rgba16f_in",    10, 320, 180, 256, 144, 0,  0, 0, 0.5f,          0.03f,  1.0f,  0.25f, -0.2f, FrameFmt::Rgba16F, false, 0,  0, 0,  80,  45, 0, 0.50f, 0.05f, 4.0f, false},
        {"mv_origin_hole",13, 320, 180, 213, 120, 0,  0, 0, 0.5f,          0.30f,  4.0f,  0.25f, -0.2f, FrameFmt::Rgb10A2, false, 0, 16, 8,  80,  45, 0, 0.50f, 0.05f, 4.0f, false},
        {"depth_2m14",    32, 256, 144, 128,  72, 0,  0, 0, 0.5f,          0.85f,  2.0f,  0.25f, -0.2f, FrameFmt::Rgb10A2, false, 0,  0, 0,  64,  36, 0, 0.50f, 0.05f, 4.0f, true},
        // W16 §4 MODEL16 specific coverage: t9 100%, 0%, mixed 30-70%, y==0, R=0.25, 0.5 (f=0.5 ties!), 1.0, >1.0, pitch>gw
        {"t9_all100",     33, 256, 144, 128,  72, 0,  0, 0, 0.5f,          0.05f,  1.5f,  0.25f, -0.2f, FrameFmt::Rgb10A2, false, 0,  0, 0,  64,  36, 7, 1.00f, 0.25f, 4.0f, false},
        {"t9_none0",      34, 256, 144, 128,  72, 0,  0, 0, 0.5f,          0.05f,  1.5f,  0.25f, -0.2f, FrameFmt::Rgb10A2, false, 0,  0, 0,  64,  36, 9, 0.00f, 0.00f, 3.5f, false},
        {"r05_f05_ties",  35, 256, 144, 128,  72, 0,  0, 0, 0.5f,          0.05f,  1.5f,  0.25f, -0.2f, FrameFmt::Rgb10A2, false, 0,  0, 0, 128,  72, 11,0.50f, 0.15f, 2.0f, false},
        {"r10_eq",        36, 192, 112,  96,  56, 0,  0, 0, 0.25f,         0.05f,  1.5f,  0.25f, -0.2f, FrameFmt::Rgb10A2, false, 0,  0, 0, 192, 112, 13,0.45f, 0.10f, 2.0f, false},
        // Exactly 1.5 times the motion vectors, without jitter: every third row is right between two of them
        {"mv_ratio_15",   38, 960, 540, 640, 360, 0,  0, 0, 0.5f,          0.05f,  3.0f,  0.0f,   0.0f, FrameFmt::Rgb10A2, false, 0,  0, 0, 240, 135, 0, 0.50f, 0.05f, 4.0f, false},
        {"r_gt1_125",     37, 192, 112,  96,  56, 0,  0, 0, 0.75f,         0.05f,  1.5f,  0.25f, -0.2f, FrameFmt::Rgb10A2, false, 0,  0, 0, 240, 140, 17,0.55f, 0.10f, 2.0f, false},
    };

    static constexpr const char* kUavNames[5] = {"u0(netIn)", "u1(optA)", "u2(optB)", "u3(warpA)", "u4(warpB)"};
    const int numUavs = var.packed ? 4 : 5;
    int failures = 0;
    uint32_t worstU0Diff = 0u;
    uint32_t worstWarpDiff = 0u;

    for (const auto& s : scenes)
    {
        SceneData sc = BuildScene(ctx, s, var);
        RunOutputs refOut = DispatchWarp(ctx, origPipe, sc, var);
        RunOutputs gotOut = DispatchWarp(ctx, deltaPipe, sc, var);
        // In an odd size the last texels of the network's input also have pixels past the picture's edge. XeFG's warps for motion vectors of the
        // output's size have something else there than Delta-FG's kernels. It's no part of the picture, so it is only counted (as VkComposeCompare)
        uint32_t past = 0u;
        if (var.fullMotion)
            for (size_t i = 0; i + 4u <= gotOut.uav[0].size(); i += 4u)
            {
                const uint32_t* ref = &refOut.uav[0][i];
                uint32_t* got = &gotOut.uav[0][i];
                const size_t x = i / 4u % sc.aw, y = i / 4u / sc.aw;
                if ((x * 2u + 1u < sc.W && y * 2u + 1u < sc.H) || std::equal(ref, ref + 4, got)) continue;
                std::copy_n(ref, 4, got);
                ++past;
            }

        bool sceneOk = true;
        std::printf("scene %-15s (%ux%u t=%.3f hdr=%u): ", s.name, s.W, s.H, s.t, s.hdr);
        for (int u = 0; u < numUavs; ++u)
        {
            const UavDiff d = (u == 0)
                ? CompareNetIn(refOut.uav[u], gotOut.uav[u], sc.aw, sc.ah)
                : (var.packed ? CompareRgba8(refOut.uav[u], gotOut.uav[u], sc.W, sc.H)
                              : CompareRgb10A2(refOut.uav[u], gotOut.uav[u], sc.W, sc.H));
            const uint32_t limit = (u == 0) ? u0MaxAllowedDiff : warpMaxDiff;
            if (u == 0)
            {
                if (d.maxAbsDiff > worstU0Diff) worstU0Diff = d.maxAbsDiff;
            }
            else
            {
                if (d.maxAbsDiff > worstWarpDiff) worstWarpDiff = d.maxAbsDiff;
            }
            if (d.nonZeroPixels == 0)
            {
                sceneOk = false;
                std::printf("%s=ALL_ZERO ", kUavNames[u]);
            }
            else if (d.maxAbsDiff > limit || (limit == 0u && d.diffPixels > 0u) || (limit > 0u && (d.diffPixels * 1000ull > d.totalPixels)))
            {
                sceneOk = false;
                std::printf("%s=DIFF(max=%u,px=%llu,first=(%u,%u,ch%u):%d!=%d) ",
                            kUavNames[u], d.maxAbsDiff, static_cast<unsigned long long>(d.diffPixels),
                            d.firstX, d.firstY, d.firstCh, d.firstRef, d.firstGot);
            }
            else if (d.diffPixels > 0)
            {
                std::printf("%s=ok(max=%u,px=%llu,first=(%u,%u,ch%u)) ",
                            kUavNames[u], d.maxAbsDiff, static_cast<unsigned long long>(d.diffPixels),
                            d.firstX, d.firstY, d.firstCh);
            }
            else
            {
                std::printf("%s=exact ", kUavNames[u]);
            }
        }
        if (past) std::printf("past the edge: %u texels of the network's input", past);
        std::printf("\n");
        if (!sceneOk) ++failures;
    }

    vkDestroyPipeline(ctx.device, origPipe, nullptr);
    vkDestroyPipeline(ctx.device, deltaPipe, nullptr);
    vkDestroyDescriptorPool(ctx.device, ctx.descPool, nullptr);
    vkDestroyPipelineLayout(ctx.device, ctx.pipeLayout, nullptr);
    vkDestroyDescriptorSetLayout(ctx.device, ctx.dsl, nullptr);
    vkDestroySampler(ctx.device, ctx.sampler, nullptr);
    vkDestroyCommandPool(ctx.device, ctx.pool, nullptr);
    vkDestroyDevice(ctx.device, nullptr);
    vkDestroyInstance(ctx.instance, nullptr);

    std::printf("VkWarpCompare variant=%u summary: %zu scenes, failures=%d, worst_u0_diff=%u (limit=%u), worst_warp_diff=%u (limit=%u)\n",
                var.program, scenes.size(), failures, worstU0Diff, u0MaxAllowedDiff, worstWarpDiff, warpMaxDiff);
    return failures == 0 ? 0 : 1;
}
