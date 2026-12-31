#include "xvk_coopmat.h"
#include "xvk_internal.h"
#include "VulkanPolicy.h"
#include "../WineCompat.h"
#include "../MfgPort/Cuda/cuda_layers.h"
#include "../MfgPort/Sha256.h"
#include <algorithm>
#include <charconv>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <utility>

namespace xvk
{
namespace
{
constexpr size_t kMaxModuleBytes = 4 * 1024 * 1024;

bool IsSpirvWords(const std::vector<uint32_t>& words) noexcept
{
    return words.size() >= 5 && words[0] == 0x07230203u;
}

// Checks whether a SPIR-V module declares OpExtension "SPV_KHR_cooperative_matrix" or OpCapability CooperativeMatrixKHR (6022)
bool UsesCoopMatrix(const std::vector<uint32_t>& words) noexcept
{
    if (!IsSpirvWords(words))
        return false;

    for (size_t i = 5; i < words.size();)
    {
        const uint32_t word = words[i];
        const uint32_t count = word >> 16;
        const uint32_t op = word & 0xFFFFu;
        if (!count || i + count > words.size())
            break;

        if (op == 17 && count >= 2 && words[i + 1] == 6022u) // OpCapability CooperativeMatrixKHR
            return true;

        if (op == 10 && count >= 2) // OpExtension
        {
            const char* ext = reinterpret_cast<const char*>(&words[i + 1]);
            const size_t maxBytes = (count - 1) * sizeof(uint32_t);
            if (std::strncmp(ext, "SPV_KHR_cooperative_matrix", maxBytes) == 0)
                return true;
        }

        i += count;
    }

    return false;
}

std::vector<uint32_t> LoadSpirvFile(const std::filesystem::path& path) noexcept
{
    try
    {
        std::error_code ec;
        const auto bytes = std::filesystem::file_size(path, ec);
        if (ec || bytes < 20 || bytes > kMaxModuleBytes || (bytes % 4) != 0)
            return {};

        std::ifstream file(path, std::ios::binary);
        if (!file)
            return {};

        std::vector<uint32_t> words(static_cast<size_t>(bytes / 4));
        if (!file.read(reinterpret_cast<char*>(words.data()), static_cast<std::streamsize>(bytes)))
            return {};

        if (!UsesCoopMatrix(words))
            return {};

        return words;
    }
    catch (...)
    {
        return {};
    }
}
uint32_t FormatBytesPerPixel(VkFormat fmt) noexcept
{
    switch (fmt)
    {
    case VK_FORMAT_R32G32B32A32_UINT:
    case VK_FORMAT_R32G32B32A32_SINT:
    case VK_FORMAT_R32G32B32A32_SFLOAT:
        return 16u;
    case VK_FORMAT_R32G32_UINT:
    case VK_FORMAT_R32G32_SINT:
    case VK_FORMAT_R32G32_SFLOAT:
    case VK_FORMAT_R16G16B16A16_UINT:
    case VK_FORMAT_R16G16B16A16_SINT:
    case VK_FORMAT_R16G16B16A16_SFLOAT:
        return 8u;
    case VK_FORMAT_R32_UINT:
    case VK_FORMAT_R32_SINT:
    case VK_FORMAT_R32_SFLOAT:
    case VK_FORMAT_R8G8B8A8_UNORM:
    case VK_FORMAT_R8G8B8A8_UINT:
    case VK_FORMAT_R8G8B8A8_SINT:
        return 4u;
    default:
        return 0u;
    }
}

std::string SanitizeJsonStr(const char* s)
{
    std::string out;
    for (; s && *s; ++s)
    {
        if (*s == '"' || *s == '\\')
            out.push_back('_');
        else if (*s >= 32 && *s < 127)
            out.push_back(*s);
    }
    return out;
}
} // namespace

bool CoopMatrixRoute::SelectTile(const VkCooperativeMatrixPropertiesKHR* properties, uint32_t count,
                                 uint32_t& m, uint32_t& n, uint32_t& k, bool prefer16x16x32) noexcept
{
    m = n = k = 0;
    if (!properties || !count)
        return false;

    // Prefer 16x16x32 (RDNA 4 Double-K 128-bit load) when explicitly enabled & available,
    // then 16x16x16 (AMD RDNA 4 / RDNA 3 WMMA Wave32), then 8x8x32 (Intel Arc / Battlemage XMX SIMD16).
    // Only admit devices advertising an exact supported SINT8 x SINT8 -> SINT32 subgroup shape.
    bool has16x16x32 = false;
    bool has16x16x16 = false;
    bool has8x8x32 = false;
    for (uint32_t i = 0; i < count; ++i)
    {
        const auto& p = properties[i];
        if (p.scope != VK_SCOPE_SUBGROUP_KHR || p.saturatingAccumulation ||
            p.AType != VK_COMPONENT_TYPE_SINT8_KHR ||
            p.BType != VK_COMPONENT_TYPE_SINT8_KHR ||
            p.CType != VK_COMPONENT_TYPE_SINT32_KHR ||
            p.ResultType != VK_COMPONENT_TYPE_SINT32_KHR)
            continue;
        if (p.MSize == 16u && p.NSize == 16u && p.KSize == 32u)
            has16x16x32 = true;
        else if (p.MSize == 16u && p.NSize == 16u && p.KSize == 16u)
            has16x16x16 = true;
        else if (p.MSize == 8u && p.NSize == 8u && p.KSize == 32u)
            has8x8x32 = true;
    }
    if (prefer16x16x32 && has16x16x32)
    {
        m = 16u;
        n = 16u;
        k = 32u;
        return true;
    }
    if (has16x16x16)
    {
        m = 16u;
        n = 16u;
        k = 16u;
        return true;
    }
    if (has8x8x32)
    {
        m = 8u;
        n = 8u;
        k = 32u;
        return true;
    }

    return false;
}

CoopMatrixRoute::~CoopMatrixRoute()
{
    SavePipelineCache();
    if (!device_ || !destroyPipeline_)
        return;

    for (auto& pipeline : pipelines_)
    {
        if (pipeline)
        {
            destroyPipeline_(device_, pipeline, nullptr);
            pipeline = VK_NULL_HANDLE;
        }
    }
    for (auto& pipeline : pipelinesStride5_)
    {
        if (pipeline)
        {
            destroyPipeline_(device_, pipeline, nullptr);
            pipeline = VK_NULL_HANDLE;
        }
    }
    for (auto& variantPipes : pipelinesFlowAb_)
    {
        for (auto& pipeline : variantPipes)
        {
            if (pipeline)
            {
                destroyPipeline_(device_, pipeline, nullptr);
                pipeline = VK_NULL_HANDLE;
            }
        }
    }
    for (auto& pipeline : pipelinesUpSkipCache_)
    {
        if (pipeline)
        {
            destroyPipeline_(device_, pipeline, nullptr);
            pipeline = VK_NULL_HANDLE;
        }
    }
    for (auto& variantPipes : pipelinesFlowTh_)
    {
        for (auto& pipeline : variantPipes)
        {
            if (pipeline)
            {
                destroyPipeline_(device_, pipeline, nullptr);
                pipeline = VK_NULL_HANDLE;
            }
        }
    }
    for (auto& pipeline : pipelinesOther_)
    {
        if (pipeline)
        {
            destroyPipeline_(device_, pipeline, nullptr);
            pipeline = VK_NULL_HANDLE;
        }
    }
    for (auto& pipeline : pipelinesParityBase_)
    {
        if (pipeline)
        {
            destroyPipeline_(device_, pipeline, nullptr);
            pipeline = VK_NULL_HANDLE;
        }
    }
    for (size_t i = 0; i < parity_.size(); ++i)
        ReleaseParityBuffer(i);
    if (pipelineCache_ && destroyPipelineCache_)
    {
        destroyPipelineCache_(device_, pipelineCache_, nullptr);
        pipelineCache_ = VK_NULL_HANDLE;
    }
}

bool CoopMatrixRoute::Install(Device& owner, const DeviceDesc& desc, const std::filesystem::path& usualDir,
                              const CoopMatrixOptions& options, std::string& reason) noexcept
{
    try
    {
        if (device_)
        {
            reason = "already_attempted";
            return false;
        }
        if (!desc.coopMatrixExtensions)
        {
            reason = "no_extensions";
            return false;
        }
        if (!desc.device || !desc.physicalDevice || !desc.getInstanceProcAddr)
        {
            reason = "device_inputs";
            return false;
        }

        const auto gdpa = reinterpret_cast<PFN_vkGetDeviceProcAddr>(
            desc.getInstanceProcAddr(desc.instance, "vkGetDeviceProcAddr"));
        const auto props2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
            desc.getInstanceProcAddr(desc.instance, "vkGetPhysicalDeviceProperties2"));
        const auto coopPropsFn = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
            desc.getInstanceProcAddr(desc.instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));

        if (!gdpa || !props2 || !coopPropsFn)
        {
            reason = "instance_functions";
            return false;
        }

        uint32_t propCount = 0;
        if (coopPropsFn(desc.physicalDevice, &propCount, nullptr) != VK_SUCCESS || !propCount || propCount > 256)
        {
            reason = "no_s8_matrix_shape";
            return false;
        }

        std::vector<VkCooperativeMatrixPropertiesKHR> props(
            propCount, VkCooperativeMatrixPropertiesKHR{VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR});
        if (coopPropsFn(desc.physicalDevice, &propCount, props.data()) != VK_SUCCESS)
        {
            reason = "no_s8_matrix_shape";
            return false;
        }

        VkPhysicalDeviceSubgroupSizeControlProperties subgroupCtrl{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES};
        VkPhysicalDeviceDriverProperties driverProps{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES, &subgroupCtrl};
        VkPhysicalDeviceSubgroupProperties subgroup{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES, &driverProps};
        VkPhysicalDeviceProperties2 devProps{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &subgroup};
        props2(desc.physicalDevice, &devProps);
        devProps.properties.vendorID = VulkanPolicy::DriverVendor(static_cast<uint32_t>(driverProps.driverID), devProps.properties.vendorID);

        bool allowK32 = true;
        {
            wchar_t envBuf[16]{};
            const DWORD envN = GetEnvironmentVariableW(L"XEFG_COOP_MATRIX_K32", envBuf, static_cast<DWORD>(std::size(envBuf)));
            if (envN > 0 && envN < std::size(envBuf) &&
                (envBuf[0] == L'0' || envBuf[0] == L'f' || envBuf[0] == L'F' || envBuf[0] == L'n' || envBuf[0] == L'N'))
            {
                allowK32 = false;
            }
        }
        const auto& gpu = devProps.properties;
        bool unrolled = false;
        {
            wchar_t exe[MAX_PATH]{}, env[8]{};
            const DWORD exeLength = GetModuleFileNameW(nullptr, exe, MAX_PATH);
            const DWORD envLength = GetEnvironmentVariableW(L"XEFG_COOP_MATRIX_UNROLLED", env, static_cast<DWORD>(std::size(env)));
            std::error_code ec;
            unrolled = VulkanPolicy::DriverKeepsLoops(static_cast<uint32_t>(driverProps.driverID),
                    VulkanPolicy::IsAmdRdna4Device(gpu.vendorID, gpu.deviceID, gpu.deviceName),
                    std::wstring_view(exe, exeLength < MAX_PATH ? exeLength : 0u), std::wstring_view(env, envLength < std::size(env) ? envLength : 0u)) &&
                std::filesystem::is_regular_file(usualDir / L"unrolled" / L"coopmat_layers.tsv", ec);
        }
        const std::filesystem::path moduleDir = unrolled ? usualDir / L"unrolled" : usualDir;
        std::error_code k32DirEc;
        const std::filesystem::path k32Dir = moduleDir / L"k32_16x16x32";
        const auto intelArch = VulkanPolicy::ClassifyIntelArch(gpu.vendorID, gpu.deviceID, std::string_view(gpu.deviceName));
        if (intelArch == VulkanPolicy::IntelArch::NoXmxIgpu)
        {
            reason = "intel_no_xmx_igpu";
            return false;
        }
        const bool preferK32 = allowK32 && VulkanPolicy::IsAmdRdna4Device(gpu.vendorID, gpu.deviceID, gpu.deviceName) &&
            std::filesystem::is_regular_file(k32Dir / L"coopmat_layers.tsv", k32DirEc);

        uint32_t m = 0, n = 0, k = 0;
        if (!SelectTile(props.data(), propCount, m, n, k, preferK32))
        {
            reason = "no_s8_matrix_shape";
            return false;
        }

        const uint32_t wantedSubgroup = (m == 8u && n == 8u && k == 32u) ? 16u : 32u;
        const bool supportsWantedSubgroup =
            (subgroupCtrl.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0 &&
            subgroupCtrl.minSubgroupSize <= wantedSubgroup && subgroupCtrl.maxSubgroupSize >= wantedSubgroup;
        if (!supportsWantedSubgroup && subgroup.subgroupSize != wantedSubgroup)
        {
            reason = "no_s8_matrix_shape";
            return false;
        }
        if (options.matCLayout == MatCLayout::Emulated)
        {
            reason = "no_s8_matrix_shape";
            return false;
        }
        device_ = desc.device;
        physicalDevice_ = desc.physicalDevice;
        getPhysMemProps_ = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(desc.getInstanceProcAddr(desc.instance, "vkGetPhysicalDeviceMemoryProperties"));
        options_ = options;
        tileM_ = m;
        tileN_ = n;
        tileK_ = k;
        subgroupSize_ = wantedSubgroup;
        requireSubgroupSize_ = supportsWantedSubgroup && options.subgroupSizeControlEnabled;
        requireFullSubgroups_ = options.computeFullSubgroupsEnabled;
        if (tileM_ == 8u && tileN_ == 8u && tileK_ == 32u && !requireSubgroupSize_)
        {
            // Intel XMX 8x8x32 shader hardcodes SIMD16 subgroup indexing (sg = tid >> 4); refuse if SIMD16 cannot be enforced.
            reason = "no_subgroup_size_control";
            return false;
        }

        const bool isRdna2Gpu = (VulkanPolicy::ClassifyAmdArch(
            devProps.properties.vendorID, devProps.properties.deviceID,
            std::string_view(devProps.properties.deviceName), false) == VulkanPolicy::AmdArch::Rdna2);
        rdna2OptInActive_ = isRdna2Gpu && options.rdna2OptIn;
        gpuArch_ = GpuArch::Generic;
        if (devProps.properties.vendorID == 0x1002u && tileM_ == 16u && tileN_ == 16u && (tileK_ == 16u || tileK_ == 32u) && subgroupSize_ == 32u)
        {
            const auto amdArch = VulkanPolicy::ClassifyAmdArch(
                devProps.properties.vendorID, devProps.properties.deviceID,
                std::string_view(devProps.properties.deviceName), /*hasWmma16x16x16Wave32=*/true);
            if (amdArch == VulkanPolicy::AmdArch::Rdna4)
                gpuArch_ = GpuArch::Rdna4;
            else if (amdArch == VulkanPolicy::AmdArch::Rdna3)
                gpuArch_ = GpuArch::Rdna3;

            // RX 7700 XT probe on Adrenalin 26.6.2 (LLPC) showed radv_reg + local=256 inflates VGPRs
            // on L_9481d452 (57->78), L_06e97933 (66->96), and L_3ed03daf (57->78), whereas 26.11.2
            // compiles them to 33-35 VGPRs. Keep those 3 layers on local=128 for AMD LLPC < 26.10.
            rdna3LegacyLlpc_ = false;
            if (gpuArch_ == GpuArch::Rdna3 && driverProps.driverID == VK_DRIVER_ID_AMD_PROPRIETARY)
            {
                unsigned drvMajor = 0, drvMinor = 0;
                const std::string_view version(driverProps.driverInfo);
                const char* end = version.data() + version.size();
                const auto major = std::from_chars(version.data(), end, drvMajor);
                if (major.ec == std::errc{} && major.ptr != end && *major.ptr == '.' &&
                    std::from_chars(major.ptr + 1, end, drvMinor).ec == std::errc{} &&
                    (drvMajor < 26u || (drvMajor == 26u && drvMinor < 10u)))
                {
                    rdna3LegacyLlpc_ = true;
                }
            }
        }
        else if (devProps.properties.vendorID == 0x8086u && tileM_ == 8u && tileN_ == 8u && tileK_ == 32u)
        {
            if (intelArch == VulkanPolicy::IntelArch::Xe3)
                gpuArch_ = GpuArch::IntelXe3;
            else if (intelArch == VulkanPolicy::IntelArch::BattlemageXe2)
                gpuArch_ = GpuArch::IntelXe2;
            else if (intelArch == VulkanPolicy::IntelArch::XeLpgPlus)
                gpuArch_ = GpuArch::IntelXeLpgPlus;
            else if (intelArch == VulkanPolicy::IntelArch::AlchemistDg2)
                gpuArch_ = GpuArch::IntelDg2;
        }

#define LOAD_FN(member, name) member = reinterpret_cast<PFN_##name>(gdpa(device_, #name))
        LOAD_FN(createShaderModule_, vkCreateShaderModule);
        LOAD_FN(destroyShaderModule_, vkDestroyShaderModule);
        LOAD_FN(createComputePipelines_, vkCreateComputePipelines);
        LOAD_FN(destroyPipeline_, vkDestroyPipeline);
        LOAD_FN(createPipelineCache_, vkCreatePipelineCache);
        LOAD_FN(destroyPipelineCache_, vkDestroyPipelineCache);
        LOAD_FN(getPipelineCacheData_, vkGetPipelineCacheData);
        LOAD_FN(bindPipeline_, vkCmdBindPipeline);
        LOAD_FN(pushDescriptorSet_, vkCmdPushDescriptorSetKHR);
        LOAD_FN(pushConstants_, vkCmdPushConstants);
        LOAD_FN(dispatch_, vkCmdDispatch);
        LOAD_FN(writeTimestamp_, vkCmdWriteTimestamp);
        LOAD_FN(barrier_, vkCmdPipelineBarrier2);
        LOAD_FN(createBuffer_, vkCreateBuffer);
        LOAD_FN(destroyBuffer_, vkDestroyBuffer);
        LOAD_FN(getBufMemReq_, vkGetBufferMemoryRequirements);
        LOAD_FN(allocateMemory_, vkAllocateMemory);
        LOAD_FN(freeMemory_, vkFreeMemory);
        LOAD_FN(bindBufMem_, vkBindBufferMemory);
        LOAD_FN(mapMemory_, vkMapMemory);
        LOAD_FN(unmapMemory_, vkUnmapMemory);
        LOAD_FN(copyImageToBuffer_, vkCmdCopyImageToBuffer);
        if (desc.pipelineExecutableProperties)
        {
            LOAD_FN(getPipelineExecProps_, vkGetPipelineExecutablePropertiesKHR);
            LOAD_FN(getPipelineExecStats_, vkGetPipelineExecutableStatisticsKHR);
            pipelineExecStats_ = (getPipelineExecProps_ != nullptr && getPipelineExecStats_ != nullptr);
        }
#undef LOAD_FN

        if (!createShaderModule_ || !destroyShaderModule_ || !createComputePipelines_ || !destroyPipeline_ ||
            !bindPipeline_ || !pushDescriptorSet_ || !pushConstants_ || !dispatch_ || !barrier_)
        {
            reason = "device_functions";
            return false;
        }

        // Enable register-only (zero-sAcc) WMMA shaders when the Wave32 16x16x16 matC register layout
        // is verified (gfx11 -> radv_reg, gfx12 -> gfx12_reg). Can be disabled via XEFG_COOP_MATRIX_RADV_REG=0.
        bool allowRegOnly = true;
        {
            wchar_t envBuf[16]{};
            const DWORD n = GetEnvironmentVariableW(L"XEFG_COOP_MATRIX_RADV_REG", envBuf, static_cast<DWORD>(std::size(envBuf)));
            if (n > 0 && n < std::size(envBuf) && (envBuf[0] == L'0' || envBuf[0] == L'f' || envBuf[0] == L'F' || envBuf[0] == L'n' || envBuf[0] == L'N'))
                allowRegOnly = false;
        }
        MatCLayout activeLayout = MatCLayout::Unknown;
        if (allowRegOnly && tileM_ == 16u && tileN_ == 16u && tileK_ == 16u && subgroupSize_ == 32u)
        {
            if (options.matCLayout == MatCLayout::Gfx11Reg || options.matCLayout == MatCLayout::Gfx12Reg)
            {
                activeLayout = options.matCLayout;
            }
            // Do not guess register-only layout from GPU arch when MatCLayout::Unknown (e.g. native Vulkan
            // without a verified matC probe); keep standard sAcc shaders unless the hardware probe confirmed
            // Gfx11Reg or Gfx12Reg (which D3D12VulkanWmma always runs on both Windows and Wine/Proton RADV).
        }
        const std::filesystem::path regDir = (activeLayout == MatCLayout::Gfx12Reg)
            ? (moduleDir / L"gfx12_reg")
            : ((activeLayout == MatCLayout::Gfx11Reg) ? (moduleDir / L"radv_reg") : std::filesystem::path{});
        std::error_code dirEc;
        const bool useRegDir = !regDir.empty() && std::filesystem::is_directory(regDir, dirEc);
        const bool useRadvReg = useRegDir;

        wchar_t rdna3ModeEnv[32]{};
        const DWORD rdna3ModeLen = GetEnvironmentVariableW(
            L"XEFG_COOP_MATRIX_RDNA3_REG_MODE", rdna3ModeEnv, static_cast<DWORD>(std::size(rdna3ModeEnv)));
        const std::wstring_view rdna3ModeView =
            (rdna3ModeLen > 0 && rdna3ModeLen < std::size(rdna3ModeEnv))
                ? std::wstring_view(rdna3ModeEnv, rdna3ModeLen)
                : std::wstring_view{};
        const VulkanPolicy::Rdna3RegMode rdna3RegMode = VulkanPolicy::ResolveRdna3RegMode(
            rdna3ModeView, static_cast<int32_t>(options.rdna3RegMode), allowRegOnly);

        wchar_t flowLdsEnv[32]{};
        const DWORD flowLdsLen = GetEnvironmentVariableW(
            L"XEFG_COOP_MATRIX_FLOW_LDS_MODE", flowLdsEnv, static_cast<DWORD>(std::size(flowLdsEnv)));
        if (flowLdsLen > 0 && flowLdsLen < std::size(flowLdsEnv))
        {
            VulkanPolicy::SetFlowLdsMode(VulkanPolicy::ParseFlowLdsMode(std::wstring_view(flowLdsEnv, flowLdsLen)));
        }
        const VulkanPolicy::FlowLdsMode flowLdsMode = VulkanPolicy::GetFlowLdsMode();
        {
            wchar_t upCacheEnv[16]{};
            const DWORD upCacheLen = GetEnvironmentVariableW(
                L"XEFG_COOP_MATRIX_UPSKIP_CACHE", upCacheEnv, static_cast<DWORD>(std::size(upCacheEnv)));
            if (upCacheLen > 0 && upCacheLen < std::size(upCacheEnv))
                VulkanPolicy::SetUpSkipCacheEnabled(VulkanPolicy::ParseUpSkipCacheEnv(std::wstring_view(upCacheEnv, upCacheLen)));
        }
        isRdna3Discrete_ =
            (VulkanPolicy::ClassifyAmdArch(gpu.vendorID, gpu.deviceID, std::string_view(gpu.deviceName)) == VulkanPolicy::AmdArch::Rdna3) &&
            (gpu.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU);

        // Per-kernel reg-only gate delegated to VulkanPolicy::CoopMatLayerWantsReg:
        // - RDNA 3 (gfx11): defaults to all_reg; supports A/B via XEFG_COOP_MATRIX_RDNA3_REG_MODE or
        //   OptiScaler.ini CoopRdna3RegMode (0=all_reg, 1=sacc4, 2=sacc7, 3=all_sacc).
        // - RDNA 4 (gfx12): reg_only on heavy PoolConv (0,1,2,3,5) + all Flow layers; sAcc on lighter Pool/Decoder.
        const auto layerWantsReg = [&](size_t idx, const xefg_cuda::Layer& l) -> bool {
            return VulkanPolicy::CoopMatLayerWantsReg(
                useRegDir,
                activeLayout == MatCLayout::Gfx11Reg,
                activeLayout == MatCLayout::Gfx12Reg,
                idx,
                l.family == xefg_cuda::Family::Flow,
                rdna3RegMode);
        };

        const bool isXmx = (tileM_ == 8u && tileN_ == 8u && tileK_ == 32u);
        const bool isK32 = (tileM_ == 16u && tileN_ == 16u && tileK_ == 32u);
        measured_ = rdna3RegMode == VulkanPolicy::Rdna3RegMode::Measured && activeLayout == MatCLayout::Gfx11Reg && useRegDir && !isXmx && !isK32 &&
            !options.coopMatTune; // that one compares shaders of its own
        {
            wchar_t env[4]{};
            const DWORD length = GetEnvironmentVariableW(L"XEFG_COOP_MATRIX_LEAN", env, static_cast<DWORD>(std::size(env)));
            lean_ = VulkanPolicy::WantsLeanKernels(activeLayout == MatCLayout::Gfx12Reg && useRegDir, !isXmx && !isK32, options.coopMatTune,
                std::wstring_view(env, length < std::size(env) ? length : 0u));
            measured_ = measured_ || lean_;
        }
        const std::filesystem::path xmxDir = moduleDir / L"xmx_8x8x32";
        const std::filesystem::path stride5Dir = moduleDir / L"stride5";
        const std::filesystem::path stride5RegDir = (activeLayout == MatCLayout::Gfx12Reg)
            ? (moduleDir / L"stride5_gfx12_reg")
            : ((activeLayout == MatCLayout::Gfx11Reg) ? (moduleDir / L"stride5_radv_reg") : std::filesystem::path{});
        std::error_code s5Ec;
        // Stride 4 (16B aligned) is locked for RDNA 3/4; skip probing/loading stride5* SPIR-V sets.
        const bool hasStride5Base = false;
        (void)stride5Dir; (void)s5Ec;
        const bool hasStride5Reg = hasStride5Base && !stride5RegDir.empty() && std::filesystem::is_directory(stride5RegDir, s5Ec);
        uint32_t loadedCount = 0;
        uint32_t loadedStride5Count = 0;
        std::array<uint32_t, kFlowAbVariantCount> flowAbCounts{};
        std::array<uint32_t, kFlowThVariantCount> flowThCounts{};
        static constexpr const wchar_t* kFlowThSubdirs[kFlowThVariantCount] = { L"flow_th4", L"flow_th16" };
        uint32_t upSkipCacheCount = 0;
        static constexpr VulkanPolicy::FlowLdsMode kFlowAbModes[kFlowAbVariantCount] = {
            VulkanPolicy::FlowLdsMode::SingleWin,
            VulkanPolicy::FlowLdsMode::SingleWsm,
            VulkanPolicy::FlowLdsMode::SingleBoth,
        };
        for (size_t i = 0; i < std::size(xefg_cuda::kLayers); ++i)
        {
            const auto& layer = xefg_cuda::kLayers[i];
            const std::filesystem::path primaryDir = isXmx ? xmxDir : (isK32 ? k32Dir : (layerWantsReg(i, layer) ? regDir : moduleDir));
            auto words = LoadSpirvFile(primaryDir / (std::string(layer.info.program) + ".spv"));
            if (words.empty())
                words = LoadSpirvFile(primaryDir / (std::string(layer.info.kernel) + ".spv"));
            if (words.empty() && primaryDir != moduleDir && !isXmx && !isK32)
            {
                words = LoadSpirvFile(moduleDir / (std::string(layer.info.program) + ".spv"));
                if (words.empty())
                    words = LoadSpirvFile(moduleDir / (std::string(layer.info.kernel) + ".spv"));
            }

            if (!words.empty())
            {
                spirvModules_[i] = std::move(words);
                ++loadedCount;
            }

            if (lean_)
            {
                if (const auto kind = VulkanPolicy::LeanKernelOf(layer.kernel); kind != VulkanPolicy::LeanKernel::None)
                    spirvModulesOther_[i] = LoadSpirvFile((kind == VulkanPolicy::LeanKernel::Lean ? regDir / L"lean" : regDir) / (std::string(layer.info.kernel) + ".spv"));
                others_[i].off = spirvModulesOther_[i].empty();
            }
            else if (measured_)
            {
                OtherLayer& other = others_[i];
                std::filesystem::path otherDir = moduleDir;
                if (layer.family == xefg_cuda::Family::Flow)
                {
                    const auto mode = VulkanPolicy::ResolveEffectiveFlowLdsMode(flowLdsMode, isRdna3Discrete_, layer.kernel == 14u || layer.kernel == 15u);
                    other.flowAb = static_cast<uint8_t>(mode);
                    if (other.flowAb != 0u)
                        otherDir /= VulkanPolicy::FlowLdsSubdir(mode);
                }
                else if (layer.family == xefg_cuda::Family::Decoder && (layer.kernel == 8u || layer.kernel == 10u) && VulkanPolicy::GetUpSkipCacheEnabled())
                {
                    other.upCache = true;
                    otherDir /= L"upskip_cache";
                }
                spirvModulesOther_[i] = LoadSpirvFile(otherDir / (std::string(layer.info.program) + ".spv"));
                if (spirvModulesOther_[i].empty())
                    spirvModulesOther_[i] = LoadSpirvFile(otherDir / (std::string(layer.info.kernel) + ".spv"));
                other.off = spirvModulesOther_[i].empty();
            }

            if (!isXmx && !isK32 && layer.family == xefg_cuda::Family::Flow)
            {
                for (size_t v = 0; v < kFlowAbVariantCount; ++v)
                {
                    const std::filesystem::path flowAbDir = primaryDir / VulkanPolicy::FlowLdsSubdir(kFlowAbModes[v]);
                    auto fWords = LoadSpirvFile(flowAbDir / (std::string(layer.info.program) + ".spv"));
                    if (fWords.empty())
                        fWords = LoadSpirvFile(flowAbDir / (std::string(layer.info.kernel) + ".spv"));
                    if (!fWords.empty())
                    {
                        spirvModulesFlowAb_[v][i] = std::move(fWords);
                        ++flowAbCounts[v];
                    }
                }
                for (size_t v = 0; v < kFlowThVariantCount; ++v)
                {
                    const std::filesystem::path flowThDir = primaryDir / kFlowThSubdirs[v];
                    auto thWords = LoadSpirvFile(flowThDir / (std::string(layer.info.program) + ".spv"));
                    if (thWords.empty())
                        thWords = LoadSpirvFile(flowThDir / (std::string(layer.info.kernel) + ".spv"));
                    if (!thWords.empty())
                    {
                        spirvModulesFlowTh_[v][i] = std::move(thWords);
                        ++flowThCounts[v];
                    }
                }
            }

            if (!isXmx && !isK32 && layer.family == xefg_cuda::Family::Decoder &&
                (layer.kernel == 8u || layer.kernel == 10u))
            {
                const std::filesystem::path upCacheDir = primaryDir / L"upskip_cache";
                auto uWords = LoadSpirvFile(upCacheDir / (std::string(layer.info.program) + ".spv"));
                if (uWords.empty())
                    uWords = LoadSpirvFile(upCacheDir / (std::string(layer.info.kernel) + ".spv"));
                if (!uWords.empty())
                {
                    spirvModulesUpSkipCache_[i] = std::move(uWords);
                    ++upSkipCacheCount;
                }
            }

            if (hasStride5Base)
            {
                const std::filesystem::path s5Primary = (layerWantsReg(i, layer) && hasStride5Reg) ? stride5RegDir : stride5Dir;
                auto s5Words = LoadSpirvFile(s5Primary / (std::string(layer.info.program) + ".spv"));
                if (s5Words.empty())
                    s5Words = LoadSpirvFile(s5Primary / (std::string(layer.info.kernel) + ".spv"));
                if (s5Words.empty() && s5Primary != stride5Dir)
                {
                    s5Words = LoadSpirvFile(stride5Dir / (std::string(layer.info.program) + ".spv"));
                    if (s5Words.empty())
                        s5Words = LoadSpirvFile(stride5Dir / (std::string(layer.info.kernel) + ".spv"));
                }
                if (!s5Words.empty())
                {
                    spirvModulesStride5_[i] = std::move(s5Words);
                    ++loadedStride5Count;
                }
            }
        }
        hasStride5_ = (loadedStride5Count == loadedCount && loadedCount > 0);
        uint32_t flowAbAvailableCount = 0;
        for (size_t v = 0; v < kFlowAbVariantCount; ++v)
        {
            hasFlowAb_[v] = (flowAbCounts[v] > 0);
            if (hasFlowAb_[v])
                ++flowAbAvailableCount;
        }
        hasUpSkipCache_ = (upSkipCacheCount > 0);
        for (size_t v = 0; v < kFlowThVariantCount; ++v)
            hasFlowTh_[v] = (flowThCounts[v] > 0);
        if (loadedCount == 0)
        {
            reason = "no_coopmat_modules";
            return false;
        }

        // Load persistent VkPipelineCache from %LOCALAPPDATA%\dlssg-to-xefg to eliminate multi-second
        // shader compilation hitches across sessions.
        if (createPipelineCache_ && destroyPipelineCache_ && getPipelineCacheData_)
        {
            wchar_t localAppData[MAX_PATH]{};
            const DWORD envLen = GetEnvironmentVariableW(L"LOCALAPPDATA", localAppData, MAX_PATH);
            std::vector<uint8_t> initialData;
            if (envLen > 0 && envLen < MAX_PATH)
            {
                const std::filesystem::path cacheDir = std::filesystem::path(localAppData) / L"dlssg-to-xefg";
                std::error_code ec;
                std::filesystem::create_directories(cacheDir, ec);
                char fname[96]{};
                std::snprintf(fname, sizeof(fname), "vk_coopmat_cache_v2_%04x_%04x_%ux%ux%u%s.bin",
                    devProps.properties.vendorID, devProps.properties.deviceID, tileM_, tileN_, tileK_,
                    useRadvReg ? "_radvreg" : "");
                cachePath_ = cacheDir / fname;
                const auto sz = std::filesystem::file_size(cachePath_, ec);
                if (!ec && sz > 0 && sz <= 32 * 1024 * 1024)
                {
                    std::ifstream in(cachePath_, std::ios::binary);
                    initialData.resize(static_cast<size_t>(sz));
                    if (!in.read(reinterpret_cast<char*>(initialData.data()), static_cast<std::streamsize>(sz)))
                        initialData.clear();
                }
            }
            VkPipelineCacheCreateInfo cacheInfo{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
            cacheInfo.initialDataSize = initialData.size();
            cacheInfo.pInitialData = initialData.empty() ? nullptr : initialData.data();
            if (createPipelineCache_(device_, &cacheInfo, nullptr, &pipelineCache_) != VK_SUCCESS)
                pipelineCache_ = VK_NULL_HANDLE;
        }

        installedLayers_ = loadedCount;
        active_.store(true, std::memory_order_release);
        xefg_cuda::ReportCoopMatrix(xefg_cuda::State::Active, tileM_, tileN_, tileK_, installedLayers_, "");
        const char* archTag = (gpuArch_ == GpuArch::Rdna4)          ? "rdna4_gfx12"
                            : (gpuArch_ == GpuArch::Rdna3)          ? "rdna3_gfx11"
                            : (gpuArch_ == GpuArch::IntelXe3)       ? "intel_xe3"
                            : (gpuArch_ == GpuArch::IntelXe2)       ? "intel_xe2"
                            : (gpuArch_ == GpuArch::IntelXeLpgPlus) ? "intel_xelpg_plus"
                            : (gpuArch_ == GpuArch::IntelDg2)       ? "intel_dg2"
                                                                    : "generic";
        std::string s8Shapes;
        for (uint32_t i = 0; i < propCount; ++i)
        {
            const auto& p = props[i];
            if (p.scope == VK_SCOPE_SUBGROUP_KHR &&
                p.AType == VK_COMPONENT_TYPE_SINT8_KHR &&
                p.BType == VK_COMPONENT_TYPE_SINT8_KHR &&
                p.CType == VK_COMPONENT_TYPE_SINT32_KHR &&
                p.ResultType == VK_COMPONENT_TYPE_SINT32_KHR)
            {
                if (!s8Shapes.empty())
                    s8Shapes += ",";
                s8Shapes += std::to_string(p.MSize) + "x" + std::to_string(p.NSize) + "x" + std::to_string(p.KSize);
            }
        }
        xefg_cuda::Report("coopmat_route_vk",
            "\"state\":\"active\",\"vendor\":" + std::to_string(devProps.properties.vendorID) +
            ",\"arch\":\"" + std::string(archTag) +
            "\",\"tile\":\"" + std::to_string(tileM_) + "x" + std::to_string(tileN_) + "x" + std::to_string(tileK_) +
            "\",\"s8_shapes\":\"" + s8Shapes +
            "\",\"subgroup\":" + std::to_string(subgroupSize_) +
            ",\"modules\":" + std::to_string(installedLayers_) +
            ",\"isa_stats\":" + (pipelineExecStats_ ? "true" : "false") +
            ",\"full_barriers\":" + (options_.fullBarriers ? "true" : "false") +
            (gpuArch_ == GpuArch::Rdna3
                ? std::string(",\"rdna3_reg\":\"") + VulkanPolicy::Rdna3RegModeName(rdna3RegMode) + "\""
                : std::string()) +
            (!isXmx && !isK32
                ? std::string(",\"flow_lds\":\"") +
                  ((flowLdsMode != VulkanPolicy::FlowLdsMode::Double && !hasFlowAb_[static_cast<size_t>(flowLdsMode) - 1u])
                      ? "double_fallback"
                      : VulkanPolicy::FlowLdsModeName(flowLdsMode)) +
                  "\",\"flow_lds_variants\":" + std::to_string(flowAbAvailableCount) + ",\"flow_lds_auto_rdna3_split\":" + std::string((isRdna3Discrete_ && hasFlowAb_[2]) ? "true" : "false") + ",\"upskip_cache_avail\":" + std::string(hasUpSkipCache_ ? "true" : "false")
                : std::string()));
        // Query CU count via VK_AMD_shader_core_properties2 or VK_AMD_shader_core_properties if advertised.
        uint32_t cuCount = 0u;
        const auto enumDevExts = reinterpret_cast<PFN_vkEnumerateDeviceExtensionProperties>(
            desc.getInstanceProcAddr(desc.instance, "vkEnumerateDeviceExtensionProperties"));
        if (enumDevExts)
        {
            uint32_t extCount = 0u;
            if (enumDevExts(desc.physicalDevice, nullptr, &extCount, nullptr) == VK_SUCCESS && extCount > 0u && extCount <= 2048u)
            {
                std::vector<VkExtensionProperties> devExts(extCount);
                if (enumDevExts(desc.physicalDevice, nullptr, &extCount, devExts.data()) == VK_SUCCESS)
                {
                    bool hasCore2 = false, hasCore1 = false;
                    for (const auto& e : devExts)
                    {
                        if (std::strcmp(e.extensionName, "VK_AMD_shader_core_properties2") == 0)
                            hasCore2 = true;
                        else if (std::strcmp(e.extensionName, "VK_AMD_shader_core_properties") == 0)
                            hasCore1 = true;
                    }
                    if (hasCore2)
                    {
                        struct LocalAmdShaderCoreProps2
                        {
                            VkStructureType sType;
                            void* pNext;
                            VkFlags shaderCoreFeatures;
                            uint32_t activeComputeUnitCount;
                        } core2{ static_cast<VkStructureType>(1000227000), nullptr, 0u, 0u };
                        VkPhysicalDeviceProperties2 p2{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &core2 };
                        props2(desc.physicalDevice, &p2);
                        cuCount = core2.activeComputeUnitCount;
                    }
                    else if (hasCore1)
                    {
                        struct LocalAmdShaderCoreProps1
                        {
                            VkStructureType sType;
                            void* pNext;
                            uint32_t shaderEngineCount;
                            uint32_t shaderArraysPerEngineCount;
                            uint32_t computeUnitsPerShaderArray;
                            uint32_t simdPerComputeUnit;
                            uint32_t wavefrontsPerSimd;
                            uint32_t wavefrontSize;
                            uint32_t sgprsPerSimd;
                            uint32_t minSgprAllocation;
                            uint32_t maxSgprAllocation;
                            uint32_t sgprAllocationGranularity;
                            uint32_t vgprsPerSimd;
                            uint32_t minVgprAllocation;
                            uint32_t maxVgprAllocation;
                            uint32_t vgprAllocationGranularity;
                        } core1{ static_cast<VkStructureType>(1000185000) };
                        VkPhysicalDeviceProperties2 p2{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &core1 };
                        props2(desc.physicalDevice, &p2);
                        cuCount = core1.shaderEngineCount * core1.shaderArraysPerEngineCount * core1.computeUnitsPerShaderArray;
                    }
                }
            }
        }
        const char* deviceArch = (gpuArch_ == GpuArch::Rdna4) ? "gfx12"
                               : (gpuArch_ == GpuArch::Rdna3) ? "gfx11"
                               : archTag;
        const char* variantSet = isXmx ? "xmx_8x8x32"
                               : isK32 ? "k32"
                               : (activeLayout == MatCLayout::Gfx12Reg && useRegDir) ? "gfx12_reg"
                               : (activeLayout == MatCLayout::Gfx11Reg && useRegDir) ? "radv_reg"
                               : "base";
        char devIdBuf[16]{};
        std::snprintf(devIdBuf, sizeof(devIdBuf), "0x%04x", devProps.properties.deviceID);
        char tsPeriodBuf[32]{};
        std::snprintf(tsPeriodBuf, sizeof(tsPeriodBuf), "%.3f", static_cast<double>(devProps.properties.limits.timestampPeriod));
        const char* rdna2DriverTag = (driverProps.driverID == VK_DRIVER_ID_MESA_RADV) ? "radv"
                                   : (driverProps.driverID == VK_DRIVER_ID_AMD_PROPRIETARY) ? "amdvlk"
                                                                                            : "other";
        xefg_cuda::Report("coopmat_device",
            "\"driver_name\":\"" + SanitizeJsonStr(driverProps.driverName) +
            "\",\"driver_info\":\"" + SanitizeJsonStr(driverProps.driverInfo) +
            "\",\"device_id\":\"" + std::string(devIdBuf) +
            "\",\"arch\":\"" + std::string(deviceArch) +
            "\",\"cu_count\":" + std::to_string(cuCount) +
            ",\"timestamp_period\":" + std::string(tsPeriodBuf) +
            ",\"variant_set\":\"" + std::string(variantSet) + (unrolled ? "_unrolled" : "") +
            "\",\"tune\":" + (options_.coopMatTune ? "true" : "false") +
            ",\"wg_swizzle\":" + std::to_string(options_.wgSwizzle) +
            ",\"flow_th4_avail\":" + (hasFlowTh_[0] ? "true" : "false") +
            ",\"flow_th16_avail\":" + (hasFlowTh_[1] ? "true" : "false") +
            (rdna2OptInActive_
                ? std::string(",\"rdna2_optin\":true,\"driver\":\"") + rdna2DriverTag + "\""
                : std::string()));
        if (!pipelineExecStats_)
            xefg_cuda::Report("coopmat_isa", "\"status\":\"unsupported\"");
        (void)owner;
        reason.clear();
        return true;
    }
    catch (...)
    {
        reason = "exception";
        return false;
    }
}

uint32_t CoopMatrixRoute::SelectWorkgroupSize(size_t layerIdx) const noexcept
{
    if (layerIdx >= std::size(xefg_cuda::kLayers))
        return 128u;
    const auto& layer = xefg_cuda::kLayers[layerIdx];
    // RDNA 3 (gfx11) & RDNA 4 (gfx12): 8 Wave32s (256 threads) halve per-wave accumulators on 16-row non-Flow tiles.
    // AMD proprietary LLPC < 26.10 on RDNA 3 keeps kernels 6/7/8 at 128 threads; Flow and tileH < 16 always use 128.
    return VulkanPolicy::SelectCoopMatWorkgroupSize(
        layer.family == xefg_cuda::Family::Flow, layer.tileH, subgroupSize_,
        gpuArch_ == GpuArch::Rdna3, gpuArch_ == GpuArch::Rdna4, rdna3LegacyLlpc_, layer.kernel);
}

void CoopMatrixRoute::LogPipelineStats(size_t layerIdx, uint32_t localSizeX, VkPipeline pipeline, uint32_t strideVal, const char* flowModeTag, uint32_t tileHVal, uint32_t swizzleVal) const noexcept
{
    if (!pipelineExecStats_ || !device_ || !pipeline || layerIdx >= std::size(xefg_cuda::kLayers))
        return;
    try
    {
        VkPipelineInfoKHR pipeInfo{VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR, nullptr, pipeline};
        uint32_t execCount = 0;
        if (getPipelineExecProps_(device_, &pipeInfo, &execCount, nullptr) != VK_SUCCESS || !execCount)
            return;
        if (execCount > 8u)
            execCount = 8u;
        std::vector<VkPipelineExecutablePropertiesKHR> execs(
            execCount, VkPipelineExecutablePropertiesKHR{VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR});
        if (getPipelineExecProps_(device_, &pipeInfo, &execCount, execs.data()) != VK_SUCCESS || !execCount)
            return;

        VkPipelineExecutableInfoKHR execInfo{VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR, nullptr, pipeline, 0u};
        uint32_t statCount = 0;
        if (getPipelineExecStats_(device_, &execInfo, &statCount, nullptr) != VK_SUCCESS || !statCount)
            return;
        if (statCount > 64u)
            statCount = 64u;
        std::vector<VkPipelineExecutableStatisticKHR> stats(
            statCount, VkPipelineExecutableStatisticKHR{VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR});
        if (getPipelineExecStats_(device_, &execInfo, &statCount, stats.data()) != VK_SUCCESS || !statCount)
            return;

        auto sanitize = [](const char* s) -> std::string {
            std::string out;
            for (; s && *s; ++s)
            {
                if (*s == '"' || *s == '\\')
                    out.push_back('_');
                else if (*s >= 32 && *s < 127)
                    out.push_back(*s);
            }
            return out;
        };
        std::string fields;
        for (uint32_t i = 0; i < statCount; ++i)
        {
            const auto& st = stats[i];
            if (!fields.empty())
                fields += ", ";
            fields += sanitize(st.name) + ":";
            switch (st.format)
            {
            case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR:
                fields += st.value.b32 ? "1" : "0";
                break;
            case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR:
                fields += std::to_string(st.value.i64);
                break;
            case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR:
                fields += std::to_string(st.value.u64);
                break;
            case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_FLOAT64_KHR:
            {
                char buf[32]{};
                std::snprintf(buf, sizeof(buf), "%.2f", st.value.f64);
                fields += buf;
                break;
            }
            default:
                fields += "?";
                break;
            }
        }
        const auto& layer = xefg_cuda::kLayers[layerIdx];
        const uint32_t effTileH = tileHVal ? tileHVal : layer.tileH;
        xefg_cuda::Report("coopmat_isa",
            "\"program\":\"" + std::string(layer.info.program) +
            "\",\"kernel\":\"" + std::string(layer.info.kernel) +
            "\",\"stride\":" + std::to_string(strideVal) +
            ",\"local_x\":" + std::to_string(localSizeX) +
            ",\"tile_h\":" + std::to_string(effTileH) +
            ",\"wg_swizzle\":" + std::to_string(swizzleVal) +
            ",\"wave\":" + std::to_string(execs[0].subgroupSize) +
            (flowModeTag && *flowModeTag ? std::string(",\"flow_lds\":\"") + flowModeTag + "\"" : std::string()) +
            ",\"stats\":\"" + fields + "\"");
    }
    catch (...)
    {
    }
}

bool CoopMatrixRoute::EnsureLayerPipeline(Device& device, uint8_t layerIdx, PipelineState& basePso, bool useStride5, uint8_t flowAbMode, bool useUpSkipCache, uint8_t flowThIdx, bool other) noexcept
{
    if (!layerIdx || layerIdx > spirvModules_.size())
        return false;

    const size_t idx = layerIdx - 1;
    const bool s5 = useStride5 && hasStride5_;
    const bool useFlowAb = !s5 && flowAbMode >= 1u && flowAbMode <= kFlowAbVariantCount && hasFlowAb_[flowAbMode - 1u];
    const bool useFlowTh = !s5 && !useFlowAb && flowThIdx >= 1u && flowThIdx <= kFlowThVariantCount && hasFlowTh_[flowThIdx - 1u] && !spirvModulesFlowTh_[flowThIdx - 1u][idx].empty();
    const bool useUpCache = !s5 && !useFlowAb && !useFlowTh && useUpSkipCache && hasUpSkipCache_ && !spirvModulesUpSkipCache_[idx].empty();
    const size_t fv = useFlowAb ? static_cast<size_t>(flowAbMode - 1u) : 0u;
    const size_t tv = useFlowTh ? static_cast<size_t>(flowThIdx - 1u) : 0u;
    auto& mods = other ? spirvModulesOther_ : s5 ? spirvModulesStride5_ : (useFlowAb ? spirvModulesFlowAb_[fv] : (useFlowTh ? spirvModulesFlowTh_[tv] : (useUpCache ? spirvModulesUpSkipCache_ : spirvModules_)));
    auto& pipes = other ? pipelinesOther_ : s5 ? pipelinesStride5_ : (useFlowAb ? pipelinesFlowAb_[fv] : (useFlowTh ? pipelinesFlowTh_[tv] : (useUpCache ? pipelinesUpSkipCache_ : pipelines_)));
    auto& readyArr = other ? pipelineReadyOther_ : s5 ? pipelineReadyStride5_ : (useFlowAb ? pipelineReadyFlowAb_[fv] : (useFlowTh ? pipelineReadyFlowTh_[tv] : (useUpCache ? pipelineReadyUpSkipCache_ : pipelineReady_)));
    auto& failedArr = other ? pipelineFailedOther_ : s5 ? pipelineFailedStride5_ : (useFlowAb ? pipelineFailedFlowAb_[fv] : (useFlowTh ? pipelineFailedFlowTh_[tv] : (useUpCache ? pipelineFailedUpSkipCache_ : pipelineFailed_)));
    if (readyArr[idx].load(std::memory_order_acquire))
        return true;
    if (failedArr[idx].load(std::memory_order_relaxed))
        return false;

    std::lock_guard lock(pipelineMutex_);
    if (pipes[idx])
        return true;

    if (mods[idx].empty() || !basePso.layout())
    {
        failedArr[idx].store(true, std::memory_order_relaxed);
        return false;
    }

    VkShaderModuleCreateInfo moduleInfo{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    moduleInfo.codeSize = mods[idx].size() * sizeof(uint32_t);
    moduleInfo.pCode = mods[idx].data();

    VkShaderModule shaderModule = VK_NULL_HANDLE;
    if (createShaderModule_(device_, &moduleInfo, nullptr, &shaderModule) != VK_SUCCESS || !shaderModule)
    {
        failedArr[idx].store(true, std::memory_order_relaxed);
        return false;
    }

    // Specialization constants 0..5 pass cooperative-matrix tile (M, N, K), subgroup size, workgroup size, and WG_SWIZZLE.
    const uint32_t localSizeX = SelectWorkgroupSize(idx);
    const uint32_t swizzleVal = options_.coopMatTune ? options_.wgSwizzle : 8u;
    const uint32_t specData[6] = {tileM_, tileN_, tileK_, subgroupSize_, localSizeX, swizzleVal};
    const VkSpecializationMapEntry specEntries[6] = {
        {0, 0 * sizeof(uint32_t), sizeof(uint32_t)},
        {1, 1 * sizeof(uint32_t), sizeof(uint32_t)},
        {2, 2 * sizeof(uint32_t), sizeof(uint32_t)},
        {3, 3 * sizeof(uint32_t), sizeof(uint32_t)},
        {4, 4 * sizeof(uint32_t), sizeof(uint32_t)},
        {5, 5 * sizeof(uint32_t), sizeof(uint32_t)},
    };
    VkSpecializationInfo specInfo{};
    specInfo.mapEntryCount = 6;
    specInfo.pMapEntries = specEntries;
    specInfo.dataSize = sizeof(specData);
    specInfo.pData = specData;

    // Enforce Wave32 (16x16x16 AMD WMMA) or SIMD16 (8x8x32 Intel Arc/Battlemage XMX) so the 128-thread
    // workgroup always maps cleanly to uniform subgroups for coopMatLoad / coopMatMulAdd.
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo reqSubgroup{
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
        nullptr,
        subgroupSize_
    };
    VkComputePipelineCreateInfo pipelineInfo{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    if (pipelineExecStats_)
        pipelineInfo.flags = VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR;
    const bool useFullSubgroups = requireFullSubgroups_ && (requireSubgroupSize_ || subgroupSize_ == 16u || subgroupSize_ == 32u);
    pipelineInfo.stage = {
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        requireSubgroupSize_ ? &reqSubgroup : nullptr,
        useFullSubgroups ? VkPipelineShaderStageCreateFlags(VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT) : 0u,
        VK_SHADER_STAGE_COMPUTE_BIT,
        shaderModule,
        "main",
        &specInfo
    };
    pipelineInfo.layout = basePso.layout();

    VkPipeline created = VK_NULL_HANDLE;
    const VkResult res = createComputePipelines_(device_, pipelineCache_, 1, &pipelineInfo, nullptr, &created);
    destroyShaderModule_(device_, shaderModule, nullptr);

    if (res != VK_SUCCESS || !created)
    {
        failedArr[idx].store(true, std::memory_order_relaxed);
        return false;
    }

    (void)device;
    const uint32_t strideVal = (tileK_ == 32u) ? 12u : (s5 ? 5u : 4u);
    const char* flowModeTag = other ? (lean_ ? "lean" : "sacc") : useFlowAb
        ? VulkanPolicy::FlowLdsModeName(static_cast<VulkanPolicy::FlowLdsMode>(flowAbMode))
        : (useFlowTh ? (flowThIdx == 1u ? "flow_th4" : "flow_th16")
                     : (useUpCache ? "upskip_cache" : nullptr));
    const uint32_t tileHVal = useFlowTh ? (flowThIdx == 1u ? 4u : 16u) : xefg_cuda::kLayers[idx].tileH;
    LogPipelineStats(idx, localSizeX, created, strideVal, flowModeTag, tileHVal, swizzleVal);
    pipes[idx] = created;
    readyArr[idx].store(true, std::memory_order_release);
    cacheDirty_.store(true, std::memory_order_relaxed);
    return true;
}

bool CoopMatrixRoute::EnsureParityBasePipeline(Device& device, uint8_t layerIdx, PipelineState& basePso) noexcept
{
    if (!layerIdx || layerIdx > spirvModules_.size())
        return false;
    const size_t idx = layerIdx - 1;
    if (pipelineReadyParityBase_[idx].load(std::memory_order_acquire))
        return true;
    if (pipelineFailedParityBase_[idx].load(std::memory_order_relaxed))
        return false;

    std::lock_guard lock(pipelineMutex_);
    if (pipelinesParityBase_[idx])
        return true;
    if (spirvModules_[idx].empty() || !basePso.layout())
    {
        pipelineFailedParityBase_[idx].store(true, std::memory_order_relaxed);
        return false;
    }

    VkShaderModuleCreateInfo moduleInfo{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    moduleInfo.codeSize = spirvModules_[idx].size() * sizeof(uint32_t);
    moduleInfo.pCode = spirvModules_[idx].data();
    VkShaderModule shaderModule = VK_NULL_HANDLE;
    if (createShaderModule_(device_, &moduleInfo, nullptr, &shaderModule) != VK_SUCCESS || !shaderModule)
    {
        pipelineFailedParityBase_[idx].store(true, std::memory_order_relaxed);
        return false;
    }

    const uint32_t localSizeX = SelectWorkgroupSize(idx);
    const uint32_t specData[6] = {tileM_, tileN_, tileK_, subgroupSize_, localSizeX, 8u};
    const VkSpecializationMapEntry specEntries[6] = {
        {0, 0 * sizeof(uint32_t), sizeof(uint32_t)},
        {1, 1 * sizeof(uint32_t), sizeof(uint32_t)},
        {2, 2 * sizeof(uint32_t), sizeof(uint32_t)},
        {3, 3 * sizeof(uint32_t), sizeof(uint32_t)},
        {4, 4 * sizeof(uint32_t), sizeof(uint32_t)},
        {5, 5 * sizeof(uint32_t), sizeof(uint32_t)},
    };
    VkSpecializationInfo specInfo{6, specEntries, sizeof(specData), specData};
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo reqSubgroup{
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, nullptr, subgroupSize_};
    VkComputePipelineCreateInfo pipelineInfo{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    const bool useFullSubgroups = requireFullSubgroups_ && (requireSubgroupSize_ || subgroupSize_ == 16u || subgroupSize_ == 32u);
    pipelineInfo.stage = {
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        requireSubgroupSize_ ? &reqSubgroup : nullptr,
        useFullSubgroups ? VkPipelineShaderStageCreateFlags(VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT) : 0u,
        VK_SHADER_STAGE_COMPUTE_BIT,
        shaderModule,
        "main",
        &specInfo
    };
    pipelineInfo.layout = basePso.layout();

    VkPipeline created = VK_NULL_HANDLE;
    const VkResult res = createComputePipelines_(device_, pipelineCache_, 1, &pipelineInfo, nullptr, &created);
    destroyShaderModule_(device_, shaderModule, nullptr);
    (void)device;
    if (res != VK_SUCCESS || !created)
    {
        pipelineFailedParityBase_[idx].store(true, std::memory_order_relaxed);
        return false;
    }
    pipelinesParityBase_[idx] = created;
    pipelineReadyParityBase_[idx].store(true, std::memory_order_release);
    return true;
}

void CoopMatrixRoute::ReleaseParityBuffer(size_t layerIdx) noexcept
{
    if (layerIdx >= parity_.size())
        return;
    auto& st = parity_[layerIdx];
    if (st.mapped && st.stagingMem && unmapMemory_ && device_)
    {
        unmapMemory_(device_, st.stagingMem);
        st.mapped = nullptr;
    }
    if (st.stagingBuf && destroyBuffer_ && device_)
    {
        destroyBuffer_(device_, st.stagingBuf, nullptr);
        st.stagingBuf = VK_NULL_HANDLE;
    }
    if (st.stagingMem && freeMemory_ && device_)
    {
        freeMemory_(device_, st.stagingMem, nullptr);
        st.stagingMem = VK_NULL_HANDLE;
    }
    st.halfBytes = 0;
}

bool CoopMatrixRoute::EnsureParityBuffer(size_t layerIdx, VkFormat fmt, uint32_t w, uint32_t h, uint32_t slices) noexcept
{
    if (layerIdx >= parity_.size() || !device_ || !physicalDevice_ || !getPhysMemProps_ ||
        !createBuffer_ || !destroyBuffer_ || !getBufMemReq_ || !allocateMemory_ || !freeMemory_ ||
        !bindBufMem_ || !mapMemory_ || !unmapMemory_ || !copyImageToBuffer_)
        return false;

    const uint32_t bpp = FormatBytesPerPixel(fmt);
    if (!bpp || !w || !h || !slices)
        return false;

    const VkDeviceSize halfBytes = static_cast<VkDeviceSize>(w) * h * slices * bpp;
    constexpr VkDeviceSize kMaxHalfBytes = 64ULL * 1024ULL * 1024ULL;
    if (!halfBytes || halfBytes > kMaxHalfBytes)
        return false;

    auto& st = parity_[layerIdx];
    if (st.stagingBuf && st.mapped && st.halfBytes == halfBytes)
        return true;

    ReleaseParityBuffer(layerIdx);

    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = halfBytes * 2u;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (createBuffer_(device_, &bci, nullptr, &st.stagingBuf) != VK_SUCCESS || !st.stagingBuf)
    {
        ReleaseParityBuffer(layerIdx);
        return false;
    }

    VkMemoryRequirements memReq{};
    getBufMemReq_(device_, st.stagingBuf, &memReq);
    VkPhysicalDeviceMemoryProperties memProps{};
    getPhysMemProps_(physicalDevice_, &memProps);
    const VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    uint32_t memType = UINT32_MAX;
    for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i)
    {
        if ((memReq.memoryTypeBits & (1u << i)) && (memProps.memoryTypes[i].propertyFlags & want) == want)
        {
            memType = i;
            break;
        }
    }
    if (memType == UINT32_MAX)
    {
        ReleaseParityBuffer(layerIdx);
        return false;
    }

    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = memReq.size;
    mai.memoryTypeIndex = memType;
    if (allocateMemory_(device_, &mai, nullptr, &st.stagingMem) != VK_SUCCESS || !st.stagingMem ||
        bindBufMem_(device_, st.stagingBuf, st.stagingMem, 0) != VK_SUCCESS ||
        mapMemory_(device_, st.stagingMem, 0, halfBytes * 2u, 0, &st.mapped) != VK_SUCCESS || !st.mapped)
    {
        ReleaseParityBuffer(layerIdx);
        return false;
    }

    st.halfBytes = halfBytes;
    return true;
}

void CoopMatrixRoute::PollParityResults(uint32_t completedSlot) noexcept
{
    if (!options_.coopMatTune && !rdna2OptInActive_ && !measured_)
        return;
    std::lock_guard lock(parityMutex_);
    for (size_t idx = 0; idx < parity_.size(); ++idx)
    {
        auto& st = parity_[idx];
        if (!st.pending || st.slot != completedSlot)
            continue;
        st.pending = false;
        if (!st.mapped || !st.halfBytes)
            continue;

        const auto* basePtr = static_cast<const uint8_t*>(st.mapped);
        const auto* tunedPtr = basePtr + st.halfBytes;
        const auto& layer = xefg_cuda::kLayers[idx];
        if (std::memcmp(basePtr, tunedPtr, static_cast<size_t>(st.halfBytes)) == 0)
        {
            ++st.passed;
            if (st.passed >= kParityCheckFrames)
            {
                st.done = true;
                ReleaseParityBuffer(idx);
                if (measured_)
                {
                    others_[idx].proven = true;
                    comparing_ = 0u;
                }
                xefg_cuda::Report("coopmat_parity",
                    "\"status\":\"ok\",\"program\":\"" + std::string(layer.info.program) +
                    "\",\"kernel\":\"" + std::string(layer.info.kernel) +
                    "\",\"frames\":" + std::to_string(st.passed) +
                    ",\"tile_h\":" + std::to_string(st.testedTileH) +
                    ",\"wg_swizzle\":" + std::to_string(st.testedSwizzle));
            }
        }
        else
        {
            size_t firstDiff = 0;
            while (firstDiff < static_cast<size_t>(st.halfBytes) && basePtr[firstDiff] == tunedPtr[firstDiff])
                ++firstDiff;
            const uint32_t expectedByte = firstDiff < static_cast<size_t>(st.halfBytes) ? basePtr[firstDiff] : 0u;
            const uint32_t actualByte = firstDiff < static_cast<size_t>(st.halfBytes) ? tunedPtr[firstDiff] : 0u;
            st.done = true;
            ReleaseParityBuffer(idx);
            if (rdna2OptInActive_)
            {
                active_.store(false, std::memory_order_release);
                xefg_cuda::ReportCoopMatrix(xefg_cuda::State::Disabled, tileM_, tileN_, tileK_, installedLayers_,
                    "rdna2_parity_mismatch");
                xefg_cuda::Report("coopmat_parity",
                    "\"status\":\"mismatch\",\"program\":\"" + std::string(layer.info.program) +
                    "\",\"kernel\":\"" + std::string(layer.info.kernel) +
                    "\",\"offset\":" + std::to_string(firstDiff) +
                    ",\"expected\":" + std::to_string(expectedByte) +
                    ",\"actual\":" + std::to_string(actualByte) +
                    ",\"action\":\"rdna2_coopmat_disabled\"");
                if (!rdna2MismatchLogged_.exchange(true, std::memory_order_acq_rel))
                {
                    xefg_cuda::Report("coopmat_route",
                        "\"state\":\"disabled\",\"reason\":\"rdna2_parity_mismatch\"");
                }
            }
            else if (measured_)
            {
                others_[idx].off = true;
                comparing_ = 0u;
                xefg_cuda::Report("coopmat_parity",
                    "\"status\":\"mismatch\",\"program\":\"" + std::string(layer.info.program) +
                    "\",\"kernel\":\"" + std::string(layer.info.kernel) +
                    "\",\"offset\":" + std::to_string(firstDiff) +
                    ",\"action\":\"" + (lean_ ? "usual_stays" : "registers_stay") + "\"");
            }
            else
            {
                tuneDisabled_[idx].store(true, std::memory_order_relaxed);
                xefg_cuda::Report("coopmat_parity",
                    "\"status\":\"mismatch\",\"program\":\"" + std::string(layer.info.program) +
                    "\",\"kernel\":\"" + std::string(layer.info.kernel) +
                    "\",\"offset\":" + std::to_string(firstDiff) +
                    ",\"expected\":" + std::to_string(expectedByte) +
                    ",\"actual\":" + std::to_string(actualByte) +
                    ",\"tile_h\":" + std::to_string(st.testedTileH) +
                    ",\"wg_swizzle\":" + std::to_string(st.testedSwizzle) +
                    ",\"action\":\"tune_disabled\"");
            }
        }
    }
}

bool CoopMatrixRoute::WantsTimes() const noexcept
{
    return measured_ && std::any_of(others_.begin(), others_.end(), [](const OtherLayer& other) {
        return other.proven && !other.off && other.trial.Is() == xefg_dp4a_perf::KernelTrial::State::Running;
    });
}

void CoopMatrixRoute::SetLayerTimestamps(CoopMatrixLayerTimestamps* timestamps) noexcept
{
    layerTimestamps_ = timestamps;
    if (!measured_)
        return;
    using State = xefg_dp4a_perf::KernelTrial::State;
    for (size_t i = 0; i < others_.size(); ++i)
    {
        OtherLayer& other = others_[i];
        other.runs = false;
        if (!other.proven || other.off)
            continue;
        if (timestamps)
        {
            other.trial.For(timestamps->size);
            const auto turn = other.trial.Next();
            timestamps->turn[i] = turn.tag;
            other.runs = turn.fast && other.trial.Is() != State::NoTimes;
        }
        else
            other.runs = other.trial.Is() == State::Fast;
    }
}

void CoopMatrixRoute::TookTimes(const CoopMatrixLayerTimestamps& timestamps, const double (&seconds)[17]) noexcept
{
    using State = xefg_dp4a_perf::KernelTrial::State;
    uint32_t settled = 0u, faster = 0u;
    for (size_t i = 0; i < others_.size(); ++i)
    {
        OtherLayer& other = others_[i];
        if (timestamps.turn[i] != 0u)
            other.trial.Took(timestamps.turn[i], timestamps.dropped == 0u ? seconds[i] : 0.0);
        const State state = other.trial.Is();
        const bool running = !other.off && (!other.proven || state == State::Running);
        settled += !running;
        faster += !running && !other.off && state == State::Fast;
        if (running || other.off)
        {
            other.said = false; // another size of the picture, and it begins anew
            continue;
        }
        if (std::exchange(other.said, true))
            continue;
        try
        {
            char numbers[112]{};
            std::snprintf(numbers, sizeof(numbers), ",\"less_time_percent\":%.1f,\"give_or_take\":%.1f,\"compared\":%u",
                100.0 * other.trial.Gain(), 100.0 * other.trial.Spread(), other.trial.Compared());
            const auto& info = xefg_cuda::kLayers[i].info;
            xefg_cuda::Report(lean_ ? "coopmat_lean_timed" : "coopmat_rdna3_timed", std::string("\"program\":\"") + info.program + "\",\"kernel\":\"" + info.kernel +
                (lean_ ? "\",\"group_memory\":\"" : "\",\"sums_in\":\"") +
                (lean_ ? (state == State::Fast ? "under_16_kb" : "usual") : state == State::Fast ? "shared_memory" : "registers") + "\"" +
                (state == State::NoTimes ? ",\"reason\":\"no_times\"" : numbers));
        }
        catch (...)
        {
        }
    }
    VulkanPolicy::gRdna3Measured.store(settled | faster << 8u, std::memory_order_relaxed);
}

void CoopMatrixRoute::PrecompileLayer(Device& device, uint8_t layerIdx, PipelineState& basePso) noexcept
{
    if (!active() || !layerIdx || !xefg_cuda::CoopMatrixLayerEnabled(layerIdx))
        return;
    const bool useStride5 = hasStride5_ && (VulkanPolicy::GetWmmaLdsStrideMode() == 1);
    uint8_t flowAbMode = 0u;
    bool useUpSkipCache = false;
    if (!useStride5 && layerIdx <= std::size(xefg_cuda::kLayers))
    {
        const auto& l = xefg_cuda::kLayers[layerIdx - 1];
        if (l.family == xefg_cuda::Family::Flow)
        {
            const auto reqMode = VulkanPolicy::GetFlowLdsMode();
            const bool isShortIn4 = (l.kernel == 14u || l.kernel == 15u);
            const auto effMode = VulkanPolicy::ResolveEffectiveFlowLdsMode(reqMode, isRdna3Discrete_, isShortIn4);
            const uint8_t eff = static_cast<uint8_t>(effMode);
            if (eff >= 1u && eff <= kFlowAbVariantCount && hasFlowAb_[eff - 1u])
                flowAbMode = eff;
        }
        else if (l.family == xefg_cuda::Family::Decoder && (l.kernel == 8u || l.kernel == 10u) &&
                 hasUpSkipCache_ && VulkanPolicy::GetUpSkipCacheEnabled())
        {
            useUpSkipCache = true;
        }
    }
    (void)EnsureLayerPipeline(device, layerIdx, basePso, useStride5, flowAbMode, useUpSkipCache);
    if (measured_ && layerIdx <= others_.size() && !others_[layerIdx - 1u].off)
        (void)EnsureLayerPipeline(device, layerIdx, basePso, false, 0u, false, 0u, true);
}

void CoopMatrixRoute::SavePipelineCache() noexcept
{
    if (!device_ || !pipelineCache_ || !getPipelineCacheData_ || cachePath_.empty())
        return;
    if (!cacheDirty_.exchange(false, std::memory_order_acq_rel))
        return;
    try
    {
        size_t bytes = 0;
        if (getPipelineCacheData_(device_, pipelineCache_, &bytes, nullptr) != VK_SUCCESS || !bytes || bytes > 32 * 1024 * 1024)
            return;
        std::vector<uint8_t> blob(bytes);
        if (getPipelineCacheData_(device_, pipelineCache_, &bytes, blob.data()) != VK_SUCCESS || !bytes)
            return;
        std::filesystem::path tmpPath = cachePath_;
        tmpPath += L".tmp";
        {
            std::ofstream out(tmpPath, std::ios::binary | std::ios::trunc);
            if (!out.write(reinterpret_cast<const char*>(blob.data()), static_cast<std::streamsize>(bytes)))
                return;
        }
        std::error_code ec;
        std::filesystem::rename(tmpPath, cachePath_, ec);
        if (ec)
            std::filesystem::remove(tmpPath, ec);
    }
    catch (...)
    {
    }
}

bool CoopMatrixRoute::TryLaunch(Device& device, VkCommandBuffer buffer, uint8_t id, PipelineState& basePso,
                                const std::array<const Descriptor*, 64>& tables,
                                const std::array<std::array<uint32_t, 64>, 16>& constants,
                                const std::array<uint32_t, 16>& constantMasks,
                                UINT x, UINT y, UINT z) noexcept
{
    if (!active() || !xefg_cuda::CoopMatrixLayerEnabled(id))
        return false;

    const auto& layer = xefg_cuda::kLayers[id - 1];
    auto fallback = [&](const char* reason) {
        batchFallbacks_.fetch_add(1u, std::memory_order_relaxed);
        ++fallbacks_;
        xefg_cuda::CountCoopMatrix(0, 1);
        try
        {
            std::lock_guard lock(reasonsMutex_);
            if (reasons_.insert(reason).second)
            {
                xefg_cuda::Report("coopmat_vk_fallback",
                    std::string("\"reason\":\"") + reason + "\",\"program\":\"" + layer.info.program + "\"");
            }
        }
        catch (...)
        {
        }
        return false;
    };

    try
    {
        if (!xefg_cuda::DispatchShapeOk(layer, x, y, z))
            return fallback("dispatch_shape");

        const Descriptor* t0 = tables[0];
        const Descriptor* t1 = tables[1];
        if (!t0 || !t1 || (constantMasks[2] & layer.constants) != layer.constants)
            return fallback("bindings_incomplete");

        const bool wantStride5 = (VulkanPolicy::GetWmmaLdsStrideMode() == 1);
        if (wantStride5 && !hasStride5_ && !stride5MissingWarned_.exchange(true, std::memory_order_relaxed))
        {
            xefg_cuda::Report("coopmat_stride5_unavailable",
                "\"reason\":\"missing_stride5_spirv\",\"fallback_stride\":4");
        }
        bool useStride5 = hasStride5_ && wantStride5;
        uint8_t flowAbMode = 0u;
        bool useUpSkipCache = false;
        if (!useStride5 && layer.family == xefg_cuda::Family::Flow)
        {
            const auto reqMode = VulkanPolicy::GetFlowLdsMode();
            const uint8_t req = static_cast<uint8_t>(reqMode);
            const bool isShortIn4 = (layer.kernel == 14u || layer.kernel == 15u);
            const auto effMode = VulkanPolicy::ResolveEffectiveFlowLdsMode(reqMode, isRdna3Discrete_, isShortIn4);
            const uint8_t eff = static_cast<uint8_t>(effMode);
            if (eff >= 1u && eff <= kFlowAbVariantCount && hasFlowAb_[eff - 1u])
                flowAbMode = eff;
            if (lastReportedFlowMode_.exchange(req, std::memory_order_relaxed) != req)
            {
                const char* activeLabel = (req == 0u && isRdna3Discrete_ && hasFlowAb_[2])
                    ? "auto_rdna3_split"
                    : VulkanPolicy::FlowLdsModeName(static_cast<VulkanPolicy::FlowLdsMode>(
                        (req >= 1u && req <= kFlowAbVariantCount && hasFlowAb_[req - 1u]) ? req : 0u));
                xefg_cuda::Report("coopmat_flow_lds_active",
                    std::string("\"flow_lds\":\"") + activeLabel +
                    "\",\"requested\":\"" +
                    VulkanPolicy::FlowLdsModeName(reqMode) + "\"");
            }
        }
        else if (!useStride5 && layer.family == xefg_cuda::Family::Decoder &&
                 (layer.kernel == 8u || layer.kernel == 10u))
        {
            const bool reqUpCache = VulkanPolicy::GetUpSkipCacheEnabled();
            useUpSkipCache = reqUpCache && hasUpSkipCache_ && !spirvModulesUpSkipCache_[id - 1].empty();
            const uint8_t repState = useUpSkipCache ? 1u : 0u;
            if (lastReportedUpSkipCache_.exchange(repState, std::memory_order_relaxed) != repState)
            {
                xefg_cuda::Report("coopmat_upskip_cache_active",
                    std::string("\"upskip_cache\":") + (useUpSkipCache ? "true" : "false") +
                    ",\"requested\":" + (reqUpCache ? "true" : "false"));
            }
        }
        const auto& ranges = basePso.ranges();
        // Avoid zero-initializing 6 KB of stack memory on every WMMA Dispatch; only [0..count) are written and passed.
        std::array<VkWriteDescriptorSet, 64> writes;
        std::array<VkDescriptorImageInfo, 64> images;
        std::array<VkDescriptorBufferInfo, 64> buffers;
        if (ranges.size() > writes.size())
            return fallback("bindings_overflow");

        uint16_t outW = 0, outH = 0, outSlices = 0;
        Resource* uavResource = nullptr;
        for (size_t i = 0; i < ranges.size(); ++i)
        {
            const BoundRange& r = ranges[i];
            const Descriptor* table = tables[r.parameter];
            if (!table)
                return fallback("bindings_incomplete");

            const Descriptor& d = table[r.offset];
            VkWriteDescriptorSet& w = writes[i];
            w = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, r.binding, 0, 1, r.type};
            switch (r.type)
            {
            case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
                if (d.kind != DescriptorKind::SrvImage) return fallback("view_type");
                images[i] = d.image;
                w.pImageInfo = &images[i];
                break;
            case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
                if (d.kind != DescriptorKind::UavImage) return fallback("view_type");
                images[i] = d.image;
                w.pImageInfo = &images[i];
                if (outW == 0 && d.resource)
                {
                    uavResource = d.resource;
                    const auto& rd = d.resource->desc();
                    outW = static_cast<uint16_t>(rd.Width > 0xFFFFu ? 0xFFFFu : rd.Width);
                    outH = static_cast<uint16_t>(rd.Height > 0xFFFFu ? 0xFFFFu : rd.Height);
                    outSlices = static_cast<uint16_t>(rd.DepthOrArraySize);
                }
                break;
            case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
                if (d.kind != DescriptorKind::SrvBuffer && d.kind != DescriptorKind::UavBuffer) return fallback("view_type");
                buffers[i] = d.buffer;
                w.pBufferInfo = &buffers[i];
                break;
            case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
                if (d.kind != DescriptorKind::Cbv) return fallback("view_type");
                buffers[i] = d.buffer;
                w.pBufferInfo = &buffers[i];
                break;
            case VK_DESCRIPTOR_TYPE_SAMPLER:
                if (d.kind != DescriptorKind::Sampler) return fallback("view_type");
                images[i] = d.image;
                w.pImageInfo = &images[i];
                break;
            default:
                return fallback("view_type");
            }
        }

        size_t count = ranges.size();
        const auto& samplers = basePso.staticSamplers();
        if (count + samplers.size() > writes.size())
            return fallback("bindings_overflow");

        for (size_t s = 0; s < samplers.size(); ++s, ++count)
        {
            images[count] = {samplers[s], VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
            writes[count] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE,
                             basePso.staticBindings()[s], 0, 1, VK_DESCRIPTOR_TYPE_SAMPLER, &images[count]};
        }

        if (!seen_[id - 1].exchange(true))
        {
            xefg_cuda::Report("coopmat_layer_vk",
                std::string("\"program\":\"") + layer.info.program + "\",\"kernel\":\"" + layer.info.kernel + "\"");
        }

        const bool tuneAllowed = options_.coopMatTune && !tuneDisabled_[id - 1].load(std::memory_order_relaxed);
        uint8_t flowThIdx = 0u;
        uint32_t effectiveTileH = layer.tileH;
        if (tuneAllowed && !useStride5 && flowAbMode == 0u && layer.family == xefg_cuda::Family::Flow)
        {
            const uint32_t selTh = VulkanPolicy::SelectFlowTileHForWidth(outW, true);
            if (selTh == 4u && hasFlowTh_[0] && !spirvModulesFlowTh_[0][id - 1].empty())
            {
                flowThIdx = 1u;
                effectiveTileH = 4u;
            }
            else if (selTh == 16u && hasFlowTh_[1] && !spirvModulesFlowTh_[1][id - 1].empty())
            {
                flowThIdx = 2u;
                effectiveTileH = 16u;
            }
        }

        const bool useParityFallbackBase = options_.coopMatTune && !tuneAllowed && !useStride5 && flowAbMode == 0u && !useUpSkipCache;
        VkPipeline activePipeline = VK_NULL_HANDLE;
        if (useParityFallbackBase && EnsureParityBasePipeline(device, id, basePso))
        {
            activePipeline = pipelinesParityBase_[id - 1];
            effectiveTileH = layer.tileH;
            flowThIdx = 0u;
        }
        else
        {
            if (!EnsureLayerPipeline(device, id, basePso, useStride5, flowAbMode, useUpSkipCache, flowThIdx))
            {
                if ((useStride5 || flowAbMode != 0u || useUpSkipCache || flowThIdx != 0u) &&
                    EnsureLayerPipeline(device, id, basePso, false, 0u, false, 0u))
                {
                    useStride5 = false;
                    flowAbMode = 0u;
                    useUpSkipCache = false;
                    flowThIdx = 0u;
                    effectiveTileH = layer.tileH;
                }
                else
                {
                    return fallback("no_coopmat_module");
                }
            }
            activePipeline = useStride5
                ? pipelinesStride5_[id - 1]
                : (flowAbMode >= 1u ? pipelinesFlowAb_[flowAbMode - 1u][id - 1]
                                    : (flowThIdx >= 1u ? pipelinesFlowTh_[flowThIdx - 1u][id - 1]
                                                       : (useUpSkipCache ? pipelinesUpSkipCache_[id - 1] : pipelines_[id - 1])));
        }

        // Rdna3RegMode::Measured: only on the bridge, which has the times
        bool comparesOther = false;
        if (measured_ && !useStride5 && flowThIdx == 0u && paritySlot_.load(std::memory_order_relaxed) != UINT32_MAX)
            if (OtherLayer& other = others_[id - 1]; !other.off && other.flowAb == flowAbMode && other.upCache == useUpSkipCache)
            {
                if (!EnsureLayerPipeline(device, id, basePso, false, 0u, false, 0u, true))
                    other.off = true;
                else if (other.proven)
                    activePipeline = other.runs ? pipelinesOther_[id - 1] : activePipeline;
                else
                    comparesOther = comparing_ == 0u || comparing_ == id;
            }

        const uint32_t gx = (x * layer.intelW + layer.tileW - 1) / layer.tileW;
        const uint32_t gy = (y * layer.intelH + effectiveTileH - 1) / effectiveTileH;

        // Opt-in tune byte-for-byte parity check on the first N frames (base vs tuned on the exact same input).
        bool recordParityTunedCopy = false;
        VkBuffer parityBuf = VK_NULL_HANDLE;
        VkDeviceSize parityHalfBytes = 0u;
        VkImage parityImage = VK_NULL_HANDLE;
        const bool isTunedDispatch = tuneAllowed && !useStride5 && flowAbMode == 0u && !useUpSkipCache &&
            (effectiveTileH != layer.tileH || options_.wgSwizzle != 8u);
        const bool isRdna2ParityCheck = rdna2OptInActive_ && (basePso.pipeline() != VK_NULL_HANDLE);
        if ((isTunedDispatch || isRdna2ParityCheck || comparesOther) && uavResource && uavResource->image() && outW && outH && outSlices)
        {
            std::lock_guard plock(parityMutex_);
            auto& pst = parity_[id - 1];
            const uint32_t recSlot = paritySlot_.load(std::memory_order_relaxed);
            const bool refReady = comparesOther ? true : isRdna2ParityCheck ? (basePso.pipeline() != VK_NULL_HANDLE)
                                                     : EnsureParityBasePipeline(device, id, basePso);
            if (!pst.done && !pst.pending && recSlot != UINT32_MAX && refReady &&
                EnsureParityBuffer(id - 1, uavResource->imageFormat(), outW, outH, outSlices))
            {
                const uint32_t baseGy = (y * layer.intelH + layer.tileH - 1) / layer.tileH;
                parityBuf = pst.stagingBuf;
                parityHalfBytes = pst.halfBytes;
                parityImage = uavResource->image();
                pst.testedTileH = effectiveTileH;
                pst.testedSwizzle = options_.wgSwizzle;
                // Fill the two halves with different bytes before the GPU copies land: a readback polled before
                // its copies completed then reads as a mismatch (fails closed), never as a false match.
                if (pst.mapped && pst.halfBytes)
                {
                    std::memset(pst.mapped, 0x00, static_cast<size_t>(pst.halfBytes));
                    std::memset(static_cast<uint8_t*>(pst.mapped) + pst.halfBytes, 0xFF, static_cast<size_t>(pst.halfBytes));
                }
                pst.pending = true;
                pst.slot = recSlot;
                recordParityTunedCopy = true;
                if (comparesOther)
                    comparing_ = id;

                // 1. Run reference pipeline (DP4a SPIR-V for RDNA 2 opt-in, or un-tuned coopmat base) and copy UAV -> stagingBuf[0..halfBytes)
                bindPipeline_(buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                    comparesOther ? pipelinesOther_[id - 1] : isRdna2ParityCheck ? basePso.pipeline() : pipelinesParityBase_[id - 1]); // the picture keeps what runs last
                if (count)
                    pushDescriptorSet_(buffer, VK_PIPELINE_BIND_POINT_COMPUTE, basePso.layout(), 0, uint32_t(count), writes.data());
                if (basePso.pushConstantBytes() && basePso.constantsParameter() >= 0)
                {
                    pushConstants_(buffer, basePso.layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0, basePso.pushConstantBytes(),
                                   constants[basePso.constantsParameter()].data());
                }
                if (isRdna2ParityCheck)
                    dispatch_(buffer, x, y, z);
                else
                    dispatch_(buffer, gx, baseGy, layer.gridZ);

                VkMemoryBarrier2 toCopy{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
                toCopy.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                toCopy.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
                toCopy.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                toCopy.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
                VkDependencyInfo depToCopy{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                depToCopy.memoryBarrierCount = 1;
                depToCopy.pMemoryBarriers = &toCopy;
                barrier_(buffer, &depToCopy);

                VkBufferImageCopy regionBase{};
                regionBase.bufferOffset = 0;
                regionBase.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, outSlices};
                regionBase.imageExtent = {outW, outH, 1u};
                copyImageToBuffer_(buffer, parityImage, VK_IMAGE_LAYOUT_GENERAL, parityBuf, 1, &regionBase);

                VkMemoryBarrier2 toTuned{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
                toTuned.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
                toTuned.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                toTuned.srcAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
                toTuned.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                VkDependencyInfo depToTuned{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                depToTuned.memoryBarrierCount = 1;
                depToTuned.pMemoryBarriers = &toTuned;
                barrier_(buffer, &depToTuned);
            }
        }

        if (comparesOther && !recordParityTunedCopy && !parity_[id - 1].pending) // no memory for it, or nothing to compare
            others_[id - 1].off = true;

        bindPipeline_(buffer, VK_PIPELINE_BIND_POINT_COMPUTE, activePipeline);
        if (count)
            pushDescriptorSet_(buffer, VK_PIPELINE_BIND_POINT_COMPUTE, basePso.layout(), 0, uint32_t(count), writes.data());

        if (basePso.pushConstantBytes() && basePso.constantsParameter() >= 0)
        {
            pushConstants_(buffer, basePso.layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0, basePso.pushConstantBytes(),
                           constants[basePso.constantsParameter()].data());
        }

        // Diagnostic per-layer timing: BOTTOM_OF_PIPE on both sides adds no barrier, the start mark lands when the work
        // recorded before this launch has finished, so the pair measures this launch's own span on the critical path.
        CoopMatrixLayerTimestamps* const stamps = layerTimestamps_;
        const bool timed = stamps && stamps->pool != VK_NULL_HANDLE && writeTimestamp_ &&
            stamps->used + 2u <= stamps->capacity && stamps->used / 2u < CoopMatrixLayerTimestamps::kMaxPairs;
        if (stamps && !timed)
            ++stamps->dropped;
        if (timed)
            writeTimestamp_(buffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, stamps->pool, stamps->firstQuery + stamps->used);
        dispatch_(buffer, gx, gy, layer.gridZ);
        if (timed)
        {
            writeTimestamp_(buffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, stamps->pool, stamps->firstQuery + stamps->used + 1u);
            const uint32_t pair = stamps->used / 2u;
            stamps->layer[pair] = id;
            stamps->outW[pair] = outW;
            stamps->outH[pair] = outH;
            stamps->outSlices[pair] = outSlices;
            stamps->gridX[pair] = static_cast<uint16_t>(gx > 0xFFFFu ? 0xFFFFu : gx);
            stamps->gridY[pair] = static_cast<uint16_t>(gy > 0xFFFFu ? 0xFFFFu : gy);
            stamps->gridZ[pair] = static_cast<uint16_t>(layer.gridZ > 0xFFFFu ? 0xFFFFu : layer.gridZ);
            stamps->used += 2u;
        }

        if (recordParityTunedCopy)
        {
            VkMemoryBarrier2 toCopy2{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
            toCopy2.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            toCopy2.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            toCopy2.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            toCopy2.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
            VkDependencyInfo depToCopy2{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            depToCopy2.memoryBarrierCount = 1;
            depToCopy2.pMemoryBarriers = &toCopy2;
            barrier_(buffer, &depToCopy2);

            VkBufferImageCopy regionTuned{};
            regionTuned.bufferOffset = parityHalfBytes;
            regionTuned.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, outSlices};
            regionTuned.imageExtent = {outW, outH, 1u};
            copyImageToBuffer_(buffer, parityImage, VK_IMAGE_LAYOUT_GENERAL, parityBuf, 1, &regionTuned);

            VkMemoryBarrier2 toNext{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
            toNext.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            toNext.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            toNext.srcAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
            toNext.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            VkDependencyInfo depToNext{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            depToNext.memoryBarrierCount = 1;
            depToNext.pMemoryBarriers = &toNext;
            barrier_(buffer, &depToNext);
        }

        if (options_.fullBarriers)
        {
            VkMemoryBarrier2 memory{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
            memory.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            memory.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            memory.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            memory.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            dependency.memoryBarrierCount = 1;
            dependency.pMemoryBarriers = &memory;
            barrier_(buffer, &dependency);
        }

        if (useStride5)
            batchStride5_.fetch_add(1u, std::memory_order_relaxed);
        else
            batchStride4_.fetch_add(1u, std::memory_order_relaxed);
        ++launches_;
        xefg_cuda::CountCoopMatrix(1, 0);
        return true;
    }
    catch (...)
    {
        return fallback("exception");
    }
}
} // namespace xvk
