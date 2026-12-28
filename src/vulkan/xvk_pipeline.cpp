#include "xvk_internal.h"
#include <cstdlib>

namespace xvk {

VkSamplerCreateInfo SamplerInfo(D3D12_FILTER filter, D3D12_TEXTURE_ADDRESS_MODE u, D3D12_TEXTURE_ADDRESS_MODE v, D3D12_TEXTURE_ADDRESS_MODE w,
                                float bias, UINT anisotropy, D3D12_COMPARISON_FUNC comparison, VkBorderColor border, float minLod, float maxLod);

namespace {
uint32_t ClassBase(D3D12_DESCRIPTOR_RANGE_TYPE type)
{
    switch (type) {
    case D3D12_DESCRIPTOR_RANGE_TYPE_SRV: return kSrvBase;
    case D3D12_DESCRIPTOR_RANGE_TYPE_UAV: return kUavBase;
    case D3D12_DESCRIPTOR_RANGE_TYPE_CBV: return kCbvBase;
    default: return kSamplerBase;
    }
}

bool Compatible(D3D12_DESCRIPTOR_RANGE_TYPE range, VkDescriptorType type)
{
    switch (range) {
    case D3D12_DESCRIPTOR_RANGE_TYPE_SRV: return type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE || type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    case D3D12_DESCRIPTOR_RANGE_TYPE_UAV: return type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE || type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    case D3D12_DESCRIPTOR_RANGE_TYPE_CBV: return type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    default: return type == VK_DESCRIPTOR_TYPE_SAMPLER;
    }
}

uint32_t RootParamClassBase(D3D12_ROOT_PARAMETER_TYPE type) noexcept
{
    switch (type) {
    case D3D12_ROOT_PARAMETER_TYPE_SRV: return kSrvBase;
    case D3D12_ROOT_PARAMETER_TYPE_UAV: return kUavBase;
    case D3D12_ROOT_PARAMETER_TYPE_CBV: return kCbvBase;
    default: return 0u;
    }
}

bool CompatibleRootParam(D3D12_ROOT_PARAMETER_TYPE paramType, VkDescriptorType descType) noexcept
{
    switch (paramType) {
    case D3D12_ROOT_PARAMETER_TYPE_SRV:
    case D3D12_ROOT_PARAMETER_TYPE_UAV:
        return descType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    case D3D12_ROOT_PARAMETER_TYPE_CBV:
        return descType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    default:
        return false;
    }
}

VkDescriptorType ToVkDescriptorType(VulkanDp4aPolicy::DescriptorType t) noexcept
{
    switch (t) {
    case VulkanDp4aPolicy::DescriptorType::StorageBuffer: return VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    case VulkanDp4aPolicy::DescriptorType::UniformBuffer: return VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    case VulkanDp4aPolicy::DescriptorType::SampledImage: return VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    case VulkanDp4aPolicy::DescriptorType::StorageImage: return VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    case VulkanDp4aPolicy::DescriptorType::Sampler: return VK_DESCRIPTOR_TYPE_SAMPLER;
    default: return VK_DESCRIPTOR_TYPE_MAX_ENUM;
    }
}

VulkanDp4aPolicy::RangeKind ToRangeKind(D3D12_DESCRIPTOR_RANGE_TYPE t) noexcept
{
    switch (t) {
    case D3D12_DESCRIPTOR_RANGE_TYPE_SRV: return VulkanDp4aPolicy::RangeKind::Srv;
    case D3D12_DESCRIPTOR_RANGE_TYPE_UAV: return VulkanDp4aPolicy::RangeKind::Uav;
    case D3D12_DESCRIPTOR_RANGE_TYPE_CBV: return VulkanDp4aPolicy::RangeKind::Cbv;
    default: return VulkanDp4aPolicy::RangeKind::Sampler;
    }
}

VkBorderColor StaticBorder(D3D12_STATIC_BORDER_COLOR color)
{
    switch (color) {
    case D3D12_STATIC_BORDER_COLOR_OPAQUE_BLACK: return VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK;
    case D3D12_STATIC_BORDER_COLOR_OPAQUE_WHITE: return VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
    default: return VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
    }
}
} // namespace

PipelineState::OpticalVariants::~OpticalVariants()
{
    if (!owner) return;
    struct Handles { VkPipeline p; VkPipelineLayout l; VkDescriptorSetLayout s; };
    std::array<Handles, 11 + VulkanPolicy::kSharpHudShaders + 2 * VulkanPolicy::kModeShaders> h{{
        {motionWarp.pipeline, motionWarp.layout, motionWarp.setLayout},
        {motionMap.pipeline, motionMap.layout, motionMap.setLayout},
        {mapWarp.pipeline, mapWarp.layout, mapWarp.setLayout},
        {mapWarpHdr.pipeline, mapWarpHdr.layout, mapWarpHdr.setLayout},
        {compose.pipeline, compose.layout, compose.setLayout},
        {composeMap.pipeline, composeMap.layout, composeMap.setLayout},
        {composeQuads.pipeline, composeQuads.layout, composeQuads.setLayout},
        {composeMapRounded.pipeline, composeMapRounded.layout, composeMapRounded.setLayout},
        {columnSplat.pipeline, columnSplat.layout, columnSplat.setLayout},
        {motionMapColumns.pipeline, motionMapColumns.layout, motionMapColumns.setLayout},
        {flowMap.pipeline, flowMap.layout, flowMap.setLayout},
    }};
    for (size_t i = 0; i < sharpHud.size(); ++i)
        h[11 + i] = {sharpHud[i].pipeline, sharpHud[i].layout, sharpHud[i].setLayout};
    for (size_t i = 0; i < 2u * sharpFull.size(); ++i) {
        const auto& p = sharpFull[i / 2u][i % 2u];
        h[11 + sharpHud.size() + i] = {p.pipeline, p.layout, p.setLayout};
    }
    Device* dev = owner;
    dev->DeferDestroy([dev, h] {
        const auto& vk = dev->vk();
        const VkDevice device = dev->vkDevice();
        for (const auto& e : h) {
            if (e.p) vk.vkDestroyPipeline(device, e.p, nullptr);
            if (e.l) vk.vkDestroyPipelineLayout(device, e.l, nullptr);
            if (e.s) vk.vkDestroyDescriptorSetLayout(device, e.s, nullptr);
        }
    });
}

PipelineState::~PipelineState()
{
    Device* owner = device_;
    const VkPipeline pipeline = pipeline_;
    const VkPipelineLayout layout = layout_;
    const VkDescriptorSetLayout setLayout = setLayout_;
    owner->DeferDestroy([owner, pipeline, layout, setLayout] {
        const auto& vk = owner->vk();
        const VkDevice device = owner->vkDevice();
        if (pipeline) vk.vkDestroyPipeline(device, pipeline, nullptr);
        if (layout) vk.vkDestroyPipelineLayout(device, layout, nullptr);
        if (setLayout) vk.vkDestroyDescriptorSetLayout(device, setLayout, nullptr);
    });
}

HRESULT PipelineState::Init(RootSignature* rootSignature, const Program& program)
{
    const auto& vk = device_->vk();
    const VkDevice device = device_->vkDevice();
    const RootLayout& root = rootSignature->layout();
    program_ = program.sha256;
    programKey_ = 0;
    for (size_t i = 0; i < program_.size() && i < 16; ++i) {
        const char c = program_[i];
        const uint64_t nib = (c >= '0' && c <= '9') ? uint64_t(c - '0')
                           : (c >= 'a' && c <= 'f') ? uint64_t(c - 'a' + 10)
                           : (c >= 'A' && c <= 'F') ? uint64_t(c - 'A' + 10) : 0u;
        programKey_ = (programKey_ << 4) | nib;
    }
    auto fail = [&](const std::string& why) {
        Log("pipeline %s: %s", program_.c_str(), why.c_str());
        return E_INVALIDARG;
    };

    std::map<uint32_t, VkDescriptorType> declared;
    for (const auto& b : program.bindings) declared[b.binding] = b.type;
    std::map<uint32_t, bool> covered, arrayed;
    for (const auto& b : VulkanDp4aPolicy::InspectSpirvInterface(program.spirv.data(), program.spirv.size()).bindings) arrayed[b.binding] = b.arrayed;

    for (uint32_t p = 0; p < root.parameters.size(); ++p) {
        const auto& parameter = root.parameters[p];
        if (parameter.type == D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS) {
            if (constantsParameter_ >= 0) return fail("more than one root-constants parameter (contract violation)");
            constantsParameter_ = int(p);
            pushConstantBytes_ = parameter.num32 * 4;
            if (parameter.num32 > 64) return fail("root constants above 64 dwords");
            continue;
        }
        if (parameter.type == D3D12_ROOT_PARAMETER_TYPE_SRV ||
            parameter.type == D3D12_ROOT_PARAMETER_TYPE_UAV ||
            parameter.type == D3D12_ROOT_PARAMETER_TYPE_CBV) {
            if (parameter.space) return fail("root descriptor register space other than 0");
            const uint32_t binding = RootParamClassBase(parameter.type) + parameter.shaderRegister;
            auto it = declared.find(binding);
            if (it == declared.end()) continue;
            if (!CompatibleRootParam(parameter.type, it->second))
                return fail("root descriptor binding " + std::to_string(binding) + " type does not match SPIR-V");
            rootDescriptors_.push_back({p, binding, it->second, parameter.type == D3D12_ROOT_PARAMETER_TYPE_UAV});
            covered[binding] = true;
            continue;
        }
        if (parameter.type != D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE) return fail("unsupported root parameter type");
        for (const auto& range : parameter.ranges) {
            if (range.space) return fail("register space other than 0");
            for (uint32_t i = 0; i < range.count; ++i) {
                const uint32_t binding = ClassBase(range.type) + range.baseRegister + i;
                auto it = declared.find(binding);
                if (it == declared.end()) continue;   // the program does not use this register
                if (!Compatible(range.type, it->second)) return fail("binding " + std::to_string(binding) + " type does not match its range");
                ranges_.push_back({p, range.offset + i, binding, it->second, arrayed[binding]});
                covered[binding] = true;
            }
        }
    }
    if (program.pushConstantBytes > pushConstantBytes_) return fail("program push constants exceed the root constants");
    if (constantsParameter_ >= 16) return fail("root constants parameter index above 15");

    std::vector<VkSampler> immutable(root.samplers.size());
    std::vector<VkDescriptorSetLayoutBinding> bindings;
    for (const auto& [binding, type] : declared) {
        VkDescriptorSetLayoutBinding b{binding, type, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        if (type == VK_DESCRIPTOR_TYPE_SAMPLER && !covered[binding]) {
            for (size_t s = 0; s < root.samplers.size(); ++s) {
                const auto& d = root.samplers[s].desc;
                if (kSamplerBase + d.ShaderRegister != binding || d.RegisterSpace) continue;
                const VkSamplerCreateInfo info = SamplerInfo(d.Filter, d.AddressU, d.AddressV, d.AddressW, d.MipLODBias, d.MaxAnisotropy,
                                                             d.ComparisonFunc, StaticBorder(d.BorderColor), d.MinLOD, d.MaxLOD);
                Log("pipeline %.16s: static sampler s%u filter 0x%x address %d,%d,%d lod %g..%g -> min %d mag %d mip %d", program_.c_str(),
                    d.ShaderRegister, unsigned(d.Filter), int(d.AddressU), int(d.AddressV), int(d.AddressW), d.MinLOD, d.MaxLOD, int(info.minFilter),
                    int(info.magFilter), int(info.mipmapMode));
                immutable[s] = device_->Sampler(info);
                if (!immutable[s]) return fail("static sampler creation failed");
                // Static samplers are pushed with the other descriptors at every Dispatch.
                samplers_.push_back(immutable[s]);
                staticBindings_.push_back(binding);
                covered[binding] = true;
            }
        }
        if (!covered[binding]) return fail("binding " + std::to_string(binding) + " is not covered by the root signature");
        bindings.push_back(b);
    }
    VkDescriptorSetLayoutCreateInfo setInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    setInfo.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
    setInfo.bindingCount = uint32_t(bindings.size());
    setInfo.pBindings = bindings.data();
    if (vk.vkCreateDescriptorSetLayout(device, &setInfo, nullptr, &setLayout_) != VK_SUCCESS) return fail("descriptor set layout");
    VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, pushConstantBytes_};
    VkPipelineLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    layoutInfo.setLayoutCount = 1;
    layoutInfo.pSetLayouts = &setLayout_;
    layoutInfo.pushConstantRangeCount = pushConstantBytes_ ? 1 : 0;
    layoutInfo.pPushConstantRanges = &push;
    if (vk.vkCreatePipelineLayout(device, &layoutInfo, nullptr, &layout_) != VK_SUCCESS) return fail("pipeline layout");

    VkShaderModuleCreateInfo moduleInfo{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    moduleInfo.codeSize = program.spirv.size() * 4;
    moduleInfo.pCode = program.spirv.data();
    VkShaderModule module = VK_NULL_HANDLE;
    if (vk.vkCreateShaderModule(device, &moduleInfo, nullptr, &module) != VK_SUCCESS) return fail("shader module");
    VkComputePipelineCreateInfo info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    info.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, module, "main"};
    info.layout = layout_;
    const VkResult result = VulkanPolicy::CreateComputePipeline(vk.vkCreateComputePipelines, device, device_->basePipelineCache(), info, &pipeline_);
    vk.vkDestroyShaderModule(device, module, nullptr);
    if (result != VK_SUCCESS) return fail("vkCreateComputePipelines " + std::to_string(int(result)));
    device_->MarkBasePipelineCacheDirty();
    return S_OK;
}

HRESULT PipelineState::InitKernel(RootSignature* rootSignature, const uint32_t* spirv, size_t wordCount,
                                  uint32_t requiredSubgroupSize, bool requireFullSubgroups, const std::string& label)
{
    if (!rootSignature || !spirv || wordCount < 5u) return E_INVALIDARG;
    program_ = label;
    if (label.size() >= 16u) {
        char* end = nullptr;
        programKey_ = std::strtoull(label.substr(0, 16).c_str(), &end, 16);
    }

    const auto iface = VulkanDp4aPolicy::InspectSpirvInterface(spirv, wordCount);
    if (!iface.valid) {
        Log("kernel pipeline %s: invalid SPIR-V module", program_.c_str());
        return E_INVALIDARG;
    }

    const RootLayout& root = rootSignature->layout();
    std::vector<VulkanDp4aPolicy::RootParamSpec> specs;
    specs.reserve(root.parameters.size());
    for (const auto& param : root.parameters) {
        VulkanDp4aPolicy::RootParamSpec s{};
        switch (param.type) {
        case D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS:
            s.kind = VulkanDp4aPolicy::RootParamKind::RootConstants;
            s.num32 = param.num32;
            break;
        case D3D12_ROOT_PARAMETER_TYPE_SRV:
            s.kind = VulkanDp4aPolicy::RootParamKind::RootSrv;
            s.shaderRegister = param.shaderRegister;
            s.space = param.space;
            break;
        case D3D12_ROOT_PARAMETER_TYPE_UAV:
            s.kind = VulkanDp4aPolicy::RootParamKind::RootUav;
            s.shaderRegister = param.shaderRegister;
            s.space = param.space;
            break;
        case D3D12_ROOT_PARAMETER_TYPE_CBV:
            s.kind = VulkanDp4aPolicy::RootParamKind::RootCbv;
            s.shaderRegister = param.shaderRegister;
            s.space = param.space;
            break;
        case D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE:
            s.kind = VulkanDp4aPolicy::RootParamKind::DescriptorTable;
            for (const auto& r : param.ranges)
                s.ranges.push_back({ToRangeKind(r.type), r.count, r.baseRegister, r.space, r.offset});
            break;
        default:
            Log("kernel pipeline %s: unsupported root parameter type %d", program_.c_str(), int(param.type));
            return E_INVALIDARG;
        }
        specs.push_back(std::move(s));
    }

    const auto mapRes = VulkanDp4aPolicy::BuildBindingMap(
        VulkanDp4aPolicy::BindingScheme::RootParamIndex,
        specs,
        {},
        iface.bindings,
        iface.hasPushConstant ? 4u : 0u);
    if (!mapRes.ok) {
        Log("kernel pipeline %s: root layout binding map failed (%s)", program_.c_str(), mapRes.error.c_str());
        return E_INVALIDARG;
    }

    constantsParameter_ = mapRes.constantsParameter;
    pushConstantBytes_ = mapRes.pushConstantBytes;

    std::vector<VkDescriptorSetLayoutBinding> setBindings;
    setBindings.reserve(mapRes.rootDescriptors.size() + mapRes.ranges.size());
    for (const auto& rd : mapRes.rootDescriptors) {
        const VkDescriptorType vkType = ToVkDescriptorType(rd.type);
        rootDescriptors_.push_back({rd.parameter, rd.binding, vkType, rd.isUav});
        setBindings.push_back({rd.binding, vkType, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
    }
    for (const auto& rg : mapRes.ranges) {
        const VkDescriptorType vkType = ToVkDescriptorType(rg.type);
        const auto has = std::find_if(iface.bindings.begin(), iface.bindings.end(), [&](const auto& b) { return b.binding == rg.binding; });
        ranges_.push_back({rg.parameter, rg.offset, rg.binding, vkType, has != iface.bindings.end() && has->arrayed});
        setBindings.push_back({rg.binding, vkType, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
    }

    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo reqSubgroup{
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
    bool attachSubgroupSize = false;
    if (requiredSubgroupSize > 0u) {
        const auto& sp = device_->subgroupSizeProps();
        const bool stageOk = (sp.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0;
        const bool rangeOk = (sp.minSubgroupSize <= requiredSubgroupSize && requiredSubgroupSize <= sp.maxSubgroupSize);
        const bool any = !rangeOk && device_->DotKernelTest() != 0u;
        if (!any && (!device_->subgroupSizeControlEnabled() || !stageOk || !rangeOk)) {
            Log("kernel pipeline %s: required subgroup size %u unsupported (enabled=%d, stage=%d, range=%u..%u)",
                program_.c_str(), requiredSubgroupSize, int(device_->subgroupSizeControlEnabled()),
                int(stageOk), sp.minSubgroupSize, sp.maxSubgroupSize);
            return E_FAIL;
        }
        reqSubgroup.requiredSubgroupSize = requiredSubgroupSize;
        attachSubgroupSize = !any;
    }
    if (requireFullSubgroups && !device_->computeFullSubgroupsEnabled()) {
        Log("kernel pipeline %s: computeFullSubgroups required but not enabled on device", program_.c_str());
        return E_FAIL;
    }

    const auto& vk = device_->vk();
    const VkDevice device = device_->vkDevice();
    VkDescriptorSetLayoutCreateInfo setInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    setInfo.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
    setInfo.bindingCount = uint32_t(setBindings.size());
    setInfo.pBindings = setBindings.data();
    if (vk.vkCreateDescriptorSetLayout(device, &setInfo, nullptr, &setLayout_) != VK_SUCCESS) return E_FAIL;

    VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, pushConstantBytes_};
    VkPipelineLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    layoutInfo.setLayoutCount = 1;
    layoutInfo.pSetLayouts = &setLayout_;
    if (pushConstantBytes_) {
        layoutInfo.pushConstantRangeCount = 1;
        layoutInfo.pPushConstantRanges = &push;
    }
    if (vk.vkCreatePipelineLayout(device, &layoutInfo, nullptr, &layout_) != VK_SUCCESS) return E_FAIL;

    VkShaderModuleCreateInfo moduleInfo{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    moduleInfo.codeSize = wordCount * sizeof(uint32_t);
    moduleInfo.pCode = spirv;
    VkShaderModule module = VK_NULL_HANDLE;
    if (vk.vkCreateShaderModule(device, &moduleInfo, nullptr, &module) != VK_SUCCESS) return E_FAIL;

    VkComputePipelineCreateInfo info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    info.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                  attachSubgroupSize ? &reqSubgroup : nullptr,
                  requireFullSubgroups ? VkPipelineShaderStageCreateFlags(VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT) : 0u,
                  VK_SHADER_STAGE_COMPUTE_BIT, module, "main", nullptr};
    info.layout = layout_;
    const VkResult result = vk.vkCreateComputePipelines(device, device_->basePipelineCache(), 1, &info, nullptr, &pipeline_);
    vk.vkDestroyShaderModule(device, module, nullptr);
    if (result != VK_SUCCESS) {
        Log("kernel pipeline %s: vkCreateComputePipelines %d (subgroup=%u, full=%d)",
            program_.c_str(), int(result), requiredSubgroupSize, int(requireFullSubgroups));
        return E_FAIL;
    }
    device_->MarkBasePipelineCacheDirty();
    return S_OK;
}

HRESULT STDMETHODCALLTYPE PipelineState::QueryInterface(REFIID riid, void** out)
{
    return QueryAs<ID3D12PipelineState, IUnknown, ID3D12Object, ID3D12DeviceChild, ID3D12Pageable, ID3D12PipelineState>(this, riid, out);
}

} // namespace xvk
