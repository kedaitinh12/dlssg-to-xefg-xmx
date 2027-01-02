// Root signature (RTS0) parsing and the embedded SPIR-V program set (generate_xvk_programs.py).
#include "xvk_internal.h"
#include "DxilSpirv.h"
#include "SpirvDotFuse.h"
#include "VulkanPolicy.h"
#include "VulkanProgramLookup.h"
#include "../MfgKernels.h"
#include "../MfgPort/RuntimePayload.h"
#include "../MfgPort/Sha256.h"
#include "../VulkanPrograms.h"
#include <filesystem>
#include <fstream>
#include <map>
#include <set>

namespace xvk {

namespace {

template <class T>
bool Read(const uint8_t* data, size_t size, size_t offset, T& out)
{
    if (offset > size || size - offset < sizeof(T)) return false;
    memcpy(&out, data + offset, sizeof(T));
    return true;
}

bool FindPart(const uint8_t* data, size_t size, uint32_t fourcc, const uint8_t*& part, size_t& partSize)
{
    uint32_t magic = 0, count = 0;
    if (!Read(data, size, 0, magic) || magic != 0x43425844 /* DXBC */) return false;
    if (!Read(data, size, 28, count)) return false;
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t offset = 0, code = 0, length = 0;
        if (!Read(data, size, 32 + 4 * i, offset) || !Read(data, size, offset, code) || !Read(data, size, offset + 4, length)) return false;
        if (code != fourcc) continue;
        if (offset + 8 > size || size - offset - 8 < length) return false;
        part = data + offset + 8;
        partSize = length;
        return true;
    }
    return false;
}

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

bool ReadFileBytes(const std::filesystem::path& path, size_t maxBytes, std::vector<uint8_t>& out)
{
    out.clear();
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec)) return false;
    const auto sz = std::filesystem::file_size(path, ec);
    if (ec || sz == 0u || sz > maxBytes) return false;
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    out.resize(static_cast<size_t>(sz));
    if (!in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(sz))) {
        out.clear();
        return false;
    }
    return true;
}

bool MatchesRootLayout(const Program& program, const RootLayout& root)
{
    std::map<uint32_t, VkDescriptorType> declared;
    for (const auto& b : program.bindings) declared[b.binding] = b.type;
    std::map<uint32_t, bool> covered;
    uint32_t pushBytes = 0;
    int constantsParam = -1;

    for (uint32_t p = 0; p < root.parameters.size(); ++p) {
        const auto& parameter = root.parameters[p];
        if (parameter.type == D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS) {
            if (constantsParam >= 0 || parameter.num32 > 64) return false;
            constantsParam = int(p);
            pushBytes = parameter.num32 * 4;
            continue;
        }
        if (parameter.type == D3D12_ROOT_PARAMETER_TYPE_SRV ||
            parameter.type == D3D12_ROOT_PARAMETER_TYPE_UAV ||
            parameter.type == D3D12_ROOT_PARAMETER_TYPE_CBV) {
            if (parameter.space) return false;
            const uint32_t binding = RootParamClassBase(parameter.type) + parameter.shaderRegister;
            auto it = declared.find(binding);
            if (it == declared.end()) continue;
            if (!CompatibleRootParam(parameter.type, it->second)) return false;
            covered[binding] = true;
            continue;
        }
        if (parameter.type != D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE) return false;
        for (const auto& range : parameter.ranges) {
            if (range.space) return false;
            for (uint32_t i = 0; i < range.count; ++i) {
                const uint32_t binding = ClassBase(range.type) + range.baseRegister + i;
                auto it = declared.find(binding);
                if (it == declared.end()) continue;
                if (!Compatible(range.type, it->second)) return false;
                covered[binding] = true;
            }
        }
    }
    if (program.pushConstantBytes > pushBytes || constantsParam >= 16) return false;
    for (const auto& [binding, type] : declared) {
        if (type == VK_DESCRIPTOR_TYPE_SAMPLER && !covered[binding]) {
            for (const auto& s : root.samplers) {
                if (kSamplerBase + s.desc.ShaderRegister == binding && !s.desc.RegisterSpace) {
                    covered[binding] = true;
                    break;
                }
            }
        }
        if (!covered[binding]) return false;
    }
    return true;
}

} // namespace

bool ParseRootSignature(const void* blob, size_t size, RootLayout& out, std::string& error)
{
    const auto* data = static_cast<const uint8_t*>(blob);
    const uint8_t* rts = data;
    size_t rtsSize = size;
    if (size >= 4 && memcmp(data, "DXBC", 4) == 0 && !FindPart(data, size, 0x30535452 /* RTS0 */, rts, rtsSize)) {
        error = "container has no RTS0 part";
        return false;
    }
    uint32_t version = 0, parameterCount = 0, parameterOffset = 0, samplerCount = 0, samplerOffset = 0, flags = 0;
    if (!Read(rts, rtsSize, 0, version) || !Read(rts, rtsSize, 4, parameterCount) || !Read(rts, rtsSize, 8, parameterOffset) ||
        !Read(rts, rtsSize, 12, samplerCount) || !Read(rts, rtsSize, 16, samplerOffset) || !Read(rts, rtsSize, 20, flags)) {
        error = "truncated RTS0 header";
        return false;
    }
    if (version < 1 || version > 3) { error = "unsupported RTS0 version " + std::to_string(version); return false; }
    out = {};
    for (uint32_t i = 0; i < parameterCount; ++i) {
        uint32_t type = 0, visibility = 0, payload = 0;
        if (!Read(rts, rtsSize, parameterOffset + 12 * i, type) || !Read(rts, rtsSize, parameterOffset + 12 * i + 4, visibility) ||
            !Read(rts, rtsSize, parameterOffset + 12 * i + 8, payload)) { error = "truncated parameter"; return false; }
        RootParameter parameter;
        parameter.type = D3D12_ROOT_PARAMETER_TYPE(type);
        if (type == D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE) {
            uint32_t rangeCount = 0, rangeOffset = 0;
            if (!Read(rts, rtsSize, payload, rangeCount) || !Read(rts, rtsSize, payload + 4, rangeOffset)) { error = "truncated table"; return false; }
            const uint32_t stride = version == 1 ? 20 : 24;
            uint32_t running = 0;
            for (uint32_t r = 0; r < rangeCount; ++r) {
                const size_t at = rangeOffset + size_t(stride) * r;
                uint32_t rangeType = 0, count = 0, base = 0, space = 0, offset = 0;
                if (!Read(rts, rtsSize, at, rangeType) || !Read(rts, rtsSize, at + 4, count) || !Read(rts, rtsSize, at + 8, base) ||
                    !Read(rts, rtsSize, at + 12, space) || !Read(rts, rtsSize, at + (version == 1 ? 16 : 20), offset)) {
                    error = "truncated range";
                    return false;
                }
                if (offset == D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND) offset = running;
                if (count == UINT_MAX) { error = "unbounded range"; return false; }
                parameter.ranges.push_back({D3D12_DESCRIPTOR_RANGE_TYPE(rangeType), base, count, space, offset});
                running = offset + count;
            }
        } else if (type == D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS) {
            if (!Read(rts, rtsSize, payload, parameter.shaderRegister) || !Read(rts, rtsSize, payload + 4, parameter.space) ||
                !Read(rts, rtsSize, payload + 8, parameter.num32)) { error = "truncated constants"; return false; }
        } else {
            if (!Read(rts, rtsSize, payload, parameter.shaderRegister) || !Read(rts, rtsSize, payload + 4, parameter.space)) {
                error = "truncated root descriptor";
                return false;
            }
        }
        out.parameters.push_back(std::move(parameter));
    }
    const uint32_t samplerStride = version == 3 ? 56 : 52;
    for (uint32_t i = 0; i < samplerCount; ++i) {
        StaticSampler sampler{};
        if (samplerOffset + size_t(samplerStride) * (i + 1) > rtsSize) { error = "truncated static sampler"; return false; }
        memcpy(&sampler.desc, rts + samplerOffset + size_t(samplerStride) * i, sizeof(D3D12_STATIC_SAMPLER_DESC));
        out.samplers.push_back(sampler);
    }
    return true;
}

namespace {
// The hashes of XeFG's motion vector splat in model 16, and for inverted depth
constexpr const char* kSplat16Sha256 = "3f3f91d2ecd4345042f0519f7455776314be9e7730453a3fcb42c57f0acb49b5";
constexpr const char* kSplat16InvertedSha256 = "c3649191906bdd300462dbafe6add8f82b09e8e10c41e92784a209d99513224b";
struct SplatSpvSpec { const char* file; const char* nativeHash; };

// Empty if there is no such file or it isn't SPIR-V
std::vector<uint32_t> ReadSpirvFile(const std::filesystem::path& path)
{
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec)) return {};
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    const auto endPos = in ? in.tellg() : std::ifstream::pos_type(-1);
    if (endPos < 20 || endPos > 1024 * 1024) return {};
    const size_t bytes = static_cast<size_t>(endPos);
    if ((bytes % 4u) != 0u) return {};
    std::vector<uint32_t> words(bytes / 4u);
    in.seekg(0, std::ios::beg);
    if (!in.read(reinterpret_cast<char*>(words.data()), static_cast<std::streamsize>(bytes)) || !VulkanPolicy::IsValidSpirvBlob(bytes, words[0]))
        return {};
    return words;
}

// One with the bindings of XeFG's motion vector splat
std::unique_ptr<Program> SplatProgram(const char* name, std::vector<uint32_t> spirv)
{
    auto prog = std::make_unique<Program>();
    prog->sha256 = name;
    prog->spirv = std::move(spirv);
    prog->pushConstantBytes = 40u;
    prog->bindings = {
        { kSrvBase + 0u, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE },
        { kSrvBase + 1u, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE },
        { kUavBase + 0u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER },
    };
    return prog;
}
} // namespace

const Program* ProgramSet::PaddedSplat(const std::string& requested) const
{
    const auto padded = paddedSplats_.find(ResolveProgramHash(paddedSplats_, requested, dynamicAliases_));
    return padded == paddedSplats_.end() ? nullptr : padded->second.get();
}

void ProgramSet::Load(HMODULE module)
{
    // dlssg-to-xefg: the program set is the one in xefg_mfg_programs\vulkan (src/VulkanPrograms.h), read and verified once.
    // index_ maps the SHA-256 of the DXIL XeFG creates to the row of that set
    module_ = module;
    const auto& set = VulkanPrograms::Installed();
    wchar_t all[4]{};
    translateAll_ = CanTranslateDxil() && GetEnvironmentVariableW(L"XEFG_VULKAN_TRANSLATE", all, 4) == 1 && all[0] == L'1';
    if (set.Usable() && !translateAll_)
        for (const auto& [dxil, row] : set.byDxil) index_.emplace(std::string(dxil), row);
    dynamicAliases_.clear();
    try {
        for (const auto& r : xess_payload::LoadReplacements(MfgKernels::ProgramsDirectory())) {
            const std::string repHash = xess_payload::Hash(r.bytes);
            if (!repHash.empty() && !r.nativeHash.empty())
                dynamicAliases_.emplace_back(repHash, r.nativeHash);
        }
    } catch (...) {
        // Strictly optional: dynamic replacement aliases must never block Vulkan program set loading.
    }
    overridePrograms_.clear();
    try {
        static constexpr SplatSpvSpec kSplatSpv[] = {
            { "splat_motion_aware.spv",          kSplat16Sha256 },
            { "splat_motion_aware_inverted.spv", kSplat16InvertedSha256 },
        };
        const auto replDir = MfgKernels::ProgramsDirectory() / "replacements";
        for (const auto& spec : kSplatSpv) {
            if (std::vector<uint32_t> words = ReadSpirvFile(replDir / spec.file); !words.empty())
                overridePrograms_.emplace(spec.nativeHash, SplatProgram(spec.nativeHash, std::move(words)));
        }
    } catch (...) {
        // Strictly optional: SPIR-V splat overrides must never block Vulkan program set loading.
    }
    flowUpProgram_.reset();
    paddedSplats_.clear();
    try {
        const auto dir = MfgKernels::ProgramsDirectory() / "vulkan";
        if (std::vector<uint32_t> words = ReadSpirvFile(dir / "XeFGFlowUp.spv"); !words.empty()) {
            auto prog = std::make_unique<Program>();
            prog->sha256 = "xefg_flow_up";
            prog->spirv = std::move(words);
            prog->pushConstantBytes = FallbackFlowScale::kFlowUpRootConstantsDwords * 4u;
            prog->bindings = {
                { kSrvBase + 0u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER },
                { kSrvBase + 1u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER },
                { kUavBase + 0u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER },
            };
            flowUpProgram_ = std::move(prog);
        }
        // Model 18's and model 16's, and each for inverted depth
        static constexpr SplatSpvSpec kPadded[] = {
            { "XeFGSplatPadded.spv",           VulkanPolicy::kColumnSplat4000DxilSha256 },
            { "XeFGSplatPaddedInverted.spv",   VulkanPolicy::kColumnSplat4004DxilSha256 },
            { "XeFGSplatPadded16.spv",         kSplat16Sha256 },
            { "XeFGSplatPadded16Inverted.spv", kSplat16InvertedSha256 },
        };
        for (const auto& spec : kPadded) {
            if (std::vector<uint32_t> words = ReadSpirvFile(dir / spec.file); !words.empty())
                paddedSplats_.emplace(spec.nativeHash, SplatProgram(spec.file, std::move(words)));
        }
    } catch (...) {
        // Without them XeFG's own run
        flowUpProgram_.reset();
        paddedSplats_.clear();
    }
    LoadDp4aManifest();
    Log("program set: %zu programs from xefg_mfg_programs\\vulkan, manifest %.16s (%zu replacement aliases, %zu SPIR-V overrides, dp4a=%s)",
        index_.size(), set.manifestSha256.c_str(), dynamicAliases_.size(), overridePrograms_.size(),
        dp4aPayloadReady_ ? "ready" : dp4aPayloadReason_.c_str());
}

void ProgramSet::LoadDp4aManifest()
{
    dp4aPayloadReady_ = false;
    dp4aPayloadReason_ = "missing_manifest";
    dotVariants_.clear();
    dotSpvShaToLanes_.clear();
    dp4aDir_.clear();

    try {
        const auto dir = MfgKernels::ProgramsDirectory() / "vulkan" / "dp4a";
        const auto manifestPath = dir / "dp4a_manifest.json";
        std::vector<uint8_t> manifestBytes;
        if (!ReadFileBytes(manifestPath, 4u * 1024u * 1024u, manifestBytes)) {
            dp4aPayloadReason_ = "missing_manifest";
            return;
        }

        VulkanDp4aPolicy::Dp4aManifest manifest;
        std::string parseErr;
        if (!VulkanDp4aPolicy::ParseDp4aManifestJson(
                std::string_view(reinterpret_cast<const char*>(manifestBytes.data()), manifestBytes.size()),
                manifest, parseErr)) {
            dp4aPayloadReason_ = "manifest_parse:" + parseErr;
            Log("dp4a_payload \"state\":\"disabled\",\"reason\":\"%s\"", dp4aPayloadReason_.c_str());
            return;
        }

        // 1. Verify every .rs blob
        std::vector<uint8_t> fileBuf;
        for (const auto& rs : manifest.rootSignatures) {
            if (!ReadFileBytes(dir / rs.file, 64u * 1024u, fileBuf)) {
                dp4aPayloadReason_ = "missing_file:" + rs.file;
                Log("dp4a_payload \"state\":\"disabled\",\"reason\":\"%s\"", dp4aPayloadReason_.c_str());
                return;
            }
            if (fileBuf.size() != rs.bytes || !VulkanDp4aPolicy::IsDxbcBlob(fileBuf.data(), fileBuf.size())) {
                dp4aPayloadReason_ = "invalid_rs:" + rs.file;
                Log("dp4a_payload \"state\":\"disabled\",\"reason\":\"%s\"", dp4aPayloadReason_.c_str());
                return;
            }
            if (Sha256(fileBuf.data(), fileBuf.size()) != rs.sha256) {
                dp4aPayloadReason_ = "sha256_mismatch:" + rs.file;
                Log("dp4a_payload \"state\":\"disabled\",\"reason\":\"%s\"", dp4aPayloadReason_.c_str());
                return;
            }
        }

        // 2. Verify every dot .spv file and index spv_sha256 -> lanes
        std::unordered_map<std::string, uint32_t> shaToLanes;
        for (const auto& spv : manifest.spvFiles) {
            if (!ReadFileBytes(dir / spv.file, 8u * 1024u * 1024u, fileBuf)) {
                dp4aPayloadReason_ = "missing_file:" + spv.file;
                Log("dp4a_payload \"state\":\"disabled\",\"reason\":\"%s\"", dp4aPayloadReason_.c_str());
                return;
            }
            if (fileBuf.size() != spv.bytes ||
                !VulkanDp4aPolicy::IsRawSpirvBytecode(fileBuf.data(), fileBuf.size())) {
                dp4aPayloadReason_ = "invalid_spv:" + spv.file;
                Log("dp4a_payload \"state\":\"disabled\",\"reason\":\"%s\"", dp4aPayloadReason_.c_str());
                return;
            }
            if (Sha256(fileBuf.data(), fileBuf.size()) != spv.sha256) {
                dp4aPayloadReason_ = "sha256_mismatch:" + spv.file;
                Log("dp4a_payload \"state\":\"disabled\",\"reason\":\"%s\"", dp4aPayloadReason_.c_str());
                return;
            }
            shaToLanes[spv.sha256] = spv.lanes;
        }

        // 3. Verify and load all 14 non-conv .spv files into a temporary map before committing
        std::vector<std::pair<std::string, std::unique_ptr<Program>>> nonConvProgs;
        nonConvProgs.reserve(manifest.nonConv.size());
        for (const auto& nc : manifest.nonConv) {
            if (!ReadFileBytes(dir / nc.file, 4u * 1024u * 1024u, fileBuf)) {
                dp4aPayloadReason_ = "missing_file:" + nc.file;
                Log("dp4a_payload \"state\":\"disabled\",\"reason\":\"%s\"", dp4aPayloadReason_.c_str());
                return;
            }
            if (fileBuf.size() != nc.bytes ||
                !VulkanDp4aPolicy::IsRawSpirvBytecode(fileBuf.data(), fileBuf.size())) {
                dp4aPayloadReason_ = "invalid_non_conv:" + nc.file;
                Log("dp4a_payload \"state\":\"disabled\",\"reason\":\"%s\"", dp4aPayloadReason_.c_str());
                return;
            }
            if (Sha256(fileBuf.data(), fileBuf.size()) != nc.spvSha256) {
                dp4aPayloadReason_ = "sha256_mismatch:" + nc.file;
                Log("dp4a_payload \"state\":\"disabled\",\"reason\":\"%s\"", dp4aPayloadReason_.c_str());
                return;
            }
            std::vector<uint32_t> words(fileBuf.size() / 4u);
            memcpy(words.data(), fileBuf.data(), fileBuf.size());
            const auto iface = VulkanDp4aPolicy::InspectSpirvInterface(words.data(), words.size());
            if (!iface.valid) {
                dp4aPayloadReason_ = "spirv_reflect_failed:" + nc.file;
                Log("dp4a_payload \"state\":\"disabled\",\"reason\":\"%s\"", dp4aPayloadReason_.c_str());
                return;
            }
            auto prog = std::make_unique<Program>();
            prog->sha256 = nc.dxilSha256;
            prog->spirv = std::move(words);
            prog->pushConstantBytes = iface.hasPushConstant ? 4u : 0u;
            for (const auto& b : iface.bindings) {
                const VkDescriptorType vkType = ToVkDescriptorType(b.type);
                if (vkType != VK_DESCRIPTOR_TYPE_MAX_ENUM)
                    prog->bindings.push_back({ b.binding, vkType });
            }
            nonConvProgs.emplace_back(nc.dxilSha256, std::move(prog));
        }

        if (!manifest.tables.valid) {
            dp4aPayloadReason_ = "missing_dispatch_tables";
            Log("dp4a_payload \"state\":\"disabled\",\"reason\":\"missing_dispatch_tables\"");
            return;
        }

        // All files verified: commit atomically
        for (auto& [dxilSha, prog] : nonConvProgs)
            overridePrograms_[dxilSha] = std::move(prog);
        for (const auto& v : manifest.variants)
            dotVariants_[v.name] = { v.file, v.rsFile, v.lanes };
        dotSpvShaToLanes_ = std::move(shaToLanes);
        dotTables_ = std::move(manifest.tables);
        fastDotTables_ = std::move(manifest.fastTables);
        llpcDotTables_ = std::move(manifest.llpcTables);
        dp4aDir_ = dir;
        dp4aPayloadReady_ = true;
        dp4aPayloadReason_ = "ok";
        Log("dp4a_payload \"state\":\"ready\",\"dot_spv\":%zu,\"non_conv\":%zu,\"rs\":%zu,\"variants\":%zu",
            dotSpvShaToLanes_.size(), manifest.nonConv.size(), manifest.rootSignatures.size(), dotVariants_.size());
    } catch (...) {
        dp4aPayloadReady_ = false;
        dp4aPayloadReason_ = "exception";
        dotVariants_.clear();
        dotSpvShaToLanes_.clear();
        dotTables_ = {};
        fastDotTables_ = {};
        llpcDotTables_ = {};
        Log("dp4a_payload \"state\":\"disabled\",\"reason\":\"exception\"");
    }
}

bool ProgramSet::TakeLlpcDotTables()
{
    if (!llpcDotTables_.valid) return false;
    dotTables_ = llpcDotTables_;
    fastDotTables_ = {};
    return true;
}

bool ProgramSet::InstallDeltaWarpFromDisk(
    std::string& outReason,
    bool installPrimary7423,
    bool installOtherVariants,
    std::vector<DeltaWarpVariantInstallResult>* outVariantResults)
{
    outReason = "missing_manifest";
    if (outVariantResults)
        outVariantResults->clear();
    try {
        const auto programsDir = MfgKernels::ProgramsDirectory();
        std::filesystem::path deltaDir = programsDir / "vulkan" / "delta_fg";
        std::filesystem::path manifestPath = deltaDir / "manifest.json";
        std::vector<uint8_t> manifestBytes;
        if (!ReadFileBytes(manifestPath, VulkanPolicy::kDeltaManifestMaxBytes, manifestBytes)) {
            deltaDir = programsDir / "delta_fg";
            manifestPath = deltaDir / "manifest.json";
            if (!ReadFileBytes(manifestPath, VulkanPolicy::kDeltaManifestMaxBytes, manifestBytes)) {
                outReason = "missing_manifest";
                return false;
            }
        }

        VulkanPolicy::DeltaWarpManifest manifest;
        if (!VulkanPolicy::ParseDeltaWarpManifestJson(
                std::string_view(reinterpret_cast<const char*>(manifestBytes.data()), manifestBytes.size()),
                manifest)) {
            outReason = "manifest_invalid";
            return false;
        }

        auto installOne = [&](size_t idx, std::string& reasonOut) -> bool {
            const auto& spec = VulkanPolicy::kDeltaWarpVariants[idx];
            const auto& entry = manifest.variants[idx];
            if (!entry.spvValid) {
                reasonOut = "missing_manifest_entry";
                return false;
            }
            std::vector<uint8_t> spvBytes;
            if (!ReadFileBytes(deltaDir / entry.spvFile, 2u * 1024u * 1024u, spvBytes)) {
                reasonOut = "missing_spv";
                return false;
            }
            if (spvBytes.size() != entry.spvBytes || (spvBytes.size() % 4u) != 0u) {
                reasonOut = "spv_size_mismatch";
                return false;
            }
            std::vector<uint32_t> words(spvBytes.size() / 4u);
            memcpy(words.data(), spvBytes.data(), spvBytes.size());
            if (!VulkanPolicy::IsValidSpirvBlob(spvBytes.size(), words[0])) {
                reasonOut = "invalid_spv";
                return false;
            }
            if (Sha256(spvBytes.data(), spvBytes.size()) != entry.spvSha256) {
                reasonOut = "sha256_mismatch";
                return false;
            }

            std::lock_guard lock(mutex_);
            const std::string key(spec.dxilSha256);
            auto rowIt = index_.find(key);
            const auto& set = VulkanPrograms::Installed();
            const bool listed = rowIt != index_.end() && set.Usable() && rowIt->second < set.programs.size();
            // XeFG's own, which it goes in place of, is translated here then
            if (!listed && !CanTranslateDxil()) {
                reasonOut = (idx == 0u) ? "missing_program_7423" : "missing_program";
                return false;
            }
            const auto* asset = listed ? &set.programs[rowIt->second] : nullptr;
            if (asset && (asset->id != spec.program ||
                asset->pushBytes != VulkanPolicy::kDeltaWarpPushConstantBytes)) {
                reasonOut = (idx == 0u) ? "program_7423_mismatch" : "program_mismatch";
                return false;
            }

            auto prog = std::make_unique<Program>();
            prog->sha256 = key;
            prog->spirv = std::move(words);
            prog->pushConstantBytes = VulkanPolicy::kDeltaWarpPushConstantBytes;
            prog->isDeltaWarp = true;
            static constexpr VkDescriptorType types[] = {
                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                VK_DESCRIPTOR_TYPE_SAMPLER,
            };
            if (asset) {
                for (const auto& b : asset->bindingRows)
                    prog->bindings.push_back({b.binding, types[static_cast<size_t>(b.type)]});
            } else {
                for (const auto& b : VulkanDp4aPolicy::InspectSpirvInterface(prog->spirv.data(), prog->spirv.size()).bindings)
                    if (const VkDescriptorType type = ToVkDescriptorType(b.type); type != VK_DESCRIPTOR_TYPE_MAX_ENUM)
                        prog->bindings.push_back({b.binding, type});
            }

            if (auto prev = overridePrograms_.find(key); prev != overridePrograms_.end() && prev->second)
                retiredOverrides_.push_back(std::move(prev->second));
            overridePrograms_[key] = std::move(prog);
            reasonOut = "ok";
            return true;
        };

        bool anyInstalled = false;
        bool primaryInstalled = false;
        std::string primaryReason = "skipped";
        if (installPrimary7423) {
            primaryInstalled = installOne(0u, primaryReason);
            anyInstalled = anyInstalled || primaryInstalled;
            if (outVariantResults) {
                const auto& sp = VulkanPolicy::kDeltaWarpVariants[0u];
                outVariantResults->push_back({ sp.program, sp.model, sp.packed, primaryInstalled, primaryReason });
            }
        }
        if (installOtherVariants) {
            for (size_t i = 1u; i < VulkanPolicy::kDeltaWarpVariants.size(); ++i) {
                std::string r;
                const bool ok = installOne(i, r);
                anyInstalled = anyInstalled || ok;
                if (outVariantResults) {
                    const auto& sp = VulkanPolicy::kDeltaWarpVariants[i];
                    outVariantResults->push_back({ sp.program, sp.model, sp.packed, ok, std::move(r) });
                }
            }
        }
        outReason = installPrimary7423 ? primaryReason : (anyInstalled ? "ok" : "no_variants_installed");
        return installPrimary7423 ? primaryInstalled : anyInstalled;
    } catch (...) {
        outReason = "exception";
        return false;
    }
}

bool ProgramSet::LoadInterfaceShown(Program& to)
{
    try {
        const auto programsDir = MfgKernels::ProgramsDirectory();
        std::vector<uint8_t> bytes;
        if (!ReadFileBytes(programsDir / "vulkan" / "coopmat" / "hud" / "interface_shown.spv", 1024u * 1024u, bytes) &&
            !ReadFileBytes(programsDir / "coopmat" / "hud" / "interface_shown.spv", 1024u * 1024u, bytes))
            return false;
        std::vector<uint32_t> words(bytes.size() / 4u);
        if (words.empty() || bytes.size() % 4u != 0u) return false;
        memcpy(words.data(), bytes.data(), bytes.size());
        if (!VulkanPolicy::IsValidSpirvBlob(bytes.size(), words[0])) return false;
        const auto iface = VulkanDp4aPolicy::InspectSpirvInterface(words.data(), words.size());
        if (!iface.valid || iface.bindings.empty()) return false;
        to = {};
        to.sha256 = Sha256(bytes.data(), bytes.size());
        to.pushConstantBytes = 128u;
        for (const auto& b : iface.bindings) {
            const VkDescriptorType type = ToVkDescriptorType(b.type);
            if (type == VK_DESCRIPTOR_TYPE_MAX_ENUM) return false;
            to.bindings.push_back({b.binding, type});
        }
        to.spirv = std::move(words);
        return true;
    } catch (...) {
        return false;
    }
}

bool ProgramSet::LoadOpticalFromDisk(std::string& outReason)
{
    outReason = "no_program";
    try {
        const auto programsDir = MfgKernels::ProgramsDirectory();
        auto deltaDir = programsDir / "vulkan" / "delta_fg";
        auto manifestPath = deltaDir / "manifest.json";
        std::vector<uint8_t> manifestBytes;
        if (!ReadFileBytes(manifestPath, VulkanPolicy::kDeltaManifestMaxBytes, manifestBytes)) {
            deltaDir = programsDir / "delta_fg";
            manifestPath = deltaDir / "manifest.json";
            if (!ReadFileBytes(manifestPath, VulkanPolicy::kDeltaManifestMaxBytes, manifestBytes)) {
                outReason = "missing_manifest";
                return false;
            }
        }

        VulkanPolicy::OpticalManifestInfo manifest;
        if (!VulkanPolicy::ParseOpticalManifestJson(
                std::string(reinterpret_cast<const char*>(manifestBytes.data()), manifestBytes.size()),
                manifest)) {
            outReason = "manifest_invalid";
            return false;
        }

        OpticalProgramSet loadedSet{};
        loadedSet.gpuVerified = manifest.gpuVerified;

        for (int i = 0; i < 8; ++i) {
            const auto& entry = manifest.shaders[i];
            std::vector<uint8_t> spvBytes;
            if (!ReadFileBytes(deltaDir / entry.spvFile, 2u * 1024u * 1024u, spvBytes)) {
                outReason = "missing_spv";
                return false;
            }
            if (spvBytes.size() != entry.bytes || (spvBytes.size() % 4u) != 0u) {
                outReason = "spv_size_mismatch";
                return false;
            }
            std::vector<uint32_t> words(spvBytes.size() / 4u);
            memcpy(words.data(), spvBytes.data(), spvBytes.size());
            if (!VulkanPolicy::IsValidSpirvBlob(spvBytes.size(), words[0])) {
                outReason = "invalid_spv";
                return false;
            }
            if (Sha256(spvBytes.data(), spvBytes.size()) != entry.spvSha256) {
                outReason = "sha256_mismatch";
                return false;
            }
            const auto iface = VulkanDp4aPolicy::InspectSpirvInterface(words.data(), words.size());
            if (!iface.valid || iface.bindings.size() != entry.bindings.size()) {
                outReason = "spv_interface_mismatch";
                return false;
            }
            Program& prog = loadedSet.shaders[i];
            prog.sha256 = entry.spvSha256;
            prog.spirv = std::move(words);
            prog.pushConstantBytes = entry.pushConstantBytes;
            for (const auto& b : iface.bindings) {
                const VkDescriptorType vkType = ToVkDescriptorType(b.type);
                if (vkType == VK_DESCRIPTOR_TYPE_MAX_ENUM) {
                    outReason = "spv_descriptor_type";
                    return false;
                }
                prog.bindings.push_back({b.binding, vkType});
            }
        }

        // Optional: without them only what needs them stays off
        const auto optional = [&](const VulkanPolicy::OpticalShaderManifestEntry* entries, uint32_t count, Program* programs) {
            for (uint32_t i = 0; i < count; ++i) {
                const auto& entry = entries[i];
                std::vector<uint8_t> spvBytes;
                if (!ReadFileBytes(deltaDir / entry.spvFile, 2u * 1024u * 1024u, spvBytes) ||
                    spvBytes.size() != entry.bytes || (spvBytes.size() % 4u) != 0u)
                    return false;
                std::vector<uint32_t> words(spvBytes.size() / 4u);
                memcpy(words.data(), spvBytes.data(), spvBytes.size());
                if (!VulkanPolicy::IsValidSpirvBlob(spvBytes.size(), words[0]) ||
                    Sha256(spvBytes.data(), spvBytes.size()) != entry.spvSha256)
                    return false;
                const auto iface = VulkanDp4aPolicy::InspectSpirvInterface(words.data(), words.size());
                if (!iface.valid || iface.bindings.size() != entry.bindings.size())
                    return false;
                Program& prog = programs[i];
                prog.sha256 = entry.spvSha256;
                prog.spirv = std::move(words);
                prog.pushConstantBytes = entry.pushConstantBytes;
                for (const auto& b : iface.bindings) {
                    const VkDescriptorType vkType = ToVkDescriptorType(b.type);
                    if (vkType == VK_DESCRIPTOR_TYPE_MAX_ENUM)
                        return false;
                    prog.bindings.push_back({b.binding, vkType});
                }
            }
            return true;
        };
        if (manifest.hasColumnShaders)
            loadedSet.columnsLoaded = optional(manifest.columnShaders, 3u, loadedSet.columnShaders);
        if (manifest.hasSharpHudShaders)
            loadedSet.sharpHudLoaded = optional(manifest.sharpHudShaders, VulkanPolicy::kSharpHudShaders, loadedSet.sharpHudShaders);
        if (manifest.hasModeShaders)
            loadedSet.modesLoaded = optional(manifest.modeShaders, VulkanPolicy::kModeShaders, loadedSet.modeShaders);
        if (manifest.hasModel16Shaders)
            loadedSet.model16Loaded = optional(manifest.model16Shaders, VulkanPolicy::kModel16Shaders, loadedSet.model16Shaders);
        std::array<Program, VulkanPolicy::kTurnShaders> turned{};
        if (manifest.hasTurnShaders && optional(manifest.turnShaders, VulkanPolicy::kTurnShaders, turned.data())) {
            // Each one with the program that it goes in place of
            const auto give = [&](Program* programs, const char* const* names, uint32_t count) {
                for (uint32_t i = 0; i < count; ++i)
                    for (uint32_t k = 0; k < VulkanPolicy::kTurnShaders; ++k)
                        if (VulkanPolicy::TurnsFor(VulkanPolicy::kTurnShaderNames[k], names[i]))
                            programs[i].turned = std::make_shared<const Program>(turned[k]);
            };
            give(loadedSet.shaders, VulkanPolicy::kOpticalShaderNames, 8u);
            give(loadedSet.sharpHudShaders, VulkanPolicy::kSharpHudShaderNames, VulkanPolicy::kSharpHudShaders);
            give(loadedSet.modeShaders, VulkanPolicy::kModeShaderNames, VulkanPolicy::kModeShaders);
            give(loadedSet.model16Shaders, VulkanPolicy::kModel16ShaderNames, VulkanPolicy::kModel16Shaders);
            loadedSet.turnsLoaded = true;
        }
        std::array<Program, VulkanPolicy::kStraightShaders> straight{};
        if (manifest.hasStraightShaders && optional(manifest.straightShaders, VulkanPolicy::kStraightShaders, straight.data())) {
            const auto give = [&](Program* programs, const char* const* names, uint32_t count) {
                for (uint32_t i = 0; i < count; ++i)
                    if (const uint32_t k = VulkanPolicy::StraightFor(names[i]); k < VulkanPolicy::kStraightShaders)
                        programs[i].straight = std::make_shared<const Program>(straight[k]);
            };
            give(loadedSet.sharpHudShaders, VulkanPolicy::kSharpHudShaderNames, VulkanPolicy::kSharpHudShaders);
            give(loadedSet.modeShaders, VulkanPolicy::kModeShaderNames, VulkanPolicy::kModeShaders);
            give(loadedSet.model16Shaders, VulkanPolicy::kModel16ShaderNames, VulkanPolicy::kModel16Shaders);
        }

        loadedSet.loaded = true;
        {
            std::lock_guard lock(mutex_);
            opticalPrograms_ = std::move(loadedSet);
        }
        outReason = "ok";
        return true;
    } catch (...) {
        outReason = "exception";
        return false;
    }
}

bool ProgramSet::RemoveOverride(const std::string& dxilSha)
{
    std::lock_guard lock(mutex_);
    auto it = overridePrograms_.find(dxilSha);
    if (it == overridePrograms_.end())
        return false;
    if (it->second)
        retiredOverrides_.push_back(std::move(it->second));
    overridePrograms_.erase(it);
    return true;
}

bool ProgramSet::FindDotKernelLanes(const std::string& spvSha256, uint32_t& outLanes)
{
    std::lock_guard lock(mutex_);
    auto it = dotSpvShaToLanes_.find(spvSha256);
    if (it == dotSpvShaToLanes_.end()) return false;
    outLanes = it->second;
    return true;
}

bool ProgramSet::ReadDotVariant(const std::string& variantName, std::vector<uint32_t>& outSpv,
                                std::vector<uint8_t>& outRs, uint32_t& outLanes)
{
    outSpv.clear();
    outRs.clear();
    outLanes = 0;
    DotVariantEntry entry;
    std::filesystem::path dir;
    {
        std::lock_guard lock(mutex_);
        if (!dp4aPayloadReady_) return false;
        auto it = dotVariants_.find(variantName);
        if (it == dotVariants_.end()) return false;
        entry = it->second;
        dir = dp4aDir_;
    }
    std::vector<uint8_t> spvBytes;
    if (!ReadFileBytes(dir / entry.spvFile, 8u * 1024u * 1024u, spvBytes) ||
        !VulkanDp4aPolicy::IsRawSpirvBytecode(spvBytes.data(), spvBytes.size()))
        return false;
    if (!ReadFileBytes(dir / entry.rsFile, 64u * 1024u, outRs) ||
        !VulkanDp4aPolicy::IsDxbcBlob(outRs.data(), outRs.size())) {
        outRs.clear();
        return false;
    }
    outSpv.resize(spvBytes.size() / 4u);
    memcpy(outSpv.data(), spvBytes.data(), spvBytes.size());
    outLanes = entry.lanes;
    return true;
}


const Program* ProgramSet::LoadRow(size_t rowIdx, const std::string& key)
{
    if (auto it = loaded_.find(key); it != loaded_.end()) return it->second.get();
    const auto& programs = VulkanPrograms::Installed().programs;
    if (rowIdx >= programs.size()) return nullptr;
    const auto& asset = programs[rowIdx];
    std::unique_ptr<Program> program;
    const auto bytes = VulkanPrograms::ReadModule(asset, &sha256_util::Compute);
    if (bytes.empty() || bytes.size() % 4) {
        Log("program set: program %u (%.16s) failed verification (%zu bytes)", asset.id, key.c_str(), bytes.size());
    } else {
        program = std::make_unique<Program>();
        program->sha256 = key;
        program->spirv.resize(bytes.size() / 4);
        memcpy(program->spirv.data(), bytes.data(), bytes.size());
        if (fuseDots_) {
            const size_t fused = FuseDotAccumulate(program->spirv);
            if (fused > 0)
                Log("program set: program %u fused %zu dot+add pairs", asset.id, fused);
        }
        program->pushConstantBytes = asset.pushBytes;
        static constexpr VkDescriptorType types[] = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                                                     VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLER};
        for (const auto& b : asset.bindingRows)
            program->bindings.push_back({b.binding, types[static_cast<size_t>(b.type)]});
    }
    const Program* result = program.get();
    loaded_.emplace(key, std::move(program));
    return result;
}

const Program* ProgramSet::Find(const std::string& requested)
{
    std::lock_guard lock(mutex_);
    // Resolve local SPIR-V overrides (e.g. replacements\splat_motion_aware*.spv keyed by Intel's native hash)
    // BEFORE remapping through index_, so payloads shipping MFG-Unlocker's row 7434 (6c9bf4b5) do not bypass them.
    if (!overridePrograms_.empty()) {
        const std::string ovKey = ResolveProgramHash(overridePrograms_, requested, dynamicAliases_);
        if (auto ov = overridePrograms_.find(ovKey); ov != overridePrograms_.end() && ov->second)
            return ov->second.get();
    }
    const std::string sha256 = ResolveProgramHash(index_, requested, dynamicAliases_);
    auto row = index_.find(sha256);
    if (row == index_.end()) return nullptr;
    return LoadRow(row->second, sha256);
}

const Program* ProgramSet::FindForRoot(const std::string& requested, const RootLayout& root)
{
    std::lock_guard lock(mutex_);
    if (!overridePrograms_.empty()) {
        const std::string ovKey = ResolveProgramHash(overridePrograms_, requested, dynamicAliases_);
        if (auto ov = overridePrograms_.find(ovKey); ov != overridePrograms_.end() && ov->second &&
            MatchesRootLayout(*ov->second, root))
            return ov->second.get();
    }
    const std::string sha256 = ResolveProgramHash(index_, requested, dynamicAliases_);
    auto row = index_.find(sha256);
    if (row == index_.end()) return nullptr;
    const Program* direct = LoadRow(row->second, sha256);
    if (direct && MatchesRootLayout(*direct, root))
        return direct;

    // Descriptor compatibility cannot establish shader identity. Never substitute
    // a neighbouring program: different computations often share a root layout.
    return nullptr;
}

const Program* ProgramSet::Translated(const std::string& sha256, const void* dxil, size_t bytes, const RootLayout& root)
{
    if (!CanTranslateDxil()) return nullptr;
    std::lock_guard lock(mutex_);
    auto known = translated_.find(sha256);
    if (known == translated_.end()) {
        std::string error;
        std::unique_ptr<Program> program;
        LARGE_INTEGER frequency{}, from{}, to{};
        QueryPerformanceFrequency(&frequency);
        QueryPerformanceCounter(&from);
        try {
            program = TranslateDxil(sha256, dxil, bytes, root, error);
        } catch (...) {
            error = "out of memory";
        }
        QueryPerformanceCounter(&to);
        if (program) {
            const size_t fused = fuseDots_ ? FuseDotAccumulate(program->spirv) : 0;
            const size_t count = translations_.fetch_add(1, std::memory_order_relaxed) + 1;
            Log("translated \"dxil\":\"%.16s\",\"bytes\":%zu,\"spirv\":%zu,\"bindings\":%zu,\"constants\":%u,\"fused\":%zu,\"ms\":%.1f,\"count\":%zu", sha256.c_str(), bytes,
                program->spirv.size() * 4, program->bindings.size(), program->pushConstantBytes, fused, double(to.QuadPart - from.QuadPart) * 1000.0 / double(frequency.QuadPart), count);
        } else {
            Log("not translated \"dxil\":\"%.16s\",\"bytes\":%zu: %s", sha256.c_str(), bytes, error.c_str());
        }
        known = translated_.emplace(sha256, std::move(program)).first;
    }
    return known->second && MatchesRootLayout(*known->second, root) ? known->second.get() : nullptr;
}

const Program* ProgramSet::FindStockForRoot(const std::string& requested, const RootLayout& root)
{
    std::lock_guard lock(mutex_);
    const std::string sha256 = ResolveProgramHash(index_, requested, dynamicAliases_);
    auto row = index_.find(sha256);
    if (row == index_.end()) return nullptr;
    const Program* direct = LoadRow(row->second, sha256);
    if (direct && MatchesRootLayout(*direct, root))
        return direct;
    return nullptr;
}

namespace {
std::mutex gMissingMutex;
std::set<std::string> gMissing;
std::atomic<uint64_t> gMissingCount{0};
} // namespace

void NoteMissingProgram(const std::string& sha256, const void*, size_t bytes)
{
    ++gMissingCount;
    std::lock_guard lock(gMissingMutex);
    if (gMissing.insert(sha256).second)
        Log("missing SPIR-V translation for DXIL %s (%zu bytes) - failing CreateComputePipelineState", sha256.c_str(), bytes);
}

size_t EmbeddedProgramCount(HMODULE) noexcept { return VulkanPrograms::Installed().programs.size(); }
uint64_t MissingProgramCount() noexcept { return gMissingCount.load(); }

} // namespace xvk
