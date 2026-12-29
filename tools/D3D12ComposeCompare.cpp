// Standalone D3D12 check of W1d (D3D12 OpticalCompose). Every scene runs both routes, recorded as the mod records them:
//   old: the warp stores u1..u4, a composition reads them back;
//   new: motion map, warp without u1..u4, composition that samples the frames itself. For model 16 a map of the optical flow before that.
// Compared: u0 (what the network reads), the final image, quads against per-pixel, what each route must
// not write, a guard zone behind the maps, and the debug layer's errors.
// Reference: the committed W1b warp and DeltaCompose.hlsl built with -DSTORED (CI), or XeFG's own shaders (--orig-dir). With --warps-dir also
// for the rest of XeFG's ten warps, each against DeltaWarp.hlsl built for it, which tools/VkWarpCompare.cpp holds against XeFG's.
//
// Build (MSVC x64):
//   cl /nologo /std:c++20 /EHsc /O2 /W3 /I src tools\D3D12ComposeCompare.cpp /link d3d12.lib dxgi.lib /out:D3D12ComposeCompare.exe

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include "Hdr16.cpp"
#include "MfgPort/Dp4aFastKernels.h"
#include "MfgPort/KernelCreate.h"
#include "MfgPort/NetworkPortPolicy.h"
#include "MfgPort/OpticalD3d12Policy.h"

#include <Windows.h>
#include <d3d12.h>
#include <dxgi1_4.h>
#include <wrl/client.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <random>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using Microsoft::WRL::ComPtr;
namespace fs = std::filesystem;

// What src/Hdr16.cpp needs of the mod's log
void Log::Write(std::string_view level, std::string_view message) { std::printf("[%.*s] %.*s\n", int(level.size()), level.data(), int(message.size()), message.data()); }
bool Log::IsEnabled() noexcept { return true; }

namespace
{

constexpr uint32_t kGuardSentinel = 0xDEADBEEFu;
constexpr uint32_t kGuardBytes = 4096u;
constexpr auto kRead = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
constexpr auto kWrite = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
constexpr uint32_t kUavSentinel = 0x3FF003FFu; // distinctive RGB10A2 pattern

void CheckHr(HRESULT hr, const char* what)
{
    if (FAILED(hr))
    {
        std::fprintf(stderr, "ERROR: %s failed (HRESULT 0x%08X)\n", what, static_cast<unsigned>(hr));
        std::exit(2);
    }
}

std::vector<uint8_t> ReadFileBytes(const fs::path& path)
{
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in)
    {
        std::fprintf(stderr, "ERROR: cannot open %s\n", path.string().c_str());
        std::exit(2);
    }
    const auto sz = in.tellg();
    if (sz <= 0)
    {
        std::fprintf(stderr, "ERROR: empty file %s\n", path.string().c_str());
        std::exit(2);
    }
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    in.seekg(0, std::ios::beg);
    if (!in.read(reinterpret_cast<char*>(buf.data()), sz))
    {
        std::fprintf(stderr, "ERROR: read failed on %s\n", path.string().c_str());
        std::exit(2);
    }
    return buf;
}

uint32_t FloatBits(float f)
{
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return u;
}

uint32_t DrainDebugErrors(ID3D12InfoQueue* iq)
{
    if (!iq) return 0;
    uint32_t errs = 0;
    const UINT64 count = iq->GetNumStoredMessages();
    for (UINT64 i = 0; i < count; ++i)
    {
        SIZE_T len = 0;
        iq->GetMessage(i, nullptr, &len);
        if (len == 0) continue;
        std::vector<uint8_t> buf(len);
        auto* msg = reinterpret_cast<D3D12_MESSAGE*>(buf.data());
        if (SUCCEEDED(iq->GetMessage(i, msg, &len)))
        {
            if (msg->Severity == D3D12_MESSAGE_SEVERITY_CORRUPTION ||
                msg->Severity == D3D12_MESSAGE_SEVERITY_ERROR)
            {
                std::fprintf(stderr, "D3D12 DEBUG ERROR [%d]: %s\n", int(msg->ID), msg->pDescription);
                ++errs;
            }
        }
    }
    iq->ClearStoredMessages();
    return errs;
}

D3D12_STATIC_SAMPLER_DESC MakeStaticSampler()
{
    D3D12_STATIC_SAMPLER_DESC smp{};
    smp.Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
    smp.AddressU = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    smp.AddressV = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    smp.AddressW = D3D12_TEXTURE_ADDRESS_MODE_WRAP;
    smp.MipLODBias = 0.0f;
    smp.MaxAnisotropy = 16;
    smp.ComparisonFunc = D3D12_COMPARISON_FUNC_LESS_EQUAL;
    smp.BorderColor = D3D12_STATIC_BORDER_COLOR_OPAQUE_WHITE;
    smp.MinLOD = 0.0f;
    smp.MaxLOD = D3D12_FLOAT32_MAX;
    smp.ShaderRegister = 0;
    smp.RegisterSpace = 0;
    smp.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    return smp;
}

ComPtr<ID3D12RootSignature> CreateWarpRootSig(ID3D12Device* device)
{
    D3D12_DESCRIPTOR_RANGE1 r0[2]{};
    r0[0] = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0, 0, D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    r0[1] = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 8, 0, D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    D3D12_DESCRIPTOR_RANGE1 r9 = { D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 0, 0, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };

    D3D12_DESCRIPTOR_RANGE1 r1 = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 2, 0, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    D3D12_DESCRIPTOR_RANGE1 r2 = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 3, 0, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    D3D12_DESCRIPTOR_RANGE1 r3 = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 4, 0, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    D3D12_DESCRIPTOR_RANGE1 r4 = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 5, 0, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };

    D3D12_DESCRIPTOR_RANGE1 r5[5]{};
    r5[0] = { D3D12_DESCRIPTOR_RANGE_TYPE_CBV, 1, 1, 0, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    r5[1] = { D3D12_DESCRIPTOR_RANGE_TYPE_CBV, 1, 2, 0, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    r5[2] = { D3D12_DESCRIPTOR_RANGE_TYPE_CBV, 1, 3, 0, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    r5[3] = { D3D12_DESCRIPTOR_RANGE_TYPE_CBV, 1, 4, 0, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    r5[4] = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 6, 0, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };

    D3D12_ROOT_PARAMETER1 params[11]{};
    params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; params[0].DescriptorTable = { 2, r0 };
    params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; params[1].DescriptorTable = { 1, &r1 };
    params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; params[2].DescriptorTable = { 1, &r2 };
    params[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; params[3].DescriptorTable = { 1, &r3 };
    params[4].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; params[4].DescriptorTable = { 1, &r4 };
    params[5].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; params[5].DescriptorTable = { 5, r5 };
    params[6].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; params[6].Descriptor = { 6, 0, D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE };
    params[7].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; params[7].Descriptor = { 10, 0, D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE };
    params[8].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; params[8].Descriptor = { 11, 0, D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE };
    params[9].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; params[9].DescriptorTable = { 1, &r9 };
    params[10].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; params[10].Descriptor = { 17, 0, D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE };

    D3D12_STATIC_SAMPLER_DESC smp = MakeStaticSampler();
    D3D12_VERSIONED_ROOT_SIGNATURE_DESC rsDesc{};
    rsDesc.Version = D3D_ROOT_SIGNATURE_VERSION_1_1;
    rsDesc.Desc_1_1 = { 11, params, 1, &smp, D3D12_ROOT_SIGNATURE_FLAG_NONE };

    ComPtr<ID3DBlob> sigBlob, errBlob;
    CheckHr(D3D12SerializeVersionedRootSignature(&rsDesc, &sigBlob, &errBlob), "SerializeWarpRootSig");
    ComPtr<ID3D12RootSignature> rs;
    CheckHr(device->CreateRootSignature(0, sigBlob->GetBufferPointer(), sigBlob->GetBufferSize(), IID_PPV_ARGS(&rs)), "CreateWarpRootSig");
    return rs;
}

ComPtr<ID3D12RootSignature> CreateComposeRootSig(ID3D12Device* device)
{
    D3D12_DESCRIPTOR_RANGE1 r0  = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 5, 0, 0, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    D3D12_DESCRIPTOR_RANGE1 r1  = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 3, 5, 0, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    D3D12_DESCRIPTOR_RANGE1 r2  = { D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 0, 0, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    D3D12_DESCRIPTOR_RANGE1 r3  = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 8, 0, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    D3D12_DESCRIPTOR_RANGE1 r4  = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 9, 0, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    D3D12_DESCRIPTOR_RANGE1 r5  = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 10, 0, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    D3D12_DESCRIPTOR_RANGE1 r6  = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 11, 0, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    D3D12_DESCRIPTOR_RANGE1 r7  = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 12, 0, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    D3D12_DESCRIPTOR_RANGE1 r9  = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 20, 0, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    D3D12_DESCRIPTOR_RANGE1 r10 = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 21, 0, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    D3D12_DESCRIPTOR_RANGE1 r11 = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 29, 0, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    D3D12_DESCRIPTOR_RANGE1 r12 = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 31, 0, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, 4 };

    D3D12_ROOT_PARAMETER1 params[16]{};
    auto setTbl = [&](int idx, const D3D12_DESCRIPTOR_RANGE1* r) {
        params[idx].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        params[idx].DescriptorTable = { 1, r };
    };
    setTbl(0, &r0); setTbl(1, &r1); setTbl(2, &r2); setTbl(3, &r3);
    setTbl(4, &r4); setTbl(5, &r5); setTbl(6, &r6); setTbl(7, &r7);
    setTbl(9, &r9); setTbl(10, &r10); setTbl(11, &r11); setTbl(12, &r12);
    params[8].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; params[8].Descriptor = { 17, 0, D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE };
    params[13].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; params[13].Descriptor = { 0, 0, D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE };
    params[14].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; params[14].Descriptor = { 10, 0, D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE };
    params[15].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; params[15].Descriptor = { 11, 0, D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE };

    D3D12_STATIC_SAMPLER_DESC smp = MakeStaticSampler();
    D3D12_VERSIONED_ROOT_SIGNATURE_DESC rsDesc{};
    rsDesc.Version = D3D_ROOT_SIGNATURE_VERSION_1_1;
    rsDesc.Desc_1_1 = { 16, params, 1, &smp, D3D12_ROOT_SIGNATURE_FLAG_NONE };

    ComPtr<ID3DBlob> sigBlob, errBlob;
    CheckHr(D3D12SerializeVersionedRootSignature(&rsDesc, &sigBlob, &errBlob), "SerializeComposeRootSig");
    ComPtr<ID3D12RootSignature> rs;
    CheckHr(device->CreateRootSignature(0, sigBlob->GetBufferPointer(), sigBlob->GetBufferSize(), IID_PPV_ARGS(&rs)), "CreateComposeRootSig");
    return rs;
}

ComPtr<ID3D12RootSignature> CreateSplatRootSig(ID3D12Device* device)
{
    D3D12_DESCRIPTOR_RANGE1 r0 = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0, 0, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    D3D12_DESCRIPTOR_RANGE1 r1 = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 1, 0, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    D3D12_ROOT_PARAMETER1 params[4]{};
    params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; params[0].DescriptorTable = { 1, &r0 };
    params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; params[1].DescriptorTable = { 1, &r1 };
    params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;  params[2].Constants = { 0, 0, 12 };
    params[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;              params[3].Descriptor = { 12, 0, D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE };
    D3D12_VERSIONED_ROOT_SIGNATURE_DESC rsDesc{};
    rsDesc.Version = D3D_ROOT_SIGNATURE_VERSION_1_1;
    rsDesc.Desc_1_1 = { 4, params, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE };
    ComPtr<ID3DBlob> sigBlob, errBlob;
    CheckHr(D3D12SerializeVersionedRootSignature(&rsDesc, &sigBlob, &errBlob), "SerializeSplatRootSig");
    ComPtr<ID3D12RootSignature> rs;
    CheckHr(device->CreateRootSignature(0, sigBlob->GetBufferPointer(), sigBlob->GetBufferSize(), IID_PPV_ARGS(&rs)), "CreateSplatRootSig");
    return rs;
}

ComPtr<ID3D12RootSignature> CreateWarp2RootSig(ID3D12Device* device)
{
    D3D12_DESCRIPTOR_RANGE1 r0[2]{};
    r0[0] = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0, 0, D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    r0[1] = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 8, 0, D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    D3D12_DESCRIPTOR_RANGE1 r1 = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 2, 0, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    D3D12_DESCRIPTOR_RANGE1 r2 = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 3, 0, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    D3D12_DESCRIPTOR_RANGE1 r3 = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 4, 0, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    D3D12_DESCRIPTOR_RANGE1 r4 = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 5, 0, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    D3D12_DESCRIPTOR_RANGE1 r5[5]{};
    for (UINT i = 0; i < 4; ++i)
        r5[i] = { D3D12_DESCRIPTOR_RANGE_TYPE_CBV, 1, 1 + i, 0, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    r5[4] = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 6, 0, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };

    D3D12_ROOT_PARAMETER1 params[21]{};
    params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; params[0].DescriptorTable = { 2, r0 };
    params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; params[1].DescriptorTable = { 1, &r1 };
    params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; params[2].DescriptorTable = { 1, &r2 };
    params[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; params[3].DescriptorTable = { 1, &r3 };
    params[4].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; params[4].DescriptorTable = { 1, &r4 };
    params[5].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; params[5].DescriptorTable = { 5, r5 };
    params[6].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; params[6].Descriptor = { 6, 0, D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE };
    params[7].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; params[7].Descriptor = { 10, 0, D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE };
    params[8].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; params[8].Descriptor = { 11, 0, D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE };
    for (UINT i = 0; i < 12; ++i)
    {
        params[9 + i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
        params[9 + i].Descriptor = { 12 + i, 0, D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE };
    }
    D3D12_STATIC_SAMPLER_DESC smp = MakeStaticSampler();
    D3D12_VERSIONED_ROOT_SIGNATURE_DESC rsDesc{};
    rsDesc.Version = D3D_ROOT_SIGNATURE_VERSION_1_1;
    rsDesc.Desc_1_1 = { 21, params, 1, &smp, D3D12_ROOT_SIGNATURE_FLAG_NONE };
    ComPtr<ID3DBlob> sigBlob, errBlob;
    CheckHr(D3D12SerializeVersionedRootSignature(&rsDesc, &sigBlob, &errBlob), "SerializeWarp2RootSig");
    ComPtr<ID3D12RootSignature> rs;
    CheckHr(device->CreateRootSignature(0, sigBlob->GetBufferPointer(), sigBlob->GetBufferSize(), IID_PPV_ARGS(&rs)), "CreateWarp2RootSig");
    return rs;
}

ComPtr<ID3D12RootSignature> CreateCompose2RootSig(ID3D12Device* device)
{
    D3D12_DESCRIPTOR_RANGE1 r0  = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 5, 0, 0, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    D3D12_DESCRIPTOR_RANGE1 r1  = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 3, 5, 0, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    D3D12_DESCRIPTOR_RANGE1 r2  = { D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 0, 0, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    D3D12_DESCRIPTOR_RANGE1 r3  = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 8, 0, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    D3D12_DESCRIPTOR_RANGE1 r4  = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 9, 0, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    D3D12_DESCRIPTOR_RANGE1 r5  = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 10, 0, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    D3D12_DESCRIPTOR_RANGE1 r6  = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 11, 0, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    D3D12_DESCRIPTOR_RANGE1 r7  = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 12, 0, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    D3D12_DESCRIPTOR_RANGE1 r9  = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 20, 0, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    D3D12_DESCRIPTOR_RANGE1 r10 = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 21, 0, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    D3D12_DESCRIPTOR_RANGE1 r11 = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 29, 0, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    D3D12_DESCRIPTOR_RANGE1 r12 = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 31, 0, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, 4 };
    D3D12_ROOT_PARAMETER1 params[22]{};
    auto setTbl = [&](int idx, const D3D12_DESCRIPTOR_RANGE1* r) {
        params[idx].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        params[idx].DescriptorTable = { 1, r };
    };
    setTbl(0, &r0); setTbl(1, &r1); setTbl(2, &r2); setTbl(3, &r3);
    setTbl(4, &r4); setTbl(5, &r5); setTbl(6, &r6); setTbl(7, &r7);
    setTbl(9, &r9); setTbl(10, &r10); setTbl(11, &r11); setTbl(12, &r12);
    params[8].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; params[8].Descriptor = { 17, 0, D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE };
    params[13].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; params[13].Descriptor = { 0, 0, D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE };
    params[14].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; params[14].Descriptor = { 10, 0, D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE };
    params[15].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; params[15].Descriptor = { 11, 0, D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE };
    for (UINT i = 0; i < 6; ++i)
    {
        params[16 + i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
        params[16 + i].Descriptor = { 12 + i, 0, D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE };
    }
    D3D12_STATIC_SAMPLER_DESC smp = MakeStaticSampler();
    D3D12_VERSIONED_ROOT_SIGNATURE_DESC rsDesc{};
    rsDesc.Version = D3D_ROOT_SIGNATURE_VERSION_1_1;
    rsDesc.Desc_1_1 = { 22, params, 1, &smp, D3D12_ROOT_SIGNATURE_FLAG_NONE };
    ComPtr<ID3DBlob> sigBlob, errBlob;
    CheckHr(D3D12SerializeVersionedRootSignature(&rsDesc, &sigBlob, &errBlob), "SerializeCompose2RootSig");
    ComPtr<ID3D12RootSignature> rs;
    CheckHr(device->CreateRootSignature(0, sigBlob->GetBufferPointer(), sigBlob->GetBufferSize(), IID_PPV_ARGS(&rs)), "CreateCompose2RootSig");
    return rs;
}

struct DeviceCtx
{
    ComPtr<ID3D12Device> device;
    ComPtr<ID3D12InfoQueue> infoQueue;
    ComPtr<ID3D12CommandQueue> queue;
    ComPtr<ID3D12CommandAllocator> alloc;
    ComPtr<ID3D12GraphicsCommandList> list;
    ComPtr<ID3D12Fence> fence;
    ComPtr<ID3D12CommandSignature> dispatchSig;
    HANDLE fenceEvent = nullptr;
    uint64_t fenceVal = 0;
    std::string adapterName;

    void Init(bool useWarp)
    {
        ComPtr<ID3D12Debug> debug;
        if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&debug))) && debug)
        {
            debug->EnableDebugLayer();
            std::printf("D3D12 debug layer: enabled\n");
        }

        ComPtr<IDXGIFactory4> factory;
        CheckHr(CreateDXGIFactory1(IID_PPV_ARGS(&factory)), "CreateDXGIFactory1");
        ComPtr<IDXGIAdapter1> adapter;
        if (useWarp)
        {
            ComPtr<IDXGIAdapter> warp;
            CheckHr(factory->EnumWarpAdapter(IID_PPV_ARGS(&warp)), "EnumWarpAdapter");
            CheckHr(warp.As(&adapter), "AdapterAs1");
        }
        else
        {
            for (UINT i = 0; factory->EnumAdapters1(i, &adapter) != DXGI_ERROR_NOT_FOUND; ++i)
            {
                DXGI_ADAPTER_DESC1 desc{};
                adapter->GetDesc1(&desc);
                if ((desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) == 0)
                    break;
                adapter.Reset();
            }
            if (!adapter)
            {
                std::fprintf(stderr, "ERROR: no hardware adapter found\n");
                std::exit(2);
            }
        }

        DXGI_ADAPTER_DESC1 desc{};
        adapter->GetDesc1(&desc);
        char nameBuf[256]{};
        WideCharToMultiByte(CP_UTF8, 0, desc.Description, -1, nameBuf, sizeof(nameBuf), nullptr, nullptr);
        adapterName = nameBuf;
        std::printf("Adapter: %s (Vendor=0x%04X Device=0x%04X)\n", adapterName.c_str(), desc.VendorId, desc.DeviceId);

        CheckHr(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device)), "D3D12CreateDevice");
        (void)device.As(&infoQueue);

        D3D12_FEATURE_DATA_SHADER_MODEL sm{ D3D_SHADER_MODEL_6_4 };
        CheckHr(device->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof(sm)), "CheckFeatureSupport(SM 6.4)");
        if (sm.HighestShaderModel < D3D_SHADER_MODEL_6_4)
        {
            std::fprintf(stderr, "ERROR: shader model 0x%x < 6.4\n", unsigned(sm.HighestShaderModel));
            std::exit(2);
        }

        D3D12_COMMAND_QUEUE_DESC qd{};
        qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
        CheckHr(device->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue)), "CreateCommandQueue");
        CheckHr(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&alloc)), "CreateCommandAllocator");
        CheckHr(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc.Get(), nullptr, IID_PPV_ARGS(&list)), "CreateCommandList");
        CheckHr(list->Close(), "CloseInitialList");
        CheckHr(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)), "CreateFence");
        fenceEvent = CreateEventW(nullptr, FALSE, FALSE, nullptr);

        D3D12_INDIRECT_ARGUMENT_DESC arg{};
        arg.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH;
        D3D12_COMMAND_SIGNATURE_DESC sigDesc{};
        sigDesc.ByteStride = sizeof(D3D12_DISPATCH_ARGUMENTS);
        sigDesc.NumArgumentDescs = 1;
        sigDesc.pArgumentDescs = &arg;
        CheckHr(device->CreateCommandSignature(&sigDesc, nullptr, IID_PPV_ARGS(&dispatchSig)), "CreateCommandSignature");
    }

    void ResetList()
    {
        CheckHr(alloc->Reset(), "AllocReset");
        CheckHr(list->Reset(alloc.Get(), nullptr), "ListReset");
    }

    void SubmitAndWait()
    {
        CheckHr(list->Close(), "ListClose");
        ID3D12CommandList* cls[] = { list.Get() };
        queue->ExecuteCommandLists(1, cls);
        ++fenceVal;
        CheckHr(queue->Signal(fence.Get(), fenceVal), "FenceSignal");
        if (fence->GetCompletedValue() < fenceVal)
        {
            CheckHr(fence->SetEventOnCompletion(fenceVal, fenceEvent), "FenceEvent");
            WaitForSingleObject(fenceEvent, INFINITE);
        }
    }

    ComPtr<ID3D12Resource> CreateBuffer(uint64_t bytes, D3D12_HEAP_TYPE heap, D3D12_RESOURCE_FLAGS flags, D3D12_RESOURCE_STATES initState)
    {
        D3D12_HEAP_PROPERTIES hp{};
        hp.Type = heap;
        D3D12_RESOURCE_DESC rd{};
        rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        rd.Width = bytes;
        rd.Height = 1;
        rd.DepthOrArraySize = 1;
        rd.MipLevels = 1;
        rd.Format = DXGI_FORMAT_UNKNOWN;
        rd.SampleDesc.Count = 1;
        rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        rd.Flags = flags;
        ComPtr<ID3D12Resource> res;
        CheckHr(device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, initState, nullptr, IID_PPV_ARGS(&res)), "CreateBuffer");
        return res;
    }

    ComPtr<ID3D12Resource> CreateTex2D(uint32_t w, uint32_t h, DXGI_FORMAT fmt, D3D12_RESOURCE_FLAGS flags, D3D12_RESOURCE_STATES initState)
    {
        D3D12_HEAP_PROPERTIES hp{};
        hp.Type = D3D12_HEAP_TYPE_DEFAULT;
        D3D12_RESOURCE_DESC rd{};
        rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        rd.Width = w;
        rd.Height = h;
        rd.DepthOrArraySize = 1;
        rd.MipLevels = 1;
        rd.Format = fmt;
        rd.SampleDesc.Count = 1;
        rd.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
        rd.Flags = flags;
        ComPtr<ID3D12Resource> res;
        CheckHr(device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, initState, nullptr, IID_PPV_ARGS(&res)), "CreateTex2D");
        return res;
    }

    void UploadBuffer(ID3D12Resource* dst, const void* data, uint64_t bytes, D3D12_RESOURCE_STATES afterState)
    {
        auto staging = CreateBuffer(bytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
        void* p = nullptr;
        CheckHr(staging->Map(0, nullptr, &p), "MapUpload");
        std::memcpy(p, data, static_cast<size_t>(bytes));
        staging->Unmap(0, nullptr);
        ResetList();
        list->CopyBufferRegion(dst, 0, staging.Get(), 0, bytes);
        if (afterState != D3D12_RESOURCE_STATE_COPY_DEST)
        {
            D3D12_RESOURCE_BARRIER b{};
            b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            b.Transition = { dst, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COPY_DEST, afterState };
            list->ResourceBarrier(1, &b);
        }
        SubmitAndWait();
    }

    std::vector<uint8_t> ReadbackBuffer(ID3D12Resource* src, uint64_t bytes, D3D12_RESOURCE_STATES curState)
    {
        auto rb = CreateBuffer(bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
        ResetList();
        if (curState != D3D12_RESOURCE_STATE_COPY_SOURCE)
        {
            D3D12_RESOURCE_BARRIER b{};
            b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            b.Transition = { src, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, curState, D3D12_RESOURCE_STATE_COPY_SOURCE };
            list->ResourceBarrier(1, &b);
        }
        list->CopyBufferRegion(rb.Get(), 0, src, 0, bytes);
        if (curState != D3D12_RESOURCE_STATE_COPY_SOURCE)
        {
            D3D12_RESOURCE_BARRIER b{};
            b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            b.Transition = { src, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COPY_SOURCE, curState };
            list->ResourceBarrier(1, &b);
        }
        SubmitAndWait();
        std::vector<uint8_t> out(static_cast<size_t>(bytes));
        void* p = nullptr;
        CheckHr(rb->Map(0, nullptr, &p), "MapReadback");
        std::memcpy(out.data(), p, static_cast<size_t>(bytes));
        rb->Unmap(0, nullptr);
        return out;
    }

    void UploadTex2D(ID3D12Resource* dst, uint32_t w, uint32_t h, uint32_t bpp, const void* pixels, D3D12_RESOURCE_STATES afterState)
    {
        D3D12_RESOURCE_DESC rd = dst->GetDesc();
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{};
        UINT numRows = 0;
        UINT64 rowSize = 0, totalBytes = 0;
        device->GetCopyableFootprints(&rd, 0, 1, 0, &fp, &numRows, &rowSize, &totalBytes);
        auto staging = CreateBuffer(totalBytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
        uint8_t* p = nullptr;
        CheckHr(staging->Map(0, nullptr, reinterpret_cast<void**>(&p)), "MapTexUpload");
        const auto* src = static_cast<const uint8_t*>(pixels);
        for (uint32_t y = 0; y < h; ++y)
            std::memcpy(p + fp.Offset + y * fp.Footprint.RowPitch, src + y * w * bpp, w * bpp);
        staging->Unmap(0, nullptr);
        ResetList();
        D3D12_TEXTURE_COPY_LOCATION dstLoc{ dst, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, { 0 } };
        D3D12_TEXTURE_COPY_LOCATION srcLoc{ staging.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, { fp } };
        list->CopyTextureRegion(&dstLoc, 0, 0, 0, &srcLoc, nullptr);
        if (afterState != D3D12_RESOURCE_STATE_COPY_DEST)
        {
            D3D12_RESOURCE_BARRIER b{};
            b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            b.Transition = { dst, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COPY_DEST, afterState };
            list->ResourceBarrier(1, &b);
        }
        SubmitAndWait();
    }

    std::vector<uint8_t> ReadbackTex2D(ID3D12Resource* src, uint32_t w, uint32_t h, uint32_t bpp, D3D12_RESOURCE_STATES curState)
    {
        D3D12_RESOURCE_DESC rd = src->GetDesc();
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{};
        UINT numRows = 0;
        UINT64 rowSize = 0, totalBytes = 0;
        device->GetCopyableFootprints(&rd, 0, 1, 0, &fp, &numRows, &rowSize, &totalBytes);
        auto rb = CreateBuffer(totalBytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
        ResetList();
        if (curState != D3D12_RESOURCE_STATE_COPY_SOURCE)
        {
            D3D12_RESOURCE_BARRIER b{};
            b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            b.Transition = { src, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, curState, D3D12_RESOURCE_STATE_COPY_SOURCE };
            list->ResourceBarrier(1, &b);
        }
        D3D12_TEXTURE_COPY_LOCATION dstLoc{ rb.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, { fp } };
        D3D12_TEXTURE_COPY_LOCATION srcLoc{ src, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, { 0 } };
        list->CopyTextureRegion(&dstLoc, 0, 0, 0, &srcLoc, nullptr);
        if (curState != D3D12_RESOURCE_STATE_COPY_SOURCE)
        {
            D3D12_RESOURCE_BARRIER b{};
            b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            b.Transition = { src, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COPY_SOURCE, curState };
            list->ResourceBarrier(1, &b);
        }
        SubmitAndWait();
        std::vector<uint8_t> out(static_cast<size_t>(w) * h * bpp);
        const uint8_t* p = nullptr;
        CheckHr(rb->Map(0, nullptr, reinterpret_cast<void**>(const_cast<uint8_t**>(&p))), "MapTexReadback");
        for (uint32_t y = 0; y < h; ++y)
            std::memcpy(out.data() + y * w * bpp, p + fp.Offset + y * fp.Footprint.RowPitch, w * bpp);
        rb->Unmap(0, nullptr);
        return out;
    }
};

struct W1dPsos
{
    ComPtr<ID3D12RootSignature> warpRs;
    ComPtr<ID3D12RootSignature> composeRs;
    ComPtr<ID3D12RootSignature> flowRs;
    ComPtr<ID3D12PipelineState> motionMap;
    ComPtr<ID3D12PipelineState> motionMapNormal;
    ComPtr<ID3D12PipelineState> motionMapFull;
    ComPtr<ID3D12PipelineState> flowMap;
    ComPtr<ID3D12PipelineState> warpMap;
    ComPtr<ID3D12PipelineState> warpMapHdr;
    ComPtr<ID3D12PipelineState> warpMap16;
    ComPtr<ID3D12PipelineState> warpMap16Hdr;
    ComPtr<ID3D12PipelineState> composeMap;
    ComPtr<ID3D12PipelineState> composeQuads;

    // As src/MfgPort/OpticalD3d12.cpp chooses them
    ID3D12PipelineState* MapFor(const OpticalD3d12Policy::WarpKind& kind) const
    {
        return (kind.fullMotion ? motionMapFull : kind.normalDepth ? motionMapNormal : motionMap).Get();
    }
    ID3D12PipelineState* WarpFor(const OpticalD3d12Policy::WarpKind& kind, bool hdr) const
    {
        return kind.model16 ? (hdr ? warpMap16Hdr : warpMap16).Get() : (hdr ? warpMapHdr : warpMap).Get();
    }
};

ComPtr<ID3D12PipelineState> CreateCheckedPso(DeviceCtx& ctx, ID3D12RootSignature* rs, const std::vector<uint8_t>& dxil, const char* name)
{
    // Verify with explicit root signature
    D3D12_COMPUTE_PIPELINE_STATE_DESC desc{};
    desc.pRootSignature = rs;
    desc.CS = { dxil.data(), dxil.size() };
    ComPtr<ID3D12PipelineState> pso;
    CheckHr(ctx.device->CreateComputePipelineState(&desc, IID_PPV_ARGS(&pso)), name);

    // Also verify embedded RTS0 with pRootSignature = nullptr
    D3D12_COMPUTE_PIPELINE_STATE_DESC descEmbedded{};
    descEmbedded.pRootSignature = nullptr;
    descEmbedded.CS = { dxil.data(), dxil.size() };
    ComPtr<ID3D12PipelineState> psoEmbedded;
    CheckHr(ctx.device->CreateComputePipelineState(&descEmbedded, IID_PPV_ARGS(&psoEmbedded)), name);

    if (DrainDebugErrors(ctx.infoQueue.Get()) != 0)
    {
        std::fprintf(stderr, "ERROR: D3D12 debug errors creating PSO %s\n", name);
        std::exit(1);
    }
    return pso;
}

W1dPsos LoadW1dPsos(DeviceCtx& ctx, const fs::path& dir)
{
    W1dPsos p;
    p.warpRs = CreateWarpRootSig(ctx.device.Get());
    p.composeRs = CreateComposeRootSig(ctx.device.Get());
    const auto flowDxil = ReadFileBytes(dir / "D12FlowMap.dxil");
    CheckHr(ctx.device->CreateRootSignature(0, flowDxil.data(), flowDxil.size(), IID_PPV_ARGS(&p.flowRs)), "CreateFlowMapRootSig");
    p.flowMap = CreateCheckedPso(ctx, p.flowRs.Get(), flowDxil, "D12FlowMap");
    const auto load = [&](ComPtr<ID3D12PipelineState>& pso, const ComPtr<ID3D12RootSignature>& rs, const std::string& name) {
        pso = CreateCheckedPso(ctx, rs.Get(), ReadFileBytes(dir / (name + ".dxil")), name.c_str());
    };
    load(p.motionMap, p.warpRs, "D12MotionMap");
    load(p.motionMapNormal, p.warpRs, "D12MotionMapNormal");
    load(p.motionMapFull, p.warpRs, "D12MotionMapFull");
    load(p.warpMap, p.warpRs, "D12WarpMap");
    load(p.warpMapHdr, p.warpRs, "D12WarpMapHdr");
    load(p.warpMap16, p.warpRs, "D12WarpMap16");
    load(p.warpMap16Hdr, p.warpRs, "D12WarpMap16Hdr");
    load(p.composeMap, p.composeRs, "D12ComposeMap");
    load(p.composeQuads, p.composeRs, "D12ComposeQuads");
    std::printf("PASS: 10 W1d PSOs created cleanly (0 debug errors)\n");
    return p;
}

uint16_t FloatToHalf(float f)
{
    const uint32_t x = FloatBits(f);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t exp = int32_t((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0)
    {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant = (mant | 0x800000u) >> (1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x1000u) >> 13));
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | ((uint32_t(exp) << 10) + ((mant + 0x1000u) >> 13))); // rounding up may reach the next exponent
}

uint32_t PackColor(float r, float g, float b, float a, bool rgb10)
{
    auto q = [](float v, float top) { return static_cast<uint32_t>(std::lround(std::clamp(v, 0.0f, 1.0f) * top)); };
    if (!rgb10) return q(r, 255.0f) | (q(g, 255.0f) << 8) | (q(b, 255.0f) << 16) | (q(a, 255.0f) << 24);
    return q(r, 1023.0f) | (q(g, 1023.0f) << 10) | (q(b, 1023.0f) << 20) | (q(a, 3.0f) << 30);
}

uint32_t PackRgb10A2(float r, float g, float b, float a) { return PackColor(r, g, b, a, true); }

struct Diff
{
    uint32_t maxDiff = 0;
    uint64_t different = 0;
    uint64_t atLeast2 = 0;
    uint64_t total = 0;
    double Percent(uint64_t n) const { return 100.0 * double(n) / double(std::max<uint64_t>(1, total)); }
};

Diff Compare(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b, bool rgb10)
{
    Diff d{};
    d.total = a.size();
    if (a.size() != b.size())
    {
        d.maxDiff = ~0u;
        return d;
    }
    for (size_t i = 0; i < a.size(); ++i)
    {
        if (a[i] == b[i]) continue;
        uint32_t m = 0;
        for (uint32_t shift = 0; shift < 32u; shift += rgb10 ? 10u : 8u)
        {
            const uint32_t mask = rgb10 ? 0x3FFu : 0xFFu;
            const int32_t x = int32_t((a[i] >> shift) & mask), y = int32_t((b[i] >> shift) & mask);
            m = std::max(m, uint32_t(std::abs(x - y)));
        }
        ++d.different;
        if (m >= 2u) ++d.atLeast2;
        d.maxDiff = std::max(d.maxDiff, m);
    }
    return d;
}

struct Scene
{
    const char* name;
    uint32_t seed, W, H, mW, mH, hdr;
    float t, holes, amp, jitX, jitY;
    uint32_t hudMode, debugMark;
};

// Same scenes as tools/VkComposeCompare.cpp, plus sizes that are not a multiple of the thread groups.
constexpr Scene kScenes[] = {
    {"sdr_t50",       101, 320, 180, 160, 90, 0, 0.5f,        0.03f, 1.0f,  0.20f, -0.20f, 0, 0},
    {"sdr_t25",       102, 320, 180, 160, 90, 0, 0.25f,       0.03f, 1.0f,  0.10f,  0.15f, 0, 0},
    {"sdr_t33_hud1",  103, 320, 180, 160, 90, 0, 1.0f / 3.0f, 0.04f, 1.2f, -0.20f,  0.20f, 1, 0},
    {"sdr_t67",       104, 320, 180, 160, 90, 0, 2.0f / 3.0f, 0.04f, 1.2f,  0.20f, -0.20f, 0, 0},
    {"sdr_t75",       105, 320, 180, 160, 90, 0, 0.75f,       0.05f, 1.5f, -0.15f, -0.10f, 0, 0},
    {"large_mv",      106, 320, 180, 160, 90, 0, 0.5f,        0.05f, 6.0f,  0.0f,   0.0f,  0, 0},
    {"hdr_t25",       107, 320, 180, 160, 90, 1, 0.25f,       0.03f, 1.0f,  0.20f, -0.15f, 0, 0},
    {"hdr_t75_holes", 108, 320, 180, 160, 90, 1, 0.75f,       0.15f, 2.0f, -0.20f,  0.20f, 0, 0},
    {"zero_mv",       109, 320, 180, 160, 90, 0, 0.5f,        0.00f, 0.0f,  0.0f,   0.0f,  0, 0},
    {"hud_mode2",     110, 320, 180, 160, 90, 0, 0.5f,        0.03f, 1.0f,  0.10f, -0.10f, 2, 0},
    {"hud_mode3",     111, 320, 180, 160, 90, 0, 0.5f,        0.03f, 1.0f,  0.10f, -0.10f, 3, 0},
    {"hud_mode4",     112, 320, 180, 160, 90, 0, 0.5f,        0.03f, 1.0f,  0.10f, -0.10f, 4, 0},
    {"hud_mode5",     113, 320, 180, 160, 90, 0, 0.5f,        0.03f, 1.0f,  0.10f, -0.10f, 5, 0},
    {"debug_mark",    114, 320, 180, 160, 90, 0, 0.5f,        0.03f, 1.0f,  0.10f, -0.10f, 0, 1},
    {"odd_mv",        115, 322, 182, 65,  37, 0, 0.5f,        0.03f, 1.0f,  0.10f, -0.10f, 0, 0},
    {"odd_mv_hdr",    116, 326, 186, 163, 93, 1, 0.5f,        0.03f, 1.0f,  0.10f, -0.10f, 0, 0},
    {"odd_size",      117, 321, 181, 107, 61, 0, 0.5f,        0.03f, 1.0f,  0.10f, -0.10f, 0, 0},
    {"odd_size_hdr",  118, 1367, 769, 683, 385, 1, 0.25f,     0.03f, 2.0f,  0.10f, -0.10f, 0, 0},
    {"ratio_15",      203, 960, 540, 640, 360, 0, 0.5f,       0.03f, 3.0f,  0.0f,   0.0f,  0, 0}, // pixels right between two motion vectors
    {"res_1080p",     201, 1920, 1080, 480, 270, 0, 0.5f,     0.03f, 1.0f,  0.10f, -0.10f, 0, 0},
    {"res_1080p_mv",  202, 1920, 1080, 1920, 1080, 1, 0.75f,  0.03f, 1.0f, -0.10f,  0.10f, 0, 0},
};

// For each of XeFG's other warps. The ones for motion vectors of the output's size leave the size of the vectors and the jitter out, and
// the ones for 8-bit outputs HDR
constexpr Scene kKindScenes[] = {
    {"still",         301, 320, 180, 160, 90, 0, 0.5f,        0.00f, 0.0f,  0.0f,   0.0f,  0, 0},
    {"sdr_t25",       302, 320, 180, 160, 90, 0, 0.25f,       0.03f, 1.0f,  0.10f,  0.15f, 0, 0},
    {"sdr_t67_hud1",  303, 326, 186, 163, 93, 0, 2.0f / 3.0f, 0.04f, 1.2f,  0.20f, -0.20f, 1, 0},
    {"large_mv",      304, 320, 180, 160, 90, 0, 0.5f,        0.05f, 6.0f,  0.0f,   0.0f,  0, 0},
    {"hdr_t75_holes", 305, 320, 180, 160, 90, 1, 0.75f,       0.15f, 2.0f, -0.20f,  0.20f, 0, 0},
    {"hud_mode4",     306, 320, 180, 160, 90, 0, 0.5f,        0.03f, 1.0f,  0.10f, -0.10f, 4, 0},
    {"odd_size",      307, 321, 181, 107, 61, 0, 0.5f,        0.03f, 1.0f,  0.10f, -0.10f, 0, 0},
    {"ratio_15",      308, 960, 540, 640, 360, 0, 1.0f / 6.0f, 0.03f, 3.0f,  0.0f,  0.0f,  0, 0},
};

// What the new route is compared with.
struct Reference
{
    OpticalD3d12Policy::WarpKind kind{};
    ComPtr<ID3D12RootSignature> warpRs, composeRs;
    ComPtr<ID3D12PipelineState> warp, compose;
    bool stock = false; // XeFG's own shaders (--orig-dir): the composition takes 18 root constants
};

ComPtr<ID3D12PipelineState> CreatePso(DeviceCtx& ctx, ID3D12RootSignature* rs, const std::vector<uint8_t>& dxil, const char* name)
{
    D3D12_COMPUTE_PIPELINE_STATE_DESC d{};
    d.pRootSignature = rs;
    d.CS = { dxil.data(), dxil.size() };
    ComPtr<ID3D12PipelineState> pso;
    CheckHr(ctx.device->CreateComputePipelineState(&d, IID_PPV_ARGS(&pso)), name);
    return pso;
}

Reference LoadReference(DeviceCtx& ctx, const W1dPsos& psos, const fs::path& warpOld, const fs::path& refCompose, const fs::path& origDir)
{
    Reference r;
    r.kind = OpticalD3d12Policy::FindWarpKind(7423u);
    const auto takeWarp = [&](const std::vector<uint8_t>& dxil, const char* name) {
        CheckHr(ctx.device->CreateRootSignature(0, dxil.data(), dxil.size(), IID_PPV_ARGS(&r.warpRs)), "WarpRootSig");
        r.warp = CreatePso(ctx, r.warpRs.Get(), dxil, name);
    };
    if (!origDir.empty())
    {
        std::vector<uint8_t> warp, compose;
        for (const auto& e : fs::directory_iterator(origDir))
        {
            if (!e.is_regular_file()) continue;
            if (e.file_size() == 42068u) warp = ReadFileBytes(e.path());
            if (e.file_size() == 6108u) compose = ReadFileBytes(e.path());
        }
        if (warp.empty() || compose.empty())
        {
            std::fprintf(stderr, "ERROR: --orig-dir needs the 42068 B warp and the 6108 B composition\n");
            std::exit(2);
        }
        CheckHr(ctx.device->CreateRootSignature(0, compose.data(), compose.size(), IID_PPV_ARGS(&r.composeRs)), "StockComposeRootSig");
        takeWarp(warp, "stock warp");
        r.compose = CreatePso(ctx, r.composeRs.Get(), compose, "stock composition");
        r.stock = true;
        return r;
    }
    takeWarp(ReadFileBytes(warpOld), "DeltaWarp4d0dee8a");
    r.composeRs = psos.composeRs;
    r.compose = CreatePso(ctx, r.composeRs.Get(), ReadFileBytes(refCompose), "RefCompose");
    return r;
}

Reference LoadKindReference(DeviceCtx& ctx, const W1dPsos& psos, const OpticalD3d12Policy::WarpKind& kind, const fs::path& warpsDir, const fs::path& refCompose)
{
    Reference r;
    r.kind = kind;
    const auto dxil = ReadFileBytes(warpsDir / (std::string("DeltaWarp") + kind.sha256 + ".dxil"));
    CheckHr(ctx.device->CreateRootSignature(0, dxil.data(), dxil.size(), IID_PPV_ARGS(&r.warpRs)), "WarpRootSig");
    r.warp = CreatePso(ctx, r.warpRs.Get(), dxil, kind.sha256);
    r.composeRs = psos.composeRs;
    r.compose = CreatePso(ctx, r.composeRs.Get(), ReadFileBytes(refCompose), "the composition of stored warps");
    return r;
}

std::vector<uint32_t> AsWords(const std::vector<uint8_t>& bytes)
{
    std::vector<uint32_t> out(bytes.size() / 4u);
    std::memcpy(out.data(), bytes.data(), out.size() * 4u);
    return out;
}

// One scene, both routes, each recorded as src/MfgPort/OpticalD3d12.cpp records it: map, new warp and old warp in one
// list, with the group counts written after recording.
bool RunScene(DeviceCtx& ctx, const W1dPsos& psos, const Reference& ref, const Scene& sc)
{
    std::mt19937 rng(sc.seed);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f), u11(-1.0f, 1.0f);
    const auto& kind = ref.kind;
    const uint32_t W = sc.W, H = sc.H, mW = kind.fullMotion ? W : sc.mW, mH = kind.fullMotion ? H : sc.mH;
    const uint32_t fW = std::max(4u, W / 4u), fH = std::max(4u, H / 4u);
    const uint32_t nW = (W + 1u) / 2u, nH = (H + 1u) / 2u;
    const uint32_t hdr = kind.packed ? 0u : sc.hdr;
    const int images = kind.packed ? 3 : 4; // that the warp stores
    const bool rgb10 = !kind.packed;
    const DXGI_FORMAT color = rgb10 ? DXGI_FORMAT_R10G10B10A2_UNORM : DXGI_FORMAT_R8G8B8A8_UNORM;

    // Inputs
    std::vector<uint32_t> flow(size_t(fW) * fH * 2u);
    for (uint32_t y = 0; y < fH; ++y)
        for (uint32_t x = 0; x < fW; ++x)
        {
            const float fa = sc.amp * 1.5f * std::sin(float(x) * 0.1f), fb = sc.amp * 0.7f * std::cos(float(y) * 0.13f);
            const size_t i = (size_t(y) * fW + x) * 2u;
            flow[i] = uint32_t(FloatToHalf(-fa)) | (uint32_t(FloatToHalf(fb)) << 16);
            flow[i + 1] = uint32_t(FloatToHalf(fa)) | (uint32_t(FloatToHalf(-fb)) << 16);
        }
    // Model 16: the flow moved to the time of the frame, in cells. On some of them nothing lands
    std::vector<uint32_t> moved(kind.model16 ? size_t(fW) * fH * 2u : 0u);
    if (kind.model16)
        for (uint32_t i = 0; i < fW * fH; ++i)
        {
            const float x = float(i % fW), y = float(i / fW);
            if (u01(rng) < 0.4f) continue;
            const uint32_t key = 0x80000000u | (uint32_t(u01(rng) * 32767.0f) << 16);
            moved[i] = key | FloatToHalf(sc.amp * 0.6f * std::sin(x * 0.1f + y * 0.05f));
            moved[size_t(fW) * fH + i] = u01(rng) < 0.02f ? 0u : (key | FloatToHalf(sc.amp * 0.3f * std::cos(y * 0.13f)));
        }
    const size_t plane = size_t(mW) * mH;
    std::vector<uint32_t> proj(plane * 2u);
    for (uint32_t y = 0; y < mH; ++y)
        for (uint32_t x = 0; x < mW; ++x)
        {
            const size_t i = size_t(y) * mW + x;
            const uint32_t dep = (sc.seed & 1u)
                ? uint32_t(std::floor(u01(rng) * 40.0f)) * 800u
                : uint32_t((1.0f - (0.2f + 0.6f * (0.5f + 0.5f * std::sin(float(x) * 0.09f + float(y) * 0.02f)))) * 32767.0f);
            const uint32_t pr = 0x80000000u | ((dep & 0x7FFFu) << 16);
            const bool hole = u01(rng) < sc.holes;
            proj[i] = hole ? 0u : (pr | FloatToHalf(sc.amp * 0.01f * std::sin(float(x) * 0.05f + float(y) * 0.03f)));
            proj[plane + i] = hole ? 0u : (pr | FloatToHalf(sc.amp * 0.006f * std::cos(float(y) * 0.07f)));
            if (u01(rng) < 0.01f) proj[plane + i] = 0u;
        }
    std::vector<int8_t> weights(1280u);
    for (auto& v : weights)
    {
        const float sum = u01(rng) + u01(rng) + u01(rng);
        v = static_cast<int8_t>(std::clamp((sum - 1.5f) * 70.0f, -127.0f, 127.0f));
    }
    std::vector<float> scale(16), bias(16), d19(20), d20(20), depth(plane), noise(32u * 32u);
    for (size_t i = 0; i < 16; ++i) { scale[i] = 0.002f * (0.7f + 0.6f * u01(rng)); bias[i] = 20.0f + 20.0f * u01(rng); }
    std::vector<uint32_t> d18(80);
    for (auto& v : d18) v = rng();
    for (size_t i = 0; i < 20; ++i) { d19[i] = 0.002f * u11(rng); d20[i] = u11(rng) * 0.5f; }
    std::vector<uint32_t> frameA(size_t(W) * H), frameB(size_t(W) * H), ui(size_t(W) * H);
    for (size_t i = 0; i < frameA.size(); ++i)
    {
        const float r0 = u01(rng), g0 = u01(rng), b0 = u01(rng), r1 = u01(rng), g1 = u01(rng), b1 = u01(rng);
        frameA[i] = PackColor(r0, g0, b0, 1.0f, rgb10);
        frameB[i] = PackColor(r1, g1, b1, 1.0f, rgb10);
        const float r2 = u01(rng), g2 = u01(rng), b2 = u01(rng), a2 = u01(rng);
        ui[i] = PackColor(r2, g2, b2, a2, rgb10);
    }
    std::vector<uint16_t> mv(plane * 2u);
    for (auto& v : mv) v = FloatToHalf(u11(rng) * 0.02f * sc.amp);
    for (auto& v : depth) v = u01(rng);
    for (auto& v : noise) v = u01(rng);
    std::vector<uint32_t> net(size_t(nW) * nH * 4u);
    for (auto& v : net) v = rng();

    auto makeTex = [&](uint32_t w, uint32_t h, DXGI_FORMAT fmt, uint32_t bpp, const void* data) {
        auto t = ctx.CreateTex2D(w, h, fmt, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
        ctx.UploadTex2D(t.Get(), w, h, bpp, data, kRead);
        return t;
    };
    auto makeBuf = [&](const void* data, size_t bytes, bool uav) {
        auto b = ctx.CreateBuffer(bytes, D3D12_HEAP_TYPE_DEFAULT,
            uav ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
        ctx.UploadBuffer(b.Get(), data, bytes, uav ? kWrite : kRead);
        return b;
    };
    auto tA = makeTex(W, H, color, 4, frameA.data());
    auto tB = makeTex(W, H, color, 4, frameB.data());
    auto tUi = makeTex(W, H, color, 4, ui.data());
    auto tMv = makeTex(mW, mH, DXGI_FORMAT_R16G16_FLOAT, 4, mv.data());
    auto tDepth = makeTex(mW, mH, DXGI_FORMAT_R32_FLOAT, 4, depth.data());
    auto tNoise = makeTex(32, 32, DXGI_FORMAT_R32_FLOAT, 4, noise.data());
    auto tNet = makeTex(nW, nH, DXGI_FORMAT_R32G32B32A32_UINT, 16, net.data());
    auto bFlow = makeBuf(flow.data(), flow.size() * 4u, false);
    auto bProj = makeBuf(proj.data(), proj.size() * 4u, false);
    ComPtr<ID3D12Resource> bMoved;
    if (kind.model16) bMoved = makeBuf(moved.data(), moved.size() * 4u, false);
    auto b18 = makeBuf(d18.data(), 320u, false);
    auto b19 = makeBuf(d19.data(), 80u, false);
    auto b20 = makeBuf(d20.data(), 80u, false);

    // Maps, filled with a marker and followed by a guard zone of it
    const uint64_t map0Bytes = OpticalD3d12Policy::OpticalMap0Bytes(mW, mH);
    const uint64_t map1Bytes = OpticalD3d12Policy::OpticalMap1Bytes(mW, mH);
    const std::vector<uint32_t> mark(static_cast<size_t>((map1Bytes + kGuardBytes) / 4u), kGuardSentinel);
    auto map0 = makeBuf(mark.data(), static_cast<size_t>(map0Bytes + kGuardBytes), true);
    auto map1 = makeBuf(mark.data(), static_cast<size_t>(map1Bytes + kGuardBytes), true);
    const uint64_t flowMapBytes = OpticalD3d12Policy::FlowMapBytes(fW, fH);
    const std::vector<uint32_t> flowMark(static_cast<size_t>((flowMapBytes + kGuardBytes) / 4u), kGuardSentinel);
    auto flowMap = makeBuf(flowMark.data(), flowMark.size() * 4u, true);

    // Outputs: one set for the old route, one for the new
    const std::vector<uint32_t> pixMark(size_t(W) * H, kUavSentinel);
    ComPtr<ID3D12Resource> u0[2], u14[2][4], out[3];
    for (int s = 0; s < 2; ++s)
    {
        u0[s] = ctx.CreateTex2D(nW, nH, DXGI_FORMAT_R32G32B32A32_UINT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, kWrite);
        for (auto& t : u14[s])
        {
            t = ctx.CreateTex2D(W, H, color, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
            ctx.UploadTex2D(t.Get(), W, H, 4, pixMark.data(), kWrite);
        }
    }
    for (auto& t : out)
        t = ctx.CreateTex2D(W, H, color, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, kWrite);

    uint32_t w[51]{};
    w[2] = W; w[3] = H; w[6] = W; w[7] = H; w[8] = W; w[9] = H;
    w[10] = FloatBits(1.0f / float(W)); w[11] = FloatBits(1.0f / float(H));
    w[12] = mW; w[13] = mH; w[16] = mW; w[17] = mH;
    w[18] = FloatBits(1.0f / float(mW)); w[19] = FloatBits(1.0f / float(mH));
    w[20] = FloatBits(1.0f); w[21] = FloatBits(1.0f);
    w[22] = FloatBits(sc.jitX); w[23] = FloatBits(sc.jitY);
    w[26] = FloatBits(float(W)); w[27] = FloatBits(float(H));
    w[28] = nW; w[29] = nH; w[30] = nW; w[31] = nH;
    w[36] = fW; w[37] = fH; w[38] = W; w[39] = H;
    w[42] = w[44] = FloatBits(1.0f / float(W)); w[43] = w[45] = FloatBits(1.0f / float(H));
    w[46] = fW;
    if (kind.model16) { w[47] = hdr; w[49] = FloatBits(sc.t); w[50] = FloatBits(4.0f); }
    else { w[47] = FloatBits(4.0f); w[48] = hdr; w[49] = kind.fullMotion ? sc.seed & 1u : 0u; w[50] = FloatBits(sc.t); }
    uint32_t n[51]; // as the passes of the mod take them
    OpticalD3d12Policy::NormalizeWarpWords(kind, w, n);
    uint32_t c[18]{};
    c[12] = W; c[13] = H; c[14] = sc.hudMode; c[15] = sc.debugMark;

    // Upload: 0 weights, 1280 scale, 1536 bias, 1792 map CBV, 2048 warp CBV, 2304 composition CBV, 2560 group counts, 2816 flow map CBV
    auto upload = ctx.CreateBuffer(4096, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
    uint8_t* up = nullptr;
    CheckHr(upload->Map(0, nullptr, reinterpret_cast<void**>(&up)), "MapUpload");
    std::memset(up, 0, 4096);
    std::memcpy(up, weights.data(), 1280);
    std::memcpy(up + 1280, scale.data(), 64);
    std::memcpy(up + 1536, bias.data(), 64);
    uint32_t cb[64]{};
    OpticalD3d12Policy::PackD3d12MotionMapCbv(n, cb);
    std::memcpy(up + 1792, cb, 256);
    OpticalD3d12Policy::PackD3d12WarpMapCbv(n, cb, kind.model16);
    std::memcpy(up + 2048, cb, 256);
    OpticalD3d12Policy::PackD3d12ComposeMapCbv(c, n, cb, kind.model16);
    std::memcpy(up + 2304, cb, 256);
    OpticalD3d12Policy::PackD3d12FlowMapCbv(n, cb);
    std::memcpy(up + 2816, cb, 256);
    const D3D12_GPU_VIRTUAL_ADDRESS upVa = upload->GetGPUVirtualAddress();

    // Descriptors of a set: 0 t0, 1 t8, 2 u0, 3-6 u1..u4, 7-10 t2..t5, 11-14 b1..b4, 15 t6 | composition: 16 net,
    // 17-20 stored warps, 21-23 t5..t7, 24-26 outputs, 27-31 t8..t12. Of model 16 there's t9 after t8, and the rest is one further
    constexpr UINT kSet = 40;
    const auto place = [&](UINT s, UINT i) { return s * kSet + i + (kind.model16 && i >= 2u ? 1u : 0u); };
    D3D12_DESCRIPTOR_HEAP_DESC hd{};
    hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    hd.NumDescriptors = 2u * kSet;
    hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    ComPtr<ID3D12DescriptorHeap> heap;
    CheckHr(ctx.device->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&heap)), "CreateDescriptorHeap");
    const UINT inc = ctx.device->GetDescriptorHandleIncrementSize(hd.Type);
    const auto cpu0 = heap->GetCPUDescriptorHandleForHeapStart();
    const auto gpu0 = heap->GetGPUDescriptorHandleForHeapStart();
    auto bufferView = [&](ID3D12Resource* r, size_t bytes, UINT stride, D3D12_CPU_DESCRIPTOR_HANDLE at) {
        D3D12_SHADER_RESOURCE_VIEW_DESC d{};
        d.Format = stride ? DXGI_FORMAT_UNKNOWN : DXGI_FORMAT_R32_TYPELESS;
        d.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
        d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        d.Buffer.NumElements = static_cast<UINT>(bytes / (stride ? stride : 4u));
        d.Buffer.StructureByteStride = stride;
        d.Buffer.Flags = stride ? D3D12_BUFFER_SRV_FLAG_NONE : D3D12_BUFFER_SRV_FLAG_RAW;
        ctx.device->CreateShaderResourceView(r, &d, at);
    };
    for (UINT s = 0; s < 2; ++s)
    {
        auto at = [&](UINT i) { D3D12_CPU_DESCRIPTOR_HANDLE h = cpu0; h.ptr += SIZE_T(place(s, i)) * inc; return h; };
        auto srv = [&](ID3D12Resource* r, UINT i) { ctx.device->CreateShaderResourceView(r, nullptr, at(i)); };
        bufferView(bFlow.Get(), flow.size() * 4u, 0, at(0));
        bufferView(bProj.Get(), proj.size() * 4u, 0, at(1));
        if (kind.model16)
        {
            D3D12_CPU_DESCRIPTOR_HANDLE t9 = at(1);
            t9.ptr += inc;
            bufferView(bMoved.Get(), moved.size() * 4u, 0, t9);
        }
        D3D12_UNORDERED_ACCESS_VIEW_DESC ud{};
        ud.Format = DXGI_FORMAT_R32G32B32A32_UINT;
        ud.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
        ud.Texture2DArray.ArraySize = 1;
        ctx.device->CreateUnorderedAccessView(u0[s].Get(), nullptr, &ud, at(2));
        for (UINT i = 0; i < 4; ++i)
        {
            ctx.device->CreateUnorderedAccessView(u14[s][i].Get(), nullptr, nullptr, at(3 + i));
            srv(u14[s][i].Get(), 17 + i);
        }
        srv(tA.Get(), 7); srv(tB.Get(), 8); srv(tMv.Get(), 9); srv(tDepth.Get(), 10); srv(tNoise.Get(), 15);
        const std::pair<uint64_t, UINT> cbvs[4] = { {0, 1280}, {0, 1280}, {1280, 256}, {1536, 256} };
        for (UINT i = 0; i < 4; ++i)
        {
            const D3D12_CONSTANT_BUFFER_VIEW_DESC cd{ upVa + cbvs[i].first, cbvs[i].second };
            ctx.device->CreateConstantBufferView(&cd, at(11 + i));
        }
        srv(tNet.Get(), 16);
        bufferView(b18.Get(), 320, 16, at(21));
        bufferView(b19.Get(), 80, 16, at(22));
        bufferView(b20.Get(), 80, 16, at(23));
        for (UINT i = 0; i < 3; ++i) ctx.device->CreateUnorderedAccessView(out[i].Get(), nullptr, nullptr, at(24 + i));
        srv(tUi.Get(), 27); srv(tUi.Get(), 28); srv(tUi.Get(), 29); srv(tA.Get(), 30); srv(tB.Get(), 31);
    }

    uint32_t gxMap = 0, gyMap = 0, gxQuad = 0, gyQuad = 0;
    const uint32_t gxComp = (W + 7u) / 8u, gyComp = (H + 7u) / 8u;
    VulkanPolicy::OpticalMotionMapGroups(mW, mH, gxMap, gyMap);
    VulkanPolicy::OpticalComposeQuadGroups(gxComp, gyComp, gxQuad, gyQuad);
    const D3D12_DISPATCH_ARGUMENTS mapArgs{ gxMap, gyMap, 1 }, warpArgs{ (w[28] + 7u) / 8u, (w[29] + 15u) / 16u, 1 }, none{ 0, 0, 0 };
    const bool quads = VulkanPolicy::OpticalComposeQuadAllowed(c[14], c[15], W, H, /*anySize=*/true);

    auto* list = ctx.list.Get();
    auto gpu = [&](UINT s, UINT i) { D3D12_GPU_DESCRIPTOR_HANDLE h = gpu0; h.ptr += UINT64(place(s, i)) * inc; return h; };
    auto uavBarrier = [&](std::initializer_list<ID3D12Resource*> rs) {
        std::vector<D3D12_RESOURCE_BARRIER> b(rs.size());
        size_t n = 0;
        for (auto* r : rs) { b[n].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV; b[n++].UAV.pResource = r; }
        list->ResourceBarrier(static_cast<UINT>(n), b.data());
    };
    auto begin = [&] {
        ctx.ResetList();
        ID3D12DescriptorHeap* heaps[] = { heap.Get() };
        list->SetDescriptorHeaps(1, heaps);
    };
    auto flowMapTo = [&](D3D12_RESOURCE_STATES from, D3D12_RESOURCE_STATES to) {
        if (!kind.model16) return;
        D3D12_RESOURCE_BARRIER b{};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition = { flowMap.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, from, to };
        list->ResourceBarrier(1, &b);
    };
    const D3D12_GPU_VIRTUAL_ADDRESS flowVa = (kind.model16 ? flowMap : bFlow)->GetGPUVirtualAddress();
    auto recordWarps = [&](UINT s) {
        auto tables = [&] {
            list->SetComputeRootDescriptorTable(0, gpu(s, 0));
            for (UINT i = 0; i < 4; ++i) list->SetComputeRootDescriptorTable(1 + i, gpu(s, 7 + i));
            list->SetComputeRootDescriptorTable(5, gpu(s, 11));
        };
        auto indirect = [&](UINT i) { list->ExecuteIndirect(ctx.dispatchSig.Get(), 1, upload.Get(), 2560u + i * 12u, nullptr, 0); };
        if (kind.model16)
        {
            uint32_t gx = 0, gy = 0;
            OpticalD3d12Policy::FlowMapGroups(fW, fH, gx, gy);
            list->SetComputeRootSignature(psos.flowRs.Get());
            list->SetComputeRootDescriptorTable(0, gpu(s, 0));
            list->SetComputeRootConstantBufferView(1, upVa + 2816);
            list->SetComputeRootUnorderedAccessView(2, flowMap->GetGPUVirtualAddress());
            list->SetPipelineState(psos.flowMap.Get());
            list->Dispatch(gx, gy, 1);
            flowMapTo(kWrite, kRead);
        }
        uavBarrier({ map0.Get(), map1.Get() });
        list->SetComputeRootSignature(psos.warpRs.Get());
        tables();
        list->SetComputeRootDescriptorTable(9, gpu(s, 2));
        list->SetComputeRootShaderResourceView(10, flowVa);
        list->SetComputeRootConstantBufferView(6, upVa + 1792);
        list->SetComputeRootUnorderedAccessView(7, map0->GetGPUVirtualAddress());
        list->SetComputeRootUnorderedAccessView(8, map1->GetGPUVirtualAddress());
        list->SetPipelineState(psos.MapFor(kind));
        indirect(0);
        uavBarrier({ map0.Get(), map1.Get() });
        list->SetComputeRootConstantBufferView(6, upVa + 2048);
        list->SetPipelineState(psos.WarpFor(kind, hdr != 0u));
        indirect(1);
        flowMapTo(kRead, kWrite);
        list->SetComputeRootSignature(ref.warpRs.Get());
        tables();
        list->SetComputeRoot32BitConstants(6, 51, w, 0);
        list->SetPipelineState(ref.warp.Get());
        indirect(2);
    };
    auto composeTables = [&](UINT s, UINT output) {
        list->SetComputeRootDescriptorTable(0, gpu(s, 16));
        list->SetComputeRootDescriptorTable(1, gpu(s, 21));
        list->SetComputeRootDescriptorTable(2, gpu(s, 24 + output));
        for (UINT i = 0; i < 5; ++i) list->SetComputeRootDescriptorTable(3 + i, gpu(s, 27 + i));
    };
    auto newComposeRoot = [&](UINT s, UINT output) {
        list->SetComputeRootSignature(psos.composeRs.Get());
        composeTables(s, output);
        list->SetComputeRootShaderResourceView(8, flowVa);
        const UINT at[4] = { 7, 8, 9, 11 };
        for (UINT i = 0; i < 4; ++i) list->SetComputeRootDescriptorTable(9 + i, gpu(s, at[i]));
        list->SetComputeRootConstantBufferView(13, upVa + 2304);
        list->SetComputeRootUnorderedAccessView(14, map0->GetGPUVirtualAddress());
        list->SetComputeRootUnorderedAccessView(15, map1->GetGPUVirtualAddress());
    };
    // XeFG makes the stored warps readable before its composition, whichever route runs
    auto storedToRead = [&](UINT s) {
        D3D12_RESOURCE_BARRIER b[4]{};
        for (int i = 0; i < 4; ++i)
        {
            b[i].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            b[i].Transition = { u14[s][i].Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, kWrite, kRead };
        }
        list->ResourceBarrier(4, b);
    };
    auto writeArgs = [&](const D3D12_DISPATCH_ARGUMENTS& a, const D3D12_DISPATCH_ARGUMENTS& b, const D3D12_DISPATCH_ARGUMENTS& o) {
        const D3D12_DISPATCH_ARGUMENTS all[3] = { a, b, o };
        std::memcpy(up + 2560, all, sizeof(all));
    };
    int errors = 0;
    auto expect = [&](bool ok, const char* what) {
        if (!ok) { std::fprintf(stderr, "ERROR: warp %u, scene %s: %s\n", kind.program, sc.name, what); ++errors; }
    };
    auto readWords = [&](ID3D12Resource* t, uint32_t tw, uint32_t th, uint32_t bpp, D3D12_RESOURCE_STATES st) {
        return AsWords(ctx.ReadbackTex2D(t, tw, th, bpp, st));
    };
    auto allMark = [](const std::vector<uint32_t>& v, size_t from, uint32_t marker) {
        return std::all_of(v.begin() + static_cast<ptrdiff_t>(from), v.end(), [marker](uint32_t x) { return x == marker; });
    };

    // Old route: no composition of ours followed, so the counts stay as they were when the warp was recorded
    writeArgs(none, none, warpArgs);
    begin();
    recordWarps(0);
    storedToRead(0);
    flowMapTo(kWrite, kRead);
    if (ref.stock)
    {
        list->SetComputeRootSignature(ref.composeRs.Get());
        composeTables(0, 0);
        list->SetComputeRoot32BitConstants(8, 18, c, 0);
    }
    else
        newComposeRoot(0, 0);
    list->SetPipelineState(ref.compose.Get());
    list->Dispatch(gxComp, gyComp, 1);
    flowMapTo(kRead, kWrite);
    ctx.SubmitAndWait();
    const auto oldU0 = readWords(u0[0].Get(), nW, nH, 16, kWrite);
    const auto refImg = readWords(out[0].Get(), W, H, 4, kWrite);
    expect(allMark(AsWords(ctx.ReadbackBuffer(map0.Get(), map0Bytes + kGuardBytes, kWrite)), 0, kGuardSentinel) &&
           allMark(AsWords(ctx.ReadbackBuffer(map1.Get(), map1Bytes + kGuardBytes, kWrite)), 0, kGuardSentinel),
        "the old route wrote the motion map");
    for (int i = 0; i < 4; ++i)
    {
        const auto v = readWords(u14[0][i].Get(), W, H, 4, kRead);
        const auto left = std::count(v.begin(), v.end(), kUavSentinel);
        if (i < images) expect(uint64_t(left) * 100u < v.size(), "the old route did not write the stored warps");
        else expect(uint64_t(left) == v.size(), "the old route wrote u4 of an 8-bit output");
    }

    // New route: recorded with the old counts, changed after the composition is recorded and before the list is submitted
    begin();
    recordWarps(1);
    storedToRead(1);
    flowMapTo(kWrite, kRead);
    uavBarrier({ map0.Get(), map1.Get() });
    newComposeRoot(1, 1);
    list->SetPipelineState(psos.composeMap.Get());
    list->Dispatch(gxComp, gyComp, 1);
    if (quads)
    {
        list->SetComputeRootDescriptorTable(2, gpu(1, 26));
        list->SetPipelineState(psos.composeQuads.Get());
        list->Dispatch(gxQuad, gyQuad, 1);
    }
    flowMapTo(kRead, kWrite);
    writeArgs(mapArgs, warpArgs, none);
    ctx.SubmitAndWait();
    const auto newU0 = readWords(u0[1].Get(), nW, nH, 16, kWrite);
    const auto mapImg = readWords(out[1].Get(), W, H, 4, kWrite);
    const auto m0 = AsWords(ctx.ReadbackBuffer(map0.Get(), map0Bytes + kGuardBytes, kWrite));
    const auto m1 = AsWords(ctx.ReadbackBuffer(map1.Get(), map1Bytes + kGuardBytes, kWrite));
    expect(allMark(m0, size_t(map0Bytes / 4u), kGuardSentinel) && allMark(m1, size_t(map1Bytes / 4u), kGuardSentinel),
        "a write past the end of the motion map");
    const uint32_t stride = OpticalD3d12Policy::OpticalMapStride(mW);
    uint64_t unwritten = 0;
    for (uint32_t y = 0; y < mH + 2u; ++y)
        for (uint32_t x = 0; x < mW + 2u; ++x)
        {
            const size_t i = size_t(y) * stride + x;
            const bool closer = int32_t(m0[i]) >= 0x7FFE7FFF; // HOLE or BORDER: only these cells have an entry in map1
            unwritten += m0[i] == kGuardSentinel || (closer && m1[i * 2u] == kGuardSentinel && m1[i * 2u + 1u] == kGuardSentinel);
        }
    expect(unwritten == 0, "motion map cells were not written");
    if (kind.model16)
    {
        const auto f = AsWords(ctx.ReadbackBuffer(flowMap.Get(), flowMapBytes + kGuardBytes, kWrite));
        const size_t cells = static_cast<size_t>(flowMapBytes / 4u);
        expect(std::none_of(f.begin(), f.begin() + static_cast<ptrdiff_t>(cells), [](uint32_t x) { return x == kGuardSentinel; }), "flow map cells were not written");
        expect(allMark(f, cells, kGuardSentinel), "a write past the end of the flow map");
    }
    for (int i = 0; i < 4; ++i)
        expect(allMark(readWords(u14[1][i].Get(), W, H, 4, kRead), 0, kUavSentinel), "the new route wrote u1..u4");

    // Both routes did real work
    auto filled = [](const std::vector<uint32_t>& v, uint32_t mask) {
        return uint64_t(std::count_if(v.begin(), v.end(), [mask](uint32_t x) { return (x & mask) != 0u; })) * 10u > uint64_t(v.size()) * 9u;
    };
    expect(filled(oldU0, ~0u) && filled(newU0, ~0u), "u0 is mostly empty");
    const uint32_t rgb = rgb10 ? 0x3FFFFFFFu : 0xFFFFFFu;
    expect(filled(refImg, rgb) && filled(mapImg, rgb), "the image is mostly black");

    const Diff dU0 = Compare(oldU0, newU0, false);
    const Diff dImg = Compare(refImg, mapImg, rgb10);
    Diff dQuads{};
    if (quads) dQuads = Compare(mapImg, readWords(out[2].Get(), W, H, 4, kWrite), rgb10);
    // With 8 bits a frame's colors are more often right between two steps of what the network reads
    expect(dU0.maxDiff <= (rgb10 ? 1u : 2u) && dU0.Percent(dU0.different) <= 0.5, "u0 differs too much");
    expect(dImg.maxDiff <= 4u && dImg.Percent(dImg.atLeast2) <= 0.1, "the image differs too much");
    // The same formulas compiled in another shape may round a sampling position the other way: one step of the filter,
    // 1/256 of a texel, is worth up to 4 levels between two neighbours of these noise frames. Only stray pixels.
    expect(dQuads.maxDiff <= 4u && dQuads.Percent(dQuads.different) <= 0.05, "quads and per-pixel compositions differ");
    expect(DrainDebugErrors(ctx.infoQueue.Get()) == 0, "D3D12 debug layer errors");
    std::printf("warp %u, scene %-14s (%4ux%-4u mv=%4ux%-4u hdr=%u hud=%u): u0 max=%u %.3f%% | image max=%u %.2f%%, >=2: %.4f%% | quads %s max=%u (%llu px) | %s\n",
        kind.program, sc.name, W, H, mW, mH, hdr, sc.hudMode, dU0.maxDiff, dU0.Percent(dU0.different), dImg.maxDiff,
        dImg.Percent(dImg.different), dImg.Percent(dImg.atLeast2), quads ? "on" : "skip",
        dQuads.maxDiff, static_cast<unsigned long long>(dQuads.different),
        errors ? "FAIL" : "OK");
    std::fflush(stdout);
    return errors == 0;
}

struct ColSharpPsos
{
    ComPtr<ID3D12RootSignature> splatRs;
    ComPtr<ID3D12RootSignature> warp2Rs;
    ComPtr<ID3D12RootSignature> compose2Rs;
    ComPtr<ID3D12PipelineState> splatClear;
    ComPtr<ID3D12PipelineState> splatInverted;
    ComPtr<ID3D12PipelineState> splatStandard;
    ComPtr<ID3D12PipelineState> motionMapCols;
    ComPtr<ID3D12PipelineState> motionMapColsNormal;
    ComPtr<ID3D12PipelineState> sharpQuads;
    ComPtr<ID3D12PipelineState> sharpHudless;
    ComPtr<ID3D12RootSignature> compose2XefgRs;
    ComPtr<ID3D12PipelineState> xefgQuads[2], xefgHudless[2]; // by XeFG's splat. [1]: of motion vectors of the output's size
};

ColSharpPsos LoadColSharpPsos(DeviceCtx& ctx, const fs::path& dir)
{
    ColSharpPsos p;
    p.splatRs = CreateSplatRootSig(ctx.device.Get());
    p.warp2Rs = CreateWarp2RootSig(ctx.device.Get());
    p.compose2Rs = CreateCompose2RootSig(ctx.device.Get());
    p.splatClear = CreateCheckedPso(ctx, p.splatRs.Get(), ReadFileBytes(dir / "D12SplatClear.dxil"), "D12SplatClear");
    p.splatInverted = CreateCheckedPso(ctx, p.splatRs.Get(), ReadFileBytes(dir / "D12SplatInverted.dxil"), "D12SplatInverted");
    p.splatStandard = CreateCheckedPso(ctx, p.splatRs.Get(), ReadFileBytes(dir / "D12SplatStandard.dxil"), "D12SplatStandard");
    p.motionMapCols = CreateCheckedPso(ctx, p.warp2Rs.Get(), ReadFileBytes(dir / "D12MotionMapColumns.dxil"), "D12MotionMapColumns");
    p.motionMapColsNormal = CreateCheckedPso(ctx, p.warp2Rs.Get(), ReadFileBytes(dir / "D12MotionMapColumnsNormal.dxil"), "D12MotionMapColumnsNormal");
    p.sharpQuads = CreateCheckedPso(ctx, p.compose2Rs.Get(), ReadFileBytes(dir / "D12SharpQuads.dxil"), "D12SharpQuads");
    p.sharpHudless = CreateCheckedPso(ctx, p.compose2Rs.Get(), ReadFileBytes(dir / "D12SharpQuadsHudless.dxil"), "D12SharpQuadsHudless");
    const auto xefg = ReadFileBytes(dir / "D12SharpXefg.dxil");
    CheckHr(ctx.device->CreateRootSignature(0, xefg.data(), xefg.size(), IID_PPV_ARGS(&p.compose2XefgRs)), "CreateCompose2XefgRootSig");
    p.xefgQuads[0] = CreateCheckedPso(ctx, p.compose2XefgRs.Get(), xefg, "D12SharpXefg");
    p.xefgHudless[0] = CreateCheckedPso(ctx, p.compose2XefgRs.Get(), ReadFileBytes(dir / "D12SharpXefgHudless.dxil"), "D12SharpXefgHudless");
    p.xefgQuads[1] = CreateCheckedPso(ctx, p.compose2XefgRs.Get(), ReadFileBytes(dir / "D12SharpFull.dxil"), "D12SharpFull");
    p.xefgHudless[1] = CreateCheckedPso(ctx, p.compose2XefgRs.Get(), ReadFileBytes(dir / "D12SharpFullHudless.dxil"), "D12SharpFullHudless");
    std::printf("OK: 11 DX-A ColumnSplat/SharpMotion PSOs created cleanly (0 debug errors)\n");
    return p;
}

// XeFG's splat (4004B, or 4000B with the depth not inverted) of a grid as large as its vectors, on the CPU: 2 x 2 cells per
// vector, the nearest one stays. `cols` is the same as our shaders keep it: a column of 2 cells, one place to the right.
void CpuSplat(uint32_t w, uint32_t h, const std::vector<float>& mv, const std::vector<float>& dep, float sx, float sy, bool standard,
    std::vector<uint32_t>& stock, std::vector<uint32_t>& cols)
{
    auto halfBits = [](float v) -> uint32_t {
        const uint32_t a = FloatBits(v) + 4096u, e = (a >> 23) & 255u, m = a & 0x7FFFFFu;
        const uint32_t half = e > 112u ? (((a >> 13) + 16384u) & 32767u)
            : e >= 102u ? ((((m + 8384512u) >> ((125u - e) & 31u)) + 1u) >> 1) : 0u;
        return ((a >> 16) & 32768u) | (e > 143u ? 32767u : half);
    };
    const size_t row = w + 1u;
    stock.assign(size_t(w) * h * 2u, 0u);
    cols.assign(row * h * 2u, 0u);
    for (int y = 0; y < int(h); ++y)
        for (int x = 0; x < int(w); ++x)
        {
            const size_t i = size_t(y) * w + size_t(x);
            const float rx = mv[i * 2u], ry = mv[i * 2u + 1u];
            if ((FloatBits(rx) & 0x7F800000u) == 0x7F800000u || (FloatBits(ry) & 0x7F800000u) == 0x7F800000u)
                continue;
            const float vx = rx * sx, vy = ry * sy;
            const int ax = x + int(std::floor(vx + 0.5f)), ay = y + int(std::floor(vy + 0.5f));
            if (ax < -1 || ay < -1 || ax >= int(w) || ay >= int(h))
                continue;
            const float nearer = 1.0f - dep[i];
            const float depth = standard ? nearer : 1.0f - nearer;
            const uint32_t d = 0x80000000u | (std::min(uint32_t(depth * 32767.0f), 32767u) << 16);
            const uint32_t words[2] = { halfBits(vx) | d, halfBits(vy) | d };
            for (const int cy : { std::max(ay, 0), std::min(ay + 1, int(h) - 1) })
                for (uint32_t p = 0; p < 2u; ++p)
                {
                    auto put = [&](uint32_t& cell) { cell = std::max(cell, words[p]); };
                    put(cols[p * row * h + size_t(cy) * row + size_t(ax + 1)]);
                    for (const int cx : { ax, ax + 1 })
                        if (cx >= 0 && cx < int(w))
                            put(stock[p * size_t(w) * h + size_t(cy) * w + size_t(cx)]);
                }
        }
}

// A shader-visible heap that fills up in order.
struct Views
{
    DeviceCtx& ctx;
    ComPtr<ID3D12DescriptorHeap> heap;
    UINT inc = 0, used = 0;

    explicit Views(DeviceCtx& c, UINT size = 64) : ctx(c)
    {
        D3D12_DESCRIPTOR_HEAP_DESC d{};
        d.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        d.NumDescriptors = size;
        d.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
        CheckHr(ctx.device->CreateDescriptorHeap(&d, IID_PPV_ARGS(&heap)), "CreateDescriptorHeap");
        inc = ctx.device->GetDescriptorHandleIncrementSize(d.Type);
    }
    D3D12_CPU_DESCRIPTOR_HANDLE Next()
    {
        D3D12_CPU_DESCRIPTOR_HANDLE h = heap->GetCPUDescriptorHandleForHeapStart();
        h.ptr += SIZE_T(used++) * inc;
        return h;
    }
    D3D12_GPU_DESCRIPTOR_HANDLE At(UINT i) const
    {
        D3D12_GPU_DESCRIPTOR_HANDLE h = heap->GetGPUDescriptorHandleForHeapStart();
        h.ptr += UINT64(i) * inc;
        return h;
    }
    UINT Tex(ID3D12Resource* r) { ctx.device->CreateShaderResourceView(r, nullptr, Next()); return used - 1u; }
    UINT Out(ID3D12Resource* r) { ctx.device->CreateUnorderedAccessView(r, nullptr, nullptr, Next()); return used - 1u; }
    UINT Buffer(ID3D12Resource* r, size_t bytes, UINT stride)
    {
        D3D12_SHADER_RESOURCE_VIEW_DESC d{};
        d.Format = stride ? DXGI_FORMAT_UNKNOWN : DXGI_FORMAT_R32_TYPELESS;
        d.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
        d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        d.Buffer.NumElements = static_cast<UINT>(bytes / (stride ? stride : 4u));
        d.Buffer.StructureByteStride = stride;
        d.Buffer.Flags = stride ? D3D12_BUFFER_SRV_FLAG_NONE : D3D12_BUFFER_SRV_FLAG_RAW;
        ctx.device->CreateShaderResourceView(r, &d, Next());
        return used - 1u;
    }
};

// XeFG's eight tables of the composition and the four of its warp, with the flow in between, which goes by address
void SetComposeRoot(ID3D12GraphicsCommandList* list, const Views& views, const UINT (&at)[12], D3D12_GPU_VIRTUAL_ADDRESS flow)
{
    for (UINT i = 0; i < 12; ++i) list->SetComputeRootDescriptorTable(i < 8u ? i : i + 1u, views.At(at[i]));
    list->SetComputeRootShaderResourceView(8, flow);
}

// Clear and splat into a dirty buffer against the CPU, and the motion map of the columns against the one of XeFG's splat.
bool RunColumnSplatTests(DeviceCtx& ctx, const W1dPsos& w1d, const ColSharpPsos& cs)
{
    struct Case { const char* name; uint32_t w, h; float reach, sx, sy; bool special; };
    constexpr Case kCases[] = {
        { "602x338",  602, 338,  24.0f, 0.37f, -0.71f, true },
        { "still",     64,  37,   0.0f, 1.0f,   1.0f,  false },
        { "far",       64,  37, 200.0f, 1.0f,   1.0f,  true },
        { "33x19",     33,  19,   6.0f, 0.5f,   0.5f,  false },
        { "17x1",      17,   1,   3.0f, 1.0f,   1.0f,  false },
        { "1x17",       1,  17,   3.0f, 1.0f,   1.0f,  false },
    };
    int errors = 0;
    auto uavOf = [](ID3D12Resource* r) {
        D3D12_RESOURCE_BARRIER b{};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        b.UAV.pResource = r;
        return b;
    };
    for (const auto& sc : kCases)
        for (const bool standard : { false, true })
        {
            const uint32_t W = sc.w, H = sc.h;
            std::mt19937 rng(W * 131u + H + (standard ? 1u : 0u));
            std::uniform_real_distribution<float> u01(0.0f, 1.0f), u11(-1.0f, 1.0f);
            std::vector<float> mv(size_t(W) * H * 2u), dep(size_t(W) * H);
            for (auto& v : dep) v = u01(rng);
            for (auto& v : mv) v = u11(rng) * sc.reach;
            if (sc.special)
                for (size_t i = 0; i < mv.size(); i += 97u)
                {
                    constexpr float kInf = std::numeric_limits<float>::infinity();
                    const float odd[] = { std::numeric_limits<float>::quiet_NaN(), kInf, -kInf, 65504.0f, -0.0f, -1.0f };
                    mv[i] = odd[(i / 97u) % std::size(odd)];
                }
            std::vector<uint32_t> stock, cols;
            CpuSplat(W, H, mv, dep, sc.sx, sc.sy, standard, stock, cols);

            auto tMv = ctx.CreateTex2D(W, H, DXGI_FORMAT_R32G32_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
            auto tDep = ctx.CreateTex2D(W, H, DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
            ctx.UploadTex2D(tMv.Get(), W, H, 8, mv.data(), kRead);
            ctx.UploadTex2D(tDep.Get(), W, H, 4, dep.data(), kRead);
            auto buffer = [&](const std::vector<uint32_t>& data, bool write) {
                auto b = ctx.CreateBuffer(data.size() * 4u, D3D12_HEAP_TYPE_DEFAULT,
                    write ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
                ctx.UploadBuffer(b.Get(), data.data(), data.size() * 4u, write ? kWrite : kRead);
                return b;
            };
            const size_t guard = kGuardBytes / 4u;
            auto bStock = buffer(stock, false);
            auto bCols = buffer(std::vector<uint32_t>(cols.size() + guard, kGuardSentinel), true); // dirty: the clear has to reach all
            auto dummy = buffer(std::vector<uint32_t>(64u), true);
            const uint64_t map0Bytes = OpticalD3d12Policy::OpticalMap0Bytes(W, H), map1Bytes = OpticalD3d12Policy::OpticalMap1Bytes(W, H);
            ComPtr<ID3D12Resource> map0[2], map1[2];
            for (int i = 0; i < 2; ++i)
            {
                map0[i] = buffer(std::vector<uint32_t>(size_t(map0Bytes / 4u)), true);
                map1[i] = buffer(std::vector<uint32_t>(size_t(map1Bytes / 4u)), true);
            }

            uint32_t w[51]{};
            w[8] = W; w[9] = H;
            w[10] = FloatBits(1.0f / float(W)); w[11] = FloatBits(1.0f / float(H));
            w[12] = w[16] = W; w[13] = w[17] = H;
            w[20] = FloatBits(sc.sx); w[21] = FloatBits(sc.sy);
            w[26] = FloatBits(float(W)); w[27] = FloatBits(float(H));
            uint32_t cb[64]{};
            OpticalD3d12Policy::PackD3d12MotionMapCbv(w, cb);
            auto upload = ctx.CreateBuffer(256, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
            void* up = nullptr;
            CheckHr(upload->Map(0, nullptr, &up), "MapUpload");
            std::memcpy(up, cb, 256);

            Views views(ctx);
            const UINT first = views.Buffer(bStock.Get(), stock.size() * 4u, 0); // t0, not read
            views.Buffer(bStock.Get(), stock.size() * 4u, 0);                    // t8
            const UINT vMv = views.Tex(tMv.Get()), vDep = views.Tex(tDep.Get());

            uint32_t clear[12]{}, gx = 0, gy = 0, mx = 0, my = 0;
            OpticalD3d12Policy::PackD3d12SplatClearConstants(cols.size() * 4u, gx, gy, clear);
            const uint32_t push[12] = { W, H, W, H, FloatBits(sc.sx), FloatBits(sc.sy) };
            VulkanPolicy::OpticalMotionMapGroups(W, H, mx, my);

            ctx.ResetList();
            auto* list = ctx.list.Get();
            ID3D12DescriptorHeap* heaps[] = { views.heap.Get() };
            list->SetDescriptorHeaps(1, heaps);
            list->SetComputeRootSignature(cs.splatRs.Get());
            list->SetComputeRootDescriptorTable(0, views.At(vMv));
            list->SetComputeRootDescriptorTable(1, views.At(vDep));
            list->SetComputeRoot32BitConstants(2, 12, clear, 0);
            list->SetComputeRootUnorderedAccessView(3, bCols->GetGPUVirtualAddress());
            list->SetPipelineState(cs.splatClear.Get());
            list->Dispatch(gx, gy, 1);
            const auto colsDone = uavOf(bCols.Get());
            list->ResourceBarrier(1, &colsDone);
            list->SetComputeRoot32BitConstants(2, 12, push, 0);
            list->SetPipelineState(standard ? cs.splatStandard.Get() : cs.splatInverted.Get());
            gx = (W + 15u) / 16u;
            gy = (H + 7u) / 8u;
            list->Dispatch(gx, gy, 1);
            list->ResourceBarrier(1, &colsDone);
            for (int i = 0; i < 2; ++i)
            {
                list->SetComputeRootSignature(i ? cs.warp2Rs.Get() : w1d.warpRs.Get());
                list->SetComputeRootDescriptorTable(0, views.At(first));
                list->SetComputeRootDescriptorTable(3, views.At(vMv));
                list->SetComputeRootDescriptorTable(4, views.At(vDep));
                list->SetComputeRootConstantBufferView(6, upload->GetGPUVirtualAddress());
                list->SetComputeRootUnorderedAccessView(7, map0[i]->GetGPUVirtualAddress());
                list->SetComputeRootUnorderedAccessView(8, map1[i]->GetGPUVirtualAddress());
                if (i)
                {
                    list->SetComputeRootUnorderedAccessView(9, bCols->GetGPUVirtualAddress());
                    for (UINT u = 10; u <= 20; ++u) list->SetComputeRootUnorderedAccessView(u, dummy->GetGPUVirtualAddress());
                }
                else
                    list->SetComputeRootShaderResourceView(10, bStock->GetGPUVirtualAddress()); // t17, not read
                list->SetPipelineState((standard ? (i ? cs.motionMapColsNormal : w1d.motionMapNormal) : (i ? cs.motionMapCols : w1d.motionMap)).Get());
                list->Dispatch(mx, my, 1);
            }
            ctx.SubmitAndWait();

            const auto got = AsWords(ctx.ReadbackBuffer(bCols.Get(), (cols.size() + guard) * 4u, kWrite));
            uint64_t wrong = 0, past = 0, reader = 0, filled = 0, map = 0;
            for (size_t i = 0; i < cols.size(); ++i) wrong += got[i] != cols[i];
            for (size_t i = cols.size(); i < got.size(); ++i) past += got[i] != kGuardSentinel;
            for (size_t p = 0; p < 2u; ++p)
                for (size_t y = 0; y < H; ++y)
                    for (size_t x = 0; x < W; ++x)
                    {
                        const size_t at = p * (W + 1u) * H + y * (W + 1u) + x;
                        const uint32_t cell = stock[p * W * H + y * W + x];
                        reader += std::max(got[at], got[at + 1u]) != cell;
                        filled += cell != 0u;
                    }
            const auto a0 = AsWords(ctx.ReadbackBuffer(map0[0].Get(), map0Bytes, kWrite)), b0 = AsWords(ctx.ReadbackBuffer(map0[1].Get(), map0Bytes, kWrite));
            const auto a1 = AsWords(ctx.ReadbackBuffer(map1[0].Get(), map1Bytes, kWrite)), b1 = AsWords(ctx.ReadbackBuffer(map1[1].Get(), map1Bytes, kWrite));
            for (size_t i = 0; i < a0.size(); ++i) map += a0[i] != b0[i];
            for (size_t i = 0; i < a1.size(); ++i) map += a1[i] != b1[i];
            const bool work = (sc.reach > 100.0f ? filled != 0u : filled * 10u >= stock.size()) &&
                std::any_of(a0.begin(), a0.end(), [](uint32_t v) { return v != 0u; });
            const uint64_t debug = DrainDebugErrors(ctx.infoQueue.Get());
            const bool ok = !wrong && !past && !reader && !map && !debug && work;
            errors += !ok;
            std::printf("columns %-8s %-8s: cells=%llu read=%llu past=%llu map=%llu filled=%.0f%% debug=%llu | %s\n", sc.name,
                standard ? "standard" : "inverted", static_cast<unsigned long long>(wrong), static_cast<unsigned long long>(reader),
                static_cast<unsigned long long>(past), static_cast<unsigned long long>(map), 100.0 * double(filled) / double(stock.size()),
                static_cast<unsigned long long>(debug), ok ? "OK" : "FAIL");
            std::fflush(stdout);
        }
    return errors == 0;
}

// The images that a run of the tests below leaves, for a second run with other pipelines to be compared with (RunWaveTests)
std::vector<std::vector<uint32_t>>* gImages = nullptr;

// A pattern that moves by a known amount: the image in between is known too. Still, the sharp composition is the plain one; moving,
// it has to come closer to the real image.
bool RunSharpMotionTests(DeviceCtx& ctx, const W1dPsos& w1d, const ColSharpPsos& cs)
{
    constexpr uint32_t W = 384, H = 216, nW = W / 2u, nH = H / 2u;
    struct Case { const char* name; float shift, t; bool full; }; // full: motion vectors of the output's size
    constexpr Case kCases[] = { { "still", 0.0f, 0.5f, false }, { "13px_t25", 13.0f, 0.25f, false }, { "37px_t50", 37.0f, 0.5f, false }, { "91px_t75", 91.0f, 0.75f, false },
        { "full_still", 0.0f, 0.5f, true }, { "full_t25", 13.0f, 0.25f, true }, { "full_t50", 37.0f, 0.5f, true } };
    int errors = 0;
    auto makeTex = [&](uint32_t w, uint32_t h, DXGI_FORMAT f, uint32_t bpp, const void* data) {
        auto t = ctx.CreateTex2D(w, h, f, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
        ctx.UploadTex2D(t.Get(), w, h, bpp, data, kRead);
        return t;
    };
    auto makeBuf = [&](const std::vector<uint32_t>& data, bool write) {
        auto b = ctx.CreateBuffer(data.size() * 4u, D3D12_HEAP_TYPE_DEFAULT,
            write ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
        ctx.UploadBuffer(b.Get(), data.data(), data.size() * 4u, write ? kWrite : kRead);
        return b;
    };
    auto pattern = [](float x, float y) {
        return PackRgb10A2(0.5f + 0.4f * std::sin(x * 1.7f) * std::cos(y * 0.6f), 0.5f + 0.4f * std::sin((x + y) * 1.3f),
            0.5f + 0.4f * std::cos((x - y * 1.3f) * 1.1f), 1.0f);
    };
    for (const auto& sc : kCases)
    {
        const uint32_t mW = sc.full ? W : W / 2u, mH = sc.full ? H : H / 2u;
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
        // Vectors from the later frame to the one before it, in cells of their own grid
        std::vector<float> mv(size_t(mW) * mH * 2u), dep(size_t(mW) * mH, 0.5f), noise(32u * 32u, 0.5f);
        for (size_t i = 0; i < mv.size(); i += 2u) mv[i] = -sc.shift * float(mW) / float(W);
        std::vector<uint32_t> stock, cols;
        CpuSplat(mW, mH, mv, dep, 1.0f - sc.t, 1.0f - sc.t, false, stock, cols);

        auto tA = makeTex(W, H, DXGI_FORMAT_R10G10B10A2_UNORM, 4, a.data()), tB = makeTex(W, H, DXGI_FORMAT_R10G10B10A2_UNORM, 4, b.data());
        auto tFull = makeTex(W, H, DXGI_FORMAT_R10G10B10A2_UNORM, 4, full.data());
        auto tMv = makeTex(mW, mH, DXGI_FORMAT_R32G32_FLOAT, 8, mv.data()), tDep = makeTex(mW, mH, DXGI_FORMAT_R32_FLOAT, 4, dep.data());
        auto tNoise = makeTex(32, 32, DXGI_FORMAT_R32_FLOAT, 4, noise.data());
        auto tNet = makeTex(nW, nH, DXGI_FORMAT_R32G32B32A32_UINT, 16, std::vector<uint32_t>(size_t(nW) * nH * 4u).data());
        // The network says nothing (net = 0): the biases choose the warps along the motion vectors, half of each frame
        std::vector<uint32_t> bias(20u);
        for (uint32_t i = 0; i < 4u; ++i) bias[4u + i] = bias[16u + i] = FloatBits(10.0f);
        const uint32_t fW = W / 8u, fH = H / 8u;
        auto bFlow = makeBuf(std::vector<uint32_t>(size_t(fW) * fH * 2u + 16u), false);
        auto bStock = makeBuf(stock, false), bCols = makeBuf(cols, true), dummy = makeBuf(std::vector<uint32_t>(64u), true);
        auto b18 = makeBuf(std::vector<uint32_t>(80u), false), b19 = makeBuf(std::vector<uint32_t>(20u), false), b20 = makeBuf(bias, false);
        auto map0 = makeBuf(std::vector<uint32_t>(size_t(OpticalD3d12Policy::OpticalMap0Bytes(mW, mH) / 4u)), true);
        auto map1 = makeBuf(std::vector<uint32_t>(size_t(OpticalD3d12Policy::OpticalMap1Bytes(mW, mH) / 4u)), true);
        // plain; sharp, and sharp with the interface added, by the columns; the same two by XeFG's splat, which full only has
        ComPtr<ID3D12Resource> out[5];
        for (auto& t : out) t = ctx.CreateTex2D(W, H, DXGI_FORMAT_R10G10B10A2_UNORM, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, kWrite);

        uint32_t w[51]{}, c[18]{}, cb[64]{};
        w[2] = W; w[3] = H; w[6] = W; w[7] = H; w[8] = W; w[9] = H;
        w[10] = FloatBits(1.0f / float(W)); w[11] = FloatBits(1.0f / float(H));
        w[12] = w[16] = mW; w[13] = w[17] = mH;
        w[20] = w[21] = FloatBits(1.0f - sc.t);
        w[26] = FloatBits(float(W) / float(mW)); w[27] = FloatBits(float(H) / float(mH));
        w[28] = W / 2u; w[29] = H / 2u; w[30] = nW; w[31] = nH;
        w[36] = fW; w[37] = fH; w[38] = W; w[39] = H;
        w[42] = w[44] = FloatBits(1.0f / float(W)); w[43] = w[45] = FloatBits(1.0f / float(H));
        w[46] = fW; w[47] = FloatBits(4.0f); w[50] = FloatBits(sc.t);
        c[12] = W; c[13] = H;
        auto upload = ctx.CreateBuffer(768, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
        uint8_t* up = nullptr;
        CheckHr(upload->Map(0, nullptr, reinterpret_cast<void**>(&up)), "MapUpload");
        OpticalD3d12Policy::PackD3d12MotionMapCbv(w, cb);
        std::memcpy(up, cb, 256);
        OpticalD3d12Policy::PackD3d12ComposeMapCbv(c, w, cb);
        std::memcpy(up + 256, cb, 256);
        const uint32_t jitter[2]{};
        OpticalD3d12Policy::SetXefgSplat(w, jitter, cb);
        std::memcpy(up + 512, cb, 256);

        Views views(ctx);
        const UINT vNet = views.Tex(tNet.Get());
        for (int i = 0; i < 4; ++i) views.Tex(tA.Get()); // t1..t4, the stored warps, not read
        const UINT v18 = views.Buffer(b18.Get(), 320, 16);
        views.Buffer(b19.Get(), 80, 16);
        views.Buffer(b20.Get(), 80, 16);
        const UINT vOut = views.Out(out[0].Get());
        for (int i = 1; i < 5; ++i) views.Out(out[i].Get());
        const UINT vFull = views.Tex(tFull.Get());
        const UINT vA = views.Tex(tA.Get()), vB = views.Tex(tB.Get()), vMv = views.Tex(tMv.Get()), vDep = views.Tex(tDep.Get());
        const UINT vFlow = views.Buffer(bFlow.Get(), size_t(fW) * fH * 8u, 0);
        views.Buffer(bStock.Get(), stock.size() * 4u, 0); // t8 of the map
        const UINT vNoise = views.Tex(tNoise.Get());

        uint32_t gx = 0, gy = 0;
        VulkanPolicy::OpticalMotionMapGroups(mW, mH, gx, gy);
        ctx.ResetList();
        auto* list = ctx.list.Get();
        ID3D12DescriptorHeap* heaps[] = { views.heap.Get() };
        list->SetDescriptorHeaps(1, heaps);
        list->SetComputeRootSignature(sc.full ? w1d.warpRs.Get() : cs.warp2Rs.Get());
        list->SetComputeRootDescriptorTable(0, views.At(vFlow));
        list->SetComputeRootDescriptorTable(3, views.At(vMv));
        list->SetComputeRootDescriptorTable(4, views.At(vDep));
        list->SetComputeRootConstantBufferView(6, upload->GetGPUVirtualAddress());
        list->SetComputeRootUnorderedAccessView(7, map0->GetGPUVirtualAddress());
        list->SetComputeRootUnorderedAccessView(8, map1->GetGPUVirtualAddress());
        if (!sc.full)
        {
            list->SetComputeRootUnorderedAccessView(9, bCols->GetGPUVirtualAddress());
            for (UINT u = 10; u <= 20; ++u) list->SetComputeRootUnorderedAccessView(u, dummy->GetGPUVirtualAddress());
        }
        list->SetPipelineState(sc.full ? w1d.motionMapFull.Get() : cs.motionMapCols.Get());
        list->Dispatch(gx, gy, 1);
        D3D12_RESOURCE_BARRIER ub[2]{};
        ub[0].Type = ub[1].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        ub[0].UAV.pResource = map0.Get();
        ub[1].UAV.pResource = map1.Get();
        list->ResourceBarrier(2, ub);
        VulkanPolicy::OpticalComposeQuadGroups((W + 7u) / 8u, (H + 7u) / 8u, gx, gy);
        for (UINT i = 0; i < 5; ++i)
        {
            const bool xefg = i > 2u;
            if (sc.full && i && !xefg) continue;
            list->SetComputeRootSignature(xefg ? cs.compose2XefgRs.Get() : i ? cs.compose2Rs.Get() : w1d.composeRs.Get());
            SetComposeRoot(list, views, { vNet, v18, vOut + i, vB, vA, vFull, vA, vB, vA, vB, vMv, vNoise - 4u }, bFlow->GetGPUVirtualAddress());
            list->SetComputeRootConstantBufferView(13, upload->GetGPUVirtualAddress() + (xefg ? 512u : 256u));
            list->SetComputeRootUnorderedAccessView(14, map0->GetGPUVirtualAddress());
            list->SetComputeRootUnorderedAccessView(15, map1->GetGPUVirtualAddress());
            if (i)
            {
                if (xefg) list->SetComputeRootShaderResourceView(16, bStock->GetGPUVirtualAddress());
                else list->SetComputeRootUnorderedAccessView(16, bCols->GetGPUVirtualAddress());
                for (UINT u = 17; u <= 21; ++u) list->SetComputeRootUnorderedAccessView(u, dummy->GetGPUVirtualAddress());
            }
            list->SetPipelineState(xefg ? (i == 4u ? cs.xefgHudless : cs.xefgQuads)[sc.full ? 1 : 0].Get() :
                i == 2 ? cs.sharpHudless.Get() : i ? cs.sharpQuads.Get() : w1d.composeQuads.Get());
            list->Dispatch(gx, gy, 1);
        }
        ctx.SubmitAndWait();

        const auto image = [&](int i) { return AsWords(ctx.ReadbackTex2D(out[i].Get(), W, H, 4, kWrite)); };
        const auto plain = image(0), sharp = image(sc.full ? 3 : 1), hudless = image(sc.full ? 4 : 2);
        // The cells of the columns are the ones of XeFG's splat, so the images are the same
        const uint64_t bySplat = sc.full ? 0u : Compare(sharp, image(3), true).different + Compare(hudless, image(4), true).different;
        if (gImages) gImages->push_back(sharp);
        if (gImages) gImages->push_back(hudless);
        // XeFG's mode 4 of the sharp image on the CPU. That one is rounded already, so it may be a level or two off
        std::vector<uint32_t> expected(hudless.size());
        for (size_t i = 0; i < expected.size(); ++i)
        {
            auto part = [](uint32_t v, uint32_t s) { return float((v >> s) & 1023u) / 1023.0f; };
            float apart = 0.0f, rgb[3]{};
            for (uint32_t k = 0; k < 3u; ++k) { const float d = part(b[i], k * 10u) - part(full[i], k * 10u); apart += d * d; }
            const float s = std::clamp(std::sqrt(apart) * 20.0f, 0.0f, 1.0f), share = 1.0f - s * s * (3.0f - 2.0f * s);
            for (uint32_t k = 0; k < 3u; ++k) rgb[k] = share * (part(sharp[i], k * 10u) - part(b[i], k * 10u)) + part(full[i], k * 10u);
            expected[i] = PackRgb10A2(std::clamp(rgb[0], 0.0f, 1.0f), std::clamp(rgb[1], 0.0f, 1.0f), std::clamp(rgb[2], 0.0f, 1.0f), 1.0f);
        }
        const Diff added = Compare(expected, hudless, true), interfaceSeen = Compare(sharp, hudless, true);
        auto away = [&](const std::vector<uint32_t>& image) {
            double sum = 0.0;
            uint64_t n = 0;
            for (uint32_t y = 16; y + 16u < H; ++y)
                for (uint32_t x = 104; x + 104u < W; ++x, n += 3u)
                    for (uint32_t s = 0; s < 30u; s += 10u)
                        sum += std::abs(int32_t((image[size_t(y) * W + x] >> s) & 1023u) - int32_t((real[size_t(y) * W + x] >> s) & 1023u));
            return sum / double(n);
        };
        const double plainAway = away(plain), sharpAway = away(sharp);
        const Diff d = Compare(plain, sharp, true);
        const uint64_t debug = DrainDebugErrors(ctx.infoQueue.Get());
        // Both are near the real image, which they are not when a constant is in the wrong place
        const bool ok = !debug && !bySplat && added.maxDiff <= 2u && interfaceSeen.different > 60u * 80u &&
            (sc.shift == 0.0f ? d.maxDiff <= 1u && plainAway < 2.0 : sharpAway < plainAway * 0.9 && plainAway < 120.0);
        errors += !ok;
        std::printf("sharp %-10s: from the real image plain=%.2f sharp=%.2f, sharp against plain max=%u, by XeFG's splat %llu px apart, interface added max=%u (%llu px have it), debug=%llu | %s\n", sc.name,
            plainAway, sharpAway, d.maxDiff, static_cast<unsigned long long>(bySplat), added.maxDiff, static_cast<unsigned long long>(interfaceSeen.different), static_cast<unsigned long long>(debug), ok ? "OK" : "FAIL");
        std::fflush(stdout);
    }
    return errors == 0;
}


struct Tier4Psos
{
    ComPtr<ID3D12RootSignature> resetRs, warpRs, composeRs;
    ComPtr<ID3D12PipelineState> resetLists, mask, grow, nearPso, layer, tiles, tilesStats;
    ComPtr<ID3D12PipelineState> compList, compHud, compLayer, sharpList, sharpHud;
    ComPtr<ID3D12RootSignature> composeXefgRs;
    ComPtr<ID3D12PipelineState> xefgList[2], xefgHud[2]; // by XeFG's splat. [1]: of motion vectors of the output's size
};

Tier4Psos LoadTier4Psos(DeviceCtx& ctx, const fs::path& dir)
{
    Tier4Psos p;
    const auto bReset = ReadFileBytes(dir / "D12HudResetLists.dxil");
    const auto bMask = ReadFileBytes(dir / "D12HudMask.dxil");
    const auto bCompList = ReadFileBytes(dir / "D12ComposeQuadsList.dxil");
    CheckHr(ctx.device->CreateRootSignature(0, bReset.data(), bReset.size(), IID_PPV_ARGS(&p.resetRs)), "CreateHudResetRs");
    CheckHr(ctx.device->CreateRootSignature(0, bMask.data(), bMask.size(), IID_PPV_ARGS(&p.warpRs)), "CreateHudWarpRs");
    CheckHr(ctx.device->CreateRootSignature(0, bCompList.data(), bCompList.size(), IID_PPV_ARGS(&p.composeRs)), "CreateHudComposeRs");

    p.resetLists = CreateCheckedPso(ctx, p.resetRs.Get(), bReset, "D12HudResetLists");
    p.mask = CreateCheckedPso(ctx, p.warpRs.Get(), bMask, "D12HudMask");
    p.grow = CreateCheckedPso(ctx, p.warpRs.Get(), ReadFileBytes(dir / "D12HudGrow.dxil"), "D12HudGrow");
    p.nearPso = CreateCheckedPso(ctx, p.warpRs.Get(), ReadFileBytes(dir / "D12HudNear.dxil"), "D12HudNear");
    p.layer = CreateCheckedPso(ctx, p.warpRs.Get(), ReadFileBytes(dir / "D12HudLayer.dxil"), "D12HudLayer");
    p.tiles = CreateCheckedPso(ctx, p.warpRs.Get(), ReadFileBytes(dir / "D12HudTiles.dxil"), "D12HudTiles");
    p.tilesStats = CreateCheckedPso(ctx, p.warpRs.Get(), ReadFileBytes(dir / "D12HudTilesStats.dxil"), "D12HudTilesStats");
    p.compList = CreateCheckedPso(ctx, p.composeRs.Get(), bCompList, "D12ComposeQuadsList");
    p.compHud = CreateCheckedPso(ctx, p.composeRs.Get(), ReadFileBytes(dir / "D12ComposeQuadsHud.dxil"), "D12ComposeQuadsHud");
    p.compLayer = CreateCheckedPso(ctx, p.composeRs.Get(), ReadFileBytes(dir / "D12ComposeQuadsLayer.dxil"), "D12ComposeQuadsLayer");
    p.sharpList = CreateCheckedPso(ctx, p.composeRs.Get(), ReadFileBytes(dir / "D12SharpQuadsList.dxil"), "D12SharpQuadsList");
    p.sharpHud = CreateCheckedPso(ctx, p.composeRs.Get(), ReadFileBytes(dir / "D12SharpQuadsHud.dxil"), "D12SharpQuadsHud");
    const auto xefg = ReadFileBytes(dir / "D12SharpXefgList.dxil");
    CheckHr(ctx.device->CreateRootSignature(0, xefg.data(), xefg.size(), IID_PPV_ARGS(&p.composeXefgRs)), "CreateHudComposeXefgRs");
    p.xefgList[0] = CreateCheckedPso(ctx, p.composeXefgRs.Get(), xefg, "D12SharpXefgList");
    p.xefgHud[0] = CreateCheckedPso(ctx, p.composeXefgRs.Get(), ReadFileBytes(dir / "D12SharpXefgHud.dxil"), "D12SharpXefgHud");
    p.xefgList[1] = CreateCheckedPso(ctx, p.composeXefgRs.Get(), ReadFileBytes(dir / "D12SharpFullList.dxil"), "D12SharpFullList");
    p.xefgHud[1] = CreateCheckedPso(ctx, p.composeXefgRs.Get(), ReadFileBytes(dir / "D12SharpFullHud.dxil"), "D12SharpFullHud");
    std::printf("OK: 16 DX-F Tier 4 Cleaner UI PSOs created cleanly (0 debug errors)\n");
    return p;
}

struct HudCase
{
    const char* name;
    uint32_t W, H, mW, mH;
    std::vector<uint8_t> moves; // of each pair
    bool sharp, twoInOne;       // twoInOne: every other command list has two frames
    bool map = false;           // with a map in the interface, which scrolls: between two frames neither has it as it is
    bool xefgSplat = false;     // Sharper motion by XeFG's splat. With motion vectors of the output's size there's no other
    bool dot = false;           // no interface but a label and an aiming dot in the middle, where tiles meet, over a bright scene
};

// Cleaner UI over a scene that moves by a known amount with an interface that doesn't: the image in between is known. The same passes
// run twice, over their lists of tiles as the dll records them and over every tile, and have to leave the same.
bool RunCleanerUiCase(DeviceCtx& ctx, const W1dPsos& w1d, const ColSharpPsos& cs, const Tier4Psos& t4, const HudCase& hc)
{
    const uint32_t W = hc.W, H = hc.H, mW = hc.mW, mH = hc.mH, tx = (W + 15u) / 16u, ty = (H + 15u) / 16u, tiles = tx * ty;
    const bool fullMotion = mW == W && mH == H, xefgSplat = hc.sharp && (hc.xefgSplat || fullMotion);
    const uint32_t pairs = static_cast<uint32_t>(hc.moves.size());
    constexpr float Shift = 12.0f, Time = 0.5f;
    const auto kArgs = static_cast<D3D12_RESOURCE_STATES>(static_cast<uint32_t>(kRead) | static_cast<uint32_t>(D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT));

    auto scene = [](float x, float y, float* rgb) {
        rgb[0] = 0.45f + 0.18f * std::sin(x * 0.31f + 0.7f * std::sin(y * 0.11f)) + 0.17f * std::sin(x * 0.083f + y * 0.21f);
        rgb[1] = 0.45f + 0.18f * std::sin(x * 0.27f + y * 0.09f) + 0.17f * std::cos(x * 0.071f - y * 0.19f);
        rgb[2] = 0.45f + 0.18f * std::cos(x * 0.23f - y * 0.13f) + 0.17f * std::sin(x * 0.059f + y * 0.15f);
    };
    // The interface: a panel with lines, a translucent one, a thin translucent cross and a cyan mark. 0 where there's none. And with map
    // one that scrolls the other way, a quarter as fast
    const int32_t cx = int32_t(W / 2u), cy = int32_t(H / 2u);
    auto hud = [&](int32_t x, int32_t y, float* rgb, float offset) -> float {
        if (hc.dot)
        {
            // Something that only an interface can be, elsewhere: a dot alone may as well be of the scene (DeltaHudMask.hlsl, v17)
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
    auto frame = [&](float offset) {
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

    auto makeTex = [&](uint32_t w, uint32_t h, DXGI_FORMAT f, uint32_t bpp, const void* data) {
        auto t = ctx.CreateTex2D(w, h, f, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
        ctx.UploadTex2D(t.Get(), w, h, bpp, data, kRead);
        return t;
    };
    auto makeBuf = [&](const std::vector<uint32_t>& data, bool write) {
        auto b = ctx.CreateBuffer(data.size() * 4u, D3D12_HEAP_TYPE_DEFAULT,
            write ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
        ctx.UploadBuffer(b.Get(), data.data(), data.size() * 4u, write ? kWrite : kRead);
        return b;
    };
    constexpr size_t Guard = 64;
    auto guarded = [&](uint64_t bytes, uint32_t dirt) {
        std::vector<uint32_t> d(size_t(bytes / 4u) + Guard, dirt);
        std::fill(d.end() - Guard, d.end(), kGuardSentinel);
        return makeBuf(d, true);
    };

    // Two motions: the scene's, and none
    std::vector<float> dep(size_t(mW) * mH, 0.5f), noise(32u * 32u, 0.5f);
    ComPtr<ID3D12Resource> tMv[2], bStock[2], bCols[2];
    for (int m = 0; m < 2; ++m)
    {
        std::vector<float> mv(size_t(mW) * mH * 2u);
        if (m) for (size_t i = 0; i < mv.size(); i += 2u) mv[i] = -Shift * float(mW) / float(W);
        std::vector<uint32_t> stock, cols;
        CpuSplat(mW, mH, mv, dep, 1.0f - Time, 1.0f - Time, false, stock, cols);
        tMv[m] = makeTex(mW, mH, DXGI_FORMAT_R32G32_FLOAT, 8, mv.data());
        bStock[m] = makeBuf(stock, false);
        bCols[m] = makeBuf(cols, true);
    }
    std::vector<ComPtr<ID3D12Resource>> tFrame;
    std::vector<float> offsets{ 0.0f };
    for (uint32_t p = 0; p < pairs; ++p) offsets.push_back(offsets.back() + (hc.moves[p] ? Shift : 0.0f));
    for (uint32_t i = 0; i <= pairs; ++i)
        tFrame.push_back(i && offsets[i] == offsets[i - 1u] ? tFrame.back() : makeTex(W, H, DXGI_FORMAT_R10G10B10A2_UNORM, 4, frame(offsets[i]).data()));
    auto tDep = makeTex(mW, mH, DXGI_FORMAT_R32_FLOAT, 4, dep.data()), tNoise = makeTex(32, 32, DXGI_FORMAT_R32_FLOAT, 4, noise.data());
    auto tNet = makeTex(W / 2u, H / 2u, DXGI_FORMAT_R32G32B32A32_UINT, 16, std::vector<uint32_t>(size_t(W / 2u) * (H / 2u) * 4u).data());
    // As in RunSharpMotionTests: the warps along the motion vectors, half of each frame
    std::vector<uint32_t> bias(20u);
    for (uint32_t i = 0; i < 4u; ++i) bias[4u + i] = bias[16u + i] = FloatBits(10.0f);
    const uint32_t fW = W / 8u, fH = H / 8u;
    auto bFlow = makeBuf(std::vector<uint32_t>(size_t(fW + 1u) * (fH + 1u) * 2u + 16u), false), dummy = makeBuf(std::vector<uint32_t>(64u), true);
    auto dummyRead = makeBuf(std::vector<uint32_t>(64u), false);
    auto b18 = makeBuf(std::vector<uint32_t>(80u), false), b19 = makeBuf(std::vector<uint32_t>(20u), false), b20 = makeBuf(bias, false);
    auto map0 = guarded(OpticalD3d12Policy::OpticalMap0Bytes(mW, mH), 0u), map1 = guarded(OpticalD3d12Policy::OpticalMap1Bytes(mW, mH), 0u);

    // What Cleaner UI keeps: [0] by lists, [1] over every tile. New buffers of the dll are zeroes; what is only read after a first pair
    // has written it isn't left at that
    struct Kept { ComPtr<ID3D12Resource> lists, asMask, stamps, stats, mask[2], wide[2], ways[2], layer[2], scenes, out; } kept[2];
    const uint64_t listsBytes = OpticalD3d12Policy::HudListsBytes(tx, ty);
    // Where the tiles of a list are, in words, and behind the last list the stamps (DeltaHudLists.hlsli)
    const auto tilesAt = [&](uint32_t which) { return static_cast<uint32_t>(VulkanPolicy::DeltaHudListAt(VulkanPolicy::kHudLists) / 4u) + which * tiles; };
    for (auto& k : kept)
    {
        k.lists = guarded(listsBytes, 0u);
        k.asMask = guarded(listsBytes, 0u);
        k.stamps = guarded(OpticalD3d12Policy::HudWaysBytes(tx, ty), 0u);
        k.stats = guarded(256, 0xA5A5A5A5u);
        k.scenes = guarded(OpticalD3d12Policy::HudScenesBytes(W, H), 0xFFFFFFFFu);
        for (int i = 0; i < 2; ++i)
        {
            k.mask[i] = guarded(OpticalD3d12Policy::HudMaskBytes(W, H), 0xFFFFFFFFu);
            k.wide[i] = guarded(OpticalD3d12Policy::HudWideBytes(W, H), 0xFFFFFFFFu);
            k.ways[i] = guarded(OpticalD3d12Policy::HudWaysBytes(tx, ty), 0xFFFFFFFFu);
            k.layer[i] = guarded(OpticalD3d12Policy::HudLayerBytes(W, H), 0x7E007E00u); // NaN
        }
        k.out = ctx.CreateTex2D(W, H, DXGI_FORMAT_R10G10B10A2_UNORM, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, kWrite);
    }
    auto plainOut = ctx.CreateTex2D(W, H, DXGI_FORMAT_R10G10B10A2_UNORM, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, kWrite);
    // Every tile in the list of the layer: its header, then the tiles
    std::vector<uint32_t> all{ 64u, (tiles + 63u) / 64u, 1u, tiles };
    for (uint32_t i = 0; i < tiles; ++i) all.push_back(i % tx | (i / tx) << 16u);
    auto bAll = makeBuf(all, false);
    // And for a pair in which nothing moves: DeltaHudNear.hlsl leaves the tiles as they are that only have interface from before, or has
    // them copied. That isn't worked out again, so the list of every tile goes without them, or with that mark
    auto stillList = ctx.CreateBuffer(all.size() * 4u, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
    uint32_t* still = nullptr;
    CheckHr(stillList->Map(0, nullptr, reinterpret_cast<void**>(&still)), "MapStill");
    uint64_t kept0 = 0, held = 0;

    uint32_t w[51]{}, c[18]{};
    w[2] = W; w[3] = H; w[6] = W; w[7] = H; w[8] = W; w[9] = H;
    w[10] = FloatBits(1.0f / float(W)); w[11] = FloatBits(1.0f / float(H));
    w[12] = w[16] = mW; w[13] = w[17] = mH;
    w[20] = w[21] = FloatBits(1.0f - Time);
    w[26] = FloatBits(float(W) / float(mW)); w[27] = FloatBits(float(H) / float(mH));
    w[28] = W / 2u; w[29] = H / 2u; w[30] = W / 2u; w[31] = H / 2u;
    w[36] = fW; w[37] = fH; w[38] = W; w[39] = H;
    w[42] = w[44] = FloatBits(1.0f / float(W)); w[43] = w[45] = FloatBits(1.0f / float(H));
    w[46] = fW; w[47] = FloatBits(4.0f); w[50] = FloatBits(Time);
    c[12] = W; c[13] = H;
    auto upload = ctx.CreateBuffer(1280u + 256u * pairs, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
    uint8_t* up = nullptr;
    CheckHr(upload->Map(0, nullptr, reinterpret_cast<void**>(&up)), "MapUpload");
    const D3D12_GPU_VIRTUAL_ADDRESS upVa = upload->GetGPUVirtualAddress();
    uint32_t cb[64]{};
    OpticalD3d12Policy::PackD3d12MotionMapCbv(w, cb);
    std::memcpy(up, cb, 256);
    OpticalD3d12Policy::PackD3d12ComposeMapCbv(c, w, cb);
    std::memcpy(up + 256, cb, 256);
    const uint32_t jitter[2]{};
    OpticalD3d12Policy::SetXefgSplat(w, jitter, cb);
    std::memcpy(up + 1024u + 256u * pairs, cb, 256);
    const D3D12_GPU_VIRTUAL_ADDRESS composeVa = upVa + (xefgSplat ? 1024u + 256u * pairs : 256u);
    // mask, grow, near, tiles as OnDispatch counts them
    const uint32_t wideW = (W + 3u) / 4u, wideH = (H + 3u) / 4u;
    const D3D12_DISPATCH_ARGUMENTS args[8] = { { tx, ty, 1 }, { (wideW + 7u) / 8u, (wideH + 7u) / 8u, 1 }, { (tx + 7u) / 8u, (ty + 7u) / 8u, 1 },
        { (tx + 7u) / 8u, (ty + 7u) / 8u, 1 }, {}, {}, {}, {} }; // and of a window that is given up
    std::memcpy(up + 512, args, sizeof(args));
    uint32_t stamp = 0;
    for (uint32_t p = 0; p < pairs; ++p)
    {
        stamp = OpticalD3d12Policy::NextHudStamp(stamp);
        OpticalD3d12Policy::PackD3d12HudWarpCbv(w, stamp | (OpticalD3d12Policy::HudHistoryValid(p + 1u, p, true, true) ? 256u : 0u), true, cb);
        std::memcpy(up + 1024u + 256u * p, cb, 256);
    }

    Views views(ctx, 64u + pairs);
    const UINT vNet = views.Tex(tNet.Get());
    for (int i = 0; i < 4; ++i) views.Tex(tFrame[0].Get()); // t1..t4, the stored warps, not read
    const UINT v18 = views.Buffer(b18.Get(), 320, 16);
    views.Buffer(b19.Get(), 80, 16);
    views.Buffer(b20.Get(), 80, 16);
    const UINT vOut = views.Out(kept[0].out.Get());
    views.Out(kept[1].out.Get());
    views.Out(plainOut.Get());
    const UINT vMv = views.Tex(tMv[0].Get());
    views.Tex(tMv[1].Get());
    const UINT vDep = views.Tex(tDep.Get());
    UINT vFlow[2];
    for (int m = 0; m < 2; ++m)
    {
        vFlow[m] = views.Buffer(bFlow.Get(), size_t(fW) * fH * 8u, 0);
        views.Buffer(bStock[m].Get(), size_t(mW) * mH * 8u, 0);
    }
    const UINT vNoise = views.Tex(tNoise.Get());
    const UINT vFrame = views.used;
    for (auto& t : tFrame) views.Tex(t.Get());

    auto* list = ctx.list.Get();
    auto uav = [&](std::initializer_list<ID3D12Resource*> rs) {
        std::vector<D3D12_RESOURCE_BARRIER> b(rs.size());
        size_t n = 0;
        for (auto* r : rs) { b[n].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV; b[n++].UAV.pResource = r; }
        list->ResourceBarrier(static_cast<UINT>(n), b.data());
    };
    auto to = [&](ID3D12Resource* r, D3D12_RESOURCE_STATES a, D3D12_RESOURCE_STATES b) {
        D3D12_RESOURCE_BARRIER t{};
        t.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        t.Transition = { r, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, a, b };
        list->ResourceBarrier(1, &t);
    };
    auto va = [](const ComPtr<ID3D12Resource>& r) { return r->GetGPUVirtualAddress(); };
    uint32_t gx = 0, gy = 0, qx = 0, qy = 0;
    VulkanPolicy::OpticalMotionMapGroups(mW, mH, gx, gy);
    VulkanPolicy::OpticalComposeQuadGroups((W + 7u) / 8u, (H + 7u) / 8u, qx, qy);

    auto recordPasses = [&](Kept& k, uint32_t p, bool everyTile, bool givenUp) {
        const int m = hc.moves[p] ? 1 : 0, now = int(p & 1u), last = now ^ 1;
        const UINT64 count = 512u + (givenUp ? 48u : 0u);
        auto pass = [&](const ComPtr<ID3D12PipelineState>& pso, UINT i) {
            list->SetPipelineState(pso.Get());
            list->ExecuteIndirect(ctx.dispatchSig.Get(), 1, upload.Get(), count + i * 12u, nullptr, 0);
        };
        list->SetComputeRootSignature(t4.resetRs.Get());
        list->SetComputeRootUnorderedAccessView(0, va(k.lists));
        list->SetComputeRootUnorderedAccessView(1, va(k.stats));
        list->SetPipelineState(t4.resetLists.Get());
        list->Dispatch(1, 1, 1);
        uav({ k.lists.Get(), k.stats.Get() });
        auto bind = [&] {
            list->SetComputeRootSignature(t4.warpRs.Get());
            list->SetComputeRootDescriptorTable(0, views.At(vFlow[m]));
            list->SetComputeRootDescriptorTable(1, views.At(vFrame + p));
            list->SetComputeRootDescriptorTable(2, views.At(vFrame + p + 1u));
            list->SetComputeRootDescriptorTable(3, views.At(vMv + UINT(m)));
            list->SetComputeRootDescriptorTable(4, views.At(vDep));
            list->SetComputeRootConstantBufferView(6, upVa + 1024u + 256u * p);
            ID3D12Resource* roots[14] = { map0.Get(), map1.Get(), bCols[m].Get(), k.mask[last].Get(), k.mask[now].Get(), k.stamps.Get(), k.lists.Get(), k.stats.Get(),
                k.wide[last].Get(), k.wide[now].Get(), k.ways[last].Get(), k.ways[now].Get(), k.layer[last].Get(), k.layer[now].Get() };
            for (UINT i = 0; i < 14; ++i) list->SetComputeRootUnorderedAccessView(7 + i, roots[i]->GetGPUVirtualAddress());
            list->SetComputeRootShaderResourceView(21, va(dummyRead));
            list->SetComputeRootUnorderedAccessView(22, va(k.scenes));
            list->SetComputeRootShaderResourceView(23, va(bFlow));
        };
        bind();
        auto readLists = [&](D3D12_RESOURCE_STATES from) {
            to(k.lists.Get(), from, kArgs);
            list->SetComputeRootUnorderedAccessView(13, va(dummy));
            list->SetComputeRootShaderResourceView(21, va(k.lists));
        };
        auto writeLists = [&] {
            to(k.lists.Get(), kArgs, kWrite);
            list->SetComputeRootUnorderedAccessView(13, va(k.lists));
            list->SetComputeRootShaderResourceView(21, va(dummyRead));
        };
        pass(t4.mask, 0);
        uav({ k.mask[now].Get(), k.stamps.Get() });
        readLists(kWrite);
        pass(t4.grow, 1);
        uav({ k.wide[now].Get() });
        writeLists();
        pass(t4.nearPso, 2);
        uav({ k.ways[now].Get() });
        if (everyTile)
        {
            ID3D12Resource* every = bAll.Get();
            if (!hc.moves[p] && !hc.twoInOne)
            {
                ctx.SubmitAndWait();
                const auto l = AsWords(ctx.ReadbackBuffer(k.lists.Get(), listsBytes, kWrite));
                const auto w0 = AsWords(ctx.ReadbackBuffer(k.ways[last].Get(), size_t(tiles) * 4u, kWrite));
                uint32_t cbHud[64], count = 0u;
                std::memcpy(cbHud, up + 1024u + 256u * p, 256);
                for (uint32_t i = 0; i < tiles; ++i)
                {
                    uint32_t marks = 0u, has = 0u;
                    for (int32_t n = 0; n < 9; ++n)
                    {
                        const int32_t x = std::clamp(int32_t(i % tx) + n % 3 - 1, 0, int32_t(tx) - 1), y = std::clamp(int32_t(i / tx) + n / 3 - 1, 0, int32_t(ty) - 1);
                        const uint32_t had = l[tilesAt(VulkanPolicy::kHudLists) + uint32_t(y) * tx + uint32_t(x)];
                        if ((had & 255u) == (cbHud[31] & 255u)) marks |= had;
                        has = std::max(has, w0[size_t(y) * tx + size_t(x)] & 255u);
                    }
                    const bool rests = (marks & 768u) == 256u && cbHud[31] > 255u && has != 0u; // HudHeld without HudSeen, and something is known
                    ++(rests ? held : kept0);
                    still[4u + count++] = i % tx | (i / tx) << 16u | (rests ? 0x80000000u : 0u);
                }
                still[0] = 64u; still[1] = (count + 63u) / 64u; still[2] = 1u; still[3] = count;
                every = stillList.Get();
                ctx.ResetList();
                ID3D12DescriptorHeap* heaps[] = { views.heap.Get() };
                list->SetDescriptorHeaps(1, heaps);
                bind();
            }
            to(k.lists.Get(), kWrite, D3D12_RESOURCE_STATE_COPY_DEST);
            list->CopyBufferRegion(k.lists.Get(), 48, every, 0, 16);
            list->CopyBufferRegion(k.lists.Get(), UINT64(tilesAt(VulkanPolicy::kHudListTrial)) * 4u, every, 16, UINT64(tiles) * 4u);
            readLists(D3D12_RESOURCE_STATE_COPY_DEST);
        }
        else
            readLists(kWrite);
        list->SetPipelineState(t4.layer.Get());
        list->ExecuteIndirect(ctx.dispatchSig.Get(), 1, k.lists.Get(), 48, nullptr, 0);
        uav({ k.layer[now].Get(), k.ways[now].Get(), k.scenes.Get() });
        writeLists();
        pass(t4.tilesStats, 3);
    };
    auto recordCompose = [&](Kept& k, UINT output, uint32_t p, bool everyTile) {
        const int m = hc.moves[p] ? 1 : 0, now = int(p & 1u), last = now ^ 1;
        uav({ k.mask[now].Get(), k.wide[now].Get(), k.layer[now].Get() });
        if (everyTile)
        {
            // The tiles without interface, as a list of the ones with it
            to(k.lists.Get(), kWrite, D3D12_RESOURCE_STATE_COPY_SOURCE);
            to(k.asMask.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
            list->CopyBufferRegion(k.asMask.Get(), 16, k.lists.Get(), 0, 16);
            list->CopyBufferRegion(k.asMask.Get(), UINT64(tilesAt(VulkanPolicy::kHudListMask)) * 4u, k.lists.Get(), UINT64(tilesAt(VulkanPolicy::kHudListPlain)) * 4u, UINT64(tiles) * 4u);
            to(k.asMask.Get(), D3D12_RESOURCE_STATE_COPY_DEST, kArgs);
            to(k.lists.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, kArgs);
        }
        else
            to(k.lists.Get(), kWrite, kArgs);
        const UINT a = vFrame + p, b = a + 1u;
        const auto bind = [&](bool xefg) {
            list->SetComputeRootSignature(xefg ? t4.composeXefgRs.Get() : t4.composeRs.Get());
            SetComposeRoot(list, views, { vNet, v18, vOut + output, vNet, vNet, vNet, a, b, a, b, vMv + UINT(m), vNoise - 4u }, va(bFlow));
            list->SetComputeRootConstantBufferView(13, composeVa);
            ID3D12Resource* roots[8] = { map0.Get(), map1.Get(), bCols[m].Get(), k.mask[now].Get(), dummy.Get(), k.wide[now].Get(), k.layer[last].Get(), k.layer[now].Get() };
            for (UINT i = 0; i < 8; ++i)
                if (xefg && i == 2u) list->SetComputeRootShaderResourceView(16, va(bStock[m]));
                else list->SetComputeRootUnorderedAccessView(14 + i, roots[i]->GetGPUVirtualAddress());
        };
        bind(xefgSplat);
        auto draw = [&](const ComPtr<ID3D12PipelineState>& pso, const ComPtr<ID3D12Resource>& lists, UINT64 header) {
            list->SetComputeRootShaderResourceView(22, va(lists));
            list->SetPipelineState(pso.Get());
            list->ExecuteIndirect(ctx.dispatchSig.Get(), 1, lists.Get(), header, nullptr, 0);
        };
        const auto& masked = xefgSplat ? t4.xefgHud[fullMotion ? 1 : 0] : hc.sharp ? t4.sharpHud : t4.compHud;
        if (everyTile) draw(masked, k.asMask, 16);
        else draw(xefgSplat ? t4.xefgList[fullMotion ? 1 : 0] : hc.sharp ? t4.sharpList : t4.compList, k.lists, 0);
        draw(masked, k.lists, 16);
        if (xefgSplat) bind(false);
        draw(t4.compLayer, k.lists, 32);
        to(k.lists.Get(), kArgs, kWrite);
        if (everyTile) to(k.asMask.Get(), kArgs, D3D12_RESOURCE_STATE_COMMON);
    };
    auto recordMap = [&](uint32_t p) {
        const int m = hc.moves[p] ? 1 : 0;
        uav({ map0.Get(), map1.Get() });
        list->SetComputeRootSignature(fullMotion ? w1d.warpRs.Get() : cs.warp2Rs.Get());
        list->SetComputeRootDescriptorTable(0, views.At(vFlow[m]));
        list->SetComputeRootDescriptorTable(3, views.At(vMv + UINT(m)));
        list->SetComputeRootDescriptorTable(4, views.At(vDep));
        list->SetComputeRootConstantBufferView(6, upVa);
        list->SetComputeRootUnorderedAccessView(7, va(map0));
        list->SetComputeRootUnorderedAccessView(8, va(map1));
        if (!fullMotion)
        {
            list->SetComputeRootUnorderedAccessView(9, va(bCols[m]));
            for (UINT u = 10; u <= 20; ++u) list->SetComputeRootUnorderedAccessView(u, va(dummy));
        }
        list->SetPipelineState(fullMotion ? w1d.motionMapFull.Get() : cs.motionMapCols.Get());
        list->Dispatch(gx, gy, 1);
        uav({ map0.Get(), map1.Get() });
    };
    auto recordPlain = [&](uint32_t p) {
        const int m = hc.moves[p] ? 1 : 0;
        const UINT a = vFrame + p, b = a + 1u;
        list->SetComputeRootSignature(xefgSplat ? cs.compose2XefgRs.Get() : hc.sharp ? cs.compose2Rs.Get() : w1d.composeRs.Get());
        SetComposeRoot(list, views, { vNet, v18, vOut + 2u, vNet, vNet, vNet, a, b, a, b, vMv + UINT(m), vNoise - 4u }, va(bFlow));
        list->SetComputeRootConstantBufferView(13, composeVa);
        list->SetComputeRootUnorderedAccessView(14, va(map0));
        list->SetComputeRootUnorderedAccessView(15, va(map1));
        if (hc.sharp)
        {
            if (xefgSplat) list->SetComputeRootShaderResourceView(16, va(bStock[m]));
            else list->SetComputeRootUnorderedAccessView(16, va(bCols[m]));
            for (UINT u = 17; u <= 21; ++u) list->SetComputeRootUnorderedAccessView(u, va(dummy));
        }
        list->SetPipelineState(xefgSplat ? cs.xefgQuads[fullMotion ? 1 : 0].Get() : hc.sharp ? cs.sharpQuads.Get() : w1d.composeQuads.Get());
        list->Dispatch(qx, qy, 1);
    };

    uint64_t lit = 0, shifting = 0, byLayer = 0, debug = 0, badTiles = 0, ways = 0, lists2 = 0, better = 0, worse = 0, stillWrong = 0;
    double most[3] = { 0.0, 0.0, 0.0 }; // tiles of a moving pair, in %: by the mask, by the layer, and of what goes through the layer's pass
    double hudOff = 0.0, hudOn = 0.0;
    uint64_t hudCount = 0;
    Diff routes{};
    bool firstAll = true;
    for (uint32_t p = 0; p < pairs; ++p)
    {
        const bool open = !(hc.twoInOne && (p & 1u));
        const bool submit = !(hc.twoInOne && !(p & 1u) && p + 1u < pairs);
        if (open)
        {
            ctx.ResetList();
            ID3D12DescriptorHeap* heaps[] = { views.heap.Get() };
            list->SetDescriptorHeaps(1, heaps);
        }
        recordMap(p);
        recordPlain(p);
        for (int e = 0; e < 2; ++e)
        {
            recordPasses(kept[e], p, e != 0, false);
            recordCompose(kept[e], UINT(e), p, e != 0);
        }
        if (!submit) continue;
        ctx.SubmitAndWait();

        const int now = int(p & 1u);
        const auto L = AsWords(ctx.ReadbackBuffer(kept[0].lists.Get(), listsBytes, kWrite));
        const auto S = AsWords(ctx.ReadbackBuffer(kept[0].stats.Get(), 32, kWrite));
        std::vector<uint8_t> seen(tiles);
        for (uint32_t l = 0; l < 3u; ++l)
            for (uint32_t i = 0; i < std::min(L[l * 4u + 3u], tiles); ++i)
            {
                // The bits that aren't the tile's are for the ones by the layer: over a light, and with interface that moves
                const uint32_t t = L[tilesAt(l) + i], x = t & 0x7FFFu, y = t >> 16u & 0x7FFFu;
                if (x < tx && y < ty && (l == 2u || !(t & 0x80008000u))) ++seen[size_t(y) * tx + x]; else ++badTiles;
                lit += t >> 31u; shifting += t >> 15u & 1u; byLayer += l == 2u;
            }
        for (const uint8_t n : seen) badTiles += n != 1u;
        for (uint32_t l = 0; l < VulkanPolicy::kHudLists; ++l) lists2 += L[l * 4u] != 64u || L[l * 4u + 1u] != (L[l * 4u + 3u] + 63u) / 64u || L[l * 4u + 2u] != 1u;
        lists2 += S[2] != tiles || S[4] != L[11] || S[0] + S[1] != L[7] + L[11];
        if (p == 0u) firstAll = L[15] == tiles;
        const auto w0 = AsWords(ctx.ReadbackBuffer(kept[0].ways[now].Get(), size_t(tiles) * 4u, kWrite)), w1 = AsWords(ctx.ReadbackBuffer(kept[1].ways[now].Get(), size_t(tiles) * 4u, kWrite));
        for (size_t i = 0; i < w0.size(); ++i) ways += w0[i] != w1[i];

        const auto on = AsWords(ctx.ReadbackTex2D(kept[0].out.Get(), W, H, 4, kWrite)), every = AsWords(ctx.ReadbackTex2D(kept[1].out.Get(), W, H, 4, kWrite));
        const auto off = AsWords(ctx.ReadbackTex2D(plainOut.Get(), W, H, 4, kWrite));
        if (gImages) { gImages->push_back(on); gImages->push_back(off); }
        const Diff d = Compare(on, every, true);
        routes.maxDiff = std::max(routes.maxDiff, d.maxDiff);
        routes.different = std::max(routes.different, d.different);
        if (!hc.moves[p])
        {
            stillWrong += Compare(on, off, true).maxDiff > 1u;
            continue;
        }
        most[0] = std::max(most[0], 100.0 * L[7] / tiles);
        most[1] = std::max(most[1], 100.0 * L[11] / tiles);
        if (p > 1u) most[2] = std::max(most[2], 100.0 * L[15] / tiles);
        if (p < 6u || !hc.moves[p - 4u]) continue; // it takes some pairs to find it
        const auto real = frame(offsets[p] + Shift * Time);
        auto away = [&](const std::vector<uint32_t>& image, size_t i) {
            double sum = 0.0;
            for (uint32_t s = 0; s < 30u; s += 10u) sum += std::abs(int32_t((image[i] >> s) & 1023u) - int32_t((real[i] >> s) & 1023u));
            return sum / 3.0;
        };
        for (uint32_t by = 1; by + 1u < H / 8u; ++by)
            for (uint32_t bx = 2; bx + 2u < W / 8u; ++bx)
            {
                double a = 0.0, b = 0.0;
                for (uint32_t i = 0; i < 64u; ++i)
                {
                    const size_t at = size_t(by * 8u + i / 8u) * W + bx * 8u + i % 8u;
                    const double x = away(off, at), y = away(on, at);
                    a += x; b += y;
                    if (nearHud[at]) { hudOff += x; hudOn += y; ++hudCount; }
                }
                if (std::abs(a - b) > 16.0 * 64.0) ++(b < a ? better : worse);
            }
    }

    // A window that is given up: the lists stay empty, and nothing of the layer is written
    const auto before = AsWords(ctx.ReadbackBuffer(kept[0].layer[(pairs - 1u) & 1u].Get(), OpticalD3d12Policy::HudLayerBytes(W, H), kWrite));
    ctx.ResetList();
    ID3D12DescriptorHeap* heaps[] = { views.heap.Get() };
    list->SetDescriptorHeaps(1, heaps);
    recordPasses(kept[0], pairs - 1u, false, true);
    ctx.SubmitAndWait();
    const auto L = AsWords(ctx.ReadbackBuffer(kept[0].lists.Get(), 64, kWrite));
    const bool givenUp = !L[1] && !L[3] && !L[5] && !L[7] && !L[9] && !L[11] && !L[13] && !L[15] &&
        before == AsWords(ctx.ReadbackBuffer(kept[0].layer[(pairs - 1u) & 1u].Get(), OpticalD3d12Policy::HudLayerBytes(W, H), kWrite));

    uint64_t past = 0;
    auto check = [&](ID3D12Resource* r) {
        const auto v = AsWords(ctx.ReadbackBuffer(r, r->GetDesc().Width, kWrite));
        for (size_t i = v.size() - Guard; i < v.size(); ++i) past += v[i] != kGuardSentinel;
    };
    check(map0.Get());
    check(map1.Get());
    for (auto& k : kept)
    {
        for (auto* r : { k.lists.Get(), k.stamps.Get(), k.stats.Get(), k.scenes.Get() }) check(r);
        for (int i = 0; i < 2; ++i) for (auto* r : { k.mask[i].Get(), k.wide[i].Get(), k.ways[i].Get(), k.layer[i].Get() }) check(r);
    }
    debug += DrainDebugErrors(ctx.infoQueue.Get());

    const double gain = hudOff > 0.0 ? 100.0 * (1.0 - hudOn / hudOff) : 0.0;
    const bool same = hc.sharp ? routes.different * 1000u <= uint64_t(W) * H && routes.maxDiff <= 40u : routes.different <= 20u && routes.maxDiff <= 1u;
    const bool ok = !debug && !badTiles && !lists2 && !ways && !past && !stillWrong && firstAll && givenUp && same && most[0] > 0.0 &&
        (!hudCount || (gain >= (hc.map ? 25.0 : 40.0) && worse * (hc.map ? 5u : 10u) <= better && most[1] > 0.0)) && hc.map == (shifting != 0u) &&
        (!kept0 || held > 0u); // with pairs in which nothing moves
    std::printf("cleaner ui %-9s: pairs=%u tiles=%u mask=%.1f%% layer=%.1f%% (%.0f%% over a light, %.0f%% moving) trial=%.1f%% | bad tiles=%llu headers=%llu ways=%llu past=%llu still=%llu first=%d given up=%d debug=%llu"
        " | against every tile: %llu px, max %u | interface: off=%.1f on=%.1f (%.0f%% less), blocks better=%llu worse=%llu | left as they are=%llu | %s\n",
        hc.name, pairs, tiles, most[0], most[1], 100.0 * double(lit) / double(std::max<uint64_t>(byLayer, 1u)), 100.0 * double(shifting) / double(std::max<uint64_t>(byLayer, 1u)),
        most[2], static_cast<unsigned long long>(badTiles), static_cast<unsigned long long>(lists2),
        static_cast<unsigned long long>(ways), static_cast<unsigned long long>(past), static_cast<unsigned long long>(stillWrong), firstAll, givenUp,
        static_cast<unsigned long long>(debug), static_cast<unsigned long long>(routes.different), routes.maxDiff,
        hudCount ? hudOff / double(hudCount) : 0.0, hudCount ? hudOn / double(hudCount) : 0.0, gain,
        static_cast<unsigned long long>(better), static_cast<unsigned long long>(worse), static_cast<unsigned long long>(held), ok ? "OK" : "FAIL");
    std::fflush(stdout);
    return ok;
}

// KernelCreate.h: a kernel that the device refuses, one that it takes the second time, and the module in the log. The debug layer has something
// to say about the refused one, which isn't an error here
bool RunKernelCreateTest(DeviceCtx& ctx, ID3D12RootSignature* rs, const std::vector<uint8_t>& dxil)
{
    auto* const device = ctx.device.Get();
    void** const vtable = *reinterpret_cast<void***>(device);
    const xefg_kernel_create::Methods methods{ vtable[xefg_kernel_create::PipelineSlot], vtable[xefg_kernel_create::RootSignatureSlot] };
    std::vector<std::string> lines;
    const auto log = [&](const std::string& l) { lines.push_back(l); };
    int calls = 0;
    auto make = [&](size_t bytes) {
        D3D12_COMPUTE_PIPELINE_STATE_DESC d{};
        d.pRootSignature = rs;
        d.CS = { dxil.data(), bytes };
        ComPtr<ID3D12PipelineState> pso;
        ++calls;
        return device->CreateComputePipelineState(&d, IID_PPV_ARGS(&pso));
    };
    const auto has = [&](size_t i, const char* text) { return i < lines.size() && lines[i].find(text) != std::string::npos; };
    const HRESULT refused = xefg_kernel_create::Twice(device, methods, "cut", true, [&] { return make(dxil.size() / 2u); }, log);
    const bool cut = FAILED(refused) && calls == 2 && lines.size() == 2u && has(0, "\"trying_again\"") && has(1, "\"failed\"") && has(1, "\"call_of\":\"") &&
        !has(1, "\"call_of\":\"none\"") && !has(1, "\"call_of\":\"unknown\"");
    const std::string told = lines.empty() ? std::string{} : lines.back();
    lines.clear();
    calls = 0;
    const HRESULT second = xefg_kernel_create::Twice(device, methods, "second", true, [&] { return calls++ ? make(dxil.size()) : E_FAIL; }, log);
    const bool later = SUCCEEDED(second) && lines.size() == 2u && has(1, "\"created_the_second_time\"");
    lines.clear();
    calls = 0;
    const bool once = SUCCEEDED(xefg_kernel_create::Twice(device, methods, "once", true, [&] { return make(dxil.size()); }, log)) && calls == 1 && lines.empty();
    DrainDebugErrors(ctx.infoQueue.Get());
    const bool ok = cut && later && once;
    std::printf("kernel create: refused twice=%d, the second time=%d, at once=%d | {%s} | %s\n", cut, later, once, told.c_str(), ok ? "OK" : "FAIL");
    return ok;
}

bool RunCleanerUiTests(DeviceCtx& ctx, const W1dPsos& w1d, const ColSharpPsos& cs, const Tier4Psos& t4)
{
    std::vector<uint8_t> turns(84, 1); // turning, still and turning again
    std::fill(turns.begin() + 34, turns.begin() + 54, uint8_t(0));
    std::vector<uint8_t> mapTurns(48, 1); // those of VkComposeCompare's: what it finds has to be the same there
    std::fill(mapTurns.begin() + 20, mapTurns.begin() + 32, uint8_t(0));
    const std::vector<uint8_t> few(4, 1);
    const HudCase cases[] = {
        { "turning", 384, 216, 192, 108, turns, false, false },
        { "sharp", 384, 216, 192, 108, turns, true, false },
        { "map", 384, 216, 192, 108, mapTurns, false, false, true },
        { "dot", 384, 216, 192, 108, mapTurns, false, false, false, false, true },
        { "dot_corner", 384, 224, 192, 112, mapTurns, true, false, false, false, true },
        { "sharp_xefg", 384, 216, 192, 108, std::vector<uint8_t>(12, 1), true, false, false, true },
        { "full", 384, 216, 384, 216, std::vector<uint8_t>(12, 1), false, false },
        { "full_sharp", 384, 216, 384, 216, std::vector<uint8_t>(12, 1), true, false },
        { "two", 384, 216, 192, 108, std::vector<uint8_t>(12, 1), false, true },
        { "ratio_15", 960, 540, 640, 360, few, false, false },
        { "1366x768", 1366, 768, 683, 384, few, false, false },
        { "1912x1080", 1912, 1080, 956, 540, few, false, false },
        { "1080p", 1920, 1080, 960, 540, few, false, true },
    };
    int failed = 0;
    for (const auto& hc : cases) failed += !RunCleanerUiCase(ctx, w1d, cs, t4, hc);
    return failed == 0;
}

// Delta-FG's faster kernels for model 18's networks (Dp4aFastKernels.h) against upstream's, on random tensors and weights, with the root
// signature in each DXIL, the constants of Dp4aNetworkPort.cpp and the groups that the mod dispatches. Both have to leave the same bytes,
// and both are held against the sums themselves, done here.
enum class NetKind : uint8_t { Conv, Pool, Up, UpTex }; // Pool: reads XeFG's texture. Up: with a skip buffer. UpTex: with XeFG's textures

struct NetCase
{
    uint32_t item;
    NetKind kind;
    uint32_t cin, cout, stride;
    PortDotConv upstream; // Conv only: the kernel it stands in for, 1440p's in waves of 32. The U-Net's is built like the faster one
};

constexpr NetCase kNetCases[] = {
    { 0, NetKind::Conv, 112, 224, 2, { nullptr, 0, 8, 1, 32, 9, 9 } },
    { 1, NetKind::Conv, 32, 64, 2, { nullptr, 0, 8, 1, 32, 2, 1 } },
    { 2, NetKind::Conv, 64, 64, 1, { nullptr, 0, 16, 1, 32, 3, 3 } },
    { 3, NetKind::Pool, 16, 16, 2, {} },
    { 4, NetKind::Up, 32, 32, 1, {} },
    { 5, NetKind::Up, 16, 16, 1, {} },
    { 6, NetKind::UpTex, 16, 16, 1, {} },
};
static_assert(std::size(kNetCases) == xefg_dp4a_fast::kItemCount);

struct NetTensor
{
    uint32_t width = 0, height = 0, padded = 0, rows = 0, blocks = 0;
    std::vector<uint8_t> bytes;

    // As EnsureTensor makes them, but nothing in them is zero: a read at another place than upstream's changes the sums
    static NetTensor Random(uint32_t w, uint32_t h, uint32_t channels, uint32_t halo, std::mt19937& rng)
    {
        NetTensor t{ w, h, (w + 15u) / 16u * 16u + 18u, h + halo, channels / 16u, {} };
        t.bytes.resize(size_t(t.blocks) * t.rows * t.padded * 16u + 65536u);
        for (auto& b : t.bytes) b = static_cast<uint8_t>(rng());
        return t;
    }
    // Byte c of block cb at pixel (x, y) of the image; (-1, -1) is the first one of the halo
    int At(uint32_t cb, int x, int y, uint32_t c) const
    {
        return static_cast<int8_t>(bytes[((size_t(cb) * rows + size_t(y + 1)) * padded + size_t(x + 1)) * 16u + c]);
    }
};

bool RunNetworkCase(DeviceCtx& ctx, const NetCase& nc, const fs::path& dir, uint32_t outW, uint32_t outH, uint32_t seed)
{
    const auto& item = xefg_dp4a_fast::kItems[nc.item];
    const std::string file = std::string(item.name) + ".dxil";
    const bool unet = nc.kind != NetKind::Conv, pool = nc.kind == NetKind::Pool, up = nc.kind == NetKind::Up || nc.kind == NetKind::UpTex;
    const bool texIn = nc.kind == NetKind::Pool || nc.kind == NetKind::UpTex, texOut = nc.kind == NetKind::UpTex;
    std::mt19937 rng(seed);
    const uint32_t halo = unet ? 4u : 2u;
    const uint32_t inW = up ? (outW + 1u) / 2u : outW * nc.stride, inH = up ? (outH + 1u) / 2u : outH * nc.stride;
    // One less than twice the output, as a pooling or strided layer of an odd input: the last column and row reach into the halo
    const uint32_t texW = up ? outW : inW - 1u, texH = up ? outH : inH - 1u;
    const NetTensor in = NetTensor::Random(inW, inH, nc.cin, halo, rng);
    const NetTensor skip = NetTensor::Random(outW, outH, nc.cin, halo, rng);
    NetTensor out = NetTensor::Random(outW, outH, nc.cout, halo, rng);
    std::vector<uint8_t> weights(size_t(nc.cout) * nc.cin * 9u), tex(size_t(texW) * texH * 16u), outTexInit(size_t(outW) * outH * 16u, 0xA5);
    for (auto& b : weights) b = static_cast<uint8_t>(rng());
    for (auto& b : tex) b = static_cast<uint8_t>(rng());
    // Conv: bias and the scale of negative sums per channel. U-Net: all scales, then all biases, as floats
    std::vector<uint32_t> params(size_t(nc.cout) * 2u);
    const float unit = 40.0f / (5461.0f * std::sqrt(9.0f * float(nc.cin))); // the sums' spread to about 40 steps of the output
    for (uint32_t c = 0; c < nc.cout; ++c)
    {
        const float r0 = float(rng() % 1000u) / 1000.0f, r1 = float(rng() % 1000u) / 1000.0f;
        if (unet)
        {
            const float scale = unit * (0.5f + r0), bias = 40.0f * r1;
            std::memcpy(&params[c], &scale, 4);
            std::memcpy(&params[nc.cout + c], &bias, 4);
        }
        else
        {
            params[2u * c] = static_cast<uint32_t>(static_cast<int>((r0 - 0.5f) * 100000.0f));
            params[2u * c + 1u] = static_cast<uint32_t>(static_cast<int>(r1 * 16.0f) - 4);
        }
    }
    const uint32_t shiftPos = 14u, shiftNeg = 15u, posScale = static_cast<uint32_t>(unit * float(1u << shiftPos) + 0.5f) + 1u, clampV = 1u << 21;

    const auto buffer = [&](const void* data, size_t bytes, D3D12_RESOURCE_STATES state) {
        auto b = ctx.CreateBuffer(bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
        ctx.UploadBuffer(b.Get(), data, bytes, state);
        return b;
    };
    const auto bIn = buffer(in.bytes.data(), in.bytes.size(), kWrite);
    const auto bSkip = buffer(skip.bytes.data(), skip.bytes.size(), kWrite);
    const auto bWeights = buffer(weights.data(), weights.size(), kRead);
    const auto bParams = buffer(params.data(), params.size() * 4u, kRead);
    ComPtr<ID3D12Resource> tIn;
    if (texIn)
    {
        tIn = ctx.CreateTex2D(texW, texH, DXGI_FORMAT_R32G32B32A32_UINT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON);
        ctx.UploadTex2D(tIn.Get(), texW, texH, 16u, tex.data(), kRead);
    }

    const xefg_dp4a_fast::Kernels fastKernels{};
    std::vector<uint8_t> images[2]; // upstream's, the faster one's
    for (int i = 0; i < 2; ++i)
    {
        const auto dxil = ReadFileBytes(dir / (i ? "fast" : "upstream") / file);
        ComPtr<ID3D12RootSignature> rs;
        CheckHr(ctx.device->CreateRootSignature(0, dxil.data(), dxil.size(), IID_PPV_ARGS(&rs)), "CreateRootSignature of a network kernel");
        const auto pso = CreateCheckedPso(ctx, rs.Get(), dxil, item.name);
        const auto bOut = buffer(out.bytes.data(), out.bytes.size(), kWrite);
        ComPtr<ID3D12Resource> tOut;
        if (texOut)
        {
            tOut = ctx.CreateTex2D(outW, outH, DXGI_FORMAT_R32G32B32A32_UINT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
            ctx.UploadTex2D(tOut.Get(), outW, outH, 16u, outTexInit.data(), kWrite);
        }
        Views views(ctx);
        const UINT vIn = tIn ? views.Tex(tIn.Get()) : 0u, vOut = tOut ? views.Out(tOut.Get()) : 0u;

        ctx.ResetList();
        ID3D12DescriptorHeap* heaps[] = { views.heap.Get() };
        ctx.list->SetDescriptorHeaps(1, heaps);
        ctx.list->SetComputeRootSignature(rs.Get());
        ctx.list->SetPipelineState(pso.Get());
        xefg_network_port::DotGroups groups{};
        if (!unet)
        {
            const uint32_t k[12] = { outW, outH, out.padded, posScale, shiftPos | shiftNeg << 8, 0u, in.height, in.padded, clampV, 0u, 0u, 0u };
            ctx.list->SetComputeRoot32BitConstants(0, 12, k, 0);
            ctx.list->SetComputeRootShaderResourceView(3, bParams->GetGPUVirtualAddress());
            ctx.list->SetComputeRootUnorderedAccessView(4, bOut->GetGPUVirtualAddress());
            const PortDotConv& fast = nc.item == 0u ? fastKernels.coarseDown : nc.item == 1u ? fastKernels.refineDown : fastKernels.refineConv;
            groups = xefg_network_port::ConvDotGroups(i ? fast : nc.upstream, outW, outH, nc.cout);
        }
        else
        {
            const uint32_t k[12] = { pool ? 2u * outW : outW, pool ? 2u * outH : outH, texOut ? 0u : out.padded, 0u, pool ? 0u : in.rows,
                pool ? 0u : in.padded, outW, outH, texOut ? 0u : out.rows, 0u, nc.kind == NetKind::Up ? skip.padded : 0u,
                nc.kind == NetKind::Up ? skip.rows : 0u };
            ctx.list->SetComputeRoot32BitConstants(0, 12, k, 0);
            ctx.list->SetComputeRootShaderResourceView(3, bParams->GetGPUVirtualAddress());
            ctx.list->SetComputeRootShaderResourceView(4, bParams->GetGPUVirtualAddress() + nc.cout * 4u);
            ctx.list->SetComputeRootUnorderedAccessView(5, bOut->GetGPUVirtualAddress());
            if (texIn) ctx.list->SetComputeRootDescriptorTable(6, views.At(vIn));
            else ctx.list->SetComputeRootUnorderedAccessView(6, bSkip->GetGPUVirtualAddress());
            if (texOut) ctx.list->SetComputeRootDescriptorTable(7, views.At(vOut));
            groups = xefg_network_port::UNetDotGroups(fastKernels.unet[item.unetLayer], outW, outH, nc.cout);
        }
        ctx.list->SetComputeRootUnorderedAccessView(1, bIn->GetGPUVirtualAddress());
        ctx.list->SetComputeRootShaderResourceView(2, bWeights->GetGPUVirtualAddress());
        ctx.list->Dispatch(groups.x, groups.y, 1);
        ctx.SubmitAndWait();
        images[i] = texOut ? ctx.ReadbackTex2D(tOut.Get(), outW, outH, 16u, kWrite) : ctx.ReadbackBuffer(bOut.Get(), out.bytes.size(), kWrite);
    }

    // What a kernel reads at conv position (x, y) of block cb, channel c: PortConvDot.comp's and PortUNetConvDot.comp's comments
    const auto act = [&](uint32_t cb, int x, int y, uint32_t c) -> int {
        const auto texel = [&](int tx, int ty) -> int {
            return tx < 0 || ty < 0 || tx >= int(texW) || ty >= int(texH) ? 0 : tex[(size_t(ty) * texW + size_t(tx)) * 16u + c];
        };
        if (!unet) return in.At(cb, x, y, c);
        if (pool)
        {
            // + 0x80808080 on whole dwords: the carry of a byte goes into the next one
            uint32_t w = 0u;
            if (x >= 0 && y >= 0 && x < int(texW) && y < int(texH)) std::memcpy(&w, &tex[(size_t(y) * texW + size_t(x)) * 16u + (c & ~3u)], 4);
            w += 0x80808080u;
            return static_cast<int8_t>(w >> (8u * (c & 3u)));
        }
        if (x < 0 || y < 0 || x >= int(outW) || y >= int(outH)) return 0;
        const int nx = x >> 1, ny = y >> 1, fx = (x & 1) ? nx + 1 : nx - 1, fy = (y & 1) ? ny + 1 : ny - 1;
        const int sum = in.At(cb, nx, ny, c) * 9 + in.At(cb, fx, fy, c) + (in.At(cb, nx, fy, c) + in.At(cb, fx, ny, c)) * 3;
        const int base = texIn ? static_cast<int8_t>(texel(x, y)) : skip.At(cb, x, y, c);
        return std::clamp(base + sum / 16, 0, 127);
    };
    const auto conv = [&](uint32_t oc, int x, int y) -> int {
        int sum = 0;
        for (uint32_t tap = 0; tap < 9u; ++tap)
            for (uint32_t cb = 0; cb < nc.cin / 16u; ++cb)
                for (uint32_t c = 0; c < 16u; ++c)
                    sum += act(cb, x - 1 + int(tap % 3u), y - 1 + int(tap / 3u), c) *
                        static_cast<int8_t>(weights[((oc / 16u) * (9u * (nc.cin / 16u) * 256u) + (oc % 16u) * 16u + (tap * (nc.cin / 16u) + cb) * 256u) + c]);
        return sum;
    };
    uint32_t wrong = 0, off = 0, checked = 0;
    std::array<bool, 256> seen{};
    for (uint32_t n = 0; n < 400u; ++n)
    {
        const uint32_t x = n < 8u ? (n & 1u ? outW - 1u : 0u) : rng() % outW, y = n < 8u ? (n & 2u ? outH - 1u : 0u) : rng() % outH, oc = rng() % nc.cout;
        int v = 0;
        if (!unet)
        {
            const int s = conv(oc, int(x * nc.stride), int(y * nc.stride)) + static_cast<int>(params[2u * oc]);
            const int c = std::clamp(s, -int(clampV), int(clampV) - 1), neg = static_cast<int>(params[2u * oc + 1u]);
            v = std::clamp(((int(posScale) * std::max(c, 0) + (1 << (shiftPos - 1u))) >> shiftPos) + ((std::min(c, 0) * neg + (1 << (shiftNeg - 1u))) >> shiftNeg), -128, 127);
        }
        else
        {
            int s = std::numeric_limits<int>::min();
            for (uint32_t q = 0; q < (pool ? 4u : 1u); ++q)
                s = std::max(s, conv(oc, int(pool ? 2u * x + (q & 1u) : x), int(pool ? 2u * y + (q >> 1) : y)));
            float scale = 0.0f, bias = 0.0f;
            std::memcpy(&scale, &params[oc], 4);
            std::memcpy(&bias, &params[nc.cout + oc], 4);
            v = std::clamp(int(float(s) * scale + bias), 0, 127);
        }
        const size_t at = texOut ? (size_t(y) * outW + x) * 16u + oc : ((size_t(oc / 16u) * out.rows + y + 1u) * out.padded + x + 1u) * 16u + oc % 16u;
        const int got = static_cast<int8_t>(images[1][at]);
        seen[static_cast<uint8_t>(got)] = true;
        ++checked;
        // The U-Net's scaling is in floats: a driver may fuse the multiply and the add
        if (std::abs(got - v) > (unet ? 1 : 0)) ++off;
        if (got != v) ++wrong;
    }
    size_t apart = 0;
    for (size_t i = 0; i < images[0].size(); ++i) apart += images[0][i] != images[1][i] ? 1u : 0u;
    // Enough different values to have tested something. One pixel has as many as the layer has channels
    const auto values = std::count(seen.begin(), seen.end(), true);
    const auto enough = static_cast<std::ptrdiff_t>((std::min)(32u, outW * outH * nc.cout / 2u));
    const uint32_t debug = static_cast<uint32_t>(DrainDebugErrors(ctx.infoQueue.Get()));
    const bool ok = images[0].size() == images[1].size() && !apart && !off && wrong * 20u <= checked && values >= enough && !debug;
    std::printf("%-18s %3ux%-3u: %zu of %zu bytes differ from upstream's kernel, %u of %u from the sums (%u by more than rounding), %d values, debug=%u | %s\n",
        item.name, outW, outH, apart, images[1].size(), wrong, checked, off, int(values), debug, ok ? "OK" : "FAIL");
    return ok;
}

bool RunNetworkTests(DeviceCtx& ctx, const fs::path& dir)
{
    D3D12_FEATURE_DATA_D3D12_OPTIONS1 waves{};
    CheckHr(ctx.device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, &waves, sizeof(waves)), "CheckFeatureSupport(OPTIONS1)");
    D3D12_FEATURE_DATA_SHADER_MODEL sm{ D3D_SHADER_MODEL_6_6 };
    const bool sm66 = SUCCEEDED(ctx.device->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof(sm))) && sm.HighestShaderModel >= D3D_SHADER_MODEL_6_6;
    uint32_t lanes = 0;
    for (const uint32_t s : { 32u, 8u, 4u })
        if (!lanes && waves.WaveOps && s >= waves.WaveLaneCountMin && s <= waves.WaveLaneCountMax && fs::is_directory(dir / std::to_string(s) / "upstream")) lanes = s;
    if (!lanes || !sm66)
    {
        std::printf("network kernels: NOT RUN, %s has waves of %u to %u and shader model 6.6 %d\n", ctx.adapterName.c_str(), waves.WaveLaneCountMin, waves.WaveLaneCountMax, sm66 ? 1 : 0);
        return false;
    }
    std::printf("network kernels in waves of %u (the mod's: 32), the same threads per group:\n", lanes);
    bool ok = true;
    for (const NetCase& nc : kNetCases)
    {
        // More than a group of the largest kernel, a width that isn't a multiple of 16, and less than one group
        const bool wide = nc.item == 0u;
        ok = RunNetworkCase(ctx, nc, dir / std::to_string(lanes), wide ? 41u : 83u, wide ? 23u : 45u, 11u + nc.item) && ok;
        ok = RunNetworkCase(ctx, nc, dir / std::to_string(lanes), 17u, 9u, 31u + nc.item) && ok;
        ok = RunNetworkCase(ctx, nc, dir / std::to_string(lanes), 1u, 1u, 51u + nc.item) && ok;
    }
    std::printf("network kernels: %zu kernels, 3 sizes each | %s\n", std::size(kNetCases), ok ? "OK" : "FAIL");
    return ok;
}

// DX-W: the four compositions that have a version in waves of 32, against the ones whose wave size the driver chooses. The same tests
// run with both and have to leave the same images. dir has a folder with the DXIL for each wave size: an adapter without waves of 32
// (WARP) takes the largest it has, which goes the same way through shader model 6.6 but says nothing about 32.
bool RunWaveTests(DeviceCtx& ctx, const W1dPsos& w1d, const ColSharpPsos& cs, const Tier4Psos& t4, const fs::path& dir)
{
    D3D12_FEATURE_DATA_D3D12_OPTIONS1 waves{};
    CheckHr(ctx.device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, &waves, sizeof(waves)), "CheckFeatureSupport(OPTIONS1)");
    D3D12_FEATURE_DATA_SHADER_MODEL sm{ D3D_SHADER_MODEL_6_6 };
    const bool sm66 = SUCCEEDED(ctx.device->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof(sm))) && sm.HighestShaderModel >= D3D_SHADER_MODEL_6_6;
    std::printf("waves: %s has %u to %u lanes, wave ops %d, shader model 6.6 %d\n", ctx.adapterName.c_str(), waves.WaveLaneCountMin,
        waves.WaveLaneCountMax, waves.WaveOps ? 1 : 0, sm66 ? 1 : 0);
    uint32_t size = 0;
    for (const uint32_t s : { 32u, 16u, 8u, 4u })
        if (!size && waves.WaveOps && s >= waves.WaveLaneCountMin && s <= waves.WaveLaneCountMax && fs::is_directory(dir / std::to_string(s))) size = s;
    if (size != 32u || !sm66)
        std::printf("waves of 32: NOT RUN, this adapter doesn't have them\n");
    if (!size || !sm66)
    {
        std::printf("waves of another size: NOT RUN either\n");
        return true;
    }

    const fs::path from = dir / std::to_string(size);
    ColSharpPsos cs2 = cs;
    Tier4Psos t42 = t4;
    cs2.sharpQuads = CreateCheckedPso(ctx, cs.compose2Rs.Get(), ReadFileBytes(from / "D12SharpQuadsW32.dxil"), "D12SharpQuadsW32");
    cs2.sharpHudless = CreateCheckedPso(ctx, cs.compose2Rs.Get(), ReadFileBytes(from / "D12SharpQuadsHudlessW32.dxil"), "D12SharpQuadsHudlessW32");
    t42.sharpList = CreateCheckedPso(ctx, t4.composeRs.Get(), ReadFileBytes(from / "D12SharpQuadsListW32.dxil"), "D12SharpQuadsListW32");
    t42.sharpHud = CreateCheckedPso(ctx, t4.composeRs.Get(), ReadFileBytes(from / "D12SharpQuadsHudW32.dxil"), "D12SharpQuadsHudW32");
    t42.compLayer = CreateCheckedPso(ctx, t4.composeRs.Get(), ReadFileBytes(from / "D12ComposeQuadsLayerW32.dxil"), "D12ComposeQuadsLayerW32");

    std::vector<uint8_t> turns(24, 1);
    std::fill(turns.begin() + 12, turns.begin() + 16, uint8_t(0));
    const HudCase cases[] = { { "turning", 384, 216, 192, 108, turns, false, false }, { "sharp", 384, 216, 192, 108, turns, true, false } };
    std::vector<std::vector<uint32_t>> images[2];
    bool ok = true;
    for (int i = 0; i < 2; ++i)
    {
        std::printf("waves of %s:\n", i ? std::to_string(size).c_str() : "the driver's size");
        gImages = &images[i];
        ok = RunSharpMotionTests(ctx, w1d, i ? cs2 : cs) && ok;
        for (const auto& hc : cases) ok = RunCleanerUiCase(ctx, w1d, i ? cs2 : cs, i ? t42 : t4, hc) && ok;
    }
    gImages = nullptr;
    Diff worst{};
    ok = ok && images[0].size() == images[1].size() && images[0].size() > 50u;
    for (size_t i = 0; ok && i < images[0].size(); ++i)
    {
        const Diff d = Compare(images[0][i], images[1][i], true);
        worst.maxDiff = std::max(worst.maxDiff, d.maxDiff);
        worst.different = std::max(worst.different, d.different);
    }
    ok = ok && worst.different <= 20u && worst.maxDiff <= 1u;
    std::printf("waves of %u against the driver's size: %zu images, at most %llu px and %u/1023 apart | %s\n", size, images[0].size(),
        static_cast<unsigned long long>(worst.different), worst.maxDiff, ok ? "OK" : "FAIL");
    std::fflush(stdout);
    return ok;
}

// 16-bit HDR (src/Hdr16.cpp, MfgPort/HdrConvert.hlsl): the generator's part of a set is a copy of the back buffer it is given
struct HdrGame final : NGXParameter
{
    ID3D12Resource* backbuffer = nullptr;
    ID3D12Resource* hudless = nullptr;
    ID3D12Resource* output = nullptr;
    ID3D12Resource* real = nullptr;
    ID3D12Resource* depth = nullptr;
    ID3D12GraphicsCommandList* captureList = nullptr;
    uint32_t index = 1u, interpolates = 1u, captureListUsed = 0u;

    void Set(const char*, unsigned long long) override {}
    void Set(const char*, float) override {}
    void Set(const char*, double) override {}
    void Set(const char* name, unsigned int v) override { if (!std::strcmp(name, "OptiScaler.DLSSG.CaptureListUsed")) captureListUsed = v; }
    void Set(const char*, int) override {}
    void Set(const char*, ID3D11Resource*) override {}
    void Set(const char*, ID3D12Resource*) override {}
    void Set(const char*, void*) override {}
    NGXResult Get(const char*, unsigned long long*) const override { return NGX_FAIL_INVALID_PARAMETER; }
    NGXResult Get(const char*, float*) const override { return NGX_FAIL_INVALID_PARAMETER; }
    NGXResult Get(const char*, double*) const override { return NGX_FAIL_INVALID_PARAMETER; }
    NGXResult Get(const char* name, unsigned int* v) const override
    {
        if (!std::strcmp(name, "DLSSG.MultiFrameIndex")) *v = index;
        else if (!std::strcmp(name, "DLSSG.EnableInterp")) *v = interpolates;
        else return NGX_FAIL_INVALID_PARAMETER;
        return NGX_SUCCESS;
    }
    NGXResult Get(const char*, int*) const override { return NGX_FAIL_INVALID_PARAMETER; }
    NGXResult Get(const char*, ID3D11Resource**) const override { return NGX_FAIL_INVALID_PARAMETER; }
    NGXResult Get(const char* name, ID3D12Resource** v) const override
    {
        *v = !std::strcmp(name, "DLSSG.Backbuffer") ? backbuffer : !std::strcmp(name, "DLSSG.HUDLess") ? hudless :
            !std::strcmp(name, "DLSSG.OutputInterpolated") ? output : !std::strcmp(name, "DLSSG.OutputReal") ? real :
            !std::strcmp(name, "DLSSG.Depth") ? depth : nullptr;
        return *v ? NGX_SUCCESS : NGX_FAIL_INVALID_PARAMETER;
    }
    NGXResult Get(const char* name, void** v) const override
    {
        *v = !std::strcmp(name, "OptiScaler.DLSSG.CaptureList") ? captureList : nullptr;
        return *v ? NGX_SUCCESS : NGX_FAIL_INVALID_PARAMETER;
    }
    void Reset() override {}
};

float FromHalf(uint16_t h)
{
    const int e = (h >> 10) & 31, m = h & 1023;
    const float v = e == 31 ? (m ? std::numeric_limits<float>::quiet_NaN() : std::numeric_limits<float>::infinity()) :
        e ? std::ldexp(1.0f + float(m) / 1024.0f, e - 15) : std::ldexp(float(m), -24);
    return (h & 0x8000) ? -v : v;
}

// scRGB as light in BT.2020's primaries, 1 is 10000 nits
std::array<double, 3> Light2020(const uint16_t* px)
{
    static const double to2020[3][3] = { { 0.627403896, 0.329283038, 0.043313066 }, { 0.069097289, 0.919540395, 0.011362316 }, { 0.016391439, 0.088013308, 0.895595253 } };
    std::array<double, 3> light{};
    for (int c = 0; c < 3; ++c)
    {
        for (int i = 0; i < 3; ++i) light[c] += to2020[c][i] * FromHalf(px[i]) / 125.0;
        light[c] = light[c] > 0.0 ? (std::min)(light[c], 1.0) : 0.0; // not a number is 0 as well
    }
    return light;
}

// The most two colors are apart in HDR10's codes. A part that is next to nothing beside the others is as exact as 16-bit floats keep it
double CodesApart(const uint16_t* a, const uint16_t* b)
{
    const auto code = [](double light) {
        const double v = std::pow(light, 0.1593017578125);
        return std::pow((0.8359375 + 18.8515625 * v) / (1.0 + 18.6875 * v), 78.84375) * 1023.0; };
    const auto la = Light2020(a), lb = Light2020(b);
    const double most = (std::max)({ la[0], la[1], la[2] });
    double apart = 0.0;
    for (int c = 0; c < 3; ++c)
        if (std::fabs(la[c] - lb[c]) > most * 0.002)
            apart = (std::max)(apart, std::fabs(code(la[c]) - code(lb[c])));
    return apart;
}

bool RunHdr16Tests(DeviceCtx& ctx)
{
    constexpr uint32_t w = 203, h = 118;
    constexpr auto fp16 = DXGI_FORMAT_R16G16B16A16_FLOAT;
    // Grays from nothing to 10000 nits, then colors: BT.709's, wider ones (negative parts), too bright ones and what isn't a number
    std::vector<uint16_t> picture(size_t(w) * h * 4u);
    std::mt19937 rng(16);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    for (uint32_t y = 0; y < h; ++y)
        for (uint32_t x = 0; x < w; ++x)
        {
            uint16_t* px = &picture[(size_t(y) * w + x) * 4u];
            const float light = y < 8 ? 0.0f : 125.0f * std::pow(float(x) / float(w - 1), 5.0f);
            float c[3] = { light, light, light };
            if (y >= 40)
                for (float& v : c) v = light * u01(rng);
            if (y >= 80 && y < 100)
                c[x % 3] = -0.05f * c[(x + 1) % 3];
            if (y >= 100 && y < 104)
                c[1] = 700.0f;
            for (int i = 0; i < 3; ++i) px[i] = FloatToHalf(c[i]);
            if (y == 110) px[x % 3] = 0x7E00;
            px[3] = 0x3C00;
        }
    std::vector<uint16_t> next(picture.size(), 0x3800); // what the game writes into its back buffer afterwards
    const auto texture = [&](D3D12_RESOURCE_STATES state) { return ctx.CreateTex2D(w, h, fp16, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, state); };
    const auto run = [&](const char* name, bool capture, bool interpolates) {
        auto back = texture(D3D12_RESOURCE_STATE_COPY_DEST), hudless = texture(D3D12_RESOURCE_STATE_COPY_DEST), depth = texture(kRead);
        auto output = texture(kWrite), output2 = texture(kWrite), real = texture(kWrite);
        ctx.UploadTex2D(back.Get(), w, h, 8, picture.data(), kRead);
        ctx.UploadTex2D(hudless.Get(), w, h, 8, picture.data(), D3D12_RESOURCE_STATE_COPY_DEST);

        ComPtr<ID3D12CommandAllocator> captureAlloc, setAlloc; // the set's stay until the GPU is through with them
        ComPtr<ID3D12GraphicsCommandList> captureList, setList;
        CheckHr(ctx.device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&captureAlloc)), "CreateCommandAllocator");
        CheckHr(ctx.device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, captureAlloc.Get(), nullptr, IID_PPV_ARGS(&captureList)), "CreateCommandList");

        Hdr16 hdr;
        HdrGame game;
        game.backbuffer = back.Get();
        game.hudless = hudless.Get();
        game.depth = depth.Get();
        game.real = real.Get();
        game.interpolates = interpolates ? 1u : 0u;
        game.captureList = capture ? captureList.Get() : nullptr;
        bool ok = Hdr16::Needs(back.Get());
        uint32_t hudlessApart = ~0u;
        for (uint32_t index = 1; ok && index <= 2; ++index)
        {
            game.index = index;
            game.output = index == 1 ? output.Get() : output2.Get();
            ctx.ResetList();
            const NGXParameter* given = hdr.Begin(ctx.device.Get(), ctx.list.Get(), game);
            ok = given != nullptr;
            ID3D12Resource* gb = ok ? given->GetOr<ID3D12Resource*>("DLSSG.Backbuffer", nullptr) : nullptr;
            ID3D12Resource* gh = ok ? given->GetOr<ID3D12Resource*>("DLSSG.HUDLess", nullptr) : nullptr;
            ID3D12Resource* go = ok ? given->GetOr<ID3D12Resource*>("DLSSG.OutputInterpolated", nullptr) : nullptr;
            ok = ok && gb && go && gb != back.Get() && go != game.output && gb->GetDesc().Format == DXGI_FORMAT_R10G10B10A2_UNORM &&
                go->GetDesc().Format == DXGI_FORMAT_R10G10B10A2_UNORM && !given->GetOr<ID3D12Resource*>("DLSSG.OutputReal", nullptr) &&
                given->GetOr<ID3D12Resource*>("DLSSG.Depth", nullptr) == depth.Get() && (!interpolates || (gh && gh != hudless.Get()));
            if (ok && interpolates)
                Copy(ctx.list.Get(), go, kWrite, gb, kRead);
            hdr.End(ctx.list.Get(), ok);
            if (index == 1)
            {
                CheckHr(captureList->Close(), "CloseCaptureList");
                ID3D12CommandList* lists[] = { captureList.Get() };
                if (capture)
                    ctx.queue->ExecuteCommandLists(1, lists);
                ok = ok && game.captureListUsed == (capture && interpolates ? 1u : 0u);
            }
            if (capture && index == 1)
            {
                // The game goes on before the set's list runs
                CheckHr(ctx.list->Close(), "ListClose");
                setAlloc = ctx.alloc;
                setList = ctx.list;
                CheckHr(ctx.device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&ctx.alloc)), "CreateCommandAllocator");
                CheckHr(ctx.device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, ctx.alloc.Get(), nullptr, IID_PPV_ARGS(&ctx.list)), "CreateCommandList");
                Barrier(ctx.list.Get(), back.Get(), kRead, D3D12_RESOURCE_STATE_COPY_DEST);
                ctx.SubmitAndWait();
                ctx.UploadTex2D(back.Get(), w, h, 8, next.data(), kRead);
                ID3D12CommandList* lists[] = { setList.Get() };
                ctx.queue->ExecuteCommandLists(1, lists);
                ctx.ResetList();
            }
            ctx.SubmitAndWait();
            if (ok && interpolates && index == 1)
            {
                // The HUDless color is the same picture, so it has the same codes: XeFG tells the interface by where the two differ
                const auto a = ctx.ReadbackTex2D(gb, w, h, 4, kRead), b = ctx.ReadbackTex2D(gh, w, h, 4, D3D12_RESOURCE_STATE_COPY_DEST);
                hudlessApart = 0u;
                for (size_t i = 0; i < a.size(); ++i) hudlessApart += a[i] != b[i];
            }
        }
        double worst = 0.0;
        uint32_t realApart = ~0u, blackApart = 0u, holes = 0u;
        if (ok)
        {
            const auto r = ctx.ReadbackTex2D(real.Get(), w, h, 8, kWrite);
            realApart = std::memcmp(r.data(), picture.data(), r.size()) ? 1u : 0u;
            for (ID3D12Resource* out : { output.Get(), output2.Get() })
            {
                const auto bytes = ctx.ReadbackTex2D(out, w, h, 8, kWrite);
                const auto* px = reinterpret_cast<const uint16_t*>(bytes.data());
                if (!interpolates)
                {
                    realApart += std::memcmp(bytes.data(), picture.data(), bytes.size()) ? 1u : 0u;
                    continue;
                }
                for (size_t i = 0; i < size_t(w) * h; ++i)
                {
                    worst = (std::max)(worst, CodesApart(&picture[i * 4], &px[i * 4]));
                    if (i < size_t(w) * 8u && (px[i * 4] | px[i * 4 + 1] | px[i * 4 + 2])) ++blackApart;
                    if (px[i * 4 + 3] != 0x3C00) ++holes;
                }
            }
        }
        const uint64_t debug = DrainDebugErrors(ctx.infoQueue.Get());
        ok = ok && worst <= 1.25 && realApart == 0u && blackApart == 0u && holes == 0u && (!interpolates || hudlessApart == 0u) && debug == 0u;
        std::printf("16-bit HDR, %-28s: at most %.2f/1023 off, real frame %s, black %s, HUDless %s, %llu debug layer errors | %s\n", name, worst,
            realApart ? "CHANGED" : "exact", blackApart ? "CHANGED" : "exact", hudlessApart && interpolates ? "APART" : "alike",
            static_cast<unsigned long long>(debug), ok ? "OK" : "FAIL");
        return ok;
    };
    bool ok = run("on the game's list", false, true);
    ok = run("on OptiScaler's capture list", true, true) && ok;
    ok = run("not interpolating", false, false) && ok;
    DeferredDestroy::Collect(true);
    std::fflush(stdout);
    return ok;
}

void PrintUsage()
{
    std::printf(
        "Usage: D3D12ComposeCompare.exe [--dir <dxil_dir>] [--warp-old <DeltaWarp4d0dee8a.dxil>] --ref <RefCompose.dxil>\n"
        "       with [--warps-dir <dir of DeltaWarp<hash>.dxil of XeFG's other nine warps> --ref-packed <RefComposePacked.dxil>]\n"
        "       D3D12ComposeCompare.exe [--dir <dxil_dir>] --orig-dir <dumped_dir>\n"
        "       [--gpu | --warp] [--colsharp-dir <dir of the ColumnSplat and SharpMotion DXIL>] [--tier4-dir <dir of Tier 4 Cleaner UI DXIL>]\n"
        "       [--wave-dir <dir with the folders 32, 16, 8 and 4 of the wave32 DXIL>]: only these, with the two dirs above\n"
        "       [--networks-dir <dir with <lanes>/upstream and <lanes>/fast of the network kernels>]: only these\n"
        "RefCompose.dxil: dxc -T cs_6_4 -E main -O3 -opt-disable aggressive-reassociation -DSTORED -I third_party\\delta_fg -Fo RefCompose.dxil third_party\\delta_fg\\DeltaCompose.hlsl\n"
        "RefComposePacked.dxil: the same with -DPACKED\n");
}

} // namespace

int main(int argc, char** argv)
{
    fs::path dir = "third_party/delta_fg", colSharpDir, tier4Dir, waveDir, networksDir, warpOld, refCompose, warpsDir, refPacked, origDir;
    bool useWarp = true;
    for (int i = 1; i < argc; ++i)
    {
        const std::string arg = argv[i];
        if (arg == "--dir" && i + 1 < argc) dir = argv[++i];
        else if (arg == "--warp-old" && i + 1 < argc) warpOld = argv[++i];
        else if (arg == "--ref" && i + 1 < argc) refCompose = argv[++i];
        else if (arg == "--warps-dir" && i + 1 < argc) warpsDir = argv[++i];
        else if (arg == "--ref-packed" && i + 1 < argc) refPacked = argv[++i];
        else if (arg == "--orig-dir" && i + 1 < argc) origDir = argv[++i];
        else if (arg == "--colsharp-dir" && i + 1 < argc) colSharpDir = argv[++i];
        else if (arg == "--tier4-dir" && i + 1 < argc) tier4Dir = argv[++i];
        else if (arg == "--wave-dir" && i + 1 < argc) waveDir = argv[++i];
        else if (arg == "--networks-dir" && i + 1 < argc) networksDir = argv[++i];
        else if (arg == "--gpu") useWarp = false;
        else if (arg == "--warp") useWarp = true;
        else if (arg == "--help" || arg == "-h") { PrintUsage(); return 0; }
        else { std::fprintf(stderr, "Unknown arg: %s\n", arg.c_str()); PrintUsage(); return 2; }
    }
    if (origDir.empty() && refCompose.empty() && waveDir.empty() && networksDir.empty()) { PrintUsage(); return 2; }
    if (!waveDir.empty() && (colSharpDir.empty() || tier4Dir.empty())) { PrintUsage(); return 2; }
    if (!warpsDir.empty() && (refCompose.empty() || refPacked.empty())) { PrintUsage(); return 2; }
    if (warpOld.empty()) warpOld = dir / "DeltaWarp4d0dee8a.dxil";

    DeviceCtx ctx;
    ctx.Init(useWarp);
    if (!ctx.infoQueue)
        std::printf("NOTE: no D3D12 debug layer here; its checks are skipped\n");
    if (!networksDir.empty())
        return RunNetworkTests(ctx, networksDir) ? 0 : 1;
    const W1dPsos psos = LoadW1dPsos(ctx, dir);
    if (!waveDir.empty())
    {
        const ColSharpPsos csPsos = LoadColSharpPsos(ctx, colSharpDir);
        const bool waveOk = RunWaveTests(ctx, psos, csPsos, LoadTier4Psos(ctx, tier4Dir), waveDir);
        return waveOk ? 0 : 1;
    }
    const Reference ref = LoadReference(ctx, psos, warpOld, refCompose, origDir);
    int failures = RunHdr16Tests(ctx) ? 0 : 1;
    size_t scenes = std::size(kScenes);
    for (const Scene& sc : kScenes)
        failures += RunScene(ctx, psos, ref, sc) ? 0 : 1;
    if (warpsDir.empty())
        std::printf("XeFG's other nine warps: NOT RUN, no --warps-dir\n");
    else
        for (const auto& kind : OpticalD3d12Policy::kWarpKinds)
        {
            if (kind.program == ref.kind.program) continue;
            const Reference other = LoadKindReference(ctx, psos, kind, warpsDir, kind.packed ? refPacked : refCompose);
            for (const Scene& sc : kKindScenes) failures += RunScene(ctx, psos, other, sc) ? 0 : 1;
            scenes += std::size(kKindScenes);
        }
    if (!colSharpDir.empty())
    {
        const ColSharpPsos csPsos = LoadColSharpPsos(ctx, colSharpDir);
        if (!RunColumnSplatTests(ctx, psos, csPsos)) ++failures;
        if (!RunSharpMotionTests(ctx, psos, csPsos)) ++failures;
    }
    if (!tier4Dir.empty() && !colSharpDir.empty()) // it goes by the columns of the splat
    {
        const Tier4Psos t4Psos = LoadTier4Psos(ctx, tier4Dir);
        if (!RunCleanerUiTests(ctx, psos, LoadColSharpPsos(ctx, colSharpDir), t4Psos)) ++failures;
        if (!RunKernelCreateTest(ctx, t4Psos.warpRs.Get(), ReadFileBytes(tier4Dir / "D12HudMask.dxil"))) ++failures;
    }
    std::printf("D3D12ComposeCompare: %zu scenes, %d failed, reference=%s, %s\n", scenes, failures,
        ref.stock ? "XeFG's own shaders" : "DeltaWarp + stored-warp composition", ctx.adapterName.c_str());
    return failures == 0 ? 0 : 1;
}
