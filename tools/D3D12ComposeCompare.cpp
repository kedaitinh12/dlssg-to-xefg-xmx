// Standalone D3D12 check of W1d (D3D12 OpticalCompose). Every scene runs both routes, recorded as the mod records them:
//   old: the warp stores u1..u4, a composition reads them back;
//   new: motion map, warp without u1..u4, composition that samples the frames itself.
// Compared: u0 (what the network reads), the final RGB10A2 image, quads against per-pixel, what each route must
// not write, a guard zone behind the motion map, and the debug layer's errors.
// Reference: the committed W1b warp and DeltaCompose.hlsl built with -DSTORED (CI), or XeFG's own shaders (--orig-dir).
//
// Build (MSVC x64):
//   cl /nologo /std:c++20 /EHsc /O2 /W3 /I src tools\D3D12ComposeCompare.cpp /link d3d12.lib dxgi.lib /out:D3D12ComposeCompare.exe

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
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
#include <utility>
#include <vector>

using Microsoft::WRL::ComPtr;
namespace fs = std::filesystem;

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
    D3D12_DESCRIPTOR_RANGE1 r0[3]{};
    r0[0] = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0, 0, D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    r0[1] = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 8, 0, D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    r0[2] = { D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 0, 0, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };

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

    D3D12_ROOT_PARAMETER1 params[9]{};
    params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; params[0].DescriptorTable = { 3, r0 };
    params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; params[1].DescriptorTable = { 1, &r1 };
    params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; params[2].DescriptorTable = { 1, &r2 };
    params[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; params[3].DescriptorTable = { 1, &r3 };
    params[4].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; params[4].DescriptorTable = { 1, &r4 };
    params[5].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; params[5].DescriptorTable = { 5, r5 };
    params[6].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; params[6].Descriptor = { 6, 0, D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE };
    params[7].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; params[7].Descriptor = { 10, 0, D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE };
    params[8].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; params[8].Descriptor = { 11, 0, D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE };

    D3D12_STATIC_SAMPLER_DESC smp = MakeStaticSampler();
    D3D12_VERSIONED_ROOT_SIGNATURE_DESC rsDesc{};
    rsDesc.Version = D3D_ROOT_SIGNATURE_VERSION_1_1;
    rsDesc.Desc_1_1 = { 9, params, 1, &smp, D3D12_ROOT_SIGNATURE_FLAG_NONE };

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
    D3D12_DESCRIPTOR_RANGE1 r8  = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 17, 0, D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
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
    setTbl(8, &r8); setTbl(9, &r9); setTbl(10, &r10); setTbl(11, &r11); setTbl(12, &r12);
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

ComPtr<ID3D12RootSignature> CreateOldWarpRootSig(ID3D12Device* device)
{
    D3D12_DESCRIPTOR_RANGE1 r0[7]{};
    r0[0] = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0, 0, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    r0[1] = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 8, 0, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    for (UINT i = 0; i < 5; ++i)
        r0[2 + i] = { D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, i, 0, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    D3D12_DESCRIPTOR_RANGE1 r1 = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 2, 0, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    D3D12_DESCRIPTOR_RANGE1 r2 = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 3, 0, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    D3D12_DESCRIPTOR_RANGE1 r3 = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 4, 0, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    D3D12_DESCRIPTOR_RANGE1 r4 = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 5, 0, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    D3D12_DESCRIPTOR_RANGE1 r5[5]{};
    for (UINT i = 0; i < 4; ++i)
        r5[i] = { D3D12_DESCRIPTOR_RANGE_TYPE_CBV, 1, 1 + i, 0, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    r5[4] = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 6, 0, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };

    D3D12_ROOT_PARAMETER1 params[7]{};
    params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; params[0].DescriptorTable = { 7, r0 };
    params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; params[1].DescriptorTable = { 1, &r1 };
    params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; params[2].DescriptorTable = { 1, &r2 };
    params[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; params[3].DescriptorTable = { 1, &r3 };
    params[4].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; params[4].DescriptorTable = { 1, &r4 };
    params[5].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; params[5].DescriptorTable = { 5, r5 };
    params[6].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS; params[6].Constants = { 6, 0, 51 };

    D3D12_STATIC_SAMPLER_DESC smp = MakeStaticSampler();
    D3D12_VERSIONED_ROOT_SIGNATURE_DESC rsDesc{};
    rsDesc.Version = D3D_ROOT_SIGNATURE_VERSION_1_1;
    rsDesc.Desc_1_1 = { 7, params, 1, &smp, D3D12_ROOT_SIGNATURE_FLAG_NONE };

    ComPtr<ID3DBlob> sigBlob, errBlob;
    CheckHr(D3D12SerializeVersionedRootSignature(&rsDesc, &sigBlob, &errBlob), "SerializeOldWarpRootSig");
    ComPtr<ID3D12RootSignature> rs;
    CheckHr(device->CreateRootSignature(0, sigBlob->GetBufferPointer(), sigBlob->GetBufferSize(), IID_PPV_ARGS(&rs)), "CreateOldWarpRootSig");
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
    D3D12_DESCRIPTOR_RANGE1 r0[3]{};
    r0[0] = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0, 0, D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    r0[1] = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 8, 0, D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    r0[2] = { D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 0, 0, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    D3D12_DESCRIPTOR_RANGE1 r1 = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 2, 0, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    D3D12_DESCRIPTOR_RANGE1 r2 = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 3, 0, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    D3D12_DESCRIPTOR_RANGE1 r3 = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 4, 0, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    D3D12_DESCRIPTOR_RANGE1 r4 = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 5, 0, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    D3D12_DESCRIPTOR_RANGE1 r5[5]{};
    for (UINT i = 0; i < 4; ++i)
        r5[i] = { D3D12_DESCRIPTOR_RANGE_TYPE_CBV, 1, 1 + i, 0, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    r5[4] = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 6, 0, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };

    D3D12_ROOT_PARAMETER1 params[21]{};
    params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; params[0].DescriptorTable = { 3, r0 };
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
    D3D12_DESCRIPTOR_RANGE1 r8  = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 17, 0, D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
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
    setTbl(8, &r8); setTbl(9, &r9); setTbl(10, &r10); setTbl(11, &r11); setTbl(12, &r12);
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
    ComPtr<ID3D12PipelineState> motionMap;
    ComPtr<ID3D12PipelineState> warpMap;
    ComPtr<ID3D12PipelineState> warpMapHdr;
    ComPtr<ID3D12PipelineState> composeMap;
    ComPtr<ID3D12PipelineState> composeQuads;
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
    p.motionMap = CreateCheckedPso(ctx, p.warpRs.Get(), ReadFileBytes(dir / "D12MotionMap.dxil"), "D12MotionMap");
    p.warpMap = CreateCheckedPso(ctx, p.warpRs.Get(), ReadFileBytes(dir / "D12WarpMap.dxil"), "D12WarpMap");
    p.warpMapHdr = CreateCheckedPso(ctx, p.warpRs.Get(), ReadFileBytes(dir / "D12WarpMapHdr.dxil"), "D12WarpMapHdr");
    p.composeMap = CreateCheckedPso(ctx, p.composeRs.Get(), ReadFileBytes(dir / "D12ComposeMap.dxil"), "D12ComposeMap");
    p.composeQuads = CreateCheckedPso(ctx, p.composeRs.Get(), ReadFileBytes(dir / "D12ComposeQuads.dxil"), "D12ComposeQuads");
    std::printf("PASS: 5 W1d PSOs created cleanly (0 debug errors)\n");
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
    return static_cast<uint16_t>(sign | (uint32_t(exp) << 10) | ((mant + 0x1000u) >> 13));
}

uint32_t PackRgb10A2(float r, float g, float b, float a)
{
    auto q = [](float v, float top) { return static_cast<uint32_t>(std::lround(std::clamp(v, 0.0f, 1.0f) * top)); };
    return q(r, 1023.0f) | (q(g, 1023.0f) << 10) | (q(b, 1023.0f) << 20) | (q(a, 3.0f) << 30);
}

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
    {"ratio_15",      203, 960, 540, 640, 360, 0, 0.5f,       0.03f, 3.0f,  0.0f,   0.0f,  0, 0}, // pixels right between two motion vectors
    {"res_1080p",     201, 1920, 1080, 480, 270, 0, 0.5f,     0.03f, 1.0f,  0.10f, -0.10f, 0, 0},
    {"res_1080p_mv",  202, 1920, 1080, 1920, 1080, 1, 0.75f,  0.03f, 1.0f, -0.10f,  0.10f, 0, 0},
};

// What the new route is compared with.
struct Reference
{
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
    r.warpRs = CreateOldWarpRootSig(ctx.device.Get());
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
        r.warp = CreatePso(ctx, r.warpRs.Get(), warp, "stock warp");
        r.compose = CreatePso(ctx, r.composeRs.Get(), compose, "stock composition");
        r.stock = true;
        return r;
    }
    r.warp = CreatePso(ctx, r.warpRs.Get(), ReadFileBytes(warpOld), "DeltaWarp4d0dee8a");
    r.composeRs = psos.composeRs;
    r.compose = CreatePso(ctx, r.composeRs.Get(), ReadFileBytes(refCompose), "RefCompose");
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
    const uint32_t W = sc.W, H = sc.H, mW = sc.mW, mH = sc.mH;
    const uint32_t fW = std::max(4u, W / 4u), fH = std::max(4u, H / 4u);
    const uint32_t nW = W / 2u, nH = H / 2u;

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
        frameA[i] = PackRgb10A2(r0, g0, b0, 1.0f);
        frameB[i] = PackRgb10A2(r1, g1, b1, 1.0f);
        const float r2 = u01(rng), g2 = u01(rng), b2 = u01(rng), a2 = u01(rng);
        ui[i] = PackRgb10A2(r2, g2, b2, a2);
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
    auto tA = makeTex(W, H, DXGI_FORMAT_R10G10B10A2_UNORM, 4, frameA.data());
    auto tB = makeTex(W, H, DXGI_FORMAT_R10G10B10A2_UNORM, 4, frameB.data());
    auto tUi = makeTex(W, H, DXGI_FORMAT_R10G10B10A2_UNORM, 4, ui.data());
    auto tMv = makeTex(mW, mH, DXGI_FORMAT_R16G16_FLOAT, 4, mv.data());
    auto tDepth = makeTex(mW, mH, DXGI_FORMAT_R32_FLOAT, 4, depth.data());
    auto tNoise = makeTex(32, 32, DXGI_FORMAT_R32_FLOAT, 4, noise.data());
    auto tNet = makeTex(nW, nH, DXGI_FORMAT_R32G32B32A32_UINT, 16, net.data());
    auto bFlow = makeBuf(flow.data(), flow.size() * 4u, false);
    auto bProj = makeBuf(proj.data(), proj.size() * 4u, false);
    auto b18 = makeBuf(d18.data(), 320u, false);
    auto b19 = makeBuf(d19.data(), 80u, false);
    auto b20 = makeBuf(d20.data(), 80u, false);

    // Maps, filled with a marker and followed by a guard zone of it
    const uint64_t map0Bytes = OpticalD3d12Policy::OpticalMap0Bytes(mW, mH);
    const uint64_t map1Bytes = OpticalD3d12Policy::OpticalMap1Bytes(mW, mH);
    const std::vector<uint32_t> mark(static_cast<size_t>((map1Bytes + kGuardBytes) / 4u), kGuardSentinel);
    auto map0 = makeBuf(mark.data(), static_cast<size_t>(map0Bytes + kGuardBytes), true);
    auto map1 = makeBuf(mark.data(), static_cast<size_t>(map1Bytes + kGuardBytes), true);

    // Outputs: one set for the old route, one for the new
    const std::vector<uint32_t> pixMark(size_t(W) * H, kUavSentinel);
    ComPtr<ID3D12Resource> u0[2], u14[2][4], out[3];
    for (int s = 0; s < 2; ++s)
    {
        u0[s] = ctx.CreateTex2D(nW, nH, DXGI_FORMAT_R32G32B32A32_UINT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, kWrite);
        for (auto& t : u14[s])
        {
            t = ctx.CreateTex2D(W, H, DXGI_FORMAT_R10G10B10A2_UNORM, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
            ctx.UploadTex2D(t.Get(), W, H, 4, pixMark.data(), kWrite);
        }
    }
    for (auto& t : out)
        t = ctx.CreateTex2D(W, H, DXGI_FORMAT_R10G10B10A2_UNORM, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, kWrite);

    uint32_t w[51]{};
    w[2] = W; w[3] = H; w[6] = W; w[7] = H; w[8] = W; w[9] = H;
    w[10] = FloatBits(1.0f / float(W)); w[11] = FloatBits(1.0f / float(H));
    w[12] = mW; w[13] = mH; w[16] = mW; w[17] = mH;
    w[20] = FloatBits(1.0f); w[21] = FloatBits(1.0f);
    w[22] = FloatBits(sc.jitX); w[23] = FloatBits(sc.jitY);
    w[26] = FloatBits(float(W)); w[27] = FloatBits(float(H));
    w[28] = (W + 1u) / 2u; w[29] = (H + 1u) / 2u; w[30] = nW; w[31] = nH;
    w[36] = fW; w[37] = fH; w[38] = W; w[39] = H;
    w[42] = w[44] = FloatBits(1.0f / float(W)); w[43] = w[45] = FloatBits(1.0f / float(H));
    w[46] = fW; w[47] = FloatBits(4.0f); w[48] = sc.hdr; w[50] = FloatBits(sc.t);
    uint32_t c[18]{};
    c[12] = W; c[13] = H; c[14] = sc.hudMode; c[15] = sc.debugMark;

    // Upload: 0 weights, 1280 scale, 1536 bias, 1792 map CBV, 2048 warp CBV, 2304 composition CBV, 2560 group counts
    auto upload = ctx.CreateBuffer(4096, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
    uint8_t* up = nullptr;
    CheckHr(upload->Map(0, nullptr, reinterpret_cast<void**>(&up)), "MapUpload");
    std::memset(up, 0, 4096);
    std::memcpy(up, weights.data(), 1280);
    std::memcpy(up + 1280, scale.data(), 64);
    std::memcpy(up + 1536, bias.data(), 64);
    uint32_t cb[64]{};
    OpticalD3d12Policy::PackD3d12MotionMapCbv(w, cb);
    std::memcpy(up + 1792, cb, 256);
    OpticalD3d12Policy::PackD3d12WarpMapCbv(w, cb);
    std::memcpy(up + 2048, cb, 256);
    OpticalD3d12Policy::PackD3d12ComposeMapCbv(c, w, cb);
    std::memcpy(up + 2304, cb, 256);
    const D3D12_GPU_VIRTUAL_ADDRESS upVa = upload->GetGPUVirtualAddress();

    // Descriptors, 32 per set: 0 t0, 1 t8, 2 u0, 3-6 u1..u4, 7-10 t2..t5, 11-14 b1..b4, 15 t6 | composition: 16 net,
    // 17-20 stored warps, 21-23 t5..t7, 24-26 outputs, 27-31 t8..t12
    D3D12_DESCRIPTOR_HEAP_DESC hd{};
    hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    hd.NumDescriptors = 64;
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
        auto at = [&](UINT i) { D3D12_CPU_DESCRIPTOR_HANDLE h = cpu0; h.ptr += SIZE_T(s * 32u + i) * inc; return h; };
        auto srv = [&](ID3D12Resource* r, UINT i) { ctx.device->CreateShaderResourceView(r, nullptr, at(i)); };
        bufferView(bFlow.Get(), flow.size() * 4u, 0, at(0));
        bufferView(bProj.Get(), proj.size() * 4u, 0, at(1));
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
    const bool quads = VulkanPolicy::OpticalComposeQuadAllowed(c[14], c[15], W, H);

    auto* list = ctx.list.Get();
    auto gpu = [&](UINT s, UINT i) { D3D12_GPU_DESCRIPTOR_HANDLE h = gpu0; h.ptr += UINT64(s * 32u + i) * inc; return h; };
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
    auto recordWarps = [&](UINT s) {
        auto tables = [&] {
            list->SetComputeRootDescriptorTable(0, gpu(s, 0));
            for (UINT i = 0; i < 4; ++i) list->SetComputeRootDescriptorTable(1 + i, gpu(s, 7 + i));
            list->SetComputeRootDescriptorTable(5, gpu(s, 11));
        };
        auto indirect = [&](UINT i) { list->ExecuteIndirect(ctx.dispatchSig.Get(), 1, upload.Get(), 2560u + i * 12u, nullptr, 0); };
        uavBarrier({ map0.Get(), map1.Get() });
        list->SetComputeRootSignature(psos.warpRs.Get());
        tables();
        list->SetComputeRootConstantBufferView(6, upVa + 1792);
        list->SetComputeRootUnorderedAccessView(7, map0->GetGPUVirtualAddress());
        list->SetComputeRootUnorderedAccessView(8, map1->GetGPUVirtualAddress());
        list->SetPipelineState(psos.motionMap.Get());
        indirect(0);
        uavBarrier({ map0.Get(), map1.Get() });
        list->SetComputeRootConstantBufferView(6, upVa + 2048);
        list->SetPipelineState(sc.hdr ? psos.warpMapHdr.Get() : psos.warpMap.Get());
        indirect(1);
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
        const UINT at[5] = { 0, 7, 8, 9, 11 };
        for (UINT i = 0; i < 5; ++i) list->SetComputeRootDescriptorTable(8 + i, gpu(s, at[i]));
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
        if (!ok) { std::fprintf(stderr, "ERROR: scene %s: %s\n", sc.name, what); ++errors; }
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
        expect(uint64_t(left) * 100u < v.size(), "the old route did not write u1..u4");
    }

    // New route: recorded with the old counts, changed after the composition is recorded and before the list is submitted
    begin();
    recordWarps(1);
    storedToRead(1);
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
    for (int i = 0; i < 4; ++i)
        expect(allMark(readWords(u14[1][i].Get(), W, H, 4, kRead), 0, kUavSentinel), "the new route wrote u1..u4");

    // Both routes did real work
    auto filled = [](const std::vector<uint32_t>& v, uint32_t mask) {
        return uint64_t(std::count_if(v.begin(), v.end(), [mask](uint32_t x) { return (x & mask) != 0u; })) * 10u > uint64_t(v.size()) * 9u;
    };
    expect(filled(oldU0, ~0u) && filled(newU0, ~0u), "u0 is mostly empty");
    expect(filled(refImg, 0x3FFFFFFFu) && filled(mapImg, 0x3FFFFFFFu), "the image is mostly black");

    const Diff dU0 = Compare(oldU0, newU0, false);
    const Diff dImg = Compare(refImg, mapImg, true);
    Diff dQuads{};
    if (quads) dQuads = Compare(mapImg, readWords(out[2].Get(), W, H, 4, kWrite), true);
    expect(dU0.maxDiff <= 1u && dU0.Percent(dU0.different) <= 0.5, "u0 differs too much");
    expect(dImg.maxDiff <= 4u && dImg.Percent(dImg.atLeast2) <= 0.1, "the image differs too much");
    // The same formulas compiled in another shape may round a sampling position the other way: one step of the filter,
    // 1/256 of a texel, is worth up to 4 levels between two neighbours of these noise frames. Only stray pixels.
    expect(dQuads.maxDiff <= 4u && dQuads.Percent(dQuads.different) <= 0.05, "quads and per-pixel compositions differ");
    expect(DrainDebugErrors(ctx.infoQueue.Get()) == 0, "D3D12 debug layer errors");
    std::printf("scene %-14s (%4ux%-4u mv=%4ux%-4u hdr=%u hud=%u): u0 max=%u %.3f%% | image max=%u %.2f%%, >=2: %.4f%% | quads %s max=%u (%llu px) | %s\n",
        sc.name, W, H, mW, mH, sc.hdr, sc.hudMode, dU0.maxDiff, dU0.Percent(dU0.different), dImg.maxDiff,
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
    ComPtr<ID3D12PipelineState> sharpQuads;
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
    p.sharpQuads = CreateCheckedPso(ctx, p.compose2Rs.Get(), ReadFileBytes(dir / "D12SharpQuads.dxil"), "D12SharpQuads");
    std::printf("OK: 5 DX-A ColumnSplat/SharpMotion PSOs created cleanly (0 debug errors)\n");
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

    explicit Views(DeviceCtx& c) : ctx(c)
    {
        D3D12_DESCRIPTOR_HEAP_DESC d{};
        d.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        d.NumDescriptors = 64;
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
            D3D12_UNORDERED_ACCESS_VIEW_DESC ud{};
            ud.Format = DXGI_FORMAT_R32_TYPELESS;
            ud.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
            ud.Buffer.NumElements = 64;
            ud.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
            ctx.device->CreateUnorderedAccessView(dummy.Get(), nullptr, &ud, views.Next()); // u0, not written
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
                list->SetPipelineState(i ? cs.motionMapCols.Get() : w1d.motionMap.Get());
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

// A pattern that moves by a known amount: the image in between is known too. Still, the sharp composition is the plain one; moving,
// it has to come closer to the real image.
bool RunSharpMotionTests(DeviceCtx& ctx, const W1dPsos& w1d, const ColSharpPsos& cs)
{
    constexpr uint32_t W = 384, H = 216, mW = W / 2u, mH = H / 2u, nW = W / 2u, nH = H / 2u;
    struct Case { const char* name; float shift, t; };
    constexpr Case kCases[] = { { "still", 0.0f, 0.5f }, { "13px_t25", 13.0f, 0.25f }, { "37px_t50", 37.0f, 0.5f }, { "91px_t75", 91.0f, 0.75f } };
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
        std::vector<uint32_t> a(size_t(W) * H), b(a.size()), real(a.size());
        for (uint32_t y = 0; y < H; ++y)
            for (uint32_t x = 0; x < W; ++x)
            {
                const size_t i = size_t(y) * W + x;
                a[i] = pattern(float(x), float(y));
                b[i] = pattern(float(x) - sc.shift, float(y));
                real[i] = pattern(float(x) - sc.shift * sc.t, float(y));
            }
        // Vectors from the later frame to the one before it, in cells of their own grid
        std::vector<float> mv(size_t(mW) * mH * 2u), dep(size_t(mW) * mH, 0.5f), noise(32u * 32u, 0.5f);
        for (size_t i = 0; i < mv.size(); i += 2u) mv[i] = -sc.shift * float(mW) / float(W);
        std::vector<uint32_t> stock, cols;
        CpuSplat(mW, mH, mv, dep, 1.0f - sc.t, 1.0f - sc.t, false, stock, cols);

        auto tA = makeTex(W, H, DXGI_FORMAT_R10G10B10A2_UNORM, 4, a.data()), tB = makeTex(W, H, DXGI_FORMAT_R10G10B10A2_UNORM, 4, b.data());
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
        ComPtr<ID3D12Resource> out[2];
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
        auto upload = ctx.CreateBuffer(512, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
        uint8_t* up = nullptr;
        CheckHr(upload->Map(0, nullptr, reinterpret_cast<void**>(&up)), "MapUpload");
        OpticalD3d12Policy::PackD3d12MotionMapCbv(w, cb);
        std::memcpy(up, cb, 256);
        OpticalD3d12Policy::PackD3d12ComposeMapCbv(c, w, cb);
        std::memcpy(up + 256, cb, 256);

        Views views(ctx);
        const UINT vNet = views.Tex(tNet.Get());
        for (int i = 0; i < 4; ++i) views.Tex(tA.Get()); // t1..t4, the stored warps, not read
        const UINT v18 = views.Buffer(b18.Get(), 320, 16);
        views.Buffer(b19.Get(), 80, 16);
        views.Buffer(b20.Get(), 80, 16);
        const UINT vOut = views.Out(out[0].Get());
        views.Out(out[1].Get());
        const UINT vA = views.Tex(tA.Get()), vB = views.Tex(tB.Get()), vMv = views.Tex(tMv.Get()), vDep = views.Tex(tDep.Get());
        const UINT vFlow = views.Buffer(bFlow.Get(), size_t(fW) * fH * 8u, 0);
        views.Buffer(bStock.Get(), stock.size() * 4u, 0); // t8 of the map
        D3D12_UNORDERED_ACCESS_VIEW_DESC ud{};
        ud.Format = DXGI_FORMAT_R32_TYPELESS;
        ud.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
        ud.Buffer.NumElements = 64;
        ud.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
        ctx.device->CreateUnorderedAccessView(dummy.Get(), nullptr, &ud, views.Next()); // u0 of the map, not written
        const UINT vNoise = views.Tex(tNoise.Get());

        uint32_t gx = 0, gy = 0;
        VulkanPolicy::OpticalMotionMapGroups(mW, mH, gx, gy);
        ctx.ResetList();
        auto* list = ctx.list.Get();
        ID3D12DescriptorHeap* heaps[] = { views.heap.Get() };
        list->SetDescriptorHeaps(1, heaps);
        list->SetComputeRootSignature(cs.warp2Rs.Get());
        list->SetComputeRootDescriptorTable(0, views.At(vFlow));
        list->SetComputeRootDescriptorTable(3, views.At(vMv));
        list->SetComputeRootDescriptorTable(4, views.At(vDep));
        list->SetComputeRootConstantBufferView(6, upload->GetGPUVirtualAddress());
        list->SetComputeRootUnorderedAccessView(7, map0->GetGPUVirtualAddress());
        list->SetComputeRootUnorderedAccessView(8, map1->GetGPUVirtualAddress());
        list->SetComputeRootUnorderedAccessView(9, bCols->GetGPUVirtualAddress());
        for (UINT u = 10; u <= 20; ++u) list->SetComputeRootUnorderedAccessView(u, dummy->GetGPUVirtualAddress());
        list->SetPipelineState(cs.motionMapCols.Get());
        list->Dispatch(gx, gy, 1);
        D3D12_RESOURCE_BARRIER ub[2]{};
        ub[0].Type = ub[1].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        ub[0].UAV.pResource = map0.Get();
        ub[1].UAV.pResource = map1.Get();
        list->ResourceBarrier(2, ub);
        VulkanPolicy::OpticalComposeQuadGroups((W + 7u) / 8u, (H + 7u) / 8u, gx, gy);
        for (UINT i = 0; i < 2; ++i)
        {
            list->SetComputeRootSignature(i ? cs.compose2Rs.Get() : w1d.composeRs.Get());
            const UINT at[13] = { vNet, v18, vOut + i, vA, vA, vA, vA, vB, vFlow, vA, vB, vMv, vNoise - 4u };
            for (UINT t = 0; t < 13; ++t) list->SetComputeRootDescriptorTable(t, views.At(at[t]));
            list->SetComputeRootConstantBufferView(13, upload->GetGPUVirtualAddress() + 256);
            list->SetComputeRootUnorderedAccessView(14, map0->GetGPUVirtualAddress());
            list->SetComputeRootUnorderedAccessView(15, map1->GetGPUVirtualAddress());
            if (i)
            {
                list->SetComputeRootUnorderedAccessView(16, bCols->GetGPUVirtualAddress());
                for (UINT u = 17; u <= 21; ++u) list->SetComputeRootUnorderedAccessView(u, dummy->GetGPUVirtualAddress());
            }
            list->SetPipelineState(i ? cs.sharpQuads.Get() : w1d.composeQuads.Get());
            list->Dispatch(gx, gy, 1);
        }
        ctx.SubmitAndWait();

        const auto plain = AsWords(ctx.ReadbackTex2D(out[0].Get(), W, H, 4, kWrite)), sharp = AsWords(ctx.ReadbackTex2D(out[1].Get(), W, H, 4, kWrite));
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
        const bool ok = !debug && (sc.shift == 0.0f ? d.maxDiff <= 1u && plainAway < 2.0 : sharpAway < plainAway * 0.9 && plainAway < 120.0);
        errors += !ok;
        std::printf("sharp %-9s: from the real image plain=%.2f sharp=%.2f, sharp against plain max=%u, debug=%llu | %s\n", sc.name,
            plainAway, sharpAway, d.maxDiff, static_cast<unsigned long long>(debug), ok ? "OK" : "FAIL");
        std::fflush(stdout);
    }
    return errors == 0;
}


struct Tier4Psos
{
    ComPtr<ID3D12RootSignature> resetRs, warpRs, composeRs;
    ComPtr<ID3D12PipelineState> resetLists, mask, grow, nearPso, layer, tiles, tilesStats;
    ComPtr<ID3D12PipelineState> compList, compHud, compLayer, sharpList, sharpHud;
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
    std::printf("OK: 12 DX-F Tier 4 Cleaner UI PSOs created cleanly (0 debug errors)\n");
    return p;
}

// Tier 4 Cleaner UI r4 WARP tests:
// 1. 3-list tile partition (each tile appears exactly once across plain/mask/layer, sum == tx*ty)
//    across 1920x1080, 1366x768, 1912x1080, and ratio_15 (960x540 from 640x360, jitter 0).
// 2. Abandoned window: lists headers keep y=0, hudLayer stays untouched.
// 3. Build 71 #2 state discipline: 2 frames in 2 command lists AND 2 frames in 1 command list, 0 debug errors.
// Uses OpticalD3d12Policy::PackD3d12HudWarpCbv and PackD3d12ComposeMapCbv directly.
bool RunTier4CleanerUiTests(DeviceCtx& ctx, const W1dPsos& w1d, const Tier4Psos& t4)
{
    struct Case { const char* name; uint32_t outW, outH, mvW, mvH; };
    constexpr Case kCases[] = {
        { "1080p",    1920, 1080, 960, 540 },
        { "1366x768", 1366,  768, 683, 384 },
        { "1912x1080",1912, 1080, 956, 540 },
        { "ratio_15",  960,  540, 640, 360 },
    };
    int errors = 0;

    auto trans = [](ID3D12GraphicsCommandList* l, ID3D12Resource* r, D3D12_RESOURCE_STATES a, D3D12_RESOURCE_STATES b) {
        D3D12_RESOURCE_BARRIER bar{};
        bar.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        bar.Transition.pResource = r;
        bar.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        bar.Transition.StateBefore = a;
        bar.Transition.StateAfter = b;
        l->ResourceBarrier(1, &bar);
    };
    auto uavBar = [](ID3D12GraphicsCommandList* l, ID3D12Resource* r) {
        D3D12_RESOURCE_BARRIER bar{};
        bar.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        bar.UAV.pResource = r;
        l->ResourceBarrier(1, &bar);
    };

    for (const auto& sc : kCases)
    {
        const uint32_t W = sc.outW, H = sc.outH;
        const uint32_t tx = (W + 15u) / 16u, ty = (H + 15u) / 16u;
        const uint32_t totalTiles = tx * ty;
        const uint32_t flowW = (W + 3u) / 4u, flowH = (H + 3u) / 4u;
        const uint64_t listsBytes = OpticalD3d12Policy::HudListsBytes(tx, ty);
        const uint64_t maskBytes = OpticalD3d12Policy::HudMaskBytes(W, H);
        const uint64_t wideBytes = OpticalD3d12Policy::HudWideBytes(W, H);
        const uint64_t waysBytes = OpticalD3d12Policy::HudWaysBytes(tx, ty);
        const uint64_t layerBytes = OpticalD3d12Policy::HudLayerBytes(W, H);

        // Synthetic frames A/B with static bright HUD box in top-left + shifting background
        std::vector<uint32_t> imgA(size_t(W) * H), imgB(size_t(W) * H);
        for (uint32_t y = 0; y < H; ++y)
        {
            for (uint32_t x = 0; x < W; ++x)
            {
                const bool inHud = (x >= 32u && x < 160u && y >= 32u && y < 96u);
                const uint32_t bgA = ((x * 5u + y * 3u) & 1023u);
                const uint32_t bgB = (((x + 12u) * 5u + y * 3u) & 1023u);
                const uint32_t vA = inHud ? 900u : bgA;
                const uint32_t vB = inHud ? 900u : bgB;
                imgA[size_t(y) * W + x] = vA | (vA << 10u) | (vA << 20u) | (3u << 30u);
                imgB[size_t(y) * W + x] = vB | (vB << 10u) | (vB << 20u) | (3u << 30u);
            }
        }
        auto makeTex = [&](const void* data, uint32_t tw, uint32_t th, DXGI_FORMAT fmt, uint32_t bpp) {
            auto t = ctx.CreateTex2D(tw, th, fmt, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
            ctx.UploadTex2D(t.Get(), tw, th, bpp, data, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            return t;
        };
        auto makeBuf = [&](const void* data, uint64_t bytes, bool uav, D3D12_RESOURCE_STATES afterState) {
            auto b = ctx.CreateBuffer(bytes, D3D12_HEAP_TYPE_DEFAULT,
                uav ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
            ctx.UploadBuffer(b.Get(), data, bytes, afterState);
            return b;
        };

        auto texA = makeTex(imgA.data(), W, H, DXGI_FORMAT_R10G10B10A2_UNORM, 4);
        auto texB = makeTex(imgB.data(), W, H, DXGI_FORMAT_R10G10B10A2_UNORM, 4);
        std::vector<uint32_t> zeroNet(size_t(W) * H * 2u, 0u);
        auto texNet = makeTex(zeroNet.data(), W, H, DXGI_FORMAT_R16G16B16A16_FLOAT, 8);
        auto texOut = ctx.CreateTex2D(W, H, DXGI_FORMAT_R10G10B10A2_UNORM, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        std::vector<float> mvData(size_t(sc.mvW) * sc.mvH * 2u, 6.0f);
        auto texMv = makeTex(mvData.data(), sc.mvW, sc.mvH, DXGI_FORMAT_R32G32_FLOAT, 8);
        std::vector<float> depData(size_t(sc.mvW) * sc.mvH, 0.5f);
        auto texDep = makeTex(depData.data(), sc.mvW, sc.mvH, DXGI_FORMAT_R32_FLOAT, 4);
        std::vector<uint32_t> noiseData(64u * 64u, 0u);
        auto texNoise = makeTex(noiseData.data(), 64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 4);
        std::vector<uint32_t> flowData(size_t(flowW) * flowH * 2u, 0u);
        auto bufFlow = makeBuf(flowData.data(), flowData.size() * 4u, false, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        std::vector<uint32_t> splatData(size_t(sc.mvW) * sc.mvH * 2u, 0u);
        auto bufSplat = makeBuf(splatData.data(), splatData.size() * 4u, false, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

        uint32_t mapStride = 0, mapRows = 0;
        VulkanPolicy::OpticalMotionMapDims(sc.mvW, sc.mvH, mapStride, mapRows);
        const uint64_t mapBytes = uint64_t(mapStride) * mapRows * 4u;
        auto map0 = ctx.CreateBuffer(mapBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        auto map1 = ctx.CreateBuffer(mapBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        auto dummyUav = ctx.CreateBuffer(256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        auto dummySrv = ctx.CreateBuffer(256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

        // Dirty-initialize HUD buffers (r3 #5 & r4 #3)
        std::vector<uint32_t> dirtyLists(size_t(listsBytes / 4u), 0xA5A5A5A5u);
        auto hudLists = makeBuf(dirtyLists.data(), listsBytes, true, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        auto hudMask0 = ctx.CreateBuffer(maskBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        auto hudMask1 = ctx.CreateBuffer(maskBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        auto hudStamps = ctx.CreateBuffer(256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        auto hudStats = ctx.CreateBuffer(256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        auto hudWide0 = ctx.CreateBuffer(wideBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        auto hudWide1 = ctx.CreateBuffer(wideBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        auto hudWays0 = ctx.CreateBuffer(waysBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        auto hudWays1 = ctx.CreateBuffer(waysBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        std::vector<uint32_t> sentinelLayer(size_t(layerBytes / 4u), 0xA5A5A5A5u);
        auto hudLayer0 = makeBuf(sentinelLayer.data(), layerBytes, true, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        auto hudLayer1 = makeBuf(sentinelLayer.data(), layerBytes, true, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        std::vector<uint32_t> zeros(64u, 0u);
        auto zeroBuf = makeBuf(zeros.data(), 256, false, D3D12_RESOURCE_STATE_COPY_SOURCE);

        uint32_t w[51]{};
        w[4] = flowW; w[5] = flowH; w[6] = flowW;
        w[12] = sc.mvW; w[13] = sc.mvH;
        w[16] = sc.mvW; w[17] = sc.mvH;
        w[20] = FloatBits(1.0f / float(W)); w[21] = FloatBits(1.0f / float(H));
        w[22] = FloatBits(0.5f); w[23] = FloatBits(0.5f);
        w[24] = FloatBits(float(W)); w[25] = FloatBits(float(H));
        w[26] = FloatBits(1.0f / float(W)); w[27] = FloatBits(1.0f / float(H));
        w[28] = FloatBits(float(sc.mvW)); w[29] = FloatBits(float(sc.mvH));
        w[30] = FloatBits(1.0f); w[31] = FloatBits(1.0f);
        w[32] = FloatBits(1.0f); w[33] = FloatBits(1.0f);
        w[36] = 0u; w[37] = 0u; w[38] = W; w[39] = H;
        w[46] = FloatBits(0.5f);

        uint32_t c[18]{};
        c[12] = W; c[13] = H; c[15] = 0u;

        auto cbUpload = ctx.CreateBuffer(1024, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
        uint8_t* cbPtr = nullptr;
        CheckHr(cbUpload->Map(0, nullptr, reinterpret_cast<void**>(&cbPtr)), "MapCb");
        uint32_t cbMotion[64]{}, cbHud[64]{}, cbComp[64]{};
        OpticalD3d12Policy::PackD3d12MotionMapCbv(w, cbMotion);
        OpticalD3d12Policy::PackD3d12HudWarpCbv(w, 1u, true, cbHud);
        OpticalD3d12Policy::PackD3d12ComposeMapCbv(c, w, cbComp);
        std::memcpy(cbPtr + 0, cbMotion, 256);
        std::memcpy(cbPtr + 256, cbHud, 256);
        std::memcpy(cbPtr + 512, cbComp, 256);
        // Zero indirect args for abandoned-window check at offset 768
        D3D12_DISPATCH_ARGUMENTS zeroArgs{ 0u, 0u, 0u };
        std::memcpy(cbPtr + 768, &zeroArgs, sizeof(zeroArgs));

        Views views(ctx);
        const UINT vFlow = views.Buffer(bufFlow.Get(), flowData.size() * 4u, 0u);
        (void)views.Buffer(bufSplat.Get(), splatData.size() * 4u, 0u);
        for (int i = 0; i < 5; ++i) views.Out(texOut.Get());
        const UINT vA = views.Tex(texA.Get());
        const UINT vB = views.Tex(texB.Get());
        const UINT vMv = views.Tex(texMv.Get());
        const UINT vDep = views.Tex(texDep.Get());
        for (int i = 0; i < 4; ++i) views.Tex(texNoise.Get());
        const UINT vNoise = views.Tex(texNoise.Get());
        const UINT vNet = views.Tex(texNet.Get());
        for (int i = 0; i < 4; ++i) views.Tex(texA.Get());
        const UINT vOut = views.Out(texOut.Get());

        auto recordOneFrame = [&](ID3D12GraphicsCommandList* l, bool abandoned, uint32_t parity) {
            ID3D12DescriptorHeap* heaps[] = { views.heap.Get() };
            l->SetDescriptorHeaps(1, heaps);

            // ResetLists (direct Dispatch 1,1,1)
            l->SetComputeRootSignature(t4.resetRs.Get());
            l->SetComputeRootUnorderedAccessView(0, hudLists->GetGPUVirtualAddress());
            l->SetPipelineState(t4.resetLists.Get());
            l->Dispatch(1, 1, 1);

            // MotionMap
            l->SetComputeRootSignature(w1d.warpRs.Get());
            l->SetComputeRootDescriptorTable(0, views.At(vFlow));
            l->SetComputeRootDescriptorTable(1, views.At(vA));
            l->SetComputeRootDescriptorTable(2, views.At(vB));
            l->SetComputeRootDescriptorTable(3, views.At(vMv));
            l->SetComputeRootDescriptorTable(4, views.At(vDep));
            l->SetComputeRootDescriptorTable(5, views.At(vNoise - 4u));
            l->SetComputeRootConstantBufferView(6, cbUpload->GetGPUVirtualAddress() + 0);
            l->SetComputeRootUnorderedAccessView(7, map0->GetGPUVirtualAddress());
            l->SetComputeRootUnorderedAccessView(8, map1->GetGPUVirtualAddress());
            l->SetPipelineState(w1d.motionMap.Get());
            l->Dispatch((sc.mvW + 7u) / 8u, (sc.mvH + 7u) / 8u, 1);

            uavBar(l, map0.Get());
            uavBar(l, map1.Get());
            uavBar(l, hudLists.Get());

            auto* maskPrev = parity ? hudMask0.Get() : hudMask1.Get();
            auto* maskCurr = parity ? hudMask1.Get() : hudMask0.Get();
            auto* widePrev = parity ? hudWide0.Get() : hudWide1.Get();
            auto* wideCurr = parity ? hudWide1.Get() : hudWide0.Get();
            auto* waysPrev = parity ? hudWays0.Get() : hudWays1.Get();
            auto* waysCurr = parity ? hudWays1.Get() : hudWays0.Get();
            auto* layerPrev = parity ? hudLayer0.Get() : hudLayer1.Get();
            auto* layerCurr = parity ? hudLayer1.Get() : hudLayer0.Get();

            l->SetComputeRootSignature(t4.warpRs.Get());
            l->SetComputeRootDescriptorTable(0, views.At(vFlow));
            l->SetComputeRootDescriptorTable(1, views.At(vA));
            l->SetComputeRootDescriptorTable(2, views.At(vB));
            l->SetComputeRootDescriptorTable(3, views.At(vMv));
            l->SetComputeRootDescriptorTable(4, views.At(vDep));
            l->SetComputeRootDescriptorTable(5, views.At(vNoise - 4u));
            l->SetComputeRootConstantBufferView(6, cbUpload->GetGPUVirtualAddress() + 256);
            l->SetComputeRootUnorderedAccessView(7, map0->GetGPUVirtualAddress());
            l->SetComputeRootUnorderedAccessView(8, map1->GetGPUVirtualAddress());
            l->SetComputeRootUnorderedAccessView(9, dummyUav->GetGPUVirtualAddress());
            l->SetComputeRootUnorderedAccessView(10, maskPrev->GetGPUVirtualAddress());
            l->SetComputeRootUnorderedAccessView(11, maskCurr->GetGPUVirtualAddress());
            l->SetComputeRootUnorderedAccessView(12, hudStamps->GetGPUVirtualAddress());
            l->SetComputeRootUnorderedAccessView(13, hudLists->GetGPUVirtualAddress());
            l->SetComputeRootUnorderedAccessView(14, hudStats->GetGPUVirtualAddress());
            l->SetComputeRootUnorderedAccessView(15, widePrev->GetGPUVirtualAddress());
            l->SetComputeRootUnorderedAccessView(16, wideCurr->GetGPUVirtualAddress());
            l->SetComputeRootUnorderedAccessView(17, waysPrev->GetGPUVirtualAddress());
            l->SetComputeRootUnorderedAccessView(18, waysCurr->GetGPUVirtualAddress());
            l->SetComputeRootUnorderedAccessView(19, layerPrev->GetGPUVirtualAddress());
            l->SetComputeRootUnorderedAccessView(20, layerCurr->GetGPUVirtualAddress());
            l->SetComputeRootShaderResourceView(21, dummySrv->GetGPUVirtualAddress());

            l->SetPipelineState(t4.mask.Get());
            if (abandoned) l->ExecuteIndirect(ctx.dispatchSig.Get(), 1, cbUpload.Get(), 768, nullptr, 0);
            else l->Dispatch(tx, ty, 1);

            uavBar(l, maskCurr);
            trans(l, hudLists.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);
            l->SetComputeRootUnorderedAccessView(13, dummyUav->GetGPUVirtualAddress());
            l->SetComputeRootShaderResourceView(21, hudLists->GetGPUVirtualAddress());
            l->SetPipelineState(t4.grow.Get());
            const uint32_t wideW = (W + 3u) / 4u, wideH = (H + 3u) / 4u;
            if (abandoned) l->ExecuteIndirect(ctx.dispatchSig.Get(), 1, cbUpload.Get(), 768, nullptr, 0);
            else l->Dispatch((wideW + 7u) / 8u, (wideH + 7u) / 8u, 1);

            uavBar(l, wideCurr);
            trans(l, hudLists.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            l->SetComputeRootUnorderedAccessView(13, hudLists->GetGPUVirtualAddress());
            l->SetComputeRootShaderResourceView(21, dummySrv->GetGPUVirtualAddress());
            l->SetPipelineState(t4.nearPso.Get());
            if (abandoned) l->ExecuteIndirect(ctx.dispatchSig.Get(), 1, cbUpload.Get(), 768, nullptr, 0);
            else l->Dispatch((tx + 7u) / 8u, (ty + 7u) / 8u, 1);

            uavBar(l, waysCurr);
            trans(l, hudLists.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);
            l->SetComputeRootUnorderedAccessView(13, dummyUav->GetGPUVirtualAddress());
            l->SetComputeRootShaderResourceView(21, hudLists->GetGPUVirtualAddress());
            l->SetPipelineState(t4.layer.Get());
            l->ExecuteIndirect(ctx.dispatchSig.Get(), 1, hudLists.Get(), 48, nullptr, 0);

            uavBar(l, layerCurr);
            uavBar(l, waysCurr);
            trans(l, hudLists.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            l->SetComputeRootUnorderedAccessView(13, hudLists->GetGPUVirtualAddress());
            l->SetComputeRootShaderResourceView(21, dummySrv->GetGPUVirtualAddress());

            trans(l, hudStats.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
            l->CopyBufferRegion(hudStats.Get(), 0, zeroBuf.Get(), 0, 20);
            trans(l, hudStats.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

            l->SetPipelineState(t4.tilesStats.Get());
            if (abandoned) l->ExecuteIndirect(ctx.dispatchSig.Get(), 1, cbUpload.Get(), 768, nullptr, 0);
            else l->Dispatch((tx + 7u) / 8u, (ty + 7u) / 8u, 1);

            if (!abandoned)
            {
                uavBar(l, hudLists.Get());
                trans(l, hudLists.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);
                l->SetComputeRootSignature(t4.composeRs.Get());
                const UINT at[13] = { vNet, vA, vOut, vA, vA, vA, vA, vB, vFlow, vA, vB, vMv, vNoise - 4u };
                for (UINT t = 0; t < 13; ++t) l->SetComputeRootDescriptorTable(t, views.At(at[t]));
                l->SetComputeRootConstantBufferView(13, cbUpload->GetGPUVirtualAddress() + 512);
                l->SetComputeRootUnorderedAccessView(14, map0->GetGPUVirtualAddress());
                l->SetComputeRootUnorderedAccessView(15, map1->GetGPUVirtualAddress());
                l->SetComputeRootUnorderedAccessView(16, dummyUav->GetGPUVirtualAddress());
                l->SetComputeRootUnorderedAccessView(17, maskCurr->GetGPUVirtualAddress());
                l->SetComputeRootUnorderedAccessView(18, dummyUav->GetGPUVirtualAddress());
                l->SetComputeRootUnorderedAccessView(19, wideCurr->GetGPUVirtualAddress());
                l->SetComputeRootUnorderedAccessView(20, layerPrev->GetGPUVirtualAddress());
                l->SetComputeRootUnorderedAccessView(21, layerCurr->GetGPUVirtualAddress());
                l->SetComputeRootShaderResourceView(22, hudLists->GetGPUVirtualAddress());
                l->SetPipelineState(t4.compList.Get());
                l->ExecuteIndirect(ctx.dispatchSig.Get(), 1, hudLists.Get(), 0, nullptr, 0);
                l->SetPipelineState(t4.compHud.Get());
                l->ExecuteIndirect(ctx.dispatchSig.Get(), 1, hudLists.Get(), 16, nullptr, 0);
                l->SetPipelineState(t4.compLayer.Get());
                l->ExecuteIndirect(ctx.dispatchSig.Get(), 1, hudLists.Get(), 32, nullptr, 0);
                trans(l, hudLists.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            }
        };

        // 1. Abandoned window test (only on first case to save time)
        if (sc.outW == 1920u)
        {
            ctx.ResetList();
            recordOneFrame(ctx.list.Get(), /*abandoned=*/true, 0u);
            ctx.SubmitAndWait();
            const auto lWords = AsWords(ctx.ReadbackBuffer(hudLists.Get(), 64u, D3D12_RESOURCE_STATE_UNORDERED_ACCESS));
            const auto layerWords = AsWords(ctx.ReadbackBuffer(hudLayer0.Get(), 256u, D3D12_RESOURCE_STATE_UNORDERED_ACCESS));
            bool abOk = (lWords[1] == 0u && lWords[5] == 0u && lWords[9] == 0u && lWords[13] == 0u);
            for (uint32_t v : layerWords) if (v != 0xA5A5A5A5u) abOk = false;
            const uint64_t dbgAb = DrainDebugErrors(ctx.infoQueue.Get());
            abOk = abOk && (dbgAb == 0u);
            errors += !abOk;
            std::printf("tier4 abandoned : headers_y=(%u,%u,%u,%u) layer_untouched=%d debug=%llu | %s\n",
                lWords[1], lWords[5], lWords[9], lWords[13], abOk ? 1 : 0, static_cast<unsigned long long>(dbgAb), abOk ? "OK" : "FAIL");
        }

        // 2. Two frames in TWO command lists (Build 71 #2)
        ctx.ResetList();
        recordOneFrame(ctx.list.Get(), false, 0u);
        ctx.SubmitAndWait();
        ctx.ResetList();
        recordOneFrame(ctx.list.Get(), false, 1u);
        ctx.SubmitAndWait();
        const uint64_t dbg2Lists = DrainDebugErrors(ctx.infoQueue.Get());

        // 3. Two frames in ONE command list (Build 71 #2)
        ctx.ResetList();
        recordOneFrame(ctx.list.Get(), false, 0u);
        recordOneFrame(ctx.list.Get(), false, 1u);
        ctx.SubmitAndWait();
        const uint64_t dbg1List = DrainDebugErrors(ctx.infoQueue.Get());

        // 4. Verify 3-list partition: sum == tx*ty and every tile appears exactly once
        const auto lWords = AsWords(ctx.ReadbackBuffer(hudLists.Get(), listsBytes, D3D12_RESOURCE_STATE_UNORDERED_ACCESS));
        const auto sWords = AsWords(ctx.ReadbackBuffer(hudStats.Get(), 20u, D3D12_RESOURCE_STATE_UNORDERED_ACCESS));
        const uint32_t cPlain = lWords[3], cMask = lWords[7], cLayer = lWords[11];
        std::vector<uint8_t> seen(totalTiles, 0u);
        uint32_t dupOrOob = 0u;
        for (uint32_t li = 0; li < 3u; ++li)
        {
            const uint32_t cnt = lWords[li * 4u + 3u];
            const uint32_t base = 16u + li * totalTiles;
            for (uint32_t k = 0; k < cnt; ++k)
            {
                const uint32_t packed = lWords[base + k];
                const uint32_t px = packed & 0xFFFFu;
                const uint32_t py = packed >> 16u;
                if (px >= tx || py >= ty || ++seen[py * tx + px] != 1u)
                    ++dupOrOob;
            }
        }
        uint32_t missing = 0u;
        for (uint8_t v : seen) if (v != 1u) ++missing;
        const bool ok = (cPlain + cMask + cLayer == totalTiles) && (dupOrOob == 0u) && (missing == 0u) &&
                        (sWords[2] == totalTiles) && (dbg2Lists == 0u) && (dbg1List == 0u);
        errors += !ok;
        std::printf("tier4 %-10s: tiles=%u (plain=%u mask=%u layer=%u) dup=%u miss=%u stats_tot=%u dbg=(%llu,%llu) | %s\n",
            sc.name, totalTiles, cPlain, cMask, cLayer, dupOrOob, missing, sWords[2],
            static_cast<unsigned long long>(dbg2Lists), static_cast<unsigned long long>(dbg1List), ok ? "OK" : "FAIL");
        std::fflush(stdout);
    }
    return errors == 0;
}

void PrintUsage()
{
    std::printf(
        "Usage: D3D12ComposeCompare.exe [--dir <dxil_dir>] [--warp-old <DeltaWarp4d0dee8a.dxil>] --ref <RefCompose.dxil>\n"
        "       D3D12ComposeCompare.exe [--dir <dxil_dir>] --orig-dir <dumped_dir>\n"
        "       [--gpu | --warp] [--colsharp-dir <dir of the ColumnSplat and SharpMotion DXIL>] [--tier4-dir <dir of Tier 4 Cleaner UI DXIL>]\n"
        "RefCompose.dxil: dxc -T cs_6_4 -E main -O3 -opt-disable aggressive-reassociation -DSTORED -I third_party\\delta_fg -Fo RefCompose.dxil third_party\\delta_fg\\DeltaCompose.hlsl\n");
}

} // namespace

int main(int argc, char** argv)
{
    fs::path dir = "third_party/delta_fg", colSharpDir, tier4Dir, warpOld, refCompose, origDir;
    bool useWarp = true;
    for (int i = 1; i < argc; ++i)
    {
        const std::string arg = argv[i];
        if (arg == "--dir" && i + 1 < argc) dir = argv[++i];
        else if (arg == "--warp-old" && i + 1 < argc) warpOld = argv[++i];
        else if (arg == "--ref" && i + 1 < argc) refCompose = argv[++i];
        else if (arg == "--orig-dir" && i + 1 < argc) origDir = argv[++i];
        else if (arg == "--colsharp-dir" && i + 1 < argc) colSharpDir = argv[++i];
        else if (arg == "--tier4-dir" && i + 1 < argc) tier4Dir = argv[++i];
        else if (arg == "--gpu") useWarp = false;
        else if (arg == "--warp") useWarp = true;
        else if (arg == "--help" || arg == "-h") { PrintUsage(); return 0; }
        else { std::fprintf(stderr, "Unknown arg: %s\n", arg.c_str()); PrintUsage(); return 2; }
    }
    if (origDir.empty() && refCompose.empty()) { PrintUsage(); return 2; }
    if (warpOld.empty()) warpOld = dir / "DeltaWarp4d0dee8a.dxil";

    DeviceCtx ctx;
    ctx.Init(useWarp);
    if (!ctx.infoQueue)
        std::printf("NOTE: no D3D12 debug layer here; its checks are skipped\n");
    const W1dPsos psos = LoadW1dPsos(ctx, dir);
    const Reference ref = LoadReference(ctx, psos, warpOld, refCompose, origDir);
    int failures = 0;
    for (const Scene& sc : kScenes)
        failures += RunScene(ctx, psos, ref, sc) ? 0 : 1;
    if (!colSharpDir.empty())
    {
        const ColSharpPsos csPsos = LoadColSharpPsos(ctx, colSharpDir);
        if (!RunColumnSplatTests(ctx, psos, csPsos)) ++failures;
        if (!RunSharpMotionTests(ctx, psos, csPsos)) ++failures;
    }
    if (!tier4Dir.empty())
    {
        const Tier4Psos t4Psos = LoadTier4Psos(ctx, tier4Dir);
        if (!RunTier4CleanerUiTests(ctx, psos, t4Psos)) ++failures;
    }
    std::printf("D3D12ComposeCompare: %zu scenes, %d failed, reference=%s, %s\n", std::size(kScenes), failures,
        ref.stock ? "XeFG's own shaders" : "DeltaWarp + stored-warp composition", ctx.adapterName.c_str());
    return failures == 0 ? 0 : 1;
}
