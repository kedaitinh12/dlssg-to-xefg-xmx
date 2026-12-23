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
    constexpr auto kRead = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    constexpr auto kWrite = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;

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
    std::printf("PASS: 5 DX-A ColumnSplat/SharpMotion PSOs created cleanly (0 debug errors)\n");
    return p;
}

static bool IsNanOrInfBits(float x)
{
    return (FloatBits(x) & 0x7F800000u) == 0x7F800000u;
}

static void CpuReferenceSplat(
    uint32_t w, uint32_t h,
    const std::vector<float>& mv,   // 2*w*h floats
    const std::vector<float>& dep,  // w*h floats
    float scaleX, float scaleY, bool standardDepth,
    std::vector<uint32_t>& outStockWords)
{
    outStockWords.assign(size_t(w) * h * 2u, 0u);
    const float invW = 1.0f / float(w);
    const float invH = 1.0f / float(h);
    const float fw = float(w);
    const float fh = float(h);
    for (uint32_t py = 0; py < h; ++py)
    {
        for (uint32_t px = 0; px < w; ++px)
        {
            const float mvx = mv[(size_t(py) * w + px) * 2u + 0u];
            const float mvy = mv[(size_t(py) * w + px) * 2u + 1u];
            const float ux = (float(px) + 0.5f) * invW;
            const float uy = (float(py) + 0.5f) * invH;
            const float dx = mvx * scaleX;
            const float dy = mvy * scaleY;
            if (IsNanOrInfBits(dx) || IsNanOrInfBits(dy)) continue;
            const float ox = dx * 2.0f + ux;
            const float oy = dy * 2.0f + uy;
            if (ox < 0.0f || ox >= 1.0f || oy < 0.0f || oy >= 1.0f) continue;

            const int32_t tx = int32_t(ox * fw);
            const int32_t ty = int32_t(oy * fh);
            const uint32_t cell = uint32_t(ty) * w + uint32_t(tx);

            float z = dep[size_t(py) * w + px];
            if (standardDepth) z = 1.0f - z;
            const uint32_t zb = FloatBits(1.0f - z);
            const uint32_t lo = (zb < 0x3A83126Fu) ? 0x3A83126Fu : zb;
            const uint32_t depth15 = (std::min<uint32_t>(lo, 0x3F800000u) >> 13) & 0x7FFFu;
            const uint32_t word = (depth15 << 16) | (uint32_t(px) << 1) | 1u;

            for (int32_t ny = ty - 1; ny <= ty + 1; ++ny)
            {
                if (ny < 0 || ny >= int32_t(h)) continue;
                for (int32_t nx = tx - 1; nx <= tx + 1; ++nx)
                {
                    if (nx < 0 || nx >= int32_t(w)) continue;
                    const size_t dst = (size_t(ny) * w + size_t(nx)) * 2u;
                    const uint32_t slot = (nx == tx && ny == ty) ? 0u : 1u;
                    outStockWords[dst + slot] = std::max(outStockWords[dst + slot], word);
                }
            }
            (void)cell;
        }
    }
}

bool RunColumnSplatTests(DeviceCtx& ctx, const W1dPsos& w1d, const ColSharpPsos& cs)
{
    struct SplatCase { const char* name; uint32_t w; uint32_t h; bool edgeValues; };
    const SplatCase cases[] = {
        { "even_64x36", 64, 36, false },
        { "odd_33x19",  33, 19, false },
        { "row_17x1",   17,  1, false },
        { "edge_48x28", 48, 28, true  },
    };
    int errors = 0;
    constexpr uint32_t kGuardBytes = 256u;
    constexpr uint32_t kSentinel = 0xA5A55A5Au;

    auto dummyBuf = ctx.CreateBuffer(256u, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    for (const auto& sc : cases)
    {
        for (int depthMode = 0; depthMode < 2; ++depthMode)
        {
            const bool standardDepth = (depthMode == 1);
            const uint32_t W = sc.w, H = sc.h;
            std::vector<float> mv(size_t(W) * H * 2u, 0.0f);
            std::vector<float> dep(size_t(W) * H, 0.5f);
            uint32_t rng = 0x12345678u ^ (W * 131u + H * 17u + depthMode * 997u);
            auto nextF = [&]() -> float {
                rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
                return float(rng & 0xFFFFu) / 65535.0f;
            };
            for (uint32_t y = 0; y < H; ++y)
            {
                for (uint32_t x = 0; x < W; ++x)
                {
                    const size_t idx = size_t(y) * W + x;
                    float vx = (nextF() - 0.5f) * 0.25f;
                    float vy = (nextF() - 0.5f) * 0.25f;
                    if (sc.edgeValues)
                    {
                        const uint32_t m = uint32_t(idx) % 11u;
                        if (m == 0) { vx = std::numeric_limits<float>::quiet_NaN(); vy = 0.01f; }
                        else if (m == 1) { vx = std::numeric_limits<float>::infinity(); vy = -std::numeric_limits<float>::infinity(); }
                        else if (m == 2) { vx = 60000.0f; vy = -60000.0f; }
                        else if (m == 3) { vx = -60000.0f; vy = 60000.0f; }
                    }
                    mv[idx * 2u + 0u] = vx;
                    mv[idx * 2u + 1u] = vy;
                    dep[idx] = 0.05f + 0.90f * nextF();
                }
            }

            const float scaleX = 0.5f, scaleY = 0.5f;
            std::vector<uint32_t> refStock;
            CpuReferenceSplat(W, H, mv, dep, scaleX, scaleY, standardDepth, refStock);

            const uint64_t stockBytes = uint64_t(W) * H * 8ull;
            const uint64_t colBytes = uint64_t(W + 1u) * H * 8ull;
            auto mvTex = ctx.CreateTex2D(W, H, DXGI_FORMAT_R32G32_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
            auto depTex = ctx.CreateTex2D(W, H, DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
            ctx.UploadTex2D(mvTex.Get(), W, H, 8, mv.data(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            ctx.UploadTex2D(depTex.Get(), W, H, 4, dep.data(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

            auto colsBuf = ctx.CreateBuffer(colBytes + kGuardBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
            std::vector<uint32_t> initCols(size_t((colBytes + kGuardBytes) / 4u), kSentinel);
            ctx.UploadBuffer(colsBuf.Get(), initCols.data(), colBytes + kGuardBytes, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

            D3D12_DESCRIPTOR_HEAP_DESC hd{};
            hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
            hd.NumDescriptors = 8;
            hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
            ComPtr<ID3D12DescriptorHeap> heap;
            CheckHr(ctx.device->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&heap)), "SplatHeap");
            const UINT inc = ctx.device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
            auto cpuH = [&](UINT i) { D3D12_CPU_DESCRIPTOR_HANDLE h = heap->GetCPUDescriptorHandleForHeapStart(); h.ptr += SIZE_T(i) * inc; return h; };
            auto gpuH = [&](UINT i) { D3D12_GPU_DESCRIPTOR_HANDLE h = heap->GetGPUDescriptorHandleForHeapStart(); h.ptr += UINT64(i) * inc; return h; };

            D3D12_SHADER_RESOURCE_VIEW_DESC sd{};
            sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
            sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            sd.Texture2D.MipLevels = 1;
            sd.Format = DXGI_FORMAT_R32G32_FLOAT;
            ctx.device->CreateShaderResourceView(mvTex.Get(), &sd, cpuH(0));
            sd.Format = DXGI_FORMAT_R32_FLOAT;
            ctx.device->CreateShaderResourceView(depTex.Get(), &sd, cpuH(1));

            // Clear cols with D12SplatClear, then splat with D12SplatInverted/Standard
            const uint32_t clearGroupsTotal = uint32_t((colBytes + 1023ull) / 1024ull);
            const uint32_t clearGx = std::min<uint32_t>(clearGroupsTotal, 32768u);
            const uint32_t clearGy = (clearGroupsTotal + clearGx - 1u) / clearGx;
            uint32_t clearConsts[12]{};
            clearConsts[0] = uint32_t(colBytes / 4u);
            clearConsts[1] = clearGx;

            uint32_t splatConsts[12]{};
            splatConsts[0] = W;
            splatConsts[1] = H;
            splatConsts[2] = W;
            splatConsts[3] = H;
            splatConsts[4] = FloatBits(1.0f / float(W));
            splatConsts[5] = FloatBits(1.0f / float(H));
            splatConsts[6] = FloatBits(scaleX);
            splatConsts[7] = FloatBits(scaleY);

            ctx.ResetList();
            ID3D12DescriptorHeap* heaps[] = { heap.Get() };
            ctx.list->SetDescriptorHeaps(1, heaps);
            ctx.list->SetComputeRootSignature(cs.splatRs.Get());
            ctx.list->SetComputeRootDescriptorTable(0, gpuH(0));
            ctx.list->SetComputeRootDescriptorTable(1, gpuH(1));
            ctx.list->SetComputeRoot32BitConstants(2, 12, clearConsts, 0);
            ctx.list->SetComputeRootUnorderedAccessView(3, colsBuf->GetGPUVirtualAddress());
            ctx.list->SetPipelineState(cs.splatClear.Get());
            ctx.list->Dispatch(clearGx, clearGy, 1);

            D3D12_RESOURCE_BARRIER uavB{};
            uavB.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
            uavB.UAV.pResource = colsBuf.Get();
            ctx.list->ResourceBarrier(1, &uavB);

            ctx.list->SetComputeRoot32BitConstants(2, 12, splatConsts, 0);
            ctx.list->SetPipelineState(standardDepth ? cs.splatStandard.Get() : cs.splatInverted.Get());
            ctx.list->Dispatch((W + 15u) / 16u, (H + 7u) / 8u, 1);
            ctx.SubmitAndWait();

            const auto colsWords = AsWords(ctx.ReadbackBuffer(colsBuf.Get(), colBytes + kGuardBytes, D3D12_RESOURCE_STATE_UNORDERED_ACCESS));
            bool guardOk = true;
            for (size_t i = size_t(colBytes / 4u); i < colsWords.size(); ++i)
                if (colsWords[i] != kSentinel) guardOk = false;

            uint64_t wordDiffs = 0;
            uint64_t nonZero = 0;
            for (uint32_t y = 0; y < H; ++y)
            {
                for (uint32_t x = 0; x < W; ++x)
                {
                    const size_t bi0 = (size_t(y) * (W + 1u) + x) * 2u;
                    const size_t bi1 = (size_t(y) * (W + 1u) + x + 1u) * 2u;
                    const uint32_t w0 = std::max(colsWords[bi0 + 0u], colsWords[bi1 + 0u]);
                    const uint32_t w1 = std::max(colsWords[bi0 + 1u], colsWords[bi1 + 1u]);
                    const size_t ai = (size_t(y) * W + x) * 2u;
                    if (w0 != refStock[ai + 0u]) ++wordDiffs;
                    if (w1 != refStock[ai + 1u]) ++wordDiffs;
                    if (refStock[ai + 0u] != 0u || refStock[ai + 1u] != 0u) ++nonZero;
                }
            }
            const bool fillOk = (W != 64u) || (nonZero * 10u >= uint64_t(W) * H);

            // Also test D12MotionMap vs D12MotionMapColumns bit-exactness on this splat
            const uint32_t mapStride = OpticalD3d12Policy::OpticalMapStride(W);
            const uint32_t mapRows = OpticalD3d12Policy::OpticalMapRows(H);
            const uint64_t map0Bytes = uint64_t(mapStride) * mapRows * 4ull;
            const uint64_t map1Bytes = uint64_t(mapStride) * mapRows * 8ull;

            auto stockBuf = ctx.CreateBuffer(stockBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
            ctx.UploadBuffer(stockBuf.Get(), refStock.data(), stockBytes, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            auto map0A = ctx.CreateBuffer(map0Bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            auto map1A = ctx.CreateBuffer(map1Bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            auto map0B = ctx.CreateBuffer(map0Bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            auto map1B = ctx.CreateBuffer(map1Bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            auto cbvBuf = ctx.CreateBuffer(256u, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
            uint32_t cbv[64]{};
            cbv[16] = W; cbv[17] = H;
            cbv[60] = mapStride; cbv[61] = mapRows;
            {
                void* p = nullptr;
                CheckHr(cbvBuf->Map(0, nullptr, &p), "MapMapCbv");
                std::memcpy(p, cbv, sizeof(cbv));
                cbvBuf->Unmap(0, nullptr);
            }

            D3D12_SHADER_RESOURCE_VIEW_DESC rawSrv{};
            rawSrv.Format = DXGI_FORMAT_R32_TYPELESS;
            rawSrv.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
            rawSrv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            rawSrv.Buffer.NumElements = UINT(stockBytes / 4u);
            rawSrv.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
            // Table 0 for warp has 3 descriptors: t0, t8, u0
            ctx.device->CreateShaderResourceView(stockBuf.Get(), &rawSrv, cpuH(2)); // t0 (unused by MotionMap)
            ctx.device->CreateShaderResourceView(stockBuf.Get(), &rawSrv, cpuH(3)); // t8 (stock splat)
            D3D12_UNORDERED_ACCESS_VIEW_DESC dummyUav{};
            dummyUav.Format = DXGI_FORMAT_R32_TYPELESS;
            dummyUav.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
            dummyUav.Buffer.NumElements = 64;
            dummyUav.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
            ctx.device->CreateUnorderedAccessView(dummyBuf.Get(), nullptr, &dummyUav, cpuH(4)); // u0

            ctx.ResetList();
            ctx.list->SetDescriptorHeaps(1, heaps);
            ctx.list->SetComputeRootSignature(w1d.warpRs.Get());
            ctx.list->SetComputeRootDescriptorTable(0, gpuH(2));
            ctx.list->SetComputeRootConstantBufferView(6, cbvBuf->GetGPUVirtualAddress());
            ctx.list->SetComputeRootUnorderedAccessView(7, map0A->GetGPUVirtualAddress());
            ctx.list->SetComputeRootUnorderedAccessView(8, map1A->GetGPUVirtualAddress());
            ctx.list->SetPipelineState(w1d.motionMap.Get());
            ctx.list->Dispatch((W + 2u + 7u) / 8u, (H + 2u + 7u) / 8u, 1);

            ctx.list->SetComputeRootSignature(cs.warp2Rs.Get());
            ctx.list->SetComputeRootDescriptorTable(0, gpuH(2));
            ctx.list->SetComputeRootConstantBufferView(6, cbvBuf->GetGPUVirtualAddress());
            ctx.list->SetComputeRootUnorderedAccessView(7, map0B->GetGPUVirtualAddress());
            ctx.list->SetComputeRootUnorderedAccessView(8, map1B->GetGPUVirtualAddress());
            ctx.list->SetComputeRootUnorderedAccessView(9, colsBuf->GetGPUVirtualAddress());
            for (UINT u = 10; u <= 20; ++u)
                ctx.list->SetComputeRootUnorderedAccessView(u, dummyBuf->GetGPUVirtualAddress());
            ctx.list->SetPipelineState(cs.motionMapCols.Get());
            ctx.list->Dispatch((W + 2u + 7u) / 8u, (H + 2u + 7u) / 8u, 1);
            ctx.SubmitAndWait();

            const auto m0A = AsWords(ctx.ReadbackBuffer(map0A.Get(), map0Bytes, D3D12_RESOURCE_STATE_UNORDERED_ACCESS));
            const auto m0B = AsWords(ctx.ReadbackBuffer(map0B.Get(), map0Bytes, D3D12_RESOURCE_STATE_UNORDERED_ACCESS));
            const auto m1A = AsWords(ctx.ReadbackBuffer(map1A.Get(), map1Bytes, D3D12_RESOURCE_STATE_UNORDERED_ACCESS));
            const auto m1B = AsWords(ctx.ReadbackBuffer(map1B.Get(), map1Bytes, D3D12_RESOURCE_STATE_UNORDERED_ACCESS));
            uint64_t mapDiffs = 0;
            for (size_t i = 0; i < m0A.size(); ++i) if (m0A[i] != m0B[i]) ++mapDiffs;
            for (size_t i = 0; i < m1A.size(); ++i) if (m1A[i] != m1B[i]) ++mapDiffs;

            const uint64_t dbgErrs = DrainDebugErrors(ctx.infoQueue.Get());
            const bool ok = guardOk && fillOk && (wordDiffs == 0) && (mapDiffs == 0) && (dbgErrs == 0);
            if (!ok) ++errors;
            std::printf("splat %-10s %-8s: splatDiff=%llu mapDiff=%llu guard=%s fill=%llu/%u dbg=%llu | %s\n",
                sc.name, standardDepth ? "standard" : "inverted",
                static_cast<unsigned long long>(wordDiffs),
                static_cast<unsigned long long>(mapDiffs),
                guardOk ? "OK" : "FAIL",
                static_cast<unsigned long long>(nonZero), W * H,
                static_cast<unsigned long long>(dbgErrs),
                ok ? "OK" : "FAIL");
        }
    }
    return errors == 0;
}

bool RunSharpMotionTests(DeviceCtx& ctx, const W1dPsos& w1d, const ColSharpPsos& cs)
{
    int errors = 0;
    const uint32_t W = 256, H = 144;
    const uint32_t mW = W / 2, mH = H / 2;
    const uint32_t mapStride = OpticalD3d12Policy::OpticalMapStride(mW);
    const uint32_t mapRows = OpticalD3d12Policy::OpticalMapRows(mH);
    const uint64_t map0Bytes = uint64_t(mapStride) * mapRows * 4ull;
    const uint64_t map1Bytes = uint64_t(mapStride) * mapRows * 8ull;
    const uint64_t colBytes = uint64_t(mW + 1u) * mH * 8ull;

    auto dummyBuf = ctx.CreateBuffer(256u, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    auto d18 = ctx.CreateBuffer(uint64_t(W) * H * 16ull, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    auto d19 = ctx.CreateBuffer(uint64_t(W) * H * 16ull, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    auto d20 = ctx.CreateBuffer(uint64_t(W) * H * 16ull, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    // Network weights favoring warped color (ch12..19) so SharpMotion path is exercised
    std::vector<uint32_t> w18(size_t(W) * H * 4u, 0u);
    std::vector<uint32_t> w19(size_t(W) * H * 4u, 0u);
    std::vector<uint32_t> w20(size_t(W) * H * 4u, 0u);
    {
        const uint32_t pHalf0 = (uint32_t(FloatToHalf(0.5f)) << 16) | uint32_t(FloatToHalf(0.5f));
        const uint32_t pOne = (uint32_t(FloatToHalf(0.0f)) << 16) | uint32_t(FloatToHalf(1.0f));
        for (size_t i = 0; i < size_t(W) * H; ++i)
        {
            w19[i * 4u + 2u] = pHalf0; // ch12, ch13 = 0.5
            w19[i * 4u + 3u] = pHalf0; // ch14, ch15 = 0.5
            w20[i * 4u + 0u] = pOne;   // ch16 = 1.0, ch17 = 0.0
        }
    }
    ctx.UploadBuffer(d18.Get(), w18.data(), w18.size() * 4u, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    ctx.UploadBuffer(d19.Get(), w19.data(), w19.size() * 4u, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    ctx.UploadBuffer(d20.Get(), w20.data(), w20.size() * 4u, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    auto texZero = ctx.CreateTex2D(W, H, DXGI_FORMAT_R10G10B10A2_UNORM, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    std::vector<uint32_t> zeroPx(size_t(W) * H, 0u);
    ctx.UploadTex2D(texZero.Get(), W, H, 4, zeroPx.data(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    auto texFlow = ctx.CreateTex2D(mW, mH, DXGI_FORMAT_R16G16_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    auto texFrameA = ctx.CreateTex2D(W, H, DXGI_FORMAT_R10G10B10A2_UNORM, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    auto texFrameB = ctx.CreateTex2D(W, H, DXGI_FORMAT_R10G10B10A2_UNORM, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    auto texMv = ctx.CreateTex2D(mW, mH, DXGI_FORMAT_R32G32_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    auto texDep = ctx.CreateTex2D(mW, mH, DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    auto outQuads = ctx.CreateTex2D(W, H, DXGI_FORMAT_R10G10B10A2_UNORM, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    auto outSharp = ctx.CreateTex2D(W, H, DXGI_FORMAT_R10G10B10A2_UNORM, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    auto colsBuf = ctx.CreateBuffer(colBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    auto map0Buf = ctx.CreateBuffer(map0Bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    auto map1Buf = ctx.CreateBuffer(map1Bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    auto dummyRaw = ctx.CreateBuffer(256u, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    auto cbvBuf = ctx.CreateBuffer(512u, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);

    D3D12_DESCRIPTOR_HEAP_DESC hd{};
    hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    hd.NumDescriptors = 32;
    hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    ComPtr<ID3D12DescriptorHeap> heap;
    CheckHr(ctx.device->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&heap)), "SharpHeap");
    const UINT inc = ctx.device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    auto cpuH = [&](UINT i) { D3D12_CPU_DESCRIPTOR_HANDLE h = heap->GetCPUDescriptorHandleForHeapStart(); h.ptr += SIZE_T(i) * inc; return h; };
    auto gpuH = [&](UINT i) { D3D12_GPU_DESCRIPTOR_HANDLE h = heap->GetGPUDescriptorHandleForHeapStart(); h.ptr += UINT64(i) * inc; return h; };

    auto makeTexSrv = [&](ID3D12Resource* r, DXGI_FORMAT f, UINT slot) {
        D3D12_SHADER_RESOURCE_VIEW_DESC sd{};
        sd.Format = f; sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING; sd.Texture2D.MipLevels = 1;
        ctx.device->CreateShaderResourceView(r, &sd, cpuH(slot));
    };
    auto makeStructSrv = [&](ID3D12Resource* r, UINT numElems, UINT slot) {
        D3D12_SHADER_RESOURCE_VIEW_DESC sd{};
        sd.Format = DXGI_FORMAT_UNKNOWN; sd.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
        sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        sd.Buffer.NumElements = numElems; sd.Buffer.StructureByteStride = 16;
        ctx.device->CreateShaderResourceView(r, &sd, cpuH(slot));
    };
    auto makeRawSrv = [&](ID3D12Resource* r, UINT numWords, UINT slot) {
        D3D12_SHADER_RESOURCE_VIEW_DESC sd{};
        sd.Format = DXGI_FORMAT_R32_TYPELESS; sd.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
        sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        sd.Buffer.NumElements = numWords; sd.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
        ctx.device->CreateShaderResourceView(r, &sd, cpuH(slot));
    };
    auto makeTexUav = [&](ID3D12Resource* r, DXGI_FORMAT f, UINT slot) {
        D3D12_UNORDERED_ACCESS_VIEW_DESC ud{};
        ud.Format = f; ud.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
        ctx.device->CreateUnorderedAccessView(r, nullptr, &ud, cpuH(slot));
    };

    // Slots 0..4: t0..t4 (zero)
    for (UINT i = 0; i < 5; ++i) makeTexSrv(texZero.Get(), DXGI_FORMAT_R10G10B10A2_UNORM, i);
    // Slots 5..7: t5..t7 (d18, d19, d20)
    makeStructSrv(d18.Get(), W * H, 5);
    makeStructSrv(d19.Get(), W * H, 6);
    makeStructSrv(d20.Get(), W * H, 7);
    // Slot 8: outQuads, Slot 9: outSharp
    makeTexUav(outQuads.Get(), DXGI_FORMAT_R10G10B10A2_UNORM, 8);
    makeTexUav(outSharp.Get(), DXGI_FORMAT_R10G10B10A2_UNORM, 9);
    // Slot 10: t8..t12 (zero)
    makeTexSrv(texZero.Get(), DXGI_FORMAT_R10G10B10A2_UNORM, 10);
    // Slot 11: t17 (raw), Slot 12: t20 (frameA), Slot 13: t21 (frameB), Slot 14: t29 (mv), Slots 15..19: table5 (slot 19 = t31 flow)
    makeRawSrv(dummyRaw.Get(), 64, 11);
    makeTexSrv(texFrameA.Get(), DXGI_FORMAT_R10G10B10A2_UNORM, 12);
    makeTexSrv(texFrameB.Get(), DXGI_FORMAT_R10G10B10A2_UNORM, 13);
    makeTexSrv(texMv.Get(), DXGI_FORMAT_R32G32_FLOAT, 14);
    for (UINT i = 15; i < 19; ++i) makeRawSrv(dummyRaw.Get(), 64, i);
    makeTexSrv(texFlow.Get(), DXGI_FORMAT_R16G16_FLOAT, 19);
    // Slot 20: mv, Slot 21: dep (for splat)
    makeTexSrv(texMv.Get(), DXGI_FORMAT_R32G32_FLOAT, 20);
    makeTexSrv(texDep.Get(), DXGI_FORMAT_R32_FLOAT, 21);

    auto samplePattern = [](float x, float y) -> std::array<float, 3> {
        const float r = 0.5f + 0.45f * std::sin(x * 0.73f) * std::cos(y * 0.59f);
        const float g = 0.5f + 0.45f * std::sin((x + y) * 0.47f);
        const float b = 0.5f + 0.45f * std::cos((x - y * 1.3f) * 0.61f);
        return { r, g, b };
    };

    struct SharpCase { const char* name; float shiftPx; float t; bool expectBitExact; };
    const SharpCase sharpCases[] = {
        { "still_0px",     0.0f, 0.50f, true  },
        { "move_12px_t25", 12.0f, 0.25f, false },
        { "move_36px_t50", 36.0f, 0.50f, false },
        { "move_90px_t75", 90.0f, 0.75f, false },
    };

    for (const auto& sc : sharpCases)
    {
        std::vector<uint32_t> imgA(size_t(W) * H), imgB(size_t(W) * H), imgGT(size_t(W) * H);
        for (uint32_t y = 0; y < H; ++y)
        {
            for (uint32_t x = 0; x < W; ++x)
            {
                auto cA = samplePattern(float(x), float(y));
                auto cB = samplePattern(float(x) - sc.shiftPx, float(y));
                auto cM = samplePattern(float(x) - sc.shiftPx * sc.t, float(y));
                imgA[size_t(y) * W + x]  = PackRgb10A2(cA[0], cA[1], cA[2], 1.0f);
                imgB[size_t(y) * W + x]  = PackRgb10A2(cB[0], cB[1], cB[2], 1.0f);
                imgGT[size_t(y) * W + x] = PackRgb10A2(cM[0], cM[1], cM[2], 1.0f);
            }
        }
        std::vector<float> mv(size_t(mW) * mH * 2u, 0.0f);
        std::vector<float> dep(size_t(mW) * mH, 0.5f);
        std::vector<uint16_t> flow(size_t(mW) * mH * 2u, 0u);
        const float mvxNorm = -(sc.shiftPx / float(W)); // B->A motion in UV
        const uint16_t fxH = FloatToHalf(sc.shiftPx / float(W));
        const uint16_t fyH = FloatToHalf(0.0f);
        for (size_t i = 0; i < size_t(mW) * mH; ++i)
        {
            mv[i * 2u + 0u] = mvxNorm;
            mv[i * 2u + 1u] = 0.0f;
            flow[i * 2u + 0u] = fxH;
            flow[i * 2u + 1u] = fyH;
        }
        ctx.UploadTex2D(texFrameA.Get(), W, H, 4, imgA.data(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        ctx.UploadTex2D(texFrameB.Get(), W, H, 4, imgB.data(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        ctx.UploadTex2D(texMv.Get(), mW, mH, 8, mv.data(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        ctx.UploadTex2D(texDep.Get(), mW, mH, 4, dep.data(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        ctx.UploadTex2D(texFlow.Get(), mW, mH, 4, flow.data(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

        uint32_t mapCbv[64]{};
        mapCbv[16] = mW; mapCbv[17] = mH;
        mapCbv[60] = mapStride; mapCbv[61] = mapRows;

        uint32_t compCbv[64]{};
        compCbv[0] = W; compCbv[1] = H;
        compCbv[16] = mW; compCbv[17] = mH;
        compCbv[18] = mW + 1u; compCbv[19] = mH;
        compCbv[20] = FloatBits(1.0f / float(W));
        compCbv[21] = FloatBits(1.0f / float(H));
        compCbv[22] = FloatBits(1.0f / float(mW));
        compCbv[23] = FloatBits(1.0f / float(mH));
        compCbv[24] = W - 1u; compCbv[25] = H - 1u;
        compCbv[26] = mW - 1u; compCbv[27] = mH - 1u;
        compCbv[28] = FloatBits(float(mW - 1u));
        compCbv[29] = FloatBits(float(mH - 1u));
        compCbv[30] = FloatBits(1.0f);
        compCbv[31] = 0u;
        compCbv[36] = mW; compCbv[37] = mH;
        compCbv[38] = W; compCbv[39] = H;
        compCbv[40] = FloatBits(float(W - 1u));
        compCbv[41] = FloatBits(float(H - 1u));
        compCbv[42] = FloatBits(1.0f);
        compCbv[43] = FloatBits(sc.t);
        compCbv[44] = mW - 1u; compCbv[45] = mH - 1u;
        compCbv[46] = 0u; compCbv[47] = 0u;
        compCbv[52] = FloatBits(1.0f); compCbv[53] = FloatBits(1.0f);
        compCbv[60] = mapStride; compCbv[61] = mapRows;
        compCbv[62] = (W + 15u) / 16u; compCbv[63] = (H + 15u) / 16u;

        {
            uint8_t* p = nullptr;
            CheckHr(cbvBuf->Map(0, nullptr, reinterpret_cast<void**>(&p)), "MapSharpCbv");
            std::memcpy(p, mapCbv, sizeof(mapCbv));
            std::memcpy(p + 256, compCbv, sizeof(compCbv));
            cbvBuf->Unmap(0, nullptr);
        }

        const uint32_t clearGroupsTotal = uint32_t((colBytes + 1023ull) / 1024ull);
        const uint32_t clearGx = std::min<uint32_t>(clearGroupsTotal, 32768u);
        const uint32_t clearGy = (clearGroupsTotal + clearGx - 1u) / clearGx;
        uint32_t clearConsts[12]{ uint32_t(colBytes / 4u), clearGx };
        uint32_t splatConsts[12]{ mW, mH, mW, mH, FloatBits(1.0f / float(mW)), FloatBits(1.0f / float(mH)), FloatBits(0.5f), FloatBits(0.5f) };

        ctx.ResetList();
        ID3D12DescriptorHeap* heaps[] = { heap.Get() };
        ctx.list->SetDescriptorHeaps(1, heaps);

        // 1. Clear + Splat cols
        ctx.list->SetComputeRootSignature(cs.splatRs.Get());
        ctx.list->SetComputeRootDescriptorTable(0, gpuH(20));
        ctx.list->SetComputeRootDescriptorTable(1, gpuH(21));
        ctx.list->SetComputeRoot32BitConstants(2, 12, clearConsts, 0);
        ctx.list->SetComputeRootUnorderedAccessView(3, colsBuf->GetGPUVirtualAddress());
        ctx.list->SetPipelineState(cs.splatClear.Get());
        ctx.list->Dispatch(clearGx, clearGy, 1);

        D3D12_RESOURCE_BARRIER ub{};
        ub.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        ub.UAV.pResource = colsBuf.Get();
        ctx.list->ResourceBarrier(1, &ub);

        ctx.list->SetComputeRoot32BitConstants(2, 12, splatConsts, 0);
        ctx.list->SetPipelineState(cs.splatInverted.Get());
        ctx.list->Dispatch((mW + 15u) / 16u, (mH + 7u) / 8u, 1);
        ctx.list->ResourceBarrier(1, &ub);

        // 2. MotionMapColumns
        ctx.list->SetComputeRootSignature(cs.warp2Rs.Get());
        ctx.list->SetComputeRootDescriptorTable(0, gpuH(11));
        ctx.list->SetComputeRootConstantBufferView(6, cbvBuf->GetGPUVirtualAddress());
        ctx.list->SetComputeRootUnorderedAccessView(7, map0Buf->GetGPUVirtualAddress());
        ctx.list->SetComputeRootUnorderedAccessView(8, map1Buf->GetGPUVirtualAddress());
        ctx.list->SetComputeRootUnorderedAccessView(9, colsBuf->GetGPUVirtualAddress());
        for (UINT u = 10; u <= 20; ++u)
            ctx.list->SetComputeRootUnorderedAccessView(u, dummyBuf->GetGPUVirtualAddress());
        ctx.list->SetPipelineState(cs.motionMapCols.Get());
        ctx.list->Dispatch((mW + 2u + 7u) / 8u, (mH + 2u + 7u) / 8u, 1);

        D3D12_RESOURCE_BARRIER ubs[3]{};
        ubs[0].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV; ubs[0].UAV.pResource = map0Buf.Get();
        ubs[1].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV; ubs[1].UAV.pResource = map1Buf.Get();
        ubs[2].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV; ubs[2].UAV.pResource = colsBuf.Get();
        ctx.list->ResourceBarrier(3, ubs);

        // 3. D12ComposeQuads
        ctx.list->SetComputeRootSignature(w1d.composeRs.Get());
        ctx.list->SetComputeRootDescriptorTable(0, gpuH(0));
        ctx.list->SetComputeRootDescriptorTable(1, gpuH(5));
        ctx.list->SetComputeRootDescriptorTable(2, gpuH(8));
        for (UINT t = 3; t <= 7; ++t) ctx.list->SetComputeRootDescriptorTable(t, gpuH(10));
        ctx.list->SetComputeRootDescriptorTable(8, gpuH(11));
        ctx.list->SetComputeRootDescriptorTable(9, gpuH(12));
        ctx.list->SetComputeRootDescriptorTable(10, gpuH(13));
        ctx.list->SetComputeRootDescriptorTable(11, gpuH(14));
        ctx.list->SetComputeRootDescriptorTable(12, gpuH(15));
        ctx.list->SetComputeRootConstantBufferView(13, cbvBuf->GetGPUVirtualAddress() + 256);
        ctx.list->SetComputeRootUnorderedAccessView(14, map0Buf->GetGPUVirtualAddress());
        ctx.list->SetComputeRootUnorderedAccessView(15, map1Buf->GetGPUVirtualAddress());
        ctx.list->SetPipelineState(w1d.composeQuads.Get());
        ctx.list->Dispatch((W / 2u + 7u) / 8u, (H / 2u + 7u) / 8u, 1);

        // 4. D12SharpQuads
        ctx.list->SetComputeRootSignature(cs.compose2Rs.Get());
        ctx.list->SetComputeRootDescriptorTable(0, gpuH(0));
        ctx.list->SetComputeRootDescriptorTable(1, gpuH(5));
        ctx.list->SetComputeRootDescriptorTable(2, gpuH(9));
        for (UINT t = 3; t <= 7; ++t) ctx.list->SetComputeRootDescriptorTable(t, gpuH(10));
        ctx.list->SetComputeRootDescriptorTable(8, gpuH(11));
        ctx.list->SetComputeRootDescriptorTable(9, gpuH(12));
        ctx.list->SetComputeRootDescriptorTable(10, gpuH(13));
        ctx.list->SetComputeRootDescriptorTable(11, gpuH(14));
        ctx.list->SetComputeRootDescriptorTable(12, gpuH(15));
        ctx.list->SetComputeRootConstantBufferView(13, cbvBuf->GetGPUVirtualAddress() + 256);
        ctx.list->SetComputeRootUnorderedAccessView(14, map0Buf->GetGPUVirtualAddress());
        ctx.list->SetComputeRootUnorderedAccessView(15, map1Buf->GetGPUVirtualAddress());
        ctx.list->SetComputeRootUnorderedAccessView(16, colsBuf->GetGPUVirtualAddress());
        for (UINT u = 17; u <= 21; ++u)
            ctx.list->SetComputeRootUnorderedAccessView(u, dummyBuf->GetGPUVirtualAddress());
        ctx.list->SetPipelineState(cs.sharpQuads.Get());
        ctx.list->Dispatch((W / 2u + 7u) / 8u, (H / 2u + 7u) / 8u, 1);

        ctx.SubmitAndWait();

        const auto pxQ = AsWords(ctx.ReadbackTex2D(outQuads.Get(), W, H, 4, D3D12_RESOURCE_STATE_UNORDERED_ACCESS));
        const auto pxS = AsWords(ctx.ReadbackTex2D(outSharp.Get(), W, H, 4, D3D12_RESOURCE_STATE_UNORDERED_ACCESS));
        const uint64_t dbgErrs = DrainDebugErrors(ctx.infoQueue.Get());

        auto maeInterior = [&](const std::vector<uint32_t>& img) -> double {
            double sum = 0.0;
            uint64_t n = 0;
            for (uint32_t y = 16; y + 16 < H; ++y)
            {
                for (uint32_t x = 96; x + 96 < W; ++x)
                {
                    const uint32_t a = img[size_t(y) * W + x];
                    const uint32_t b = imgGT[size_t(y) * W + x];
                    for (uint32_t sh = 0; sh < 30; sh += 10)
                        sum += std::abs(int32_t((a >> sh) & 0x3FFu) - int32_t((b >> sh) & 0x3FFu));
                    n += 3;
                }
            }
            return sum / double(std::max<uint64_t>(1, n));
        };

        bool ok = (dbgErrs == 0);
        if (sc.expectBitExact)
        {
            const Diff d = Compare(pxQ, pxS, true);
            ok = ok && (d.different == 0);
            std::printf("sharp %-14s: bit-exact diff=%llu max=%u dbg=%llu | %s\n",
                sc.name, static_cast<unsigned long long>(d.different), d.maxDiff,
                static_cast<unsigned long long>(dbgErrs), ok ? "OK" : "FAIL");
        }
        else
        {
            const double maeQ = maeInterior(pxQ);
            const double maeS = maeInterior(pxS);
            ok = ok && (maeS <= maeQ + 1e-6);
            std::printf("sharp %-14s: maeQuads=%.3f maeSharp=%.3f dbg=%llu | %s\n",
                sc.name, maeQ, maeS, static_cast<unsigned long long>(dbgErrs), ok ? "OK" : "FAIL");
        }
        if (!ok) ++errors;
    }
    return errors == 0;
}

void PrintUsage()
{
    std::printf(
        "Usage: D3D12ComposeCompare.exe [--dir <dxil_dir>] [--warp-old <DeltaWarp4d0dee8a.dxil>] --ref <RefCompose.dxil>\n"
        "       D3D12ComposeCompare.exe [--dir <dxil_dir>] --orig-dir <dumped_dir>\n"
        "       [--gpu | --warp]\n"
        "RefCompose.dxil: dxc -T cs_6_4 -E main -O3 -DSTORED -I third_party\\delta_fg -Fo RefCompose.dxil third_party\\delta_fg\\DeltaCompose.hlsl\n");
}

} // namespace

int main(int argc, char** argv)
{
    fs::path dir = "third_party/delta_fg", colSharpDir, warpOld, refCompose, origDir;
    bool useWarp = true;
    for (int i = 1; i < argc; ++i)
    {
        const std::string arg = argv[i];
        if (arg == "--dir" && i + 1 < argc) dir = argv[++i];
        else if (arg == "--warp-old" && i + 1 < argc) warpOld = argv[++i];
        else if (arg == "--ref" && i + 1 < argc) refCompose = argv[++i];
        else if (arg == "--orig-dir" && i + 1 < argc) origDir = argv[++i];
        else if (arg == "--colsharp-dir" && i + 1 < argc) colSharpDir = argv[++i];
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
    std::printf("D3D12ComposeCompare: %zu scenes, %d failed, reference=%s, %s\n", std::size(kScenes), failures,
        ref.stock ? "XeFG's own shaders" : "DeltaWarp + stored-warp composition", ctx.adapterName.c_str());
    return failures == 0 ? 0 : 1;
}
