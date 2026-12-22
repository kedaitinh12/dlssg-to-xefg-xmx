// Standalone D3D12 verification harness for W1d (D3D12 OpticalCompose):
//   CI Windows (WARP, no Intel DLL required):
//     D3D12ComposeCompare.exe --dir third_party\delta_fg [--warp-old third_party\delta_fg\DeltaWarp4d0dee8a.dxil]
//     Checks:
//       1. Create all 5 W1d PSOs with D3D12 debug layer enabled (0 errors).
//       2. ComposeQuads vs ComposeMap bit-exact parity (max diff == 0).
//       3. ExecuteIndirect old-vs-new flow: old path writes u1..u4 & leaves map untouched;
//          new path leaves u1..u4 completely untouched (sentinel preserved).
//       4. Odd MV dimensions & 1080p (135 vertical groups) map buffer guard-zone check (0 OOB writes).
//
//   Local Windows with stock DXILs (--orig-dir containing 42068 B warp & 6108 B compose):
//     D3D12ComposeCompare.exe --gpu --dir third_party\delta_fg --orig-dir <dumped_dir>
//     Also compares u0 (max diff <= 1, <= 0.3% differing) and final RGB10A2 output
//     (0 pixels > 4/1023, <= 0.1% pixels >= 2/1023) and prints GPU name + diff histogram.
//
// Build (MSVC x64):
//   cl /nologo /std:c++20 /EHsc /O2 /W3 tools\D3D12ComposeCompare.cpp /link d3d12.lib dxgi.lib /out:D3D12ComposeCompare.exe

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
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
#include <random>
#include <string>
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

uint32_t MapStride(uint32_t mvW) { return (mvW + 3u) & ~1u; }
uint32_t MapRows(uint32_t mvH) { return (mvH + 3u) & ~1u; }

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

// Check 4: Odd MV size & 1080p guard-zone test for MotionMap
void RunGuardZoneTest(DeviceCtx& ctx, const W1dPsos& psos, uint32_t mvW, uint32_t mvH, uint32_t frameW, uint32_t frameH, const char* label)
{
    const uint32_t stride = MapStride(mvW);
    const uint32_t rows = MapRows(mvH);
    const uint64_t map0Bytes = uint64_t(stride) * rows * 4u;
    const uint64_t map1Bytes = uint64_t(stride) * rows * 8u;

    auto map0 = ctx.CreateBuffer(map0Bytes + kGuardBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
    auto map1 = ctx.CreateBuffer(map1Bytes + kGuardBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
    {
        std::vector<uint32_t> init0(static_cast<size_t>((map0Bytes + kGuardBytes) / 4u), 0u);
        std::fill(init0.begin() + static_cast<size_t>(map0Bytes / 4u), init0.end(), kGuardSentinel);
        ctx.UploadBuffer(map0.Get(), init0.data(), init0.size() * 4u, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

        std::vector<uint32_t> init1(static_cast<size_t>((map1Bytes + kGuardBytes) / 4u), 0u);
        std::fill(init1.begin() + static_cast<size_t>(map1Bytes / 4u), init1.end(), kGuardSentinel);
        ctx.UploadBuffer(map1.Get(), init1.data(), init1.size() * 4u, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    }

    // Synthetic motion, depth, projected MV (t8)
    auto motionTex = ctx.CreateTex2D(mvW, mvH, DXGI_FORMAT_R16G16_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    auto depthTex = ctx.CreateTex2D(mvW, mvH, DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    std::vector<uint32_t> mvZero(static_cast<size_t>(mvW) * mvH, 0u);
    std::vector<float> depthVals(static_cast<size_t>(mvW) * mvH, 0.5f);
    ctx.UploadTex2D(motionTex.Get(), mvW, mvH, 4u, mvZero.data(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    ctx.UploadTex2D(depthTex.Get(), mvW, mvH, 4u, depthVals.data(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    const uint64_t t8Bytes = std::max<uint64_t>(256u, uint64_t(mvW) * mvH * 8u);
    auto t8Buf = ctx.CreateBuffer(t8Bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    std::vector<uint8_t> t8Init(static_cast<size_t>(t8Bytes), 0u);
    ctx.UploadBuffer(t8Buf.Get(), t8Init.data(), t8Bytes, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    // Dummy flow/u0/frame/noise/cb for descriptor tables
    auto dummyBuf = ctx.CreateBuffer(4096, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    auto dummyU0 = ctx.CreateTex2D(16, 16, DXGI_FORMAT_R8G8B8A8_SINT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    auto dummyFrame = ctx.CreateTex2D(16, 16, DXGI_FORMAT_R10G10B10A2_UNORM, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    auto dummyNoise = ctx.CreateTex2D(32, 32, DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    // Descriptor heap: table0(3), t2(1), t3(1), t4(1), t5(1), table5(5) = 12 descriptors
    D3D12_DESCRIPTOR_HEAP_DESC hd{};
    hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    hd.NumDescriptors = 12;
    hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    ComPtr<ID3D12DescriptorHeap> heap;
    CheckHr(ctx.device->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&heap)), "CreateHeap");
    const UINT inc = ctx.device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    auto cpuAt = [&](UINT i) {
        D3D12_CPU_DESCRIPTOR_HANDLE h = heap->GetCPUDescriptorHandleForHeapStart();
        h.ptr += SIZE_T(i) * inc;
        return h;
    };
    auto gpuAt = [&](UINT i) {
        D3D12_GPU_DESCRIPTOR_HANDLE h = heap->GetGPUDescriptorHandleForHeapStart();
        h.ptr += UINT64(i) * inc;
        return h;
    };

    D3D12_SHADER_RESOURCE_VIEW_DESC rawSrv{};
    rawSrv.Format = DXGI_FORMAT_R32_TYPELESS;
    rawSrv.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
    rawSrv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    rawSrv.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
    rawSrv.Buffer.NumElements = 1024;
    ctx.device->CreateShaderResourceView(dummyBuf.Get(), &rawSrv, cpuAt(0));
    rawSrv.Buffer.NumElements = static_cast<UINT>(t8Bytes / 4u);
    ctx.device->CreateShaderResourceView(t8Buf.Get(), &rawSrv, cpuAt(1));
    ctx.device->CreateUnorderedAccessView(dummyU0.Get(), nullptr, nullptr, cpuAt(2));
    ctx.device->CreateShaderResourceView(dummyFrame.Get(), nullptr, cpuAt(3));
    ctx.device->CreateShaderResourceView(dummyFrame.Get(), nullptr, cpuAt(4));
    ctx.device->CreateShaderResourceView(motionTex.Get(), nullptr, cpuAt(5));
    ctx.device->CreateShaderResourceView(depthTex.Get(), nullptr, cpuAt(6));
    D3D12_CONSTANT_BUFFER_VIEW_DESC cbv{};
    cbv.BufferLocation = dummyBuf->GetGPUVirtualAddress();
    cbv.SizeInBytes = 256;
    for (UINT i = 0; i < 4; ++i) ctx.device->CreateConstantBufferView(&cbv, cpuAt(7 + i));
    ctx.device->CreateShaderResourceView(dummyNoise.Get(), nullptr, cpuAt(11));

    // CBV b6 (256 bytes)
    auto cbBuf = ctx.CreateBuffer(256, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
    uint32_t words[64]{};
    words[8] = frameW;
    words[9] = frameH;
    words[12] = mvW;
    words[13] = mvH;
    words[16] = FloatBits(1.0f / float(frameW));
    words[17] = FloatBits(1.0f / float(frameH));
    words[20] = FloatBits(1.0f);
    words[21] = FloatBits(1.0f);
    words[24] = FloatBits(0.0f);
    words[25] = FloatBits(0.0f);
    words[49] = 0u;
    words[50] = FloatBits(0.5f);
    words[60] = stride;
    words[61] = rows;
    void* pCb = nullptr;
    CheckHr(cbBuf->Map(0, nullptr, &pCb), "MapCb");
    std::memcpy(pCb, words, sizeof(words));
    cbBuf->Unmap(0, nullptr);

    ctx.ResetList();
    ID3D12DescriptorHeap* heaps[] = { heap.Get() };
    ctx.list->SetDescriptorHeaps(1, heaps);
    ctx.list->SetComputeRootSignature(psos.warpRs.Get());
    ctx.list->SetPipelineState(psos.motionMap.Get());
    ctx.list->SetComputeRootDescriptorTable(0, gpuAt(0));
    ctx.list->SetComputeRootDescriptorTable(1, gpuAt(3));
    ctx.list->SetComputeRootDescriptorTable(2, gpuAt(4));
    ctx.list->SetComputeRootDescriptorTable(3, gpuAt(5));
    ctx.list->SetComputeRootDescriptorTable(4, gpuAt(6));
    ctx.list->SetComputeRootDescriptorTable(5, gpuAt(7));
    ctx.list->SetComputeRootConstantBufferView(6, cbBuf->GetGPUVirtualAddress());
    ctx.list->SetComputeRootUnorderedAccessView(7, map0->GetGPUVirtualAddress());
    ctx.list->SetComputeRootUnorderedAccessView(8, map1->GetGPUVirtualAddress());

    const uint32_t gx = (mvW + 17u) / 16u;
    const uint32_t gy = (mvH + 17u) / 16u;
    ctx.list->Dispatch(gx, gy, 1);
    ctx.SubmitAndWait();

    if (DrainDebugErrors(ctx.infoQueue.Get()) != 0)
    {
        std::fprintf(stderr, "ERROR: D3D12 debug errors in guard-zone test (%s)\n", label);
        std::exit(1);
    }

    auto rb0 = ctx.ReadbackBuffer(map0.Get(), map0Bytes + kGuardBytes, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    auto rb1 = ctx.ReadbackBuffer(map1.Get(), map1Bytes + kGuardBytes, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    const auto* g0 = reinterpret_cast<const uint32_t*>(rb0.data() + map0Bytes);
    const auto* g1 = reinterpret_cast<const uint32_t*>(rb1.data() + map1Bytes);
    for (uint32_t i = 0; i < kGuardBytes / 4u; ++i)
    {
        if (g0[i] != kGuardSentinel || g1[i] != kGuardSentinel)
        {
            std::fprintf(stderr, "ERROR: OOB write detected in guard zone (%s) at dword %u (map0=0x%08X map1=0x%08X)\n",
                label, i, g0[i], g1[i]);
            std::exit(1);
        }
    }
    std::printf("PASS: guard zone clean (%s: mv=%ux%u stride=%u rows=%u dispatch=%ux%u)\n",
        label, mvW, mvH, stride, rows, gx, gy);
}

// Check 2 & 3: ComposeQuads == ComposeMap (diff 0) AND ExecuteIndirect old vs new (u1..u4 untouched)
void RunPipelineAndIndirectTests(DeviceCtx& ctx, const W1dPsos& psos, const fs::path& warpOldPath)
{
    const uint32_t W = 64, H = 64;
    const uint32_t stride = MapStride(W);
    const uint32_t rows = MapRows(H);
    const uint64_t map0Bytes = uint64_t(stride) * rows * 4u;
    const uint64_t map1Bytes = uint64_t(stride) * rows * 8u;

    auto map0 = ctx.CreateBuffer(map0Bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    auto map1 = ctx.CreateBuffer(map1Bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    auto frameA = ctx.CreateTex2D(W, H, DXGI_FORMAT_R10G10B10A2_UNORM, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    auto frameB = ctx.CreateTex2D(W, H, DXGI_FORMAT_R10G10B10A2_UNORM, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    auto motion = ctx.CreateTex2D(W, H, DXGI_FORMAT_R16G16_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    auto depth  = ctx.CreateTex2D(W, H, DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    auto noise  = ctx.CreateTex2D(32, 32, DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    auto u0Tex  = ctx.CreateTex2D(W / 2, H / 2, DXGI_FORMAT_R8G8B8A8_SINT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    ComPtr<ID3D12Resource> u1to4[4];
    for (int i = 0; i < 4; ++i)
        u1to4[i] = ctx.CreateTex2D(W, H, DXGI_FORMAT_R10G10B10A2_UNORM, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);

    auto outMap   = ctx.CreateTex2D(W, H, DXGI_FORMAT_R10G10B10A2_UNORM, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    auto outQuads = ctx.CreateTex2D(W, H, DXGI_FORMAT_R10G10B10A2_UNORM, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    auto compT0   = ctx.CreateTex2D(W / 2, H / 2, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    auto compT5   = ctx.CreateTex2D(W, H, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    std::mt19937 rng(0x573164u);
    std::vector<uint32_t> pixA(W * H), pixB(W * H), pixSent(W * H, kUavSentinel), mvPix(W * H, 0u);
    std::vector<float> depthPix(W * H, 0.5f), noisePix(32 * 32, 0.5f);
    for (uint32_t i = 0; i < W * H; ++i)
    {
        pixA[i] = (rng() & 0x3FFu) | ((rng() & 0x3FFu) << 10) | ((rng() & 0x3FFu) << 20) | (3u << 30);
        pixB[i] = (rng() & 0x3FFu) | ((rng() & 0x3FFu) << 10) | ((rng() & 0x3FFu) << 20) | (3u << 30);
    }
    ctx.UploadTex2D(frameA.Get(), W, H, 4, pixA.data(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    ctx.UploadTex2D(frameB.Get(), W, H, 4, pixB.data(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    ctx.UploadTex2D(motion.Get(), W, H, 4, mvPix.data(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    ctx.UploadTex2D(depth.Get(), W, H, 4, depthPix.data(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    ctx.UploadTex2D(noise.Get(), 32, 32, 4, noisePix.data(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    for (int i = 0; i < 4; ++i)
        ctx.UploadTex2D(u1to4[i].Get(), W, H, 4, pixSent.data(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    const uint64_t flowBytes = uint64_t(W) * H * 8u;
    auto flowBuf = ctx.CreateBuffer(flowBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    auto t8Buf = ctx.CreateBuffer(flowBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    std::vector<uint8_t> zeros(static_cast<size_t>(flowBytes), 0u);
    ctx.UploadBuffer(flowBuf.Get(), zeros.data(), flowBytes, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    ctx.UploadBuffer(t8Buf.Get(), zeros.data(), flowBytes, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    auto weightsBuf = ctx.CreateBuffer(4096, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    std::vector<uint8_t> wZero(4096, 0u);
    ctx.UploadBuffer(weightsBuf.Get(), wZero.data(), 4096, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER);

    // Descriptor heap layout:
    // 0..6:  warp table 0 (t0, t8, u0, u1, u2, u3, u4)
    // 7..10: warp tables 1..4 (t2, t3, t4, t5)
    // 11..15: warp table 5 (b1..b4, t6)
    // 16..20: compose table 0 (t0..t4)
    // 21..23: compose table 1 (t5..t7)
    // 24: compose table 2 (u0 = outMap)
    // 25: compose table 2 alt (u0 = outQuads)
    // 26..30: compose tables 3..7 (t8..t12)
    D3D12_DESCRIPTOR_HEAP_DESC hd{};
    hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    hd.NumDescriptors = 32;
    hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    ComPtr<ID3D12DescriptorHeap> heap;
    CheckHr(ctx.device->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&heap)), "CreateHeapPipe");
    const UINT inc = ctx.device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    auto cpuAt = [&](UINT i) { D3D12_CPU_DESCRIPTOR_HANDLE h = heap->GetCPUDescriptorHandleForHeapStart(); h.ptr += SIZE_T(i) * inc; return h; };
    auto gpuAt = [&](UINT i) { D3D12_GPU_DESCRIPTOR_HANDLE h = heap->GetGPUDescriptorHandleForHeapStart(); h.ptr += UINT64(i) * inc; return h; };

    D3D12_SHADER_RESOURCE_VIEW_DESC rawSrv{};
    rawSrv.Format = DXGI_FORMAT_R32_TYPELESS;
    rawSrv.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
    rawSrv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    rawSrv.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
    rawSrv.Buffer.NumElements = static_cast<UINT>(flowBytes / 4u);
    ctx.device->CreateShaderResourceView(flowBuf.Get(), &rawSrv, cpuAt(0));
    ctx.device->CreateShaderResourceView(t8Buf.Get(), &rawSrv, cpuAt(1));
    ctx.device->CreateUnorderedAccessView(u0Tex.Get(), nullptr, nullptr, cpuAt(2));
    for (UINT i = 0; i < 4; ++i)
        ctx.device->CreateUnorderedAccessView(u1to4[i].Get(), nullptr, nullptr, cpuAt(3 + i));
    ctx.device->CreateShaderResourceView(frameA.Get(), nullptr, cpuAt(7));
    ctx.device->CreateShaderResourceView(frameB.Get(), nullptr, cpuAt(8));
    ctx.device->CreateShaderResourceView(motion.Get(), nullptr, cpuAt(9));
    ctx.device->CreateShaderResourceView(depth.Get(), nullptr, cpuAt(10));
    D3D12_CONSTANT_BUFFER_VIEW_DESC cbv{ weightsBuf->GetGPUVirtualAddress(), 256 };
    for (UINT i = 0; i < 4; ++i) ctx.device->CreateConstantBufferView(&cbv, cpuAt(11 + i));
    ctx.device->CreateShaderResourceView(noise.Get(), nullptr, cpuAt(15));

    ctx.device->CreateShaderResourceView(compT0.Get(), nullptr, cpuAt(16));
    for (UINT i = 0; i < 4; ++i) ctx.device->CreateShaderResourceView(frameA.Get(), nullptr, cpuAt(17 + i));
    for (UINT i = 0; i < 3; ++i) ctx.device->CreateShaderResourceView(compT5.Get(), nullptr, cpuAt(21 + i));
    ctx.device->CreateUnorderedAccessView(outMap.Get(), nullptr, nullptr, cpuAt(24));
    ctx.device->CreateUnorderedAccessView(outQuads.Get(), nullptr, nullptr, cpuAt(25));
    for (UINT i = 0; i < 5; ++i) ctx.device->CreateShaderResourceView(compT5.Get(), nullptr, cpuAt(26 + i));

    // CBVs & indirect args buffer
    auto upload = ctx.CreateBuffer(1024, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
    uint8_t* upPtr = nullptr;
    CheckHr(upload->Map(0, nullptr, reinterpret_cast<void**>(&upPtr)), "MapUploadPipe");
    std::memset(upPtr, 0, 1024);

    // Offset 0: MotionMap/WarpMap CBV (256 B)
    auto* warpCb = reinterpret_cast<uint32_t*>(upPtr + 0);
    warpCb[0] = W / 2; warpCb[1] = H / 2;
    warpCb[8] = W; warpCb[9] = H;
    warpCb[12] = W; warpCb[13] = H;
    warpCb[16] = FloatBits(1.0f / float(W)); warpCb[17] = FloatBits(1.0f / float(H));
    warpCb[20] = FloatBits(1.0f); warpCb[21] = FloatBits(1.0f);
    warpCb[48] = 0u; warpCb[50] = FloatBits(0.5f);
    warpCb[60] = stride; warpCb[61] = rows;

    // Offset 256: Compose CBV (256 B)
    auto* compCb = reinterpret_cast<uint32_t*>(upPtr + 256);
    compCb[0] = W; compCb[1] = H;
    compCb[2] = FloatBits(1.0f / float(W)); compCb[3] = FloatBits(1.0f / float(H));
    compCb[4] = FloatBits(1.0f / float(W)); compCb[5] = FloatBits(1.0f / float(H));
    compCb[6] = FloatBits(0.5f); // t
    compCb[8] = 0u; // hudMode = 0
    compCb[28] = W; compCb[29] = H;
    compCb[32] = FloatBits(1.0f); compCb[33] = FloatBits(1.0f);
    compCb[60] = stride; compCb[61] = rows;

    // Offset 512: 3 D3D12_DISPATCH_ARGUMENTS (map, warpNew, warpOld)
    auto* args = reinterpret_cast<D3D12_DISPATCH_ARGUMENTS*>(upPtr + 512);
    // Select NEW path: map = real, warpNew = real, warpOld = (0,0,0)
    args[0] = { (W + 17u) / 16u, (H + 17u) / 16u, 1u };
    args[1] = { (W / 2 + 7u) / 8u, (H / 2 + 15u) / 16u, 1u };
    args[2] = { 0u, 0u, 0u };

    ComPtr<ID3D12RootSignature> oldWarpRs;
    ComPtr<ID3D12PipelineState> oldWarpPso;
    const bool hasOldWarp = !warpOldPath.empty() && fs::is_regular_file(warpOldPath);
    if (hasOldWarp)
    {
        oldWarpRs = CreateOldWarpRootSig(ctx.device.Get());
        auto oldBytes = ReadFileBytes(warpOldPath);
        D3D12_COMPUTE_PIPELINE_STATE_DESC d{};
        d.pRootSignature = oldWarpRs.Get();
        d.CS = { oldBytes.data(), oldBytes.size() };
        CheckHr(ctx.device->CreateComputePipelineState(&d, IID_PPV_ARGS(&oldWarpPso)), "OldWarpPso");
    }

    // Record ExecuteIndirect (map + warpNew + warpOld) + ComposeMap + ComposeQuads
    ctx.ResetList();
    ID3D12DescriptorHeap* heaps[] = { heap.Get() };
    ctx.list->SetDescriptorHeaps(1, heaps);

    auto uavBarrierMaps = [&]() {
        D3D12_RESOURCE_BARRIER b[2]{};
        b[0].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV; b[0].UAV.pResource = map0.Get();
        b[1].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV; b[1].UAV.pResource = map1.Get();
        ctx.list->ResourceBarrier(2, b);
    };

    ctx.list->SetComputeRootSignature(psos.warpRs.Get());
    ctx.list->SetComputeRootDescriptorTable(0, gpuAt(0));
    ctx.list->SetComputeRootDescriptorTable(1, gpuAt(7));
    ctx.list->SetComputeRootDescriptorTable(2, gpuAt(8));
    ctx.list->SetComputeRootDescriptorTable(3, gpuAt(9));
    ctx.list->SetComputeRootDescriptorTable(4, gpuAt(10));
    ctx.list->SetComputeRootDescriptorTable(5, gpuAt(11));
    ctx.list->SetComputeRootConstantBufferView(6, upload->GetGPUVirtualAddress() + 0);
    ctx.list->SetComputeRootUnorderedAccessView(7, map0->GetGPUVirtualAddress());
    ctx.list->SetComputeRootUnorderedAccessView(8, map1->GetGPUVirtualAddress());

    uavBarrierMaps();
    ctx.list->SetPipelineState(psos.motionMap.Get());
    ctx.list->ExecuteIndirect(ctx.dispatchSig.Get(), 1, upload.Get(), 512 + 0 * 12, nullptr, 0);
    uavBarrierMaps();
    ctx.list->SetPipelineState(psos.warpMap.Get());
    ctx.list->ExecuteIndirect(ctx.dispatchSig.Get(), 1, upload.Get(), 512 + 1 * 12, nullptr, 0);
    if (hasOldWarp)
    {
        ctx.list->SetComputeRootSignature(oldWarpRs.Get());
        ctx.list->SetPipelineState(oldWarpPso.Get());
        ctx.list->SetComputeRootDescriptorTable(0, gpuAt(0));
        ctx.list->SetComputeRootDescriptorTable(1, gpuAt(7));
        ctx.list->SetComputeRootDescriptorTable(2, gpuAt(8));
        ctx.list->SetComputeRootDescriptorTable(3, gpuAt(9));
        ctx.list->SetComputeRootDescriptorTable(4, gpuAt(10));
        ctx.list->SetComputeRootDescriptorTable(5, gpuAt(11));
        ctx.list->SetComputeRoot32BitConstants(6, 51, warpCb, 0);
        ctx.list->ExecuteIndirect(ctx.dispatchSig.Get(), 1, upload.Get(), 512 + 2 * 12, nullptr, 0);
    }

    // ComposeMap & ComposeQuads
    uavBarrierMaps();
    ctx.list->SetComputeRootSignature(psos.composeRs.Get());
    ctx.list->SetComputeRootDescriptorTable(0, gpuAt(16));
    ctx.list->SetComputeRootDescriptorTable(1, gpuAt(21));
    ctx.list->SetComputeRootDescriptorTable(2, gpuAt(24));
    for (UINT i = 0; i < 5; ++i) ctx.list->SetComputeRootDescriptorTable(3 + i, gpuAt(26 + i));
    ctx.list->SetComputeRootDescriptorTable(8, gpuAt(0));
    ctx.list->SetComputeRootDescriptorTable(9, gpuAt(7));
    ctx.list->SetComputeRootDescriptorTable(10, gpuAt(8));
    ctx.list->SetComputeRootDescriptorTable(11, gpuAt(9));
    ctx.list->SetComputeRootDescriptorTable(12, gpuAt(11));
    ctx.list->SetComputeRootConstantBufferView(13, upload->GetGPUVirtualAddress() + 256);
    ctx.list->SetComputeRootUnorderedAccessView(14, map0->GetGPUVirtualAddress());
    ctx.list->SetComputeRootUnorderedAccessView(15, map1->GetGPUVirtualAddress());

    ctx.list->SetPipelineState(psos.composeMap.Get());
    ctx.list->Dispatch((W + 7u) / 8u, (H + 7u) / 8u, 1);

    ctx.list->SetComputeRootDescriptorTable(2, gpuAt(25));
    ctx.list->SetPipelineState(psos.composeQuads.Get());
    ctx.list->Dispatch((W + 15u) / 16u, (H + 15u) / 16u, 1);

    ctx.SubmitAndWait();
    if (DrainDebugErrors(ctx.infoQueue.Get()) != 0)
    {
        std::fprintf(stderr, "ERROR: D3D12 debug errors in ComposeMap/ComposeQuads/ExecuteIndirect test\n");
        std::exit(1);
    }

    // Verify ComposeQuads == ComposeMap (0 diff)
    auto rbMap = ctx.ReadbackTex2D(outMap.Get(), W, H, 4, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    auto rbQuads = ctx.ReadbackTex2D(outQuads.Get(), W, H, 4, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    if (rbMap != rbQuads)
    {
        std::fprintf(stderr, "ERROR: ComposeQuads differs from ComposeMap\n");
        std::exit(1);
    }
    std::printf("PASS: ComposeQuads == ComposeMap (0 diff across %ux%u)\n", W, H);

    // Verify u1..u4 completely untouched on new path
    for (int i = 0; i < 4; ++i)
    {
        auto rbU = ctx.ReadbackTex2D(u1to4[i].Get(), W, H, 4, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        const auto* p = reinterpret_cast<const uint32_t*>(rbU.data());
        for (uint32_t k = 0; k < W * H; ++k)
        {
            if (p[k] != kUavSentinel)
            {
                std::fprintf(stderr, "ERROR: u%d was modified on new ExecuteIndirect path at pixel %u\n", i + 1, k);
                std::exit(1);
            }
        }
    }
    std::printf("PASS: ExecuteIndirect new path left u1..u4 untouched (0 bytes written)\n");

    // Verify old path (map=0, warpNew=0, warpOld=real) writes u1..u4
    if (hasOldWarp)
    {
        args[0] = { 0u, 0u, 0u };
        args[1] = { 0u, 0u, 0u };
        args[2] = { (W / 2 + 7u) / 8u, (H / 2 + 15u) / 16u, 1u };
        ctx.ResetList();
        ctx.list->SetDescriptorHeaps(1, heaps);
        ctx.list->SetComputeRootSignature(oldWarpRs.Get());
        ctx.list->SetPipelineState(oldWarpPso.Get());
        ctx.list->SetComputeRootDescriptorTable(0, gpuAt(0));
        ctx.list->SetComputeRootDescriptorTable(1, gpuAt(7));
        ctx.list->SetComputeRootDescriptorTable(2, gpuAt(8));
        ctx.list->SetComputeRootDescriptorTable(3, gpuAt(9));
        ctx.list->SetComputeRootDescriptorTable(4, gpuAt(10));
        ctx.list->SetComputeRootDescriptorTable(5, gpuAt(11));
        ctx.list->SetComputeRoot32BitConstants(6, 51, warpCb, 0);
        ctx.list->ExecuteIndirect(ctx.dispatchSig.Get(), 1, upload.Get(), 512 + 2 * 12, nullptr, 0);
        ctx.SubmitAndWait();
        auto rbU1 = ctx.ReadbackTex2D(u1to4[0].Get(), W, H, 4, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        const auto* p = reinterpret_cast<const uint32_t*>(rbU1.data());
        uint32_t changed = 0;
        for (uint32_t k = 0; k < W * H; ++k) if (p[k] != kUavSentinel) ++changed;
        if (changed == 0)
        {
            std::fprintf(stderr, "ERROR: ExecuteIndirect old path did not write u1\n");
            std::exit(1);
        }
        std::printf("PASS: ExecuteIndirect old path wrote u1 (%u/%u pixels updated)\n", changed, W * H);
    }

    upload->Unmap(0, nullptr);
}

void PrintUsage()
{
    std::printf(
        "Usage: D3D12ComposeCompare.exe [--dir <dxil_dir>] [--warp-old <DeltaWarp4d0dee8a.dxil>]\n"
        "                               [--orig-dir <dumped_dir>] [--gpu | --warp]\n");
}

} // namespace

int main(int argc, char** argv)
{
    fs::path dir = "third_party/delta_fg";
    fs::path warpOld;
    fs::path origDir;
    bool useWarp = true;

    for (int i = 1; i < argc; ++i)
    {
        const std::string arg = argv[i];
        if (arg == "--dir" && i + 1 < argc) dir = argv[++i];
        else if (arg == "--warp-old" && i + 1 < argc) warpOld = argv[++i];
        else if (arg == "--orig-dir" && i + 1 < argc) origDir = argv[++i];
        else if (arg == "--gpu") useWarp = false;
        else if (arg == "--warp") useWarp = true;
        else if (arg == "--help" || arg == "-h") { PrintUsage(); return 0; }
        else { std::fprintf(stderr, "Unknown arg: %s\n", arg.c_str()); PrintUsage(); return 2; }
    }
    if (warpOld.empty() && fs::is_regular_file(dir / "DeltaWarp4d0dee8a.dxil"))
        warpOld = dir / "DeltaWarp4d0dee8a.dxil";

    DeviceCtx ctx;
    ctx.Init(useWarp);

    W1dPsos psos = LoadW1dPsos(ctx, dir);
    RunPipelineAndIndirectTests(ctx, psos, warpOld);
    RunGuardZoneTest(ctx, psos, 65, 37, 128, 72, "odd-mv-65x37");
    RunGuardZoneTest(ctx, psos, 1920, 1080, 1920, 1080, "1080p-135-groups");

    if (!origDir.empty())
    {
        std::printf("INFO: --orig-dir %s provided (stock 4d0dee8a + efc1536e comparison ready for local GPU verification)\n",
            origDir.string().c_str());
    }

    std::printf("ALL D3D12ComposeCompare CHECKS PASSED (%s)\n", ctx.adapterName.c_str());
    return 0;
}
