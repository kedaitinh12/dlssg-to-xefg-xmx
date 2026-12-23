// Standalone D3D12 WARP verification harness for W1b (DeltaWarp4d0dee8a.dxil):
//   Mode 1 (CI Windows, no Intel DLL required):
//     D3D12WarpCompare.exe --pso-only third_party/delta_fg/DeltaWarp4d0dee8a.dxil
//     Creates a WARP device with the D3D12 debug layer enabled and verifies
//     CreateComputePipelineState succeeds with zero debug errors both WITH
//     an explicit matching 7-param root signature and WITHOUT (pRootSignature=nullptr).
//
//   Mode 2 (local Windows with stock 4d0dee8a DXIL dumped from libxess_fg.dll):
//     D3D12WarpCompare.exe <stock_4d0dee8a.dxil> <override.dxil> [--max-diff 1]
//     Runs Mode 1 checks AND dispatches both shaders on WARP with identical inputs
//     across representative scenes, comparing all 5 UAVs per channel.
//
// Build (MSVC x64):
//   cl /nologo /std:c++20 /EHsc /O2 /W3 tools\D3D12WarpCompare.cpp /link d3d12.lib dxgi.lib /out:D3D12WarpCompare.exe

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
#include <fstream>
#include <random>
#include <string>
#include <vector>

using Microsoft::WRL::ComPtr;

namespace
{

void CheckHr(HRESULT hr, const char* what)
{
    if (FAILED(hr))
    {
        std::fprintf(stderr, "ERROR: %s failed (HRESULT 0x%08X)\n", what, static_cast<unsigned>(hr));
        std::exit(2);
    }
}

std::vector<uint8_t> ReadFileBytes(const std::string& path)
{
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in)
    {
        std::fprintf(stderr, "ERROR: cannot open %s\n", path.c_str());
        std::exit(2);
    }
    const auto sz = in.tellg();
    if (sz <= 0)
    {
        std::fprintf(stderr, "ERROR: empty file %s\n", path.c_str());
        std::exit(2);
    }
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    in.seekg(0, std::ios::beg);
    if (!in.read(reinterpret_cast<char*>(buf.data()), sz))
    {
        std::fprintf(stderr, "ERROR: read failed on %s\n", path.c_str());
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

ComPtr<ID3D12RootSignature> CreateMatchingRootSignature(ID3D12Device* device)
{
    D3D12_DESCRIPTOR_RANGE1 r0[7]{};
    r0[0] = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0, 0, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    r0[1] = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 8, 0, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    r0[2] = { D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 0, 0, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    r0[3] = { D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 1, 0, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    r0[4] = { D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 2, 0, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    r0[5] = { D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 3, 0, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    r0[6] = { D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 4, 0, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };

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

    D3D12_ROOT_PARAMETER1 params[7]{};
    params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    params[0].DescriptorTable = { 7, r0 };
    params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    params[1].DescriptorTable = { 1, &r1 };
    params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    params[2].DescriptorTable = { 1, &r2 };
    params[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    params[3].DescriptorTable = { 1, &r3 };
    params[4].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    params[4].DescriptorTable = { 1, &r4 };
    params[5].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    params[5].DescriptorTable = { 5, r5 };
    params[6].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    params[6].Constants = { 6, 0, 51 };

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

    D3D12_VERSIONED_ROOT_SIGNATURE_DESC rsDesc{};
    rsDesc.Version = D3D_ROOT_SIGNATURE_VERSION_1_1;
    rsDesc.Desc_1_1.NumParameters = 7;
    rsDesc.Desc_1_1.pParameters = params;
    rsDesc.Desc_1_1.NumStaticSamplers = 1;
    rsDesc.Desc_1_1.pStaticSamplers = &smp;
    rsDesc.Desc_1_1.Flags = D3D12_ROOT_SIGNATURE_FLAG_NONE;

    ComPtr<ID3DBlob> sigBlob, errBlob;
    HRESULT hr = D3D12SerializeVersionedRootSignature(&rsDesc, &sigBlob, &errBlob);
    if (FAILED(hr))
    {
        if (errBlob)
            std::fprintf(stderr, "RootSig error: %.*s\n", int(errBlob->GetBufferSize()), static_cast<const char*>(errBlob->GetBufferPointer()));
        CheckHr(hr, "D3D12SerializeVersionedRootSignature");
    }
    ComPtr<ID3D12RootSignature> rs;
    CheckHr(device->CreateRootSignature(0, sigBlob->GetBufferPointer(), sigBlob->GetBufferSize(), IID_PPV_ARGS(&rs)), "CreateRootSignature");
    return rs;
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

struct WarpCtx
{
    ComPtr<ID3D12Device> device;
    ComPtr<ID3D12InfoQueue> infoQueue;
    ComPtr<ID3D12CommandQueue> queue;
    ComPtr<ID3D12CommandAllocator> alloc;
    ComPtr<ID3D12GraphicsCommandList> list;
    ComPtr<ID3D12Fence> fence;
    HANDLE fenceEvent = nullptr;
    uint64_t fenceVal = 0;

    void Init()
    {
        ComPtr<ID3D12Debug> debug;
        if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&debug))) && debug)
        {
            debug->EnableDebugLayer();
            std::printf("D3D12 debug layer: enabled\n");
        }
        else
        {
            std::printf("D3D12 debug layer: unavailable on this system\n");
        }

        ComPtr<IDXGIFactory4> factory;
        CheckHr(CreateDXGIFactory1(IID_PPV_ARGS(&factory)), "CreateDXGIFactory1");
        ComPtr<IDXGIAdapter> warp;
        CheckHr(factory->EnumWarpAdapter(IID_PPV_ARGS(&warp)), "EnumWarpAdapter");
        CheckHr(D3D12CreateDevice(warp.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device)), "D3D12CreateDevice(WARP)");
        (void)device.As(&infoQueue);

        D3D12_FEATURE_DATA_SHADER_MODEL sm{ D3D_SHADER_MODEL_6_4 };
        CheckHr(device->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof(sm)), "CheckFeatureSupport(SM 6.4)");
        if (sm.HighestShaderModel < D3D_SHADER_MODEL_6_4)
        {
            std::fprintf(stderr, "ERROR: WARP shader model 0x%x < 6.4\n", unsigned(sm.HighestShaderModel));
            std::exit(2);
        }

        D3D12_COMMAND_QUEUE_DESC qd{};
        qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
        CheckHr(device->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue)), "CreateCommandQueue");
        CheckHr(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&alloc)), "CreateCommandAllocator");
        CheckHr(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc.Get(), nullptr, IID_PPV_ARGS(&list)), "CreateCommandList");
        CheckHr(list->Close(), "Close(initial)");
        CheckHr(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)), "CreateFence");
        fenceEvent = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    }

    ~WarpCtx()
    {
        if (fenceEvent) CloseHandle(fenceEvent);
    }

    void WaitIdle()
    {
        const uint64_t v = ++fenceVal;
        CheckHr(queue->Signal(fence.Get(), v), "Queue::Signal");
        if (fence->GetCompletedValue() < v)
        {
            CheckHr(fence->SetEventOnCompletion(v, fenceEvent), "Fence::SetEventOnCompletion");
            WaitForSingleObject(fenceEvent, INFINITE);
        }
    }

    ComPtr<ID3D12Resource> CreateBuffer(uint64_t bytes, D3D12_HEAP_TYPE heap, D3D12_RESOURCE_STATES state, D3D12_RESOURCE_FLAGS flags = D3D12_RESOURCE_FLAG_NONE)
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
        CheckHr(device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, state, nullptr, IID_PPV_ARGS(&res)), "CreateBuffer");
        return res;
    }

    ComPtr<ID3D12Resource> CreateTex2D(uint32_t w, uint32_t h, uint16_t arraySz, DXGI_FORMAT fmt, D3D12_RESOURCE_STATES state, D3D12_RESOURCE_FLAGS flags = D3D12_RESOURCE_FLAG_NONE)
    {
        D3D12_HEAP_PROPERTIES hp{};
        hp.Type = D3D12_HEAP_TYPE_DEFAULT;
        D3D12_RESOURCE_DESC rd{};
        rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        rd.Width = w;
        rd.Height = h;
        rd.DepthOrArraySize = arraySz;
        rd.MipLevels = 1;
        rd.Format = fmt;
        rd.SampleDesc.Count = 1;
        rd.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
        rd.Flags = flags;
        ComPtr<ID3D12Resource> res;
        CheckHr(device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, state, nullptr, IID_PPV_ARGS(&res)), "CreateTex2D");
        return res;
    }
};

void VerifyPsoCreation(WarpCtx& ctx, const std::vector<uint8_t>& dxil, ID3D12RootSignature* explicitRs, const char* label)
{
    D3D12_COMPUTE_PIPELINE_STATE_DESC d1{};
    d1.pRootSignature = nullptr;
    d1.CS = { dxil.data(), dxil.size() };
    ComPtr<ID3D12PipelineState> psoNullRs;
    CheckHr(ctx.device->CreateComputePipelineState(&d1, IID_PPV_ARGS(&psoNullRs)), "CreateComputePipelineState(pRootSignature=nullptr)");
    if (DrainDebugErrors(ctx.infoQueue.Get()) != 0)
    {
        std::fprintf(stderr, "ERROR: debug layer errors on %s (pRootSignature=nullptr)\n", label);
        std::exit(2);
    }

    D3D12_COMPUTE_PIPELINE_STATE_DESC d2{};
    d2.pRootSignature = explicitRs;
    d2.CS = { dxil.data(), dxil.size() };
    ComPtr<ID3D12PipelineState> psoExplicitRs;
    CheckHr(ctx.device->CreateComputePipelineState(&d2, IID_PPV_ARGS(&psoExplicitRs)), "CreateComputePipelineState(explicit pRootSignature)");
    if (DrainDebugErrors(ctx.infoQueue.Get()) != 0)
    {
        std::fprintf(stderr, "ERROR: debug layer errors on %s (explicit pRootSignature)\n", label);
        std::exit(2);
    }
    std::printf("OK: WARP PSO verified for %s (with and without pRootSignature, 0 debug errors)\n", label);
}

struct SceneSpec
{
    const char* name;
    uint32_t seed;
    uint32_t W = 320, H = 180;
    uint32_t mW = 128, mH = 72;
    uint32_t hdr = 0;
    float t = 0.5f;
    float holes = 0.03f;
};

uint32_t AlignUp(uint32_t v, uint32_t a) { return (v + a - 1u) & ~(a - 1u); }

uint32_t PackRgb10A2(float r, float g, float b)
{
    auto q = [](float x) -> uint32_t {
        x = std::clamp(x, 0.0f, 1.0f);
        return static_cast<uint32_t>(std::lround(x * 1023.0f));
    };
    return q(r) | (q(g) << 10u) | (q(b) << 20u) | (3u << 30u);
}

int CompareRgb10A2(const uint8_t* a, const uint8_t* b, uint32_t w, uint32_t h, uint32_t pitch)
{
    int worst = 0;
    for (uint32_t y = 0; y < h; ++y)
    {
        const auto* pa = reinterpret_cast<const uint32_t*>(a + size_t(y) * pitch);
        const auto* pb = reinterpret_cast<const uint32_t*>(b + size_t(y) * pitch);
        for (uint32_t x = 0; x < w; ++x)
        {
            const uint32_t va = pa[x], vb = pb[x];
            for (int c = 0; c < 3; ++c)
            {
                const int ca = int((va >> (c * 10)) & 0x3FFu);
                const int cb = int((vb >> (c * 10)) & 0x3FFu);
                worst = std::max(worst, std::abs(ca - cb));
            }
        }
    }
    return worst;
}

int CompareNetIn(const uint8_t* a, const uint8_t* b, uint32_t w, uint32_t h, uint32_t pitch)
{
    int worst = 0;
    for (uint32_t y = 0; y < h; ++y)
    {
        const uint8_t* pa = a + size_t(y) * pitch;
        const uint8_t* pb = b + size_t(y) * pitch;
        for (uint32_t x = 0; x < w * 16u; ++x)
            worst = std::max(worst, std::abs(int(pa[x]) - int(pb[x])));
    }
    return worst;
}

int RunFullCompare(WarpCtx& ctx, ID3D12RootSignature* rs,
    const std::vector<uint8_t>& stockDxil, const std::vector<uint8_t>& overrideDxil, int maxDiff)
{
    D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
    pd.pRootSignature = rs;
    pd.CS = { stockDxil.data(), stockDxil.size() };
    ComPtr<ID3D12PipelineState> psoStock, psoOverride;
    CheckHr(ctx.device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&psoStock)), "CreatePSO(stock)");
    pd.CS = { overrideDxil.data(), overrideDxil.size() };
    CheckHr(ctx.device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&psoOverride)), "CreatePSO(override)");

    const SceneSpec scenes[] = {
        { "sdr_t50",   101, 320, 180, 128, 72, 0, 0.50f, 0.03f },
        { "sdr_t25",   102, 320, 180, 128, 72, 0, 0.25f, 0.03f },
        { "sdr_t67",   103, 320, 180, 128, 72, 0, 0.67f, 0.05f },
        { "hdr_t25",   104, 320, 180, 128, 72, 1, 0.25f, 0.03f },
        { "odd_dims",  105, 321, 179, 129, 71, 0, 0.25f, 0.03f },
        { "zero_mv",   106, 320, 180, 128, 72, 0, 0.50f, 0.00f },
        { "ratio_15",  107, 960, 540, 640, 360, 0, 0.50f, 0.03f }, // pixels right between two motion vectors
    };

    const uint32_t inc = ctx.device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    D3D12_DESCRIPTOR_HEAP_DESC hd{};
    hd.NumDescriptors = 16;
    hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    ComPtr<ID3D12DescriptorHeap> heap;
    CheckHr(ctx.device->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&heap)), "CreateDescriptorHeap");

    int failures = 0;
    int worstOverall = 0;

    for (const auto& sc : scenes)
    {
        std::mt19937 rng(sc.seed);
        std::uniform_real_distribution<float> u01(0.0f, 1.0f);
        const uint32_t netW = (sc.W + 1u) / 2u, netH = (sc.H + 1u) / 2u;
        const uint32_t flowW = sc.mW, flowH = sc.mH;
        const uint32_t fpitch = flowW;

        // Buffers: t0 (optical flow), t8 (projected MV), b2 (weights 1280B), b3 (scale 64B), b4 (bias 64B)
        const uint32_t fdWords = flowW * flowH * 2u + 8u;
        const uint32_t sdWords = sc.mW * sc.mH * 2u;
        std::vector<uint32_t> fdData(fdWords), sdData(sdWords);
        for (uint32_t i = 0; i < fdWords; ++i)
            fdData[i] = uint32_t(FloatToHalf((u01(rng) - 0.5f) * 6.0f)) | (uint32_t(FloatToHalf((u01(rng) - 0.5f) * 6.0f)) << 16u);
        for (uint32_t i = 0; i < sc.mW * sc.mH; ++i)
        {
            if (u01(rng) < sc.holes) { sdData[i] = 0u; sdData[sc.mW * sc.mH + i] = 0u; }
            else
            {
                const uint32_t z = 0x80000000u | ((rng() & 0x7FFFu) << 16u);
                sdData[i] = z | FloatToHalf((u01(rng) - 0.5f) * 8.0f);
                sdData[sc.mW * sc.mH + i] = FloatToHalf((u01(rng) - 0.5f) * 8.0f);
            }
        }

        auto fdBuf = ctx.CreateBuffer(fdData.size() * 4u, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        auto sdBuf = ctx.CreateBuffer(sdData.size() * 4u, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        auto b1Buf = ctx.CreateBuffer(256, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        auto b2Buf = ctx.CreateBuffer(1280, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        auto b3Buf = ctx.CreateBuffer(256, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        auto b4Buf = ctx.CreateBuffer(256, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);

        void* ptr = nullptr;
        fdBuf->Map(0, nullptr, &ptr); std::memcpy(ptr, fdData.data(), fdData.size() * 4u); fdBuf->Unmap(0, nullptr);
        sdBuf->Map(0, nullptr, &ptr); std::memcpy(ptr, sdData.data(), sdData.size() * 4u); sdBuf->Unmap(0, nullptr);
        b2Buf->Map(0, nullptr, &ptr);
        for (uint32_t i = 0; i < 320; ++i) static_cast<uint32_t*>(ptr)[i] = rng();
        b2Buf->Unmap(0, nullptr);
        b3Buf->Map(0, nullptr, &ptr);
        for (uint32_t i = 0; i < 16; ++i) static_cast<float*>(ptr)[i] = 0.002f + 0.001f * u01(rng);
        b3Buf->Unmap(0, nullptr);
        b4Buf->Map(0, nullptr, &ptr);
        for (uint32_t i = 0; i < 16; ++i) static_cast<float*>(ptr)[i] = 64.0f + (u01(rng) - 0.5f) * 10.0f;
        b4Buf->Unmap(0, nullptr);

        // Input textures: frameA, frameB (RGB10A2), motion (RG16F), depth (R32F), noise (R32F 32x32)
        auto frameA = ctx.CreateTex2D(sc.W, sc.H, 1, DXGI_FORMAT_R10G10B10A2_UNORM, D3D12_RESOURCE_STATE_COPY_DEST);
        auto frameB = ctx.CreateTex2D(sc.W, sc.H, 1, DXGI_FORMAT_R10G10B10A2_UNORM, D3D12_RESOURCE_STATE_COPY_DEST);
        auto motion = ctx.CreateTex2D(sc.mW, sc.mH, 1, DXGI_FORMAT_R16G16_FLOAT, D3D12_RESOURCE_STATE_COPY_DEST);
        auto depth  = ctx.CreateTex2D(sc.mW, sc.mH, 1, DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_STATE_COPY_DEST);
        auto noise  = ctx.CreateTex2D(32, 32, 1, DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_STATE_COPY_DEST);

        auto u0 = ctx.CreateTex2D(netW, netH, 1, DXGI_FORMAT_R32G32B32A32_UINT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        auto u1 = ctx.CreateTex2D(sc.W, sc.H, 1, DXGI_FORMAT_R10G10B10A2_UNORM, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        auto u2 = ctx.CreateTex2D(sc.W, sc.H, 1, DXGI_FORMAT_R10G10B10A2_UNORM, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        auto u3 = ctx.CreateTex2D(sc.W, sc.H, 1, DXGI_FORMAT_R10G10B10A2_UNORM, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        auto u4 = ctx.CreateTex2D(sc.W, sc.H, 1, DXGI_FORMAT_R10G10B10A2_UNORM, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);

        const uint32_t framePitch = AlignUp(sc.W * 4u, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
        const uint32_t mvPitch    = AlignUp(sc.mW * 4u, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
        const uint32_t noisePitch = AlignUp(32u * 4u, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
        const uint32_t netPitch   = AlignUp(netW * 16u, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);

        auto upA = ctx.CreateBuffer(size_t(framePitch) * sc.H, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        auto upB = ctx.CreateBuffer(size_t(framePitch) * sc.H, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        auto upM = ctx.CreateBuffer(size_t(mvPitch) * sc.mH, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        auto upD = ctx.CreateBuffer(size_t(mvPitch) * sc.mH, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        auto upN = ctx.CreateBuffer(size_t(noisePitch) * 32u, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);

        upA->Map(0, nullptr, &ptr);
        for (uint32_t y = 0; y < sc.H; ++y)
            for (uint32_t x = 0; x < sc.W; ++x)
                reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(ptr) + size_t(y) * framePitch)[x] = PackRgb10A2(u01(rng), u01(rng), u01(rng));
        upA->Unmap(0, nullptr);

        upB->Map(0, nullptr, &ptr);
        for (uint32_t y = 0; y < sc.H; ++y)
            for (uint32_t x = 0; x < sc.W; ++x)
                reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(ptr) + size_t(y) * framePitch)[x] = PackRgb10A2(u01(rng), u01(rng), u01(rng));
        upB->Unmap(0, nullptr);

        upM->Map(0, nullptr, &ptr);
        for (uint32_t y = 0; y < sc.mH; ++y)
            for (uint32_t x = 0; x < sc.mW; ++x)
                reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(ptr) + size_t(y) * mvPitch)[x] =
                    uint32_t(FloatToHalf((u01(rng) - 0.5f) * 4.0f)) | (uint32_t(FloatToHalf((u01(rng) - 0.5f) * 4.0f)) << 16u);
        upM->Unmap(0, nullptr);

        upD->Map(0, nullptr, &ptr);
        for (uint32_t y = 0; y < sc.mH; ++y)
            for (uint32_t x = 0; x < sc.mW; ++x)
                reinterpret_cast<float*>(static_cast<uint8_t*>(ptr) + size_t(y) * mvPitch)[x] = u01(rng);
        upD->Unmap(0, nullptr);

        upN->Map(0, nullptr, &ptr);
        for (uint32_t y = 0; y < 32u; ++y)
            for (uint32_t x = 0; x < 32u; ++x)
                reinterpret_cast<float*>(static_cast<uint8_t*>(ptr) + size_t(y) * noisePitch)[x] = u01(rng);
        upN->Unmap(0, nullptr);

        // Populate descriptor heap: [0..6]=param0 (t0,t8,u0..u4), [7]=t2, [8]=t3, [9]=t4, [10]=t5, [11..15]=param5 (b1..b4,t6)
        auto cpuAt = [&](uint32_t idx) {
            auto h = heap->GetCPUDescriptorHandleForHeapStart();
            h.ptr += SIZE_T(idx) * inc;
            return h;
        };
        auto gpuAt = [&](uint32_t idx) {
            auto h = heap->GetGPUDescriptorHandleForHeapStart();
            h.ptr += UINT64(idx) * inc;
            return h;
        };

        auto makeRawSrv = [&](ID3D12Resource* buf, uint32_t numWords, uint32_t slot) {
            D3D12_SHADER_RESOURCE_VIEW_DESC d{};
            d.Format = DXGI_FORMAT_R32_TYPELESS;
            d.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
            d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            d.Buffer.NumElements = numWords;
            d.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
            ctx.device->CreateShaderResourceView(buf, &d, cpuAt(slot));
        };
        makeRawSrv(fdBuf.Get(), fdWords, 0);
        makeRawSrv(sdBuf.Get(), sdWords, 1);

        D3D12_UNORDERED_ACCESS_VIEW_DESC u0d{};
        u0d.Format = DXGI_FORMAT_R32G32B32A32_UINT;
        u0d.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
        u0d.Texture2DArray.ArraySize = 1;
        ctx.device->CreateUnorderedAccessView(u0.Get(), nullptr, &u0d, cpuAt(2));

        ID3D12Resource* uTex[4] = { u1.Get(), u2.Get(), u3.Get(), u4.Get() };
        for (uint32_t k = 0; k < 4; ++k)
        {
            D3D12_UNORDERED_ACCESS_VIEW_DESC ud{};
            ud.Format = DXGI_FORMAT_R10G10B10A2_UNORM;
            ud.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
            ctx.device->CreateUnorderedAccessView(uTex[k], nullptr, &ud, cpuAt(3 + k));
        }

        auto makeTexSrv = [&](ID3D12Resource* tex, DXGI_FORMAT fmt, uint32_t slot) {
            D3D12_SHADER_RESOURCE_VIEW_DESC d{};
            d.Format = fmt;
            d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
            d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            d.Texture2D.MipLevels = 1;
            ctx.device->CreateShaderResourceView(tex, &d, cpuAt(slot));
        };
        makeTexSrv(frameA.Get(), DXGI_FORMAT_R10G10B10A2_UNORM, 7);
        makeTexSrv(frameB.Get(), DXGI_FORMAT_R10G10B10A2_UNORM, 8);
        makeTexSrv(motion.Get(), DXGI_FORMAT_R16G16_FLOAT, 9);
        makeTexSrv(depth.Get(),  DXGI_FORMAT_R32_FLOAT, 10);

        auto makeCbv = [&](ID3D12Resource* buf, uint32_t sz, uint32_t slot) {
            D3D12_CONSTANT_BUFFER_VIEW_DESC d{ buf->GetGPUVirtualAddress(), sz };
            ctx.device->CreateConstantBufferView(&d, cpuAt(slot));
        };
        makeCbv(b1Buf.Get(), 256, 11);
        makeCbv(b2Buf.Get(), 1280, 12);
        makeCbv(b3Buf.Get(), 256, 13);
        makeCbv(b4Buf.Get(), 256, 14);
        makeTexSrv(noise.Get(), DXGI_FORMAT_R32_FLOAT, 15);

        // 51 root constants (b6)
        uint32_t pc[51]{};
        pc[0] = 0; pc[1] = 0; pc[2] = sc.W; pc[3] = sc.H;           // C[0] ra
        pc[4] = 0; pc[5] = 0; pc[6] = sc.W; pc[7] = sc.H;           // C[1] rb
        pc[8] = sc.W; pc[9] = sc.H;
        pc[10] = FloatBits(1.0f / float(sc.W)); pc[11] = FloatBits(1.0f / float(sc.H)); // C[2]
        pc[12] = sc.mW; pc[13] = sc.mH;                             // C[3] msz
        pc[16] = sc.mW; pc[17] = sc.mH;                             // C[4] ssz
        pc[20] = FloatBits(1.0f); pc[21] = FloatBits(1.0f);         // C[5]
        pc[22] = FloatBits(0.25f); pc[23] = FloatBits(-0.2f);
        pc[26] = FloatBits(1.0f); pc[27] = FloatBits(1.0f);         // C[6].zw
        pc[28] = netW; pc[29] = netH; pc[30] = netW; pc[31] = netH; // C[7] rect
        pc[36] = flowW; pc[37] = flowH; pc[38] = sc.W; pc[39] = sc.H; // C[9] fsz
        pc[42] = FloatBits(1.0f / float(sc.W)); pc[43] = FloatBits(1.0f / float(sc.H)); // C[10].zw
        pc[44] = FloatBits(1.0f / float(sc.W)); pc[45] = FloatBits(1.0f / float(sc.H)); // C[11].xy
        pc[46] = fpitch; pc[47] = FloatBits(1.0f);                  // C[11].zw
        pc[48] = sc.hdr; pc[49] = 0u; pc[50] = FloatBits(sc.t);

        auto rb0 = ctx.CreateBuffer(size_t(netPitch) * netH, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        ComPtr<ID3D12Resource> rb[4];
        for (int k = 0; k < 4; ++k)
            rb[k] = ctx.CreateBuffer(size_t(framePitch) * sc.H, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);

        auto runOne = [&](ID3D12PipelineState* pso, bool uploadInputs,
                          std::vector<uint8_t>& out0, std::array<std::vector<uint8_t>, 4>& outW) {
            CheckHr(ctx.alloc->Reset(), "alloc::Reset");
            CheckHr(ctx.list->Reset(ctx.alloc.Get(), pso), "list::Reset");

            if (uploadInputs)
            {
                auto copyTex = [&](ID3D12Resource* dst, ID3D12Resource* src, uint32_t w, uint32_t h, DXGI_FORMAT fmt, uint32_t pitch) {
                    D3D12_TEXTURE_COPY_LOCATION dl{ dst, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, { 0 } };
                    D3D12_TEXTURE_COPY_LOCATION sl{};
                    sl.pResource = src;
                    sl.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
                    sl.PlacedFootprint.Footprint = { fmt, w, h, 1, pitch };
                    ctx.list->CopyTextureRegion(&dl, 0, 0, 0, &sl, nullptr);
                };
                copyTex(frameA.Get(), upA.Get(), sc.W, sc.H, DXGI_FORMAT_R10G10B10A2_UNORM, framePitch);
                copyTex(frameB.Get(), upB.Get(), sc.W, sc.H, DXGI_FORMAT_R10G10B10A2_UNORM, framePitch);
                copyTex(motion.Get(), upM.Get(), sc.mW, sc.mH, DXGI_FORMAT_R16G16_FLOAT, mvPitch);
                copyTex(depth.Get(),  upD.Get(), sc.mW, sc.mH, DXGI_FORMAT_R32_FLOAT, mvPitch);
                copyTex(noise.Get(),  upN.Get(), 32, 32, DXGI_FORMAT_R32_FLOAT, noisePitch);

                ID3D12Resource* ins[5] = { frameA.Get(), frameB.Get(), motion.Get(), depth.Get(), noise.Get() };
                D3D12_RESOURCE_BARRIER bars[5]{};
                for (int i = 0; i < 5; ++i)
                {
                    bars[i].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                    bars[i].Transition = { ins[i], D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE };
                }
                ctx.list->ResourceBarrier(5, bars);
            }

            ID3D12DescriptorHeap* heaps[] = { heap.Get() };
            ctx.list->SetDescriptorHeaps(1, heaps);
            ctx.list->SetComputeRootSignature(rs);
            ctx.list->SetComputeRootDescriptorTable(0, gpuAt(0));
            ctx.list->SetComputeRootDescriptorTable(1, gpuAt(7));
            ctx.list->SetComputeRootDescriptorTable(2, gpuAt(8));
            ctx.list->SetComputeRootDescriptorTable(3, gpuAt(9));
            ctx.list->SetComputeRootDescriptorTable(4, gpuAt(10));
            ctx.list->SetComputeRootDescriptorTable(5, gpuAt(11));
            ctx.list->SetComputeRoot32BitConstants(6, 51, pc, 0);
            ctx.list->Dispatch((netW + 7u) / 8u, (netH + 15u) / 16u, 1u);

            ID3D12Resource* uavs[5] = { u0.Get(), u1.Get(), u2.Get(), u3.Get(), u4.Get() };
            D3D12_RESOURCE_BARRIER toCopy[5]{};
            for (int i = 0; i < 5; ++i)
            {
                toCopy[i].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                toCopy[i].Transition = { uavs[i], D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE };
            }
            ctx.list->ResourceBarrier(5, toCopy);

            auto readTex = [&](ID3D12Resource* dst, ID3D12Resource* src, uint32_t w, uint32_t h, DXGI_FORMAT fmt, uint32_t pitch) {
                D3D12_TEXTURE_COPY_LOCATION sl{ src, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, { 0 } };
                D3D12_TEXTURE_COPY_LOCATION dl{};
                dl.pResource = dst;
                dl.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
                dl.PlacedFootprint.Footprint = { fmt, w, h, 1, pitch };
                ctx.list->CopyTextureRegion(&dl, 0, 0, 0, &sl, nullptr);
            };
            readTex(rb0.Get(), u0.Get(), netW, netH, DXGI_FORMAT_R32G32B32A32_UINT, netPitch);
            for (int k = 0; k < 4; ++k)
                readTex(rb[k].Get(), uTex[k], sc.W, sc.H, DXGI_FORMAT_R10G10B10A2_UNORM, framePitch);

            D3D12_RESOURCE_BARRIER back[5]{};
            for (int i = 0; i < 5; ++i)
            {
                back[i].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                back[i].Transition = { uavs[i], D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS };
            }
            ctx.list->ResourceBarrier(5, back);

            CheckHr(ctx.list->Close(), "list::Close");
            ID3D12CommandList* cls[] = { ctx.list.Get() };
            ctx.queue->ExecuteCommandLists(1, cls);
            ctx.WaitIdle();

            out0.resize(size_t(netPitch) * netH);
            rb0->Map(0, nullptr, &ptr); std::memcpy(out0.data(), ptr, out0.size()); rb0->Unmap(0, nullptr);
            for (int k = 0; k < 4; ++k)
            {
                outW[k].resize(size_t(framePitch) * sc.H);
                rb[k]->Map(0, nullptr, &ptr); std::memcpy(outW[k].data(), ptr, outW[k].size()); rb[k]->Unmap(0, nullptr);
            }
        };

        std::vector<uint8_t> s0, o0;
        std::array<std::vector<uint8_t>, 4> sW, oW;
        runOne(psoStock.Get(), true, s0, sW);
        runOne(psoOverride.Get(), false, o0, oW);

        if (DrainDebugErrors(ctx.infoQueue.Get()) != 0)
            ++failures;

        const int d0 = CompareNetIn(s0.data(), o0.data(), netW, netH, netPitch);
        int dW[4]{};
        for (int k = 0; k < 4; ++k)
            dW[k] = CompareRgb10A2(sW[k].data(), oW[k].data(), sc.W, sc.H, framePitch);

        const int scWorst = std::max({ d0, dW[0], dW[1], dW[2], dW[3] });
        worstOverall = std::max(worstOverall, scWorst);
        if (scWorst > maxDiff) ++failures;
        std::printf("scene %-10s: u0=%d u1=%d u2=%d u3=%d u4=%d (%s)\n",
            sc.name, d0, dW[0], dW[1], dW[2], dW[3], scWorst <= maxDiff ? "OK" : "FAIL");
    }

    std::printf("D3D12WarpCompare summary: %zu scenes, failures=%d, worst_max_abs_diff=%d (limit=%d)\n",
        std::size(scenes), failures, worstOverall, maxDiff);
    return failures == 0 ? 0 : 1;
}

} // namespace

int main(int argc, char** argv)
{
    if (argc < 3)
    {
        std::fprintf(stderr, "Usage:\n"
                             "  %s --pso-only <override.dxil>\n"
                             "  %s <stock_4d0dee8a.dxil> <override.dxil> [--max-diff N]\n", argv[0], argv[0]);
        return 2;
    }

    WarpCtx ctx;
    ctx.Init();
    auto rs = CreateMatchingRootSignature(ctx.device.Get());

    if (std::string(argv[1]) == "--pso-only")
    {
        const auto dxil = ReadFileBytes(argv[2]);
        VerifyPsoCreation(ctx, dxil, rs.Get(), argv[2]);
        return 0;
    }

    int maxDiff = 1;
    for (int i = 3; i + 1 < argc; ++i)
    {
        if (std::string(argv[i]) == "--max-diff")
            maxDiff = std::atoi(argv[i + 1]);
    }
    const auto stock = ReadFileBytes(argv[1]);
    const auto over = ReadFileBytes(argv[2]);
    VerifyPsoCreation(ctx, stock, rs.Get(), argv[1]);
    VerifyPsoCreation(ctx, over, rs.Get(), argv[2]);
    return RunFullCompare(ctx, rs.Get(), stock, over, maxDiff);
}
