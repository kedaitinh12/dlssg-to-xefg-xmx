// SPDX-License-Identifier: GPL-3.0-or-later
//
// Standalone D3D12 verification & GPU timestamp benchmark harness for the Model 16 Fusion U-Net chain port.
//
// Compares the 12-step Model 16 U-Net reference (11 dot4 wmma\<program>.dxbc shaders with real
// Texture2DArray<uint4> intermediates) byte-for-byte against the ported U-Net chain
// (wmma\unet_chain\<backend>\ compiled from upstream GPLv3 PortUNetConv/PortUNetUp/PortCoarse HLSL,
// with GPU weight repacking and private halo-padded RWByteAddressBuffer tensors eliding all 11 intermediates).
//
// Usage:
//   xefg_unet_chain_verify.exe --verify-chain unet [--backend auto|amd_ext|amd_ext_early|amd_ext_rdna3|linalg|<one>_emu] [--class 0..2] [--cpu-reference] [--through-buffers]
//                              [--res all|1080p|1440p|4k|WxH] [--wmma-dir <dir>] [--dump-step 0..11|all] [--bench]
//
// Build (Windows MSVC x64):
//   cl /nologo /O2 /EHsc /std:c++20 /W3 /I src tools\VerifyXeFgUNetChain.cpp d3d12.lib dxgi.lib /Fe:xefg_unet_chain_verify.exe

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif

#include <Windows.h>
#include <d3d12.h>
#include "D3D12Dynamic.h"
#include <dxgi1_6.h>
#include <wrl/client.h>

#include "MfgPort/Wmma/MfgUNetChainPolicy.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

using Microsoft::WRL::ComPtr;
using namespace xefg_unet_chain;

namespace
{

// ---- AMD D3D12 driver extension interfaces (amdxc64.dll) ----------------------------------------
MIDL_INTERFACE("014937EC-9288-446F-A9AC-D75A8E3A984F")
IAmdExtD3DFactory : public IUnknown
{
    virtual HRESULT CreateInterface(IUnknown* outer, REFIID riid, void** object) = 0;
};

MIDL_INTERFACE("BA019D53-CCAB-4CBD-B56A-7230ED4330AD")
IAmdExtD3DShaderIntrinsics : public IUnknown
{
    virtual HRESULT GetInfo(void* info) = 0;
    virtual HRESULT CheckSupport(int32_t intrinsic) = 0;
    virtual HRESULT Enable() = 0;
};

constexpr int32_t kIntrinsicsWaveMatrix = 0x1F;

int gSizeClass = -1;       // --class: the kernels of this class at any resolution
bool gThroughBuffers = false; // --through-buffers: what a U-Net at a part of its size runs, at the whole size: the same bytes then
bool gCpuReference = false; // --cpu-reference: ReferenceStep instead of the dot4 layers, which need waves of 32 (WARP has none)

struct Kernel
{
    ComPtr<ID3D12RootSignature> rs;
    ComPtr<ID3D12PipelineState> pso;
};

struct UNetManifestRow
{
    std::string file;
    uint32_t mt = 1, nt = 1, waves = 2, batch = 1;
    bool fused = false;
};

struct ResCase
{
    std::string name;
    uint32_t w;
    uint32_t h;
};

bool LoadFileBytes(const std::filesystem::path& path, std::vector<uint8_t>& out)
{
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) return false;
    const auto sz = in.tellg();
    if (sz < 32) return false;
    out.resize(static_cast<size_t>(sz));
    in.seekg(0, std::ios::beg);
    return static_cast<bool>(in.read(reinterpret_cast<char*>(out.data()), sz));
}

bool CreateEmbeddedKernel(ID3D12Device* dev, const std::filesystem::path& path, Kernel& out)
{
    std::vector<uint8_t> bytes;
    if (!LoadFileBytes(path, bytes))
    {
        std::fprintf(stderr, "ERROR: cannot load shader %s\n", path.string().c_str());
        return false;
    }
    if (FAILED(dev->CreateRootSignature(0, bytes.data(), bytes.size(), IID_PPV_ARGS(&out.rs))))
    {
        std::fprintf(stderr, "ERROR: CreateRootSignature failed for %s\n", path.string().c_str());
        return false;
    }
    D3D12_COMPUTE_PIPELINE_STATE_DESC desc{};
    desc.pRootSignature = out.rs.Get();
    desc.CS = { bytes.data(), bytes.size() };
    if (FAILED(dev->CreateComputePipelineState(&desc, IID_PPV_ARGS(&out.pso))))
    {
        std::fprintf(stderr, "ERROR: CreateComputePipelineState failed for %s\n", path.string().c_str());
        return false;
    }
    return true;
}

bool CreateDot4RootSig(ID3D12Device* dev, bool isDecoder, ComPtr<ID3D12RootSignature>& outRs)
{
    D3D12_DESCRIPTOR_RANGE r0[3]{};
    UINT n0 = 0;
    r0[n0++] = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0, 0, 0 }; // t0
    if (isDecoder)
        r0[n0++] = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 4, 0, 1 }; // t4
    r0[n0++] = { D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 0, 0, isDecoder ? 2u : 1u }; // u0

    D3D12_DESCRIPTOR_RANGE r1[1]{};
    r1[0] = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 3, 1, 0, 0 }; // t1, t2, t3

    D3D12_ROOT_PARAMETER params[3]{};
    params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    params[0].DescriptorTable = { n0, r0 };
    params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    params[1].DescriptorTable = { 1, r1 };
    params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    params[2].Constants = { 0, 0, 4 };
    params[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    D3D12_ROOT_SIGNATURE_DESC desc{};
    desc.NumParameters = 3;
    desc.pParameters = params;

    ComPtr<ID3DBlob> sigBlob, errBlob;
    if (FAILED(d3d12dyn::SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &sigBlob, &errBlob)))
        return false;
    return SUCCEEDED(dev->CreateRootSignature(0, sigBlob->GetBufferPointer(), sigBlob->GetBufferSize(), IID_PPV_ARGS(&outRs)));
}

bool CreateBuffer(ID3D12Device* dev, uint64_t bytes, D3D12_HEAP_TYPE heapType,
                  D3D12_RESOURCE_FLAGS flags, D3D12_RESOURCE_STATES initState, ComPtr<ID3D12Resource>& out)
{
    D3D12_HEAP_PROPERTIES hp{};
    hp.Type = heapType;
    D3D12_RESOURCE_DESC rd{};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = (std::max)(bytes, 256ull);
    rd.Height = 1;
    rd.DepthOrArraySize = 1;
    rd.MipLevels = 1;
    rd.Format = DXGI_FORMAT_UNKNOWN;
    rd.SampleDesc = { 1, 0 };
    rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    rd.Flags = flags;
    return SUCCEEDED(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, initState, nullptr, IID_PPV_ARGS(&out)));
}

bool CreateTexArray(ID3D12Device* dev, uint32_t w, uint32_t h, uint16_t slices,
                    D3D12_RESOURCE_FLAGS flags, D3D12_RESOURCE_STATES initState, ComPtr<ID3D12Resource>& out)
{
    D3D12_HEAP_PROPERTIES hp{};
    hp.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC rd{};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    rd.Width = w;
    rd.Height = h;
    rd.DepthOrArraySize = slices;
    rd.MipLevels = 1;
    rd.Format = DXGI_FORMAT_R32G32B32A32_UINT;
    rd.SampleDesc = { 1, 0 };
    rd.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
    rd.Flags = flags;
    return SUCCEEDED(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, initState, nullptr, IID_PPV_ARGS(&out)));
}

void Transition(ID3D12GraphicsCommandList* list, ID3D12Resource* res,
                D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after)
{
    if (before == after) return;
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition = { res, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, before, after };
    list->ResourceBarrier(1, &b);
}

void UavBarrier(ID3D12GraphicsCommandList* list)
{
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    list->ResourceBarrier(1, &b);
}

bool SubmitAndWait(ID3D12CommandQueue* queue, ID3D12GraphicsCommandList* list,
                   ID3D12Fence* fence, HANDLE ev, uint64_t& fenceVal)
{
    if (FAILED(list->Close())) return false;
    ID3D12CommandList* lists[] = { list };
    queue->ExecuteCommandLists(1, lists);
    ++fenceVal;
    if (FAILED(queue->Signal(fence, fenceVal))) return false;
    if (FAILED(fence->SetEventOnCompletion(fenceVal, ev))) return false;
    return WaitForSingleObject(ev, 15000) == WAIT_OBJECT_0;
}

bool EnableAmdIntrinsics(ID3D12Device* dev)
{
    HMODULE amdxc = GetModuleHandleW(L"amdxc64.dll");
    auto create = amdxc
        ? reinterpret_cast<HRESULT(__cdecl*)(IUnknown*, REFIID, void**)>(GetProcAddress(amdxc, "AmdExtD3DCreateInterface"))
        : nullptr;
    if (!create) return false;
    ComPtr<IAmdExtD3DFactory> factory;
    if (FAILED(create(dev, __uuidof(IAmdExtD3DFactory), &factory))) return false;
    ComPtr<IAmdExtD3DShaderIntrinsics> intr;
    if (FAILED(factory->CreateInterface(dev, __uuidof(IAmdExtD3DShaderIntrinsics), &intr))) return false;
    if (intr->CheckSupport(kIntrinsicsWaveMatrix) != S_OK) return false;
    return SUCCEEDED(intr->Enable());
}

int RunSelfTest(ID3D12Device* dev, ID3D12CommandQueue* queue, ID3D12CommandAllocator* alloc,
                ID3D12GraphicsCommandList* list, ID3D12Fence* fence, HANDLE ev, uint64_t& fenceVal,
                const std::filesystem::path& dxilPath)
{
    Kernel k;
    if (!CreateEmbeddedKernel(dev, dxilPath, k)) return -1;

    int8_t a[256], b[256];
    int32_t c[256], expected[256];
    uint32_t st = 0x12345678u;
    auto next = [&st] { return st = st * 1664525u + 1013904223u; };
    for (int i = 0; i < 256; ++i)
    {
        a[i] = static_cast<int8_t>(next() >> 24);
        b[i] = static_cast<int8_t>(next() >> 24);
        c[i] = static_cast<int32_t>((next() >> 16) % 10001u) - 5000;
    }
    for (int i = 0; i < 16; ++i)
        for (int j = 0; j < 16; ++j)
        {
            int32_t sum = c[i * 16 + j];
            for (int kk = 0; kk < 16; ++kk) sum += int32_t(a[i * 16 + kk]) * int32_t(b[j * 16 + kk]);
            expected[i * 16 + j] = sum;
        }

    ComPtr<ID3D12Resource> inBuf, outBuf, magicBuf, rbBuf;
    if (!CreateBuffer(dev, 1536, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, inBuf) ||
        !CreateBuffer(dev, 1024, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, outBuf) ||
        !CreateBuffer(dev, 4096, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON, magicBuf) ||
        !CreateBuffer(dev, 1024, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, rbBuf))
        return -1;

    void* ptr = nullptr;
    if (FAILED(inBuf->Map(0, nullptr, &ptr))) return -1;
    std::memcpy(ptr, a, 256);
    std::memcpy(static_cast<uint8_t*>(ptr) + 256, b, 256);
    std::memcpy(static_cast<uint8_t*>(ptr) + 512, c, 1024);
    inBuf->Unmap(0, nullptr);

    alloc->Reset();
    list->Reset(alloc, k.pso.Get());
    list->SetComputeRootSignature(k.rs.Get());
    list->SetComputeRootShaderResourceView(0, inBuf->GetGPUVirtualAddress());
    list->SetComputeRootUnorderedAccessView(1, outBuf->GetGPUVirtualAddress());
    list->SetComputeRootUnorderedAccessView(2, magicBuf->GetGPUVirtualAddress());
    list->Dispatch(1, 1, 1);
    Transition(list, outBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    list->CopyResource(rbBuf.Get(), outBuf.Get());
    if (!SubmitAndWait(queue, list, fence, ev, fenceVal)) return -1;

    if (FAILED(rbBuf->Map(0, nullptr, &ptr))) return -1;
    const auto* got = static_cast<const int32_t*>(ptr);
    int matches = 0;
    for (int i = 0; i < 256; ++i) matches += (got[i] == expected[i]) ? 1 : 0;
    rbBuf->Unmap(0, nullptr);
    return matches;
}

bool LoadUNetManifest(const std::filesystem::path& tsvPath, UNetManifestRow rows[3][kUNetSteps])
{
    std::ifstream in(tsvPath);
    if (!in) return false;
    std::string line;
    if (!std::getline(in, line)) return false; // header
    int count = 0;
    while (std::getline(in, line))
    {
        if (line.empty()) continue;
        std::stringstream ss(line);
        std::string tok[10];
        for (int i = 0; i < 10; ++i)
            if (!std::getline(ss, tok[i], '\t')) return false;
        const int sc = std::stoi(tok[0]);
        const int step = std::stoi(tok[1]);
        if (sc < 0 || sc >= 3 || step < 0 || step >= int(kUNetSteps)) return false;
        rows[sc][step] = {
            tok[2],
            static_cast<uint32_t>(std::stoul(tok[3])),
            static_cast<uint32_t>(std::stoul(tok[4])),
            static_cast<uint32_t>(std::stoul(tok[5])),
            static_cast<uint32_t>(std::stoul(tok[6])),
            std::stoi(tok[7]) != 0
        };
        ++count;
    }
    return count == 36;
}

// A layer of XeFG's U-Net as plain sums. Tensors are int8 [y][x][channel]. in: the layer's input, for an up layer the low
// resolution one, whose skip has the output's channels. bias0: XeFG's first layer adds 0x80808080 to its texels' dwords, also to the
// zeros outside. weights in XeFG's order (see PortCoarse.hlsl, KIND 16)
std::vector<int8_t> ReferenceStep(const UNetLayerDef& d, const std::vector<int8_t>& in, uint32_t inW, uint32_t inH, const std::vector<int8_t>* skip,
                                  uint32_t skipW, uint32_t w, uint32_t h, const uint8_t* weights, const float* scale, const float* bias, bool bias0)
{
    const uint32_t cin = d.cin, cout = d.cout;
    const bool pool = d.kind == UNetKind::Pool;
    const uint32_t convW = pool ? 2 * w : w, convH = pool ? 2 * h : h;
    // The convolution's input with one more pixel on each side
    const uint32_t pw = convW + 2, ph = convH + 2;
    std::vector<int8_t> padded(size_t(pw) * ph * cin, bias0 ? int8_t(-128) : int8_t(0));
    const auto low = [&](int x, int y, uint32_t c) -> int {
        return x < 0 || y < 0 || x >= int(inW) || y >= int(inH) ? 0 : in[(size_t(y) * inW + x) * cin + c];
    };
    for (uint32_t y = 0; y < convH; ++y)
    {
        for (uint32_t x = 0; x < convW; ++x)
        {
            int8_t* const p = &padded[(size_t(y + 1) * pw + x + 1) * cin];
            if (d.kind == UNetKind::Up)
            {
                const int nx = int(x / 2), ny = int(y / 2), fx = x & 1 ? nx + 1 : nx - 1, fy = y & 1 ? ny + 1 : ny - 1;
                for (uint32_t c = 0; c < cin; ++c)
                {
                    const int up = (9 * low(nx, ny, c) + low(fx, fy, c) + 3 * (low(nx, fy, c) + low(fx, ny, c))) / 16;
                    p[c] = int8_t(std::clamp((*skip)[(size_t(y) * skipW + x) * cin + c] + up, 0, 127));
                }
            }
            else if (x < inW && y < inH)
            {
                std::memcpy(p, &in[(size_t(y) * inW + x) * cin], cin);
                for (uint32_t c = 0; bias0 && c < cin; c += 4)
                {
                    uint32_t word;
                    std::memcpy(&word, p + c, 4);
                    word += 0x80808080u;
                    std::memcpy(p + c, &word, 4);
                }
            }
        }
    }
    std::vector<int8_t> byChannel(size_t(cout) * 9 * cin);
    for (uint32_t oc = 0; oc < cout; ++oc)
        for (uint32_t tap = 0; tap < 9; ++tap)
            for (uint32_t ic = 0; ic < cin; ++ic)
                byChannel[(size_t(oc) * 9 + tap) * cin + ic] = int8_t(weights[(((oc / 16 * (cin / 16) + ic / 16) * 9 + tap) * 16 + ic % 16 / 4 * 4 + oc % 16 / 4) * 16 + oc % 4 * 4 + ic % 4]);

    std::vector<int8_t> out(size_t(w) * h * cout);
    for (uint32_t y = 0; y < h; ++y)
    {
        for (uint32_t x = 0; x < w; ++x)
        {
            for (uint32_t oc = 0; oc < cout; ++oc)
            {
                int best = INT32_MIN;
                for (uint32_t part = 0; part < (pool ? 4u : 1u); ++part)
                {
                    const uint32_t cx = pool ? 2 * x + part % 2 : x, cy = pool ? 2 * y + part / 2 : y;
                    int sum = 0;
                    for (uint32_t row = 0; row < 3; ++row)
                    {
                        const int8_t* const a = &padded[(size_t(cy + row) * pw + cx) * cin];
                        const int8_t* const b = &byChannel[(size_t(oc) * 9 + row * 3) * cin];
                        for (uint32_t k = 0; k < 3 * cin; ++k)
                            sum += int(a[k]) * int(b[k]);
                    }
                    best = std::max(best, sum);
                }
                out[(size_t(y) * w + x) * cout + oc] = int8_t(std::clamp(int(float(best) * scale[oc] + bias[oc]), int(d.lo), 127));
            }
        }
    }
    return out;
}

struct PrivateTensor
{
    ComPtr<ID3D12Resource> buf;
    uint32_t w = 0, h = 0, ch = 0, padded = 0, rows = 0;
};

bool AllocPrivateTensor(ID3D12Device* dev, uint32_t w, uint32_t h, uint32_t ch, PrivateTensor& t)
{
    t = {};
    t.w = w; t.h = h; t.ch = ch;
    t.padded = (w + 15u) / 16u * 16u + 18u;
    t.rows = h + 4u;
    const uint64_t bytes = uint64_t(ch / 16u) * uint64_t(t.rows) * uint64_t(t.padded) * 16ull + 65536ull;
    return CreateBuffer(dev, bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                        D3D12_RESOURCE_STATE_COMMON, t.buf);
}

bool VerifyResolution(ID3D12Device* dev, ID3D12CommandQueue* queue, ID3D12CommandAllocator* alloc,
                      ID3D12GraphicsCommandList* list, ID3D12Fence* fence, HANDLE ev, uint64_t& fenceVal,
                      const std::filesystem::path& wmmaDir, const std::string& backend,
                      const ResCase& rc, bool runBench, int dumpStep, double tickToMs,
                      bool smallDataset = false, bool negativeControl = false, bool quadUps = false)
{
    const uint32_t W = rc.w, H = rc.h;
    uint32_t outW[kUNetSteps]{}, outH[kUNetSteps]{};
    if (!ComputeUNetDims(W, H, outW, outH)) return false;
    const int sc = gSizeClass >= 0 ? gSizeClass : UNetSizeClass(W, H); // the kernels run at any size, the classes only pick the faster ones
    const bool isLinAlg = (backend == "linalg");

    // 1. Load dot4 reference pipelines + U-Net chain candidate pipelines
    ComPtr<ID3D12RootSignature> dot4RsPool, dot4RsDec;
    if (!CreateDot4RootSig(dev, false, dot4RsPool) || !CreateDot4RootSig(dev, true, dot4RsDec))
    {
        std::fprintf(stderr, "ERROR: CreateDot4RootSig failed\n");
        return false;
    }

    ComPtr<ID3D12PipelineState> dot4Psos[kUNetSteps];
    for (uint32_t i = 0; i < kUNetSteps && !gCpuReference; ++i)
    {
        std::vector<uint8_t> blob;
        const auto p = wmmaDir / (std::string(kUNetDefs[i].program) + ".dxbc");
        if (!LoadFileBytes(p, blob))
        {
            std::fprintf(stderr, "ERROR: missing dot4 reference shader %s\n", p.string().c_str());
            return false;
        }
        D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
        pd.pRootSignature = (kUNetDefs[i].family == 1) ? dot4RsDec.Get() : dot4RsPool.Get();
        pd.CS = { blob.data(), blob.size() };
        if (FAILED(dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&dot4Psos[i]))))
        {
            std::fprintf(stderr, "ERROR: dot4 PSO creation failed for %s\n", p.string().c_str());
            return false;
        }
    }

    const auto chainRoot = wmmaDir / "unet_chain";
    const auto backendDir = chainRoot / backend;
    UNetManifestRow manifest[3][kUNetSteps]{};
    if (!LoadUNetManifest(backendDir / "unet_chain.tsv", manifest))
    {
        std::fprintf(stderr, "ERROR: cannot load manifest %s\n", (backendDir / "unet_chain.tsv").string().c_str());
        return false;
    }

    Kernel kRepackW, kRepackP, kUp, kUpTex;
    if (!CreateEmbeddedKernel(dev, chainRoot / "PortRepackUNet.dxil", kRepackW) ||
        !CreateEmbeddedKernel(dev, chainRoot / "PortRepackUNetParams.dxil", kRepackP) ||
        !CreateEmbeddedKernel(dev, chainRoot / (quadUps ? "PortUNetUpQuad.dxil" : "PortUNetUp.dxil"), kUp) ||
        !CreateEmbeddedKernel(dev, chainRoot / (quadUps ? "PortUNetUpTexQuad.dxil" : "PortUNetUpTex.dxil"), kUpTex))
        return false;

    Kernel kDown, kFirst, kUpscale;
    if (gThroughBuffers && (!CreateEmbeddedKernel(dev, chainRoot / "PortUNetDown.dxil", kDown) ||
                            !CreateEmbeddedKernel(dev, backendDir / "unet_first.dxil", kFirst) ||
                            !CreateEmbeddedKernel(dev, chainRoot / "PortUNetUpscale.dxil", kUpscale)))
        return false;
    // Step 11 has a tensor for its output then, as step 9 has, and runs its kernel
    UNetManifestRow tiles[kUNetSteps];
    for (uint32_t i = 0; i < kUNetSteps; ++i)
        tiles[i] = manifest[sc][gThroughBuffers && i == kUNetSteps - 1u ? kUNetSteps - 3u : i];
    if (gThroughBuffers)
        tiles[0] = { "", UNetFirstTiles::mt, UNetFirstTiles::nt, UNetFirstTiles::waves, 3u, false };

    std::map<std::string, Kernel> unetKernels;
    for (uint32_t i = 0; i < kUNetSteps; ++i)
    {
        const auto& fn = manifest[sc][i].file;
        if (!unetKernels.contains(fn))
        {
            Kernel k;
            if (!CreateEmbeddedKernel(dev, backendDir / fn, k)) return false;
            unetKernels[fn] = std::move(k);
        }
    }

    // Optional per-layer native baseline (wmma/<backend>/<program>.dxil) for 3-way BENCH (dot4 vs per_layer vs unet_chain)
    Kernel perLayerKernels[kUNetSteps];
    bool hasPerLayer = false;
    if (runBench)
    {
        const auto perLayerDir = wmmaDir / backend;
        bool allLoaded = std::filesystem::is_directory(perLayerDir);
        for (uint32_t i = 0; i < kUNetSteps && allLoaded; ++i)
        {
            const auto kp = perLayerDir / (std::string(kUNetDefs[i].program) + ".dxil");
            if (!CreateEmbeddedKernel(dev, kp, perLayerKernels[i]))
                allLoaded = false;
        }
        hasPerLayer = allLoaded;
    }

    // 2. Descriptor heap (generous 256 descriptors)
    D3D12_DESCRIPTOR_HEAP_DESC hd{};
    hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    hd.NumDescriptors = 256;
    hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    ComPtr<ID3D12DescriptorHeap> heap;
    if (FAILED(dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&heap)))) return false;
    const UINT inc = dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    auto cpuH = [&](UINT slot) {
        auto h = heap->GetCPUDescriptorHandleForHeapStart();
        h.ptr += SIZE_T(slot) * inc;
        return h;
    };
    auto gpuH = [&](UINT slot) {
        auto h = heap->GetGPUDescriptorHandleForHeapStart();
        h.ptr += UINT64(slot) * inc;
        return h;
    };

    // 3. Allocate deterministic input texture + 12 layers of weights/scales/biases
    ComPtr<ID3D12Resource> inTex, refOutTex, candOutTex, magicBuf;
    ComPtr<ID3D12Resource> refMid[kUNetSteps - 1];
    if (!CreateTexArray(dev, W, H, 1, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, inTex) ||
        !CreateTexArray(dev, W, H, 1, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, refOutTex) ||
        !CreateTexArray(dev, W, H, 1, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, candOutTex) ||
        !CreateBuffer(dev, 4096, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON, magicBuf))
        return false;

    for (uint32_t i = 0; i + 1 < kUNetSteps; ++i)
    {
        if (!CreateTexArray(dev, outW[i], outH[i], static_cast<uint16_t>(kUNetDefs[i].cout / 16u),
                            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, refMid[i]))
            return false;
    }

    // Upload deterministic input image
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT inFp{};
    UINT inNumRows = 0;
    UINT64 inRowBytes = 0, inTotalBytes = 0;
    const auto inDesc = inTex->GetDesc();
    dev->GetCopyableFootprints(&inDesc, 0, 1, 0, &inFp, &inNumRows, &inRowBytes, &inTotalBytes);

    ComPtr<ID3D12Resource> inUpload, refReadback, candReadback;
    if (!CreateBuffer(dev, inTotalBytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, inUpload) ||
        !CreateBuffer(dev, inTotalBytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, refReadback) ||
        !CreateBuffer(dev, inTotalBytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, candReadback))
        return false;

    uint32_t rng = 0x5EED1234u ^ (W << 16) ^ H;
    auto nextRng = [&rng]() -> uint32_t { return rng = rng * 1664525u + 1013904223u; };

    {
        uint8_t* dst = nullptr;
        inUpload->Map(0, nullptr, reinterpret_cast<void**>(&dst));
        for (uint32_t y = 0; y < H; ++y)
        {
            uint8_t* row = dst + inFp.Offset + size_t(y) * inFp.Footprint.RowPitch;
            for (uint32_t x = 0; x < W * 16u; ++x)
            {
                if (smallDataset)
                    row[x] = static_cast<uint8_t>(int8_t(int(nextRng() >> 24) % 33 - 16));
                else
                    row[x] = static_cast<uint8_t>(nextRng() >> 24);
            }
        }
        inUpload->Unmap(0, nullptr);
    }

    // Upload 12 layers of weights, scales, biases
    ComPtr<ID3D12Resource> wBuf[kUNetSteps], sBuf[kUNetSteps], bBuf[kUNetSteps];
    ComPtr<ID3D12Resource> wUp[kUNetSteps], sUp[kUNetSteps], bUp[kUNetSteps];
    ComPtr<ID3D12Resource> repackedW[kUNetSteps], repackedP[kUNetSteps];

    for (uint32_t i = 0; i < kUNetSteps; ++i)
    {
        const auto& d = kUNetDefs[i];
        const uint64_t wBytes = uint64_t(d.cout) * 9ull * uint64_t(d.cin);
        const uint64_t pBytes = uint64_t(d.cout) * 4ull;

        if (!CreateBuffer(dev, wBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, wBuf[i]) ||
            !CreateBuffer(dev, pBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, sBuf[i]) ||
            !CreateBuffer(dev, pBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, bBuf[i]) ||
            !CreateBuffer(dev, wBytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, wUp[i]) ||
            !CreateBuffer(dev, pBytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, sUp[i]) ||
            !CreateBuffer(dev, pBytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, bUp[i]) ||
            !CreateBuffer(dev, wBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON, repackedW[i]) ||
            !CreateBuffer(dev, pBytes * 2ull, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON, repackedP[i]))
            return false;

        uint8_t* wp = nullptr;
        wUp[i]->Map(0, nullptr, reinterpret_cast<void**>(&wp));
        for (uint64_t j = 0; j < wBytes; ++j)
        {
            if (smallDataset)
                wp[j] = static_cast<uint8_t>(int8_t(int(nextRng() >> 24) % 31 - 15));
            else
                wp[j] = static_cast<uint8_t>(int8_t(int(nextRng() >> 24) % 63 - 31));
        }
        wUp[i]->Unmap(0, nullptr);

        float* sp = nullptr;
        float* bp = nullptr;
        sUp[i]->Map(0, nullptr, reinterpret_cast<void**>(&sp));
        bUp[i]->Map(0, nullptr, reinterpret_cast<void**>(&bp));
        const float baseScale = smallDataset
            ? (1.0f / (float(d.cin) * 9.0f * 4.0f))
            : (1.0f / (float(d.cin) * 9.0f * 16.0f));
        for (uint32_t oc = 0; oc < d.cout; ++oc)
        {
            sp[oc] = baseScale * (0.5f + float(nextRng() & 255u) / 255.0f);
            bp[oc] = float(int(nextRng() & 63u) - 32) * (smallDataset ? 0.125f : 0.25f);
            // A power of two: the CPU and the GPU then agree on the float whether the driver makes a fused multiply-add of it or not. And
            // 16 times as large, for outputs over the whole range at a size where few pixels are looked at
            if (gCpuReference)
                sp[oc] = 16.0f * std::exp2(std::floor(std::log2(sp[oc])));
        }
        sUp[i]->Unmap(0, nullptr);
        bUp[i]->Unmap(0, nullptr);
    }

    // Allocate private halo-padded tensors for candidate U-Net chain
    PrivateTensor privT[kUNetSteps - 1];
    PrivateTensor privUp[kUNetSteps];
    for (uint32_t i = 0; i < kUNetSteps; ++i)
    {
        const auto& d = kUNetDefs[i];
        if (i + 1 < kUNetSteps && !AllocPrivateTensor(dev, outW[i], outH[i], d.cout, privT[i]))
            return false;
        if (d.kind == UNetKind::Up && !tiles[i].fused &&
            !AllocPrivateTensor(dev, outW[i], outH[i], d.cin, privUp[i]))
            return false;
    }
    PrivateTensor reduced[3]; // step 0's input, step 11's skip and its output
    for (auto& r : reduced)
    {
        if (gThroughBuffers && !AllocPrivateTensor(dev, W, H, 16u, r))
            return false;
    }

    // 4. Populate descriptor heap slots
    // Per-step Param 0 tables (3 slots each -> slots 0..35)
    // Per-step Param 1 tables (t1, t2, t3 -> 3 slots each -> slots 40..75)
    // Candidate single-descriptor tables: slot 80 = InTex Texture2D SRV, slot 81 = candOutTex Texture2D UAV
    auto makeTexArraySrv = [&](UINT slot, ID3D12Resource* res, UINT slices) {
        D3D12_SHADER_RESOURCE_VIEW_DESC d{};
        d.Format = DXGI_FORMAT_R32G32B32A32_UINT;
        d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
        d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        d.Texture2DArray = { 0, 1, 0, slices, 0, 0.0f };
        dev->CreateShaderResourceView(res, &d, cpuH(slot));
    };
    auto makeTexArrayUav = [&](UINT slot, ID3D12Resource* res, UINT slices) {
        D3D12_UNORDERED_ACCESS_VIEW_DESC d{};
        d.Format = DXGI_FORMAT_R32G32B32A32_UINT;
        d.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
        d.Texture2DArray = { 0, 0, slices, 0 };
        dev->CreateUnorderedAccessView(res, nullptr, &d, cpuH(slot));
    };
    auto makeStructSrv = [&](UINT slot, ID3D12Resource* res, UINT numElem) {
        D3D12_SHADER_RESOURCE_VIEW_DESC d{};
        d.Format = DXGI_FORMAT_UNKNOWN;
        d.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
        d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        d.Buffer = { 0, numElem, 16, D3D12_BUFFER_SRV_FLAG_NONE };
        dev->CreateShaderResourceView(res, &d, cpuH(slot));
    };

    for (uint32_t i = 0; i < kUNetSteps; ++i)
    {
        const auto& d = kUNetDefs[i];
        const UINT p0 = i * 3u;
        ID3D12Resource* inRes = (i == 0) ? inTex.Get() : refMid[i - 1].Get();
        ID3D12Resource* outRes = (i + 1 == kUNetSteps) ? refOutTex.Get() : refMid[i].Get();
        makeTexArraySrv(p0 + 0, inRes, d.cin / 16u);
        if (d.family == 1)
        {
            ID3D12Resource* skipRes = (d.skip < 0) ? inTex.Get() : refMid[d.skip].Get();
            makeTexArraySrv(p0 + 1, skipRes, d.cin / 16u);
            makeTexArrayUav(p0 + 2, outRes, d.cout / 16u);
        }
        else
        {
            makeTexArrayUav(p0 + 1, outRes, d.cout / 16u);
        }

        const UINT p1 = 40u + i * 3u;
        makeStructSrv(p1 + 0, wBuf[i].Get(), uint32_t(d.cout) * 9u * uint32_t(d.cin) / 16u);
        makeStructSrv(p1 + 1, sBuf[i].Get(), d.cout / 4u);
        makeStructSrv(p1 + 2, bBuf[i].Get(), d.cout / 4u);
    }

    // Slot 80: Texture2D SRV for inTex; Slot 81: Texture2D UAV for candOutTex
    {
        D3D12_SHADER_RESOURCE_VIEW_DESC sd{};
        sd.Format = DXGI_FORMAT_R32G32B32A32_UINT;
        sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        sd.Texture2D = { 0, 1, 0, 0.0f };
        dev->CreateShaderResourceView(inTex.Get(), &sd, cpuH(80));

        D3D12_UNORDERED_ACCESS_VIEW_DESC ud{};
        ud.Format = DXGI_FORMAT_R32G32B32A32_UINT;
        ud.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
        ud.Texture2D = { 0, 0 };
        dev->CreateUnorderedAccessView(candOutTex.Get(), nullptr, &ud, cpuH(81));
    }

    // 5. Upload inputs + weights + one-time GPU weight repacking
    alloc->Reset();
    list->Reset(alloc, nullptr);
    ID3D12DescriptorHeap* heaps[] = { heap.Get() };
    list->SetDescriptorHeaps(1, heaps);

    D3D12_TEXTURE_COPY_LOCATION srcLoc{ inUpload.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT };
    srcLoc.PlacedFootprint = inFp;
    D3D12_TEXTURE_COPY_LOCATION dstLoc{ inTex.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX };
    dstLoc.SubresourceIndex = 0;
    list->CopyTextureRegion(&dstLoc, 0, 0, 0, &srcLoc, nullptr);
    Transition(list, inTex.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    for (uint32_t i = 0; i < kUNetSteps; ++i)
    {
        list->CopyResource(wBuf[i].Get(), wUp[i].Get());
        list->CopyResource(sBuf[i].Get(), sUp[i].Get());
        list->CopyResource(bBuf[i].Get(), bUp[i].Get());
        Transition(list, wBuf[i].Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        Transition(list, sBuf[i].Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        Transition(list, bBuf[i].Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    }

    // Repack all 12 layers' weights & scale/bias on GPU
    for (uint32_t i = 0; i < kUNetSteps; ++i)
    {
        const auto& d = kUNetDefs[i];
        const UINT p1 = 40u + i * 3u;
        const uint32_t dwords = uint32_t(d.cout) * 9u * uint32_t(d.cin) / 4u;

        list->SetComputeRootSignature(kRepackW.rs.Get());
        list->SetPipelineState(kRepackW.pso.Get());
        const uint32_t kw[4] = { dwords, d.cout, d.cin, 0 };
        list->SetComputeRoot32BitConstants(0, 4, kw, 0);
        list->SetComputeRootDescriptorTable(1, gpuH(p1 + 0));
        list->SetComputeRootDescriptorTable(2, gpuH(p1 + 0));
        list->SetComputeRootUnorderedAccessView(3, repackedW[i]->GetGPUVirtualAddress());
        list->Dispatch((dwords + 63u) / 64u, 1, 1);

        list->SetComputeRootSignature(kRepackP.rs.Get());
        list->SetPipelineState(kRepackP.pso.Get());
        const uint32_t kp[4] = { 2u * d.cout, d.cout, 0, 0 };
        list->SetComputeRoot32BitConstants(0, 4, kp, 0);
        list->SetComputeRootDescriptorTable(1, gpuH(p1 + 1));
        list->SetComputeRootDescriptorTable(2, gpuH(p1 + 2));
        list->SetComputeRootUnorderedAccessView(3, repackedP[i]->GetGPUVirtualAddress());
        list->Dispatch((2u * d.cout + 63u) / 64u, 1, 1);

        Transition(list, repackedW[i].Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        Transition(list, repackedP[i].Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    }

    if (!SubmitAndWait(queue, list, fence, ev, fenceVal)) return false;

    auto recordRefChain = [&](ID3D12GraphicsCommandList* cl) {
        for (uint32_t i = 0; i < kUNetSteps; ++i)
        {
            const auto& d = kUNetDefs[i];
            cl->SetComputeRootSignature((d.family == 1) ? dot4RsDec.Get() : dot4RsPool.Get());
            cl->SetPipelineState(dot4Psos[i].Get());
            cl->SetComputeRootDescriptorTable(0, gpuH(i * 3u));
            cl->SetComputeRootDescriptorTable(1, gpuH(40u + i * 3u));
            const uint32_t c0[4] = { outW[i], outH[i], 0u, 0u };
            cl->SetComputeRoot32BitConstants(2, 4, c0, 0);
            const uint32_t gx = (outW[i] + d.tileW - 1u) / d.tileW;
            const uint32_t gy = (outH[i] + d.tileH - 1u) / d.tileH;
            cl->Dispatch(gx, gy, d.gridZ);
            if (i + 1 < kUNetSteps)
                Transition(cl, refMid[i].Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            else
                UavBarrier(cl);
        }
    };

    auto recordPerLayerChain = [&](ID3D12GraphicsCommandList* cl) {
        for (uint32_t i = 0; i < kUNetSteps; ++i)
        {
            const auto& d = kUNetDefs[i];
            cl->SetComputeRootSignature(perLayerKernels[i].rs.Get());
            cl->SetPipelineState(perLayerKernels[i].pso.Get());
            cl->SetComputeRootDescriptorTable(0, gpuH(i * 3u));
            cl->SetComputeRootDescriptorTable(1, gpuH(40u + i * 3u));
            const uint32_t c0[4] = { outW[i], outH[i], 0u, 0u };
            cl->SetComputeRoot32BitConstants(2, 4, c0, 0);
            if (!isLinAlg)
            {
                cl->SetComputeRootUnorderedAccessView(3, magicBuf->GetGPUVirtualAddress());
                const uint32_t stockBounds[2] = { outW[i], outH[i] };
                cl->SetComputeRoot32BitConstants(4, 2, stockBounds, 0);
            }
            const uint32_t gx = (outW[i] + d.tileW - 1u) / d.tileW;
            const uint32_t gy = (outH[i] + d.tileH - 1u) / d.tileH;
            cl->Dispatch(gx, gy, d.gridZ);
            if (i + 1 < kUNetSteps)
                Transition(cl, refMid[i].Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            else
                UavBarrier(cl);
        }
    };

    auto recordCandChain = [&](ID3D12GraphicsCommandList* cl) {
        if (gThroughBuffers)
        {
            const PrivateTensor& in = reduced[0];
            cl->SetComputeRootSignature(kDown.rs.Get());
            cl->SetPipelineState(kDown.pso.Get());
            const uint32_t kd[12] = { W, H, W, H, in.padded, in.rows };
            cl->SetComputeRoot32BitConstants(0, 12, kd, 0);
            cl->SetComputeRootUnorderedAccessView(1, in.buf->GetGPUVirtualAddress());
            cl->SetComputeRootUnorderedAccessView(2, reduced[1].buf->GetGPUVirtualAddress());
            cl->SetComputeRootUnorderedAccessView(3, magicBuf->GetGPUVirtualAddress());
            cl->SetComputeRootDescriptorTable(4, gpuH(80));
            cl->Dispatch((in.padded + 7u) / 8u, (in.rows + 7u) / 8u, 1);
            UavBarrier(cl);
        }
        for (uint32_t i = 0; i < kUNetSteps; ++i)
        {
            const auto& d = kUNetDefs[i];
            const auto& v = tiles[i];
            const PrivateTensor* in = i > 0 ? &privT[i - 1] : gThroughBuffers ? &reduced[0] : nullptr;
            const PrivateTensor* skip = d.kind != UNetKind::Up ? nullptr : d.skip >= 0 ? &privT[d.skip] : gThroughBuffers ? &reduced[1] : nullptr;

            if (d.kind == UNetKind::Up && !v.fused)
            {
                const PrivateTensor& up = privUp[i];
                const Kernel& ku = skip ? kUp : kUpTex;
                cl->SetComputeRootSignature(ku.rs.Get());
                cl->SetPipelineState(ku.pso.Get());
                const uint32_t cUp[12] = {
                    up.w, up.h, up.padded, up.rows,
                    in->padded, in->rows,
                    skip ? skip->padded : 0u, skip ? skip->rows : 0u,
                    0u, 0u, 0u, 0u
                };
                cl->SetComputeRoot32BitConstants(0, 12, cUp, 0);
                cl->SetComputeRootUnorderedAccessView(1, in->buf->GetGPUVirtualAddress());
                cl->SetComputeRootUnorderedAccessView(2, (skip ? skip : in)->buf->GetGPUVirtualAddress());
                cl->SetComputeRootUnorderedAccessView(3, up.buf->GetGPUVirtualAddress());
                if (!skip)
                    cl->SetComputeRootDescriptorTable(4, gpuH(80));
                cl->Dispatch(UpPassGroups(up.w, up.h, quadUps), uint32_t(d.cin) / 16u, 1);
                UavBarrier(cl);
                in = &up;
            }

            const bool pool = (d.kind == UNetKind::Pool);
            const bool vertical = pool || v.fused;
            const uint32_t convW = pool ? 2u * outW[i] : outW[i];
            const uint32_t convH = pool ? 2u * outH[i] : outH[i];
            const uint32_t tilesX = (convW + 15u) / 16u;
            const uint32_t unitsX = vertical ? tilesX : (tilesX + v.mt - 1u) / v.mt;
            const uint32_t unitsY = pool ? outH[i] : (vertical ? (convH + v.mt - 1u) / v.mt : convH);
            const PrivateTensor* out = i + 1 < kUNetSteps ? &privT[i] : gThroughBuffers ? &reduced[2] : nullptr;
            const uint32_t kc[12] = {
                convW, convH, out ? out->padded : 0u, unitsX,
                in ? in->rows : 0u, in ? in->padded : 0u,
                outW[i], outH[i], out ? out->rows : 0u, unitsY,
                skip ? skip->padded : 0u, skip ? skip->rows : 0u
            };
            const Kernel& k = i == 0 && gThroughBuffers ? kFirst : unetKernels.at(v.file);
            cl->SetComputeRootSignature(k.rs.Get());
            cl->SetPipelineState(k.pso.Get());
            cl->SetComputeRoot32BitConstants(0, 12, kc, 0);
            cl->SetComputeRootUnorderedAccessView(1, (in ? in->buf : magicBuf)->GetGPUVirtualAddress());
            cl->SetComputeRootShaderResourceView(2, repackedW[i]->GetGPUVirtualAddress());
            cl->SetComputeRootShaderResourceView(3, repackedP[i]->GetGPUVirtualAddress());
            cl->SetComputeRootShaderResourceView(4, repackedP[i]->GetGPUVirtualAddress() + uint64_t(d.cout) * 4ull);
            cl->SetComputeRootUnorderedAccessView(5, (out ? out->buf : magicBuf)->GetGPUVirtualAddress());

            UINT slot = 6;
            if ((i == 0 && !gThroughBuffers) || (v.fused && !skip))
                cl->SetComputeRootDescriptorTable(slot++, gpuH(80));
            else if (v.fused)
                cl->SetComputeRootUnorderedAccessView(slot++, skip->buf->GetGPUVirtualAddress());
            if (!out)
                cl->SetComputeRootDescriptorTable(slot++, gpuH(81));
            if (!isLinAlg)
                cl->SetComputeRootUnorderedAccessView(slot++, magicBuf->GetGPUVirtualAddress());

            cl->Dispatch((unitsX * unitsY + v.waves - 1u) / v.waves, uint32_t(d.cout) / 16u / v.nt, 1);
            UavBarrier(cl);
        }
        if (gThroughBuffers)
        {
            const PrivateTensor& made = reduced[2];
            const auto params = repackedP[kUNetSteps - 1]->GetGPUVirtualAddress();
            cl->SetComputeRootSignature(kUpscale.rs.Get());
            cl->SetPipelineState(kUpscale.pso.Get());
            const uint32_t ku[12] = { W, H, made.w, made.h, made.padded, made.rows, std::bit_cast<uint32_t>(1.0f), std::bit_cast<uint32_t>(1.0f) };
            cl->SetComputeRoot32BitConstants(0, 12, ku, 0);
            cl->SetComputeRootUnorderedAccessView(1, made.buf->GetGPUVirtualAddress());
            cl->SetComputeRootShaderResourceView(2, repackedW[kUNetSteps - 1]->GetGPUVirtualAddress());
            cl->SetComputeRootShaderResourceView(3, params);
            cl->SetComputeRootShaderResourceView(4, params);
            cl->SetComputeRootUnorderedAccessView(5, magicBuf->GetGPUVirtualAddress());
            cl->SetComputeRootDescriptorTable(6, gpuH(81));
            cl->Dispatch((W + 7u) / 8u, (H + 7u) / 8u, 1);
            UavBarrier(cl);
        }
    };

    // --cpu-reference: the layers' outputs from ReferenceStep in the textures the dot4 layers would have written
    ComPtr<ID3D12Resource> cpuUpload[kUNetSteps];
    auto recordCpuReference = [&](ID3D12GraphicsCommandList* cl) -> bool {
        std::vector<int8_t> image(size_t(W) * H * 16), steps[kUNetSteps];
        uint8_t* src = nullptr;
        inUpload->Map(0, nullptr, reinterpret_cast<void**>(&src));
        for (uint32_t y = 0; y < H; ++y)
            std::memcpy(&image[size_t(y) * W * 16], src + inFp.Offset + size_t(y) * inFp.Footprint.RowPitch, size_t(W) * 16);
        inUpload->Unmap(0, nullptr);
        for (uint32_t i = 0; i < kUNetSteps; ++i)
        {
            const auto& d = kUNetDefs[i];
            uint8_t *w = nullptr, *s = nullptr, *b = nullptr;
            wUp[i]->Map(0, nullptr, reinterpret_cast<void**>(&w));
            sUp[i]->Map(0, nullptr, reinterpret_cast<void**>(&s));
            bUp[i]->Map(0, nullptr, reinterpret_cast<void**>(&b));
            const bool up = d.kind == UNetKind::Up;
            steps[i] = ReferenceStep(d, i ? steps[i - 1] : image, i ? outW[i - 1] : W, i ? outH[i - 1] : H,
                                     !up ? nullptr : d.skip < 0 ? &image : &steps[d.skip], !up || d.skip < 0 ? W : outW[d.skip],
                                     outW[i], outH[i], w, reinterpret_cast<const float*>(s), reinterpret_cast<const float*>(b), i == 0);
            wUp[i]->Unmap(0, nullptr);
            sUp[i]->Unmap(0, nullptr);
            bUp[i]->Unmap(0, nullptr);

            const bool last = i + 1 == kUNetSteps;
            ID3D12Resource* const to = last ? refOutTex.Get() : refMid[i].Get();
            const auto desc = to->GetDesc();
            const uint32_t slices = d.cout / 16u;
            std::vector<D3D12_PLACED_SUBRESOURCE_FOOTPRINT> fps(slices);
            UINT64 total = 0;
            dev->GetCopyableFootprints(&desc, 0, slices, 0, fps.data(), nullptr, nullptr, &total);
            if (!CreateBuffer(dev, total, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, cpuUpload[i]))
                return false;
            uint8_t* dst = nullptr;
            cpuUpload[i]->Map(0, nullptr, reinterpret_cast<void**>(&dst));
            for (uint32_t sl = 0; sl < slices; ++sl)
                for (uint32_t y = 0; y < outH[i]; ++y)
                    for (uint32_t x = 0; x < outW[i]; ++x)
                        std::memcpy(dst + fps[sl].Offset + size_t(y) * fps[sl].Footprint.RowPitch + size_t(x) * 16,
                                    &steps[i][(size_t(y) * outW[i] + x) * d.cout + sl * 16], 16);
            cpuUpload[i]->Unmap(0, nullptr);
            Transition(cl, to, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
            for (uint32_t sl = 0; sl < slices; ++sl)
            {
                D3D12_TEXTURE_COPY_LOCATION from{ cpuUpload[i].Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT };
                from.PlacedFootprint = fps[sl];
                D3D12_TEXTURE_COPY_LOCATION at{ to, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX };
                at.SubresourceIndex = sl;
                cl->CopyTextureRegion(&at, 0, 0, 0, &from, nullptr);
            }
            Transition(cl, to, D3D12_RESOURCE_STATE_COPY_DEST, last ? D3D12_RESOURCE_STATE_UNORDERED_ACCESS : D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        }
        return true;
    };

    // 6. Execute Reference Chain + Candidate Chain and read back outputs
    alloc->Reset();
    list->Reset(alloc, nullptr);
    list->SetDescriptorHeaps(1, heaps);
    if (!gCpuReference)
        recordRefChain(list);
    else if (!recordCpuReference(list))
        return false;

    // v17r54 negative control: perturb step 0 center tap (tap 4 of 3x3 conv) int8 weights by +16
    // for the candidate chain only (reference already ran on clean weights), then re-repack layer 0.
    ComPtr<ID3D12Resource> wUpNeg0;
    if (negativeControl)
    {
        const auto& d0 = kUNetDefs[0];
        const uint64_t wBytes0 = uint64_t(d0.cout) * 9ull * uint64_t(d0.cin);
        if (!CreateBuffer(dev, wBytes0, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, wUpNeg0))
            return false;
        uint8_t* src0 = nullptr;
        uint8_t* dst0 = nullptr;
        wUp[0]->Map(0, nullptr, reinterpret_cast<void**>(&src0));
        wUpNeg0->Map(0, nullptr, reinterpret_cast<void**>(&dst0));
        std::memcpy(dst0, src0, static_cast<size_t>(wBytes0));
        for (uint32_t oc = 0; oc < d0.cout; ++oc)
        {
            const uint64_t idx = (uint64_t(oc) * 9ull + 4ull) * uint64_t(d0.cin);
            const int v = static_cast<int>(static_cast<int8_t>(dst0[idx])) + 16;
            dst0[idx] = static_cast<uint8_t>(static_cast<int8_t>(std::clamp(v, -128, 127)));
        }
        wUp[0]->Unmap(0, nullptr);
        wUpNeg0->Unmap(0, nullptr);

        Transition(list, wBuf[0].Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST);
        list->CopyResource(wBuf[0].Get(), wUpNeg0.Get());
        Transition(list, wBuf[0].Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

        const uint32_t dwords0 = uint32_t(d0.cout) * 9u * uint32_t(d0.cin) / 4u;
        const uint32_t kw0[4] = { dwords0, d0.cout, d0.cin, 0 };
        list->SetComputeRootSignature(kRepackW.rs.Get());
        list->SetPipelineState(kRepackW.pso.Get());
        list->SetComputeRoot32BitConstants(0, 4, kw0, 0);
        list->SetComputeRootDescriptorTable(1, gpuH(40u));
        list->SetComputeRootDescriptorTable(2, gpuH(40u));
        list->SetComputeRootUnorderedAccessView(3, repackedW[0]->GetGPUVirtualAddress());
        list->Dispatch((dwords0 + 63u) / 64u, 1, 1);
        UavBarrier(list);
    }

    recordCandChain(list);

    Transition(list, refOutTex.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    Transition(list, candOutTex.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    D3D12_TEXTURE_COPY_LOCATION refSrc{ refOutTex.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX };
    D3D12_TEXTURE_COPY_LOCATION refDst{ refReadback.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT };
    refDst.PlacedFootprint = inFp;
    list->CopyTextureRegion(&refDst, 0, 0, 0, &refSrc, nullptr);

    D3D12_TEXTURE_COPY_LOCATION candSrc{ candOutTex.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX };
    D3D12_TEXTURE_COPY_LOCATION candDst{ candReadback.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT };
    candDst.PlacedFootprint = inFp;
    list->CopyTextureRegion(&candDst, 0, 0, 0, &candSrc, nullptr);

    if (!SubmitAndWait(queue, list, fence, ev, fenceVal)) return false;

    // 7. Byte-for-byte comparison
    const uint8_t* refBytes = nullptr;
    const uint8_t* candBytes = nullptr;
    refReadback->Map(0, nullptr, reinterpret_cast<void**>(const_cast<uint8_t**>(&refBytes)));
    candReadback->Map(0, nullptr, reinterpret_cast<void**>(const_cast<uint8_t**>(&candBytes)));

    uint64_t totalBytes = uint64_t(W) * uint64_t(H) * 16ull;
    uint64_t mismatches = 0;
    uint64_t clampedRef = 0;
    int maxAbsDiff = 0;
    int printed = 0;
    for (uint32_t y = 0; y < H; ++y)
    {
        const uint8_t* rr = refBytes + inFp.Offset + size_t(y) * inFp.Footprint.RowPitch;
        const uint8_t* cr = candBytes + inFp.Offset + size_t(y) * inFp.Footprint.RowPitch;
        for (uint32_t x = 0; x < W; ++x)
        {
            for (uint32_t c = 0; c < 16; ++c)
            {
                const int8_t rv = static_cast<int8_t>(rr[x * 16u + c]);
                const int8_t cv = static_cast<int8_t>(cr[x * 16u + c]);
                if (rv == 127 || rv <= -127)
                    ++clampedRef;
                if (rv != cv)
                {
                    ++mismatches;
                    const int d = std::abs(int(rv) - int(cv));
                    if (d > maxAbsDiff) maxAbsDiff = d;
                    if (!negativeControl && printed < 5)
                    {
                        std::printf("  mismatch (%u,%u,ch=%u): ref=%d got=%d\n", x, y, c, int(rv), int(cv));
                        ++printed;
                    }
                }
            }
        }
    }
    refReadback->Unmap(0, nullptr);
    candReadback->Unmap(0, nullptr);

    const double clampPct = totalBytes > 0 ? (100.0 * double(clampedRef) / double(totalBytes)) : 0.0;
    const double diffPct = totalBytes > 0 ? (100.0 * double(mismatches) / double(totalBytes)) : 0.0;
    const char* dsTag = quadUps ? "quads" : smallDataset ? "small" : "full";

    if (negativeControl)
    {
        const bool negPass = (mismatches * 100ull > totalBytes); // require > 1.0% bytes differ
        std::printf("NEG_CTRL  %-6s (%4ux%-4u) dataset=%-5s %s  %llu / %llu bytes differ (%.2f%%, max_abs=%d, clamped_127=%.2f%%)\n",
            rc.name.c_str(), W, H, dsTag, negPass ? "PASS" : "FAIL (<=1% diff!)",
            static_cast<unsigned long long>(mismatches), static_cast<unsigned long long>(totalBytes),
            diffPct, maxAbsDiff, clampPct);
        return negPass;
    }

    if (mismatches == 0)
    {
        std::printf("EXACT     %-6s (%4ux%-4u) dataset=%-5s backend=%-16s  0 / %llu bytes differ (clamped_127=%.2f%%)\n",
            rc.name.c_str(), W, H, dsTag, backend.c_str(), static_cast<unsigned long long>(totalBytes), clampPct);
    }
    else
    {
        std::printf("MISMATCH  %-6s (%4ux%-4u) dataset=%-5s backend=%-16s  %llu / %llu bytes differ (%.2f%%, max_abs=%d, clamped_127=%.2f%%)\n",
            rc.name.c_str(), W, H, dsTag, backend.c_str(),
            static_cast<unsigned long long>(mismatches), static_cast<unsigned long long>(totalBytes),
            diffPct, maxAbsDiff, clampPct);
    }
    if (clampPct > 50.0)
    {
        std::printf("  [WARN] High +-127 output saturation (%.2f%% > 50%%) on %s/%s; check small-value dataset carefully!\n",
            clampPct, rc.name.c_str(), dsTag);
    }

    // 7b. Optional per-step intermediate tensor comparison (--dump-step <0..11|all>)
    if (dumpStep == -2 || (dumpStep >= 0 && dumpStep < int(kUNetSteps)))
    {
        const uint32_t sBegin = (dumpStep == -2) ? 0u : static_cast<uint32_t>(dumpStep);
        const uint32_t sEnd   = (dumpStep == -2) ? kUNetSteps : (sBegin + 1u);
        for (uint32_t s = sBegin; s < sEnd; ++s)
        {
            const auto& d = kUNetDefs[s];
            const uint32_t sw = outW[s];
            const uint32_t sh = outH[s];
            const uint32_t slices = d.cout / 16u;
            const uint64_t stepTotalBytes = uint64_t(sw) * uint64_t(sh) * uint64_t(d.cout);

            if (s + 1u == kUNetSteps)
            {
                if (mismatches == 0)
                    std::printf("  STEP %2u (%-8s %3u->%3u %4ux%-4u): EXACT (0 / %llu bytes)\n",
                        s, d.program, d.cin, d.cout, sw, sh, static_cast<unsigned long long>(stepTotalBytes));
                else
                    std::printf("  STEP %2u (%-8s %3u->%3u %4ux%-4u): MISMATCH %llu / %llu bytes (max_abs=%d)\n",
                        s, d.program, d.cin, d.cout, sw, sh,
                        static_cast<unsigned long long>(mismatches),
                        static_cast<unsigned long long>(stepTotalBytes), maxAbsDiff);
                continue;
            }

            const auto refDesc = refMid[s]->GetDesc();
            std::vector<D3D12_PLACED_SUBRESOURCE_FOOTPRINT> fps(slices);
            std::vector<UINT> nRows(slices);
            std::vector<UINT64> rowSz(slices);
            UINT64 refTotal = 0;
            dev->GetCopyableFootprints(&refDesc, 0, slices, 0, fps.data(), nRows.data(), rowSz.data(), &refTotal);

            const uint64_t candBytes = privT[s].buf->GetDesc().Width;
            ComPtr<ID3D12Resource> refStepRb, candStepRb;
            if (!CreateBuffer(dev, refTotal, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, refStepRb) ||
                !CreateBuffer(dev, candBytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, candStepRb))
            {
                std::fprintf(stderr, "ERROR: readback buffer allocation failed for step %u\n", s);
                return false;
            }

            alloc->Reset();
            list->Reset(alloc, nullptr);
            Transition(list, refMid[s].Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_SOURCE);
            for (uint32_t sl = 0; sl < slices; ++sl)
            {
                D3D12_TEXTURE_COPY_LOCATION srcL{ refMid[s].Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX };
                srcL.SubresourceIndex = sl;
                D3D12_TEXTURE_COPY_LOCATION dstL{ refStepRb.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT };
                dstL.PlacedFootprint = fps[sl];
                list->CopyTextureRegion(&dstL, 0, 0, 0, &srcL, nullptr);
            }
            Transition(list, refMid[s].Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

            // privT[s].buf decays to COMMON across ExecuteCommandLists; CopyResource implicitly promotes COMMON -> COPY_SOURCE.
            list->CopyResource(candStepRb.Get(), privT[s].buf.Get());

            if (!SubmitAndWait(queue, list, fence, ev, fenceVal))
            {
                std::fprintf(stderr, "ERROR: GPU readback failed for step %u\n", s);
                return false;
            }

            const uint8_t* rPtr = nullptr;
            const uint8_t* cPtr = nullptr;
            refStepRb->Map(0, nullptr, reinterpret_cast<void**>(const_cast<uint8_t**>(&rPtr)));
            candStepRb->Map(0, nullptr, reinterpret_cast<void**>(const_cast<uint8_t**>(&cPtr)));

            uint64_t stepMis = 0;
            int stepMaxDiff = 0;
            int stepPrinted = 0;
            for (uint32_t cb = 0; cb < slices; ++cb)
            {
                for (uint32_t y = 0; y < sh; ++y)
                {
                    const uint8_t* rr = rPtr + fps[cb].Offset + size_t(y) * fps[cb].Footprint.RowPitch;
                    const uint64_t rowBase = (uint64_t(cb) * uint64_t(privT[s].rows) + uint64_t(y + 1u)) * uint64_t(privT[s].padded);
                    for (uint32_t x = 0; x < sw; ++x)
                    {
                        const uint8_t* cr = cPtr + (rowBase + uint64_t(x + 1u)) * 16ull;
                        for (uint32_t c = 0; c < 16u; ++c)
                        {
                            const int8_t rv = static_cast<int8_t>(rr[x * 16u + c]);
                            const int8_t cv = static_cast<int8_t>(cr[c]);
                            if (rv != cv)
                            {
                                ++stepMis;
                                const int diff = std::abs(int(rv) - int(cv));
                                if (diff > stepMaxDiff) stepMaxDiff = diff;
                                if (stepPrinted < 5)
                                {
                                    std::printf("    step %2u mismatch (%u,%u,ch=%u): ref=%d got=%d\n",
                                        s, x, y, cb * 16u + c, int(rv), int(cv));
                                    ++stepPrinted;
                                }
                            }
                        }
                    }
                }
            }
            refStepRb->Unmap(0, nullptr);
            candStepRb->Unmap(0, nullptr);

            if (stepMis == 0)
                std::printf("  STEP %2u (%-8s %3u->%3u %4ux%-4u): EXACT (0 / %llu bytes)\n",
                    s, d.program, d.cin, d.cout, sw, sh, static_cast<unsigned long long>(stepTotalBytes));
            else
                std::printf("  STEP %2u (%-8s %3u->%3u %4ux%-4u): MISMATCH %llu / %llu bytes (max_abs=%d)\n",
                    s, d.program, d.cin, d.cout, sw, sh,
                    static_cast<unsigned long long>(stepMis),
                    static_cast<unsigned long long>(stepTotalBytes), stepMaxDiff);
        }
    }

    // 8. Optional GPU timestamp benchmark (dot4 vs per_layer vs unet_chain)
    if (runBench && mismatches == 0 && tickToMs > 0.0)
    {
        constexpr uint32_t kWarmup = 16;
        constexpr uint32_t kIters = 64;
        D3D12_QUERY_HEAP_DESC qd{ D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 6, 0 };
        ComPtr<ID3D12QueryHeap> qHeap;
        ComPtr<ID3D12Resource> qBuf;
        if (SUCCEEDED(dev->CreateQueryHeap(&qd, IID_PPV_ARGS(&qHeap))) &&
            CreateBuffer(dev, 48, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, qBuf))
        {
            alloc->Reset();
            list->Reset(alloc, nullptr);
            list->SetDescriptorHeaps(1, heaps);
            Transition(list, refOutTex.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            Transition(list, candOutTex.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

            for (uint32_t it = 0; it < kWarmup; ++it)
            {
                for (uint32_t i = 0; i + 1 < kUNetSteps; ++i)
                    Transition(list, refMid[i].Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                recordRefChain(list);
                if (hasPerLayer)
                {
                    for (uint32_t i = 0; i + 1 < kUNetSteps; ++i)
                        Transition(list, refMid[i].Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                    recordPerLayerChain(list);
                }
                recordCandChain(list);
            }

            list->EndQuery(qHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
            for (uint32_t it = 0; it < kIters; ++it)
            {
                for (uint32_t i = 0; i + 1 < kUNetSteps; ++i)
                    Transition(list, refMid[i].Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                recordRefChain(list);
            }
            list->EndQuery(qHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);

            list->EndQuery(qHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 2);
            if (hasPerLayer)
            {
                for (uint32_t it = 0; it < kIters; ++it)
                {
                    for (uint32_t i = 0; i + 1 < kUNetSteps; ++i)
                        Transition(list, refMid[i].Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                    recordPerLayerChain(list);
                }
            }
            list->EndQuery(qHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 3);

            list->EndQuery(qHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 4);
            for (uint32_t it = 0; it < kIters; ++it)
                recordCandChain(list);
            list->EndQuery(qHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 5);

            list->ResolveQueryData(qHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 6, qBuf.Get(), 0);
            if (SubmitAndWait(queue, list, fence, ev, fenceVal))
            {
                const uint64_t* ts = nullptr;
                qBuf->Map(0, nullptr, reinterpret_cast<void**>(const_cast<uint64_t**>(&ts)));
                const double dot4Ms = double(ts[1] - ts[0]) * tickToMs / double(kIters);
                const double perLayerMs = hasPerLayer ? (double(ts[3] - ts[2]) * tickToMs / double(kIters)) : 0.0;
                const double chainMs = double(ts[5] - ts[4]) * tickToMs / double(kIters);
                qBuf->Unmap(0, nullptr);
                if (hasPerLayer)
                {
                    std::printf("  BENCH   %-6s  dot4=%.3f ms  per_layer(%s)=%.3f ms  unet_chain(%s)=%.3f ms  vs_dot4=%.2fx  vs_per_layer=%.2fx\n",
                        rc.name.c_str(), dot4Ms, backend.c_str(), perLayerMs, backend.c_str(), chainMs,
                        chainMs > 0.0 ? (dot4Ms / chainMs) : 0.0,
                        chainMs > 0.0 ? (perLayerMs / chainMs) : 0.0);
                }
                else
                {
                    std::printf("  BENCH   %-6s  dot4=%.3f ms  unet_chain(%s)=%.3f ms  speedup=%.2fx\n",
                        rc.name.c_str(), dot4Ms, backend.c_str(), chainMs, chainMs > 0.0 ? (dot4Ms / chainMs) : 0.0);
                }
            }
        }
    }

    return mismatches == 0;
}

} // namespace

int main(int argc, char** argv)
{
    std::string verifyChain = "unet";
    std::string backend = "auto";
    std::string resArg = "all";
    std::filesystem::path wmmaDir = "xefg_mfg_programs\\wmma";
    bool runBench = false;
    int dumpStep = -1; // -1 = off, -2 = all (0..11), 0..11 = single step

    for (int i = 1; i < argc; ++i)
    {
        std::string a = argv[i];
        if (a == "--verify-chain" && i + 1 < argc) verifyChain = argv[++i];
        else if (a == "--backend" && i + 1 < argc) backend = argv[++i];
        else if (a == "--res" && i + 1 < argc) resArg = argv[++i];
        else if (a == "--wmma-dir" && i + 1 < argc) wmmaDir = argv[++i];
        else if (a == "--bench") runBench = true;
        else if (a == "--cpu-reference") gCpuReference = true;
        else if (a == "--through-buffers") gThroughBuffers = true;
        else if (a == "--class" && i + 1 < argc)
        {
            const std::string cs = argv[++i];
            if (cs != "0" && cs != "1" && cs != "2")
            {
                std::fprintf(stderr, "ERROR: invalid --class '%s' (expected 0..2)\n", cs.c_str());
                return 2;
            }
            gSizeClass = cs[0] - '0';
        }
        else if (a == "--dump-step" && i + 1 < argc)
        {
            std::string ds = argv[++i];
            if (ds == "all" || ds == "ALL")
            {
                dumpStep = -2;
            }
            else
            {
                char* endp = nullptr;
                long v = std::strtol(ds.c_str(), &endp, 10);
                if (!endp || *endp != '\0' || v < 0 || v >= long(kUNetSteps))
                {
                    std::fprintf(stderr, "ERROR: invalid --dump-step '%s' (expected 0..11 or all)\n", ds.c_str());
                    return 2;
                }
                dumpStep = static_cast<int>(v);
            }
        }
        else if (a == "--help" || a == "-h")
        {
            std::printf("Usage: xefg_unet_chain_verify --verify-chain unet [--backend auto|amd_ext|amd_ext_early|amd_ext_rdna3|linalg|<one>_emu] [--res all|1080p|1440p|4k|WxH] [--class 0..2] [--cpu-reference] [--through-buffers] [--wmma-dir <dir>] [--dump-step 0..11|all] [--bench]\n");
            return 0;
        }
    }

    if (verifyChain != "unet")
    {
        std::fprintf(stderr, "ERROR: only '--verify-chain unet' is supported (Flow chain intentionally omitted until dispatch graph dump).\n");
        return 2;
    }

    ComPtr<IDXGIFactory6> factory;
    if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory)))) return 1;
    ComPtr<IDXGIAdapter1> adapter;
    if (FAILED(factory->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&adapter)))) return 1;

    DXGI_ADAPTER_DESC1 desc{};
    adapter->GetDesc1(&desc);
    char gpuName[128]{};
    WideCharToMultiByte(CP_UTF8, 0, desc.Description, -1, gpuName, sizeof(gpuName), nullptr, nullptr);
    std::printf("Adapter: %s (vendor=0x%04X device=0x%04X)\n", gpuName, desc.VendorId, desc.DeviceId);

    ComPtr<ID3D12Device> dev;
    if (FAILED(d3d12dyn::CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&dev)))) return 1;

    D3D12_COMMAND_QUEUE_DESC qd{ D3D12_COMMAND_LIST_TYPE_DIRECT };
    ComPtr<ID3D12CommandQueue> queue;
    ComPtr<ID3D12CommandAllocator> alloc;
    ComPtr<ID3D12GraphicsCommandList> list;
    ComPtr<ID3D12Fence> fence;
    HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (FAILED(dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue))) ||
        FAILED(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&alloc))) ||
        FAILED(dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc.Get(), nullptr, IID_PPV_ARGS(&list))) ||
        FAILED(dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence))) || !ev)
        return 1;
    list->Close();
    uint64_t fenceVal = 0;

    UINT64 freq = 0;
    queue->GetTimestampFrequency(&freq);
    const double tickToMs = (freq > 0) ? (1000.0 / double(freq)) : 0.0;

    if (backend != "linalg" && !backend.ends_with("_emu"))
    {
        if (!EnableAmdIntrinsics(dev.Get()))
        {
            std::fprintf(stderr, "ERROR: AMD driver extension (amdxc64.dll) Wave Matrix intrinsics unavailable on this device.\n");
            return 1;
        }
    }

    if (gThroughBuffers && backend == "linalg")
    {
        std::fprintf(stderr, "ERROR: --through-buffers isn't there for linalg\n");
        return 2;
    }

    const bool autoBackend = backend == "auto";
    if (autoBackend)
    {
        const auto chainRoot = wmmaDir / "unet_chain";
        const int m4 = RunSelfTest(dev.Get(), queue.Get(), alloc.Get(), list.Get(), fence.Get(), ev, fenceVal,
                                   chainRoot / "WaveMatrixSelfTest_rdna4.dxil");
        const int m3 = (m4 == 256) ? -1 : RunSelfTest(dev.Get(), queue.Get(), alloc.Get(), list.Get(), fence.Get(), ev, fenceVal,
                                                      chainRoot / "WaveMatrixSelfTest_rdna3.dxil");
        std::printf("WaveMatrix self-test: rdna4=%d/256 rdna3=%d/256\n", m4, m3);
        if (m4 == 256) backend = "amd_ext";
        else if (m3 == 256) backend = "amd_ext_rdna3";
        else
        {
            std::fprintf(stderr, "ERROR: neither RDNA4 nor RDNA3 WaveMatrix self-test passed 256/256.\n");
            return 1;
        }
    }

    if (gCpuReference && runBench)
    {
        std::fprintf(stderr, "ERROR: --bench times the dot4 layers, which --cpu-reference leaves out\n");
        return 2;
    }

    std::vector<ResCase> cases;
    if (resArg == "all")
        cases = { { "1080p", 960, 540 }, { "1440p", 1280, 720 }, { "4K", 1920, 1080 } };
    else if (resArg == "1080p")
        cases = { { "1080p", 960, 540 } };
    else if (resArg == "1440p")
        cases = { { "1440p", 1280, 720 } };
    else if (resArg == "4k" || resArg == "4K")
        cases = { { "4K", 1920, 1080 } };
    else
    {
        uint32_t cw = 0, ch = 0;
        const size_t xPos = resArg.find_first_of("xX");
        if (xPos != std::string::npos && xPos > 0 && xPos + 1 < resArg.size())
        {
            cw = static_cast<uint32_t>(std::strtoul(resArg.c_str(), nullptr, 10));
            ch = static_cast<uint32_t>(std::strtoul(resArg.c_str() + xPos + 1, nullptr, 10));
        }
        if (cw > 0 && ch > 0)
            cases = { { resArg, cw, ch } };
        else
        {
            std::fprintf(stderr, "ERROR: invalid --res '%s'\n", resArg.c_str());
            return 2;
        }
    }

    // RDNA 4 has two sets of the same kernels: both are checked, and timed in the order A B B A
    const bool both = autoBackend && backend == "amd_ext" && std::filesystem::exists(wmmaDir / "unet_chain" / "amd_ext_early" / "unet_chain.tsv");
    const std::vector<std::string> sets = both ? std::vector<std::string>{ "amd_ext", "amd_ext_early" } : std::vector<std::string>{ backend };

    bool allExact = true;
    for (size_t run = 0; run < cases.size() * sets.size(); ++run)
    {
        const size_t ci = run / sets.size();
        const auto& rc = cases[ci];
        const std::string& backend = sets[run % sets.size()];
        if (!VerifyResolution(dev.Get(), queue.Get(), alloc.Get(), list.Get(), fence.Get(), ev, fenceVal,
                              wmmaDir, backend, rc, runBench, dumpStep, tickToMs, /*smallDataset=*/false, /*negativeControl=*/false))
            allExact = false;
        if (!VerifyResolution(dev.Get(), queue.Get(), alloc.Get(), list.Get(), fence.Get(), ev, fenceVal,
                              wmmaDir, backend, rc, /*runBench=*/false, -1, tickToMs, /*smallDataset=*/true, /*negativeControl=*/false))
            allExact = false;
        if (!VerifyResolution(dev.Get(), queue.Get(), alloc.Get(), list.Get(), fence.Get(), ev, fenceVal,
                              wmmaDir, backend, rc, runBench, -1, tickToMs, /*smallDataset=*/false, /*negativeControl=*/false, /*quadUps=*/true))
            allExact = false;
        if (both && runBench && run % sets.size() == 1)
        {
            for (const char* again : { "amd_ext_early", "amd_ext" })
            {
                if (!VerifyResolution(dev.Get(), queue.Get(), alloc.Get(), list.Get(), fence.Get(), ev, fenceVal,
                                      wmmaDir, again, rc, runBench, -1, tickToMs, /*smallDataset=*/false, /*negativeControl=*/false, /*quadUps=*/true))
                    allExact = false;
            }
        }
        if (ci == 0)
        {
            if (!VerifyResolution(dev.Get(), queue.Get(), alloc.Get(), list.Get(), fence.Get(), ev, fenceVal,
                                  wmmaDir, backend, rc, /*runBench=*/false, -1, tickToMs, /*smallDataset=*/true, /*negativeControl=*/true))
                allExact = false;
        }
    }

    CloseHandle(ev);
    std::printf("Result: %s\n", allExact ? "ALL EXACT" : "FAILED");
    return allExact ? 0 : 1;
}
