// SPDX-License-Identifier: MIT
//
// Phase 0 harness: runs the production dot4 override (src/MfgPort/Wmma/xefg_wmma_layers.hlsl, cs_6_6) and the
// Phase 0 SM 6.10 LinAlg kernels (src/MfgPort/Wmma/xefg_linalg_phase0.hlsl, Wave32 + Wave64) on the same
// Intel-style bindings, compares the output textures byte for byte and times all three.
//
// Bindings mirror libxess_fg (src/MfgPort/Cuda/cuda_layers.h): root parameter 0 = table (t0, [t4,] u0),
// 1 = table (t1, t2, t3), 2 = root constants b0 (12 DWORDs for Flow, 4 otherwise).
#pragma once

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>
#include <d3d12.h>
#include <wrl/client.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iterator>
#include <numeric>
#include <string>
#include <vector>

namespace phase0
{
using Microsoft::WRL::ComPtr;

struct LayerDesc
{
    const char* program;
    uint32_t family;   // 1 = UpSkip decoder, 2 = Flow
    uint32_t in;       // IN slices / steps
    uint32_t out;      // LAYER_OUT
    uint32_t tileH;
    uint32_t gridZ;
    uint32_t nt;       // Flow: N tiles of 8 channels per group
    uint32_t scaleDiv; // spatial divisor relative to the render resolution
};

constexpr LayerDesc kPhase0Layers[] = {
    { "3452733",  2, 14, 8, 8,  7, 4, 2 },
    { "3ed03daf", 1, 1,  1, 16, 1, 4, 1 },
};

inline const LayerDesc* FindLayer(const std::string& program)
{
    for (const auto& l : kPhase0Layers)
        if (program == l.program)
            return &l;
    return nullptr;
}

inline std::vector<uint8_t> ReadAll(const std::filesystem::path& p)
{
    std::vector<uint8_t> out;
    FILE* f = nullptr;
    if (_wfopen_s(&f, p.c_str(), L"rb") != 0 || !f)
        return out;
    std::fseek(f, 0, SEEK_END);
    const long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (n > 0)
    {
        out.resize(static_cast<size_t>(n));
        if (std::fread(out.data(), 1, out.size(), f) != out.size())
            out.clear();
    }
    std::fclose(f);
    return out;
}

struct Lcg
{
    uint32_t x;
    uint32_t Next() { x = x * 1664525u + 1013904223u; return x; }
    uint8_t Byte() { return static_cast<uint8_t>(Next() >> 24); }
    int Range(int lo, int hi) { return lo + static_cast<int>((Next() >> 8) % static_cast<uint32_t>(hi - lo + 1)); }
};

struct TexDesc
{
    DXGI_FORMAT format;
    uint32_t bpp;
    uint32_t w, h, slices;
};

class Runner
{
public:
    Runner(ID3D12Device* dev, ID3D12CommandQueue* queue) : dev_(dev), queue_(queue) {}

    bool Init()
    {
        if (FAILED(dev_->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&alloc_))) ||
            FAILED(dev_->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc_.Get(), nullptr, IID_PPV_ARGS(&cmd_))) ||
            FAILED(dev_->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence_))))
            return false;
        ev_ = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        return ev_ != nullptr;
    }

    ~Runner()
    {
        if (ev_)
            CloseHandle(ev_);
    }

    ID3D12GraphicsCommandList* Cmd() { return cmd_.Get(); }

    bool Submit()
    {
        if (FAILED(cmd_->Close()))
            return false;
        ID3D12CommandList* lists[] = { cmd_.Get() };
        queue_->ExecuteCommandLists(1, lists);
        ++fenceVal_;
        queue_->Signal(fence_.Get(), fenceVal_);
        if (fence_->GetCompletedValue() < fenceVal_)
        {
            fence_->SetEventOnCompletion(fenceVal_, ev_);
            WaitForSingleObject(ev_, 120000);
        }
        const bool ok = fence_->GetCompletedValue() >= fenceVal_;
        keepAlive_.clear();
        alloc_->Reset();
        cmd_->Reset(alloc_.Get(), nullptr);
        return ok;
    }

    ComPtr<ID3D12Resource> Buffer(uint64_t bytes, D3D12_HEAP_TYPE type, D3D12_RESOURCE_STATES state,
        D3D12_RESOURCE_FLAGS flags = D3D12_RESOURCE_FLAG_NONE)
    {
        D3D12_HEAP_PROPERTIES hp{};
        hp.Type = type;
        D3D12_RESOURCE_DESC rd{};
        rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        rd.Width = std::max<uint64_t>(256u, (bytes + 255u) & ~255ull);
        rd.Height = 1;
        rd.DepthOrArraySize = 1;
        rd.MipLevels = 1;
        rd.SampleDesc.Count = 1;
        rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        rd.Flags = flags;
        ComPtr<ID3D12Resource> r;
        if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, state, nullptr, IID_PPV_ARGS(&r))))
            return {};
        return r;
    }

    // Default-heap structured buffer filled from host data (left in COMMON; buffers promote implicitly to SRV).
    ComPtr<ID3D12Resource> UploadBuffer(const std::vector<uint8_t>& data)
    {
        auto dst = Buffer(data.size(), D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
        auto up = Buffer(data.size(), D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        if (!dst || !up)
            return {};
        void* p = nullptr;
        if (FAILED(up->Map(0, nullptr, &p)) || !p)
            return {};
        std::memcpy(p, data.data(), data.size());
        up->Unmap(0, nullptr);
        cmd_->CopyBufferRegion(dst.Get(), 0, up.Get(), 0, data.size());
        keepAlive_.push_back(up);
        return dst;
    }

    ComPtr<ID3D12Resource> Texture(const TexDesc& t, bool uav)
    {
        D3D12_HEAP_PROPERTIES hp{};
        hp.Type = D3D12_HEAP_TYPE_DEFAULT;
        D3D12_RESOURCE_DESC rd{};
        rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        rd.Width = t.w;
        rd.Height = t.h;
        rd.DepthOrArraySize = static_cast<UINT16>(t.slices);
        rd.MipLevels = 1;
        rd.Format = t.format;
        rd.SampleDesc.Count = 1;
        rd.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
        rd.Flags = uav ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE;
        ComPtr<ID3D12Resource> r;
        if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&r))))
            return {};
        return r;
    }

    // Copies tightly packed host data (slice-major, row-major) into a texture in COPY_DEST.
    bool UploadTexture(ID3D12Resource* tex, const TexDesc& t, const std::vector<uint8_t>& data)
    {
        const D3D12_RESOURCE_DESC rd = tex->GetDesc();
        std::vector<D3D12_PLACED_SUBRESOURCE_FOOTPRINT> fp(t.slices);
        std::vector<UINT> rows(t.slices);
        std::vector<UINT64> rowBytes(t.slices);
        UINT64 total = 0;
        dev_->GetCopyableFootprints(&rd, 0, t.slices, 0, fp.data(), rows.data(), rowBytes.data(), &total);
        auto up = Buffer(total, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        if (!up)
            return false;
        uint8_t* p = nullptr;
        if (FAILED(up->Map(0, nullptr, reinterpret_cast<void**>(&p))) || !p)
            return false;
        const size_t srcRow = static_cast<size_t>(t.w) * t.bpp;
        for (uint32_t s = 0; s < t.slices; ++s)
            for (uint32_t y = 0; y < t.h; ++y)
                std::memcpy(p + fp[s].Offset + static_cast<size_t>(y) * fp[s].Footprint.RowPitch,
                    data.data() + (static_cast<size_t>(s) * t.h + y) * srcRow, srcRow);
        up->Unmap(0, nullptr);
        for (uint32_t s = 0; s < t.slices; ++s)
        {
            D3D12_TEXTURE_COPY_LOCATION dst{ tex, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {} };
            dst.SubresourceIndex = s;
            D3D12_TEXTURE_COPY_LOCATION src{ up.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {} };
            src.PlacedFootprint = fp[s];
            cmd_->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
        }
        keepAlive_.push_back(up);
        return true;
    }

    // Records a copy of a texture in COPY_SOURCE into a readback buffer; Unpack() after Submit().
    struct Readback
    {
        ComPtr<ID3D12Resource> buf;
        std::vector<D3D12_PLACED_SUBRESOURCE_FOOTPRINT> fp;
    };

    Readback RecordReadback(ID3D12Resource* tex, const TexDesc& t)
    {
        Readback rb;
        const D3D12_RESOURCE_DESC rd = tex->GetDesc();
        rb.fp.resize(t.slices);
        UINT64 total = 0;
        dev_->GetCopyableFootprints(&rd, 0, t.slices, 0, rb.fp.data(), nullptr, nullptr, &total);
        rb.buf = Buffer(total, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        if (!rb.buf)
            return rb;
        for (uint32_t s = 0; s < t.slices; ++s)
        {
            D3D12_TEXTURE_COPY_LOCATION dst{ rb.buf.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {} };
            dst.PlacedFootprint = rb.fp[s];
            D3D12_TEXTURE_COPY_LOCATION src{ tex, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {} };
            src.SubresourceIndex = s;
            cmd_->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
        }
        return rb;
    }

    static std::vector<uint8_t> Unpack(Readback& rb, const TexDesc& t)
    {
        std::vector<uint8_t> out;
        uint8_t* p = nullptr;
        if (!rb.buf || FAILED(rb.buf->Map(0, nullptr, reinterpret_cast<void**>(&p))) || !p)
            return out;
        const size_t row = static_cast<size_t>(t.w) * t.bpp;
        out.resize(row * t.h * t.slices);
        for (uint32_t s = 0; s < t.slices; ++s)
            for (uint32_t y = 0; y < t.h; ++y)
                std::memcpy(out.data() + (static_cast<size_t>(s) * t.h + y) * row,
                    p + rb.fp[s].Offset + static_cast<size_t>(y) * rb.fp[s].Footprint.RowPitch, row);
        D3D12_RANGE empty{ 0, 0 };
        rb.buf->Unmap(0, &empty);
        return out;
    }

    void Transition(ID3D12Resource* r, D3D12_RESOURCE_STATES from, D3D12_RESOURCE_STATES to)
    {
        D3D12_RESOURCE_BARRIER b{};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition.pResource = r;
        b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        b.Transition.StateBefore = from;
        b.Transition.StateAfter = to;
        cmd_->ResourceBarrier(1, &b);
    }

private:
    ID3D12Device* dev_;
    ID3D12CommandQueue* queue_;
    ComPtr<ID3D12CommandAllocator> alloc_;
    ComPtr<ID3D12GraphicsCommandList> cmd_;
    ComPtr<ID3D12Fence> fence_;
    HANDLE ev_ = nullptr;
    uint64_t fenceVal_ = 0;
    std::vector<ComPtr<ID3D12Resource>> keepAlive_;
};

// All resources of one layer instance at a given size.
struct LayerSetup
{
    const LayerDesc* L = nullptr;
    uint32_t W = 0, H = 0;
    TexDesc inDesc{}, skipDesc{}, outDesc{};
    ComPtr<ID3D12Resource> input, skip, output;
    ComPtr<ID3D12Resource> weights, scale, bias;
    uint32_t weightCount = 0, scaleCount = 0;
    uint32_t constants[12]{};
    uint32_t numConstants = 4;
    uint32_t gx = 0, gy = 0, gz = 0;
    ComPtr<ID3D12RootSignature> rootSig;
    ComPtr<ID3D12DescriptorHeap> heap;
    std::vector<uint8_t> outInit;
};

inline bool BuildSetup(ID3D12Device* dev, Runner& run, const LayerDesc& L, uint32_t W, uint32_t H, uint32_t seed, LayerSetup& s)
{
    s.L = &L;
    s.W = W;
    s.H = H;
    Lcg rng{ seed };

    // ---- resources and data ----
    std::vector<uint8_t> inData, skipData, wData, scData, biData;
    if (L.family == 2)
    {
        // Flow: input rows 1..H are read (ys in [1, Hd]); output rows written at y + 1.
        s.inDesc = (L.out == 8) ? TexDesc{ DXGI_FORMAT_R32G32_UINT, 8u, W, H + 2u, 2u * L.in }
                                : TexDesc{ DXGI_FORMAT_R32G32B32A32_UINT, 16u, W, H + 2u, L.in };
        const uint32_t outSlices = (L.out == 8) ? L.gridZ * L.nt : (L.gridZ * L.nt) / 2u;
        s.outDesc = (L.out == 8) ? TexDesc{ DXGI_FORMAT_R32G32_UINT, 8u, W, H + 2u, outSlices }
                                 : TexDesc{ DXGI_FORMAT_R32G32B32A32_UINT, 16u, W, H + 2u, outSlices };
        inData.resize(static_cast<size_t>(s.inDesc.w) * s.inDesc.h * s.inDesc.slices * s.inDesc.bpp);
        for (auto& b : inData) b = rng.Byte();

        const uint32_t channels = L.gridZ * L.nt * 8u;
        const uint32_t zCount = (channels + L.out - 1u) / L.out;
        s.weightCount = zCount * L.in * (L.out / 4u) * 36u + 64u;
        wData.resize(static_cast<size_t>(s.weightCount) * 16u);
        for (auto& b : wData) b = static_cast<uint8_t>(static_cast<int8_t>(rng.Range(-8, 8)));

        s.scaleCount = channels / 4u + 4u;
        scData.resize(static_cast<size_t>(s.scaleCount) * 16u);
        biData.resize(static_cast<size_t>(s.scaleCount) * 16u);
        auto* ib = reinterpret_cast<int32_t*>(scData.data());   // tScale = per-channel integer bias
        auto* ng = reinterpret_cast<int32_t*>(biData.data());   // tBias  = per-channel negative multiplier
        for (uint32_t i = 0; i < s.scaleCount * 4u; ++i)
        {
            ib[i] = rng.Range(-4096, 4096);
            ng[i] = rng.Range(1, 3);
        }

        s.numConstants = 12;
        // cWords[0].zw = input W/H, cWords[1].xy = output W/H, cWords[2].y = posMul, cWords[2].z = sh1 | sh2 << 8
        s.constants[2] = W;
        s.constants[3] = H;
        s.constants[4] = W;
        s.constants[5] = H;
        s.constants[9] = 1u;
        s.constants[10] = 8u | (9u << 8);
        s.gx = (W + 15u) / 16u;
        s.gy = (H + L.tileH - 1u) / L.tileH;
        s.gz = L.gridZ;
    }
    else
    {
        // UpSkip: half-resolution input (2x2 bilinear with skip), full-resolution skip and output.
        s.inDesc = TexDesc{ DXGI_FORMAT_R32G32B32A32_UINT, 16u, W / 2u + 2u, H / 2u + 2u, L.in };
        s.skipDesc = TexDesc{ DXGI_FORMAT_R32G32B32A32_UINT, 16u, W, H, L.in };
        s.outDesc = TexDesc{ DXGI_FORMAT_R32G32B32A32_UINT, 16u, W, H, L.out };
        inData.resize(static_cast<size_t>(s.inDesc.w) * s.inDesc.h * s.inDesc.slices * 16u);
        skipData.resize(static_cast<size_t>(s.skipDesc.w) * s.skipDesc.h * s.skipDesc.slices * 16u);
        for (auto& b : inData) b = rng.Byte();
        for (auto& b : skipData) b = rng.Byte();

        s.weightCount = L.out * L.in * 144u;
        wData.resize(static_cast<size_t>(s.weightCount) * 16u);
        for (auto& b : wData) b = static_cast<uint8_t>(static_cast<int8_t>(rng.Range(-8, 8)));

        // Dyadic scale/bias keep float(acc) * s + b exact, so fma vs mul+add cannot change a result.
        s.scaleCount = L.out * 4u;
        scData.resize(static_cast<size_t>(s.scaleCount) * 16u);
        biData.resize(static_cast<size_t>(s.scaleCount) * 16u);
        auto* sc = reinterpret_cast<float*>(scData.data());
        auto* bi = reinterpret_cast<float*>(biData.data());
        for (uint32_t i = 0; i < s.scaleCount * 4u; ++i)
        {
            sc[i] = static_cast<float>(rng.Range(1, 6)) / 256.0f;
            bi[i] = static_cast<float>(rng.Range(-80, 80)) / 4.0f;
        }

        s.numConstants = 4;
        s.constants[0] = W;
        s.constants[1] = H;
        s.gx = (W + 15u) / 16u;
        s.gy = (H + L.tileH - 1u) / L.tileH;
        s.gz = L.gridZ;
    }

    s.input = run.Texture(s.inDesc, false);
    s.output = run.Texture(s.outDesc, true);
    if (L.family == 1)
        s.skip = run.Texture(s.skipDesc, false);
    if (!s.input || !s.output || (L.family == 1 && !s.skip))
        return false;
    if (!run.UploadTexture(s.input.Get(), s.inDesc, inData) ||
        (L.family == 1 && !run.UploadTexture(s.skip.Get(), s.skipDesc, skipData)))
        return false;
    run.Transition(s.input.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    if (L.family == 1)
        run.Transition(s.skip.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    s.weights = run.UploadBuffer(wData);
    s.scale = run.UploadBuffer(scData);
    s.bias = run.UploadBuffer(biData);
    if (!s.weights || !s.scale || !s.bias)
        return false;
    s.outInit.assign(static_cast<size_t>(s.outDesc.w) * s.outDesc.h * s.outDesc.slices * s.outDesc.bpp, 0xCDu);
    if (!run.Submit())
        return false;

    // ---- root signature: Intel layout ----
    D3D12_DESCRIPTOR_RANGE r0[3]{};
    UINT r0Count = 0;
    r0[r0Count++] = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0, 0, 0 };
    if (L.family == 1)
        r0[r0Count++] = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 4, 0, 1 };
    const UINT uavOffset = r0Count;
    r0[r0Count] = { D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 0, 0, uavOffset };
    ++r0Count;
    D3D12_DESCRIPTOR_RANGE r1{ D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 3, 1, 0, 0 };
    D3D12_ROOT_PARAMETER params[3]{};
    params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    params[0].DescriptorTable = { r0Count, r0 };
    params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    params[1].DescriptorTable = { 1, &r1 };
    params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    params[2].Constants = { 0, 0, s.numConstants };
    D3D12_ROOT_SIGNATURE_DESC rsd{ 3, params, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE };
    ComPtr<ID3DBlob> blob, err;
    if (FAILED(D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &err)) ||
        FAILED(dev->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&s.rootSig))))
    {
        std::printf("[phase0] root signature failed%s%s\n", err ? ": " : "", err ? static_cast<const char*>(err->GetBufferPointer()) : "");
        return false;
    }

    // ---- descriptors: table 0 at [0..r0Count), table 1 at [3..6) ----
    D3D12_DESCRIPTOR_HEAP_DESC hd{ D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 6, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0 };
    if (FAILED(dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&s.heap))))
        return false;
    const UINT inc = dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    auto cpu = [&](UINT i) { D3D12_CPU_DESCRIPTOR_HANDLE h = s.heap->GetCPUDescriptorHandleForHeapStart(); h.ptr += SIZE_T(i) * inc; return h; };
    auto texSrv = [&](ID3D12Resource* r, const TexDesc& t, UINT slot) {
        D3D12_SHADER_RESOURCE_VIEW_DESC v{};
        v.Format = t.format;
        v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
        v.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        v.Texture2DArray.MipLevels = 1;
        v.Texture2DArray.ArraySize = t.slices;
        dev->CreateShaderResourceView(r, &v, cpu(slot));
    };
    auto bufSrv = [&](ID3D12Resource* r, uint32_t count, UINT slot) {
        D3D12_SHADER_RESOURCE_VIEW_DESC v{};
        v.Format = DXGI_FORMAT_UNKNOWN;
        v.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
        v.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        v.Buffer.NumElements = count;
        v.Buffer.StructureByteStride = 16;
        dev->CreateShaderResourceView(r, &v, cpu(slot));
    };
    texSrv(s.input.Get(), s.inDesc, 0);
    UINT uavSlot = 1;
    if (L.family == 1)
    {
        texSrv(s.skip.Get(), s.skipDesc, 1);
        uavSlot = 2;
    }
    D3D12_UNORDERED_ACCESS_VIEW_DESC uv{};
    uv.Format = s.outDesc.format;
    uv.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
    uv.Texture2DArray.ArraySize = s.outDesc.slices;
    dev->CreateUnorderedAccessView(s.output.Get(), nullptr, &uv, cpu(uavSlot));
    bufSrv(s.weights.Get(), s.weightCount, 3);
    bufSrv(s.scale.Get(), s.scaleCount, 4);
    bufSrv(s.bias.Get(), s.scaleCount, 5);
    return true;
}

// One kernel under test: its PSO, the root signature it runs with and, for the AMD driver-extension kernel,
// the root UAV (parameter 3, u0 space2147420894) the intrinsics need.
struct Kernel
{
    ID3D12PipelineState* pso = nullptr;
    ID3D12RootSignature* rootSig = nullptr;
    D3D12_GPU_VIRTUAL_ADDRESS amdUav = 0;
};

inline void Bind(ID3D12GraphicsCommandList* cmd, LayerSetup& s, const Kernel& k)
{
    ID3D12DescriptorHeap* heaps[] = { s.heap.Get() };
    cmd->SetDescriptorHeaps(1, heaps);
    cmd->SetPipelineState(k.pso);
    cmd->SetComputeRootSignature(k.rootSig);
    D3D12_GPU_DESCRIPTOR_HANDLE g0 = s.heap->GetGPUDescriptorHandleForHeapStart();
    cmd->SetComputeRootDescriptorTable(0, g0);
    D3D12_GPU_DESCRIPTOR_HANDLE g1 = g0;
    ComPtr<ID3D12Device> dev;
    s.heap->GetDevice(IID_PPV_ARGS(&dev));
    g1.ptr += 3ull * dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    cmd->SetComputeRootDescriptorTable(1, g1);
    cmd->SetComputeRoot32BitConstants(2, s.numConstants, s.constants, 0);
    if (k.amdUav)
        cmd->SetComputeRootUnorderedAccessView(3, k.amdUav);
}

// ---- AMD D3D12 driver extension (amdxc64.dll): verify int8 wave matrices and enable shader intrinsics ----
struct IAmdExtFactoryP0 : IUnknown
{
    virtual HRESULT STDMETHODCALLTYPE CreateInterface(IUnknown* outer, REFIID riid, void** object) = 0;
};
struct IAmdExtIntrinsicsP0 : IUnknown
{
    virtual HRESULT STDMETHODCALLTYPE GetInfo(void* info) = 0;
    virtual HRESULT STDMETHODCALLTYPE CheckSupport(int32_t op) = 0;
    virtual HRESULT STDMETHODCALLTYPE Enable() = 0;
};

// Returns the live intrinsics interface (kept for the device's lifetime) or null with a reason.
inline ComPtr<IUnknown> EnableAmdIntrinsics(ID3D12Device* dev, std::string& why)
{
    static constexpr GUID kFactory = { 0x014937ecu, 0x9288u, 0x446fu, { 0xa9, 0xac, 0xd7, 0x5a, 0x8e, 0x3a, 0x98, 0x4f } };
    static constexpr GUID kIntrinsics = { 0xba019d53u, 0xccabu, 0x4cbdu, { 0xb5, 0x6a, 0x72, 0x30, 0xed, 0x43, 0x30, 0xad } };
    HMODULE amdxc = GetModuleHandleW(L"amdxc64.dll");
    if (!amdxc)
    {
        why = "amdxc64.dll not loaded (not an AMD driver)";
        return {};
    }
    using CreateFn = HRESULT(STDMETHODCALLTYPE*)(IUnknown*, REFIID, void**);
    auto create = reinterpret_cast<CreateFn>(GetProcAddress(amdxc, "AmdExtD3DCreateInterface"));
    if (!create)
    {
        why = "AmdExtD3DCreateInterface missing";
        return {};
    }
    IAmdExtFactoryP0* factory = nullptr;
    HRESULT hr = create(dev, kFactory, reinterpret_cast<void**>(&factory));
    if (FAILED(hr) || !factory)
    {
        why = "factory hr=" + std::to_string(static_cast<long>(hr));
        return {};
    }
    IAmdExtIntrinsicsP0* intr = nullptr;
    hr = factory->CreateInterface(dev, kIntrinsics, reinterpret_cast<void**>(&intr));
    factory->Release();
    if (FAILED(hr) || !intr)
    {
        why = "intrinsics interface hr=" + std::to_string(static_cast<long>(hr));
        return {};
    }
    ComPtr<IUnknown> keep;
    keep.Attach(intr);
    hr = intr->CheckSupport(0x1F);
    if (hr != S_OK)
    {
        why = "CheckSupport(WaveMatrix 0x1F) hr=" + std::to_string(static_cast<long>(hr));
        return {};
    }
    hr = intr->Enable();
    if (FAILED(hr))
    {
        why = "Enable hr=" + std::to_string(static_cast<long>(hr));
        return {};
    }
    return keep;
}

inline ComPtr<ID3D12PipelineState> MakePso(ID3D12Device* dev, ID3D12RootSignature* rs, const std::vector<uint8_t>& bytes, HRESULT& hr)
{
    D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
    pd.pRootSignature = rs;
    pd.CS = { bytes.data(), bytes.size() };
    ComPtr<ID3D12PipelineState> pso;
    hr = dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&pso));
    return SUCCEEDED(hr) ? pso : nullptr;
}

// One correctness run: sentinel-initialise the output, dispatch once, read it back.
inline bool RunOnce(Runner& run, LayerSetup& s, const Kernel& k, std::vector<uint8_t>& out)
{
    auto* cmd = run.Cmd();
    if (!run.UploadTexture(s.output.Get(), s.outDesc, s.outInit))
        return false;
    run.Transition(s.output.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    Bind(cmd, s, k);
    cmd->Dispatch(s.gx, s.gy, s.gz);
    run.Transition(s.output.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    auto rb = run.RecordReadback(s.output.Get(), s.outDesc);
    run.Transition(s.output.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST);
    if (!rb.buf || !run.Submit())
        return false;
    out = Runner::Unpack(rb, s.outDesc);
    return !out.empty();
}

inline bool Time(ID3D12Device* dev, ID3D12CommandQueue* queue, Runner& run, LayerSetup& s, const Kernel& k,
    uint32_t warmup, uint32_t iters, double& avgMs, double& p50Ms)
{
    uint64_t freq = 0;
    if (FAILED(queue->GetTimestampFrequency(&freq)) || !freq)
        return false;
    D3D12_QUERY_HEAP_DESC qd{ D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 2u * iters, 0 };
    ComPtr<ID3D12QueryHeap> qh;
    if (FAILED(dev->CreateQueryHeap(&qd, IID_PPV_ARGS(&qh))))
        return false;
    auto rb = run.Buffer(sizeof(uint64_t) * 2u * iters, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
    if (!rb)
        return false;
    auto* cmd = run.Cmd();
    run.Transition(s.output.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    Bind(cmd, s, k);
    D3D12_RESOURCE_BARRIER uavB{};
    uavB.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    uavB.UAV.pResource = s.output.Get();
    for (uint32_t i = 0; i < warmup; ++i)
    {
        cmd->Dispatch(s.gx, s.gy, s.gz);
        cmd->ResourceBarrier(1, &uavB);
    }
    for (uint32_t i = 0; i < iters; ++i)
    {
        cmd->EndQuery(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 2u * i);
        cmd->Dispatch(s.gx, s.gy, s.gz);
        cmd->ResourceBarrier(1, &uavB);
        cmd->EndQuery(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 2u * i + 1u);
    }
    cmd->ResolveQueryData(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 2u * iters, rb.Get(), 0);
    run.Transition(s.output.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
    if (!run.Submit())
        return false;
    uint64_t* ts = nullptr;
    if (FAILED(rb->Map(0, nullptr, reinterpret_cast<void**>(&ts))) || !ts)
        return false;
    std::vector<double> ms;
    for (uint32_t i = 0; i < iters; ++i)
        ms.push_back(ts[2u * i + 1u] >= ts[2u * i] ? double(ts[2u * i + 1u] - ts[2u * i]) * 1000.0 / double(freq) : 0.0);
    D3D12_RANGE empty{ 0, 0 };
    rb->Unmap(0, &empty);
    std::sort(ms.begin(), ms.end());
    avgMs = std::accumulate(ms.begin(), ms.end(), 0.0) / double(ms.size());
    p50Ms = ms[ms.size() / 2];
    return true;
}

inline uint64_t Compare(const LayerSetup& s, const std::vector<uint8_t>& ref, const std::vector<uint8_t>& got, const char* name)
{
    if (ref.size() != got.size())
        return ~0ull;
    const uint32_t words = s.outDesc.bpp / 4u;
    const auto* a = reinterpret_cast<const uint32_t*>(ref.data());
    const auto* b = reinterpret_cast<const uint32_t*>(got.data());
    const size_t n = ref.size() / 4u;
    uint64_t bad = 0;
    for (size_t i = 0; i < n; ++i)
    {
        if (a[i] == b[i])
            continue;
        if (bad < 5)
        {
            const size_t texel = i / words;
            const uint32_t x = static_cast<uint32_t>(texel % s.outDesc.w);
            const uint32_t y = static_cast<uint32_t>((texel / s.outDesc.w) % s.outDesc.h);
            const uint32_t sl = static_cast<uint32_t>(texel / (size_t(s.outDesc.w) * s.outDesc.h));
            std::printf("    %s mismatch x=%u y=%u slice=%u word=%u: dot4=0x%08X %s=0x%08X\n",
                name, x, y, sl, static_cast<uint32_t>(i % words), a[i], name, b[i]);
        }
        ++bad;
    }
    return bad;
}

// Returns the process exit code.
// Same matrices and evaluation as xefg_wmma::EvaluateAmdExtSelfTestOutput (src/MfgPort/Wmma/d3d12_native_wmma.h).
inline int32_t SelfTestA(uint32_t i, uint32_t k) { return static_cast<int32_t>((i * 23u + k * 11u + ((i * k) & 15u) * 3u) % 199u) - 99; }
inline int32_t SelfTestB(uint32_t k, uint32_t j) { return static_cast<int32_t>((k * 29u + j * 13u + ((k ^ j) * 5u)) % 199u) - 99; }
inline int32_t SelfTestRef(uint32_t row, uint32_t col)
{
    int32_t acc = 0;
    for (uint32_t k = 0; k < 16u; ++k)
        acc += SelfTestA(row, k) * SelfTestB(k, col);
    return acc;
}

// Runs xefg_amd_ext_selftest.dxil (one wave, root UAV 0 = 256 int32 out, root UAV 1 = intrinsics UAV) and prints
// how many of the 256 values match the RDNA 4 and RDNA 3 layouts. Intrinsics must already be enabled.
inline void RunAmdSelfTest(ID3D12Device* dev, Runner& run, const std::filesystem::path& shaderRoot)
{
    const auto bytes = ReadAll(shaderRoot / "phase0" / "xefg_amd_ext_selftest.dxil");
    if (bytes.empty())
    {
        std::printf("AMD self-test: xefg_amd_ext_selftest.dxil missing\n");
        return;
    }
    ComPtr<ID3D12RootSignature> rs;
    HRESULT hr = dev->CreateRootSignature(0, bytes.data(), bytes.size(), IID_PPV_ARGS(&rs));
    ComPtr<ID3D12PipelineState> pso;
    if (SUCCEEDED(hr))
        pso = MakePso(dev, rs.Get(), bytes, hr);
    if (!pso)
    {
        std::printf("AMD self-test: root signature/PSO failed 0x%08lX\n", static_cast<unsigned long>(hr));
        return;
    }
    auto out = run.Buffer(1024u + 256u, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    auto rb = run.Buffer(1024u, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
    if (!out || !rb)
        return;
    auto* cmd = run.Cmd();
    cmd->SetPipelineState(pso.Get());
    cmd->SetComputeRootSignature(rs.Get());
    cmd->SetComputeRootUnorderedAccessView(0, out->GetGPUVirtualAddress());
    cmd->SetComputeRootUnorderedAccessView(1, out->GetGPUVirtualAddress() + 1024u);
    cmd->Dispatch(1, 1, 1);
    run.Transition(out.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    cmd->CopyBufferRegion(rb.Get(), 0, out.Get(), 0, 1024u);
    if (!run.Submit())
    {
        std::printf("AMD self-test: submit failed (device removed 0x%08lX)\n", static_cast<unsigned long>(dev->GetDeviceRemovedReason()));
        return;
    }
    int32_t* v = nullptr;
    if (FAILED(rb->Map(0, nullptr, reinterpret_cast<void**>(&v))) || !v)
        return;
    uint32_t rdna4 = 0, rdna3 = 0;
    for (uint32_t lane = 0; lane < 32u; ++lane)
        for (uint32_t r = 0; r < 8u; ++r)
        {
            const int32_t got = v[lane * 8u + r];
            rdna4 += got == SelfTestRef((lane >> 4u) * 8u + r, lane & 15u);
            rdna3 += got == SelfTestRef(r * 2u + (lane >> 4u), lane & 15u);
        }
    std::printf("AMD self-test: rdna4 %u/256, rdna3 %u/256 -> %s (lane0 c0=%d, expected rdna4 %d)\n", rdna4, rdna3,
        rdna4 == 256u ? "RDNA4 layout VERIFIED" : (rdna3 == 256u ? "RDNA3 layout" : "REJECTED"), v[0], SelfTestRef(0, 0));
    D3D12_RANGE empty{ 0, 0 };
    rb->Unmap(0, &empty);
}

// Returns the process exit code: 0 = every variant that ran is exact, 3 = a mismatch, 4 = no candidate ran.
inline int RunVerifyLayer(ID3D12Device* dev, ID3D12CommandQueue* queue, const std::string& program,
    const std::filesystem::path& shaderRoot, uint32_t renderW, uint32_t renderH, uint32_t warmup, uint32_t iters)
{
    const LayerDesc* L = FindLayer(program);
    if (!L)
    {
        std::printf("[phase0] unknown layer %s (supported: 3452733, 3ed03daf)\n", program.c_str());
        return 2;
    }
    Runner run(dev, queue);
    if (!run.Init())
        return 1;

    // Variant 0 is the reference. amd_ext embeds its own root signature (Intel's + root UAV u0 space2147420894).
    struct Variant
    {
        const char* name;
        bool amdExt;
        std::vector<uint8_t> bytes;
        ComPtr<ID3D12RootSignature> ownRootSig;
        std::string skip;
    };
    Variant vars[] = { { "dot4", false }, { "w32", false }, { "w64", false }, { "w32_pipe", false }, { "amd_ext", true } };
    constexpr int kVariants = static_cast<int>(std::size(vars));

    const auto dir = shaderRoot / "phase0";
    for (auto& v : vars)
    {
        const auto path = dir / (std::string(L->program) + "_" + v.name + ".dxil");
        v.bytes = ReadAll(path);
        if (v.bytes.empty())
            v.skip = "missing " + path.string();
    }

    std::printf("=== Phase 0 layer %s (family %u, IN=%u, OUT=%u, TILE_H=%u, gridZ=%u) ===\n",
        L->program, L->family, L->in, L->out, L->tileH, L->gridZ);

    // AMD driver extension: intrinsics must be enabled before the PSO is created; the dummy buffer backs the root UAV.
    ComPtr<IUnknown> amdKeep;
    ComPtr<ID3D12Resource> amdUavBuf;
    {
        Variant& a = vars[kVariants - 1];
        if (a.skip.empty())
        {
            std::string why;
            amdKeep = EnableAmdIntrinsics(dev, why);
            if (!amdKeep)
                a.skip = why;
            else
            {
                amdUavBuf = run.Buffer(256u, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
                const HRESULT hr = dev->CreateRootSignature(0, a.bytes.data(), a.bytes.size(), IID_PPV_ARGS(&a.ownRootSig));
                if (FAILED(hr) || !amdUavBuf)
                    a.skip = "embedded root signature hr=0x" + [](HRESULT h) { char b[16]; std::snprintf(b, sizeof(b), "%08lX", static_cast<unsigned long>(h)); return std::string(b); }(hr);
                else
                {
                    std::printf("AMD driver extension: shader intrinsics enabled (WaveMatrix 0x1F supported)\n");
                    RunAmdSelfTest(dev, run, shaderRoot);
                }
            }
        }
    }
    for (int v = 0; v < kVariants; ++v)
        if (!vars[v].skip.empty())
            std::printf("  %-8s skipped: %s\n", vars[v].name, vars[v].skip.c_str());

    auto makeKernel = [&](Variant& v, LayerSetup& s, ComPtr<ID3D12PipelineState>& pso, HRESULT& hr) -> Kernel {
        Kernel k;
        k.rootSig = v.ownRootSig ? v.ownRootSig.Get() : s.rootSig.Get();
        pso = MakePso(dev, k.rootSig, v.bytes, hr);
        k.pso = pso.Get();
        k.amdUav = (v.amdExt && amdUavBuf) ? amdUavBuf->GetGPUVirtualAddress() : 0;
        return k;
    };

    // 1) Exact match on an odd-sized frame (partial tiles on both edges).
    LayerSetup vs;
    const uint32_t vw = 333u, vh = 197u;
    if (!BuildSetup(dev, run, *L, vw, vh, 0x5eed1234u, vs))
    {
        std::printf("[phase0] verify setup failed\n");
        return 1;
    }
    std::vector<uint8_t> outs[kVariants];
    for (int v = 0; v < kVariants; ++v)
    {
        if (!vars[v].skip.empty())
            continue;
        ComPtr<ID3D12PipelineState> pso;
        HRESULT hr = S_OK;
        const Kernel k = makeKernel(vars[v], vs, pso, hr);
        if (!pso)
        {
            vars[v].skip = "CreateComputePipelineState failed";
            std::printf("  %-8s CreateComputePipelineState failed: 0x%08lX\n", vars[v].name, static_cast<unsigned long>(hr));
            continue;
        }
        if (!RunOnce(run, vs, k, outs[v]))
        {
            vars[v].skip = "dispatch/readback failed";
            std::printf("  %-8s dispatch/readback failed (device removed: 0x%08lX)\n", vars[v].name,
                static_cast<unsigned long>(dev->GetDeviceRemovedReason()));
        }
    }

    std::printf("Verify @ %ux%u (output %ux%ux%u, %u B/texel):\n", vw, vh, vs.outDesc.w, vs.outDesc.h, vs.outDesc.slices, vs.outDesc.bpp);
    bool anyMismatch = false;
    int compared = 0;
    std::string exactList;
    if (outs[0].empty())
        std::printf("  dot4 reference did not run; nothing to compare\n");
    else
    {
        size_t written = 0;
        for (size_t i = 0; i < outs[0].size(); ++i)
            written += (outs[0][i] != 0xCDu);
        std::printf("  dot4 reference: %zu of %zu bytes differ from the 0xCD sentinel\n", written, outs[0].size());
        for (int v = 1; v < kVariants; ++v)
        {
            if (outs[v].empty())
            {
                std::printf("  %-8s not run\n", vars[v].name);
                continue;
            }
            const uint64_t bad = Compare(vs, outs[0], outs[v], vars[v].name);
            std::printf("  %-8s %s (%llu mismatching words)\n", vars[v].name, bad ? "MISMATCH" : "EXACT",
                static_cast<unsigned long long>(bad));
            ++compared;
            anyMismatch = anyMismatch || bad != 0;
            if (!bad)
                exactList += std::string(exactList.empty() ? "" : "+") + vars[v].name;
        }
    }

    // 2) Timing at the layer's in-game size.
    const uint32_t tw = std::max(16u, renderW / L->scaleDiv), th = std::max(16u, renderH / L->scaleDiv);
    LayerSetup ts;
    if (BuildSetup(dev, run, *L, tw, th, 0x7177e000u, ts))
    {
        std::printf("Timing @ %ux%u (render %ux%u / %u), warmup=%u, iters=%u:\n", tw, th, renderW, renderH, L->scaleDiv, warmup, iters);
        double base = 0.0;
        for (int v = 0; v < kVariants; ++v)
        {
            if (!vars[v].skip.empty())
                continue;
            ComPtr<ID3D12PipelineState> pso;
            HRESULT hr = S_OK;
            const Kernel k = makeKernel(vars[v], ts, pso, hr);
            double avg = 0.0, p50 = 0.0;
            if (!pso || !Time(dev, queue, run, ts, k, warmup, iters, avg, p50))
            {
                std::printf("  %-8s timing failed (0x%08lX)\n", vars[v].name, static_cast<unsigned long>(hr));
                continue;
            }
            if (v == 0)
                base = avg;
            char ratio[48] = "";
            if (v > 0 && base > 0.0 && avg > 0.0)
                std::snprintf(ratio, sizeof(ratio), "  (%.3fx vs dot4)", base / avg);
            std::printf("  %-8s avg %8.4f ms  p50 %8.4f ms%s%s\n", vars[v].name, avg, p50, ratio,
                (v > 0 && outs[v].empty()) ? "  [not verified]" : "");
        }
    }
    else
        std::printf("[phase0] timing setup failed\n");

    if (outs[0].empty() || compared == 0)
    {
        std::printf("PHASE0 SUMMARY %s: NO CANDIDATE RAN\n", L->program);
        return 4;
    }
    std::printf("PHASE0 SUMMARY %s: %s%s\n", L->program, anyMismatch ? "MISMATCH" : "EXACT",
        exactList.empty() ? "" : (" (exact: " + exactList + ")").c_str());
    return anyMismatch ? 3 : 0;
}
} // namespace phase0
