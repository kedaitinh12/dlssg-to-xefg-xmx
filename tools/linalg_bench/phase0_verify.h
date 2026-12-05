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
    const char* kernel;   // GenerateXeFgNativeWmma17.ps1 kernel name
    uint32_t family;      // 0 = PoolConv, 1 = UpSkip decoder, 2 = Flow
    uint32_t in;
    uint32_t out;
    uint32_t bias;
    uint32_t pool;
    uint32_t relu;
    uint32_t tileH;
    uint32_t gridZ;       // LAYER_ZSPLIT
    uint32_t accBits;
    uint32_t nt;
    uint32_t scaleDiv;    // timing size = render / scaleDiv (only 3452733 and 3ed03daf are known from game captures)
    bool phase0;          // has shaders/phase0/<prog>_*.dxil variants
};

// Same table as tools/GenerateXeFgNativeWmma17.ps1 / GenerateXeFgWmma.ps1.
constexpr LayerDesc kLayers17[] = {
    { "aa016078", "L_aa016078",     0, 1,  1,  1, 1, 1, 16, 1, 16, 4, 2, false },
    { "198d6bf8", "L_198d6bf8",     0, 1,  2,  0, 1, 1, 8,  1, 16, 4, 2, false },
    { "dcd8becf", "L_dcd8becf",     0, 2,  4,  0, 1, 1, 16, 2, 16, 4, 2, false },
    { "efbe3788", "L_efbe3788",     0, 4,  8,  0, 1, 1, 8,  4, 16, 4, 2, false },
    { "50f0c205", "L_50f0c205",     0, 8,  4,  0, 0, 1, 4,  4, 16, 4, 2, false },
    { "a3c3caa1", "L_a3c3caa1",     0, 4,  2,  0, 0, 0, 8,  1, 16, 4, 2, false },
    { "9481d452", "L_9481d452",     0, 1,  1,  0, 0, 0, 16, 1, 16, 4, 2, false },
    { "06e97933", "L_06e97933",     0, 2,  1,  0, 0, 0, 16, 1, 16, 4, 2, false },
    { "3ed03daf", "L_3ed03daf",     1, 1,  1,  0, 0, 1, 16, 1, 16, 4, 1, true  },
    { "748b0baf", "L_748b0baf",     1, 4,  4,  0, 0, 1, 8,  1, 16, 4, 2, false },
    { "cb391582", "L_cb391582",     1, 2,  2,  0, 0, 1, 16, 1, 16, 4, 2, false },
    { "fc1b8a04", "L_fc1b8a04",     2, 14, 8,  0, 0, 0, 8,  7, 16, 4, 2, false },
    { "3459485",  "L_3459485",      2, 14, 8,  0, 0, 0, 8,  7, 18, 4, 2, false },
    { "3452733",  "L_3452733",      2, 14, 8,  0, 0, 0, 8,  7, 19, 4, 2, true  },
    { "55e5d6b9", "L_flow16_acc17", 2, 4,  16, 0, 0, 0, 8,  2, 17, 4, 2, false },
    { "34517926", "L_flow16_acc17", 2, 4,  16, 0, 0, 0, 8,  2, 17, 4, 2, false },
    { "3453044",  "L_3453044",      2, 4,  16, 0, 0, 0, 8,  2, 18, 4, 2, false },
};

inline const LayerDesc* FindLayer(const std::string& program)
{
    for (const auto& l : kLayers17)
        if (program == l.program)
            return &l;
    return nullptr;
}

// Dyadic per-layer scale keeps float requantisation exact and the outputs mostly unsaturated.
inline float LayerScaleUnit(const LayerDesc& L)
{
    uint32_t bits = 0;
    for (uint32_t v = L.in * (L.family == 2 ? 2u : 1u); v; v >>= 1)
        ++bits;
    return 1.0f / static_cast<float>(1u << (10u + bits));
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
    else if (L.family == 0)
    {
        // PoolConv: 3x3 conv over the input (2x larger when pooled), 2x2 max-pool, OUT uint4 slices.
        const uint32_t cw = L.pool ? 2u * W : W, ch = L.pool ? 2u * H : H;
        s.inDesc = TexDesc{ DXGI_FORMAT_R32G32B32A32_UINT, 16u, cw, ch, L.in };
        s.outDesc = TexDesc{ DXGI_FORMAT_R32G32B32A32_UINT, 16u, W, H, L.out };
        inData.resize(static_cast<size_t>(s.inDesc.w) * s.inDesc.h * s.inDesc.slices * 16u);
        for (auto& b : inData) b = rng.Byte();

        s.weightCount = L.out * L.in * 144u;
        wData.resize(static_cast<size_t>(s.weightCount) * 16u);
        for (auto& b : wData) b = static_cast<uint8_t>(static_cast<int8_t>(rng.Range(-8, 8)));

        s.scaleCount = L.out * 4u;
        scData.resize(static_cast<size_t>(s.scaleCount) * 16u);
        biData.resize(static_cast<size_t>(s.scaleCount) * 16u);
        auto* sc = reinterpret_cast<float*>(scData.data());
        auto* bi = reinterpret_cast<float*>(biData.data());
        const float unit = LayerScaleUnit(L);
        for (uint32_t i = 0; i < s.scaleCount * 4u; ++i)
        {
            sc[i] = static_cast<float>(rng.Range(1, 6)) * unit;
            bi[i] = static_cast<float>(rng.Range(-80, 80)) / 4.0f;
        }

        s.numConstants = 4;
        s.constants[0] = W;
        s.constants[1] = H;
        s.gx = (W + (L.pool ? 7u : 15u)) / (L.pool ? 8u : 16u);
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
            sc[i] = static_cast<float>(rng.Range(1, 6)) * LayerScaleUnit(L);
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

// Interleaved timing: every round dispatches each variant once in a rotated, alternating order (Latin square: ABC CBA
// BCA ACB CAB BAC ...), so clock, thermal and cache drift and the position after a long dispatch hit all variants
// alike. Each dispatch is fenced by a UAV
// barrier on the shared output before its end timestamp, so one variant's tail never overlaps the next one's span.
// Rounds are submitted in chunks to keep each command list short. pairedRatio[v] is the median over rounds of
// t_ref / t_v within the same round (ref = kernels[0]); it is the drift-free speedup.
struct InterleavedTiming
{
    std::vector<double> avgMs, p50Ms, pairedRatio;
};

inline bool TimeInterleaved(ID3D12Device* dev, ID3D12CommandQueue* queue, Runner& run, LayerSetup& s,
    const std::vector<Kernel>& kernels, uint32_t warmup, uint32_t iters, InterleavedTiming& out)
{
    const size_t m = kernels.size();
    if (m == 0 || iters == 0)
        return false;
    uint64_t freq = 0;
    if (FAILED(queue->GetTimestampFrequency(&freq)) || !freq)
        return false;
    const uint32_t perRound = static_cast<uint32_t>(2u * m);
    D3D12_QUERY_HEAP_DESC qd{ D3D12_QUERY_HEAP_TYPE_TIMESTAMP, perRound * iters, 0 };
    ComPtr<ID3D12QueryHeap> qh;
    if (FAILED(dev->CreateQueryHeap(&qd, IID_PPV_ARGS(&qh))))
        return false;
    auto rb = run.Buffer(sizeof(uint64_t) * perRound * iters, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
    if (!rb)
        return false;
    D3D12_RESOURCE_BARRIER uavB{};
    uavB.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    uavB.UAV.pResource = s.output.Get();

    constexpr uint32_t kRoundsPerChunk = 25u;
    for (uint32_t r0 = 0; r0 < iters; r0 += kRoundsPerChunk)
    {
        const uint32_t r1 = std::min(iters, r0 + kRoundsPerChunk);
        auto* cmd = run.Cmd();
        run.Transition(s.output.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        if (r0 == 0)
        {
            for (uint32_t i = 0; i < warmup; ++i)
                for (size_t v = 0; v < m; ++v)
                {
                    Bind(cmd, s, kernels[v]);
                    cmd->Dispatch(s.gx, s.gy, s.gz);
                    cmd->ResourceBarrier(1, &uavB);
                }
        }
        for (uint32_t r = r0; r < r1; ++r)
        {
            for (size_t j = 0; j < m; ++j)
            {
                // Latin-square order: each pair of rounds rotates the start by one and the second round runs the
                // first one backwards, so over 2*m rounds every variant sits in every position equally often.
                const size_t rot = (r >> 1) % m;
                const size_t pos = (r & 1u) ? (m - 1u - j) : j;
                const size_t v = (pos + rot) % m;
                const uint32_t q = r * perRound + 2u * static_cast<uint32_t>(v);
                Bind(cmd, s, kernels[v]);
                cmd->ResourceBarrier(1, &uavB);
                cmd->EndQuery(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, q);
                cmd->Dispatch(s.gx, s.gy, s.gz);
                cmd->ResourceBarrier(1, &uavB);
                cmd->EndQuery(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, q + 1u);
            }
        }
        cmd->ResolveQueryData(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, r0 * perRound, (r1 - r0) * perRound, rb.Get(),
            sizeof(uint64_t) * r0 * perRound);
        run.Transition(s.output.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
        if (!run.Submit())
            return false;
    }

    uint64_t* ts = nullptr;
    if (FAILED(rb->Map(0, nullptr, reinterpret_cast<void**>(&ts))) || !ts)
        return false;
    std::vector<std::vector<double>> ms(m, std::vector<double>(iters, 0.0));
    for (uint32_t r = 0; r < iters; ++r)
        for (size_t v = 0; v < m; ++v)
        {
            const uint64_t a = ts[r * perRound + 2u * v], b = ts[r * perRound + 2u * v + 1u];
            ms[v][r] = b >= a ? double(b - a) * 1000.0 / double(freq) : 0.0;
        }
    D3D12_RANGE empty{ 0, 0 };
    rb->Unmap(0, &empty);

    out.avgMs.assign(m, 0.0);
    out.p50Ms.assign(m, 0.0);
    out.pairedRatio.assign(m, 0.0);
    for (size_t v = 0; v < m; ++v)
    {
        std::vector<double> sorted = ms[v];
        std::sort(sorted.begin(), sorted.end());
        out.avgMs[v] = std::accumulate(sorted.begin(), sorted.end(), 0.0) / double(sorted.size());
        out.p50Ms[v] = sorted[sorted.size() / 2];
        std::vector<double> ratios;
        for (uint32_t r = 0; r < iters; ++r)
            if (ms[v][r] > 0.0 && ms[0][r] > 0.0)
                ratios.push_back(ms[0][r] / ms[v][r]);
        if (!ratios.empty())
        {
            std::sort(ratios.begin(), ratios.end());
            out.pairedRatio[v] = ratios[ratios.size() / 2];
        }
    }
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

// Runs one self-test shader (one wave, root UAV 0 = 256 int32 out, root UAV 1 = intrinsics UAV) and counts how many
// of the 256 values match the RDNA 4 and RDNA 3 layouts. Intrinsics must already be enabled.
struct SelfTestResult
{
    bool ran = false;
    uint32_t rdna4 = 0, rdna3 = 0;
};

inline SelfTestResult RunAmdSelfTest(ID3D12Device* dev, Runner& run, const std::filesystem::path& path, const char* label)
{
    SelfTestResult res;
    const auto bytes = ReadAll(path);
    if (bytes.empty())
    {
        std::printf("AMD self-test %-10s: %s missing\n", label, path.filename().string().c_str());
        return res;
    }
    ComPtr<ID3D12RootSignature> rs;
    HRESULT hr = dev->CreateRootSignature(0, bytes.data(), bytes.size(), IID_PPV_ARGS(&rs));
    ComPtr<ID3D12PipelineState> pso;
    if (SUCCEEDED(hr))
        pso = MakePso(dev, rs.Get(), bytes, hr);
    if (!pso)
    {
        std::printf("AMD self-test %-10s: root signature/PSO failed 0x%08lX\n", label, static_cast<unsigned long>(hr));
        return res;
    }
    auto out = run.Buffer(1024u + 256u, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    auto rb = run.Buffer(1024u, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
    if (!out || !rb)
        return res;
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
        std::printf("AMD self-test %-10s: submit failed (device removed 0x%08lX)\n", label,
            static_cast<unsigned long>(dev->GetDeviceRemovedReason()));
        return res;
    }
    int32_t* v = nullptr;
    if (FAILED(rb->Map(0, nullptr, reinterpret_cast<void**>(&v))) || !v)
        return res;
    for (uint32_t lane = 0; lane < 32u; ++lane)
        for (uint32_t r = 0; r < 8u; ++r)
        {
            const int32_t got = v[lane * 8u + r];
            res.rdna4 += got == SelfTestRef((lane >> 4u) * 8u + r, lane & 15u);
            res.rdna3 += got == SelfTestRef(r * 2u + (lane >> 4u), lane & 15u);
        }
    res.ran = true;
    std::printf("AMD self-test %-10s: rdna4 %u/256, rdna3 %u/256 -> %s\n", label, res.rdna4, res.rdna3,
        res.rdna4 == 256u ? "RDNA4 layout" : (res.rdna3 == 256u ? "RDNA3 layout" : "REJECTED"));
    D3D12_RANGE empty{ 0, 0 };
    rb->Unmap(0, &empty);
    return res;
}

// AMD driver extension state shared by every layer: intrinsics enabled once, the three self-tests, the dummy UAV.
struct AmdState
{
    ComPtr<IUnknown> keep;
    ComPtr<ID3D12Resource> uav;
    std::string why;
    bool rdna4 = false;    // amd_ext usable
    bool rdna3 = false;    // amd_ext_rdna3 usable (real RDNA 3)
    bool rdna3Emu = false; // amd_ext_rdna3_emu usable (RDNA 3 layout emulated on RDNA 4)
};

inline AmdState PrepareAmd(ID3D12Device* dev, Runner& run, const std::filesystem::path& shaderRoot)
{
    AmdState a;
    a.keep = EnableAmdIntrinsics(dev, a.why);
    if (!a.keep)
    {
        std::printf("AMD driver extension: unavailable (%s)\n", a.why.c_str());
        return a;
    }
    std::printf("AMD driver extension: shader intrinsics enabled (WaveMatrix 0x1F supported)\n");
    a.uav = run.Buffer(256u, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    const auto dir = shaderRoot / "phase0";
    a.rdna4 = RunAmdSelfTest(dev, run, dir / "xefg_amd_ext_selftest.dxil", "rdna4").rdna4 == 256u;
    a.rdna3 = RunAmdSelfTest(dev, run, dir / "xefg_amd_ext_selftest_rdna3.dxil", "rdna3").rdna3 == 256u;
    a.rdna3Emu = RunAmdSelfTest(dev, run, dir / "xefg_amd_ext_selftest_rdna3_emu.dxil", "rdna3_emu").rdna3 == 256u;
    if (!a.uav)
        a.rdna4 = a.rdna3 = a.rdna3Emu = false;
    return a;
}

struct VariantSpec
{
    std::string name;
    std::filesystem::path path;
    int amdGate; // 0 = none, 1 = rdna4, 2 = rdna3, 3 = rdna3 emu
    bool needsSm610 = false; // cs_6_10 LinAlg: never handed to the driver unless the device reports SM 6.10
};

struct LayerOutcome
{
    std::string program;
    std::vector<std::string> names;
    std::vector<std::string> status; // EXACT / MISMATCH(n) / skip reason
    std::vector<double> avgMs;       // p50 of the interleaved timing; < 0: not timed
    bool mismatch = false;
    int compared = 0;
};

inline std::string HexHr(HRESULT h)
{
    char b[16];
    std::snprintf(b, sizeof(b), "0x%08lX", static_cast<unsigned long>(h));
    return b;
}

inline LayerOutcome VerifyOne(ID3D12Device* dev, ID3D12CommandQueue* queue, Runner& run, const LayerDesc& L,
    const std::vector<VariantSpec>& specs, const AmdState& amd, uint32_t renderW, uint32_t renderH, uint32_t warmup, uint32_t iters,
    uint32_t highestSm, bool sm610Ok)
{
    LayerOutcome oc;
    oc.program = L.program;
    const size_t n = specs.size();
    std::vector<std::vector<uint8_t>> bytes(n);
    std::vector<ComPtr<ID3D12RootSignature>> ownRs(n);
    std::vector<std::string> skip(n);
    oc.names.resize(n);
    oc.status.resize(n);
    oc.avgMs.assign(n, -1.0);

    std::printf("=== layer %s (%s, family %u, IN=%u, OUT=%u, BIAS=%u, POOL=%u, RELU=%u, TILE_H=%u, ZSPLIT=%u, ACC=%u) ===\n",
        L.program, L.kernel, L.family, L.in, L.out, L.bias, L.pool, L.relu, L.tileH, L.gridZ, L.accBits);
    for (size_t v = 0; v < n; ++v)
    {
        oc.names[v] = specs[v].name;
        bytes[v] = ReadAll(specs[v].path);
        if (bytes[v].empty())
            skip[v] = "missing " + specs[v].path.filename().string();
        else if (specs[v].needsSm610 && !sm610Ok)
        {
            // Some D3D12 layers (vkd3d-proton's dxil-spirv) abort the process on cs_6_10 DXIL instead of failing the
            // PSO, so SM 6.10 shaders are not even probed on a device that does not report SM 6.10.
            char why[64];
            std::snprintf(why, sizeof(why), "needs SM 6.10 (device HighestSM=0x%02X)", highestSm);
            skip[v] = why;
        }
        else if (specs[v].amdGate == 1 && !amd.rdna4)
            skip[v] = "rdna4 self-test not verified";
        else if (specs[v].amdGate == 2 && !amd.rdna3)
            skip[v] = "rdna3 self-test not verified (needs RX 7000)";
        else if (specs[v].amdGate == 3 && !amd.rdna3Emu)
            skip[v] = "rdna3_emu self-test not verified";
        else if (specs[v].amdGate != 0)
        {
            const HRESULT hr = dev->CreateRootSignature(0, bytes[v].data(), bytes[v].size(), IID_PPV_ARGS(&ownRs[v]));
            if (FAILED(hr))
                skip[v] = "embedded root signature " + HexHr(hr);
        }
        else if (v > 0 && specs[v].needsSm610)
        {
            // In game LinAlg runs with XeFG's root signature, but Install() pre-creates it from the embedded one.
            ComPtr<ID3D12RootSignature> probe;
            const HRESULT hr = dev->CreateRootSignature(0, bytes[v].data(), bytes[v].size(), IID_PPV_ARGS(&probe));
            if (FAILED(hr))
                std::printf("  %-18s note: no usable embedded root signature (%s); Install() pre-create would reject it\n",
                    specs[v].name.c_str(), HexHr(hr).c_str());
        }
        if (!skip[v].empty())
            std::printf("  %-18s skipped: %s\n", specs[v].name.c_str(), skip[v].c_str());
    }

    auto makeKernel = [&](size_t v, LayerSetup& s, ComPtr<ID3D12PipelineState>& pso, HRESULT& hr) -> Kernel {
        Kernel k;
        k.rootSig = ownRs[v] ? ownRs[v].Get() : s.rootSig.Get();
        pso = MakePso(dev, k.rootSig, bytes[v], hr);
        k.pso = pso.Get();
        k.amdUav = (specs[v].amdGate != 0 && amd.uav) ? amd.uav->GetGPUVirtualAddress() : 0;
        return k;
    };

    // 1) Exact match on an odd-sized frame (partial tiles on both edges).
    LayerSetup vs;
    const uint32_t vw = 333u, vh = 197u;
    std::vector<std::vector<uint8_t>> outs(n);
    if (!BuildSetup(dev, run, L, vw, vh, 0x5eed1234u, vs))
    {
        std::printf("  verify setup failed\n");
        for (size_t v = 0; v < n; ++v)
            oc.status[v] = "setup failed";
        oc.mismatch = true;
        return oc;
    }
    for (size_t v = 0; v < n; ++v)
    {
        if (!skip[v].empty())
            continue;
        ComPtr<ID3D12PipelineState> pso;
        HRESULT hr = S_OK;
        const Kernel k = makeKernel(v, vs, pso, hr);
        if (!pso)
        {
            skip[v] = "PSO " + HexHr(hr);
            std::printf("  %-18s CreateComputePipelineState failed: %s\n", specs[v].name.c_str(), HexHr(hr).c_str());
            continue;
        }
        if (!RunOnce(run, vs, k, outs[v]))
        {
            skip[v] = "dispatch failed";
            std::printf("  %-18s dispatch/readback failed (device removed: %s)\n", specs[v].name.c_str(),
                HexHr(dev->GetDeviceRemovedReason()).c_str());
        }
    }
    std::printf("  verify @ %ux%u (output %ux%ux%u, %u B/texel)\n", vw, vh, vs.outDesc.w, vs.outDesc.h, vs.outDesc.slices, vs.outDesc.bpp);
    if (outs[0].empty())
    {
        std::printf("  dot4 reference did not run; nothing to compare\n");
        oc.status[0] = skip[0].empty() ? "not run" : skip[0];
    }
    else
    {
        size_t written = 0;
        for (uint8_t b : outs[0])
            written += (b != 0xCDu);
        std::printf("  dot4 reference: %zu of %zu bytes differ from the 0xCD sentinel\n", written, outs[0].size());
        oc.status[0] = "reference";
        for (size_t v = 1; v < n; ++v)
        {
            if (outs[v].empty())
            {
                oc.status[v] = skip[v].empty() ? "not run" : skip[v];
                continue;
            }
            const uint64_t bad = Compare(vs, outs[0], outs[v], specs[v].name.c_str());
            std::printf("  %-18s %s (%llu mismatching words)\n", specs[v].name.c_str(), bad ? "MISMATCH" : "EXACT",
                static_cast<unsigned long long>(bad));
            ++oc.compared;
            oc.mismatch = oc.mismatch || bad != 0;
            oc.status[v] = bad ? ("MISMATCH " + std::to_string(bad)) : "EXACT";
        }
    }

    // 2) Timing at the layer's size.
    const uint32_t tw = std::max(16u, renderW / L.scaleDiv), th = std::max(16u, renderH / L.scaleDiv);
    LayerSetup ts;
    if (!BuildSetup(dev, run, L, tw, th, 0x7177e000u, ts))
    {
        std::printf("  timing setup failed\n");
        return oc;
    }
    std::printf("  timing @ %ux%u output (render %ux%u / %u%s), warmup=%u, iters=%u\n", tw, th, renderW, renderH, L.scaleDiv,
        L.phase0 ? "" : ", assumed size", warmup, iters);
    // Build every timed variant first, then time them interleaved (see TimeInterleaved). The reference (dot4, v = 0)
    // must be among them for the ratios; a variant whose PSO fails is reported and left out.
    std::vector<ComPtr<ID3D12PipelineState>> psos(n);
    std::vector<Kernel> kernels;
    std::vector<size_t> timedIdx;
    for (size_t v = 0; v < n; ++v)
    {
        if (!skip[v].empty())
            continue;
        HRESULT hr = S_OK;
        const Kernel k = makeKernel(v, ts, psos[v], hr);
        if (!psos[v])
        {
            std::printf("  %-18s timing failed (%s)\n", specs[v].name.c_str(), HexHr(hr).c_str());
            continue;
        }
        kernels.push_back(k);
        timedIdx.push_back(v);
    }
    InterleavedTiming tm;
    if (kernels.empty() || !TimeInterleaved(dev, queue, run, ts, kernels, warmup, iters, tm))
    {
        std::printf("  interleaved timing failed\n");
        return oc;
    }
    const bool haveRef = timedIdx.front() == 0;
    std::printf("  (interleaved ABBA rounds; ratio = median of per-round dot4/variant)\n");
    for (size_t i = 0; i < timedIdx.size(); ++i)
    {
        const size_t v = timedIdx[i];
        oc.avgMs[v] = tm.p50Ms[i];
        char ratio[64] = "";
        if (v > 0 && haveRef && tm.pairedRatio[i] > 0.0)
            std::snprintf(ratio, sizeof(ratio), "  (%.3fx vs dot4)", tm.pairedRatio[i]);
        std::printf("  %-18s p50 %8.4f ms  avg %8.4f ms%s%s\n", specs[v].name.c_str(), tm.p50Ms[i], tm.avgMs[i], ratio,
            (v > 0 && outs[v].empty()) ? "  [not verified]" : "");
    }
    return oc;
}

// --verify-layer <program>|phase0|all. Phase 0 programs use shaders/phase0/<prog>_<variant>.dxil; "all" and the other
// programs use the 17-layer sets in shaders/native17/{dot4,linalg,amd_ext,amd_ext_rdna3,amd_ext_rdna3_emu}/<prog>.dxil.
// Returns 0 = every variant that ran is exact, 3 = a mismatch, 4 = no candidate ran.
inline int RunVerifyLayer(ID3D12Device* dev, ID3D12CommandQueue* queue, const std::string& program,
    const std::filesystem::path& shaderRoot, uint32_t renderW, uint32_t renderH, uint32_t warmup, uint32_t iters,
    uint32_t highestSm, bool sm610Ok)
{
    std::vector<const LayerDesc*> layers;
    bool usePhase0 = false;
    if (program == "all")
        for (const auto& l : kLayers17)
            layers.push_back(&l);
    else if (program == "phase0")
    {
        usePhase0 = true;
        for (const auto& l : kLayers17)
            if (l.phase0)
                layers.push_back(&l);
    }
    else if (const LayerDesc* l = FindLayer(program))
    {
        layers.push_back(l);
        usePhase0 = l->phase0;
    }
    else
    {
        std::printf("[verify] unknown layer %s (use a program name, phase0 or all)\n", program.c_str());
        return 2;
    }

    Runner run(dev, queue);
    if (!run.Init())
        return 1;
    const AmdState amd = PrepareAmd(dev, run, shaderRoot);

    std::vector<LayerOutcome> outcomes;
    for (const LayerDesc* L : layers)
    {
        std::vector<VariantSpec> specs;
        if (usePhase0)
        {
            const auto d = shaderRoot / "phase0";
            const std::string p = L->program;
            specs = {
                { "dot4", d / (p + "_dot4.dxil"), 0 },
                { "w32", d / (p + "_w32.dxil"), 0, true },
                { "w64", d / (p + "_w64.dxil"), 0, true },
                { "amd_ext", d / (p + "_amd_ext.dxil"), 1 },
                { "amd_ext_rdna3", d / (p + "_amd_ext_rdna3.dxil"), 2 },
                { "amd_ext_rdna3_emu", d / (p + "_amd_ext_rdna3_emu.dxil"), 3 },
            };
        }
        else
        {
            const auto d = shaderRoot / "native17";
            const std::string f = std::string(L->program) + ".dxil";
            specs = {
                { "dot4", d / "dot4" / f, 0 },
                { "dot4_v17r36", d / "dot4_v17r36" / f, 0 }, // candidate dot4 rewrite vs the production reference
                { "linalg_w64", d / "linalg" / f, 0, true },
                { "amd_ext", d / "amd_ext" / f, 1 },
                { "amd_ext_rdna3", d / "amd_ext_rdna3" / f, 2 },
                { "amd_ext_rdna3_emu", d / "amd_ext_rdna3_emu" / f, 3 },
            };
        }
        outcomes.push_back(VerifyOne(dev, queue, run, *L, specs, amd, renderW, renderH, warmup, iters, highestSm, sm610Ok));
        if (FAILED(dev->GetDeviceRemovedReason()))
        {
            std::printf("[verify] device removed (%s); stopping\n", HexHr(dev->GetDeviceRemovedReason()).c_str());
            break;
        }
    }

    // Summary table
    bool anyMismatch = false;
    int compared = 0;
    std::printf("\n==== SUMMARY (%s, p50 ms of interleaved timing) ====\n", usePhase0 ? "phase0 shaders" : "native17 shaders");
    if (!outcomes.empty())
    {
        std::printf("%-9s", "layer");
        for (const auto& nm : outcomes[0].names)
            std::printf(" | %-22s", nm.c_str());
        std::printf("\n");
    }
    for (const auto& oc : outcomes)
    {
        std::printf("%-9s", oc.program.c_str());
        for (size_t v = 0; v < oc.names.size(); ++v)
        {
            char cell[64];
            if (oc.avgMs[v] >= 0.0)
                std::snprintf(cell, sizeof(cell), "%s %.3fms", oc.status[v].substr(0, 12).c_str(), oc.avgMs[v]);
            else
                std::snprintf(cell, sizeof(cell), "%s", oc.status[v].substr(0, 22).c_str());
            std::printf(" | %-22s", cell);
        }
        std::printf("\n");
        anyMismatch = anyMismatch || oc.mismatch;
        compared += oc.compared;
    }
    if (compared == 0)
    {
        std::printf("VERIFY SUMMARY: NO CANDIDATE RAN\n");
        return 4;
    }
    std::printf("VERIFY SUMMARY: %s (%d comparisons over %zu layers)\n", anyMismatch ? "MISMATCH" : "EXACT", compared, outcomes.size());
    return anyMismatch ? 3 : 0;
}
} // namespace phase0
