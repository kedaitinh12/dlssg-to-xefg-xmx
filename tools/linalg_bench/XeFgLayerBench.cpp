// SPDX-License-Identifier: GPL-3.0-or-later
//
// Standalone 17-layer D3D12 verification & interleaved ABBA benchmark harness (v17r55).
//
// Compares every available shader variant under xefg_mfg_programs\wmma\ (dot4, dot4_w64,
// dot4_split, amd_ext, amd_ext_rdna3, linalg) across all 17 XeFG Model 16 layers:
//   - Byte-for-byte verification on BOTH full-range and small-value datasets at 333x197
//   - Output +-127 saturation percentage reporting (warns if > 50%)
//   - Per-layer negative control on the small dataset (tap 4 weight +16 -> requires > 1% diff)
//   - Interleaved ABBA GPU timestamp timing (default warmup=60, iters=100) using real
//     dispatch shapes parsed from --shapes graph_*.tsv (or assumed 1440p sizes if omitted)
//   - Outputs layer_bench_<arch>.tsv (layer, res, variant, p50_us, p90_us, ratio_vs_default, exact)
//
// Build (Windows MSVC x64):
//   cl /nologo /O2 /EHsc /std:c++20 /W3 /I src tools\linalg_bench\XeFgLayerBench.cpp d3d12.lib dxgi.lib
//      /Fe:bin\Release\xefg_extract\xefg_layer_bench.exe

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif

#include <Windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#include "../StablePowerState.h"

#include "MfgPort/AdapterIdentity.h"
#include "MfgPort/Cuda/cuda_layers.h"
#include "MfgPort/Wmma/DispatchGraphPolicy.h"
#include "MfgPort/Wmma/LayerBenchPolicy.h"
#include "MfgPort/Wmma/d3d12_native_wmma.h"
#include "vulkan/VulkanPolicy.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

extern "C" {
__declspec(dllexport) extern const UINT D3D12SDKVersion = 621;
__declspec(dllexport) extern const char* D3D12SDKPath = ".\\D3D12\\";
}

using Microsoft::WRL::ComPtr;

namespace
{

// ---- AMD D3D12 driver extension interfaces (amdxc64.dll) ----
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

struct LayerSpec
{
	const char* program;
	uint8_t family; // 0 = Pool, 1 = Decoder, 2 = Flow
	uint16_t inSlices;
	uint16_t outSlices; // For Flow: 8 (uint2, 8 B/texel) or 16 (uint4, 16 B/texel); for Pool/Decoder: slice count (16 B/texel)
	uint8_t hasBias;
	uint8_t pool;
	uint8_t relu;
	uint16_t tileH;
	uint16_t zSplit;
	uint16_t accBits;
	uint16_t intelW;
	uint16_t intelH;
	uint16_t gridZ;
};

// Exact 17-layer table matching tools/GenerateXeFgNativeWmma17.ps1 & src/MfgPort/Cuda/cuda_layers.h.
constexpr LayerSpec kSpecs[17] = {
	{ "aa016078", 0, 1,  1,  1, 1, 1, 16, 1, 16, 16, 16, 1 },
	{ "198d6bf8", 0, 1,  2,  0, 1, 1,  8, 1, 16,  4, 16, 1 },
	{ "dcd8becf", 0, 2,  4,  0, 1, 1, 16, 2, 16,  4,  8, 2 },
	{ "efbe3788", 0, 4,  8,  0, 1, 1,  8, 4, 16,  8,  4, 4 },
	{ "50f0c205", 0, 8,  4,  0, 0, 1,  4, 4, 16, 16, 16, 4 },
	{ "a3c3caa1", 0, 4,  2,  0, 0, 0,  8, 1, 16, 16,  8, 1 },
	{ "9481d452", 0, 1,  1,  0, 0, 0, 16, 1, 16,  8,  8, 1 },
	{ "06e97933", 0, 2,  1,  0, 0, 0, 16, 1, 16,  8,  8, 1 },
	{ "3ed03daf", 1, 1,  1,  0, 0, 1, 16, 1, 16, 16, 32, 1 },
	{ "748b0baf", 1, 4,  4,  0, 0, 1,  8, 1, 16,  8, 16, 1 },
	{ "cb391582", 1, 2,  2,  0, 0, 1, 16, 1, 16, 32,  8, 1 },
	{ "fc1b8a04", 2, 14, 8,  0, 0, 0,  8, 7, 16,  8,  8, 7 },
	{ "3459485",  2, 14, 8,  0, 0, 0,  8, 7, 18,  8,  8, 7 },
	{ "3452733",  2, 14, 8,  0, 0, 0,  8, 7, 19,  8,  8, 7 },
	{ "55e5d6b9", 2, 4,  16, 0, 0, 0,  8, 2, 17,  8,  8, 2 },
	{ "34517926", 2, 4,  16, 0, 0, 0,  8, 2, 17,  8,  8, 2 },
	{ "3453044",  2, 4,  16, 0, 0, 0,  8, 2, 18,  8,  8, 2 },
};

uint32_t OutputSlices(const LayerSpec& s) noexcept
{
	if (s.family == 2)
		return (s.outSlices == 8) ? 28u : 4u;
	return s.outSlices;
}

DXGI_FORMAT OutputFormat(const LayerSpec& s) noexcept
{
	return (s.family == 2 && s.outSlices == 8) ? DXGI_FORMAT_R32G32_UINT : DXGI_FORMAT_R32G32B32A32_UINT;
}

uint32_t OutputBytesPerTexel(const LayerSpec& s) noexcept
{
	return (s.family == 2 && s.outSlices == 8) ? 8u : 16u;
}

uint32_t WeightElementCount(const LayerSpec& s) noexcept
{
	// Each uint4 holds 16 int8 weights.
	if (s.family == 2)
		return uint32_t(s.zSplit) * 4u * 72u * uint32_t(s.inSlices);
	return uint32_t(s.outSlices) * uint32_t(s.inSlices) * 144u;
}

uint32_t ScaleBiasElementCount(const LayerSpec& s) noexcept
{
	if (s.family == 2)
		return std::max<uint32_t>(64u, OutputSlices(s) * 4u);
	return uint32_t(s.outSlices) * 4u;
}

std::vector<uint8_t> ReadFileBytes(const std::filesystem::path& p)
{
	std::ifstream f(p, std::ios::binary | std::ios::ate);
	if (!f) return {};
	const auto sz = f.tellg();
	if (sz <= 0) return {};
	std::vector<uint8_t> out(static_cast<size_t>(sz));
	f.seekg(0);
	f.read(reinterpret_cast<char*>(out.data()), sz);
	return out;
}

bool CreateBuffer(ID3D12Device* dev, uint64_t bytes, D3D12_HEAP_TYPE heap, D3D12_RESOURCE_FLAGS flags,
                  D3D12_RESOURCE_STATES state, ComPtr<ID3D12Resource>& out)
{
	D3D12_HEAP_PROPERTIES hp{};
	hp.Type = heap;
	D3D12_RESOURCE_DESC rd{};
	rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
	rd.Width = std::max<uint64_t>(bytes, 256ull);
	rd.Height = 1;
	rd.DepthOrArraySize = 1;
	rd.MipLevels = 1;
	rd.SampleDesc.Count = 1;
	rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
	rd.Flags = flags;
	return SUCCEEDED(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, state, nullptr, IID_PPV_ARGS(&out)));
}

bool CreateTexArray(ID3D12Device* dev, uint32_t w, uint32_t h, uint16_t slices, DXGI_FORMAT fmt,
                    D3D12_RESOURCE_FLAGS flags, D3D12_RESOURCE_STATES state, ComPtr<ID3D12Resource>& out)
{
	D3D12_HEAP_PROPERTIES hp{};
	hp.Type = D3D12_HEAP_TYPE_DEFAULT;
	D3D12_RESOURCE_DESC rd{};
	rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
	rd.Width = std::max<uint32_t>(w, 1u);
	rd.Height = std::max<uint32_t>(h, 1u);
	rd.DepthOrArraySize = std::max<uint16_t>(slices, 1u);
	rd.MipLevels = 1;
	rd.Format = fmt;
	rd.SampleDesc.Count = 1;
	rd.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
	rd.Flags = flags;
	return SUCCEEDED(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, state, nullptr, IID_PPV_ARGS(&out)));
}

void Transition(ID3D12GraphicsCommandList* list, ID3D12Resource* res, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after)
{
	if (before == after) return;
	D3D12_RESOURCE_BARRIER b{};
	b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
	b.Transition.pResource = res;
	b.Transition.StateBefore = before;
	b.Transition.StateAfter = after;
	b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
	list->ResourceBarrier(1, &b);
}

void UavBarrier(ID3D12GraphicsCommandList* list)
{
	D3D12_RESOURCE_BARRIER b{};
	b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
	list->ResourceBarrier(1, &b);
}

bool SubmitAndWait(ID3D12CommandQueue* queue, ID3D12GraphicsCommandList* list, ID3D12Fence* fence, HANDLE ev, uint64_t& fenceVal)
{
	if (FAILED(list->Close())) return false;
	ID3D12CommandList* lists[] = { list };
	queue->ExecuteCommandLists(1, lists);
	++fenceVal;
	if (FAILED(queue->Signal(fence, fenceVal))) return false;
	if (fence->GetCompletedValue() < fenceVal)
	{
		if (FAILED(fence->SetEventOnCompletion(fenceVal, ev))) return false;
		if (WaitForSingleObject(ev, 30000) != WAIT_OBJECT_0) return false;
	}
	return true;
}

bool EnableAmdIntrinsics(ID3D12Device* dev, ComPtr<IAmdExtD3DShaderIntrinsics>& intr)
{
	HMODULE amdxc = GetModuleHandleW(L"amdxc64.dll");
	auto create = amdxc
		? reinterpret_cast<HRESULT(__cdecl*)(IUnknown*, REFIID, void**)>(GetProcAddress(amdxc, "AmdExtD3DCreateInterface"))
		: nullptr;
	if (!create) return false;
	ComPtr<IAmdExtD3DFactory> factory;
	if (FAILED(create(dev, __uuidof(IAmdExtD3DFactory), &factory))) return false;
	if (FAILED(factory->CreateInterface(dev, __uuidof(IAmdExtD3DShaderIntrinsics), &intr))) return false;
	if (intr->CheckSupport(kIntrinsicsWaveMatrix) != S_OK) return false;
	return SUCCEEDED(intr->Enable());
}

int RunSelfTest(ID3D12Device* dev, ID3D12CommandQueue* queue, ID3D12CommandAllocator* alloc,
                ID3D12GraphicsCommandList* list, ID3D12Fence* fence, HANDLE ev, uint64_t& fenceVal,
                const std::filesystem::path& dxilPath, bool expectRdna3Layout)
{
	const auto blob = ReadFileBytes(dxilPath);
	if (blob.empty()) return -1;
	ComPtr<ID3D12RootSignature> rs;
	if (FAILED(dev->CreateRootSignature(0, blob.data(), blob.size(), IID_PPV_ARGS(&rs))))
		return -1;
	D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
	pd.pRootSignature = rs.Get();
	pd.CS = { blob.data(), blob.size() };
	ComPtr<ID3D12PipelineState> pso;
	if (FAILED(dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&pso))))
		return -1;

	ComPtr<ID3D12Resource> outBuf, rbBuf, magicBuf;
	if (!CreateBuffer(dev, 1024, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON, outBuf) ||
	    !CreateBuffer(dev, 1024, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, rbBuf) ||
	    !CreateBuffer(dev, 4096, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON, magicBuf))
		return -1;

	alloc->Reset();
	list->Reset(alloc, nullptr);
	list->SetComputeRootSignature(rs.Get());
	list->SetPipelineState(pso.Get());
	list->SetComputeRootUnorderedAccessView(0, outBuf->GetGPUVirtualAddress());
	list->SetComputeRootUnorderedAccessView(1, magicBuf->GetGPUVirtualAddress());
	list->Dispatch(1, 1, 1);
	UavBarrier(list);
	Transition(list, outBuf.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE);
	list->CopyResource(rbBuf.Get(), outBuf.Get());
	if (!SubmitAndWait(queue, list, fence, ev, fenceVal))
		return -1;

	const int32_t* p = nullptr;
	if (FAILED(rbBuf->Map(0, nullptr, reinterpret_cast<void**>(const_cast<int32_t**>(&p)))) || !p)
		return -1;
	xefg_wmma::AmdExtSelfTestResult result{};
	xefg_wmma::EvaluateAmdExtSelfTestOutput(p, result);
	rbBuf->Unmap(0, nullptr);
	return static_cast<int>(expectRdna3Layout ? result.rdna3Matches : result.rdna4Matches);
}

bool CreateLayerRootSig(ID3D12Device* dev, uint8_t family, bool withAmdExt, ComPtr<ID3D12RootSignature>& out)
{
	D3D12_DESCRIPTOR_RANGE r0[3]{};
	UINT r0Count = 0;
	r0[r0Count++] = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0, 0, 0 }; // t0
	// Families 0 and 1 share XeFG's stock table 0 = [t0, t4, u0]; only Flow (family 2) is [t0, u0].
	if (family != 2)
		r0[r0Count++] = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 4, 0, 1 }; // t4
	r0[r0Count++] = { D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 0, 0, (family != 2) ? 2u : 1u }; // u0

	D3D12_DESCRIPTOR_RANGE r1[1]{};
	r1[0] = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 3, 1, 0, 0 }; // t1, t2, t3

	D3D12_ROOT_PARAMETER params[4]{};
	params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
	params[0].DescriptorTable = { r0Count, r0 };
	params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
	params[1].DescriptorTable = { 1, r1 };
	params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
	params[2].Constants = { 0, 0, (family == 2) ? 12u : 4u };
	UINT numParams = 3;
	if (withAmdExt)
	{
		params[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
		params[3].Descriptor = { 0, 2147420894u };
		numParams = 4;
	}

	D3D12_ROOT_SIGNATURE_DESC desc{};
	desc.NumParameters = numParams;
	desc.pParameters = params;
	ComPtr<ID3DBlob> blob, err;
	if (FAILED(d3d12dyn::SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &err)))
		return false;
	return SUCCEEDED(dev->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&out)));
}

struct VariantDef
{
	std::string name;
	std::filesystem::path subdir;
	std::string ext;
	bool usesAmdExt = false;
	bool eligible = false;
	std::string skipReason;
};

struct CompiledVariant
{
	const VariantDef* def = nullptr;
	ComPtr<ID3D12RootSignature> rs;
	ComPtr<ID3D12PipelineState> pso;
	bool hasStockBounds = false;
	bool exactFull = false;
	bool exactSmall = false;
};

std::string DetectArchTag(const DXGI_ADAPTER_DESC1& desc)
{
	if (desc.VendorId == 0x1002u)
	{
		switch (VulkanPolicy::ClassifyAmdArch(desc.VendorId, desc.DeviceId, desc.Description))
		{
		case VulkanPolicy::AmdArch::Rdna4: return "rdna4";
		case VulkanPolicy::AmdArch::Rdna3: return "rdna3";
		case VulkanPolicy::AmdArch::Rdna2: return "rdna2";
		default: return "amd";
		}
	}
	if (desc.VendorId == 0x10DEu) return "nvidia";
	if (desc.VendorId == 0x8086u) return "intel";
	return "unknown";
}

void FillLayerConstants(const LayerSpec& s, uint32_t outW, uint32_t outH, uint32_t c[12], bool smallFlow = false) noexcept
{
	std::memset(c, 0, 12 * sizeof(uint32_t));
	if (s.family == 1)
	{
		c[0] = outW;
		c[1] = outH;
	}
	else if (s.family == 2)
	{
		c[2] = outW;
		c[3] = outH;
		c[4] = outW;
		c[5] = outH;
		c[9] = smallFlow ? 64u : 0x20000000u;           // posMul
		c[10] = (10u << 8u) | 10u;    // sh1=10, sh2=10
	}
}

void ComputeDispatchGrid(const LayerSpec& s, uint32_t outW, uint32_t outH, uint32_t& gx, uint32_t& gy, uint32_t& gz) noexcept
{
	const uint32_t tileW = (s.family == 0) ? ((s.outSlices == 1 && s.inSlices == 1 && s.pool == 1) ? 8u : 16u) : 16u;
	(void)tileW;
	// Match kLayers tileW / tileH / gridZ directly from cuda_layers.h.
	const auto* cl = xefg_layer_bench::FindLayerByProgram(s.program);
	const uint32_t tw = cl ? cl->tileW : 16u;
	const uint32_t th = cl ? cl->tileH : s.tileH;
	gx = (outW + tw - 1u) / tw;
	gy = (outH + th - 1u) / th;
	gz = s.gridZ;
}

std::filesystem::path ExeDir()
{
	wchar_t buf[MAX_PATH]{};
	GetModuleFileNameW(nullptr, buf, MAX_PATH);
	return std::filesystem::path(buf).parent_path();
}

} // namespace

int main(int argc, char** argv)
{
	std::filesystem::path wmmaDir = ExeDir() / L"xefg_mfg_programs" / L"wmma";
	std::filesystem::path stockDir;
	std::filesystem::path graphFile;
	std::filesystem::path outPath;
	std::vector<std::filesystem::path> shapeFiles;
	std::vector<std::string> layerFilter;
	xefg_layer_bench::VerifyDataMode verifyDataMode = xefg_layer_bench::VerifyDataMode::Random;
	bool verifyOnly = false;
	bool noStockBounds = false;
	uint32_t warmup = 60;
	uint32_t iters = 100;
	int adapterOverride = -1;
	bool stablePowerState = false;

	for (int i = 1; i < argc; ++i)
	{
		const std::string a = argv[i];
		auto needVal = [&](const char* flag) -> const char* {
			if (i + 1 >= argc)
			{
				std::printf("ERROR: missing value for %s\n", flag);
				std::exit(2);
			}
			return argv[++i];
		};
		if (a == "--wmma-dir") wmmaDir = needVal("--wmma-dir");
		else if (a == "--stock-dir") stockDir = needVal("--stock-dir");
		else if (a == "--graph") graphFile = needVal("--graph");
		else if (a == "--shapes") shapeFiles.emplace_back(needVal("--shapes"));
		else if (a == "--layers")
		{
			const std::string list = needVal("--layers");
			size_t pos = 0;
			while (pos <= list.size())
			{
				const size_t comma = list.find(',', pos);
				const std::string tok = (comma == std::string::npos) ? list.substr(pos) : list.substr(pos, comma - pos);
				if (!tok.empty())
					layerFilter.push_back(tok);
				if (comma == std::string::npos)
					break;
				pos = comma + 1;
			}
		}
		else if (a == "--data")
		{
			const std::string dm = needVal("--data");
			if (!xefg_layer_bench::ParseVerifyDataMode(dm, verifyDataMode))
			{
				std::printf("ERROR: invalid --data '%s' (expected random|saturate|edge)\n", dm.c_str());
				return 2;
			}
		}
		else if (a == "--verify-only") verifyOnly = true;
		else if (a == "--no-stock-bounds") noStockBounds = true;
		else if (a == "--out") outPath = needVal("--out");
		else if (a == "--warmup") warmup = static_cast<uint32_t>(std::strtoul(needVal("--warmup"), nullptr, 10));
		else if (a == "--iters") iters = std::max<uint32_t>(10u, static_cast<uint32_t>(std::strtoul(needVal("--iters"), nullptr, 10)));
		else if (a == "--adapter") adapterOverride = std::atoi(needVal("--adapter"));
		else if (a == "--stable") stablePowerState = true;
		else if (a == "--help" || a == "-h")
		{
			std::printf(
				"Usage: xefg_layer_bench.exe [--wmma-dir <dir>] [--shapes <graph.tsv>]... [--out <tsv>]\n"
				"                            [--stock-dir <dir> --graph <graph.tsv>] [--layers a,b,c]\n"
				"                            [--data random|saturate|edge] [--verify-only] [--no-stock-bounds]\n"
				"                            [--warmup <N=60>] [--iters <N=100>] [--adapter <idx>]\n");
			return 0;
		}
		else
		{
			std::printf("ERROR: unknown argument: %s\n", a.c_str());
			return 2;
		}
	}

	auto layerAllowed = [&](const char* prog) -> bool {
		if (layerFilter.empty())
			return true;
		for (const auto& f : layerFilter)
			if (f == prog)
				return true;
		return false;
	};

	// 1. Parse --shapes files (or build default assumed 1440p shape set)
	std::vector<xefg_layer_bench::GraphShapes> shapeSets;
	for (const auto& sp : shapeFiles)
	{
		std::ifstream f(sp, std::ios::binary);
		if (!f)
		{
			std::printf("ERROR: cannot open --shapes file: %s\n", sp.string().c_str());
			return 2;
		}
		std::string content((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
		const std::string fallbackRes = xefg_layer_bench::ExtractResLabelFromText(sp.filename().string());
		shapeSets.push_back(xefg_layer_bench::ParseGraphTsvShapes(content, fallbackRes.empty() ? sp.stem().string() : fallbackRes));
	}
	if (shapeSets.empty())
	{
		xefg_layer_bench::GraphShapes def{};
		def.resLabel = "2560x1440_assumed";
		for (const auto& s : kSpecs)
		{
			const bool fullRes = (std::strcmp(s.program, "3ed03daf") == 0);
			def.byProgram[s.program] = { fullRes ? 2560u : 1280u, fullRes ? 1440u : 720u, s.gridZ, 0, 0, s.gridZ };
		}
		shapeSets.push_back(std::move(def));
	}

	// 2. Select adapter & create D3D12 device
	ComPtr<IDXGIFactory6> factory;
	if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) return 1;
	ComPtr<IDXGIAdapter1> chosen;
	DXGI_ADAPTER_DESC1 chosenDesc{};
	uint64_t bestVram = 0;
	for (UINT idx = 0;; ++idx)
	{
		ComPtr<IDXGIAdapter1> cand;
		if (factory->EnumAdapters1(idx, &cand) == DXGI_ERROR_NOT_FOUND) break;
		DXGI_ADAPTER_DESC1 d{};
		cand->GetDesc1(&d);
		if (adapterOverride >= 0)
		{
			if (static_cast<int>(idx) == adapterOverride) { chosen = cand; chosenDesc = d; break; }
			continue;
		}
		if ((d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0) continue;
		if (!chosen || d.DedicatedVideoMemory > bestVram) { chosen = cand; chosenDesc = d; bestVram = d.DedicatedVideoMemory; }
	}
	if (!chosen) { std::printf("ERROR: no hardware adapter\n"); return 1; }

	const std::string archTag = DetectArchTag(chosenDesc);
	const std::string gpuName = adapter_identity::WideToAsciiJson(chosenDesc.Description, 96);
	std::printf("GPU: %s (VEN_%04X DEV_%04X arch=%s)\n", gpuName.c_str(), chosenDesc.VendorId, chosenDesc.DeviceId, archTag.c_str());

	if (outPath.empty())
		outPath = std::filesystem::path("extract_out") / ("layer_bench_" + archTag + ".tsv");
	std::error_code ec;
	if (outPath.has_parent_path())
		std::filesystem::create_directories(outPath.parent_path(), ec);

	ComPtr<ID3D12Device> dev;
	if (FAILED(d3d12dyn::CreateDevice(chosen.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&dev))))
	{
		std::printf("ERROR: D3D12CreateDevice failed\n");
		return 1;
	}
	if (stablePowerState && !xefg_tools::ApplyStablePowerState(dev, chosen.Get(), D3D_FEATURE_LEVEL_12_0))
		return 1;

	D3D12_COMMAND_QUEUE_DESC qd{};
	qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
	ComPtr<ID3D12CommandQueue> queue;
	ComPtr<ID3D12CommandAllocator> alloc;
	ComPtr<ID3D12GraphicsCommandList> list;
	ComPtr<ID3D12Fence> fence;
	if (FAILED(dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue))) ||
	    FAILED(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&alloc))) ||
	    FAILED(dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc.Get(), nullptr, IID_PPV_ARGS(&list))) ||
	    FAILED(dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence))))
		return 1;
	list->Close();
	HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
	uint64_t fenceVal = 0;

	uint64_t freqHz = 0;
	queue->GetTimestampFrequency(&freqHz);
	const double tickToUs = freqHz ? (1.0e6 / double(freqHz)) : 0.0;

	// 3. Probe capabilities (AMD WaveMatrix + SM 6.10)
	const auto probe = xefg_wmma::ProbeNativeD3D12Wmma(dev.Get(), VulkanPolicy::AmdArch::Unknown, wmmaDir, false, false);
	const uint32_t highestSm = probe.highestShaderModel;
	ComPtr<IAmdExtD3DShaderIntrinsics> intrinsics;
	const bool amdIntrOk = EnableAmdIntrinsics(dev.Get(), intrinsics);
	// v17r71: Only run the AMD ext self-test matching the active GPU architecture.
	// Executing gfx12 WMMA self-test (amd_ext) on RDNA 3 (gfx11) is undefined behavior and can
	// trigger a delayed DXGI_ERROR_DEVICE_REMOVED (0x887A0005) before stock-verify.
	const bool tryRdna4SelfTest = amdIntrOk && (archTag == "rdna4");
	const bool tryRdna3SelfTest = amdIntrOk && (archTag == "rdna3");
	const int stRdna4 = tryRdna4SelfTest ? RunSelfTest(dev.Get(), queue.Get(), alloc.Get(), list.Get(), fence.Get(), ev, fenceVal,
	                                                   wmmaDir / L"amd_ext" / L"xefg_amd_ext_selftest.dxil", false) : -1;
	const int stRdna3 = tryRdna3SelfTest ? RunSelfTest(dev.Get(), queue.Get(), alloc.Get(), list.Get(), fence.Get(), ev, fenceVal,
	                                                   wmmaDir / L"amd_ext_rdna3" / L"xefg_amd_ext_selftest_rdna3.dxil", true) : -1;
	const std::string stRdna4Str = tryRdna4SelfTest ? (std::to_string(stRdna4) + "/256") : "skipped";
	const std::string stRdna3Str = tryRdna3SelfTest ? (std::to_string(stRdna3) + "/256") : "skipped";
	std::printf("HighestSM=0x%X | AmdExt=%s | self-test rdna4=%s rdna3=%s\n",
		highestSm, amdIntrOk ? "ON" : "OFF", stRdna4Str.c_str(), stRdna3Str.c_str());

	std::vector<VariantDef> variants = {
		{ "dot4",          "",              ".dxbc", false, true, "" },
		{ "dot4_w64",      "wave64",        ".dxbc", false, std::filesystem::exists(wmmaDir / L"wave64"), "missing wmma\\wave64" },
		{ "dot4_split",    "dot4_split",    ".dxbc", false, std::filesystem::exists(wmmaDir / L"dot4_split"), "missing wmma\\dot4_split" },
		{ "amd_ext",       "amd_ext",       ".dxil", true,  tryRdna4SelfTest && stRdna4 == 256, tryRdna4SelfTest ? "rdna4 self-test != 256" : "skipped on non-rdna4" },
		{ "amd_ext_rdna3", "amd_ext_rdna3", ".dxil", true,  tryRdna3SelfTest && stRdna3 == 256, tryRdna3SelfTest ? "rdna3 self-test != 256" : "skipped on non-rdna3" },
		{ "linalg",        "linalg",        ".dxil", false, probe.sm610Supported && probe.waveMmaS8W64Native && probe.wave64Supported && probe.hasLinAlgShaders, "needs native SM 6.10 Wave64 S8 matrix support and shaders" },
	};

	const std::string defaultVariantName =
		(archTag == "rdna4" && stRdna4 == 256) ? "amd_ext"
		: (archTag == "rdna3" && stRdna3 == 256) ? "amd_ext_rdna3"
		: "dot4";

	ComPtr<ID3D12Resource> magicBuf;
	if (!CreateBuffer(dev.Get(), 4096, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON, magicBuf))
		return 1;

	// Descriptor heap (16 slots: 0..2 = table0 [t0, (t4), u0], 4..6 = table1 [t1, t2, t3])
	D3D12_DESCRIPTOR_HEAP_DESC hd{ D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 64, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0 };
	ComPtr<ID3D12DescriptorHeap> heap;
	if (FAILED(dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&heap)))) return 1;
	const UINT inc = dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
	auto cpuH = [&](UINT i) { D3D12_CPU_DESCRIPTOR_HANDLE h = heap->GetCPUDescriptorHandleForHeapStart(); h.ptr += SIZE_T(i) * inc; return h; };
	auto gpuH = [&](UINT i) { D3D12_GPU_DESCRIPTOR_HANDLE h = heap->GetGPUDescriptorHandleForHeapStart(); h.ptr += UINT64(i) * inc; return h; };

	// ---- v17r58o (Part C2): Real-shape verification against stock DXIL + stock RS ----
	if (!stockDir.empty())
	{
		if (graphFile.empty())
		{
			std::printf("ERROR: --stock-dir requires --graph <graph_*.tsv>\n");
			CloseHandle(ev);
			return 2;
		}
		std::ifstream gf(graphFile, std::ios::binary);
		if (!gf)
		{
			std::printf("ERROR: cannot open --graph file: %s\n", graphFile.string().c_str());
			CloseHandle(ev);
			return 2;
		}
		const std::string gTxt((std::istreambuf_iterator<char>(gf)), std::istreambuf_iterator<char>());
		const auto verifyCases = xefg_layer_bench::ParseGraphVerifyCases(gTxt);
		if (verifyCases.empty())
		{
			std::printf("ERROR: no recognized kLayers dispatches in %s\n", graphFile.string().c_str());
			CloseHandle(ev);
			return 2;
		}
		if (outPath == (std::filesystem::path("extract_out") / ("layer_bench_" + archTag + ".tsv")))
			outPath = std::filesystem::path("extract_out") / ("layer_verify_" + archTag + ".tsv");

		auto dxgiBpt = [](DXGI_FORMAT fmt, uint32_t fallback) noexcept -> uint32_t {
			switch (fmt)
			{
			case DXGI_FORMAT_R32G32B32A32_TYPELESS:
			case DXGI_FORMAT_R32G32B32A32_FLOAT:
			case DXGI_FORMAT_R32G32B32A32_UINT:
			case DXGI_FORMAT_R32G32B32A32_SINT:
				return 16u;
			case DXGI_FORMAT_R16G16B16A16_TYPELESS:
			case DXGI_FORMAT_R16G16B16A16_FLOAT:
			case DXGI_FORMAT_R16G16B16A16_UNORM:
			case DXGI_FORMAT_R16G16B16A16_UINT:
			case DXGI_FORMAT_R16G16B16A16_SNORM:
			case DXGI_FORMAT_R16G16B16A16_SINT:
			case DXGI_FORMAT_R32G32_TYPELESS:
			case DXGI_FORMAT_R32G32_FLOAT:
			case DXGI_FORMAT_R32G32_UINT:
			case DXGI_FORMAT_R32G32_SINT:
				return 8u;
			case DXGI_FORMAT_R10G10B10A2_TYPELESS:
			case DXGI_FORMAT_R10G10B10A2_UNORM:
			case DXGI_FORMAT_R10G10B10A2_UINT:
			case DXGI_FORMAT_R11G11B10_FLOAT:
			case DXGI_FORMAT_R8G8B8A8_TYPELESS:
			case DXGI_FORMAT_R8G8B8A8_UNORM:
			case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:
			case DXGI_FORMAT_R8G8B8A8_UINT:
			case DXGI_FORMAT_R8G8B8A8_SNORM:
			case DXGI_FORMAT_R8G8B8A8_SINT:
			case DXGI_FORMAT_R16G16_TYPELESS:
			case DXGI_FORMAT_R16G16_FLOAT:
			case DXGI_FORMAT_R16G16_UNORM:
			case DXGI_FORMAT_R16G16_UINT:
			case DXGI_FORMAT_R16G16_SNORM:
			case DXGI_FORMAT_R16G16_SINT:
			case DXGI_FORMAT_R32_TYPELESS:
			case DXGI_FORMAT_R32_FLOAT:
			case DXGI_FORMAT_R32_UINT:
			case DXGI_FORMAT_R32_SINT:
				return 4u;
			case DXGI_FORMAT_R8G8_TYPELESS:
			case DXGI_FORMAT_R8G8_UNORM:
			case DXGI_FORMAT_R8G8_UINT:
			case DXGI_FORMAT_R8G8_SNORM:
			case DXGI_FORMAT_R8G8_SINT:
			case DXGI_FORMAT_R16_TYPELESS:
			case DXGI_FORMAT_R16_FLOAT:
			case DXGI_FORMAT_R16_UNORM:
			case DXGI_FORMAT_R16_UINT:
			case DXGI_FORMAT_R16_SNORM:
			case DXGI_FORMAT_R16_SINT:
				return 2u;
			case DXGI_FORMAT_R8_TYPELESS:
			case DXGI_FORMAT_R8_UNORM:
			case DXGI_FORMAT_R8_UINT:
			case DXGI_FORMAT_R8_SNORM:
			case DXGI_FORMAT_R8_SINT:
				return 1u;
			default:
				return fallback;
			}
		};

		constexpr UINT kTable0HeapBase = 0u;
		constexpr UINT kTable1HeapBase = 16u;
		constexpr UINT kMaxTableSlots  = 16u;

		std::vector<xefg_layer_bench::LayerVerifyRow> vRows;
		bool allVerifyOk = true;
		const char* dmName = xefg_layer_bench::VerifyDataModeName(verifyDataMode);
		const HRESULT preVerifyDr = dev->GetDeviceRemovedReason();
		std::printf("stock-verify pre-loop GetDeviceRemovedReason=0x%08X\n", static_cast<unsigned>(preVerifyDr));
		bool loggedFirstDeviceRemovedReason = false;
		auto firstDrSuffix = [&]() -> std::string {
			if (loggedFirstDeviceRemovedReason)
				return {};
			loggedFirstDeviceRemovedReason = true;
			char drBuf[64]{};
			std::snprintf(drBuf, sizeof(drBuf), " [GetDeviceRemovedReason=0x%08X]",
				static_cast<unsigned>(dev->GetDeviceRemovedReason()));
			return drBuf;
		};

		for (const auto& vc : verifyCases)
		{
			if (!layerAllowed(vc.program.c_str()))
				continue;
			const LayerSpec& s = kSpecs[vc.layer1Based - 1u];
			const auto* cl = &xefg_cuda::kLayers[vc.layer1Based - 1u];
			const std::string shapeStr = std::to_string(vc.outW) + "x" + std::to_string(vc.outH);
			const uint32_t outSlot = (s.family == 2) ? 1u : 2u;

			// Load stock DXIL + stock serialized RS (full DXBC container; ExtractRts0 validates RTS0 presence)
			const auto stockDxil = ReadFileBytes(stockDir / (vc.program + ".dxil"));
			if (stockDxil.empty())
			{
				std::printf("VERIFY %s [%s]: MISSING stock DXIL\n", vc.program.c_str(), shapeStr.c_str());
				vRows.push_back({ vc.program, shapeStr, vc.gx, vc.gy, vc.gz, "stock", dmName, "compile_failed", false, 0, 0, 0, "-", false });
				allVerifyOk = false;
				continue;
			}
			const auto stockRsBlob = ReadFileBytes(stockDir / (vc.program + ".rs"));
			const auto& rsBytes = stockRsBlob.empty() ? stockDxil : stockRsBlob;
			const auto rtsSpan = xefg_layer_bench::ExtractRts0(rsBytes);
			ComPtr<ID3D12RootSignature> stockRs;
			ComPtr<ID3D12PipelineState> stockPso;
			if (rtsSpan.empty())
			{
				std::printf("VERIFY %s [%s]: stock ExtractRts0 failed (no RTS0 / truncated DXBC)\n", vc.program.c_str(), shapeStr.c_str());
				vRows.push_back({ vc.program, shapeStr, vc.gx, vc.gy, vc.gz, "stock", dmName, "compile_failed", false, 0, 0, 0, "-", false });
				allVerifyOk = false;
				continue;
			}
			const HRESULT rsHr = dev->CreateRootSignature(0, rsBytes.data(), rsBytes.size(), IID_PPV_ARGS(&stockRs));
			if (FAILED(rsHr))
			{
				const std::string drSuffix = firstDrSuffix();
				std::printf("VERIFY %s [%s]: stock CreateRootSignature failed (hr=0x%08X)%s\n", vc.program.c_str(), shapeStr.c_str(), static_cast<unsigned>(rsHr), drSuffix.c_str());
				vRows.push_back({ vc.program, shapeStr, vc.gx, vc.gy, vc.gz, "stock", dmName, "compile_failed", false, 0, 0, 0, "-", false });
				allVerifyOk = false;
				continue;
			}
			D3D12_COMPUTE_PIPELINE_STATE_DESC spd{};
			spd.pRootSignature = stockRs.Get();
			spd.CS = { stockDxil.data(), stockDxil.size() };
			const HRESULT psoHr = dev->CreateComputePipelineState(&spd, IID_PPV_ARGS(&stockPso));
			if (FAILED(psoHr))
			{
				const std::string drSuffix = firstDrSuffix();
				std::printf("VERIFY %s [%s]: stock CreateComputePipelineState failed (hr=0x%08X)%s\n", vc.program.c_str(), shapeStr.c_str(), static_cast<unsigned>(psoHr), drSuffix.c_str());
				vRows.push_back({ vc.program, shapeStr, vc.gx, vc.gy, vc.gz, "stock", dmName, "compile_failed", false, 0, 0, 0, "-", false });
				allVerifyOk = false;
				continue;
			}

			// Compile eligible candidate variants: amd_ext builds its own RS from the shader blob
			// (matching in-game TryCreateOverrideRootSignature); non-amd_ext uses stockRs.
			std::vector<CompiledVariant> cands;
			for (const auto& vd : variants)
			{
				if (!vd.eligible)
					continue;
				if (!layerAllowed(s.program))
					continue;
				const auto dir = vd.subdir.empty() ? wmmaDir : (wmmaDir / vd.subdir);
				const auto blob = ReadFileBytes(dir / (vc.program + vd.ext));
				if (blob.empty())
					continue;
				CompiledVariant cv{};
				cv.def = &vd;
				if (vd.usesAmdExt)
				{
					const HRESULT candRsHr = dev->CreateRootSignature(0, blob.data(), blob.size(), IID_PPV_ARGS(&cv.rs));
					if (FAILED(candRsHr))
					{
						const std::string drSuffix = firstDrSuffix();
						std::printf("VERIFY %s [%s]: %s CreateRootSignature failed (hr=0x%08X)%s\n",
							vc.program.c_str(), shapeStr.c_str(), vd.name.c_str(), static_cast<unsigned>(candRsHr), drSuffix.c_str());
						vRows.push_back({ vc.program, shapeStr, vc.gx, vc.gy, vc.gz, vd.name, dmName, "compile_failed", false, 0, 0, 0, "-", false });
						allVerifyOk = false;
						continue;
					}
					cv.hasStockBounds = VulkanPolicy::DxbcRootSignatureParamCount(blob.data(), blob.size()) >= 5;
				}
				else
				{
					cv.rs = stockRs;
				}
				D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
				pd.pRootSignature = cv.rs.Get();
				pd.CS = { blob.data(), blob.size() };
				const HRESULT candPsoHr = dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&cv.pso));
				if (FAILED(candPsoHr))
				{
					const std::string drSuffix = firstDrSuffix();
					std::printf("VERIFY %s [%s]: %s CreateComputePipelineState failed (hr=0x%08X)%s\n",
						vc.program.c_str(), shapeStr.c_str(), vd.name.c_str(), static_cast<unsigned>(candPsoHr), drSuffix.c_str());
					vRows.push_back({ vc.program, shapeStr, vc.gx, vc.gy, vc.gz, vd.name, dmName, "compile_failed", false, 0, 0, 0, "-", false });
					allVerifyOk = false;
					continue;
				}
				cands.push_back(std::move(cv));
			}

			const uint32_t outSlices = OutputSlices(s);
			DXGI_FORMAT outFmt = OutputFormat(s);
			for (const auto& b : vc.bindings)
			{
				if (b.tableParam == 0u && b.isUav && b.slotIndex == outSlot && b.fmt != 0u)
				{
					outFmt = static_cast<DXGI_FORMAT>(b.fmt);
					break;
				}
			}
			const uint32_t outBpt = dxgiBpt(outFmt, OutputBytesPerTexel(s));
			const uint32_t wElems = WeightElementCount(s);
			const uint32_t sbElems = ScaleBiasElementCount(s);

			ComPtr<ID3D12Resource> refOut, wBuf, sBuf, bBuf;
			if (!CreateTexArray(dev.Get(), vc.outW, vc.outH, static_cast<uint16_t>(outSlices), outFmt, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, refOut) ||
			    !CreateBuffer(dev.Get(), uint64_t(wElems) * 16ull, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, wBuf) ||
			    !CreateBuffer(dev.Get(), uint64_t(sbElems) * 16ull, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, sBuf) ||
			    !CreateBuffer(dev.Get(), uint64_t(sbElems) * 16ull, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, bBuf))
			{
				allVerifyOk = false;
				continue;
			}

			ComPtr<ID3D12Resource> wUp, sUp, bUp;
			if (!CreateBuffer(dev.Get(), uint64_t(wElems) * 16ull, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, wUp) ||
			    !CreateBuffer(dev.Get(), uint64_t(sbElems) * 16ull, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, sUp) ||
			    !CreateBuffer(dev.Get(), uint64_t(sbElems) * 16ull, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, bUp))
			{
				allVerifyOk = false;
				continue;
			}
			uint32_t rng = 0x2468ACE1u ^ uint32_t(vc.layer1Based << 8);
			auto nxt = [&]() { return rng = rng * 1664525u + 1013904223u; };
			{
				uint8_t* wp = nullptr;
				wUp->Map(0, nullptr, reinterpret_cast<void**>(&wp));
				for (uint64_t j = 0; j < uint64_t(wElems) * 16ull; ++j)
				{
					if (verifyDataMode == xefg_layer_bench::VerifyDataMode::Saturate)
						wp[j] = static_cast<uint8_t>(int8_t(64));
					else
						wp[j] = static_cast<uint8_t>(int8_t(int(nxt() >> 24) % 63 - 31));
				}
				wUp->Unmap(0, nullptr);
			}
			{
				uint8_t* sp = nullptr; uint8_t* bp = nullptr;
				sUp->Map(0, nullptr, reinterpret_cast<void**>(&sp));
				bUp->Map(0, nullptr, reinterpret_cast<void**>(&bp));
				if (s.family == 2)
				{
					auto* si = reinterpret_cast<int32_t*>(sp);
					auto* bi = reinterpret_cast<int32_t*>(bp);
					for (uint32_t j = 0; j < sbElems * 4u; ++j)
					{
						si[j] = (verifyDataMode == xefg_layer_bench::VerifyDataMode::Saturate) ? 16 : int32_t(int(nxt() & 63u) - 32);
						bi[j] = (verifyDataMode == xefg_layer_bench::VerifyDataMode::Saturate) ? 64 : 0x20000000;
					}
				}
				else
				{
					auto* sf = reinterpret_cast<float*>(sp);
					auto* bf = reinterpret_cast<float*>(bp);
					const float base = 0.25f / (float(s.inSlices) * 16.0f * 9.0f * 4.0f);
					for (uint32_t j = 0; j < sbElems * 4u; ++j)
					{
						sf[j] = (verifyDataMode == xefg_layer_bench::VerifyDataMode::Saturate) ? 0.05f : (base * (0.5f + float(nxt() & 255u) / 255.0f));
						bf[j] = float(int(nxt() & 63u) - 32) * 0.125f;
					}
				}
				sUp->Unmap(0, nullptr);
				bUp->Unmap(0, nullptr);
			}

			alloc->Reset();
			list->Reset(alloc.Get(), nullptr);
			list->CopyResource(wBuf.Get(), wUp.Get());
			list->CopyResource(sBuf.Get(), sUp.Get());
			list->CopyResource(bBuf.Get(), bUp.Get());
			Transition(list.Get(), wBuf.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
			Transition(list.Get(), sBuf.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
			Transition(list.Get(), bBuf.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

			auto fillTex = [&](ID3D12Resource* dst, uint32_t tw, uint32_t th, uint32_t ts, uint32_t bpt, uint32_t seed, ComPtr<ID3D12Resource>& upOut) -> bool {
				const auto td = dst->GetDesc();
				std::vector<D3D12_PLACED_SUBRESOURCE_FOOTPRINT> fps(ts);
				UINT64 total = 0;
				dev->GetCopyableFootprints(&td, 0, ts, 0, fps.data(), nullptr, nullptr, &total);
				if (!CreateBuffer(dev.Get(), total, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, upOut)) return false;
				uint8_t* m = nullptr;
				upOut->Map(0, nullptr, reinterpret_cast<void**>(&m));
				uint32_t r2 = seed;
				auto nxt2 = [&]() { return r2 = r2 * 1664525u + 1013904223u; };
				for (uint32_t z = 0; z < ts; ++z)
				{
					for (uint32_t y = 0; y < th; ++y)
					{
						uint8_t* row = m + fps[z].Offset + size_t(y) * fps[z].Footprint.RowPitch;
						const bool edgeY = (y < 4u || y + 4u >= th);
						for (uint32_t x = 0; x < tw; ++x)
						{
							const bool edgeXY = edgeY || (x < 4u || x + 4u >= tw);
							for (uint32_t b = 0; b < bpt; ++b)
							{
								uint8_t val = 0u;
								if (verifyDataMode == xefg_layer_bench::VerifyDataMode::Random)
									val = static_cast<uint8_t>(nxt2() >> 24);
								else if (verifyDataMode == xefg_layer_bench::VerifyDataMode::Saturate)
									val = static_cast<uint8_t>(int8_t(127));
								else
									val = edgeXY ? static_cast<uint8_t>(nxt2() >> 24) : 0u;
								row[size_t(x) * bpt + b] = val;
							}
						}
					}
				}
				upOut->Unmap(0, nullptr);
				for (uint32_t z = 0; z < ts; ++z)
				{
					D3D12_TEXTURE_COPY_LOCATION sl{ upOut.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT };
					sl.PlacedFootprint = fps[z];
					D3D12_TEXTURE_COPY_LOCATION dl{ dst, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX };
					dl.SubresourceIndex = z;
					list->CopyTextureRegion(&dl, 0, 0, 0, &sl, nullptr);
				}
				Transition(list.Get(), dst, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
				return true;
			};

			struct BoundRes
			{
				xefg_layer_bench::GraphBindingSpec spec{};
				ComPtr<ID3D12Resource> res;
				ComPtr<ID3D12Resource> up;
				DXGI_FORMAT texFmt{ DXGI_FORMAT_UNKNOWN };
			};
			std::vector<BoundRes> boundInputs;
			bool resOk = true;

			// Build every resource & descriptor directly from TSV pX[k]=(WxH,fmt) tokens
			for (const auto& b : vc.bindings)
			{
				if (b.slotIndex >= kMaxTableSlots || b.tableParam > 1u)
					continue;
				if (b.tableParam == 0u && b.isUav && b.slotIndex == outSlot)
					continue; // output UAV bound per pass via bindOutDesc

				if (b.tableParam == 1u)
				{
					ID3D12Resource* bufPtr = nullptr;
					uint32_t elems = b.w;
					if (b.slotIndex == 0u) { bufPtr = wBuf.Get(); elems = std::max(elems, wElems); }
					else if (b.slotIndex == 1u) { bufPtr = sBuf.Get(); elems = std::max(elems, sbElems); }
					else if (b.slotIndex == 2u) { bufPtr = bBuf.Get(); elems = std::max(elems, sbElems); }
					if (bufPtr)
					{
						D3D12_SHADER_RESOURCE_VIEW_DESC bsrv{};
						bsrv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
						bsrv.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
						bsrv.Buffer = { 0, elems, 16, D3D12_BUFFER_SRV_FLAG_NONE };
						dev->CreateShaderResourceView(bufPtr, &bsrv, cpuH(kTable1HeapBase + b.slotIndex));
					}
					continue;
				}

				// tableParam == 0 non-output resource
				BoundRes br{};
				br.spec = b;
				if (b.isBuffer)
				{
					const uint64_t bytes = uint64_t(b.w) * 16ull;
					const D3D12_RESOURCE_FLAGS rflags = b.isUav ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE;
					const D3D12_RESOURCE_STATES dstState = b.isUav ? D3D12_RESOURCE_STATE_UNORDERED_ACCESS : D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
					if (!CreateBuffer(dev.Get(), bytes, D3D12_HEAP_TYPE_DEFAULT, rflags, D3D12_RESOURCE_STATE_COPY_DEST, br.res) ||
					    !CreateBuffer(dev.Get(), bytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, br.up))
					{
						resOk = false;
						break;
					}
					uint8_t* mp = nullptr;
					br.up->Map(0, nullptr, reinterpret_cast<void**>(&mp));
					std::memset(mp, 0, bytes);
					br.up->Unmap(0, nullptr);
					list->CopyResource(br.res.Get(), br.up.Get());
					Transition(list.Get(), br.res.Get(), D3D12_RESOURCE_STATE_COPY_DEST, dstState);
					if (b.isUav)
					{
						D3D12_UNORDERED_ACCESS_VIEW_DESC buav{};
						buav.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
						buav.Buffer = { 0, b.w, 16, 0, D3D12_BUFFER_UAV_FLAG_NONE };
						dev->CreateUnorderedAccessView(br.res.Get(), nullptr, &buav, cpuH(kTable0HeapBase + b.slotIndex));
					}
					else
					{
						D3D12_SHADER_RESOURCE_VIEW_DESC bsrv{};
						bsrv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
						bsrv.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
						bsrv.Buffer = { 0, b.w, 16, D3D12_BUFFER_SRV_FLAG_NONE };
						dev->CreateShaderResourceView(br.res.Get(), &bsrv, cpuH(kTable0HeapBase + b.slotIndex));
					}
				}
				else
				{
					br.texFmt = (b.fmt != 0u) ? static_cast<DXGI_FORMAT>(b.fmt) : DXGI_FORMAT_R32G32B32A32_UINT;
					const uint32_t texBpt = dxgiBpt(br.texFmt, 16u);
					const uint32_t texSlices = s.inSlices;
					const D3D12_RESOURCE_FLAGS rflags = b.isUav ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE;
					if (!CreateTexArray(dev.Get(), b.w, b.h, static_cast<uint16_t>(texSlices), br.texFmt, rflags, D3D12_RESOURCE_STATE_COPY_DEST, br.res))
					{
						resOk = false;
						break;
					}
					// U-Net Pool/Conv repeats input at p0[0] and p0[1]; Decoder uses p0[0]=in, p0[1]=skip
					const uint32_t seed = (b.slotIndex == 0u || (s.family != 1 && b.slotIndex == 1u))
					                    ? 0xCAFEBABEu
					                    : (0xBEEF1234u ^ b.slotIndex);
					if (!fillTex(br.res.Get(), b.w, b.h, texSlices, texBpt, seed, br.up))
					{
						resOk = false;
						break;
					}
					if (b.isUav)
					{
						Transition(list.Get(), br.res.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
						D3D12_UNORDERED_ACCESS_VIEW_DESC uav{};
						uav.Format = br.texFmt;
						uav.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
						uav.Texture2DArray = { 0, 0, texSlices, 0 };
						dev->CreateUnorderedAccessView(br.res.Get(), nullptr, &uav, cpuH(kTable0HeapBase + b.slotIndex));
					}
					else
					{
						D3D12_SHADER_RESOURCE_VIEW_DESC srv{};
						srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
						srv.Format = br.texFmt;
						srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
						srv.Texture2DArray = { 0, 1, 0, texSlices, 0, 0.0f };
						dev->CreateShaderResourceView(br.res.Get(), &srv, cpuH(kTable0HeapBase + b.slotIndex));
					}
				}
				boundInputs.push_back(std::move(br));
			}
			if (!resOk)
			{
				allVerifyOk = false;
				continue;
			}

			// Fallback if table 1 tokens were absent from TSV
			if (vc.bindings.empty())
			{
				D3D12_SHADER_RESOURCE_VIEW_DESC bsrv{};
				bsrv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
				bsrv.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
				bsrv.Buffer = { 0, wElems, 16, D3D12_BUFFER_SRV_FLAG_NONE };
				dev->CreateShaderResourceView(wBuf.Get(), &bsrv, cpuH(kTable1HeapBase + 0u));
				bsrv.Buffer.NumElements = sbElems;
				dev->CreateShaderResourceView(sBuf.Get(), &bsrv, cpuH(kTable1HeapBase + 1u));
				dev->CreateShaderResourceView(bBuf.Get(), &bsrv, cpuH(kTable1HeapBase + 2u));
			}

			auto bindOutDesc = [&](ID3D12Resource* oTex) {
				D3D12_UNORDERED_ACCESS_VIEW_DESC uav{};
				uav.Format = outFmt;
				uav.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
				uav.Texture2DArray = { 0, 0, outSlices, 0 };
				dev->CreateUnorderedAccessView(oTex, nullptr, &uav, cpuH(kTable0HeapBase + outSlot));
			};

			uint32_t cWords[16]{};
			uint32_t numConsts = 0;
			if (!vc.rootConsts.empty())
			{
				numConsts = static_cast<uint32_t>(std::min<size_t>(vc.rootConsts.size(), 16u));
				for (uint32_t ci = 0; ci < numConsts; ++ci)
					cWords[ci] = vc.rootConsts[ci];
			}
			else
			{
				numConsts = (s.family == 2) ? 12u : 4u;
				FillLayerConstants(s, vc.outW, vc.outH, cWords, false);
			}

			const auto od = refOut->GetDesc();
			std::vector<D3D12_PLACED_SUBRESOURCE_FOOTPRINT> outFps(outSlices);
			UINT64 outTotal = 0;
			dev->GetCopyableFootprints(&od, 0, outSlices, 0, outFps.data(), nullptr, nullptr, &outTotal);
			std::vector<uint64_t> fpOffsets(outSlices);
			std::vector<uint32_t> fpPitches(outSlices);
			for (uint32_t z = 0; z < outSlices; ++z)
			{
				fpOffsets[z] = outFps[z].Offset;
				fpPitches[z] = outFps[z].Footprint.RowPitch;
			}
			ComPtr<ID3D12Resource> refRb, candRb;
			if (!CreateBuffer(dev.Get(), outTotal, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, refRb) ||
			    !CreateBuffer(dev.Get(), outTotal, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, candRb))
			{
				allVerifyOk = false;
				continue;
			}

			// Dispatch stock reference with exact stock grid & stock RS
			ID3D12DescriptorHeap* heaps[] = { heap.Get() };
			bindOutDesc(refOut.Get());
			list->SetDescriptorHeaps(1, heaps);
			list->SetComputeRootSignature(stockRs.Get());
			list->SetPipelineState(stockPso.Get());
			list->SetComputeRootDescriptorTable(0, gpuH(kTable0HeapBase));
			list->SetComputeRootDescriptorTable(1, gpuH(kTable1HeapBase));
			if (numConsts > 0u)
				list->SetComputeRoot32BitConstants(2, numConsts, cWords, 0);
			list->Dispatch(vc.gx, vc.gy, vc.gz);
			UavBarrier(list.Get());
			Transition(list.Get(), refOut.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
			for (uint32_t z = 0; z < outSlices; ++z)
			{
				D3D12_TEXTURE_COPY_LOCATION sl{ refOut.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX };
				sl.SubresourceIndex = z;
				D3D12_TEXTURE_COPY_LOCATION dl{ refRb.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT };
				dl.PlacedFootprint = outFps[z];
				list->CopyTextureRegion(&dl, 0, 0, 0, &sl, nullptr);
			}
			if (!SubmitAndWait(queue.Get(), list.Get(), fence.Get(), ev, fenceVal)) { allVerifyOk = false; continue; }

			const uint8_t* refPtr = nullptr;
			refRb->Map(0, nullptr, reinterpret_cast<void**>(const_cast<uint8_t**>(&refPtr)));

			const UINT stockW = vc.gx * cl->intelW;
			const UINT stockH = vc.gy * cl->intelH;
			const bool dispatchShapeOk = xefg_cuda::DispatchShapeOk(*cl, vc.gx, vc.gy, vc.gz);

			std::printf("VERIFY %s [out=%s, stock_grid=%ux%ux%u, data=%s]:\n",
				vc.program.c_str(), shapeStr.c_str(), vc.gx, vc.gy, vc.gz, dmName);

			for (size_t ci = 0; ci < cands.size(); ++ci)
			{
				const auto& cv = cands[ci];
				// Match wmma_route.cpp:1046-1048: partial-tile ceil dispatch requires an amd_ext 5-param RS
				// (StockBounds b1) unless --no-stock-bounds is set to reproduce hybrid / dot4-hot strict divisibility.
				const bool allowPartialTiles = cv.def->usesAmdExt && cv.hasStockBounds && !noStockBounds;
				const auto grid = VulkanPolicy::ComputeWmmaDispatchGrid(
					vc.gx, vc.gy, cl->intelW, cl->intelH, cl->tileW, cl->tileH, allowPartialTiles);
				if (!dispatchShapeOk || !grid.ok)
				{
					std::printf("  %-14s skipped_reject (%ux%u vs tile %ux%u)\n",
						cv.def->name.c_str(), stockW, stockH, cl->tileW, cl->tileH);
					vRows.push_back({ vc.program, shapeStr, vc.gx, vc.gy, vc.gz, cv.def->name, dmName,
						"skipped_reject", false, 0, uint64_t(vc.outW) * vc.outH * outSlices, 0, "-", false });
					continue;
				}

				ComPtr<ID3D12Resource> candOut;
				if (!CreateTexArray(dev.Get(), vc.outW, vc.outH, static_cast<uint16_t>(outSlices), outFmt, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, candOut))
				{
					vRows.push_back({ vc.program, shapeStr, vc.gx, vc.gy, vc.gz, cv.def->name, dmName, "exec_failed", false, 0, 0, 0, "-", false });
					allVerifyOk = false;
					continue;
				}

				alloc->Reset();
				list->Reset(alloc.Get(), nullptr);
				bindOutDesc(candOut.Get());
				list->SetDescriptorHeaps(1, heaps);
				list->SetComputeRootSignature(cv.rs.Get());
				list->SetPipelineState(cv.pso.Get());
				list->SetComputeRootDescriptorTable(0, gpuH(kTable0HeapBase));
				list->SetComputeRootDescriptorTable(1, gpuH(kTable1HeapBase));
				if (numConsts > 0u)
					list->SetComputeRoot32BitConstants(2, numConsts, cWords, 0);
				if (cv.def->usesAmdExt)
				{
					list->SetComputeRootUnorderedAccessView(3, magicBuf->GetGPUVirtualAddress());
					if (cv.hasStockBounds)
					{
						const uint32_t stockBounds[2] = { grid.stockW, grid.stockH };
						list->SetComputeRoot32BitConstants(4, 2, stockBounds, 0);
					}
				}
				list->Dispatch(grid.gx, grid.gy, cl->gridZ);
				UavBarrier(list.Get());
				Transition(list.Get(), candOut.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
				for (uint32_t z = 0; z < outSlices; ++z)
				{
					D3D12_TEXTURE_COPY_LOCATION sl{ candOut.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX };
					sl.SubresourceIndex = z;
					D3D12_TEXTURE_COPY_LOCATION dl{ candRb.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT };
					dl.PlacedFootprint = outFps[z];
					list->CopyTextureRegion(&dl, 0, 0, 0, &sl, nullptr);
				}
				if (!SubmitAndWait(queue.Get(), list.Get(), fence.Get(), ev, fenceVal))
				{
					vRows.push_back({ vc.program, shapeStr, vc.gx, vc.gy, vc.gz, cv.def->name, dmName, "exec_failed", false, 0, 0, 0, "-", false });
					allVerifyOk = false;
					continue;
				}

				const uint8_t* candPtr = nullptr;
				candRb->Map(0, nullptr, reinterpret_cast<void**>(const_cast<uint8_t**>(&candPtr)));
				const auto diff = xefg_layer_bench::EvaluateVerifyTexelDiff(
					refPtr, fpOffsets.data(), fpPitches.data(),
					candPtr, fpOffsets.data(), fpPitches.data(),
					vc.outW, vc.outH, outSlices, outBpt, cl->tileW, cl->tileH);
				candRb->Unmap(0, nullptr);

				const std::string firstStr = diff.match ? "-" :
					(std::to_string(diff.firstX) + "," + std::to_string(diff.firstY) + "," + std::to_string(diff.firstZ));
				std::printf("  %-14s %-8s diff=%llu/%llu max_abs=%u first=%s edge_only=%d\n",
					cv.def->name.c_str(), diff.match ? "EXACT" : "MISMATCH",
					static_cast<unsigned long long>(diff.diffTexels),
					static_cast<unsigned long long>(diff.totalTexels),
					diff.maxAbs, firstStr.c_str(), diff.edgeOnly ? 1 : 0);
				if (!diff.match)
					allVerifyOk = false;
				vRows.push_back({ vc.program, shapeStr, vc.gx, vc.gy, vc.gz, cv.def->name, dmName,
					"ok", diff.match, diff.diffTexels, diff.totalTexels, diff.maxAbs, firstStr, diff.edgeOnly });
			}
			refRb->Unmap(0, nullptr);
		}

		const std::string hdr = std::string("v17r63 XeFgLayerBench stock-verify arch=") + archTag + " gpu=" + gpuName +
			" data=" + dmName + " stock_bounds=" + (noStockBounds ? "off" : "on") +
			" graph=" + graphFile.filename().string();
		const std::string tsv = xefg_layer_bench::FormatLayerVerifyTsv(vRows, hdr);
		std::ofstream outF(outPath, std::ios::binary | std::ios::trunc);
		if (!outF)
		{
			std::printf("ERROR: failed to write %s\n", outPath.string().c_str());
			CloseHandle(ev);
			return 1;
		}
		outF.write(tsv.data(), static_cast<std::streamsize>(tsv.size()));
		outF.flush();
		CloseHandle(ev);
		std::printf("\nWrote %s (%zu rows). Result: %s\n", outPath.string().c_str(), vRows.size(), allVerifyOk ? "ALL OK" : "MISMATCH");
		return allVerifyOk ? 0 : 1;
	}

	std::vector<xefg_layer_bench::BenchRow> allRows;
	bool allOk = true;

	for (const auto& s : kSpecs)
	{
		if (!layerAllowed(s.program))
			continue;
		std::printf("\n=== Layer %s (family=%u in=%u out=%u pool=%u zSplit=%u) ===\n",
			s.program, s.family, s.inSlices, s.outSlices, s.pool, s.zSplit);

		// Compile all eligible variants for this layer
		std::vector<CompiledVariant> compiled;
		for (const auto& vd : variants)
		{
			if (!vd.eligible) continue;
			const auto path = vd.subdir.empty() ? (wmmaDir / (std::string(s.program) + vd.ext))
			                                    : (wmmaDir / vd.subdir / (std::string(s.program) + vd.ext));
			const auto blob = ReadFileBytes(path);
			if (blob.empty()) continue;

			CompiledVariant cv{};
			cv.def = &vd;
			if (vd.usesAmdExt)
			{
				if (FAILED(dev->CreateRootSignature(0, blob.data(), blob.size(), IID_PPV_ARGS(&cv.rs))))
					continue;
			}
			else
			{
				if (!CreateLayerRootSig(dev.Get(), s.family, false, cv.rs))
					continue;
			}
			D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
			pd.pRootSignature = cv.rs.Get();
			pd.CS = { blob.data(), blob.size() };
			if (FAILED(dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&cv.pso))))
				continue;
			compiled.push_back(std::move(cv));
		}

		if (compiled.empty() || compiled[0].def->name != "dot4")
		{
			std::printf("  ERROR: dot4 reference shader missing for %s\n", s.program);
			allOk = false;
			continue;
		}

		// Helper to run one verification pass (full, small, or negative control on small) at 333x197
		auto runVerifyPass = [&](bool smallDataset, bool negativeControl) -> bool {
			constexpr uint32_t vW = 333u, vH = 197u;
			const bool smallFlow = smallDataset && s.family == 2;
			const int inputAmplitude = smallFlow ? 4 : 16;
			const int weightAmplitude = smallFlow ? 3 : (smallDataset ? 15 : 31);
			const uint32_t inW = (s.family == 0 && s.pool) ? (vW * 2u) : (s.family == 1 ? ((vW + 1u) / 2u) : vW);
			const uint32_t inH = (s.family == 0 && s.pool) ? (vH * 2u) : (s.family == 1 ? ((vH + 1u) / 2u) : vH);
			const uint32_t outSlices = OutputSlices(s);
			const DXGI_FORMAT outFmt = OutputFormat(s);
			const uint32_t bpt = OutputBytesPerTexel(s);
			const uint32_t wElems = WeightElementCount(s);
			const uint32_t sbElems = ScaleBiasElementCount(s);

			ComPtr<ID3D12Resource> inTex, skipTex, refOut, candOut, wBuf, sBuf, bBuf;
			if (!CreateTexArray(dev.Get(), inW, inH, s.inSlices, DXGI_FORMAT_R32G32B32A32_UINT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, inTex) ||
			    !CreateTexArray(dev.Get(), vW, vH, static_cast<uint16_t>(outSlices), outFmt, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, refOut) ||
			    !CreateTexArray(dev.Get(), vW, vH, static_cast<uint16_t>(outSlices), outFmt, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, candOut) ||
			    !CreateBuffer(dev.Get(), uint64_t(wElems) * 16ull, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, wBuf) ||
			    !CreateBuffer(dev.Get(), uint64_t(sbElems) * 16ull, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, sBuf) ||
			    !CreateBuffer(dev.Get(), uint64_t(sbElems) * 16ull, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, bBuf))
				return false;
			if (s.family == 1 && !CreateTexArray(dev.Get(), vW, vH, s.inSlices, DXGI_FORMAT_R32G32B32A32_UINT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, skipTex))
				return false;

			auto uploadTex = [&](ID3D12Resource* dst, uint32_t tw, uint32_t th, uint32_t ts, uint32_t seed, ComPtr<ID3D12Resource>& upOut) -> bool {
				const auto td = dst->GetDesc();
				std::vector<D3D12_PLACED_SUBRESOURCE_FOOTPRINT> fps(ts);
				UINT64 total = 0;
				dev->GetCopyableFootprints(&td, 0, ts, 0, fps.data(), nullptr, nullptr, &total);
				if (!CreateBuffer(dev.Get(), total, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, upOut)) return false;
				uint8_t* m = nullptr;
				upOut->Map(0, nullptr, reinterpret_cast<void**>(&m));
				uint32_t rng = seed;
				auto nxt = [&]() { return rng = rng * 1664525u + 1013904223u; };
				for (uint32_t z = 0; z < ts; ++z)
				{
					for (uint32_t y = 0; y < th; ++y)
					{
						uint8_t* row = m + fps[z].Offset + size_t(y) * fps[z].Footprint.RowPitch;
						for (uint32_t x = 0; x < tw * 16u; ++x)
							row[x] = smallDataset ? static_cast<uint8_t>(int8_t(int(nxt() >> 24) % (2 * inputAmplitude + 1) - inputAmplitude)) : static_cast<uint8_t>(nxt() >> 24);
					}
				}
				upOut->Unmap(0, nullptr);
				for (uint32_t z = 0; z < ts; ++z)
				{
					D3D12_TEXTURE_COPY_LOCATION sl{ upOut.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT };
					sl.PlacedFootprint = fps[z];
					D3D12_TEXTURE_COPY_LOCATION dl{ dst, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX };
					dl.SubresourceIndex = z;
					list->CopyTextureRegion(&dl, 0, 0, 0, &sl, nullptr);
				}
				Transition(list.Get(), dst, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
				return true;
			};

			ComPtr<ID3D12Resource> inUp, skipUp, wUp, wUpNeg, sUp, bUp;
			if (!CreateBuffer(dev.Get(), uint64_t(wElems) * 16ull, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, wUp) ||
			    !CreateBuffer(dev.Get(), uint64_t(sbElems) * 16ull, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, sUp) ||
			    !CreateBuffer(dev.Get(), uint64_t(sbElems) * 16ull, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, bUp))
				return false;

			uint32_t rng = 0x13579BDFu ^ uint32_t(s.inSlices << 8) ^ uint32_t(s.outSlices);
			auto nxt = [&]() { return rng = rng * 1664525u + 1013904223u; };
			{
				uint8_t* wp = nullptr;
				wUp->Map(0, nullptr, reinterpret_cast<void**>(&wp));
				for (uint64_t j = 0; j < uint64_t(wElems) * 16ull; ++j)
					wp[j] = static_cast<uint8_t>(int8_t(int(nxt() >> 24) % (2 * weightAmplitude + 1) - weightAmplitude));
				wUp->Unmap(0, nullptr);
			}
			{
				uint8_t* sp = nullptr; uint8_t* bp = nullptr;
				sUp->Map(0, nullptr, reinterpret_cast<void**>(&sp));
				bUp->Map(0, nullptr, reinterpret_cast<void**>(&bp));
				if (s.family == 2)
				{
					auto* si = reinterpret_cast<int32_t*>(sp);
					auto* bi = reinterpret_cast<int32_t*>(bp);
					for (uint32_t j = 0; j < sbElems * 4u; ++j)
					{
						si[j] = int32_t(int(nxt() & 63u) - 32);
						// With the full multiplier, +16 times any input vanishes modulo 2^32.
						// Match the positive multiplier and retain sensitivity in the small control.
						bi[j] = smallFlow ? 64 : 0x20000000;
					}
				}
				else
				{
					auto* sf = reinterpret_cast<float*>(sp);
					auto* bf = reinterpret_cast<float*>(bp);
					const float base = (smallDataset ? 1.0f : 0.25f) / (float(s.inSlices) * 16.0f * 9.0f * 4.0f);
					for (uint32_t j = 0; j < sbElems * 4u; ++j)
					{
						sf[j] = base * (0.5f + float(nxt() & 255u) / 255.0f);
						bf[j] = float(int(nxt() & 63u) - 32) * 0.125f;
					}
				}
				sUp->Unmap(0, nullptr);
				bUp->Unmap(0, nullptr);
			}

			alloc->Reset();
			list->Reset(alloc.Get(), nullptr);
			if (!uploadTex(inTex.Get(), inW, inH, s.inSlices, 0xCAFEBABEu, inUp)) return false;
			if (s.family == 1 && !uploadTex(skipTex.Get(), vW, vH, s.inSlices, 0xBEEF1234u, skipUp)) return false;
			list->CopyResource(wBuf.Get(), wUp.Get());
			list->CopyResource(sBuf.Get(), sUp.Get());
			list->CopyResource(bBuf.Get(), bUp.Get());
			Transition(list.Get(), wBuf.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
			Transition(list.Get(), sBuf.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
			Transition(list.Get(), bBuf.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

			auto bindDescriptors = [&](ID3D12Resource* outTex) {
				D3D12_SHADER_RESOURCE_VIEW_DESC srv{};
				srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
				srv.Format = DXGI_FORMAT_R32G32B32A32_UINT;
				srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
				srv.Texture2DArray = { 0, 1, 0, s.inSlices, 0, 0.0f };
				dev->CreateShaderResourceView(inTex.Get(), &srv, cpuH(0));
				if (s.family == 1)
					dev->CreateShaderResourceView(skipTex.Get(), &srv, cpuH(1));
				else if (s.family == 0)
					dev->CreateShaderResourceView(nullptr, &srv, cpuH(1)); // unused t4 slot, null SRV like an unbound input
				D3D12_UNORDERED_ACCESS_VIEW_DESC uav{};
				uav.Format = outFmt;
				uav.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
				uav.Texture2DArray = { 0, 0, outSlices, 0 };
				dev->CreateUnorderedAccessView(outTex, nullptr, &uav, cpuH(s.family != 2 ? 2u : 1u));

				D3D12_SHADER_RESOURCE_VIEW_DESC bsrv{};
				bsrv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
				bsrv.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
				bsrv.Buffer = { 0, wElems, 16, D3D12_BUFFER_SRV_FLAG_NONE };
				dev->CreateShaderResourceView(wBuf.Get(), &bsrv, cpuH(4));
				bsrv.Buffer.NumElements = sbElems;
				dev->CreateShaderResourceView(sBuf.Get(), &bsrv, cpuH(5));
				dev->CreateShaderResourceView(bBuf.Get(), &bsrv, cpuH(6));
			};

			uint32_t cWords[12]{};
			FillLayerConstants(s, vW, vH, cWords, smallDataset && s.family == 2);
			uint32_t gx = 0, gy = 0, gz = 0;
			ComputeDispatchGrid(s, vW, vH, gx, gy, gz);

			// Readback footprints
			const auto od = refOut->GetDesc();
			std::vector<D3D12_PLACED_SUBRESOURCE_FOOTPRINT> outFps(outSlices);
			UINT64 outTotal = 0;
			dev->GetCopyableFootprints(&od, 0, outSlices, 0, outFps.data(), nullptr, nullptr, &outTotal);
			ComPtr<ID3D12Resource> refRb, candRb;
			if (!CreateBuffer(dev.Get(), outTotal, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, refRb) ||
			    !CreateBuffer(dev.Get(), outTotal, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, candRb))
				return false;

			// Run reference dot4
			bindDescriptors(refOut.Get());
			ID3D12DescriptorHeap* heaps[] = { heap.Get() };
			list->SetDescriptorHeaps(1, heaps);
			list->SetComputeRootSignature(compiled[0].rs.Get());
			list->SetPipelineState(compiled[0].pso.Get());
			list->SetComputeRootDescriptorTable(0, gpuH(0));
			list->SetComputeRootDescriptorTable(1, gpuH(4));
			list->SetComputeRoot32BitConstants(2, (s.family == 2) ? 12u : 4u, cWords, 0);
			list->Dispatch(gx, gy, gz);
			UavBarrier(list.Get());
			Transition(list.Get(), refOut.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
			for (uint32_t z = 0; z < outSlices; ++z)
			{
				D3D12_TEXTURE_COPY_LOCATION sl{ refOut.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX };
				sl.SubresourceIndex = z;
				D3D12_TEXTURE_COPY_LOCATION dl{ refRb.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT };
				dl.PlacedFootprint = outFps[z];
				list->CopyTextureRegion(&dl, 0, 0, 0, &sl, nullptr);
			}
			if (!SubmitAndWait(queue.Get(), list.Get(), fence.Get(), ev, fenceVal)) return false;

			const uint64_t logicalBytes = uint64_t(vW) * vH * outSlices * bpt;
			const uint8_t* refPtr = nullptr;
			refRb->Map(0, nullptr, reinterpret_cast<void**>(const_cast<uint8_t**>(&refPtr)));
			uint64_t clampedRef = 0;
			for (uint32_t z = 0; z < outSlices; ++z)
				for (uint32_t y = 0; y < vH; ++y)
				{
					const uint8_t* row = refPtr + outFps[z].Offset + size_t(y) * outFps[z].Footprint.RowPitch;
					for (uint32_t x = 0; x < vW * bpt; ++x)
					{
						const int8_t v = static_cast<int8_t>(row[x]);
						if (v == 127 || v <= -127) ++clampedRef;
					}
				}
			const double clampPct = 100.0 * double(clampedRef) / double(std::max<uint64_t>(logicalBytes, 1ull));
			if (!negativeControl)
			{
				std::printf("  verify[%s] @ %ux%u: clamped_127=%.2f%%\n", smallDataset ? "small" : "full", vW, vH, clampPct);
				if (clampPct > 50.0)
					std::printf("  [WARN] High +-127 saturation (%.2f%% > 50%%) on %s/%s!\n", clampPct, s.program, smallDataset ? "small" : "full");
			}

			if (negativeControl)
			{
				// Perturb center tap (tap 4) weights by +16 across output blocks and run dot4 into candOut; require >1% diff.
				if (!CreateBuffer(dev.Get(), uint64_t(wElems) * 16ull, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, wUpNeg))
				{ refRb->Unmap(0, nullptr); return false; }
				uint8_t* sp = nullptr; uint8_t* dp = nullptr;
				wUp->Map(0, nullptr, reinterpret_cast<void**>(&sp));
				wUpNeg->Map(0, nullptr, reinterpret_cast<void**>(&dp));
				std::memcpy(dp, sp, size_t(wElems) * 16u);
				const uint64_t totalWBytes = uint64_t(wElems) * 16ull;
				// Perturb every 9-tap block's tap 4 (center tap)
				for (uint64_t off = 4u * 16u; off < totalWBytes; off += 9u * 16u)
				{
					for (uint64_t k = 0; k < 16u && off + k < totalWBytes; ++k)
					{
						const int v = static_cast<int>(static_cast<int8_t>(dp[off + k])) + 16;
						dp[off + k] = static_cast<uint8_t>(static_cast<int8_t>(std::clamp(v, -128, 127)));
					}
				}
				wUp->Unmap(0, nullptr);
				wUpNeg->Unmap(0, nullptr);

				alloc->Reset();
				list->Reset(alloc.Get(), nullptr);
				Transition(list.Get(), wBuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST);
				list->CopyResource(wBuf.Get(), wUpNeg.Get());
				Transition(list.Get(), wBuf.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
				bindDescriptors(candOut.Get());
				list->SetDescriptorHeaps(1, heaps);
				list->SetComputeRootSignature(compiled[0].rs.Get());
				list->SetPipelineState(compiled[0].pso.Get());
				list->SetComputeRootDescriptorTable(0, gpuH(0));
				list->SetComputeRootDescriptorTable(1, gpuH(4));
				list->SetComputeRoot32BitConstants(2, (s.family == 2) ? 12u : 4u, cWords, 0);
				list->Dispatch(gx, gy, gz);
				UavBarrier(list.Get());
				Transition(list.Get(), candOut.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
				for (uint32_t z = 0; z < outSlices; ++z)
				{
					D3D12_TEXTURE_COPY_LOCATION sl{ candOut.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX };
					sl.SubresourceIndex = z;
					D3D12_TEXTURE_COPY_LOCATION dl{ candRb.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT };
					dl.PlacedFootprint = outFps[z];
					list->CopyTextureRegion(&dl, 0, 0, 0, &sl, nullptr);
				}
				if (!SubmitAndWait(queue.Get(), list.Get(), fence.Get(), ev, fenceVal)) { refRb->Unmap(0, nullptr); return false; }

				const uint8_t* candPtr = nullptr;
				candRb->Map(0, nullptr, reinterpret_cast<void**>(const_cast<uint8_t**>(&candPtr)));
				uint64_t diff = 0;
				for (uint32_t z = 0; z < outSlices; ++z)
					for (uint32_t y = 0; y < vH; ++y)
					{
						const uint8_t* rr = refPtr + outFps[z].Offset + size_t(y) * outFps[z].Footprint.RowPitch;
						const uint8_t* cr = candPtr + outFps[z].Offset + size_t(y) * outFps[z].Footprint.RowPitch;
						for (uint32_t x = 0; x < vW * bpt; ++x)
							if (rr[x] != cr[x]) ++diff;
					}
				candRb->Unmap(0, nullptr);
				refRb->Unmap(0, nullptr);
				const bool negPass = (diff * 100ull > logicalBytes);
				std::printf("  NEG_CTRL  %s (%llu / %llu bytes differ = %.2f%%)\n",
					negPass ? "PASS" : "FAIL (<=1% diff!)",
					static_cast<unsigned long long>(diff), static_cast<unsigned long long>(logicalBytes),
					100.0 * double(diff) / double(std::max<uint64_t>(logicalBytes, 1ull)));
				return negPass;
			}

			// Verify every candidate variant against dot4 reference
			compiled[0].exactFull = compiled[0].exactFull || !smallDataset;
			compiled[0].exactSmall = compiled[0].exactSmall || smallDataset;
			bool passOk = true;
			for (size_t vi = 1; vi < compiled.size(); ++vi)
			{
				auto& cv = compiled[vi];
				alloc->Reset();
				list->Reset(alloc.Get(), nullptr);
				if (vi > 1)
					Transition(list.Get(), candOut.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
				bindDescriptors(candOut.Get());
				list->SetDescriptorHeaps(1, heaps);
				list->SetComputeRootSignature(cv.rs.Get());
				list->SetPipelineState(cv.pso.Get());
				list->SetComputeRootDescriptorTable(0, gpuH(0));
				list->SetComputeRootDescriptorTable(1, gpuH(4));
				list->SetComputeRoot32BitConstants(2, (s.family == 2) ? 12u : 4u, cWords, 0);
				if (cv.def->usesAmdExt)
					list->SetComputeRootUnorderedAccessView(3, magicBuf->GetGPUVirtualAddress());
				list->Dispatch(gx, gy, gz);
				UavBarrier(list.Get());
				Transition(list.Get(), candOut.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
				for (uint32_t z = 0; z < outSlices; ++z)
				{
					D3D12_TEXTURE_COPY_LOCATION sl{ candOut.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX };
					sl.SubresourceIndex = z;
					D3D12_TEXTURE_COPY_LOCATION dl{ candRb.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT };
					dl.PlacedFootprint = outFps[z];
					list->CopyTextureRegion(&dl, 0, 0, 0, &sl, nullptr);
				}
				if (!SubmitAndWait(queue.Get(), list.Get(), fence.Get(), ev, fenceVal)) { refRb->Unmap(0, nullptr); return false; }

				const uint8_t* candPtr = nullptr;
				candRb->Map(0, nullptr, reinterpret_cast<void**>(const_cast<uint8_t**>(&candPtr)));
				uint64_t diff = 0;
				for (uint32_t z = 0; z < outSlices; ++z)
					for (uint32_t y = 0; y < vH; ++y)
					{
						const uint8_t* rr = refPtr + outFps[z].Offset + size_t(y) * outFps[z].Footprint.RowPitch;
						const uint8_t* cr = candPtr + outFps[z].Offset + size_t(y) * outFps[z].Footprint.RowPitch;
						for (uint32_t x = 0; x < vW * bpt; ++x)
							if (rr[x] != cr[x]) ++diff;
					}
				candRb->Unmap(0, nullptr);
				const bool isExact = (diff == 0);
				if (smallDataset) cv.exactSmall = isExact; else cv.exactFull = isExact;
				std::printf("    %-14s %-8s (%llu / %llu bytes)\n",
					cv.def->name.c_str(), isExact ? "EXACT" : "MISMATCH",
					static_cast<unsigned long long>(diff), static_cast<unsigned long long>(logicalBytes));
				if (!isExact) passOk = false;
			}
			refRb->Unmap(0, nullptr);
			return passOk;
		};

		if (!runVerifyPass(false, false)) allOk = false;
		if (!runVerifyPass(true, false)) allOk = false;
		if (!runVerifyPass(true, true)) allOk = false;

		// Timing per resolution shape set (interleaved ABBA rounds)
		if (verifyOnly)
			continue;
		for (const auto& ss : shapeSets)
		{
			auto sit = ss.byProgram.find(s.program);
			if (sit == ss.byProgram.end())
				continue;
			const uint32_t tW = sit->second.outW;
			const uint32_t tH = sit->second.outH;
			const uint32_t inW = (s.family == 0 && s.pool) ? (tW * 2u) : (s.family == 1 ? ((tW + 1u) / 2u) : tW);
			const uint32_t inH = (s.family == 0 && s.pool) ? (tH * 2u) : (s.family == 1 ? ((tH + 1u) / 2u) : tH);
			const uint32_t outSlices = OutputSlices(s);
			const DXGI_FORMAT outFmt = OutputFormat(s);
			const uint32_t wElems = WeightElementCount(s);
			const uint32_t sbElems = ScaleBiasElementCount(s);

			ComPtr<ID3D12Resource> inTex, skipTex, outTex, wBuf, sBuf, bBuf;
			if (!CreateTexArray(dev.Get(), inW, inH, s.inSlices, DXGI_FORMAT_R32G32B32A32_UINT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, inTex) ||
			    !CreateTexArray(dev.Get(), tW, tH, static_cast<uint16_t>(outSlices), outFmt, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, outTex) ||
			    !CreateBuffer(dev.Get(), uint64_t(wElems) * 16ull, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, wBuf) ||
			    !CreateBuffer(dev.Get(), uint64_t(sbElems) * 16ull, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, sBuf) ||
			    !CreateBuffer(dev.Get(), uint64_t(sbElems) * 16ull, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, bBuf))
				continue;
			if (s.family == 1 && !CreateTexArray(dev.Get(), tW, tH, s.inSlices, DXGI_FORMAT_R32G32B32A32_UINT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, skipTex))
				continue;

			D3D12_SHADER_RESOURCE_VIEW_DESC srv{};
			srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
			srv.Format = DXGI_FORMAT_R32G32B32A32_UINT;
			srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
			srv.Texture2DArray = { 0, 1, 0, s.inSlices, 0, 0.0f };
			dev->CreateShaderResourceView(inTex.Get(), &srv, cpuH(0));
			if (s.family == 1) dev->CreateShaderResourceView(skipTex.Get(), &srv, cpuH(1));
			else if (s.family == 0) dev->CreateShaderResourceView(nullptr, &srv, cpuH(1)); // unused t4 slot
			D3D12_UNORDERED_ACCESS_VIEW_DESC uav{};
			uav.Format = outFmt;
			uav.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
			uav.Texture2DArray = { 0, 0, outSlices, 0 };
			dev->CreateUnorderedAccessView(outTex.Get(), nullptr, &uav, cpuH(s.family != 2 ? 2u : 1u));
			D3D12_SHADER_RESOURCE_VIEW_DESC bsrv{};
			bsrv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
			bsrv.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
			bsrv.Buffer = { 0, wElems, 16, D3D12_BUFFER_SRV_FLAG_NONE };
			dev->CreateShaderResourceView(wBuf.Get(), &bsrv, cpuH(4));
			bsrv.Buffer.NumElements = sbElems;
			dev->CreateShaderResourceView(sBuf.Get(), &bsrv, cpuH(5));
			dev->CreateShaderResourceView(bBuf.Get(), &bsrv, cpuH(6));

			uint32_t cWords[12]{};
			FillLayerConstants(s, tW, tH, cWords);
			uint32_t gx = 0, gy = 0, gz = 0;
			ComputeDispatchGrid(s, tW, tH, gx, gy, gz);

			const size_t V = compiled.size();
			const uint32_t totalQueries = static_cast<uint32_t>(iters * V * 2u);
			D3D12_QUERY_HEAP_DESC qhd{ D3D12_QUERY_HEAP_TYPE_TIMESTAMP, totalQueries, 0 };
			ComPtr<ID3D12QueryHeap> qHeap;
			ComPtr<ID3D12Resource> qRb;
			if (FAILED(dev->CreateQueryHeap(&qhd, IID_PPV_ARGS(&qHeap))) ||
			    !CreateBuffer(dev.Get(), uint64_t(totalQueries) * sizeof(uint64_t), D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, qRb))
				continue;

			alloc->Reset();
			list->Reset(alloc.Get(), nullptr);
			ID3D12DescriptorHeap* heaps[] = { heap.Get() };
			list->SetDescriptorHeaps(1, heaps);

			auto recordOne = [&](size_t vi) {
				const auto& cv = compiled[vi];
				list->SetComputeRootSignature(cv.rs.Get());
				list->SetPipelineState(cv.pso.Get());
				list->SetComputeRootDescriptorTable(0, gpuH(0));
				list->SetComputeRootDescriptorTable(1, gpuH(4));
				list->SetComputeRoot32BitConstants(2, (s.family == 2) ? 12u : 4u, cWords, 0);
				if (cv.def->usesAmdExt)
					list->SetComputeRootUnorderedAccessView(3, magicBuf->GetGPUVirtualAddress());
				list->Dispatch(gx, gy, gz);
				UavBarrier(list.Get());
			};

			// Warmup (>=60 rounds)
			for (uint32_t w = 0; w < warmup; ++w)
				for (size_t vi = 0; vi < V; ++vi)
					recordOne(vi);

			// Interleaved ABBA rounds (forward on even rounds, reverse on odd rounds)
			uint32_t qIdx = 0;
			std::vector<std::vector<double>> samples(V);
			for (uint32_t it = 0; it < iters; ++it)
			{
				const bool rev = (it & 1u) != 0u;
				for (size_t step = 0; step < V; ++step)
				{
					const size_t vi = rev ? (V - 1u - step) : step;
					list->EndQuery(qHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, qIdx++);
					recordOne(vi);
					list->EndQuery(qHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, qIdx++);
				}
			}
			list->ResolveQueryData(qHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, totalQueries, qRb.Get(), 0);
			if (!SubmitAndWait(queue.Get(), list.Get(), fence.Get(), ev, fenceVal)) continue;

			const uint64_t* ts = nullptr;
			qRb->Map(0, nullptr, reinterpret_cast<void**>(const_cast<uint64_t**>(&ts)));
			uint32_t qi = 0;
			for (uint32_t it = 0; it < iters; ++it)
			{
				const bool rev = (it & 1u) != 0u;
				for (size_t step = 0; step < V; ++step)
				{
					const size_t vi = rev ? (V - 1u - step) : step;
					const uint64_t t0 = ts[qi++];
					const uint64_t t1 = ts[qi++];
					samples[vi].push_back((t1 >= t0) ? double(t1 - t0) * tickToUs : 0.0);
				}
			}
			qRb->Unmap(0, nullptr);

			std::vector<double> p50s(V, 0.0), p90s(V, 0.0);
			double defaultP50 = 0.0;
			for (size_t vi = 0; vi < V; ++vi)
			{
				p50s[vi] = xefg_dispatch_dump::ComputePercentileUs(samples[vi], 0.50);
				p90s[vi] = xefg_dispatch_dump::ComputePercentileUs(samples[vi], 0.90);
				if (compiled[vi].def->name == defaultVariantName)
					defaultP50 = p50s[vi];
			}
			if (defaultP50 <= 0.0) defaultP50 = p50s[0];

			std::printf("  timing[%s] @ %ux%u (grid %ux%ux%u, warmup=%u, iters=%u):\n",
				ss.resLabel.c_str(), tW, tH, gx, gy, gz, warmup, iters);
			for (size_t vi = 0; vi < V; ++vi)
			{
				const double ratioDef = (p50s[vi] > 0.0) ? (defaultP50 / p50s[vi]) : 0.0;
				const double ratioDot4 = (p50s[vi] > 0.0) ? (p50s[0] / p50s[vi]) : 0.0;
				const bool exact = compiled[vi].exactFull && compiled[vi].exactSmall;
				std::printf("    %-14s p50=%8.2f us  p90=%8.2f us  vs_def=%.3fx  vs_dot4=%.3fx  %s\n",
					compiled[vi].def->name.c_str(), p50s[vi], p90s[vi], ratioDef, ratioDot4, exact ? "EXACT" : "MISMATCH");
				allRows.push_back({ s.program, ss.resLabel, compiled[vi].def->name, p50s[vi], p90s[vi], ratioDef, exact });
			}
		}
	}

	// 4. Write layer_bench_<arch>.tsv
	const std::string hdr = "v17r55 XeFgLayerBench arch=" + archTag + " gpu=" + gpuName +
		" default=" + defaultVariantName + " warmup=" + std::to_string(warmup) + " iters=" + std::to_string(iters);
	const std::string tsv = xefg_layer_bench::FormatLayerBenchTsv(allRows, hdr);
	std::ofstream outF(outPath, std::ios::binary | std::ios::trunc);
	if (!outF)
	{
		std::printf("ERROR: failed to write %s\n", outPath.string().c_str());
		CloseHandle(ev);
		return 1;
	}
	outF.write(tsv.data(), static_cast<std::streamsize>(tsv.size()));
	outF.flush();
	CloseHandle(ev);

	std::printf("\nWrote %s (%zu rows). Result: %s\n", outPath.string().c_str(), allRows.size(), allOk ? "ALL OK" : "FAILED");
	return allOk ? 0 : 1;
}
