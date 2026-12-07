// SPDX-License-Identifier: GPL-3.0-or-later
//
// Standalone D3D12 Model 16 Dispatch Graph & Per-Dispatch GPU Timing Probe (v17r53).
//
// Runs real libxess_fg.dll (model 16 via MfgKernels::Install) outside any game on synthetic
// inputs across 1080p / 1440p / 4K and maxInterpolatedFrames = 1 / 3, hooking D3D12 device
// & command list vtables to record every compute dispatch, layer identity (kLayers SHA-256 or
// stock:<size>:<fnv64>), grid dimensions, root constants, param 0/1 SRV/UAV resources,
// barriers, per-dispatch GPU timestamps, group totals, and producer->consumer edges.
//
// Usage:
//   xefg_graph_probe.exe [--out <dir>] [--payload <dir>] [--xefg-dll <path>]
//                        [--res all|1080p|1440p|4k|WxH] [--frames all|1|3]
//                        [--warmup <N>] [--adapter <idx>]
//
// Build (Windows MSVC x64):
//   cl /nologo /O2 /EHsc /std:c++20 /W3 /I src tools\XeFgGraphProbe.cpp src\XeFG.cpp
//      src\MfgKernels.cpp src\MfgPort\RuntimePayload.cpp d3d12.lib dxgi.lib bcrypt.lib
//      /Fe:xefg_graph_probe.exe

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
#include "StablePowerState.h"

#include "Log.h"
#include "MfgKernels.h"
#include "Util.h"
#include "XeFG.h"
#include "MfgPort/AdapterIdentity.h"
#include "MfgPort/Cuda/cuda_layers.h"
#include "MfgPort/Sha256.h"
#include "MfgPort/Wmma/DispatchGraphPolicy.h"
#include "MfgPort/Wmma/MfgUNetChainRuntime.h"
#include "vulkan/VulkanPolicy.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

using Microsoft::WRL::ComPtr;

// ---- Minimal Log stub for standalone tool (avoids pulling in Log.cpp / Plugin.cpp) ----
namespace Log
{
	bool IsEnabled() noexcept { return true; }

	void Write(std::string_view level, std::string_view message)
	{
		std::printf("[%.*s] %.*s\n",
			static_cast<int>(level.size()), level.data(),
			static_cast<int>(message.size()), message.data());
		std::fflush(stdout);
	}
} // namespace Log

namespace
{
using namespace xefg_dispatch_dump;

// Standard D3D12 debug-name GUIDs (avoid dxguid.lib dependency).
constexpr GUID kDebugNameAsciiGuid = { 0x429b8c22, 0x9188, 0x4b0c, { 0x87, 0x42, 0xac, 0xb0, 0xbf, 0x85, 0xc2, 0x00 } };
constexpr GUID kDebugNameWideGuid  = { 0x79819201, 0x87c4, 0x4898, { 0x9e, 0x43, 0x37, 0x86, 0x1d, 0x1d, 0x73, 0x8a } };

// ---- Device & CommandList vtable indices (D3D12 ABI, verified against cuda_route.cpp) ----
constexpr size_t kDevCreateComputePso  = 11;
constexpr size_t kDevCreateRootSig     = 16;
constexpr size_t kDevCreateSrv         = 18;
constexpr size_t kDevCreateUav         = 19;
constexpr size_t kDevCopyDescriptors   = 23;
constexpr size_t kDevCopyDescSimple    = 24;

constexpr size_t kCmdDispatch                  = 14;
constexpr size_t kCmdSetPipelineState          = 25;
constexpr size_t kCmdResourceBarrier           = 26;
constexpr size_t kCmdSetDescriptorHeaps        = 28;
constexpr size_t kCmdSetComputeRootSignature   = 29;
constexpr size_t kCmdSetComputeRootDescTable   = 31;
constexpr size_t kCmdSetComputeRoot32BitConst  = 33;
constexpr size_t kCmdSetComputeRoot32BitConsts = 35;

using CreateComputePsoFn = HRESULT(STDMETHODCALLTYPE*)(ID3D12Device*, const D3D12_COMPUTE_PIPELINE_STATE_DESC*, REFIID, void**);
using CreateRootSigFn = HRESULT(STDMETHODCALLTYPE*)(ID3D12Device*, UINT, const void*, SIZE_T, REFIID, void**);
using CreateSrvFn = void(STDMETHODCALLTYPE*)(ID3D12Device*, ID3D12Resource*, const D3D12_SHADER_RESOURCE_VIEW_DESC*, D3D12_CPU_DESCRIPTOR_HANDLE);
using CreateUavFn = void(STDMETHODCALLTYPE*)(ID3D12Device*, ID3D12Resource*, ID3D12Resource*, const D3D12_UNORDERED_ACCESS_VIEW_DESC*, D3D12_CPU_DESCRIPTOR_HANDLE);
using CopyDescFn = void(STDMETHODCALLTYPE*)(ID3D12Device*, UINT, const D3D12_CPU_DESCRIPTOR_HANDLE*, const UINT*, UINT, const D3D12_CPU_DESCRIPTOR_HANDLE*, const UINT*, D3D12_DESCRIPTOR_HEAP_TYPE);
using CopyDescSimpleFn = void(STDMETHODCALLTYPE*)(ID3D12Device*, UINT, D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DESCRIPTOR_HEAP_TYPE);

using DispatchFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, UINT, UINT, UINT);
using SetPsoFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, ID3D12PipelineState*);
using ResourceBarrierFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, UINT, const D3D12_RESOURCE_BARRIER*);
using SetDescHeapsFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, UINT, ID3D12DescriptorHeap* const*);
using SetRootSigFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, ID3D12RootSignature*);
using SetRootTableFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, UINT, D3D12_GPU_DESCRIPTOR_HANDLE);
using SetRootConstFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, UINT, UINT, UINT);
using SetRootConstsFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, UINT, UINT, const void*, UINT);

struct PsoMeta
{
	uint8_t layer1Based = 0;
	std::string name;
};

struct DescriptorBinding
{
	uint64_t resourcePtr = 0;
	ResourceAccess access = ResourceAccess::Srv;
	std::string debugName;
	uint32_t width = 0;
	uint32_t height = 0;
	uint32_t format = 0;
};

struct ProbeState
{
	std::mutex mutex;
	UINT descInc = 0;

	// Original vtable pointers
	void** patchedDevVtable = nullptr;
	CreateComputePsoFn origCreateComputePso = nullptr;
	CreateRootSigFn origCreateRootSig = nullptr;
	CreateSrvFn origCreateSrv = nullptr;
	CreateUavFn origCreateUav = nullptr;
	bool dumpPrograms = false;
	std::filesystem::path dumpProgramsDir;
	std::unordered_map<const void*, std::vector<uint8_t>> rsBlobMap;
	std::array<bool, std::size(xefg_cuda::kLayers)> dumpedLayers{};
	uint32_t dumpedDxilCount = 0;
	uint32_t dumpedRsCount = 0;
	CopyDescFn origCopyDesc = nullptr;
	CopyDescSimpleFn origCopyDescSimple = nullptr;

	void** patchedCmdVtable = nullptr;
	DispatchFn origDispatch = nullptr;
	SetPsoFn origSetPso = nullptr;
	ResourceBarrierFn origResourceBarrier = nullptr;
	SetDescHeapsFn origSetDescHeaps = nullptr;
	SetRootSigFn origSetRootSig = nullptr;
	SetRootTableFn origSetRootTable = nullptr;
	SetRootConstFn origSetRootConst = nullptr;
	SetRootConstsFn origSetRootConsts = nullptr;

	// Persistent tracking maps
	std::unordered_map<const void*, PsoMeta> psoMap;
	std::unordered_map<uint64_t, DescriptorBinding> cpuDescMap;

	// Active capture state
	std::atomic<bool> capturing{ false };
	ID3D12GraphicsCommandList* targetCmdList = nullptr;
	ID3D12QueryHeap* queryHeap = nullptr;
	ID3D12PipelineState* currentPso = nullptr;
	uint32_t barriersSinceLast = 0;
	uint64_t boundHeapGpuStart = 0;
	uint64_t boundHeapCpuStart = 0;
	UINT boundHeapDescCount = 0;
	uint64_t tablePtrs[2] = { 0, 0 };
	xefg_unet_chain::ComputeRootState rootState{};
	std::vector<DispatchRecord> records;
};

ProbeState gProbe;

bool PatchVtableSlot(void** vtable, size_t slot, void* hook, void*& origOut) noexcept
{
	if (!vtable || !vtable[slot] || vtable[slot] == hook)
		return false;
	DWORD oldProt = 0;
	if (!VirtualProtect(&vtable[slot], sizeof(void*), PAGE_READWRITE, &oldProt))
		return false;
	origOut = vtable[slot];
	vtable[slot] = hook;
	DWORD ignored = 0;
	VirtualProtect(&vtable[slot], sizeof(void*), oldProt, &ignored);
	return true;
}

std::string ReadResourceDebugName(ID3D12Resource* res) noexcept
{
	if (!res)
		return {};
	try
	{
		wchar_t wbuf[128]{};
		UINT wsz = sizeof(wbuf) - sizeof(wchar_t);
		if (SUCCEEDED(res->GetPrivateData(kDebugNameWideGuid, &wsz, wbuf)) && wsz >= sizeof(wchar_t))
		{
			wbuf[std::min<size_t>(wsz / sizeof(wchar_t), std::size(wbuf) - 1u)] = L'\0';
			return adapter_identity::WideToAsciiJson(wbuf, 64);
		}
		char abuf[128]{};
		UINT asz = sizeof(abuf) - 1u;
		if (SUCCEEDED(res->GetPrivateData(kDebugNameAsciiGuid, &asz, abuf)) && asz > 0u)
		{
			abuf[std::min<size_t>(asz, std::size(abuf) - 1u)] = '\0';
			std::string out;
			for (const char* p = abuf; *p && out.size() < 64; ++p)
			{
				if (*p >= 0x20 && *p < 0x7F && *p != '\t' && *p != ';' && *p != ',')
					out.push_back(*p);
			}
			return out;
		}
	}
	catch (...)
	{
	}
	return {};
}

DescriptorBinding MakeBinding(ID3D12Resource* res, ResourceAccess access) noexcept
{
	DescriptorBinding b{};
	b.access = access;
	if (!res)
		return b;
	b.resourcePtr = reinterpret_cast<uint64_t>(res);
	b.debugName = ReadResourceDebugName(res);
	const auto d = res->GetDesc();
	b.width = static_cast<uint32_t>(d.Width);
	b.height = d.Height;
	b.format = static_cast<uint32_t>(d.Format);
	return b;
}

PsoMeta ClassifyComputeBytecode(const void* data, size_t len) noexcept
{
	PsoMeta meta{};
	if (!data || len == 0)
	{
		meta.name = "stock:empty";
		return meta;
	}

	// Fast size pre-filter against kLayers before running SHA-256.
	bool sizeCandidate = false;
	for (const auto& layer : xefg_cuda::kLayers)
	{
		if (len == layer.bytes || (layer.ownBytes != 0 && len == layer.ownBytes))
		{
			sizeCandidate = true;
			break;
		}
	}

	if (sizeCandidate)
	{
		sha256_util::Hasher hasher;
		sha256_util::Digest digest{};
		if (hasher.Update(data, len) && hasher.Finish(digest))
		{
			const std::string hex = sha256_util::LowerHex(digest);
			for (size_t i = 0; i < std::size(xefg_cuda::kLayers); ++i)
			{
				const auto& layer = xefg_cuda::kLayers[i];
				const bool matchIntel = (len == layer.bytes) && layer.info.sha256 && (hex == layer.info.sha256);
				const bool matchOwn = (layer.ownBytes != 0 && len == layer.ownBytes) && layer.info.ownSha256 && (hex == layer.info.ownSha256);
				if (matchIntel || matchOwn)
				{
					meta.layer1Based = static_cast<uint8_t>(i + 1u);
					meta.name = layer.info.program;
					return meta;
				}
			}
		}
	}

	meta.layer1Based = 0;
	meta.name = FormatStockPsoTag(len, Fnv1a64(data, len));
	return meta;
}

// ---- Device hooks ----
HRESULT STDMETHODCALLTYPE HookCreateRootSignature(ID3D12Device* self, UINT nodeMask,
	const void* pBlobWithRootSignature, SIZE_T blobLengthInBytes, REFIID riid, void** ppRootSignature)
{
	const HRESULT hr = gProbe.origCreateRootSig(self, nodeMask, pBlobWithRootSignature, blobLengthInBytes, riid, ppRootSignature);
	if (SUCCEEDED(hr) && gProbe.dumpPrograms && pBlobWithRootSignature && blobLengthInBytes > 0u && ppRootSignature && *ppRootSignature)
	{
		const auto* bytes = static_cast<const uint8_t*>(pBlobWithRootSignature);
		std::lock_guard lock(gProbe.mutex);
		gProbe.rsBlobMap[*ppRootSignature] = std::vector<uint8_t>(bytes, bytes + blobLengthInBytes);
	}
	return hr;
}

HRESULT STDMETHODCALLTYPE HookCreateComputePso(ID3D12Device* self,
	const D3D12_COMPUTE_PIPELINE_STATE_DESC* desc, REFIID riid, void** ppPipelineState)
{
	const HRESULT hr = gProbe.origCreateComputePso(self, desc, riid, ppPipelineState);
	if (SUCCEEDED(hr) && desc && ppPipelineState && *ppPipelineState)
	{
		auto meta = ClassifyComputeBytecode(desc->CS.pShaderBytecode, desc->CS.BytecodeLength);
		std::lock_guard lock(gProbe.mutex);
		if (gProbe.dumpPrograms && meta.layer1Based >= 1u && meta.layer1Based <= std::size(xefg_cuda::kLayers) &&
		    !gProbe.dumpedLayers[meta.layer1Based - 1u] && desc->CS.pShaderBytecode && desc->CS.BytecodeLength > 0u)
		{
			gProbe.dumpedLayers[meta.layer1Based - 1u] = true;
			std::error_code ec;
			std::filesystem::create_directories(gProbe.dumpProgramsDir, ec);
			const auto dxilPath = gProbe.dumpProgramsDir / (meta.name + ".dxil");
			{
				std::ofstream df(dxilPath, std::ios::binary | std::ios::trunc);
				if (df.is_open())
				{
					df.write(static_cast<const char*>(desc->CS.pShaderBytecode), static_cast<std::streamsize>(desc->CS.BytecodeLength));
					++gProbe.dumpedDxilCount;
				}
			}
			if (desc->pRootSignature)
			{
				auto rsIt = gProbe.rsBlobMap.find(desc->pRootSignature);
				if (rsIt != gProbe.rsBlobMap.end() && !rsIt->second.empty())
				{
					const auto rsPath = gProbe.dumpProgramsDir / (meta.name + ".rs");
					std::ofstream rf(rsPath, std::ios::binary | std::ios::trunc);
					if (rf.is_open())
					{
						rf.write(reinterpret_cast<const char*>(rsIt->second.data()), static_cast<std::streamsize>(rsIt->second.size()));
						++gProbe.dumpedRsCount;
					}
				}
			}
		}
		gProbe.psoMap[*ppPipelineState] = std::move(meta);
	}
	return hr;
}

void STDMETHODCALLTYPE HookCreateSrv(ID3D12Device* self, ID3D12Resource* res,
	const D3D12_SHADER_RESOURCE_VIEW_DESC* desc, D3D12_CPU_DESCRIPTOR_HANDLE dst)
{
	gProbe.origCreateSrv(self, res, desc, dst);
	if (dst.ptr)
	{
		auto b = MakeBinding(res, ResourceAccess::Srv);
		std::lock_guard lock(gProbe.mutex);
		if (b.resourcePtr)
			gProbe.cpuDescMap[dst.ptr] = std::move(b);
		else
			gProbe.cpuDescMap.erase(dst.ptr);
	}
}

void STDMETHODCALLTYPE HookCreateUav(ID3D12Device* self, ID3D12Resource* res, ID3D12Resource* counter,
	const D3D12_UNORDERED_ACCESS_VIEW_DESC* desc, D3D12_CPU_DESCRIPTOR_HANDLE dst)
{
	gProbe.origCreateUav(self, res, counter, desc, dst);
	if (dst.ptr)
	{
		auto b = MakeBinding(res, ResourceAccess::Uav);
		std::lock_guard lock(gProbe.mutex);
		if (b.resourcePtr)
			gProbe.cpuDescMap[dst.ptr] = std::move(b);
		else
			gProbe.cpuDescMap.erase(dst.ptr);
	}
}

void STDMETHODCALLTYPE HookCopyDescriptorsSimple(ID3D12Device* self, UINT num,
	D3D12_CPU_DESCRIPTOR_HANDLE dstStart, D3D12_CPU_DESCRIPTOR_HANDLE srcStart, D3D12_DESCRIPTOR_HEAP_TYPE type)
{
	gProbe.origCopyDescSimple(self, num, dstStart, srcStart, type);
	if (type == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV && gProbe.descInc > 0u && num > 0u)
	{
		std::lock_guard lock(gProbe.mutex);
		for (UINT i = 0; i < num; ++i)
		{
			const uint64_t srcPtr = srcStart.ptr + uint64_t(i) * gProbe.descInc;
			const uint64_t dstPtr = dstStart.ptr + uint64_t(i) * gProbe.descInc;
			auto it = gProbe.cpuDescMap.find(srcPtr);
			if (it != gProbe.cpuDescMap.end())
				gProbe.cpuDescMap[dstPtr] = it->second;
			else
				gProbe.cpuDescMap.erase(dstPtr);
		}
	}
}

void STDMETHODCALLTYPE HookCopyDescriptors(ID3D12Device* self,
	UINT numDstRanges, const D3D12_CPU_DESCRIPTOR_HANDLE* dstStarts, const UINT* dstSizes,
	UINT numSrcRanges, const D3D12_CPU_DESCRIPTOR_HANDLE* srcStarts, const UINT* srcSizes,
	D3D12_DESCRIPTOR_HEAP_TYPE type)
{
	gProbe.origCopyDesc(self, numDstRanges, dstStarts, dstSizes, numSrcRanges, srcStarts, srcSizes, type);
	if (type != D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV || gProbe.descInc == 0u || !dstStarts || !srcStarts)
		return;

	std::lock_guard lock(gProbe.mutex);
	UINT dstR = 0, dstOff = 0, srcR = 0, srcOff = 0;
	while (dstR < numDstRanges && srcR < numSrcRanges)
	{
		const UINT dstLim = dstSizes ? dstSizes[dstR] : 1u;
		const UINT srcLim = srcSizes ? srcSizes[srcR] : 1u;
		if (dstOff >= dstLim) { ++dstR; dstOff = 0; continue; }
		if (srcOff >= srcLim) { ++srcR; srcOff = 0; continue; }

		const uint64_t srcPtr = srcStarts[srcR].ptr + uint64_t(srcOff) * gProbe.descInc;
		const uint64_t dstPtr = dstStarts[dstR].ptr + uint64_t(dstOff) * gProbe.descInc;
		auto it = gProbe.cpuDescMap.find(srcPtr);
		if (it != gProbe.cpuDescMap.end())
			gProbe.cpuDescMap[dstPtr] = it->second;
		else
			gProbe.cpuDescMap.erase(dstPtr);
		++dstOff;
		++srcOff;
	}
}

void AppendTableResourcesLocked(uint8_t tableParam, uint64_t gpuTablePtr, uint32_t maxSlots,
	std::vector<ResourceSlotRecord>& out) noexcept
{
	if (gpuTablePtr == 0u || gProbe.boundHeapGpuStart == 0u || gProbe.boundHeapCpuStart == 0u || gProbe.descInc == 0u)
		return;
	if (gpuTablePtr < gProbe.boundHeapGpuStart)
		return;
	const uint64_t delta = gpuTablePtr - gProbe.boundHeapGpuStart;
	if ((delta % gProbe.descInc) != 0u)
		return;
	const uint64_t baseIndex = delta / gProbe.descInc;
	if (baseIndex >= gProbe.boundHeapDescCount)
		return;

	for (uint32_t s = 0; s < maxSlots; ++s)
	{
		if (baseIndex + s >= gProbe.boundHeapDescCount)
			break;
		const uint64_t cpuPtr = gProbe.boundHeapCpuStart + (baseIndex + s) * gProbe.descInc;
		auto it = gProbe.cpuDescMap.find(cpuPtr);
		if (it == gProbe.cpuDescMap.end() || it->second.resourcePtr == 0u)
			continue;
		ResourceSlotRecord rec{};
		rec.tableParam = tableParam;
		rec.slotIndex = static_cast<uint8_t>(s);
		rec.access = it->second.access;
		rec.resourcePtr = it->second.resourcePtr;
		rec.debugName = it->second.debugName;
		rec.width = it->second.width;
		rec.height = it->second.height;
		rec.format = it->second.format;
		out.push_back(std::move(rec));
	}
}

// ---- CommandList hooks ----
void STDMETHODCALLTYPE HookSetPipelineState(ID3D12GraphicsCommandList* self, ID3D12PipelineState* pso)
{
	if (gProbe.capturing.load(std::memory_order_acquire) && self == gProbe.targetCmdList)
	{
		std::lock_guard lock(gProbe.mutex);
		gProbe.currentPso = pso;
	}
	gProbe.origSetPso(self, pso);
}

void STDMETHODCALLTYPE HookResourceBarrier(ID3D12GraphicsCommandList* self, UINT numBarriers, const D3D12_RESOURCE_BARRIER* barriers)
{
	if (gProbe.capturing.load(std::memory_order_acquire) && self == gProbe.targetCmdList)
	{
		std::lock_guard lock(gProbe.mutex);
		gProbe.barriersSinceLast += numBarriers;
	}
	gProbe.origResourceBarrier(self, numBarriers, barriers);
}

void STDMETHODCALLTYPE HookSetDescriptorHeaps(ID3D12GraphicsCommandList* self, UINT numHeaps, ID3D12DescriptorHeap* const* heaps)
{
	if (gProbe.capturing.load(std::memory_order_acquire) && self == gProbe.targetCmdList && heaps)
	{
		for (UINT i = 0; i < numHeaps; ++i)
		{
			ID3D12DescriptorHeap* h = heaps[i];
			if (!h)
				continue;
			const auto desc = h->GetDesc();
			if (desc.Type == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
			{
				std::lock_guard lock(gProbe.mutex);
				gProbe.boundHeapGpuStart = h->GetGPUDescriptorHandleForHeapStart().ptr;
				gProbe.boundHeapCpuStart = h->GetCPUDescriptorHandleForHeapStart().ptr;
				gProbe.boundHeapDescCount = desc.NumDescriptors;
				break;
			}
		}
	}
	gProbe.origSetDescHeaps(self, numHeaps, heaps);
}

void STDMETHODCALLTYPE HookSetComputeRootSignature(ID3D12GraphicsCommandList* self, ID3D12RootSignature* sig)
{
	if (gProbe.capturing.load(std::memory_order_acquire) && self == gProbe.targetCmdList)
	{
		std::lock_guard lock(gProbe.mutex);
		gProbe.rootState.OnSetRootSignature(sig);
		gProbe.tablePtrs[0] = 0;
		gProbe.tablePtrs[1] = 0;
	}
	gProbe.origSetRootSig(self, sig);
}

void STDMETHODCALLTYPE HookSetComputeRootDescriptorTable(ID3D12GraphicsCommandList* self, UINT paramIdx, D3D12_GPU_DESCRIPTOR_HANDLE table)
{
	if (gProbe.capturing.load(std::memory_order_acquire) && self == gProbe.targetCmdList)
	{
		std::lock_guard lock(gProbe.mutex);
		gProbe.rootState.OnSetTable(paramIdx, table);
		if (paramIdx < 2u)
			gProbe.tablePtrs[paramIdx] = table.ptr;
	}
	gProbe.origSetRootTable(self, paramIdx, table);
}

void STDMETHODCALLTYPE HookSetComputeRoot32BitConstant(ID3D12GraphicsCommandList* self, UINT paramIdx, UINT val, UINT destOffset)
{
	if (gProbe.capturing.load(std::memory_order_acquire) && self == gProbe.targetCmdList)
	{
		std::lock_guard lock(gProbe.mutex);
		gProbe.rootState.OnSetConstant(paramIdx, val, destOffset);
	}
	gProbe.origSetRootConst(self, paramIdx, val, destOffset);
}

void STDMETHODCALLTYPE HookSetComputeRoot32BitConstants(ID3D12GraphicsCommandList* self, UINT paramIdx, UINT numValues, const void* srcData, UINT destOffset)
{
	if (gProbe.capturing.load(std::memory_order_acquire) && self == gProbe.targetCmdList)
	{
		std::lock_guard lock(gProbe.mutex);
		gProbe.rootState.OnSetConstants(paramIdx, numValues, srcData, destOffset);
	}
	gProbe.origSetRootConsts(self, paramIdx, numValues, srcData, destOffset);
}

void STDMETHODCALLTYPE HookDispatch(ID3D12GraphicsCommandList* self, UINT gx, UINT gy, UINT gz)
{
	uint32_t recIdx = UINT32_MAX;
	if (gProbe.capturing.load(std::memory_order_acquire) && self == gProbe.targetCmdList)
	{
		std::lock_guard lock(gProbe.mutex);
		if (gProbe.records.size() < kMaxDumpDispatches)
		{
			recIdx = static_cast<uint32_t>(gProbe.records.size());
			DispatchRecord rec{};
			rec.index = recIdx;
			rec.mode = DispatchMode::Stock;

			auto pit = gProbe.psoMap.find(gProbe.currentPso);
			if (pit != gProbe.psoMap.end())
			{
				rec.layer1Based = pit->second.layer1Based;
				rec.name = pit->second.name;
			}
			else
			{
				rec.layer1Based = 0;
				rec.name = gProbe.currentPso ? "stock:untagged" : "stock:null_pso";
			}
			rec.group = ClassifyLayerGroup(rec.layer1Based);
			rec.gx = gx;
			rec.gy = gy;
			rec.gz = gz;
			rec.barriersBefore = gProbe.barriersSinceLast;
			gProbe.barriersSinceLast = 0;

			for (uint32_t p = 0; p < xefg_unet_chain::ComputeRootState::kMaxParams; ++p)
			{
				const auto& param = gProbe.rootState.params[p];
				if (param.kind == xefg_unet_chain::ComputeRootState::Kind::Constants && param.validMask != 0u)
				{
					uint32_t highest = 0u;
					for (uint32_t w = 0; w < xefg_unet_chain::ComputeRootState::kMaxConstWords; ++w)
					{
						if ((param.validMask & (1u << w)) != 0u)
							highest = w + 1u;
					}
					for (uint32_t w = 0; w < highest; ++w)
						rec.rootConsts.push_back(param.words[w]);
				}
			}

			const uint32_t slots = (rec.layer1Based > 0u) ? 3u : 4u;
			AppendTableResourcesLocked(0u, gProbe.tablePtrs[0], slots, rec.resources);
			AppendTableResourcesLocked(1u, gProbe.tablePtrs[1], slots, rec.resources);
			gProbe.records.push_back(std::move(rec));

			if (gProbe.queryHeap)
				self->EndQuery(gProbe.queryHeap, D3D12_QUERY_TYPE_TIMESTAMP, recIdx * 2u);
		}
	}

	gProbe.origDispatch(self, gx, gy, gz);

	if (recIdx != UINT32_MAX && gProbe.queryHeap)
		self->EndQuery(gProbe.queryHeap, D3D12_QUERY_TYPE_TIMESTAMP, recIdx * 2u + 1u);
}

void InstallDeviceHooks(ID3D12Device* device)
{
	void** vtable = *reinterpret_cast<void***>(device);
	if (gProbe.patchedDevVtable == vtable)
		return;
	gProbe.descInc = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
	void* orig = nullptr;
	if (PatchVtableSlot(vtable, kDevCreateComputePso, reinterpret_cast<void*>(&HookCreateComputePso), orig))
		gProbe.origCreateComputePso = reinterpret_cast<CreateComputePsoFn>(orig);
	if (PatchVtableSlot(vtable, kDevCreateRootSig, reinterpret_cast<void*>(&HookCreateRootSignature), orig))
		gProbe.origCreateRootSig = reinterpret_cast<CreateRootSigFn>(orig);
	if (PatchVtableSlot(vtable, kDevCreateSrv, reinterpret_cast<void*>(&HookCreateSrv), orig))
		gProbe.origCreateSrv = reinterpret_cast<CreateSrvFn>(orig);
	if (PatchVtableSlot(vtable, kDevCreateUav, reinterpret_cast<void*>(&HookCreateUav), orig))
		gProbe.origCreateUav = reinterpret_cast<CreateUavFn>(orig);
	if (PatchVtableSlot(vtable, kDevCopyDescriptors, reinterpret_cast<void*>(&HookCopyDescriptors), orig))
		gProbe.origCopyDesc = reinterpret_cast<CopyDescFn>(orig);
	if (PatchVtableSlot(vtable, kDevCopyDescSimple, reinterpret_cast<void*>(&HookCopyDescriptorsSimple), orig))
		gProbe.origCopyDescSimple = reinterpret_cast<CopyDescSimpleFn>(orig);
	gProbe.patchedDevVtable = vtable;
}

void InstallCmdListHooks(ID3D12GraphicsCommandList* list)
{
	void** vtable = *reinterpret_cast<void***>(list);
	if (gProbe.patchedCmdVtable == vtable)
		return;
	void* orig = nullptr;
	if (PatchVtableSlot(vtable, kCmdDispatch, reinterpret_cast<void*>(&HookDispatch), orig))
		gProbe.origDispatch = reinterpret_cast<DispatchFn>(orig);
	if (PatchVtableSlot(vtable, kCmdSetPipelineState, reinterpret_cast<void*>(&HookSetPipelineState), orig))
		gProbe.origSetPso = reinterpret_cast<SetPsoFn>(orig);
	if (PatchVtableSlot(vtable, kCmdResourceBarrier, reinterpret_cast<void*>(&HookResourceBarrier), orig))
		gProbe.origResourceBarrier = reinterpret_cast<ResourceBarrierFn>(orig);
	if (PatchVtableSlot(vtable, kCmdSetDescriptorHeaps, reinterpret_cast<void*>(&HookSetDescriptorHeaps), orig))
		gProbe.origSetDescHeaps = reinterpret_cast<SetDescHeapsFn>(orig);
	if (PatchVtableSlot(vtable, kCmdSetComputeRootSignature, reinterpret_cast<void*>(&HookSetComputeRootSignature), orig))
		gProbe.origSetRootSig = reinterpret_cast<SetRootSigFn>(orig);
	if (PatchVtableSlot(vtable, kCmdSetComputeRootDescTable, reinterpret_cast<void*>(&HookSetComputeRootDescriptorTable), orig))
		gProbe.origSetRootTable = reinterpret_cast<SetRootTableFn>(orig);
	if (PatchVtableSlot(vtable, kCmdSetComputeRoot32BitConst, reinterpret_cast<void*>(&HookSetComputeRoot32BitConstant), orig))
		gProbe.origSetRootConst = reinterpret_cast<SetRootConstFn>(orig);
	if (PatchVtableSlot(vtable, kCmdSetComputeRoot32BitConsts, reinterpret_cast<void*>(&HookSetComputeRoot32BitConstants), orig))
		gProbe.origSetRootConsts = reinterpret_cast<SetRootConstsFn>(orig);
	gProbe.patchedCmdVtable = vtable;
}

// ---- GPU & Synthetic Texture Helpers ----
std::string DetectArchTag(const DXGI_ADAPTER_DESC1& desc)
{
	if (desc.VendorId == 0x1002u)
	{
		const auto arch = VulkanPolicy::ClassifyAmdArch(desc.VendorId, desc.DeviceId, desc.Description);
		switch (arch)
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

ComPtr<ID3D12Resource> CreateTex2D(ID3D12Device* dev, uint32_t w, uint32_t h, DXGI_FORMAT fmt,
	D3D12_RESOURCE_FLAGS flags, D3D12_RESOURCE_STATES initState, const wchar_t* name)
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
	const HRESULT hr = dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, initState, nullptr, IID_PPV_ARGS(&res));
	if (FAILED(hr) || !res)
	{
		std::printf("ERROR: CreateCommittedResource(%ls, %ux%u, fmt=%u) failed hr=0x%08X\n",
			name, w, h, static_cast<unsigned>(fmt), static_cast<unsigned>(hr));
		return nullptr;
	}
	if (name)
		res->SetName(name);
	return res;
}

uint16_t FloatToHalf(float f) noexcept
{
	uint32_t x = 0;
	std::memcpy(&x, &f, sizeof(x));
	const uint32_t sign = (x >> 16) & 0x8000u;
	int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
	uint32_t mant = x & 0x7FFFFFu;
	if (exp <= 0) return static_cast<uint16_t>(sign);
	if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
	return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

bool UploadSyntheticTexture(ID3D12Device* dev, ID3D12GraphicsCommandList* list,
	ID3D12Resource* dst, DXGI_FORMAT fmt, uint32_t w, uint32_t h, uint32_t shiftPx,
	std::vector<ComPtr<ID3D12Resource>>& uploadKeepAlive)
{
	const auto dstDesc = dst->GetDesc();
	D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{};
	UINT numRows = 0;
	UINT64 rowSize = 0, totalBytes = 0;
	dev->GetCopyableFootprints(&dstDesc, 0, 1, 0, &fp, &numRows, &rowSize, &totalBytes);

	D3D12_HEAP_PROPERTIES hp{};
	hp.Type = D3D12_HEAP_TYPE_UPLOAD;
	D3D12_RESOURCE_DESC bd{};
	bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
	bd.Width = totalBytes;
	bd.Height = 1;
	bd.DepthOrArraySize = 1;
	bd.MipLevels = 1;
	bd.SampleDesc.Count = 1;
	bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;

	ComPtr<ID3D12Resource> up;
	if (FAILED(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&up))))
		return false;

	uint8_t* mapped = nullptr;
	if (FAILED(up->Map(0, nullptr, reinterpret_cast<void**>(&mapped))) || !mapped)
		return false;

	const uint32_t pitch = fp.Footprint.RowPitch;
	for (uint32_t y = 0; y < h; ++y)
	{
		uint8_t* row = mapped + fp.Offset + uint64_t(y) * pitch;
		if (fmt == DXGI_FORMAT_R8G8B8A8_UNORM)
		{
			for (uint32_t x = 0; x < w; ++x)
			{
				const uint32_t sx = (x + shiftPx) % w;
				const uint32_t hash = ((sx * 73856093u) ^ (y * 19349663u)) & 0x1Fu;
				row[x * 4 + 0] = static_cast<uint8_t>((sx * 220u / std::max(1u, w)) + hash);
				row[x * 4 + 1] = static_cast<uint8_t>((y * 220u / std::max(1u, h)) + (hash >> 1));
				row[x * 4 + 2] = static_cast<uint8_t>(((sx + y) * 180u / std::max(1u, w + h)) + 24u);
				row[x * 4 + 3] = 255u;
			}
		}
		else if (fmt == DXGI_FORMAT_R32_FLOAT)
		{
			auto* frow = reinterpret_cast<float*>(row);
			for (uint32_t x = 0; x < w; ++x)
				frow[x] = 0.25f + 0.5f * (static_cast<float>((x + shiftPx) % w) / static_cast<float>(std::max(1u, w)));
		}
		else if (fmt == DXGI_FORMAT_R16G16_FLOAT)
		{
			auto* hrow = reinterpret_cast<uint16_t*>(row);
			const uint16_t mvx = FloatToHalf(2.0f);
			const uint16_t mvy = FloatToHalf(0.5f);
			for (uint32_t x = 0; x < w; ++x)
			{
				hrow[x * 2 + 0] = mvx;
				hrow[x * 2 + 1] = mvy;
			}
		}
	}
	up->Unmap(0, nullptr);

	D3D12_TEXTURE_COPY_LOCATION srcLoc{};
	srcLoc.pResource = up.Get();
	srcLoc.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
	srcLoc.PlacedFootprint = fp;

	D3D12_TEXTURE_COPY_LOCATION dstLoc{};
	dstLoc.pResource = dst;
	dstLoc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
	dstLoc.SubresourceIndex = 0;

	list->CopyTextureRegion(&dstLoc, 0, 0, 0, &srcLoc, nullptr);
	Barrier(list, dst, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
	uploadKeepAlive.push_back(std::move(up));
	return true;
}

void FillSyntheticFrame(xefgd_frame_t& f, uint32_t w, uint32_t h,
	ID3D12Resource* bb, ID3D12Resource* hudless, ID3D12Resource* depth, ID3D12Resource* mv,
	bool resetHistory)
{
	std::memset(&f, 0, sizeof(f));
	auto setRes = [&](xefgd_resource_t& r, ID3D12Resource* p) {
		r.pResource = p;
		r.base = { 0, 0 };
		r.size = { w, h };
	};
	setRes(f.backBuffer, bb);
	setRes(f.hudlessColor, hudless);
	setRes(f.depth, depth);
	setRes(f.motionVectors, mv);

	// Identity view matrix + standard perspective projection (identical across prev/next -> no scene cut).
	f.viewMatrix[0] = 1.0f;
	f.viewMatrix[5] = 1.0f;
	f.viewMatrix[10] = 1.0f;
	f.viewMatrix[15] = 1.0f;

	const float aspect = static_cast<float>(w) / static_cast<float>(std::max(1u, h));
	const float fovScale = 1.0f / std::tan(0.5f * 1.04719755f); // 60 deg vertical FOV
	const float zNear = 0.1f, zFar = 1000.0f;
	f.projectionMatrix[0] = fovScale / aspect;
	f.projectionMatrix[5] = fovScale;
	f.projectionMatrix[10] = zFar / (zFar - zNear);
	f.projectionMatrix[11] = 1.0f;
	f.projectionMatrix[14] = (-zNear * zFar) / (zFar - zNear);

	f.outputResolution[0] = static_cast<float>(w);
	f.outputResolution[1] = static_cast<float>(h);
	f.jitterOffset[0] = 0.0f;
	f.jitterOffset[1] = 0.0f;
	f.motionVectorScale[0] = 1.0f;
	f.motionVectorScale[1] = 1.0f;
	f.resetHistory = resetHistory ? 1u : 0u;
	f.frameRenderTime = 16.667f;
}

bool WaitForQueue(ID3D12CommandQueue* queue, ID3D12Fence* fence, HANDLE fenceEvent, uint64_t& fenceVal)
{
	++fenceVal;
	if (FAILED(queue->Signal(fence, fenceVal)))
		return false;
	if (fence->GetCompletedValue() < fenceVal)
	{
		if (FAILED(fence->SetEventOnCompletion(fenceVal, fenceEvent)))
			return false;
		if (WaitForSingleObject(fenceEvent, 30000) != WAIT_OBJECT_0)
			return false;
	}
	return true;
}

struct Resolution
{
	uint32_t w = 0;
	uint32_t h = 0;
};

bool ParseResArg(const std::string& arg, std::vector<Resolution>& out)
{
	out.clear();
	if (arg == "all")
	{
		out = { { 1920, 1080 }, { 2560, 1440 }, { 3840, 2160 } };
		return true;
	}
	if (arg == "1080p") { out = { { 1920, 1080 } }; return true; }
	if (arg == "1440p") { out = { { 2560, 1440 } }; return true; }
	if (arg == "4k" || arg == "2160p") { out = { { 3840, 2160 } }; return true; }
	const auto xPos = arg.find_first_of("xX");
	if (xPos == std::string::npos)
		return false;
	const uint32_t w = static_cast<uint32_t>(std::strtoul(arg.substr(0, xPos).c_str(), nullptr, 10));
	const uint32_t h = static_cast<uint32_t>(std::strtoul(arg.substr(xPos + 1).c_str(), nullptr, 10));
	if (w < 64 || h < 64 || w > 16384 || h > 16384)
		return false;
	out = { { w, h } };
	return true;
}

} // namespace

int main(int argc, char** argv)
{
	std::filesystem::path outDir = "extract_out";
	std::filesystem::path payloadDir;
	std::filesystem::path xefgDllPath;
	std::string resArg = "all";
	uint32_t cliWidth = 0;
	uint32_t cliHeight = 0;
	std::string framesArg = "all";
	uint32_t warmupPairs = 60;
	uint32_t measurePairs = 20;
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
		if (a == "--out") outDir = needVal("--out");
		else if (a == "--payload") payloadDir = needVal("--payload");
		else if (a == "--xefg-dll") xefgDllPath = needVal("--xefg-dll");
		else if (a == "--res") resArg = needVal("--res");
		else if (a == "--width") cliWidth = static_cast<uint32_t>(std::strtoul(needVal("--width"), nullptr, 10));
		else if (a == "--height") cliHeight = static_cast<uint32_t>(std::strtoul(needVal("--height"), nullptr, 10));
		else if (a == "--dump-programs") { gProbe.dumpPrograms = true; gProbe.dumpProgramsDir = needVal("--dump-programs"); }
		else if (a == "--frames") framesArg = needVal("--frames");
		else if (a == "--warmup") warmupPairs = static_cast<uint32_t>(std::strtoul(needVal("--warmup"), nullptr, 10));
		else if (a == "--measure") measurePairs = std::max<uint32_t>(1u, static_cast<uint32_t>(std::strtoul(needVal("--measure"), nullptr, 10)));
		else if (a == "--adapter") adapterOverride = std::atoi(needVal("--adapter"));
		else if (a == "--stable") stablePowerState = true;
		else if (a == "--help" || a == "-h")
		{
			std::printf(
				"Usage: xefg_graph_probe.exe [--out <dir>] [--payload <dir>] [--xefg-dll <path>]\n"
				"                            [--res all|1080p|1440p|4k|WxH] [--width <W> --height <H>]\n"
				"                            [--frames all|1|2|3|...] [--dump-programs <dir>]\n"
				"                            [--warmup <N=60>] [--measure <M=20>] [--adapter <idx>]\n");
			return 0;
		}
		else
		{
			std::printf("ERROR: unknown argument: %s\n", a.c_str());
			return 2;
		}
	}

	std::vector<Resolution> resolutions;
	if (cliWidth > 0u || cliHeight > 0u)
	{
		const uint32_t w = cliWidth > 0u ? cliWidth : 2560u;
		const uint32_t h = cliHeight > 0u ? cliHeight : 1440u;
		resolutions.push_back({ w, h, std::to_string(w) + "x" + std::to_string(h) });
	}
	else if (!ParseResArg(resArg, resolutions))
	{
		std::printf("ERROR: invalid --res '%s'\n", resArg.c_str());
		return 2;
	}

	std::vector<uint32_t> frameCounts;
	if (framesArg == "all") frameCounts = { 1u, 3u };
	else
	{
		char* endp = nullptr;
		const unsigned long fc = std::strtoul(framesArg.c_str(), &endp, 10);
		if (!framesArg.empty() && endp && *endp == '\0' && fc >= 1ul && fc <= 5ul)
			frameCounts = { static_cast<uint32_t>(fc) };
		else
		{
			std::printf("ERROR: invalid --frames '%s' (expected all or 1..5)\n", framesArg.c_str());
			return 2;
		}
	}

	if (!payloadDir.empty())
		SetEnvironmentVariableW(L"XEFG_MFG_PROGRAMS_DIR", payloadDir.c_str());

	std::error_code ec;
	std::filesystem::create_directories(outDir, ec);

	// 1. Load libxess_fg.dll
	bool xefgLoaded = false;
	if (!xefgDllPath.empty())
	{
		HMODULE h = LoadLibraryW(xefgDllPath.c_str());
		if (h && XeFG::Resolve(h))
			xefgLoaded = true;
		else
			std::printf("ERROR: failed to load/resolve libxess_fg.dll from %s\n", Log::PathToUtf8(xefgDllPath).c_str());
	}
	else
	{
		// XeFG::Load (XeFGLoader.cpp) searches the game/OptiScaler layout and is not linked here:
		// the probe takes libxess_fg.dll from next to the exe (or --xefg-dll).
		{
			const auto localDll = ThisModulePath().parent_path() / L"libxess_fg.dll";
			if (std::filesystem::exists(localDll))
			{
				HMODULE h = LoadLibraryW(localDll.c_str());
				if (h && XeFG::Resolve(h))
					xefgLoaded = true;
			}
		}
	}
	if (!xefgLoaded || !XeFG::Module())
	{
		std::printf("ERROR: libxess_fg.dll not found or incompatible.\n");
		std::printf("Place libxess_fg.dll next to xefg_graph_probe.exe or pass --xefg-dll <path>.\n");
		return 1;
	}

	// 2. Select DXGI hardware adapter & create D3D12 device
	ComPtr<IDXGIFactory6> factory;
	if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory))))
	{
		std::printf("ERROR: CreateDXGIFactory1 failed\n");
		return 1;
	}

	ComPtr<IDXGIAdapter1> chosenAdapter;
	DXGI_ADAPTER_DESC1 chosenDesc{};
	uint64_t bestVram = 0;
	for (UINT idx = 0; ; ++idx)
	{
		ComPtr<IDXGIAdapter1> cand;
		if (factory->EnumAdapters1(idx, &cand) == DXGI_ERROR_NOT_FOUND)
			break;
		DXGI_ADAPTER_DESC1 d{};
		cand->GetDesc1(&d);
		if (adapterOverride >= 0)
		{
			if (static_cast<int>(idx) == adapterOverride)
			{
				chosenAdapter = cand;
				chosenDesc = d;
				break;
			}
			continue;
		}
		if ((d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0)
			continue;
		if (!chosenAdapter || d.DedicatedVideoMemory > bestVram)
		{
			chosenAdapter = cand;
			chosenDesc = d;
			bestVram = d.DedicatedVideoMemory;
		}
	}
	if (!chosenAdapter)
	{
		std::printf("ERROR: no suitable DXGI hardware adapter found\n");
		return 1;
	}

	const std::string archTag = DetectArchTag(chosenDesc);
	const std::string gpuName = adapter_identity::WideToAsciiJson(chosenDesc.Description, 96);
	std::printf("GPU: %s (vendor=0x%04X device=0x%04X arch=%s VRAM=%llu MB)\n",
		gpuName.c_str(), chosenDesc.VendorId, chosenDesc.DeviceId, archTag.c_str(),
		static_cast<unsigned long long>(chosenDesc.DedicatedVideoMemory / (1024ull * 1024ull)));

	ComPtr<ID3D12Device> device;
	if (FAILED(D3D12CreateDevice(chosenAdapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&device))) || !device)
	{
		std::printf("ERROR: D3D12CreateDevice failed\n");
		return 1;
	}
	if (stablePowerState && !xefg_tools::ApplyStablePowerState(device, chosenAdapter.Get(), D3D_FEATURE_LEVEL_12_0))
		return 1;

	// Hook ID3D12Device BEFORE XeFG creates any PSOs or descriptors!
	InstallDeviceHooks(device.Get());

	// 3. Install Model 16 payload & force Model 16
	const auto progDir = MfgKernels::ProgramsDirectory();
	std::printf("Payload directory: %s\n", Log::PathToUtf8(progDir).c_str());
	if (!MfgKernels::Install(XeFG::Module()))
	{
		std::printf("ERROR: MfgKernels::Install failed (check xefg_mfg_programs next to exe or --payload)\n");
		return 1;
	}
	XeFG::OverrideModel(MfgKernels::MfgModel);

	// 4. Create command queue, allocator, command list, fence, and timestamp query resources
	D3D12_COMMAND_QUEUE_DESC qd{};
	qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
	ComPtr<ID3D12CommandQueue> queue;
	if (FAILED(device->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue))))
	{
		std::printf("ERROR: CreateCommandQueue failed\n");
		return 1;
	}
	uint64_t freqHz = 0;
	(void)queue->GetTimestampFrequency(&freqHz);
	std::printf("Timestamp frequency: %llu Hz\n", static_cast<unsigned long long>(freqHz));

	ComPtr<ID3D12CommandAllocator> alloc;
	ComPtr<ID3D12GraphicsCommandList> cmdList;
	if (FAILED(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&alloc))) ||
		FAILED(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc.Get(), nullptr, IID_PPV_ARGS(&cmdList))))
	{
		std::printf("ERROR: CreateCommandAllocator/List failed\n");
		return 1;
	}
	cmdList->Close();
	InstallCmdListHooks(cmdList.Get());

	ComPtr<ID3D12Fence> fence;
	if (FAILED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence))))
	{
		std::printf("ERROR: CreateFence failed\n");
		return 1;
	}
	HANDLE fenceEvent = CreateEventW(nullptr, FALSE, FALSE, nullptr);
	uint64_t fenceVal = 0;

	D3D12_QUERY_HEAP_DESC qhd{};
	qhd.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
	qhd.Count = kMaxDumpDispatches * 2u;
	ComPtr<ID3D12QueryHeap> queryHeap;
	if (FAILED(device->CreateQueryHeap(&qhd, IID_PPV_ARGS(&queryHeap))))
	{
		std::printf("ERROR: CreateQueryHeap failed\n");
		CloseHandle(fenceEvent);
		return 1;
	}

	D3D12_HEAP_PROPERTIES rbHp{};
	rbHp.Type = D3D12_HEAP_TYPE_READBACK;
	D3D12_RESOURCE_DESC rbRd{};
	rbRd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
	rbRd.Width = uint64_t(kMaxDumpDispatches) * 2u * sizeof(uint64_t);
	rbRd.Height = 1;
	rbRd.DepthOrArraySize = 1;
	rbRd.MipLevels = 1;
	rbRd.SampleDesc.Count = 1;
	rbRd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
	ComPtr<ID3D12Resource> rbBuf;
	if (FAILED(device->CreateCommittedResource(&rbHp, D3D12_HEAP_FLAG_NONE, &rbRd,
		D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&rbBuf))))
	{
		std::printf("ERROR: CreateCommittedResource(readback) failed\n");
		CloseHandle(fenceEvent);
		return 1;
	}

	uint64_t* rbMapped = nullptr;
	if (FAILED(rbBuf->Map(0, nullptr, reinterpret_cast<void**>(&rbMapped))) || !rbMapped)
	{
		std::printf("ERROR: readback Map failed\n");
		CloseHandle(fenceEvent);
		return 1;
	}

	int exitCode = 0;

	// 5. Run each (resolution, maxInterpolatedFrames) configuration
	for (const auto& res : resolutions)
	{
		// Allocate & populate synthetic inputs for this resolution
		ComPtr<ID3D12Resource> bb[2], hudless[2], depth[2], mv[2];
		for (int k = 0; k < 2; ++k)
		{
			wchar_t nm[64]{};
			std::swprintf(nm, std::size(nm), L"probe_backbuffer_%d", k);
			bb[k] = CreateTex2D(device.Get(), res.w, res.h, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, nm);
			std::swprintf(nm, std::size(nm), L"probe_hudless_%d", k);
			hudless[k] = CreateTex2D(device.Get(), res.w, res.h, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, nm);
			std::swprintf(nm, std::size(nm), L"probe_depth_%d", k);
			depth[k] = CreateTex2D(device.Get(), res.w, res.h, DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, nm);
			std::swprintf(nm, std::size(nm), L"probe_mvecs_%d", k);
			mv[k] = CreateTex2D(device.Get(), res.w, res.h, DXGI_FORMAT_R16G16_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, nm);
			if (!bb[k] || !hudless[k] || !depth[k] || !mv[k])
			{
				exitCode = 1;
				break;
			}
		}
		if (exitCode != 0)
			break;

		alloc->Reset();
		cmdList->Reset(alloc.Get(), nullptr);
		std::vector<ComPtr<ID3D12Resource>> uploads;
		for (int k = 0; k < 2; ++k)
		{
			const uint32_t shift = static_cast<uint32_t>(k * 2);
			UploadSyntheticTexture(device.Get(), cmdList.Get(), bb[k].Get(), DXGI_FORMAT_R8G8B8A8_UNORM, res.w, res.h, shift, uploads);
			UploadSyntheticTexture(device.Get(), cmdList.Get(), hudless[k].Get(), DXGI_FORMAT_R8G8B8A8_UNORM, res.w, res.h, shift, uploads);
			UploadSyntheticTexture(device.Get(), cmdList.Get(), depth[k].Get(), DXGI_FORMAT_R32_FLOAT, res.w, res.h, shift, uploads);
			UploadSyntheticTexture(device.Get(), cmdList.Get(), mv[k].Get(), DXGI_FORMAT_R16G16_FLOAT, res.w, res.h, shift, uploads);
		}
		cmdList->Close();
		ID3D12CommandList* uploadLists[] = { cmdList.Get() };
		queue->ExecuteCommandLists(1, uploadLists);
		WaitForQueue(queue.Get(), fence.Get(), fenceEvent, fenceVal);
		uploads.clear();

		for (const uint32_t maxFrames : frameCounts)
		{
			std::printf("\n=== Probing %ux%u f%u ===\n", res.w, res.h, maxFrames);
			XeFG::SetMaxInterpolatedFrames(maxFrames);
			XeFG::OverrideModel(MfgKernels::MfgModel);

			xefgd_handle_t ctx = nullptr;
			const xefgd_result_t cr = XeFG::CreateContext(device.Get(), &ctx);
			if (cr != XEFGD_RESULT_SUCCESS || !ctx)
			{
				std::printf("ERROR: XeFG::CreateContext failed (%d)\n", cr);
				exitCode = 1;
				continue;
			}

			xefgd_init_params_t initP{};
			initP.outputResolution = { res.w, res.h };
			initP.backBufferFormat = static_cast<uint32_t>(DXGI_FORMAT_R8G8B8A8_UNORM);
			initP.initFlags = XEFGD_INIT_FLAG_NONE;
			initP.maxInterpolatedFrames = maxFrames;
			initP.uiMode = XEFGD_UI_MODE_BACKBUFFER_HUDLESS;
			const xefgd_result_t ir = XeFG::Init(ctx, initP);
			const int32_t activeModel = XeFG::ContextModel(ctx);
			std::printf("XeFG::Init=%d, ContextModel=%d (expected %d)\n", ir, activeModel, MfgKernels::MfgModel);
			if (ir != XEFGD_RESULT_SUCCESS)
			{
				std::printf("ERROR: XeFG::Init failed (%d)\n", ir);
				XeFG::Destroy(ctx);
				exitCode = 1;
				continue;
			}

			std::vector<ComPtr<ID3D12Resource>> outputs(maxFrames);
			std::vector<ID3D12Resource*> outPtrs(maxFrames, nullptr);
			std::vector<xefgd_2d_t> outBases(maxFrames, xefgd_2d_t{ 0, 0 });
			for (uint32_t fi = 0; fi < maxFrames; ++fi)
			{
				wchar_t nm[64]{};
				std::swprintf(nm, std::size(nm), L"probe_output_%u", fi);
				outputs[fi] = CreateTex2D(device.Get(), res.w, res.h, DXGI_FORMAT_R8G8B8A8_UNORM,
					D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nm);
				outPtrs[fi] = outputs[fi].Get();
			}

			auto runSingleExecute = [&](uint32_t pairIdx, uint32_t firstFrameIdx, bool capture, std::vector<DispatchRecord>* capturedOut) -> bool {
				const int prevIdx = static_cast<int>(pairIdx & 1u);
				const int nextIdx = prevIdx ^ 1;
				const bool resetHistory = (pairIdx == 0u && firstFrameIdx == 0u);

				xefgd_exec_params_t ep{};
				FillSyntheticFrame(ep.prev, res.w, res.h, bb[prevIdx].Get(), hudless[prevIdx].Get(), depth[prevIdx].Get(), mv[prevIdx].Get(), false);
				FillSyntheticFrame(ep.next, res.w, res.h, bb[nextIdx].Get(), hudless[nextIdx].Get(), depth[nextIdx].Get(), mv[nextIdx].Get(), resetHistory);
				ep.ppOutputs = outPtrs.data();
				ep.pOutputBases = outBases.data();
				ep.numInterpolatedFrames = static_cast<uint8_t>(maxFrames);
				ep.uiCompositionEnabled = 1u;
				ep.firstFrameIndex = firstFrameIdx;
				ep.frameCount = 1u;

				alloc->Reset();
				cmdList->Reset(alloc.Get(), nullptr);

				if (capture)
				{
					std::lock_guard lock(gProbe.mutex);
					gProbe.targetCmdList = cmdList.Get();
					gProbe.queryHeap = queryHeap.Get();
					gProbe.currentPso = nullptr;
					gProbe.barriersSinceLast = 0;
					gProbe.boundHeapGpuStart = 0;
					gProbe.boundHeapCpuStart = 0;
					gProbe.boundHeapDescCount = 0;
					gProbe.tablePtrs[0] = 0;
					gProbe.tablePtrs[1] = 0;
					gProbe.rootState = {};
					gProbe.records.clear();
					gProbe.records.reserve(128);
					for (uint32_t q = 0; q < kMaxDumpDispatches * 2u; ++q)
						rbMapped[q] = kTimestampSentinel;
					gProbe.capturing.store(true, std::memory_order_release);
				}

				const xefgd_result_t er = XeFG::Execute(ctx, cmdList.Get(), ep);

				uint32_t recCount = 0;
				if (capture)
				{
					gProbe.capturing.store(false, std::memory_order_release);
					{
						std::lock_guard lock(gProbe.mutex);
						recCount = static_cast<uint32_t>(gProbe.records.size());
					}
					if (recCount > 0u)
						cmdList->ResolveQueryData(queryHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0u, recCount * 2u, rbBuf.Get(), 0u);
				}

				cmdList->Close();
				ID3D12CommandList* lists[] = { cmdList.Get() };
				queue->ExecuteCommandLists(1, lists);
				if (!WaitForQueue(queue.Get(), fence.Get(), fenceEvent, fenceVal))
				{
					std::printf("ERROR: WaitForQueue failed\n");
					return false;
				}
				if (er != XEFGD_RESULT_SUCCESS)
				{
					std::printf("ERROR: XeFG::Execute(pair=%u, frame=%u) failed (%d)\n", pairIdx, firstFrameIdx, er);
					return false;
				}

				if (capture && capturedOut)
				{
					{
						std::lock_guard lock(gProbe.mutex);
						*capturedOut = gProbe.records;
					}
					for (size_t i = 0; i < capturedOut->size(); ++i)
					{
						(*capturedOut)[i].startTick = rbMapped[i * 2u];
						(*capturedOut)[i].endTick = rbMapped[i * 2u + 1u];
					}
				}
				return true;
			};

			// Warmup pairs (default 60 so GPU clocks reach steady boost before measuring)
			bool ok = true;
			for (uint32_t p = 0; p < warmupPairs && ok; ++p)
			{
				for (uint32_t fi = 0; fi < maxFrames && ok; ++fi)
					ok = runSingleExecute(p, fi, false, nullptr);
			}

			// Measure pairs (default 20): capture structure on sample 0, aggregate per-dispatch p50 & p90 across all samples
			if (ok)
			{
				std::vector<std::vector<DispatchRecord>> baseRecords(maxFrames);
				std::vector<std::vector<std::vector<double>>> perDispatchUs(maxFrames);
				for (uint32_t m = 0; m < measurePairs && ok; ++m)
				{
					const uint32_t pairIdx = warmupPairs + m;
					for (uint32_t fi = 0; fi < maxFrames && ok; ++fi)
					{
						std::vector<DispatchRecord> sample;
						ok = runSingleExecute(pairIdx, fi, true, &sample);
						if (!ok) break;
						if (m == 0u)
						{
							baseRecords[fi] = sample;
							perDispatchUs[fi].resize(sample.size());
						}
						const size_t n = std::min(sample.size(), perDispatchUs[fi].size());
						for (size_t di = 0; di < n; ++di)
							perDispatchUs[fi][di].push_back(TicksToMicros(sample[di].startTick, sample[di].endTick, freqHz));
					}
				}

				for (uint32_t fi = 0; fi < maxFrames && ok; ++fi)
				{
					auto& recs = baseRecords[fi];
					double sumP90Us = 0.0;
					for (size_t di = 0; di < recs.size(); ++di)
					{
						const double p50 = ComputePercentileUs(perDispatchUs[fi][di], 0.50);
						const double p90 = ComputePercentileUs(perDispatchUs[fi][di], 0.90);
						recs[di].startTick = 0ull;
						recs[di].endTick = (freqHz > 0u) ? static_cast<uint64_t>(std::llround(p50 * static_cast<double>(freqHz) / 1.0e6)) : 0ull;
						recs[di].p90Us = p90;
						sumP90Us += p90;
					}
					char fname[128]{};
					if (maxFrames == 1u)
						std::snprintf(fname, sizeof(fname), "graph_%s_%ux%u_f1.tsv", archTag.c_str(), res.w, res.h);
					else
						std::snprintf(fname, sizeof(fname), "graph_%s_%ux%u_f%u_i%u.tsv", archTag.c_str(), res.w, res.h, maxFrames, fi);

					char hdr[256]{};
					std::snprintf(hdr, sizeof(hdr),
						"v17r54 XeFgGraphProbe %ux%u f%u frame_idx=%u model=%d arch=%s gpu=%s warmup=%u measure=%u",
						res.w, res.h, maxFrames, fi, activeModel, archTag.c_str(), gpuName.c_str(), warmupPairs, measurePairs);
					const std::string tsv = FormatDispatchGraphTsv(recs, freqHz, hdr);
					const auto fullPath = outDir / fname;
					std::ofstream f(fullPath, std::ios::binary | std::ios::trunc);
					if (!f.is_open())
					{
						std::printf("ERROR: failed to write %s\n", Log::PathToUtf8(fullPath).c_str());
						ok = false;
						break;
					}
					f.write(tsv.data(), static_cast<std::streamsize>(tsv.size()));
					f.flush();

					const auto totals = ComputeGroupTotals(recs, freqHz);
					std::printf("  Wrote %-40s | dispatches=%3u p50=%7.1f us p90=%7.1f us (unet=%6.1f, flow=%6.1f, stock=%6.1f)\n",
						fname, totals.totalCount, totals.totalUs, sumP90Us, totals.unetUs, totals.flowUs, totals.stockUs);
				}
			}

			if (!ok)
				exitCode = 1;

			XeFG::Destroy(ctx);
		}
	}

	rbBuf->Unmap(0, nullptr);
	CloseHandle(fenceEvent);
	if (gProbe.dumpPrograms)
		std::printf("\nDUMPED: %u stock DXIL(s), %u root signature(s) in %s\n",
		            gProbe.dumpedDxilCount, gProbe.dumpedRsCount, gProbe.dumpProgramsDir.string().c_str());
	std::printf("\nXeFgGraphProbe finished (exit=%d). Output dir: %s\n", exitCode, Log::PathToUtf8(outDir).c_str());
	return exitCode;
}
