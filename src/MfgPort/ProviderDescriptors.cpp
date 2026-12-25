// SPDX-License-Identifier: GPL-3.0-or-later
#include "ProviderDescriptors.h"

#if defined(_WIN32) || defined(XEFG_LINUX_SYNTAX_CHECK)
#include <Windows.h>
#include "Cuda/cuda_route.h"
#endif

#include <algorithm>
#include <atomic>
#include <mutex>
#include <unordered_map>

namespace xefg_provider_desc
{
namespace
{
	std::atomic<LogFunction> gLog{nullptr};
	std::atomic<bool> gHooksInstalled{false};
	std::mutex gMutex;
	std::unordered_map<uint64_t, DescriptorRecord> gDescriptors;
	std::unordered_map<uint64_t, PlacedRecord> gPlaced;

#if defined(_WIN32) || defined(XEFG_LINUX_SYNTAX_CHECK)
	// The place of a resource that the provider has placed, with the resource itself. It isn't known by its address alone: nobody says when one
	// goes, and what comes next can get the same address, a texture of the mod's or the game's as well
	constexpr GUID kPlacedGuid = { 0x5c0f2d7a, 0x94b3, 0x4e61, { 0xa8, 0x1d, 0x37, 0xe2, 0x6b, 0x90, 0x4f, 0xc5 } };

	void NotePlace(ID3D12Resource* resource, DescriptorRecord& rec) noexcept
	{
		PlacedRecord place{};
		UINT bytes = sizeof(place);
		if (!resource || FAILED(resource->GetPrivateData(kPlacedGuid, &bytes, &place)) || bytes != sizeof(place))
			return;
		rec.heap = place.heap;
		rec.heapOffset = place.offset;
		rec.placedSize = place.size;
	}

	bool ReadEnvOn(const wchar_t* name) noexcept
	{
		wchar_t buf[16]{};
		const DWORD n = GetEnvironmentVariableW(name, buf, 16);
		if (n == 0 || n >= 16)
			return false;
		return buf[0] == L'1' || _wcsicmp(buf, L"true") == 0 || _wcsicmp(buf, L"on") == 0 || _wcsicmp(buf, L"yes") == 0;
	}

	uint32_t FormatBytesPerElement(DXGI_FORMAT fmt) noexcept
	{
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
		case DXGI_FORMAT_D32_FLOAT:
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
		case DXGI_FORMAT_D16_UNORM:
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
			return 4u;
		}
	}
#endif
} // namespace

void SetLog(LogFunction log) noexcept
{
	gLog.store(log, std::memory_order_release);
}

bool ProbeEnvEnabled() noexcept
{
#if defined(_WIN32) || defined(XEFG_LINUX_SYNTAX_CHECK)
	static const bool v = ReadEnvOn(L"XEFG_OPTICAL_D3D12_PROBE");
	return v;
#else
	return false;
#endif
}

bool DispatchDumpEnvEnabled() noexcept
{
#if defined(_WIN32) || defined(XEFG_LINUX_SYNTAX_CHECK)
	static const bool v = ReadEnvOn(L"XEFG_DISPATCH_DUMP");
	return v;
#else
	return false;
#endif
}

void ResetTracking() noexcept
{
	std::lock_guard lock(gMutex);
	gDescriptors.clear();
	gPlaced.clear();
}

#if defined(_WIN32) || defined(XEFG_LINUX_SYNTAX_CHECK)

bool InstallDeviceHooks(ID3D12Device* device, bool w1dEnabled, bool probeEnabled) noexcept
{
	// Spec §3.2: install ONLY when W1d or XEFG_OPTICAL_D3D12_PROBE=1 is enabled at startup,
	// and never when XEFG_DISPATCH_DUMP=1 (same vtable slots).
	if (!device || (!w1dEnabled && !probeEnabled) || DispatchDumpEnvEnabled())
		return false;
	if (gHooksInstalled.load(std::memory_order_acquire))
		return true;
	const bool ok = xefg_cuda::InstallProviderDescriptorHooks(device);
	if (ok)
		gHooksInstalled.store(true, std::memory_order_release);
	return ok;
}

bool HooksInstalled() noexcept
{
	return gHooksInstalled.load(std::memory_order_acquire);
}

// {5E0C7C52-0B0B-4D6B-9F0E-3B1E5C6D7A41}: on such a heap, the number of XeFG's own descriptors
static constexpr GUID kOwnFrom{ 0x5e0c7c52, 0x0b0b, 0x4d6b, { 0x9f, 0x0e, 0x3b, 0x1e, 0x5c, 0x6d, 0x7a, 0x41 } };

void OnLargerDescriptorHeap(IUnknown* heap, uint32_t ownFrom) noexcept
{
	ID3D12DescriptorHeap* made = nullptr;
	if (heap && SUCCEEDED(heap->QueryInterface(__uuidof(ID3D12DescriptorHeap), reinterpret_cast<void**>(&made))) && made)
	{
		made->SetPrivateData(kOwnFrom, sizeof(ownFrom), &ownFrom);
		made->Release();
	}
}

bool OwnDescriptor(ID3D12Device* device, ID3D12DescriptorHeap* heap, uint32_t index,
	D3D12_CPU_DESCRIPTOR_HANDLE& cpu, D3D12_GPU_DESCRIPTOR_HANDLE& gpu) noexcept
{
	uint32_t from = 0;
	UINT size = sizeof(from);
	if (!device || !heap || index >= kOwnDescriptors || FAILED(heap->GetPrivateData(kOwnFrom, &size, &from)) || size != sizeof(from))
		return false;
	const uint64_t at = uint64_t(from + index) * device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
	cpu = heap->GetCPUDescriptorHandleForHeapStart();
	gpu = heap->GetGPUDescriptorHandleForHeapStart();
	cpu.ptr += static_cast<SIZE_T>(at);
	gpu.ptr += at;
	return true;
}

void OnCreateShaderResourceView(ID3D12Device* /*device*/, ID3D12Resource* resource,
	const D3D12_SHADER_RESOURCE_VIEW_DESC* desc, D3D12_CPU_DESCRIPTOR_HANDLE dest) noexcept
{
	if (!IsInProviderCall() || dest.ptr == 0)
		return;

	DescriptorRecord rec{};
	rec.resource = reinterpret_cast<uint64_t>(resource);
	rec.isUav = false;
	if (resource)
	{
		const D3D12_RESOURCE_DESC rdesc = resource->GetDesc();
		rec.width = static_cast<uint32_t>(std::min<UINT64>(rdesc.Width, 0xFFFFFFFFull));
		rec.height = rdesc.Height;
		rec.isBuffer = (rdesc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER);
		rec.viewFormat = static_cast<uint32_t>(rdesc.Format);
		if (rec.isBuffer)
		{
			rec.viewDim = 1u;
			rec.bytes = rdesc.Width;
		}
		else if (rdesc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D)
		{
			rec.viewDim = 4u;
		}
	}
	if (desc)
	{
		if (desc->Format != DXGI_FORMAT_UNKNOWN)
			rec.viewFormat = static_cast<uint32_t>(desc->Format);
		rec.defaultMapping = (desc->Shader4ComponentMapping == D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING);
		switch (desc->ViewDimension)
		{
		case D3D12_SRV_DIMENSION_BUFFER:
		{
			rec.isBuffer = true;
			rec.viewDim = 1u;
			rec.firstElement = desc->Buffer.FirstElement;
			const uint64_t elemStride = ((desc->Buffer.Flags & D3D12_BUFFER_SRV_FLAG_RAW) != 0)
				? 4ull
				: (desc->Buffer.StructureByteStride > 0u
					? static_cast<uint64_t>(desc->Buffer.StructureByteStride)
					: static_cast<uint64_t>(FormatBytesPerElement(desc->Format)));
			rec.byteOffset = rec.firstElement * elemStride;
			rec.bytes = static_cast<uint64_t>(desc->Buffer.NumElements) * elemStride;
			break;
		}
		case D3D12_SRV_DIMENSION_TEXTURE2D:
			rec.isBuffer = false;
			rec.viewDim = 4u;
			rec.mip = desc->Texture2D.MostDetailedMip;
			rec.layer = 0u;
			break;
		case D3D12_SRV_DIMENSION_TEXTURE2DARRAY:
			rec.isBuffer = false;
			rec.viewDim = (desc->Texture2DArray.ArraySize == 1u) ? 4u : 5u;
			rec.mip = desc->Texture2DArray.MostDetailedMip;
			rec.layer = desc->Texture2DArray.FirstArraySlice;
			break;
		default:
			rec.viewDim = 0u;
			break;
		}
	}
	if (resource && rec.isBuffer)
		rec.gpuVa = resource->GetGPUVirtualAddress() + rec.byteOffset;
	NotePlace(resource, rec);

	std::lock_guard lock(gMutex);
	gDescriptors[static_cast<uint64_t>(dest.ptr)] = rec;
}

void OnCreateUnorderedAccessView(ID3D12Device* /*device*/, ID3D12Resource* resource,
	ID3D12Resource* /*counterResource*/, const D3D12_UNORDERED_ACCESS_VIEW_DESC* desc,
	D3D12_CPU_DESCRIPTOR_HANDLE dest) noexcept
{
	if (!IsInProviderCall() || dest.ptr == 0)
		return;

	DescriptorRecord rec{};
	rec.resource = reinterpret_cast<uint64_t>(resource);
	rec.isUav = true;
	rec.defaultMapping = true;
	if (resource)
	{
		const D3D12_RESOURCE_DESC rdesc = resource->GetDesc();
		rec.width = static_cast<uint32_t>(std::min<UINT64>(rdesc.Width, 0xFFFFFFFFull));
		rec.height = rdesc.Height;
		rec.isBuffer = (rdesc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER);
		rec.viewFormat = static_cast<uint32_t>(rdesc.Format);
		if (rec.isBuffer)
		{
			rec.viewDim = 1u;
			rec.bytes = rdesc.Width;
		}
		else if (rdesc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D)
		{
			rec.viewDim = 4u;
		}
	}
	if (desc)
	{
		if (desc->Format != DXGI_FORMAT_UNKNOWN)
			rec.viewFormat = static_cast<uint32_t>(desc->Format);
		switch (desc->ViewDimension)
		{
		case D3D12_UAV_DIMENSION_BUFFER:
		{
			rec.isBuffer = true;
			rec.viewDim = 1u;
			rec.firstElement = desc->Buffer.FirstElement;
			const uint64_t elemStride = ((desc->Buffer.Flags & D3D12_BUFFER_UAV_FLAG_RAW) != 0)
				? 4ull
				: (desc->Buffer.StructureByteStride > 0u
					? static_cast<uint64_t>(desc->Buffer.StructureByteStride)
					: static_cast<uint64_t>(FormatBytesPerElement(desc->Format)));
			rec.byteOffset = rec.firstElement * elemStride;
			rec.bytes = static_cast<uint64_t>(desc->Buffer.NumElements) * elemStride;
			break;
		}
		case D3D12_UAV_DIMENSION_TEXTURE2D:
			rec.isBuffer = false;
			rec.viewDim = 4u;
			rec.mip = desc->Texture2D.MipSlice;
			rec.layer = 0u;
			break;
		case D3D12_UAV_DIMENSION_TEXTURE2DARRAY:
			rec.isBuffer = false;
			rec.viewDim = (desc->Texture2DArray.ArraySize == 1u) ? 4u : 5u;
			rec.mip = desc->Texture2DArray.MipSlice;
			rec.layer = desc->Texture2DArray.FirstArraySlice;
			break;
		default:
			rec.viewDim = 0u;
			break;
		}
	}
	NotePlace(resource, rec);

	std::lock_guard lock(gMutex);
	gDescriptors[static_cast<uint64_t>(dest.ptr)] = rec;
}

void OnCopyDescriptors(ID3D12Device* device, UINT numDestRanges,
	const D3D12_CPU_DESCRIPTOR_HANDLE* destStarts, const UINT* destSizes,
	UINT numSrcRanges, const D3D12_CPU_DESCRIPTOR_HANDLE* srcStarts, const UINT* srcSizes,
	D3D12_DESCRIPTOR_HEAP_TYPE heapType) noexcept
{
	if (!IsInProviderCall() || !device || heapType != D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV || !destStarts || !srcStarts)
		return;
	const UINT inc = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
	if (inc == 0u)
		return;

	std::lock_guard lock(gMutex);
	UINT sRange = 0u, sOff = 0u;
	for (UINT dRange = 0u; dRange < numDestRanges; ++dRange)
	{
		const UINT dCount = destSizes ? destSizes[dRange] : 1u;
		for (UINT dOff = 0u; dOff < dCount; ++dOff)
		{
			while (sRange < numSrcRanges)
			{
				const UINT sCount = srcSizes ? srcSizes[sRange] : 1u;
				if (sOff < sCount)
					break;
				++sRange;
				sOff = 0u;
			}
			if (sRange >= numSrcRanges)
				return;
			const uint64_t srcKey = static_cast<uint64_t>(srcStarts[sRange].ptr) + static_cast<uint64_t>(sOff) * inc;
			const uint64_t dstKey = static_cast<uint64_t>(destStarts[dRange].ptr) + static_cast<uint64_t>(dOff) * inc;
			const auto it = gDescriptors.find(srcKey);
			if (it != gDescriptors.end())
				gDescriptors[dstKey] = it->second;
			else
				gDescriptors.erase(dstKey);
			++sOff;
		}
	}
}

void OnCopyDescriptorsSimple(ID3D12Device* device, UINT numDescriptors,
	D3D12_CPU_DESCRIPTOR_HANDLE destStart, D3D12_CPU_DESCRIPTOR_HANDLE srcStart,
	D3D12_DESCRIPTOR_HEAP_TYPE heapType) noexcept
{
	if (!IsInProviderCall() || !device || heapType != D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV || numDescriptors == 0u)
		return;
	const UINT inc = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
	if (inc == 0u)
		return;

	std::lock_guard lock(gMutex);
	for (UINT i = 0u; i < numDescriptors; ++i)
	{
		const uint64_t srcKey = static_cast<uint64_t>(srcStart.ptr) + static_cast<uint64_t>(i) * inc;
		const uint64_t dstKey = static_cast<uint64_t>(destStart.ptr) + static_cast<uint64_t>(i) * inc;
		const auto it = gDescriptors.find(srcKey);
		if (it != gDescriptors.end())
			gDescriptors[dstKey] = it->second;
		else
			gDescriptors.erase(dstKey);
	}
}

void OnCreatePlacedResource(ID3D12Device* device, ID3D12Heap* heap, UINT64 heapOffset,
	const D3D12_RESOURCE_DESC* desc, ID3D12Resource* created) noexcept
{
	if (!IsInProviderCall() || !device || !heap || !desc || !created)
		return;
	const D3D12_RESOURCE_ALLOCATION_INFO info = device->GetResourceAllocationInfo(0u, 1u, desc);
	PlacedRecord rec{};
	rec.heap = reinterpret_cast<uint64_t>(heap);
	rec.offset = heapOffset;
	rec.size = info.SizeInBytes;
	rec.generation = gProviderGeneration.load(std::memory_order_acquire);
	created->SetPrivateData(kPlacedGuid, sizeof(rec), &rec);

	std::lock_guard lock(gMutex);
	gPlaced[reinterpret_cast<uint64_t>(created)] = rec;
}

bool ResolveGpuHandle(ID3D12Device* device, ID3D12DescriptorHeap* heap,
	D3D12_GPU_DESCRIPTOR_HANDLE gpuHandle, uint32_t descriptorOffset,
	OpticalD3d12Policy::D3d12DescriptorInfo& out) noexcept
{
	out = {};
	if (!device || !heap || gpuHandle.ptr == 0)
		return false;
	const UINT inc = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
	if (inc == 0u)
		return false;
	const D3D12_GPU_DESCRIPTOR_HANDLE gpuStart = heap->GetGPUDescriptorHandleForHeapStart();
	const D3D12_CPU_DESCRIPTOR_HANDLE cpuStart = heap->GetCPUDescriptorHandleForHeapStart();
	if (gpuHandle.ptr < gpuStart.ptr)
		return false;
	const uint64_t byteDelta = gpuHandle.ptr - gpuStart.ptr;
	if ((byteDelta % inc) != 0u)
		return false;
	const uint64_t descIdx = (byteDelta / inc) + static_cast<uint64_t>(descriptorOffset);
	const D3D12_DESCRIPTOR_HEAP_DESC hd = heap->GetDesc();
	if (descIdx >= hd.NumDescriptors)
		return false;
	const uint64_t cpuKey = static_cast<uint64_t>(cpuStart.ptr) + descIdx * inc;

	std::lock_guard lock(gMutex);
	const auto it = gDescriptors.find(cpuKey);
	if (it == gDescriptors.end())
		return false;
	const DescriptorRecord& r = it->second;
	out.resource = r.resource;
	out.viewFormat = r.viewFormat;
	out.viewDim = r.viewDim;
	out.mip = r.mip;
	out.layer = r.layer;
	out.defaultMapping = r.defaultMapping;
	out.isUav = r.isUav;
	out.isBuffer = r.isBuffer;
	out.firstElement = r.firstElement;
	out.byteOffset = r.byteOffset;
	out.bytes = r.bytes;
	out.gpuVa = r.gpuVa;
	out.width = r.width;
	out.height = r.height;

	out.heap = r.heap;
	out.heapOffset = r.heapOffset;
	out.placedSize = r.placedSize;
	out.createdByProvider = r.heap != 0;
	return true;
}

bool ResolveCpuHandle(D3D12_CPU_DESCRIPTOR_HANDLE cpuHandle,
	OpticalD3d12Policy::D3d12DescriptorInfo& out) noexcept
{
	out = {};
	if (cpuHandle.ptr == 0)
		return false;
	std::lock_guard lock(gMutex);
	const auto it = gDescriptors.find(static_cast<uint64_t>(cpuHandle.ptr));
	if (it == gDescriptors.end())
		return false;
	const DescriptorRecord& r = it->second;
	out.resource = r.resource;
	out.viewFormat = r.viewFormat;
	out.viewDim = r.viewDim;
	out.mip = r.mip;
	out.layer = r.layer;
	out.defaultMapping = r.defaultMapping;
	out.isUav = r.isUav;
	out.isBuffer = r.isBuffer;
	out.firstElement = r.firstElement;
	out.byteOffset = r.byteOffset;
	out.bytes = r.bytes;
	out.gpuVa = r.gpuVa;
	out.width = r.width;
	out.height = r.height;
	out.heap = r.heap;
	out.heapOffset = r.heapOffset;
	out.placedSize = r.placedSize;
	out.createdByProvider = r.heap != 0;
	return true;
}

bool HasPlacedOverlap(uint64_t resourcePtr) noexcept
{
	if (resourcePtr == 0)
		return false;
	std::lock_guard lock(gMutex);
	const auto it = gPlaced.find(resourcePtr);
	if (it == gPlaced.end() || it->second.heap == 0 || it->second.size == 0)
		return false;
	const PlacedRecord& target = it->second;
	const uint64_t tEnd = target.offset + target.size;
	for (const auto& [otherPtr, other] : gPlaced)
	{
		if (otherPtr == resourcePtr || other.heap != target.heap || other.size == 0 ||
			other.generation != target.generation)
			continue;
		const uint64_t oEnd = other.offset + other.size;
		if (target.offset < oEnd && other.offset < tEnd)
			return true;
	}
	return false;
}

#endif // _WIN32 || XEFG_LINUX_SYNTAX_CHECK

} // namespace xefg_provider_desc
