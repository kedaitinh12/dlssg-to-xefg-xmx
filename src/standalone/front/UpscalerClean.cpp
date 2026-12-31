// SPDX-License-Identifier: GPL-3.0-or-later
//
// Before an upscaler, on the same list: the game's picture and its motion vectors without numbers that are none (SrClean.hlsl), in textures of our own.
#include "Upscaler.h"

#include "XemfgSrClean.h"

#include <wrl/client.h>

#include <cstdio>
#include <cstring>
#include <utility>

using Microsoft::WRL::ComPtr;

namespace xemfg_standalone
{
namespace
{
constexpr UINT kTable = 3u, kPasses = 2u, kRing = 16u; // kRing: calls until a table is written again, and a count is read
constexpr auto kRead = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
constexpr auto kWrite = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;

// Only these can hold a number that is none
bool CanBreak(DXGI_FORMAT f) noexcept
{
	return Float(f) || f == DXGI_FORMAT_R16G16_FLOAT || f == DXGI_FORMAT_R32G32_FLOAT;
}

class Cleaner final : public SrCleaner
{
public:
	bool Fits(const OptiUpscale& u) const noexcept override
	{
		const OptiFgTexture* const all[kPasses] = { &u.color, &u.motion };
		for (UINT i = 0u; i < kPasses; ++i)
		{
			const D3D12_RESOURCE_DESC d = static_cast<ID3D12Resource*>(all[i]->resource)->GetDesc();
			if (d.Width != made[i].Width || d.Height != made[i].Height || d.Format != made[i].Format)
				return false;
		}
		return true;
	}

	bool Open(ID3D12Device* d, const OptiUpscale& first, std::string& why)
	{
		device = d;
		made[0] = static_cast<ID3D12Resource*>(first.color.resource)->GetDesc();
		made[1] = static_cast<ID3D12Resource*>(first.motion.resource)->GetDesc();
		if (!CanBreak(ViewFormat(made[0].Format)) && !CanBreak(ViewFormat(made[1].Format)))
			return true; // there is nothing to do
		const auto serialize = reinterpret_cast<decltype(&D3D12SerializeRootSignature)>(GetProcAddress(GetModuleHandleW(L"d3d12.dll"), "D3D12SerializeRootSignature"));
		D3D12_DESCRIPTOR_RANGE ranges[2]{ { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1u, 0, 0, 0 }, { D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 2u, 0, 0, 1u } };
		D3D12_ROOT_PARAMETER params[2]{};
		params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
		params[0].Constants = { 0, 0, 4u };
		params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
		params[1].DescriptorTable = { 2u, ranges };
		const D3D12_ROOT_SIGNATURE_DESC desc{ 2, params, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE };
		ComPtr<ID3DBlob> blob, error;
		HRESULT hr = serialize ? serialize(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &error) : E_NOINTERFACE;
		if (SUCCEEDED(hr)) hr = device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&root));
		D3D12_COMPUTE_PIPELINE_STATE_DESC p{};
		p.pRootSignature = root.Get();
		p.CS = { g_XemfgSrClean, sizeof(g_XemfgSrClean) };
		if (SUCCEEDED(hr)) hr = device->CreateComputePipelineState(&p, IID_PPV_ARGS(&pso));
		D3D12_DESCRIPTOR_HEAP_DESC h{};
		h.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
		h.NumDescriptors = kTable * kPasses * kRing;
		h.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
		if (SUCCEEDED(hr)) hr = device->CreateDescriptorHeap(&h, IID_PPV_ARGS(&heap));
		for (UINT i = 0u; i < kPasses; ++i)
			if (const DXGI_FORMAT f = ViewFormat(made[i].Format); SUCCEEDED(hr) && CanBreak(f))
				hr = MakeResource(device, TextureDesc(static_cast<uint32_t>(made[i].Width), made[i].Height, f, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS), D3D12_HEAP_TYPE_DEFAULT,
					D3D12_HEAP_FLAG_NONE, kRead, clean[i]);
		if (SUCCEEDED(hr)) hr = MakeResource(device, BufferDesc(kCounts, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS), D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON, count);
		if (SUCCEEDED(hr)) hr = MakeResource(device, BufferDesc(kCounts * kRing, D3D12_RESOURCE_FLAG_NONE), D3D12_HEAP_TYPE_READBACK, D3D12_HEAP_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, back);
		if (SUCCEEDED(hr)) hr = back->Map(0, nullptr, reinterpret_cast<void**>(&counts));
		if (SUCCEEDED(hr))
			return true;
		char text[96];
		std::snprintf(text, sizeof(text), "what it needs couldn't be made (0x%08lx)", static_cast<unsigned long>(hr));
		why = text;
		return false;
	}

	Found Before(OptiUpscale& u) override
	{
		Found found;
		if (!count)
			return found;
		const UINT slot = turn % kRing;
		// What the graphics card counted that many calls ago. It is through with that
		if (turn >= kRing)
		{
			uint32_t now[2];
			std::memcpy(now, counts + slot * kCounts, sizeof(now));
			if (turn > kRing) // a new buffer isn't always all zero, so the first one only says where the count began
				found = { now[0] - seen[0], now[1] - seen[1] };
			std::memcpy(seen, now, sizeof(seen));
		}
		auto* const list = static_cast<ID3D12GraphicsCommandList*>(u.commandList);
		Borrowed theirs;
		OptiFgTexture* const all[kPasses] = { &u.color, &u.motion };
		ID3D12Resource* from[kPasses]{};
		D3D12_RESOURCE_BARRIER b[kPasses + 1u]{};
		UINT n = 0u;
		for (UINT i = 0u; i < kPasses; ++i)
			if (clean[i])
			{
				from[i] = theirs.Take(*all[i], kRead);
				b[n++] = Transition(clean[i].Get(), kRead, kWrite);
			}
		b[n++] = Transition(count.Get(), D3D12_RESOURCE_STATE_COMMON, kWrite);
		theirs.Begin(list);
		list->ResourceBarrier(n, b);
		ID3D12DescriptorHeap* heaps[] = { heap.Get() };
		list->SetDescriptorHeaps(1, heaps);
		list->SetComputeRootSignature(root.Get());
		list->SetPipelineState(pso.Get());
		for (UINT i = 0u; i < kPasses; ++i)
			if (clean[i])
				Pass(list, from[i], i, slot);
		for (UINT i = 0u; i < n; ++i)
			std::swap(b[i].Transition.StateBefore, b[i].Transition.StateAfter);
		b[n - 1u].Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
		list->ResourceBarrier(n, b);
		theirs.End(list);
		list->CopyBufferRegion(back.Get(), static_cast<UINT64>(slot) * kCounts, count.Get(), 0u, kCounts);
		b[0] = Transition(count.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
		list->ResourceBarrier(1, b);
		for (UINT i = 0u; i < kPasses; ++i)
			if (clean[i])
			{
				all[i]->resource = clean[i].Get();
				all[i]->state = static_cast<uint32_t>(kRead);
			}
		++turn;
		return found;
	}

private:
	static constexpr UINT kCounts = 8u; // bytes: Count of SrClean.hlsl

	void Pass(ID3D12GraphicsCommandList* list, ID3D12Resource* from, UINT pass, UINT slot) noexcept
	{
		const UINT step = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV), first = (slot * kPasses + pass) * kTable;
		D3D12_CPU_DESCRIPTOR_HANDLE cpu = heap->GetCPUDescriptorHandleForHeapStart();
		D3D12_GPU_DESCRIPTOR_HANDLE gpu = heap->GetGPUDescriptorHandleForHeapStart();
		cpu.ptr += static_cast<SIZE_T>(first) * step;
		gpu.ptr += static_cast<UINT64>(first) * step;
		D3D12_SHADER_RESOURCE_VIEW_DESC s{};
		s.Format = ViewFormat(made[pass].Format);
		s.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
		s.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
		s.Texture2D.MipLevels = 1;
		device->CreateShaderResourceView(from, &s, cpu);
		cpu.ptr += step;
		D3D12_UNORDERED_ACCESS_VIEW_DESC v{};
		v.Format = s.Format;
		v.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
		device->CreateUnorderedAccessView(clean[pass].Get(), nullptr, &v, cpu);
		cpu.ptr += step;
		v = {};
		v.Format = DXGI_FORMAT_R32_TYPELESS;
		v.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
		v.Buffer.NumElements = kCounts / 4u;
		v.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
		device->CreateUnorderedAccessView(count.Get(), nullptr, &v, cpu);
		// All of the texture and not only what was drawn: an upscaler gets the same as without this then, whatever it reads
		const uint32_t c[4] = { static_cast<uint32_t>(made[pass].Width), made[pass].Height, pass == 0u ? 1u : 0u, 0u };
		list->SetComputeRoot32BitConstants(0, 4u, c, 0);
		list->SetComputeRootDescriptorTable(1, gpu);
		list->Dispatch((c[0] + 7u) / 8u, (c[1] + 7u) / 8u, 1u);
	}

	ID3D12Device* device = nullptr;
	D3D12_RESOURCE_DESC made[kPasses]{};
	ComPtr<ID3D12RootSignature> root;
	ComPtr<ID3D12PipelineState> pso;
	ComPtr<ID3D12DescriptorHeap> heap;
	ComPtr<ID3D12Resource> clean[kPasses], count, back; // clean: none for a format that can't hold such a number
	unsigned char* counts = nullptr;
	uint32_t seen[2]{};
	UINT turn = 0u;
};
} // namespace

std::unique_ptr<SrCleaner> MakeCleaner(ID3D12Device* device, const OptiUpscale& first, std::string& why)
{
	auto c = std::make_unique<Cleaner>();
	return c->Open(device, first, why) ? std::move(c) : nullptr;
}

} // namespace xemfg_standalone
