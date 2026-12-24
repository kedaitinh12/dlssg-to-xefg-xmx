// SPDX-License-Identifier: GPL-3.0-or-later

#include "Edges.h"

#include "Dx12.h"

#include <algorithm>
#include <cstring>

#include "XemfgEdge.h"

namespace xemfg_standalone
{
namespace
{
constexpr auto kRead = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;

struct Constants
{
	int32_t size[2], motionSize[2], from[2], extent[2];
	float share, inset;
};
static_assert(sizeof(Constants) == 40u);
} // namespace

bool Edges::Prepare(ID3D12Device* d, uint32_t w, uint32_t h, uint32_t mw, uint32_t mh, DXGI_FORMAT f) noexcept
{
	if (FAILED(failed))
		return false;
	motionWidth = mw;
	motionHeight = mh;
	if (before && width == w && height == h && format == f)
		return true;
	HRESULT hr = S_OK;
	if (!pso)
	{
		device = d;
		hr = MakeRootSignature(d, sizeof(Constants) / 4u, 3u, 1u, root);
		D3D12_COMPUTE_PIPELINE_STATE_DESC p{};
		p.pRootSignature = root.Get();
		p.CS = { g_XemfgEdge, sizeof(g_XemfgEdge) };
		if (SUCCEEDED(hr)) hr = d->CreateComputePipelineState(&p, IID_PPV_ARGS(&pso));
		const D3D12_DESCRIPTOR_HEAP_DESC v{ D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, kSlots * 4u, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0 };
		if (SUCCEEDED(hr)) hr = d->CreateDescriptorHeap(&v, IID_PPV_ARGS(&heap));
		viewSize = d->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
	}
	if (SUCCEEDED(hr)) hr = MakeResource(d, TextureDesc(w, h, f, D3D12_RESOURCE_FLAG_NONE), D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_FLAG_NONE, kRead, before);
	width = w;
	height = h;
	format = f;
	has = false;
	failed = hr;
	return SUCCEEDED(hr);
}

void Edges::Mend(ID3D12GraphicsCommandList* list, uint32_t slot, ID3D12Resource* picture, ID3D12Resource* motion, ID3D12Resource* frame, float share, bool estimated) noexcept
{
	if (!has || !(share > 0.0f && share < 1.0f))
		return;
	const uint32_t first = slot % kSlots * 4u;
	D3D12_CPU_DESCRIPTOR_HANDLE cpu = heap->GetCPUDescriptorHandleForHeapStart();
	cpu.ptr += static_cast<SIZE_T>(first) * viewSize;
	D3D12_SHADER_RESOURCE_VIEW_DESC s{};
	s.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
	s.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
	s.Texture2D.MipLevels = 1u;
	for (ID3D12Resource* r : { picture, before.Get(), motion })
	{
		s.Format = r == motion ? DXGI_FORMAT_R16G16_FLOAT : format;
		device->CreateShaderResourceView(r, &s, cpu);
		cpu.ptr += viewSize;
	}
	device->CreateUnorderedAccessView(frame, nullptr, nullptr, cpu);

	D3D12_RESOURCE_BARRIER b[2]{};
	b[0] = Transition(motion, D3D12_RESOURCE_STATE_COPY_DEST, kRead);
	b[1].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
	b[1].UAV.pResource = frame;
	list->ResourceBarrier(2, b);
	ID3D12DescriptorHeap* const heaps[] = { heap.Get() };
	list->SetDescriptorHeaps(1, heaps);
	list->SetComputeRootSignature(root.Get());
	list->SetPipelineState(pso.Get());
	D3D12_GPU_DESCRIPTOR_HANDLE gpu = heap->GetGPUDescriptorHandleForHeapStart();
	gpu.ptr += static_cast<UINT64>(first) * viewSize;
	list->SetComputeRootDescriptorTable(1, gpu);

	// 64 pixels at 1080p: half of what a view that turns by a fifteenth of its width in a picture brings in
	const auto w = static_cast<int32_t>(width), h = static_cast<int32_t>(height), strip = std::clamp(h * 64 / 1080, 24, (std::max)((std::min)(w, h) / 2, 24));
	const int32_t strips[4][4] = { { 0, 0, w, strip }, { 0, h - strip, w, strip }, { 0, strip, strip, h - 2 * strip }, { w - strip, strip, strip, h - 2 * strip } };
	for (const auto& at : strips)
	{
		if (at[0] < 0 || at[1] < 0 || at[2] <= 0 || at[3] <= 0)
			continue;
		const Constants c{ { w, h }, { static_cast<int32_t>(motionWidth), static_cast<int32_t>(motionHeight) }, { at[0], at[1] }, { at[2], at[3] },
			share, estimated ? static_cast<float>((std::max)(h / 90, 8)) : 0.0f };
		list->SetComputeRoot32BitConstants(0, sizeof(c) / 4u, &c, 0u);
		list->Dispatch(static_cast<UINT>(at[2] + 7) / 8u, static_cast<UINT>(at[3] + 7) / 8u, 1u);
	}
	b[0] = Transition(motion, kRead, D3D12_RESOURCE_STATE_COPY_DEST);
	list->ResourceBarrier(2, b);
}

void Edges::Keep(ID3D12GraphicsCommandList* list, ID3D12Resource* picture) noexcept
{
	D3D12_RESOURCE_BARRIER b[2] = { Transition(picture, kRead, D3D12_RESOURCE_STATE_COPY_SOURCE), Transition(before.Get(), kRead, D3D12_RESOURCE_STATE_COPY_DEST) };
	list->ResourceBarrier(2, b);
	list->CopyResource(before.Get(), picture);
	for (auto& t : b)
		std::swap(t.Transition.StateBefore, t.Transition.StateAfter);
	list->ResourceBarrier(2, b);
	has = true;
}

} // namespace xemfg_standalone
