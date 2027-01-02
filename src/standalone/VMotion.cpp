// SPDX-License-Identifier: GPL-3.0-or-later

#include "VMotion.h"

#include "Dx12.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <utility>

#include "XemfgVMotionCoarse.h"
#include "XemfgVMotionCut.h"
#include "XemfgVMotionFine.h"
#include "XemfgVMotionLight.h"
#include "XemfgVMotionMend.h"
#include "XemfgVMotionPair.h"
#include "XemfgVMotionShrink.h"
#include "XemfgVMotionSpread.h"
#include "XemfgVMotionStep.h"
#include "XemfgVMotionWhole.h"
#include "XemfgVMotionWiden.h"

namespace xemfg_standalone
{
namespace
{
constexpr auto kRead = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
constexpr auto kWrite = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
constexpr DXGI_FORMAT kVectors = DXGI_FORMAT_R16G16B16A16_FLOAT;
constexpr uint32_t kHistory = 1u, kFill = 2u; // VMotion.hlsli
constexpr uint32_t Cells(uint32_t pixels) noexcept { return (pixels + 3u) / 4u; }
} // namespace

bool VMotion::Init(ID3D12Device* d, std::string& why)
{
	device = d;
	HRESULT hr = MakeRootSignature(d, 0u, 6u, 2u, root);
	const char* what = "its root signature";
	const D3D12_DESCRIPTOR_HEAP_DESC views{ D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, kRuns * kViews, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0u };
	if (SUCCEEDED(hr)) hr = d->CreateDescriptorHeap(&views, IID_PPV_ARGS(heap.ReleaseAndGetAddressOf()));
	viewSize = d->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
	if (SUCCEEDED(hr))
		hr = MakeResource(d, BufferDesc(kRuns * sizeof(Constants), D3D12_RESOURCE_FLAG_NONE), D3D12_HEAP_TYPE_UPLOAD, D3D12_HEAP_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, constants);
	if (SUCCEEDED(hr)) hr = constants->Map(0u, nullptr, reinterpret_cast<void**>(&mapped));
	if (SUCCEEDED(hr))
	{
		what = "its shaders";
		const auto code = [](const auto& bytes) noexcept { return D3D12_SHADER_BYTECODE{ bytes, sizeof(bytes) }; };
		const D3D12_SHADER_BYTECODE all[Kernels] = { code(g_XemfgVMotionLight), code(g_XemfgVMotionShrink), code(g_XemfgVMotionCut), code(g_XemfgVMotionCoarse), code(g_XemfgVMotionStep),
			code(g_XemfgVMotionFine), code(g_XemfgVMotionSpread), code(g_XemfgVMotionWhole), code(g_XemfgVMotionMend), code(g_XemfgVMotionWiden), code(g_XemfgVMotionPair) };
		for (uint32_t i = 0u; i < Kernels && SUCCEEDED(hr); ++i)
		{
			D3D12_COMPUTE_PIPELINE_STATE_DESC p{};
			p.pRootSignature = root.Get();
			p.CS = all[i];
			hr = d->CreateComputePipelineState(&p, IID_PPV_ARGS(pso[i].ReleaseAndGetAddressOf()));
		}
	}
	if (SUCCEEDED(hr))
		return true;
	char text[64];
	std::snprintf(text, sizeof(text), "%s: 0x%08x", what, static_cast<unsigned>(hr));
	why = error = text;
	root.Reset();
	return false;
}

// Everything for pictures of this size. The graphics card is done with what there was: it changes with the game's window, and the host waits then
bool VMotion::Prepare(uint32_t w, uint32_t h) noexcept
{
	if (w == width && h == height)
		return true;
	Reset();
	HRESULT hr = S_OK;
	const auto make = [&](Tex& t, uint32_t x, uint32_t y, DXGI_FORMAT f) noexcept {
		t = {};
		t.width = x;
		t.height = y;
		t.is = kRead;
		if (SUCCEEDED(hr))
			hr = MakeResource(device.Get(), TextureDesc(x, y, f, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS), D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_FLAG_NONE, kRead, t.texture);
	};
	for (auto& l : light)
		l.clear();
	vectors.clear();
	other.clear();
	for (uint32_t x = (w + 1u) / 2u, y = (h + 1u) / 2u;; x = (x + 1u) / 2u, y = (y + 1u) / 2u)
	{
		for (auto& l : light)
			make(l.emplace_back(), x, y, kLightFormat);
		for (auto* const v : { &vectors.emplace_back(), &other.emplace_back() })
			for (Tex& t : *v)
				make(t, Cells(x), Cells(y), kVectors);
		if ((std::max)(x, y) <= 100u)
			break;
	}
	for (Tex& t : before)
		make(t, vectors.front()[0].width, vectors.front()[0].height, kVectors);
	make(flow, (w + 1u) / 2u, (h + 1u) / 2u, kVectors);
	make(pairs, Cells(w), Cells(h), kVectors);
	make(cut, 1u, 1u, DXGI_FORMAT_R32_UINT);
	for (Tex& t : whole)
		make(t, 3u, 1u, DXGI_FORMAT_R32G32B32A32_FLOAT);
	width = SUCCEEDED(hr) ? w : 0u;
	height = SUCCEEDED(hr) ? h : 0u;
	if (SUCCEEDED(hr))
		return true;
	char text[64];
	std::snprintf(text, sizeof(text), "its textures: 0x%08x", static_cast<unsigned>(hr));
	error = text;
	return false;
}

void VMotion::Turn(ID3D12GraphicsCommandList* list, std::initializer_list<Tex*> textures, D3D12_RESOURCE_STATES to) noexcept
{
	std::array<D3D12_RESOURCE_BARRIER, 4> b;
	uint32_t n = 0u;
	for (Tex* const t : textures)
		if (t->is != to)
			b[n++] = Transition(t->texture.Get(), std::exchange(t->is, to), to);
	if (n != 0u)
		list->ResourceBarrier(n, b.data());
}

// in: t0 to t5. out: u0, or u1 where it isn't vectors. group: what one group of the shader writes, along both axes
void VMotion::Run(ID3D12GraphicsCommandList* list, Kernel kernel, const Constants& c, const std::array<ID3D12Resource*, 6>& in, Tex& out, uint32_t group) noexcept
{
	const uint32_t slot = run++ % kRuns;
	std::memcpy(mapped + slot * sizeof(Constants), &c, sizeof(c));
	D3D12_CPU_DESCRIPTOR_HANDLE cpu = heap->GetCPUDescriptorHandleForHeapStart();
	cpu.ptr += static_cast<SIZE_T>(slot) * kViews * viewSize;
	D3D12_SHADER_RESOURCE_VIEW_DESC s{};
	s.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
	s.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
	s.Texture2D.MipLevels = 1u;
	for (size_t i = 0u; i < in.size(); ++i)
	{
		s.Format = in[i] == nullptr ? (i == 5u && kernel != Mend ? DXGI_FORMAT_R32_UINT : kVectors) : kernel == Light ? pictureFormat : in[i]->GetDesc().Format;
		device->CreateShaderResourceView(in[i], &s, cpu);
		cpu.ptr += viewSize;
	}
	const bool vector = kernel != Light && kernel != Shrink && kernel != Cut;
	D3D12_UNORDERED_ACCESS_VIEW_DESC u{};
	u.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
	for (const bool first : { true, false })
	{
		u.Format = first ? (kernel == Whole ? DXGI_FORMAT_R32G32B32A32_FLOAT : kVectors) : kernel == Cut ? DXGI_FORMAT_R32_UINT : kLightFormat;
		device->CreateUnorderedAccessView(first == vector ? out.texture.Get() : nullptr, nullptr, &u, cpu);
		cpu.ptr += viewSize;
	}
	list->SetPipelineState(pso[kernel].Get());
	list->SetComputeRootConstantBufferView(0u, constants->GetGPUVirtualAddress() + slot * sizeof(Constants));
	D3D12_GPU_DESCRIPTOR_HANDLE gpu = heap->GetGPUDescriptorHandleForHeapStart();
	gpu.ptr += static_cast<UINT64>(slot) * kViews * viewSize;
	list->SetComputeRootDescriptorTable(1u, gpu);
	list->Dispatch((out.width + group - 1u) / group, (out.height + group - 1u) / group, 1u);
}

namespace
{
template <class C, class T>
C Between(const T& picture, const T& written, const T* from, size_t level)
{
	C c{};
	c.size[0] = picture.width;
	c.size[1] = picture.height;
	c.cells[0] = written.width;
	c.cells[1] = written.height;
	if (from)
	{
		c.parents[0] = from->width;
		c.parents[1] = from->height;
	}
	c.scale = static_cast<float>(2u << level);
	return c;
}
} // namespace

// Spread, both ways
void VMotion::HandOn(ID3D12GraphicsCommandList* list, size_t level) noexcept
{
	Both &from = vectors[level], &to = other[level];
	Turn(list, { &to[0], &to[1] }, kWrite);
	for (uint32_t way = 0u; way < 2u; ++way)
		Run(list, Spread, Between<Constants>(light[0][level], to[way], &from[way], level), { light[now ^ way][level].texture.Get(), nullptr, from[way].texture.Get() }, to[way]);
	Turn(list, { &to[0], &to[1] }, kRead);
	std::swap(from, to);
}

bool VMotion::Dispatch(ID3D12GraphicsCommandList* list, ID3D12Resource* picture, DXGI_FORMAT format, Encoding encoding) noexcept
{
	const D3D12_RESOURCE_DESC desc = picture->GetDesc();
	if (!root || !Prepare(static_cast<uint32_t>(desc.Width), desc.Height))
		return false;
	pictureFormat = format;
	ID3D12DescriptorHeap* const heaps[] = { heap.Get() };
	list->SetDescriptorHeaps(1u, heaps);
	list->SetComputeRootSignature(root.Get());

	now ^= 1u;
	std::vector<Tex>& newer = light[now];
	const size_t levels = newer.size();
	for (size_t i = 0u; i < levels; ++i)
	{
		Constants c = Between<Constants>(newer[i], newer[i], static_cast<const Tex*>(nullptr), i);
		c.encoding = static_cast<uint32_t>(encoding);
		Turn(list, { &newer[i] }, kWrite);
		if (i == 0u)
			Run(list, Light, c, { nullptr, nullptr, nullptr, picture }, newer[i]);
		else
			Run(list, Shrink, c, { newer[i - 1u].texture.Get() }, newer[i]);
		Turn(list, { &newer[i] }, kRead);
	}
	valid = false;
	if (!std::exchange(have, true) || keepOnly)
	{
		followed = false; // the last pair's vectors aren't of the picture before
		return true;
	}

	const auto of = [&](uint32_t way, size_t level) noexcept { return light[now ^ way][level].texture.Get(); }; // 0: the newer picture
	Turn(list, { &cut }, kWrite);
	Run(list, Cut, Between<Constants>(newer.back(), cut, static_cast<const Tex*>(nullptr), levels - 1u), { of(0u, levels - 1u), of(1u, levels - 1u) }, cut, 16u);
	Turn(list, { &cut }, kRead);

	for (size_t i = levels; i-- > 0u;)
	{
		const bool coarse = i + 1u == levels;
		Both& out = vectors[i];
		Turn(list, { &out[0], &out[1] }, kWrite);
		for (uint32_t way = 0u; way < 2u; ++way)
		{
			const Tex* const from = coarse ? nullptr : &vectors[i + 1u][way];
			Constants c = Between<Constants>(newer[i], out[way], from, i);
			c.flags = followed ? kHistory : 0u;
			Run(list, coarse ? Coarse : i != 0u ? Step : Fine, c, { of(way, i), of(way ^ 1u, i), from ? from->texture.Get() : nullptr, before[way].texture.Get() }, out[way], coarse ? 4u : 8u);
		}
		Turn(list, { &out[0], &out[1] }, kRead);
		HandOn(list, i);
		if (coarse)
			HandOn(list, i);
	}

	if (wantFlow)
	{
		const Both& found = vectors.front();
		Turn(list, { &whole[0], &whole[1] }, kWrite);
		for (uint32_t way = 0u; way < 2u; ++way)
			Run(list, Whole, Between<Constants>(newer.front(), whole[way], &found[way], 0u), { nullptr, nullptr, found[way].texture.Get() }, whole[way], 64u);
		Turn(list, { &whole[0], &whole[1] }, kRead);
	}
	// What the next pair starts from is the last of the two, which has the holes filled if anyone wants that
	for (const bool flows : { false, true })
	{
		if (flows ? !wantFlow : !wantPairs)
			continue;
		const Both& found = vectors.front();
		Both& mended = flows ? before : other.front();
		Turn(list, { &mended[0], &mended[1] }, kWrite);
		for (uint32_t way = 0u; way < 2u; ++way)
		{
			Constants c = Between<Constants>(newer.front(), mended[way], &found[way], 0u);
			c.flags = flows ? kFill : 0u;
			Run(list, Mend, c, { of(way, 0u), nullptr, found[way].texture.Get(), nullptr, found[way ^ 1u].texture.Get(), flows ? whole[way].texture.Get() : nullptr }, mended[way]);
		}
		Turn(list, { &mended[0], &mended[1] }, kRead);
		Tex& out = flows ? flow : pairs;
		Turn(list, { &out }, kWrite);
		Run(list, flows ? Widen : Pair, Between<Constants>(newer.front(), out, &mended[0], 0u),
			{ of(0u, 0u), of(1u, 0u), mended[0].texture.Get(), nullptr, mended[1].texture.Get(), cut.texture.Get() }, out);
		Turn(list, { &out }, kRead);
		if (!flows)
			std::swap(before, other.front());
	}
	followed = valid = true;
	return true;
}

} // namespace xemfg_standalone
