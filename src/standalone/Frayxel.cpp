// SPDX-License-Identifier: GPL-3.0-or-later
//
// The passes, their order, sizes and constants are those of Frayxel's own host (native/dispatch_graph.h, MIT, Copyright (c) 2026 shiquc) for its
// standard quality, without the variants that make two frames in one pass.

#include "Frayxel.h"

#include "Dx12.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <utility>

#include "XemfgFrayxelAdopt.h"
#include "XemfgFrayxelBehind.h"
#include "XemfgFrayxelBetween.h"
#include "XemfgFrayxelBetweenHdr.h"
#include "XemfgFrayxelBoth.h"
#include "XemfgFrayxelBothHdr.h"
#include "XemfgFrayxelCells.h"
#include "XemfgFrayxelCoarse.h"
#include "XemfgFrayxelConsensus.h"
#include "XemfgFrayxelCut.h"
#include "XemfgFrayxelCutHdr.h"
#include "XemfgFrayxelFine.h"
#include "XemfgFrayxelGames.h"
#include "XemfgFrayxelHold.h"
#include "XemfgFrayxelLines.h"
#include "XemfgFrayxelLuma.h"
#include "XemfgFrayxelLumaHdr.h"
#include "XemfgFrayxelMiddle.h"
#include "XemfgFrayxelMiddleHdr.h"
#include "XemfgFrayxelProfiles.h"
#include "XemfgFrayxelRank.h"
#include "XemfgFrayxelRankCheck.h"
#include "XemfgFrayxelRankSearch.h"
#include "XemfgFrayxelSearch.h"
#include "XemfgFrayxelSettle.h"
#include "XemfgFrayxelShrink.h"
#include "XemfgFrayxelSmooth.h"
#include "XemfgFrayxelSparse.h"
#include "XemfgFrayxelStill.h"
#include "XemfgFrayxelWide.h"

namespace xemfg_standalone
{
namespace
{
constexpr auto kRead = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
constexpr auto kWrite = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
} // namespace

bool Frayxel::Prepare(ID3D12Device* d, uint32_t w, uint32_t h, DXGI_FORMAT format, bool pq, std::string& error)
{
	encoding = format == DXGI_FORMAT_R16G16B16A16_FLOAT ? 1.0f : pq ? 2.0f : 0.0f;
	HRESULT hr = S_OK;
	const char* what = "its root signature";
	if (!root)
	{
		device = d;
		D3D12_DESCRIPTOR_RANGE ranges[2]{};
		ranges[0] = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 5u, 0u, 0u, 0u };
		ranges[1] = { D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 5u, 0u, 0u, 5u };
		D3D12_ROOT_PARAMETER p[2]{};
		p[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
		p[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
		p[1].DescriptorTable = { 2u, ranges };
		D3D12_STATIC_SAMPLER_DESC sampler{};
		sampler.Filter = D3D12_FILTER_MIN_MAG_LINEAR_MIP_POINT;
		sampler.AddressU = sampler.AddressV = sampler.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
		sampler.MaxLOD = D3D12_FLOAT32_MAX;
		const D3D12_ROOT_SIGNATURE_DESC desc{ 2u, p, 1u, &sampler, D3D12_ROOT_SIGNATURE_FLAG_NONE };
		Microsoft::WRL::ComPtr<ID3DBlob> blob, message;
		hr = D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &message);
		if (SUCCEEDED(hr)) hr = d->CreateRootSignature(0u, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&root));
		const D3D12_DESCRIPTOR_HEAP_DESC v{ D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, kRuns * kViews, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0u };
		if (SUCCEEDED(hr)) hr = d->CreateDescriptorHeap(&v, IID_PPV_ARGS(&heap));
		viewSize = d->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
		if (SUCCEEDED(hr))
			hr = MakeResource(d, BufferDesc(kRuns * sizeof(Constants), D3D12_RESOURCE_FLAG_NONE), D3D12_HEAP_TYPE_UPLOAD, D3D12_HEAP_FLAG_NONE,
				D3D12_RESOURCE_STATE_GENERIC_READ, constants);
		if (SUCCEEDED(hr)) hr = constants->Map(0u, nullptr, reinterpret_cast<void**>(&mapped));
		if (FAILED(hr))
			root.Reset();
	}
	if (SUCCEEDED(hr) && (!pso[Fine] || hdr != (encoding != 0.0f)))
	{
		hdr = encoding != 0.0f;
		const auto code = [](const auto& bytes) noexcept { return D3D12_SHADER_BYTECODE{ bytes, sizeof(bytes) }; };
		const D3D12_SHADER_BYTECODE all[Kernels] = {
			hdr ? code(g_XemfgFrayxelLumaHdr) : code(g_XemfgFrayxelLuma), hdr ? code(g_XemfgFrayxelCutHdr) : code(g_XemfgFrayxelCut),
			hdr ? code(g_XemfgFrayxelMiddleHdr) : code(g_XemfgFrayxelMiddle), hdr ? code(g_XemfgFrayxelBetweenHdr) : code(g_XemfgFrayxelBetween),
			hdr ? code(g_XemfgFrayxelBothHdr) : code(g_XemfgFrayxelBoth),
			code(g_XemfgFrayxelShrink), code(g_XemfgFrayxelCoarse), code(g_XemfgFrayxelWide), code(g_XemfgFrayxelSearch), code(g_XemfgFrayxelSparse),
			code(g_XemfgFrayxelFine), code(g_XemfgFrayxelProfiles), code(g_XemfgFrayxelConsensus), code(g_XemfgFrayxelLines),
			code(g_XemfgFrayxelSettle), code(g_XemfgFrayxelStill), code(g_XemfgFrayxelCells), code(g_XemfgFrayxelBehind), code(g_XemfgFrayxelHold),
			code(g_XemfgFrayxelRankSearch), code(g_XemfgFrayxelRank), code(g_XemfgFrayxelRankCheck), code(g_XemfgFrayxelSmooth),
			code(g_XemfgFrayxelGames), code(g_XemfgFrayxelAdopt) };
		what = "its shaders";
		for (uint32_t i = 0u; i < Kernels && SUCCEEDED(hr); ++i)
		{
			D3D12_COMPUTE_PIPELINE_STATE_DESC p{};
			p.pRootSignature = root.Get();
			p.CS = all[i];
			hr = d->CreateComputePipelineState(&p, IID_PPV_ARGS(pso[i].ReleaseAndGetAddressOf()));
		}
	}
	if (SUCCEEDED(hr) && (width != w || height != h || levels.empty()))
	{
		Release();
		what = "its textures";
		const auto make = [&](uint32_t x, uint32_t y, DXGI_FORMAT f, Microsoft::WRL::ComPtr<ID3D12Resource>& out) noexcept {
			if (SUCCEEDED(hr))
				hr = MakeResource(d, TextureDesc(x, y, f, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS), D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_FLAG_NONE, kRead, out);
		};
		for (uint32_t x = w, y = h; SUCCEEDED(hr) && (levels.empty() || (levels.size() < 6u && (std::min)(levels.back().width, levels.back().height) >= 40u));
			x = (x + 1u) / 2u, y = (y + 1u) / 2u)
		{
			Level& level = levels.emplace_back(Level{ x, y, nullptr, nullptr });
			make(x, y, DXGI_FORMAT_R16G16_FLOAT, level.luma);
			make((x + 3u) / 4u, (y + 3u) / 4u, DXGI_FORMAT_R16G16B16A16_FLOAT, level.vectors);
		}
		make(1u, 1u, DXGI_FORMAT_R16G16_FLOAT, cut);
		// How well the lines of 8 by 6 places fit at each of 73 steps, along both axes. And what follows, for the picture and for each band of it
		make(73u, 96u, DXGI_FORMAT_R16G16B16A16_FLOAT, evidence);
		make(2u, 9u, DXGI_FORMAT_R16G16B16A16_FLOAT, matches);
		make((w + 3u) / 4u, (h + 3u) / 4u, DXGI_FORMAT_R16G16B16A16_FLOAT, corrected);
		const auto grid = [&](const Level& level, Microsoft::WRL::ComPtr<ID3D12Resource>& out) noexcept {
			make((level.width + 3u) / 4u, (level.height + 3u) / 4u, DXGI_FORMAT_R16G16B16A16_FLOAT, out);
		};
		if (use.rank && levels.size() >= 2u)
			grid(levels[1], smoothed);
		if (use.rank && levels.size() >= 4u)
		{
			grid(levels[3], second);
			grid(levels[2], ranked);
			grid(levels[2], checked);
		}
		if (use.still)
		{
			for (auto& s : still)
				make(w, h, DXGI_FORMAT_R8_UINT, s);
			make((w + 3u) / 4u + (w + 31u) / 32u, (h + 3u) / 4u, DXGI_FORMAT_R8_UINT, cells);
			make((w + 3u) / 4u, (h + 3u) / 4u, DXGI_FORMAT_R8_UINT, where);
			make((w + 3u) / 4u, (h + 3u) / 4u, DXGI_FORMAT_R16G16B16A16_FLOAT, scene);
		}
		followed = false;
		width = w;
		height = h;
	}
	if (SUCCEEDED(hr))
		return true;
	Release();
	char text[64];
	std::snprintf(text, sizeof(text), "%s: 0x%08x", what, static_cast<unsigned>(hr));
	error = text;
	return false;
}

void Frayxel::Release() noexcept
{
	levels.clear();
	for (auto* const r : { std::addressof(cut), std::addressof(evidence), std::addressof(matches), std::addressof(corrected), std::addressof(still[0]), std::addressof(still[1]), std::addressof(cells),
			 std::addressof(where), std::addressof(scene), std::addressof(second), std::addressof(ranked), std::addressof(checked), std::addressof(smoothed) })
		r->Reset();
	width = height = 0u;
}

// in: t0 to t4. at: which of u0 to u2 the pass writes to. second: u4
void Frayxel::Run(ID3D12GraphicsCommandList* list, Kernel kernel, const Constants& c, const std::array<ID3D12Resource*, 5>& in, uint32_t at, ID3D12Resource* out,
	uint32_t x, uint32_t y, ID3D12Resource* second) noexcept
{
	const uint32_t slot = run++ % kRuns;
	std::memcpy(mapped + slot * sizeof(Constants), &c, sizeof(c));
	D3D12_CPU_DESCRIPTOR_HANDLE cpu = heap->GetCPUDescriptorHandleForHeapStart();
	cpu.ptr += static_cast<SIZE_T>(slot) * kViews * viewSize;
	D3D12_SHADER_RESOURCE_VIEW_DESC s{};
	s.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
	s.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
	s.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
	s.Texture2D.MipLevels = 1u;
	for (ID3D12Resource* r : in)
	{
		device->CreateShaderResourceView(r, r ? nullptr : &s, cpu);
		cpu.ptr += viewSize;
	}
	D3D12_UNORDERED_ACCESS_VIEW_DESC u{};
	u.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
	u.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
	for (uint32_t i = 0u; i < 5u; ++i)
	{
		ID3D12Resource* const to = i == at ? out : i == 4u ? second : nullptr;
		device->CreateUnorderedAccessView(to, nullptr, to ? nullptr : &u, cpu);
		cpu.ptr += viewSize;
	}

	const uint32_t scratch = at == 2u ? 0u : second ? 2u : 1u; // a frame is the caller's
	D3D12_RESOURCE_BARRIER b[2] = { Transition(out, kRead, kWrite), Transition(second, kRead, kWrite) };
	if (scratch)
		list->ResourceBarrier(scratch, b);
	list->SetPipelineState(pso[kernel].Get());
	list->SetComputeRootConstantBufferView(0u, constants->GetGPUVirtualAddress() + slot * sizeof(Constants));
	D3D12_GPU_DESCRIPTOR_HANDLE gpu = heap->GetGPUDescriptorHandleForHeapStart();
	gpu.ptr += static_cast<UINT64>(slot) * kViews * viewSize;
	list->SetComputeRootDescriptorTable(1u, gpu);
	list->Dispatch(x, y, 1u);
	for (auto& t : b)
		std::swap(t.Transition.StateBefore, t.Transition.StateAfter);
	if (scratch)
		list->ResourceBarrier(scratch, b);
}

// A size's motion before the next larger one goes on from it (Extras::rank). native/flow_refinement.h
void Frayxel::Refine(ID3D12GraphicsCommandList* list, size_t at) noexcept
{
	Level& level = levels[at];
	const uint32_t w = (level.width + 3u) / 4u, h = (level.height + 3u) / 4u, across = (w + 7u) / 8u, down = (h + 7u) / 8u;
	const Constants c{ { w, h }, 0u, 0u, {} };
	if (at == 1u && smoothed)
	{
		Run(list, Smooth, c, { nullptr, nullptr, level.vectors.Get(), level.luma.Get() }, 0u, smoothed.Get(), across, down);
		std::swap(level.vectors, smoothed);
	}
	if (at != 2u || !second)
		return;
	const Level& half = levels[3];
	const uint32_t x = (half.width + 3u) / 4u, y = (half.height + 3u) / 4u;
	Run(list, RankSearch, { { x, y }, 0u, 0u, {} }, { nullptr, nullptr, half.luma.Get(), half.vectors.Get() }, 0u, second.Get(), x, y);
	Run(list, Rank, c, { nullptr, nullptr, level.vectors.Get(), level.luma.Get(), second.Get() }, 0u, ranked.Get(), across, down);
	Run(list, RankCheck, c, { nullptr, nullptr, level.vectors.Get(), level.luma.Get(), ranked.Get() }, 0u, checked.Get(), across, down);
	std::swap(level.vectors, checked);
}

void Frayxel::Search(ID3D12GraphicsCommandList* list, ID3D12Resource* older, ID3D12Resource* newer, ID3D12Resource* games, ID3D12Resource* found) noexcept
{
	ID3D12DescriptorHeap* const heaps[] = { heap.Get() };
	list->SetDescriptorHeaps(1u, heaps);
	list->SetComputeRootSignature(root.Get());

	if (scene) // the last pair's vectors are kept until this one's interface is known
		std::swap(levels.front().vectors, scene);
	ID3D12Resource* larger = nullptr;
	for (const Level& level : levels)
	{
		Constants c{ { level.width, level.height }, 0u, 0u, {} };
		c.weights[123] = encoding;
		Run(list, larger ? Shrink : Luma, c, { larger ? nullptr : older, larger ? nullptr : newer, larger, nullptr }, 0u, level.luma.Get(),
			(level.width + 7u) / 8u, (level.height + 7u) / 8u);
		larger = level.luma.Get();
	}
	Constants whole{ { width, height }, 0u, 0u, {} };
	whole.weights[123] = encoding;
	Run(list, Cut, whole, { older, newer, larger, nullptr }, 0u, cut.Get(), 1u, 1u);

	ID3D12Resource* prior = nullptr;
	for (auto level = levels.rbegin(); level != levels.rend() && !found; ++level)
	{
		const bool large = (std::max)(level->width, level->height) > 400u;
		const Kernel kernel = !prior ? (levels.size() == 6u ? Wide : Coarse) : !large ? Full : level->width == width && level->height == height ? Fine : Sparse;
		const uint32_t tile = prior ? 32u : 16u;
		const Constants c{ { level->width, level->height }, prior ? 0u : 1u, 0u, {} };
		Run(list, kernel, c, { cut.Get(), nullptr, level->luma.Get(), prior }, 1u, level->vectors.Get(), (level->width + tile - 1u) / tile,
			(level->height + tile - 1u) / tile);
		Refine(list, static_cast<size_t>(&*level - levels.data()));
		prior = level->vectors.Get();
	}
	Level& full = levels.front();
	const uint32_t across = (width + 31u) / 32u, down = (height + 31u) / 32u; // of 8 x 8 vectors
	if (found)
		Run(list, Adopt, whole, { cut.Get(), nullptr, nullptr, found }, 1u, full.vectors.Get(), across, down);
	if (use.rails)
	{
		const Constants c{ { width, height }, 0u, 0u, {} };
		Run(list, Profiles, c, { nullptr, nullptr, full.luma.Get() }, 0u, evidence.Get(), 96u, 1u);
		Run(list, Consensus, c, { nullptr, nullptr, nullptr, evidence.Get() }, 0u, matches.Get(), 2u, 9u);
		Run(list, Lines, c, { nullptr, nullptr, full.luma.Get(), full.vectors.Get(), matches.Get() }, 0u, corrected.Get(), across, down);
		std::swap(full.vectors, corrected);
	}
	if (use.parts)
	{
		Run(list, Settle, whole, { nullptr, nullptr, full.luma.Get(), full.vectors.Get() }, 1u, corrected.Get(), across, down);
		std::swap(full.vectors, corrected);
	}
	if (games)
	{
		Run(list, Games, whole, { nullptr, nullptr, full.luma.Get(), full.vectors.Get(), games }, 1u, corrected.Get(), across, down);
		std::swap(full.vectors, corrected);
	}
	// What was found from elsewhere has the interface stand still already, and the search for it goes by what Frayxel's own vectors do around letters
	holds = still[0] && !found;
	if (!holds)
	{
		followed = false;
		return;
	}
	whole.first = !std::exchange(followed, true);
	Run(list, Still, whole, { older, newer, scene.Get(), full.vectors.Get(), still[0].Get() }, 1u, still[1].Get(), (width + 7u) / 8u, (height + 7u) / 8u);
	std::swap(still[0], still[1]);
	Run(list, Cells, whole, { nullptr, nullptr, nullptr, nullptr, still[0].Get() }, 1u, cells.Get(), across, down);
	Run(list, Behind, whole, { nullptr, nullptr, nullptr, full.vectors.Get(), cells.Get() }, 1u, scene.Get(), across, down, where.Get());
	std::swap(full.vectors, scene);
}

// The interface of a frame that was just made
void Frayxel::HoldStill(ID3D12GraphicsCommandList* list, ID3D12Resource* older, ID3D12Resource* newer, ID3D12Resource* frame, float share) noexcept
{
	if (!holds)
		return;
	D3D12_RESOURCE_BARRIER made{};
	made.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
	made.UAV.pResource = frame;
	list->ResourceBarrier(1u, &made);
	Constants c{ { width, height }, 0u, 0u, {} };
	c.weights[121] = share;
	c.weights[122] = 1.0f - share;
	c.weights[123] = encoding;
	Run(list, Hold, c, { older, newer, where.Get(), Vectors(), still[0].Get() }, 2u, frame, (width + 7u) / 8u, (height + 7u) / 8u);
}

void Frayxel::Frame(ID3D12GraphicsCommandList* list, ID3D12Resource* older, ID3D12Resource* newer, ID3D12Resource* frame, float share) noexcept
{
	ID3D12DescriptorHeap* const heaps[] = { heap.Get() }; // each frame has a list of its own
	list->SetDescriptorHeaps(1u, heaps);
	list->SetComputeRootSignature(root.Get());
	Constants c{ { width, height }, 0u, 1u, {} };
	c.weights[123] = encoding;
	c.weights[4] = use.sharp ? 1.0f : 0.0f;
	c.weights[5] = use.rank ? 1.0f : 0.0f;
	const bool middle = share == 0.5f;
	if (!middle)
	{
		c.weights[121] = share;
		c.weights[122] = 1.0f - share;
	}
	Run(list, middle ? Middle : Between, c, { older, newer, nullptr, Vectors() }, 2u, frame, (width + 7u) / 8u, (height + 7u) / 8u);
	HoldStill(list, older, newer, frame, share);
}

void Frayxel::Both(ID3D12GraphicsCommandList* list, ID3D12Resource* older, ID3D12Resource* newer, ID3D12Resource* frame, ID3D12Resource* mirrored, float share) noexcept
{
	ID3D12DescriptorHeap* const heaps[] = { heap.Get() };
	list->SetDescriptorHeaps(1u, heaps);
	list->SetComputeRootSignature(root.Get());
	Constants c{ { width, height }, 0u, 1u, {} };
	c.weights[123] = encoding;
	c.weights[4] = use.sharp ? 1.0f : 0.0f;
	c.weights[5] = use.rank ? 1.0f : 0.0f;
	c.weights[121] = c.weights[1] = share;
	c.weights[122] = c.weights[0] = 1.0f - share;
	Run(list, Two, c, { older, newer, nullptr, Vectors() }, 2u, frame, (width + 15u) / 16u, (height + 3u) / 4u, mirrored);
	HoldStill(list, older, newer, frame, share);
	HoldStill(list, older, newer, mirrored, 1.0f - share);
}

} // namespace xemfg_standalone
