// SPDX-License-Identifier: GPL-3.0-or-later
#include "D3d10Interface.h"

#include "Hooks.h"
#include "../InterfacePolicy.h"

#include <wrl/client.h>

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <iterator>
#include <mutex>

using Microsoft::WRL::ComPtr;

namespace xemfg_standalone
{
namespace
{
using DrawFn = void(STDMETHODCALLTYPE*)(ID3D10Device*, UINT, UINT);
using DrawIndexedFn = void(STDMETHODCALLTYPE*)(ID3D10Device*, UINT, UINT, INT);
using DrawInstancedFn = void(STDMETHODCALLTYPE*)(ID3D10Device*, UINT, UINT, UINT, UINT);
using DrawIndexedInstancedFn = void(STDMETHODCALLTYPE*)(ID3D10Device*, UINT, UINT, UINT, INT, UINT);
using DrawAutoFn = void(STDMETHODCALLTYPE*)(ID3D10Device*);
DrawFn gDraw = nullptr;
DrawIndexedFn gDrawIndexed = nullptr;
DrawInstancedFn gDrawInstanced = nullptr;
DrawIndexedInstancedFn gDrawIndexedInstanced = nullptr;
DrawAutoFn gDrawAuto = nullptr;

// InterfacePolicy.h says before which draw the interface begins, and learns it from small copies of both pictures, which come back a few pictures later. Small ones
// are a level of the textures' mips here: Direct3D 10 has no copy that makes smaller, and a draw would be in the game's way
struct Before
{
	std::mutex mutex; // all but device
	std::atomic<ID3D10Device*> device{ nullptr };
	ID3D10Texture2D* back = nullptr;       // the game's picture and the last target that was looked at, only compared
	ID3D10RenderTargetView* seen = nullptr;
	bool onPicture = false;
	ComPtr<ID3D10Texture2D> kept, levels[2];
	ComPtr<ID3D10ShaderResourceView> views[2];
	struct Look
	{
		ComPtr<ID3D10Texture2D> read[2];
		ComPtr<ID3D10Query> query;
		bool asked = false;
	} looks[4];
	InterfaceRule rule;
	UINT level = 0u, across = 0u, down = 0u;
	uint32_t turn = 0u;
	enum class Said : uint32_t { Nothing, Found, Never } said = Said::Nothing;

	void Draw(ID3D10Device* d) noexcept
	{
		ComPtr<ID3D10RenderTargetView> target;
		ComPtr<ID3D10DepthStencilView> depth;
		d->OMGetRenderTargets(1u, &target, &depth);
		if (!target)
			return;
		if (target.Get() != seen)
		{
			seen = target.Get();
			ComPtr<ID3D10Resource> resource;
			ComPtr<ID3D10Texture2D> texture;
			target->GetResource(&resource);
			onPicture = resource && SUCCEEDED(resource.As(&texture)) && texture.Get() == back;
		}
		if (!onPicture)
			return;
		ComPtr<ID3D10BlendState> blend;
		ComPtr<ID3D10DepthStencilState> looksAt;
		FLOAT factor[4]{};
		UINT mask = 0u, reference = 0u;
		d->OMGetBlendState(&blend, factor, &mask);
		d->OMGetDepthStencilState(&looksAt, &reference);
		D3D10_BLEND_DESC b{};
		if (blend)
			blend->GetDesc(&b);
		D3D10_DEPTH_STENCIL_DESC z{};
		z.DepthEnable = TRUE;
		z.DepthFunc = D3D10_COMPARISON_LESS;
		if (looksAt)
			looksAt->GetDesc(&z);
		if (rule.Draw(b.BlendEnable[0] != FALSE && (!depth || !z.DepthEnable || z.DepthFunc == D3D10_COMPARISON_ALWAYS)))
			Take(d, kept.Get());
	}

	void Take(ID3D10Device* d, ID3D10Texture2D* into) const noexcept
	{
		D3D10_TEXTURE2D_DESC desc{};
		back->GetDesc(&desc);
		if (desc.SampleDesc.Count > 1u)
			d->ResolveSubresource(into, 0u, back, 0u, desc.Format);
		else
			d->CopySubresourceRegion(into, 0u, 0u, 0u, 0u, back, 0u, nullptr);
	}

	void Compare(Look& l) noexcept
	{
		D3D10_MAPPED_TEXTURE2D m[2]{};
		if (FAILED(l.read[0]->Map(0u, D3D10_MAP_READ, 0u, &m[0])))
			return;
		if (SUCCEEDED(l.read[1]->Map(0u, D3D10_MAP_READ, 0u, &m[1])))
		{
			InterfaceRule::Cells differ;
			for (UINT y = 0u; y < down; ++y)
				for (UINT x = 0u; x < across; ++x)
				{
					const auto* const a = static_cast<const uint8_t*>(m[0].pData) + static_cast<size_t>(y) * m[0].RowPitch + x * 4u;
					const auto* const b = static_cast<const uint8_t*>(m[1].pData) + static_cast<size_t>(y) * m[1].RowPitch + x * 4u;
					for (int c = 0; c < 3; ++c)
						if (std::abs(a[c] - b[c]) > 6)
							differ.set(static_cast<size_t>(y * InterfaceRule::kDown / down) * InterfaceRule::kAcross + x * InterfaceRule::kAcross / across);
				}
			rule.Compared(differ);
			l.read[1]->Unmap(0u);
		}
		l.read[0]->Unmap(0u);
	}
};
Before& gBefore = *new Before; // the hooks may be called as long as the process is there

void OnDraw(ID3D10Device* device) noexcept
{
	if (device != gBefore.device.load(std::memory_order_acquire) || Inside::Now())
		return;
	Inside inside;
	std::scoped_lock lock(gBefore.mutex);
	if (device == gBefore.device.load(std::memory_order_relaxed))
		gBefore.Draw(device);
}
void STDMETHODCALLTYPE HookDraw(ID3D10Device* d, UINT count, UINT first)
{
	OnDraw(d);
	gDraw(d, count, first);
}
void STDMETHODCALLTYPE HookDrawIndexed(ID3D10Device* d, UINT count, UINT first, INT base)
{
	OnDraw(d);
	gDrawIndexed(d, count, first, base);
}
void STDMETHODCALLTYPE HookDrawInstanced(ID3D10Device* d, UINT each, UINT count, UINT first, UINT firstInstance)
{
	OnDraw(d);
	gDrawInstanced(d, each, count, first, firstInstance);
}
void STDMETHODCALLTYPE HookDrawIndexedInstanced(ID3D10Device* d, UINT each, UINT count, UINT first, INT base, UINT firstInstance)
{
	OnDraw(d);
	gDrawIndexedInstanced(d, each, count, first, base, firstInstance);
}
void STDMETHODCALLTYPE HookDrawAuto(ID3D10Device* d)
{
	OnDraw(d);
	gDrawAuto(d);
}

// ID3D10Device: DrawIndexed 8, Draw 9, DrawIndexedInstanced 14, DrawInstanced 15, DrawAuto 28
bool Learn(ID3D10Device* device) noexcept
{
	static void* known = nullptr;
	if (known)
		return known == Method(device, 9u);
	known = Method(device, 9u);
	return HookMethod(device, 8u, &HookDrawIndexed, gDrawIndexed, "Direct3D 10's DrawIndexed") && HookMethod(device, 9u, &HookDraw, gDraw, "Direct3D 10's Draw") &&
		HookMethod(device, 14u, &HookDrawIndexedInstanced, gDrawIndexedInstanced, "Direct3D 10's DrawIndexedInstanced") &&
		HookMethod(device, 15u, &HookDrawInstanced, gDrawInstanced, "Direct3D 10's DrawInstanced") && HookMethod(device, 28u, &HookDrawAuto, gDrawAuto, "Direct3D 10's DrawAuto");
}
} // namespace

bool Interface10::Takes(DXGI_FORMAT format) noexcept
{
	return format == DXGI_FORMAT_R8G8B8A8_UNORM || format == DXGI_FORMAT_R8G8B8A8_UNORM_SRGB || format == DXGI_FORMAT_B8G8R8A8_UNORM || format == DXGI_FORMAT_B8G8R8A8_UNORM_SRGB;
}

bool Interface10::Open(ID3D10Device* device, IDXGISwapChain* chain) noexcept
{
	Drop();
	ComPtr<ID3D10Texture2D> back;
	D3D10_TEXTURE2D_DESC d{};
	HRESULT hr = chain->GetBuffer(0u, IID_PPV_ARGS(&back));
	if (FAILED(hr) || !Learn(device))
	{
		FrontLog("Direct3D 10: the interface isn't looked for");
		return false;
	}
	back->GetDesc(&d);
	Before& b = gBefore;
	std::scoped_lock lock(b.mutex);
	b.rule = {};
	b.said = Before::Said::Nothing;
	b.back = back.Get();
	b.seen = nullptr;
	d.SampleDesc = { 1u, 0u };
	d.Usage = D3D10_USAGE_DEFAULT;
	d.BindFlags = D3D10_BIND_RENDER_TARGET | D3D10_BIND_SHADER_RESOURCE;
	d.CPUAccessFlags = d.MiscFlags = 0u;
	d.MipLevels = d.ArraySize = 1u;
	hr = device->CreateTexture2D(&d, nullptr, &b.kept);
	for (b.level = 0u; (d.Width >> b.level) > 2u * InterfaceRule::kAcross; ++b.level)
		;
	b.across = d.Width >> b.level;
	b.down = (std::max)(d.Height >> b.level, 1u);
	d.MipLevels = b.level + 1u;
	d.MiscFlags = D3D10_RESOURCE_MISC_GENERATE_MIPS;
	for (int i = 0; i < 2 && SUCCEEDED(hr); ++i)
	{
		hr = device->CreateTexture2D(&d, nullptr, &b.levels[i]);
		if (SUCCEEDED(hr))
			hr = device->CreateShaderResourceView(b.levels[i].Get(), nullptr, &b.views[i]);
	}
	d.Width = b.across;
	d.Height = b.down;
	d.MipLevels = 1u;
	d.MiscFlags = d.BindFlags = 0u;
	d.Usage = D3D10_USAGE_STAGING;
	d.CPUAccessFlags = D3D10_CPU_ACCESS_READ;
	const D3D10_QUERY_DESC q{ D3D10_QUERY_EVENT, 0u };
	for (auto& l : b.looks)
	{
		for (int i = 0; i < 2 && SUCCEEDED(hr); ++i)
			hr = device->CreateTexture2D(&d, nullptr, &l.read[i]);
		if (SUCCEEDED(hr))
			hr = device->CreateQuery(&q, &l.query);
	}
	if (FAILED(hr))
	{
		FrontLog("Direct3D 10: textures for the picture from before the interface: 0x%08lx", static_cast<unsigned long>(hr));
		b.kept.Reset();
		return false;
	}
	b.device.store(device, std::memory_order_release);
	return true;
}

void Interface10::Drop() noexcept
{
	Before& b = gBefore;
	b.device.store(nullptr, std::memory_order_release);
	std::scoped_lock lock(b.mutex);
	b.back = nullptr;
	b.seen = nullptr;
	b.kept.Reset();
	for (int i = 0; i < 2; ++i)
	{
		b.views[i].Reset();
		b.levels[i].Reset();
	}
	for (auto& l : b.looks)
		l = {};
}

ID3D10Texture2D* Interface10::Shown(IDXGISwapChain* chain) noexcept
{
	Before& b = gBefore;
	ID3D10Device* const d = b.device.load(std::memory_order_acquire);
	ComPtr<ID3D10Texture2D> back;
	if (!d || FAILED(chain->GetBuffer(0u, IID_PPV_ARGS(&back))))
		return nullptr;
	std::scoped_lock lock(b.mutex);
	b.seen = nullptr; // another view can have its address by the next picture
	const bool had = b.rule.Shown(), same = back.Get() == b.back;
	b.back = back.Get();
	for (auto& l : b.looks)
		if (l.asked && l.query->GetData(nullptr, 0u, 0u) == S_OK)
		{
			l.asked = false;
			b.Compare(l);
		}
	if (auto& next = b.looks[b.turn % std::size(b.looks)]; had && same && !next.asked)
	{
		++b.turn;
		d->CopySubresourceRegion(b.levels[0].Get(), 0u, 0u, 0u, 0u, b.kept.Get(), 0u, nullptr);
		b.Take(d, b.levels[1].Get());
		for (int i = 0; i < 2; ++i)
		{
			if (b.level != 0u)
				d->GenerateMips(b.views[i].Get());
			d->CopySubresourceRegion(next.read[i].Get(), 0u, 0u, 0u, 0u, b.levels[i].Get(), b.level, nullptr);
		}
		next.query->End();
		next.asked = true;
	}
	const bool sure = b.rule.Sure();
	using Said = Before::Said;
	if (const Said now = b.rule.GaveUp() ? Said::Never : sure ? Said::Found : b.said; now != b.said)
	{
		b.said = now;
		if (now == Said::Found)
			FrontLog("Direct3D 10: the picture without the interface is found, before draw %u over the scene", b.rule.Skipped() + 1u);
		else
			FrontLog("Direct3D 10: the interface isn't told apart from the scene");
	}
	return had && same && sure ? b.kept.Get() : nullptr;
}

} // namespace xemfg_standalone
