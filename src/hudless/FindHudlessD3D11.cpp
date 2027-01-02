// SPDX-License-Identifier: GPL-3.0-or-later
// FindHudless.h for a game on Direct3D 11 that OptiScaler shows with Direct3D 12. The game draws into the back buffer of its own swap chain, and OptiScaler
// copies that over when it is shown, with a fence between the two: what was copied here before that is done by then too.
//
// Direct3D 11's immediate context is a command list that runs as it's written, so there is one order of things. Its methods are hooked where they are, in
// d3d11.dll, as the runtime puts others into a context's table while the game runs (after Slot of third_party/scene_feed/scene_feed/live_d3d11.cpp,
// MFG-Unlocker, MIT). What follows a picture there: nr_asi_hudcap.cpp of DLSSNR-AMD 0.1.2 (MIT, Copyright (c) 2026 mochizuki0323)
#include "FindHudless.h"

#include "FindHudlessPolicy.h"
#include "FindHudlessShared.h"
#include "../Log.h"
#include "../Util.h"

#include <MinHook.h>
#include <d3d11_1.h>
#include <dxgi1_4.h>
#include <wrl/client.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <iterator>
#include <memory>
#include <mutex>
#include <utility>

namespace
{
	using namespace find_hudless;
	using Microsoft::WRL::ComPtr;

	enum Method : size_t
	{
		DrawIndexed, Draw1, DrawIndexedInstanced, DrawInstanced, SetTargets, SetTargetsAndViews, DrawAuto, DrawIndexedIndirect, DrawIndirect, CopyRegion, CopyWhole,
		Update, ClearTarget, Resolve, ExecuteList, ClearState, Methods
	};
	constexpr size_t Slots[Methods]{ 12, 13, 20, 21, 33, 34, 38, 39, 40, 46, 47, 48, 50, 57, 58, 110 }; // ID3D11DeviceContext's
	constexpr size_t kBodies = 4u;
	void* gWas[Methods][kBodies]{};
	void* gBodies[Methods][kBodies]{};
	thread_local bool tOwn = false; // what this dll does itself

	struct Shared
	{
		ComPtr<ID3D11Texture2D> texture;
		ComPtr<ID3D12Resource> opened;
		uint32_t copy = 0u;
		uint64_t frame = 0u;
	};
	struct All
	{
		std::recursive_mutex lock;
		Pictures order;
		ID3D11DeviceContext* context = nullptr; // the game's, which has drawn into a back buffer of this size. Only compared
		ID3D11Texture2D* back = nullptr;        // the same
		ID3D11Resource* target = nullptr;       // what is bound, of this size. It lives as long as it is
		bool hasDepth = false;
		ComPtr<ID3D11Device> device;            // of the shared ones
		Shared shared[8];
		uint64_t frame = 3u;
		uint32_t copies = 0u, inFrame = 0u, width = 0u, height = 0u;
		DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
		bool failed = false;
	};
	All& Everything()
	{
		static All& all = *new All;
		return all;
	}
	std::atomic<bool> gActive{ false }, gLook{ false };
	std::atomic<ULONGLONG> gUntil{ 0u };
	bool Active() noexcept { return gActive.load(std::memory_order_relaxed) && !tOwn && GetTickCount64() < gUntil.load(std::memory_order_relaxed); }

	void PlaceShown(ID3D11DeviceContext* context) noexcept;

	// A texture that looks like the shown one. back: it is a swap chain's
	ComPtr<ID3D11Texture2D> PictureOf(const All& all, ID3D11Resource* resource, bool* back = nullptr) noexcept
	{
		ComPtr<ID3D11Texture2D> texture;
		D3D11_TEXTURE2D_DESC d{};
		if (!resource || FAILED(resource->QueryInterface(IID_PPV_ARGS(&texture))))
			return nullptr;
		texture->GetDesc(&d);
		if (d.Width != all.width || d.Height != all.height || d.MipLevels != 1u || d.ArraySize != 1u || d.SampleDesc.Count != 1u || PictureFormat(d.Format) != all.format)
			return nullptr;
		if (back)
		{
			ComPtr<IDXGIResource> surface;
			DXGI_USAGE usage = 0u;
			*back = SUCCEEDED(texture.As(&surface)) && SUCCEEDED(surface->GetUsage(&usage)) && (usage & DXGI_USAGE_BACK_BUFFER);
		}
		return texture;
	}
	Id IdOf(const void* picture) noexcept { return reinterpret_cast<Id>(picture); }

	bool Counts(const All& all, ID3D11Texture2D* picture) noexcept
	{
		const uint32_t source = SourceNow();
		return picture == all.back || all.order.Chained(IdOf(picture)) || (source != kNoSource && !OverOnly(source) && all.order.Side(IdOf(picture), source - kSide));
	}
	bool Wants(const All& all, ID3D11Texture2D* picture, bool finished) noexcept
	{
		const uint32_t source = SourceNow();
		if (source == kNoSource)
			return false;
		return OverOnly(source) ? !finished && (picture == all.back || all.order.Chained(IdOf(picture))) : all.order.Side(IdOf(picture), source - kSide);
	}

	// Into one that Direct3D 12 can read. Its number, 0: it can't be done
	uint32_t Keep(All& all, ID3D11DeviceContext* context, ID3D11Resource* picture) noexcept
	{
		if (all.failed || all.inFrame >= 4u)
			return 0u;
		ComPtr<ID3D11Device> device;
		context->GetDevice(&device);
		if (device.Get() != all.device.Get())
		{
			for (Shared& s : all.shared)
				s = {};
			all.device = device;
		}
		Shared* best = nullptr;
		for (Shared& s : all.shared)
			if (!s.texture || s.frame + 3u <= all.frame)
				if (!best || (best->texture && s.texture && s.frame < best->frame) || (!s.texture && best->texture && best->frame + 3u > all.frame))
					best = &s;
		if (!best)
			return 0u;
		if (!best->texture)
		{
			D3D11_TEXTURE2D_DESC d{};
			d.Width = all.width;
			d.Height = all.height;
			d.MipLevels = d.ArraySize = 1u;
			d.Format = all.format;
			d.SampleDesc.Count = 1u;
			d.Usage = D3D11_USAGE_DEFAULT;
			d.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET;
			d.MiscFlags = D3D11_RESOURCE_MISC_SHARED | D3D11_RESOURCE_MISC_SHARED_NTHANDLE;
			if (FAILED(device->CreateTexture2D(&d, nullptr, &best->texture)))
			{
				all.failed = true;
				Log::Warn("The picture without HUD can't be looked for: no texture that Direct3D 11 and 12 share");
				return 0u;
			}
		}
		tOwn = true;
		context->CopySubresourceRegion(best->texture.Get(), 0u, 0u, 0u, 0u, picture, 0u, nullptr);
		tOwn = false;
		++all.inFrame;
		best->frame = all.frame;
		return best->copy = ++all.copies;
	}

	// What was bound last still is, whatever has changed without a hook seeing it. So it is there
	bool Bound(All& all, ID3D11DeviceContext* context) noexcept
	{
		ComPtr<ID3D11RenderTargetView> view;
		ComPtr<ID3D11Resource> resource;
		context->OMGetRenderTargets(1u, &view, nullptr);
		if (view)
			view->GetResource(&resource);
		if (all.target && resource.Get() == all.target)
			return true;
		all.target = nullptr;
		return false;
	}

	void Put(All& all, What what, const void* picture, uint32_t copy = 0u, const void* from = nullptr) noexcept { all.order.Put({ what, copy, IdOf(picture), IdOf(from) }); }

	// What is bound isn't drawn into any more
	void Done(All& all, ID3D11DeviceContext* context) noexcept
	{
		if (!all.target || !Bound(all, context))
			return;
		auto* const picture = static_cast<ID3D11Texture2D*>(all.target);
		if (picture != all.back)
			Put(all, What::Finished, picture, Wants(all, picture, true) && !all.order.Over(IdOf(picture), false) ? Keep(all, context, picture) : 0u);
		all.target = nullptr;
	}

	void OnTargets(ID3D11DeviceContext* context, UINT count, ID3D11RenderTargetView* const* views, ID3D11DepthStencilView* depth) noexcept
	{
		if (!Active() || context->GetType() != D3D11_DEVICE_CONTEXT_IMMEDIATE)
			return;
		All& all = Everything();
		std::scoped_lock guard(all.lock);
		if (gLook.exchange(false, std::memory_order_relaxed))
			PlaceShown(context);
		if (all.context && all.context != context)
			return;
		ComPtr<ID3D11Texture2D> picture;
		bool back = false;
		if (count && views && views[0])
		{
			ComPtr<ID3D11Resource> resource;
			views[0]->GetResource(&resource);
			picture = PictureOf(all, resource.Get(), &back);
		}
		if (back)
		{
			all.context = context;
			all.back = picture.Get();
		}
		all.hasDepth = depth != nullptr;
		if (picture.Get() == all.target)
			return;
		Done(all, context);
		all.target = picture.Get();
	}

	void Touch(All& all, ID3D11DeviceContext* context, ID3D11Texture2D* picture, Draw kind) noexcept
	{
		if (kind == Draw::Nothing || !Counts(all, picture))
			return;
		const bool over = kind == Draw::Interface || (kind == Draw::Wash && SourceNow() != kOverWash);
		if (over && Wants(all, picture, false) && !all.order.Over(IdOf(picture), SourceNow() == kOverWash))
			if (const uint32_t copy = Keep(all, context, picture))
				Put(all, What::Kept, picture, copy);
		Put(all, kind == Draw::Scene ? What::Scene : kind == Draw::Wash ? What::Wash : What::Interface, picture);
	}

	void OnDraw(ID3D11DeviceContext* context, Call call) noexcept
	{
		if (!Active())
			return;
		All& all = Everything();
		std::scoped_lock guard(all.lock);
		if (!all.target || context != all.context || !Bound(all, context))
			return;
		auto* const picture = static_cast<ID3D11Texture2D*>(all.target);
		if (!Counts(all, picture))
			return;
		Pipeline p{ true, false, false };
		call.hasDepth = all.hasDepth;
		if (call.hasDepth)
		{
			ComPtr<ID3D11DepthStencilState> state;
			UINT stencil = 0u;
			D3D11_DEPTH_STENCIL_DESC d{};
			context->OMGetDepthStencilState(&state, &stencil);
			if (state)
				state->GetDesc(&d);
			p.depth = !state || (d.DepthEnable && !(d.DepthFunc == D3D11_COMPARISON_ALWAYS && d.DepthWriteMask == D3D11_DEPTH_WRITE_MASK_ZERO));
		}
		ComPtr<ID3D11BlendState> blend;
		FLOAT factor[4];
		UINT mask = 0u;
		context->OMGetBlendState(&blend, factor, &mask);
		if (blend)
		{
			D3D11_BLEND_DESC d{};
			blend->GetDesc(&d);
			p.blends = d.RenderTarget[0].BlendEnable != FALSE;
		}
		const float w = static_cast<float>(all.width), h = static_cast<float>(all.height);
		D3D11_VIEWPORT view{};
		UINT views = 1u;
		context->RSGetViewports(&views, &view);
		call.whole = views && view.TopLeftX <= 0.01f && view.TopLeftY <= 0.01f && view.TopLeftX + view.Width >= w - 0.01f && view.TopLeftY + view.Height >= h - 0.01f;
		ComPtr<ID3D11RasterizerState> raster;
		context->RSGetState(&raster);
		D3D11_RASTERIZER_DESC r{};
		if (raster)
			raster->GetDesc(&r);
		if (r.ScissorEnable)
		{
			D3D11_RECT cut{};
			UINT cuts = 1u;
			context->RSGetScissorRects(&cuts, &cut);
			call.whole = call.whole && cuts && cut.left <= 0 && cut.top <= 0 && cut.right >= static_cast<LONG>(all.width) && cut.bottom >= static_cast<LONG>(all.height);
		}
		Touch(all, context, picture, KindOf(p, call));
	}

	// Something else than a draw gives it other contents
	void OnWritten(ID3D11DeviceContext* context, ID3D11Resource* to, ID3D11Resource* from, bool whole) noexcept
	{
		if (!Active() || context->GetType() != D3D11_DEVICE_CONTEXT_IMMEDIATE)
			return;
		All& all = Everything();
		std::scoped_lock guard(all.lock);
		if (all.context && context != all.context)
			return;
		const auto picture = PictureOf(all, to);
		if (!picture)
			return;
		if (!whole)
		{
			Touch(all, context, picture.Get(), Draw::Interface);
			return;
		}
		const auto source = PictureOf(all, from);
		if (source)
			Put(all, What::Copied, picture.Get(), 0u, source.Get());
		else
			Put(all, What::Scene, picture.Get());
	}

	// ---- The methods --------------------------------------------------------------------------------------------------------------------------

	template <size_t B> struct On
	{
		template <class F, class... Args> static void Was(Method m, F*, Args... args) { reinterpret_cast<F*>(gWas[m][B])(args...); }

		static void STDMETHODCALLTYPE DrawIndexed(ID3D11DeviceContext* c, UINT n, UINT first, INT base)
		{
			OnDraw(c, { n, 1u });
			Was(::DrawIndexed, &DrawIndexed, c, n, first, base);
		}
		static void STDMETHODCALLTYPE Draw(ID3D11DeviceContext* c, UINT n, UINT first)
		{
			OnDraw(c, { n, 1u });
			Was(Draw1, &Draw, c, n, first);
		}
		static void STDMETHODCALLTYPE DrawIndexedInstanced(ID3D11DeviceContext* c, UINT n, UINT instances, UINT first, INT base, UINT firstInstance)
		{
			OnDraw(c, { n, instances });
			Was(::DrawIndexedInstanced, &DrawIndexedInstanced, c, n, instances, first, base, firstInstance);
		}
		static void STDMETHODCALLTYPE DrawInstanced(ID3D11DeviceContext* c, UINT n, UINT instances, UINT first, UINT firstInstance)
		{
			OnDraw(c, { n, instances });
			Was(::DrawInstanced, &DrawInstanced, c, n, instances, first, firstInstance);
		}
		static void STDMETHODCALLTYPE DrawAuto(ID3D11DeviceContext* c)
		{
			OnDraw(c, { 0u, 0u, true });
			Was(::DrawAuto, &DrawAuto, c);
		}
		static void STDMETHODCALLTYPE DrawIndexedIndirect(ID3D11DeviceContext* c, ID3D11Buffer* arguments, UINT at)
		{
			OnDraw(c, { 0u, 0u, true });
			Was(::DrawIndexedIndirect, &DrawIndexedIndirect, c, arguments, at);
		}
		static void STDMETHODCALLTYPE DrawIndirect(ID3D11DeviceContext* c, ID3D11Buffer* arguments, UINT at)
		{
			OnDraw(c, { 0u, 0u, true });
			Was(::DrawIndirect, &DrawIndirect, c, arguments, at);
		}
		static void STDMETHODCALLTYPE SetTargets(ID3D11DeviceContext* c, UINT n, ID3D11RenderTargetView* const* views, ID3D11DepthStencilView* depth)
		{
			OnTargets(c, n, views, depth);
			Was(::SetTargets, &SetTargets, c, n, views, depth);
		}
		static void STDMETHODCALLTYPE SetTargetsAndViews(ID3D11DeviceContext* c, UINT n, ID3D11RenderTargetView* const* views, ID3D11DepthStencilView* depth, UINT first, UINT count,
			ID3D11UnorderedAccessView* const* written, const UINT* counts)
		{
			if (n != D3D11_KEEP_RENDER_TARGETS_AND_DEPTH_STENCIL)
				OnTargets(c, n, views, depth);
			Was(::SetTargetsAndViews, &SetTargetsAndViews, c, n, views, depth, first, count, written, counts);
		}
		static void STDMETHODCALLTYPE CopyRegion(ID3D11DeviceContext* c, ID3D11Resource* to, UINT toAt, UINT x, UINT y, UINT z, ID3D11Resource* from, UINT fromAt, const D3D11_BOX* part)
		{
			if (to && from && Active())
			{
				const All& all = Everything();
				OnWritten(c, to, from, !toAt && !x && !y && !z && !fromAt && (!part || (!part->left && !part->top && part->right >= all.width && part->bottom >= all.height)));
			}
			Was(::CopyRegion, &CopyRegion, c, to, toAt, x, y, z, from, fromAt, part);
		}
		static void STDMETHODCALLTYPE CopyWhole(ID3D11DeviceContext* c, ID3D11Resource* to, ID3D11Resource* from)
		{
			if (to && from)
				OnWritten(c, to, from, true);
			Was(::CopyWhole, &CopyWhole, c, to, from);
		}
		static void STDMETHODCALLTYPE Update(ID3D11DeviceContext* c, ID3D11Resource* to, UINT at, const D3D11_BOX* part, const void* data, UINT row, UINT slice)
		{
			if (to && !at && !part)
				OnWritten(c, to, nullptr, true);
			Was(::Update, &Update, c, to, at, part, data, row, slice);
		}
		static void STDMETHODCALLTYPE ClearTarget(ID3D11DeviceContext* c, ID3D11RenderTargetView* view, const FLOAT color[4])
		{
			if (view && Active())
			{
				ComPtr<ID3D11Resource> resource;
				view->GetResource(&resource);
				OnWritten(c, resource.Get(), nullptr, true);
			}
			Was(::ClearTarget, &ClearTarget, c, view, color);
		}
		static void STDMETHODCALLTYPE Resolve(ID3D11DeviceContext* c, ID3D11Resource* to, UINT toAt, ID3D11Resource* from, UINT fromAt, DXGI_FORMAT format)
		{
			if (to && !toAt)
				OnWritten(c, to, nullptr, true);
			Was(::Resolve, &Resolve, c, to, toAt, from, fromAt, format);
		}
		// Written on another context, and not seen. If that is the interface, the scene is what is there now
		static void STDMETHODCALLTYPE ExecuteList(ID3D11DeviceContext* c, ID3D11CommandList* list, BOOL restores)
		{
			if (Active())
			{
				All& all = Everything();
				std::scoped_lock guard(all.lock);
				if (c == all.context && all.target && all.target == all.back && Bound(all, c))
					Touch(all, c, all.back, find_hudless::Draw::Interface);
				if (c == all.context && !restores)
					Done(all, c);
			}
			Was(::ExecuteList, &ExecuteList, c, list, restores);
		}
		static void STDMETHODCALLTYPE ClearState(ID3D11DeviceContext* c)
		{
			if (Active())
			{
				All& all = Everything();
				std::scoped_lock guard(all.lock);
				if (c == all.context)
					Done(all, c);
			}
			Was(::ClearState, &ClearState, c);
		}

		static void* Of(Method m) noexcept
		{
			switch (m)
			{
			case ::DrawIndexed: return reinterpret_cast<void*>(&DrawIndexed);
			case Draw1: return reinterpret_cast<void*>(&Draw);
			case ::DrawIndexedInstanced: return reinterpret_cast<void*>(&DrawIndexedInstanced);
			case ::DrawInstanced: return reinterpret_cast<void*>(&DrawInstanced);
			case ::SetTargets: return reinterpret_cast<void*>(&SetTargets);
			case ::SetTargetsAndViews: return reinterpret_cast<void*>(&SetTargetsAndViews);
			case ::DrawAuto: return reinterpret_cast<void*>(&DrawAuto);
			case ::DrawIndexedIndirect: return reinterpret_cast<void*>(&DrawIndexedIndirect);
			case ::DrawIndirect: return reinterpret_cast<void*>(&DrawIndirect);
			case ::CopyRegion: return reinterpret_cast<void*>(&CopyRegion);
			case ::CopyWhole: return reinterpret_cast<void*>(&CopyWhole);
			case ::Update: return reinterpret_cast<void*>(&Update);
			case ::ClearTarget: return reinterpret_cast<void*>(&ClearTarget);
			case ::Resolve: return reinterpret_cast<void*>(&Resolve);
			case ::ExecuteList: return reinterpret_cast<void*>(&ExecuteList);
			case ::ClearState: return reinterpret_cast<void*>(&ClearState);
			default: return nullptr;
			}
		}
	};
	void* Detour(Method m, size_t body) noexcept { return body == 0u ? On<0>::Of(m) : body == 1u ? On<1>::Of(m) : body == 2u ? On<2>::Of(m) : On<3>::Of(m); }

	bool OfDirect3D11(void* method) noexcept
	{
		HMODULE module = nullptr;
		return method && GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, static_cast<LPCWSTR>(method), &module) &&
			module == GetModuleHandleW(L"d3d11.dll");
	}

	// Hooks the functions that are in the context's table now, but for those that have a hook. Under the lock
	void PlaceShown(ID3D11DeviceContext* context) noexcept
	{
		void** const table = *reinterpret_cast<void***>(context);
		bool any = false;
		for (size_t m = 0u; m < Methods; ++m)
		{
			void* const now = table[Slots[m]];
			size_t body = 0u;
			while (body < kBodies && gBodies[m][body] && gBodies[m][body] != now)
				++body;
			if (body == kBodies || gBodies[m][body] == now || !OfDirect3D11(now))
				continue;
			gBodies[m][body] = now;
			void* was = nullptr;
			if (MH_CreateHook(now, Detour(static_cast<Method>(m), body), &was) != MH_OK)
				continue;
			gWas[m][body] = was;
			any |= MH_QueueEnableHook(now) == MH_OK;
		}
		if (any)
			MH_ApplyQueued();
	}
} // namespace

namespace find_hudless::d3d11
{
	bool Watch() noexcept
	{
		static std::once_flag once;
		std::call_once(once, [] {
			const HMODULE module = GetModuleHandleW(L"d3d11.dll");
			const auto create = module ? reinterpret_cast<PFN_D3D11_CREATE_DEVICE>(reinterpret_cast<void*>(GetProcAddress(module, "D3D11CreateDevice"))) : nullptr;
			if (!create)
				return;
			// Windows' software renderer has the functions of d3d11.dll that a card's context has, and OptiScaler leaves such a device alone
			ComPtr<IDXGIFactory4> factory;
			ComPtr<IDXGIAdapter> software;
			ComPtr<ID3D11Device> device;
			ComPtr<ID3D11DeviceContext> context;
			if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory))) || FAILED(factory->EnumWarpAdapter(IID_PPV_ARGS(&software))) ||
				FAILED(create(software.Get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr, 0u, nullptr, 0u, D3D11_SDK_VERSION, &device, nullptr, &context)))
				return;
			if (const MH_STATUS begun = MH_Initialize(); begun != MH_OK && begun != MH_ERROR_ALREADY_INITIALIZED)
				return;
			PinThisModule();
			All& all = Everything();
			std::scoped_lock guard(all.lock);
			PlaceShown(context.Get());
			gActive.store(true, std::memory_order_relaxed);
			Log::Info("The picture without HUD is looked for in what the game draws with Direct3D 11 too");
		});
		return gActive.load(std::memory_order_relaxed);
	}

	Kept Find(ID3D12Device* device, uint32_t width, uint32_t height, DXGI_FORMAT format, uint32_t source) noexcept
	{
		if (!gActive.load(std::memory_order_relaxed))
			return {};
		All& all = Everything();
		std::scoped_lock guard(all.lock);
		gUntil.store(GetTickCount64() + find_hudless::kFollowsMs, std::memory_order_relaxed);
		gLook.store(true, std::memory_order_relaxed);
		if (all.width != width || all.height != height || all.format != format)
		{
			for (Shared& s : all.shared)
			{
				if (s.opened)
					DeferredDestroy::Add(std::make_shared<ComPtr<ID3D12Resource>>(std::move(s.opened)));
				s = {};
			}
			all.order.Clear();
			all.width = width;
			all.height = height;
			all.format = format;
			all.context = nullptr;
			all.back = nullptr;
			all.target = nullptr;
			return {};
		}
		if (!all.back)
			return {};
		const uint32_t copy = all.order.Copy(IdOf(all.back), source);
		all.order.Shown(IdOf(all.back));
		++all.frame;
		all.inFrame = 0u;
		for (Shared& s : all.shared)
			if (copy && s.copy == copy)
			{
				if (!s.opened)
				{
					ComPtr<IDXGIResource1> surface;
					HANDLE handle = nullptr;
					if (SUCCEEDED(s.texture.As(&surface)) && SUCCEEDED(surface->CreateSharedHandle(nullptr, DXGI_SHARED_RESOURCE_READ | DXGI_SHARED_RESOURCE_WRITE, nullptr, &handle)))
					{
						if (FAILED(device->OpenSharedHandle(handle, IID_PPV_ARGS(&s.opened))))
							s.opened.Reset();
						CloseHandle(handle);
					}
					if (!s.opened)
					{
						all.failed = true;
						Log::Warn("The picture without HUD can't be looked for: Direct3D 12 can't open what Direct3D 11 has copied");
						return {};
					}
				}
				s.frame = all.frame;
				return { s.opened.Get(), copy };
			}
		return {};
	}
} // namespace find_hudless::d3d11
