// SPDX-License-Identifier: GPL-3.0-or-later

#include "Warp.h"

#include "TargetMemory.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "XemfgShowVs.h"
#include "XemfgWarpGrid.h"
#include "XemfgWarpHold.h"
#include "XemfgWarpPs.h"

using Microsoft::WRL::ComPtr;

namespace xemfg_standalone
{
namespace
{
constexpr auto kCommon = D3D12_RESOURCE_STATE_COMMON;
constexpr auto kRead = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
constexpr auto kSample = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
constexpr auto kWrite = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;

int64_t Now() noexcept
{
	LARGE_INTEGER t{};
	QueryPerformanceCounter(&t);
	return t.QuadPart;
}

int64_t TicksPerSecond() noexcept
{
	static const int64_t f = [] { LARGE_INTEGER v{}; QueryPerformanceFrequency(&v); return v.QuadPart; }();
	return f;
}

// The mouse turns the view while the game has it for itself: not with a cursor on the screen, nor from another window. Null then
const char* Pause(HWND window) noexcept
{
	CURSORINFO c{ sizeof(c) };
	if (GetCursorInfo(&c) && (c.flags & CURSOR_SHOWING) != 0u && c.hCursor != nullptr)
		return "pauses, there is a cursor";
	const HWND front = GetForegroundWindow();
	return front != nullptr && GetAncestor(front, GA_ROOT) == GetAncestor(window, GA_ROOT) ? nullptr : "pauses, another window has the mouse";
}
} // namespace

Warp::Warp() noexcept : look(TicksPerSecond()), late([this] { Again(); }) {}

D3D12_CPU_DESCRIPTOR_HANDLE Warp::Cpu(uint32_t view) const noexcept
{
	D3D12_CPU_DESCRIPTOR_HANDLE h = heap->GetCPUDescriptorHandleForHeapStart();
	h.ptr += static_cast<SIZE_T>(view) * viewSize;
	return h;
}

D3D12_GPU_DESCRIPTOR_HANDLE Warp::Gpu(uint32_t view) const noexcept
{
	D3D12_GPU_DESCRIPTOR_HANDLE h = heap->GetGPUDescriptorHandleForHeapStart();
	h.ptr += static_cast<UINT64>(view) * viewSize;
	return h;
}

bool Warp::Pipelines(ID3D12Device* d) noexcept
{
	device = d;
	const auto compute = [&](const void* code, size_t bytes, ID3D12RootSignature* root, ComPtr<ID3D12PipelineState>& out) {
		D3D12_COMPUTE_PIPELINE_STATE_DESC p{};
		p.pRootSignature = root;
		p.CS = { code, bytes };
		return device->CreateComputePipelineState(&p, IID_PPV_ARGS(&out));
	};
	HRESULT hr = MakeRootSignature(d, 4u, 1u, 1u, gridRoot);
	if (SUCCEEDED(hr)) hr = MakeRootSignature(d, 52u, 3u, 2u, holdRoot);
	if (SUCCEEDED(hr)) hr = MakeRootSignature(d, 24u, 4u, 0u, drawRoot);
	if (SUCCEEDED(hr)) hr = compute(g_XemfgWarpGrid, sizeof(g_XemfgWarpGrid), gridRoot.Get(), gridPso);
	if (SUCCEEDED(hr)) hr = compute(g_XemfgWarpHold, sizeof(g_XemfgWarpHold), holdRoot.Get(), holdPso);
	D3D12_DESCRIPTOR_HEAP_DESC h{ D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, kViews, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0 };
	if (SUCCEEDED(hr)) hr = device->CreateDescriptorHeap(&h, IID_PPV_ARGS(&heap));
	h = { D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1u, D3D12_DESCRIPTOR_HEAP_FLAG_NONE, 0 };
	if (SUCCEEDED(hr)) hr = device->CreateDescriptorHeap(&h, IID_PPV_ARGS(&targetHeap));
	constexpr uint64_t bytes = kPlaces * 2u * sizeof(float);
	if (SUCCEEDED(hr)) hr = MakeResource(d, BufferDesc(bytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS), D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_FLAG_NONE, kCommon, grid);
	for (Kept& k : kept)
		if (SUCCEEDED(hr)) hr = MakeResource(d, BufferDesc(bytes, D3D12_RESOURCE_FLAG_NONE), D3D12_HEAP_TYPE_READBACK, D3D12_HEAP_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, k.places);
	viewSize = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
	failed = hr;
	return SUCCEEDED(hr);
}

void Warp::Listen(const wchar_t* ini, bool ownProcess) noexcept
{
	if (mouseAsked)
		return;
	mouseAsked = true;
	listens.store(mouse.Start(ini, ownProcess), std::memory_order_release);
}

bool Warp::Prepare(ID3D12Device* d, const wchar_t* ini, bool ownProcess, uint32_t w, uint32_t h, uint32_t mw, uint32_t mh, DXGI_FORMAT f) noexcept
{
	if (ready.load(std::memory_order_relaxed))
		return true;
	if (FAILED(failed))
		return false;
	if (!device && !Pipelines(d))
		return false;
	Listen(ini, ownProcess);
	{
		const std::lock_guard lock(turning);
		follow.is = false;
	}
	if (format != f)
		latePso.Reset(); // for the format, as drawPso below
	HRESULT hr = S_OK;
	const auto texture = [&](uint32_t tw, uint32_t th, DXGI_FORMAT tf, D3D12_RESOURCE_FLAGS flags, D3D12_RESOURCE_STATES at, ComPtr<ID3D12Resource>& out) {
		if (SUCCEEDED(hr))
			hr = MakeResource(d, TextureDesc(tw, th, tf, flags), D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_FLAG_NONE, at, out);
	};
	for (Kept& k : kept)
	{
		texture(mw, mh, DXGI_FORMAT_R16G16_FLOAT, D3D12_RESOURCE_FLAG_NONE, kCommon, k.motion);
		k.depth.Reset();
		k.nearer = {};
		k.there = false;
	}
	for (auto& t : held)
		texture(mw, mh, DXGI_FORMAT_R8G8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, kRead, t);
	texture(mw, mh, DXGI_FORMAT_R8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, kSample, wide);
	for (auto& t : copies)
		texture(w, h, f, D3D12_RESOURCE_FLAG_NONE, kCommon, t);
	target.Reset();
	if (SUCCEEDED(hr))
		hr = MakeTarget(d, TextureDesc(w, h, f, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET), kCommon, heapTarget, target);
	if (SUCCEEDED(hr) && (format != f || !drawPso))
		hr = MakeDrawPipeline(d, drawRoot.Get(), { g_XemfgShowVs, sizeof(g_XemfgShowVs) }, { g_XemfgWarpPs, sizeof(g_XemfgWarpPs) }, f, drawPso);
	failed = hr;
	if (FAILED(hr))
		return false;
	device->CreateRenderTargetView(target.Get(), nullptr, targetHeap->GetCPUDescriptorHandleForHeapStart());
	width = w;
	height = h;
	motionWidth = mw;
	motionHeight = mh;
	format = f;
	fresh = true;
	learn = false;
	figure = {};
	copied = 0u;
	look.Break();
	ready.store(true, std::memory_order_release);
	return true;
}

void Warp::Copy(ID3D12GraphicsCommandList* list, ID3D12Resource* picture, uint64_t number) noexcept
{
	twice = copied != 0u && number == copied + 1u;
	copied = number;
	ID3D12Resource* const to = copies[number % kCopies].Get();
	D3D12_RESOURCE_BARRIER b[2] = { Transition(picture, kRead, D3D12_RESOURCE_STATE_COPY_SOURCE), Transition(to, kCommon, D3D12_RESOURCE_STATE_COPY_DEST) };
	list->ResourceBarrier(2, b);
	list->CopyResource(to, picture);
	for (auto& x : b)
		std::swap(x.Transition.StateBefore, x.Transition.StateAfter);
	list->ResourceBarrier(2, b);
}

void Warp::Keep(ID3D12GraphicsCommandList* list, uint32_t g, ID3D12Resource* motion, float verticalFov, ID3D12Resource* depth, const xemfg_warp::Nearer& nearer) noexcept
{
	Kept& k = kept[g];
	k.there = true;
	k.picture = copied;
	k.older = twice;
	k.fov = verticalFov;
	constexpr auto both = D3D12_RESOURCE_STATE_COPY_SOURCE | kRead;
	D3D12_RESOURCE_BARRIER b[3] = { Transition(motion, D3D12_RESOURCE_STATE_COPY_DEST, both), Transition(k.motion.Get(), kCommon, D3D12_RESOURCE_STATE_COPY_DEST),
		Transition(grid.Get(), kCommon, kWrite) };
	list->ResourceBarrier(3, b);
	list->CopyResource(k.motion.Get(), motion);
	k.nearer = depth ? nearer : xemfg_warp::Nearer{};
	if (k.nearer.scale != 0.0f && !k.depth &&
		FAILED(MakeResource(device.Get(), TextureDesc(motionWidth, motionHeight, DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_NONE), D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_FLAG_NONE, kCommon, k.depth)))
		k.nearer = {};
	if (k.nearer.scale != 0.0f)
	{
		D3D12_RESOURCE_BARRIER d[2] = { Transition(depth, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE), Transition(k.depth.Get(), kCommon, D3D12_RESOURCE_STATE_COPY_DEST) };
		list->ResourceBarrier(2, d);
		list->CopyResource(k.depth.Get(), depth);
		for (auto& x : d)
			std::swap(x.Transition.StateBefore, x.Transition.StateAfter);
		list->ResourceBarrier(2, d);
	}

	device->CreateShaderResourceView(motion, nullptr, Cpu(g * 2u));
	D3D12_UNORDERED_ACCESS_VIEW_DESC u{};
	u.Format = DXGI_FORMAT_R32G32_FLOAT;
	u.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
	u.Buffer.NumElements = kPlaces;
	device->CreateUnorderedAccessView(grid.Get(), nullptr, &u, Cpu(g * 2u + 1u));
	const uint32_t c[4] = { motionWidth, motionHeight, kGridX, kGridY };
	ID3D12DescriptorHeap* heaps[] = { heap.Get() };
	list->SetDescriptorHeaps(1, heaps);
	list->SetComputeRootSignature(gridRoot.Get());
	list->SetPipelineState(gridPso.Get());
	list->SetComputeRoot32BitConstants(0, 4, c, 0);
	list->SetComputeRootDescriptorTable(1, Gpu(g * 2u));
	list->Dispatch((kGridX + 7u) / 8u, (kGridY + 7u) / 8u, 1);

	b[0] = Transition(motion, both, D3D12_RESOURCE_STATE_COPY_DEST);
	b[1] = Transition(k.motion.Get(), D3D12_RESOURCE_STATE_COPY_DEST, kCommon);
	b[2] = Transition(grid.Get(), kWrite, D3D12_RESOURCE_STATE_COPY_SOURCE);
	list->ResourceBarrier(3, b);
	list->CopyBufferRegion(k.places.Get(), 0, grid.Get(), 0, kPlaces * 2u * sizeof(float));
	b[0] = Transition(grid.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, kCommon);
	list->ResourceBarrier(1, b);
}

void Warp::Next(uint32_t g, int64_t before, int64_t at) noexcept
{
	if (!ready.load(std::memory_order_acquire))
		return;
	const std::lock_guard lock(turning);
	follow.is = false; // what comes now changes what it goes by
	late.Rest();
	group = g;
	learn = false;
	seen = {};
	Kept& k = kept[g];
	if (!k.there || before == 0 || before >= at)
	{
		look.Break();
		k.there = false;
		return;
	}
	mouse.Read(look.mouse, look.stick);
	std::array<xemfg_warp::MotionSample, kPlaces> samples{};
	const float* data = nullptr;
	const D3D12_RANGE all{ 0, kPlaces * 2u * sizeof(float) }, nothing{};
	if (FAILED(k.places->Map(0, &all, reinterpret_cast<void**>(const_cast<float**>(&data)))))
		return;
	for (uint32_t i = 0; i < kPlaces; ++i)
	{
		// The texel that WarpGrid.hlsl took
		const uint32_t x = ((i % kGridX) * 2u + 1u) * motionWidth / (kGridX * 2u), y = ((i / kGridX) * 2u + 1u) * motionHeight / (kGridY * 2u);
		samples[i] = { (static_cast<float>(x) + 0.5f) / static_cast<float>(motionWidth) * static_cast<float>(width) - static_cast<float>(width) * 0.5f,
			(static_cast<float>(y) + 0.5f) / static_cast<float>(motionHeight) * static_cast<float>(height) - static_cast<float>(height) * 0.5f, data[i * 2u], data[i * 2u + 1u] };
	}
	k.places->Unmap(0, &nothing);
	seen = lens.Observe(samples, kPlaces, height, k.fov);
	focal = lens.Away(height);
	if (lens.Settled())
		look.Observe(before, at, lens.OfHand(seen));
	figure.Learn(samples, nullptr, seen, focal);
	learn = seen.known;
}

// What stands still on the screen, from the picture that is shown now
void Warp::Learn(ID3D12GraphicsCommandList* list, uint32_t slot) noexcept
{
	struct Constants
	{
		uint32_t size[2];
		float picture[2];
		float turn[4];
		float focal;
		uint32_t learn, fresh, nearby;
		std::array<uint32_t, 36u> cells;
		xemfg_warp::Nearer nearer;
		float sway[2];
	} c{ { motionWidth, motionHeight }, { static_cast<float>(width), static_cast<float>(height) }, {}, static_cast<float>(focal), learn ? 1u : 0u, fresh ? 1u : 0u, 0u, figure.Packed(), {},
		{ static_cast<float>(figure.Sway().x), static_cast<float>(figure.Sway().y) } };
	static_assert(sizeof(Constants) == 208u);
	xemfg_warp::Turning(seen, c.turn);
	ID3D12Resource* const before = held[turns % 2u].Get();
	ID3D12Resource* const now = held[++turns % 2u].Get();
	Kept& k = kept[group];
	const bool nearby = k.there && k.nearer.scale != 0.0f;
	if (nearby)
	{
		c.nearby = 1u;
		c.nearer = k.nearer;
	}
	const uint32_t at = kGroups * 2u + slot * kSlotViews;
	device->CreateShaderResourceView(k.motion.Get(), nullptr, Cpu(at));
	device->CreateShaderResourceView(before, nullptr, Cpu(at + 1u));
	D3D12_SHADER_RESOURCE_VIEW_DESC v{}; // without a depth it reads as 0
	v.Format = DXGI_FORMAT_R32_FLOAT;
	v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
	v.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
	v.Texture2D.MipLevels = 1;
	device->CreateShaderResourceView(nearby ? k.depth.Get() : nullptr, &v, Cpu(at + 2u));
	device->CreateUnorderedAccessView(now, nullptr, nullptr, Cpu(at + 3u));
	device->CreateUnorderedAccessView(wide.Get(), nullptr, nullptr, Cpu(at + 4u));
	D3D12_RESOURCE_BARRIER b[4] = { Transition(k.motion.Get(), kCommon, kRead), Transition(now, kRead, kWrite), Transition(wide.Get(), kSample, kWrite), {} };
	const UINT barriers = nearby ? 4u : 3u;
	if (nearby)
		b[3] = Transition(k.depth.Get(), kCommon, kRead);
	list->ResourceBarrier(barriers, b);
	list->SetComputeRootSignature(holdRoot.Get());
	list->SetPipelineState(holdPso.Get());
	list->SetComputeRoot32BitConstants(0, sizeof(c) / 4u, &c, 0);
	list->SetComputeRootDescriptorTable(1, Gpu(at));
	list->Dispatch((motionWidth + 7u) / 8u, (motionHeight + 7u) / 8u, 1);
	for (UINT i = 0u; i < barriers; ++i)
		std::swap(b[i].Transition.StateBefore, b[i].Transition.StateAfter);
	list->ResourceBarrier(barriers, b);
	learn = fresh = false;
}

// Whether the graphics card can take the turn by itself
bool Warp::Latches() noexcept
{
	if (latePso || cantLatch)
		return !cantLatch;
	HRESULT hr = late.Made() ? S_OK : late.Make(device.Get());
	if (SUCCEEDED(hr) && !lateRoot) hr = MakeRootSignature(device.Get(), 0u, 4u, 0u, lateRoot);
	if (SUCCEEDED(hr))
		hr = MakeDrawPipeline(device.Get(), lateRoot.Get(), { g_XemfgShowVs, sizeof(g_XemfgShowVs) }, { g_XemfgWarpPs, sizeof(g_XemfgWarpPs) }, format, latePso);
	cantLatch = FAILED(hr);
	return !cantLatch;
}

// What a frame lacks by now, as far as it is turned
xemfg_warp::Turn Warp::Lacks(double share, double strength, int most, int64_t now) const noexcept
{
	xemfg_warp::WarpLimits limits;
	limits.strength = strength;
	const xemfg_warp::Turn missing = look.Missing(share, now);
	limits.most = xemfg_warp::MostOf(missing, most, width, height, focal);
	return lens.OfView(xemfg_warp::Limited(missing, limits), seen, share);
}

// A lock that another one has isn't waited for: the next time is soon
void Warp::Again() noexcept
{
	const std::unique_lock lock(turning, std::try_to_lock);
	if (!lock.owns_lock() || !follow.is)
		return;
	mouse.Read(look.mouse, look.stick);
	const int64_t now = Now();
	const xemfg_warp::Turn turn = Lacks(follow.share, follow.strength, follow.most, now);
	if (!turn.known)
		return;
	xemfg_warp::Turning(turn, follow.constants.turn);
	late.Put(&follow.constants, sizeof(follow.constants), turn, now);
}

void Warp::Follow(ID3D12Fence* fence, uint64_t value) noexcept
{
	if (follow.is) // only this thread changes that
		late.Follow(fence, value);
}

ID3D12Resource* Warp::Draw(ID3D12GraphicsCommandList* list, uint32_t slot, ID3D12Resource* frame, double share, HWND window, bool wanted, int strength, int most, bool latches) noexcept
{
	const std::lock_guard lock(turning);
	follow.is = false;
	late.Rest();
	last = {};
	if (!ready.load(std::memory_order_acquire))
	{
		std::snprintf(state, sizeof(state), "%s", wanted ? "Starting" : "");
		return frame;
	}
	const int64_t now = Now();
	const double ms = drawnAt != 0 ? static_cast<double>(now - drawnAt) * 1000.0 / static_cast<double>(TicksPerSecond()) : 0.0;
	drawnAt = now;
	const char* const pause = Pause(window);
	const bool looks = pause == nullptr, known = look.Ready();
	does = !known ? "doesn't know how the view follows the mouse any more" : pause ? pause : "turns the frames";
	const double part = fade.Next(wanted && looks && known, ms);

	ID3D12DescriptorHeap* heaps[] = { heap.Get() };
	list->SetDescriptorHeaps(1, heaps);
	if (learn || fresh)
		Learn(list, slot);
	if (part > 0.0)
	{
		mouse.Read(look.mouse, look.stick);
		last = Lacks(share, part * strength / 100.0, most, now);
	}
	std::snprintf(state, sizeof(state), "%s", !mouse.Listening() ? (mouse.Error() ? "The mouse can't be followed: XeMFG-Host.exe has to be beside the standalone" : "Starting") :
		!known ? "Move the mouse or the right stick in the game: it is being found out how the view follows it" : !looks ? "Paused while there is a cursor" : "");
	if (state[0] == 0)
		std::snprintf(state, sizeof(state), "The view shows the %s of %.0f ms ago, frames are turned by the rest", look.ByStick() ? "stick" : "mouse", look.AgeSeconds() * 1000.0);
	if (!last.known || std::hypot(last.right, last.down) * focal < 0.02)
		return frame;

	// The two pictures that the frame is between: what is past its edges is often in one of them
	const Kept& k = kept[group];
	const xemfg_warp::PictureConstants c = xemfg_warp::ConstantsOf(width, height, focal, last, seen, share, k.there ? 1 : 0, k.there && k.older ? 1 : 0);
	ID3D12Resource* const pictures[2] = { copies[k.picture % kCopies].Get(), copies[(k.picture + kCopies - 1u) % kCopies].Get() };
	const uint32_t at = kGroups * 2u + slot * kSlotViews + 5u;
	device->CreateShaderResourceView(frame, nullptr, Cpu(at));
	device->CreateShaderResourceView(wide.Get(), nullptr, Cpu(at + 1u));
	device->CreateShaderResourceView(pictures[0], nullptr, Cpu(at + 2u));
	device->CreateShaderResourceView(pictures[1], nullptr, Cpu(at + 3u));
	D3D12_RESOURCE_BARRIER b[4] = { Transition(frame, kCommon, kSample), Transition(target.Get(), kCommon, D3D12_RESOURCE_STATE_RENDER_TARGET),
		Transition(pictures[0], kCommon, kSample), Transition(pictures[1], kCommon, kSample) };
	list->ResourceBarrier(4, b);
	if (heapTarget)
		list->DiscardResource(target.Get(), nullptr); // all of it is drawn anew
	latches = latches && Latches();
	const D3D12_GPU_VIRTUAL_ADDRESS taken = latches ? late.Take(list, slot, &c, sizeof(c), last, now) : 0u;
	const D3D12_CPU_DESCRIPTOR_HANDLE rtv = targetHeap->GetCPUDescriptorHandleForHeapStart();
	const D3D12_VIEWPORT viewport{ 0.0f, 0.0f, c.size[0], c.size[1], 0.0f, 1.0f };
	const D3D12_RECT rect{ 0, 0, static_cast<LONG>(width), static_cast<LONG>(height) };
	list->SetGraphicsRootSignature(latches ? lateRoot.Get() : drawRoot.Get());
	list->SetPipelineState(latches ? latePso.Get() : drawPso.Get());
	if (latches)
	{
		list->SetGraphicsRootConstantBufferView(0, taken);
		follow = { true, share, part * strength / 100.0, most, c };
	}
	else
		list->SetGraphicsRoot32BitConstants(0, sizeof(c) / 4u, &c, 0);
	list->SetGraphicsRootDescriptorTable(1, Gpu(at));
	list->OMSetRenderTargets(1, &rtv, FALSE, nullptr);
	list->RSSetViewports(1, &viewport);
	list->RSSetScissorRects(1, &rect);
	list->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
	list->DrawInstanced(3, 1, 0, 0);
	for (auto& x : b)
		std::swap(x.Transition.StateBefore, x.Transition.StateAfter);
	list->ResourceBarrier(4, b);
	return target.Get();
}

const char* Warp::News() noexcept
{
	if (!ready.load(std::memory_order_acquire))
		return nullptr;
	if (mouse.Error() != 0u && !toldError)
	{
		toldError = true;
		std::snprintf(news, sizeof(news), "Frame Warp is off, the mouse can't be followed (%u). XeMFG-Host.exe has to be beside the standalone", mouse.Error());
		return news;
	}
	if (look.Ready() && !told)
	{
		told = true;
		std::snprintf(news, sizeof(news), "Frame Warp: a picture has the %s of %.0f ms before in it, a %s turns the view by %.6f%s", look.ByStick() ? "stick" : "mouse", look.AgeSeconds() * 1000.0,
			look.ByStick() ? "second" : "count", look.PerCount(), mouse.InSums() ? ". Windows hands the mouse over in sums, about 125 times a second" : "");
		return news;
	}
	if (told && does != toldDoes && changes < 20u)
	{
		++changes;
		toldDoes = does;
		std::snprintf(news, sizeof(news), "Frame Warp %s", does);
		return news;
	}
	return nullptr;
}

void Warp::Stop(bool passed) noexcept
{
	{
		const std::lock_guard lock(turning);
		follow.is = false;
	}
	late.Leave(passed);
	listens.store(false, std::memory_order_release);
	mouse.Stop();
	mouseAsked = false;
}

} // namespace xemfg_standalone
