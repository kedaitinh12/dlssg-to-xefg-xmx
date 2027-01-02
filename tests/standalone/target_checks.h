// SPDX-License-Identifier: GPL-3.0-or-later
//
// src/standalone/TargetMemory.h on Windows' software renderer: a texture that is drawn to in a heap of its own holds what is drawn, and the heap goes with
// it. What NVIDIA's driver takes for the one and the other only a real card can say. Included by standalone_test.cpp, after upscale_checks.h.

#include "../../src/standalone/TargetMemory.h"

namespace target_checks
{
using upscale_checks::Bench;
using namespace xemfg_standalone;

inline void Run()
{
	constexpr uint64_t MB = 1048576u;
	Check("Targets: three times the memory is worth a heap", LessMemory(32u * MB, 96u * MB, 32u * MB));
	Check("Targets: a little more or nothing seen isn't", !LessMemory(32u * MB, 34u * MB, 32u * MB) && !LessMemory(0u, 96u * MB, 32u * MB) && !LessMemory(32u * MB, 0u, 32u * MB) && !LessMemory(1u, 2u, 0u));

	Bench bench;
	if (!bench.Open())
	{
		Check("Targets: the bench opens", false);
		return;
	}
	constexpr UINT kW = 200u, kH = 100u, kPitch = 1024u;
	const D3D12_RESOURCE_DESC d = TextureDesc(kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
	ComPtr<ID3D12Resource> target;
	const HRESULT hr = MakeTargetInHeap(bench.device.Get(), d, D3D12_RESOURCE_STATE_COMMON, target);
	ComPtr<ID3D12DescriptorHeap> views;
	D3D12_DESCRIPTOR_HEAP_DESC h{ D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1u };
	const auto back = bench.Make(D3D12_HEAP_TYPE_READBACK, 0u, 0u, DXGI_FORMAT_UNKNOWN, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, UINT64{ kPitch } * kH);
	if (FAILED(hr) || !target || !back || FAILED(bench.device->CreateDescriptorHeap(&h, IID_PPV_ARGS(&views))))
	{
		Check("Targets: one in a heap of its own is made", false, std::to_string(static_cast<unsigned long>(hr)));
		return;
	}
	const auto rtv = views->GetCPUDescriptorHandleForHeapStart();
	bench.device->CreateRenderTargetView(target.Get(), nullptr, rtv);
	D3D12_RESOURCE_BARRIER b = Transition(target.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_RENDER_TARGET);
	bench.list->ResourceBarrier(1, &b);
	bench.list->DiscardResource(target.Get(), nullptr);
	const float color[4] = { 1.0f, 0.0f, 1.0f, 0.0f };
	bench.list->ClearRenderTargetView(rtv, color, 0u, nullptr);
	b = Transition(target.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE);
	bench.list->ResourceBarrier(1, &b);
	D3D12_TEXTURE_COPY_LOCATION to{}, from{};
	to.pResource = back.Get();
	to.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
	to.PlacedFootprint.Footprint = { DXGI_FORMAT_R8G8B8A8_UNORM, kW, kH, 1u, kPitch };
	from.pResource = target.Get();
	bench.list->CopyTextureRegion(&to, 0u, 0u, 0u, &from, nullptr);
	const bool ran = bench.Run();
	size_t wrong = 0u;
	BYTE* bytes = nullptr;
	if (ran && SUCCEEDED(back->Map(0u, nullptr, reinterpret_cast<void**>(&bytes))))
	{
		for (UINT y = 0u; y < kH; ++y)
			for (UINT x = 0u; x < kW; ++x)
				wrong += *reinterpret_cast<const uint32_t*>(bytes + size_t{ y } * kPitch + x * 4u) != 0x00FF00FFu;
		back->Unmap(0u, nullptr);
	}
	else
		wrong = size_t{ kW } * kH;
	Check("Targets: one in a heap of its own holds what is drawn to it", wrong == 0u, std::to_string(wrong) + " wrong pixels");

	// The heap has no other owner than the texture
	ComPtr<ID3D12Heap> heap;
	UINT size = sizeof(void*);
	const bool there = SUCCEEDED(target->GetPrivateData(kTargetsHeap, &size, heap.GetAddressOf())) && heap;
	target.Reset();
	ULONG left = 99u;
	if (there)
		left = heap.Detach()->Release();
	Check("Targets: and the heap goes with it", there && left == 0u, std::to_string(left) + " owners left");

	// What a driver takes isn't WARP's to say, but it is looked at and nothing of it stays
	ComPtr<IDXGIFactory4> factory;
	ComPtr<IDXGIAdapter3> adapter;
	if (SUCCEEDED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory))) && SUCCEEDED(factory->EnumAdapterByLuid(bench.device->GetAdapterLuid(), IID_PPV_ARGS(&adapter))))
	{
		const TargetMemory t = SeeTargets(bench.device.Get(), adapter.Get(), 1920u, 1080u, DXGI_FORMAT_R10G10B10A2_UNORM);
		Check("Targets: what one should take is known", t.asked >= 1920u * 1080u * 4u && t.asked < 1920u * 1080u * 8u,
			std::to_string(t.asked >> 10u) + " KB, seen " + std::to_string(t.plain >> 10u) + ", " + std::to_string(t.target >> 10u) + ", " + std::to_string(t.heap >> 10u) + ", shared " +
				std::to_string(t.shared >> 10u) + ", " + std::to_string(t.sharedTarget >> 10u));
	}
	else
		Check("Targets: the bench has an adapter", false);
	upscale_checks::Messages(bench);
}
} // namespace target_checks
