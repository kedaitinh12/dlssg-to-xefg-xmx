#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// WARP, a list that is waited for, and what the debug layer says, for the tests here

#include <Windows.h>
#include <d3d12.h>
#include <d3d12sdklayers.h>
#include <dxgi1_4.h>
#include <wrl/client.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using Microsoft::WRL::ComPtr;

#ifdef AGILITY
extern "C" __declspec(dllexport) extern const UINT D3D12SDKVersion = AGILITY;
extern "C" __declspec(dllexport) extern const char* D3D12SDKPath = ".\\D3D12\\";
#endif
// Trial: with KEEP nothing is let go of
inline const bool gKeep = std::getenv("KEEP") != nullptr;
inline std::vector<ComPtr<ID3D12Resource>> gAll;
inline int gFailed = 0;
#define OK(x) do { const HRESULT hr_ = (x); if (FAILED(hr_)) { std::printf("%s: 0x%08lx\n", #x, static_cast<unsigned long>(hr_)); std::fflush(stdout); std::_Exit(2); } } while (0)
inline void Check(const char* what, bool passed, const std::string& detail)
{
	std::printf("%-64s %s  %s\n", what, passed ? "passed" : "FAILED", detail.c_str());
	gFailed += passed ? 0 : 1;
}

struct Gpu
{
	ComPtr<ID3D12Device> device;
	ComPtr<ID3D12CommandQueue> queue;
	ComPtr<ID3D12CommandAllocator> pool;
	ComPtr<ID3D12GraphicsCommandList> list;
	ComPtr<ID3D12Fence> fence;
	ComPtr<ID3D12InfoQueue> says;
	HANDLE event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
	UINT64 value = 0;
	unsigned runs = 0;
	size_t seen = 0;
	void Start(bool debug)
	{
		ComPtr<ID3D12Debug1> layer;
		if (debug && SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&layer))))
		{
			layer->EnableDebugLayer();
			layer->SetEnableGPUBasedValidation(TRUE);
		}
		ComPtr<IDXGIFactory4> f;
		ComPtr<IDXGIAdapter> a;
		OK(CreateDXGIFactory2(0, IID_PPV_ARGS(&f)));
		OK(f->EnumWarpAdapter(IID_PPV_ARGS(&a)));
		OK(D3D12CreateDevice(a.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device)));
		device.As(&says);
		D3D12_COMMAND_QUEUE_DESC q{};
		OK(device->CreateCommandQueue(&q, IID_PPV_ARGS(&queue)));
		OK(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&pool)));
		OK(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, pool.Get(), nullptr, IID_PPV_ARGS(&list)));
		OK(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)));
	}
	double Run() // milliseconds
	{
		OK(list->Close());
		ID3D12CommandList* l[] = { list.Get() };
		LARGE_INTEGER a, b, s;
		QueryPerformanceFrequency(&s);
		QueryPerformanceCounter(&a);
		queue->ExecuteCommandLists(1, l);
		OK(queue->Signal(fence.Get(), ++value));
		OK(fence->SetEventOnCompletion(value, event));
		WaitForSingleObject(event, INFINITE);
		QueryPerformanceCounter(&b);
		OK(device->GetDeviceRemovedReason());
		++runs;
		if (const size_t now = Errors(false); now != seen)
		{
			std::printf("TRIAL run %u: %zu errors, before it %zu\n", runs, now, seen);
			for (size_t i = seen; i < now && i < seen + 24u; ++i)
			{
				SIZE_T bytes = 0;
				says->GetMessage(i, nullptr, &bytes);
				std::vector<char> room(bytes);
				auto* const m = reinterpret_cast<D3D12_MESSAGE*>(room.data());
				if (SUCCEEDED(says->GetMessage(i, m, &bytes)))
					std::printf("TRIAL   %.420s\n", m->pDescription);
			}
			seen = now;
		}
		OK(pool->Reset());
		OK(list->Reset(pool.Get(), nullptr));
		return static_cast<double>(b.QuadPart - a.QuadPart) * 1000.0 / static_cast<double>(s.QuadPart);
	}
	ComPtr<ID3D12Resource> Make(D3D12_HEAP_TYPE heap, DXGI_FORMAT f, UINT w, UINT h, D3D12_RESOURCE_STATES s, D3D12_RESOURCE_FLAGS flags = D3D12_RESOURCE_FLAG_NONE)
	{
		D3D12_HEAP_PROPERTIES p{};
		p.Type = heap;
		D3D12_RESOURCE_DESC d{};
		const bool buffer = f == DXGI_FORMAT_UNKNOWN;
		d.Dimension = buffer ? D3D12_RESOURCE_DIMENSION_BUFFER : D3D12_RESOURCE_DIMENSION_TEXTURE2D;
		d.Width = w;
		d.Height = h;
		d.DepthOrArraySize = d.MipLevels = 1;
		d.Format = f;
		d.SampleDesc.Count = 1;
		d.Flags = flags;
		d.Layout = buffer ? D3D12_TEXTURE_LAYOUT_ROW_MAJOR : D3D12_TEXTURE_LAYOUT_UNKNOWN;
		ComPtr<ID3D12Resource> r;
		OK(device->CreateCommittedResource(&p, D3D12_HEAP_FLAG_NONE, &d, s, nullptr, IID_PPV_ARGS(&r)));
		if (gKeep)
			gAll.push_back(r);
		std::printf("TRIAL made %p, run %u\n", static_cast<void*>(r.Get()), runs);
		return r;
	}
	void Move(ID3D12Resource* r, D3D12_RESOURCE_STATES a, D3D12_RESOURCE_STATES b)
	{
		D3D12_RESOURCE_BARRIER t{};
		t.Transition = { r, 0, a, b };
		list->ResourceBarrier(1, &t);
	}
	size_t Errors(bool print)
	{
		if (!says)
			return 0;
		size_t errors = 0;
		for (UINT64 i = 0; i < says->GetNumStoredMessages(); ++i)
		{
			SIZE_T bytes = 0;
			says->GetMessage(i, nullptr, &bytes);
			std::vector<char> room(bytes);
			auto* const m = reinterpret_cast<D3D12_MESSAGE*>(room.data());
			if (FAILED(says->GetMessage(i, m, &bytes)) || m->Severity > D3D12_MESSAGE_SEVERITY_ERROR)
				continue;
			if (++errors <= 5 && print)
				std::printf("  %s\n", m->pDescription);
		}
		return errors;
	}
};
