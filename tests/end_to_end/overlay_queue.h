#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// A queue around the game's, as an overlay or ReShade has one: for who asks it is a queue like any other, but it isn't of the kind that the device makes

#include <d3d12.h>
#include <wrl/client.h>

class OverlayQueue final : public ID3D12CommandQueue
{
public:
	explicit OverlayQueue(ID3D12CommandQueue* of) : real(of) {}

	HRESULT STDMETHODCALLTYPE QueryInterface(REFIID iid, void** out) override
	{
		if (!out) return E_POINTER;
		if (iid != __uuidof(IUnknown) && iid != __uuidof(ID3D12Object) && iid != __uuidof(ID3D12DeviceChild) && iid != __uuidof(ID3D12Pageable) && iid != __uuidof(ID3D12CommandQueue))
			return *out = nullptr, E_NOINTERFACE;
		*out = static_cast<ID3D12CommandQueue*>(this);
		AddRef();
		return S_OK;
	}
	ULONG STDMETHODCALLTYPE AddRef() override { return static_cast<ULONG>(InterlockedIncrement(&references)); }
	ULONG STDMETHODCALLTYPE Release() override
	{
		const LONG left = InterlockedDecrement(&references);
		if (left == 0) delete this;
		return static_cast<ULONG>(left);
	}

	HRESULT STDMETHODCALLTYPE GetPrivateData(REFGUID id, UINT* size, void* data) override { return real->GetPrivateData(id, size, data); }
	HRESULT STDMETHODCALLTYPE SetPrivateData(REFGUID id, UINT size, const void* data) override { return real->SetPrivateData(id, size, data); }
	HRESULT STDMETHODCALLTYPE SetPrivateDataInterface(REFGUID id, const IUnknown* data) override { return real->SetPrivateDataInterface(id, data); }
	HRESULT STDMETHODCALLTYPE SetName(LPCWSTR name) override { return real->SetName(name); }
	HRESULT STDMETHODCALLTYPE GetDevice(REFIID iid, void** out) override { return real->GetDevice(iid, out); }

	void STDMETHODCALLTYPE UpdateTileMappings(ID3D12Resource* r, UINT n, const D3D12_TILED_RESOURCE_COORDINATE* at, const D3D12_TILE_REGION_SIZE* size, ID3D12Heap* heap, UINT ranges,
		const D3D12_TILE_RANGE_FLAGS* flags, const UINT* from, const UINT* count, D3D12_TILE_MAPPING_FLAGS f) override { real->UpdateTileMappings(r, n, at, size, heap, ranges, flags, from, count, f); }
	void STDMETHODCALLTYPE CopyTileMappings(ID3D12Resource* to, const D3D12_TILED_RESOURCE_COORDINATE* at, ID3D12Resource* from, const D3D12_TILED_RESOURCE_COORDINATE* where,
		const D3D12_TILE_REGION_SIZE* size, D3D12_TILE_MAPPING_FLAGS f) override { real->CopyTileMappings(to, at, from, where, size, f); }
	void STDMETHODCALLTYPE ExecuteCommandLists(UINT n, ID3D12CommandList* const* lists) override { real->ExecuteCommandLists(n, lists); }
	void STDMETHODCALLTYPE SetMarker(UINT kind, const void* data, UINT size) override { real->SetMarker(kind, data, size); }
	void STDMETHODCALLTYPE BeginEvent(UINT kind, const void* data, UINT size) override { real->BeginEvent(kind, data, size); }
	void STDMETHODCALLTYPE EndEvent() override { real->EndEvent(); }
	HRESULT STDMETHODCALLTYPE Signal(ID3D12Fence* fence, UINT64 v) override { return real->Signal(fence, v); }
	HRESULT STDMETHODCALLTYPE Wait(ID3D12Fence* fence, UINT64 v) override { return real->Wait(fence, v); }
	HRESULT STDMETHODCALLTYPE GetTimestampFrequency(UINT64* out) override { return real->GetTimestampFrequency(out); }
	HRESULT STDMETHODCALLTYPE GetClockCalibration(UINT64* gpu, UINT64* cpu) override { return real->GetClockCalibration(gpu, cpu); }
	D3D12_COMMAND_QUEUE_DESC STDMETHODCALLTYPE GetDesc() override { return real->GetDesc(); }

private:
	~OverlayQueue() = default;
	Microsoft::WRL::ComPtr<ID3D12CommandQueue> real;
	LONG references = 1;
};
