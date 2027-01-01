#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Direct3D 12 on Windows' software renderer for end_to_end.cpp

#include "gpu.h"

#include <d3d12.h>
#include <d3d12sdklayers.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <algorithm>
#include <cstring>
#include <map>
#include <set>
#include <utility>

// ReShade's add-ons can have settings of their own in a game's shaders. RenoDX has them in 13 constants, which it puts behind the end of every root
// signature that the game makes, this mod's and XeFG's as well. Nobody else may notice
struct LongerRoots
{
	using Create = HRESULT(STDMETHODCALLTYPE*)(ID3D12Device*, UINT, const void*, SIZE_T, REFIID, void**);
	static inline Create real = nullptr;
	static inline uint32_t made = 0u, asTheyWere = 0u;

	// In units of 32 bits, of which a root signature has room for 64
	static uint32_t Size(const std::vector<D3D12_ROOT_PARAMETER1>& all)
	{
		uint32_t size = 0u;
		for (const D3D12_ROOT_PARAMETER1& p : all)
			size += p.ParameterType == D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE ? 1u : p.ParameterType == D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS ? p.Constants.Num32BitValues : 2u;
		return size;
	}

	static HRESULT STDMETHODCALLTYPE Longer(ID3D12Device* device, UINT nodes, const void* bytes, SIZE_T size, REFIID iid, void** out)
	{
		Microsoft::WRL::ComPtr<ID3D12VersionedRootSignatureDeserializer> read;
		const D3D12_VERSIONED_ROOT_SIGNATURE_DESC* is = nullptr;
		if (SUCCEEDED(D3D12CreateVersionedRootSignatureDeserializer(bytes, size, IID_PPV_ARGS(&read))) &&
			SUCCEEDED(read->GetRootSignatureDescAtVersion(D3D_ROOT_SIGNATURE_VERSION_1_1, &is)))
		{
			std::vector<D3D12_ROOT_PARAMETER1> all(is->Desc_1_1.pParameters, is->Desc_1_1.pParameters + is->Desc_1_1.NumParameters);
			all.emplace_back();
			all.back().ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
			all.back().Constants = { 13u, 50u, 13u };
			D3D12_VERSIONED_ROOT_SIGNATURE_DESC longer = *is;
			longer.Desc_1_1.NumParameters = static_cast<UINT>(all.size());
			longer.Desc_1_1.pParameters = all.data();
			Microsoft::WRL::ComPtr<ID3DBlob> blob;
			if (Size(all) <= 64u && SUCCEEDED(D3D12SerializeVersionedRootSignature(&longer, &blob, nullptr)) && SUCCEEDED(real(device, nodes, blob->GetBufferPointer(), blob->GetBufferSize(), iid, out)))
			{
				++made;
				return S_OK;
			}
		}
		++asTheyWere; // no room for more in it
		return real(device, nodes, bytes, size, iid, out);
	}
	static bool For(ID3D12Device* device)
	{
		void** const at = *reinterpret_cast<void***>(device) + 16; // CreateRootSignature
		DWORD was = 0u;
		if (!VirtualProtect(at, sizeof(void*), PAGE_READWRITE, &was)) return false;
		real = reinterpret_cast<Create>(std::exchange(*at, reinterpret_cast<void*>(&Longer)));
		return VirtualProtect(at, sizeof(void*), was, &was) != FALSE;
	}
};

class Direct3D final : public Gpu
{
	template <class T> using Ptr = Microsoft::WRL::ComPtr<T>;

public:
	// onCard: on the machine's graphics card in place of WARP, if it has one. withoutTypes: the game's inputs are typeless. listsInTurn: that many command
	// lists, one after the other, 0: as few as it takes
	Direct3D(bool listening, bool gpuBasedChecks, bool longerRoots = false, bool onCard = false, bool withoutTypes = false, uint32_t listsInTurn = 0u) :
		listen(listening || gpuBasedChecks), gpuBased(gpuBasedChecks), longer(longerRoots), card(onCard), typeless(withoutTypes), many(listsInTurn) {}

	HMODULE Start(const char* dll, const std::function<bool(HMODULE)>& init) override
	{
		if (listen)
		{
			SetEnvironmentVariableA("XEFG_DEBUG_LAYER", "1"); // its device isn't the runtime's, and the mod leaves such ones alone otherwise
			Ptr<ID3D12Debug> debug;
			Check(D3D12GetDebugInterface(IID_PPV_ARGS(&debug)), "the debug layer isn't there");
			debug->EnableDebugLayer();
			Ptr<ID3D12Debug1> debug1;
			if (gpuBased && SUCCEEDED(debug.As(&debug1))) debug1->SetEnableGPUBasedValidation(TRUE);
		}
		Ptr<IDXGIFactory4> factory;
		Check(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory)), "CreateDXGIFactory2");
		Ptr<IDXGIAdapter> on;
		if (card) on = Card(factory.Get());
		if (!on) Check(factory->EnumWarpAdapter(IID_PPV_ARGS(&on)), "EnumWarpAdapter");
		Check(D3D12CreateDevice(on.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&device)), "D3D12CreateDevice");
		if (card)
		{
			DXGI_ADAPTER_DESC d{};
			LARGE_INTEGER driver{};
			on->GetDesc(&d);
			on->CheckInterfaceSupport(__uuidof(IDXGIDevice), &driver);
			std::printf("card: %ls, driver %u.%u.%u.%u\n", d.Description, HIWORD(driver.HighPart), LOWORD(driver.HighPart), HIWORD(driver.LowPart), LOWORD(driver.LowPart));
		}
		if (longer && !LongerRoots::For(device.Get())) Stop("the root signatures can't be made longer", 0);
		if (SUCCEEDED(device.As(&messages)))
			messages->SetMessageCountLimit(~0ull);
		D3D12_COMMAND_QUEUE_DESC q{ D3D12_COMMAND_LIST_TYPE_DIRECT };
		Check(device->CreateCommandQueue(&q, IID_PPV_ARGS(&queue)), "CreateCommandQueue");
		Check(device->CreateFence(0u, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)), "CreateFence");

		const HMODULE mod = Load(dll);
		create = Export<decltype(create)>(mod, "NVSDK_NGX_D3D12_CreateFeature");
		evaluate = Export<decltype(evaluate)>(mod, "NVSDK_NGX_D3D12_EvaluateFeature");
		release = Export<decltype(release)>(mod, "NVSDK_NGX_D3D12_ReleaseFeature");
		return init(mod) ? mod : nullptr;
	}

	uint32_t Texture(uint32_t w, uint32_t h, Kind kind, bool eight) override
	{
		// In the states that DLSS-G has them in
		return Texture(w, h,
			typeless && kind != Kind::Output ? (kind == Kind::Motion ? DXGI_FORMAT_R16G16_TYPELESS : kind == Kind::Depth || kind == Kind::DepthBits ? DXGI_FORMAT_R32_TYPELESS : eight ? DXGI_FORMAT_R8G8B8A8_TYPELESS : DXGI_FORMAT_R10G10B10A2_TYPELESS) :
			kind == Kind::Motion ? DXGI_FORMAT_R16G16_FLOAT : kind == Kind::Depth ? DXGI_FORMAT_R32_FLOAT : kind == Kind::DepthBits ? DXGI_FORMAT_R32_UINT : eight ? DXGI_FORMAT_R8G8B8A8_UNORM : DXGI_FORMAT_R10G10B10A2_UNORM,
			kind == Kind::Picture || kind == Kind::Hudless ? D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET : kind == Kind::Output ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE,
			kind == Kind::Output ? D3D12_RESOURCE_STATE_UNORDERED_ACCESS : kind == Kind::Picture ? D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE : D3D12_RESOURCE_STATE_COPY_DEST);
	}
	uint32_t Texture(uint32_t w, uint32_t h, DXGI_FORMAT format, D3D12_RESOURCE_FLAGS flags, D3D12_RESOURCE_STATES state)
	{
		D3D12_HEAP_PROPERTIES heap{ D3D12_HEAP_TYPE_DEFAULT };
		D3D12_RESOURCE_DESC d{};
		d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
		d.Width = w;
		d.Height = h;
		d.DepthOrArraySize = d.MipLevels = 1u;
		d.Format = format;
		d.SampleDesc.Count = 1u;
		d.Flags = flags;
		textures.push_back({ nullptr, state });
		Check(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &d, textures.back().state, nullptr, IID_PPV_ARGS(&textures.back().resource)), "a texture");
		return static_cast<uint32_t>(textures.size() - 1u);
	}

	void Begin() override
	{
		if (many && used == many) Stop("more command lists at a time than -lists", static_cast<long>(used));
		const uint32_t at = many ? (from + used) % many : used;
		++used;
		if (at == lists.size())
		{
			allocators.emplace_back();
			lists.emplace_back();
			Check(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocators.back())), "CreateCommandAllocator");
			Check(device->CreateCommandList(0u, D3D12_COMMAND_LIST_TYPE_DIRECT, allocators.back().Get(), nullptr, IID_PPV_ARGS(&lists.back())), "CreateCommandList");
			lists.back()->Close();
		}
		Check(allocators[at]->Reset(), "the allocator's Reset");
		Check(lists[at]->Reset(allocators[at].Get(), nullptr), "the list's Reset");
		list = lists[at].Get();
	}

	void Upload(uint32_t texture, const void* data) override
	{
		const auto& t = textures[texture];
		D3D12_PLACED_SUBRESOURCE_FOOTPRINT at{};
		uint64_t row = 0u;
		auto from = Room(t.resource.Get(), D3D12_HEAP_TYPE_UPLOAD, at, row);
		uint8_t* p = nullptr;
		Check(from->Map(0u, nullptr, reinterpret_cast<void**>(&p)), "Map");
		for (uint32_t y = 0; y < at.Footprint.Height; ++y)
			std::memcpy(p + size_t(y) * at.Footprint.RowPitch, static_cast<const uint8_t*>(data) + size_t(y) * size_t(row), size_t(row));
		from->Unmap(0u, nullptr);
		D3D12_TEXTURE_COPY_LOCATION to{ t.resource.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX }, source{ from.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT };
		source.PlacedFootprint = at;
		Go(t, t.state, D3D12_RESOURCE_STATE_COPY_DEST);
		list->CopyTextureRegion(&to, 0u, 0u, 0u, &source, nullptr);
		Go(t, D3D12_RESOURCE_STATE_COPY_DEST, t.state);
		kept.push_back(std::move(from));
	}

	void Run() override
	{
		Check(list->Close(), "the list's Close");
		ID3D12CommandList* one[] = { list };
		queue->ExecuteCommandLists(1u, one);
	}

	void Wait() override
	{
		Check(queue->Signal(fence.Get(), ++value), "Signal");
		if (fence->GetCompletedValue() < value)
		{
			fence->SetEventOnCompletion(value, event);
			if (WaitForSingleObject(event, 120000u) != WAIT_OBJECT_0) Stop("the queue doesn't get done", 0);
		}
		Check(device->GetDeviceRemovedReason(), "the device is gone");
		if (many) from = (from + used) % many;
		used = 0u;
		kept.clear();
	}

	void Give(NGXParameter& parameters, const char* name, uint32_t texture) override { parameters.Set(name, textures[texture].resource.Get()); }
	uint32_t Word() override
	{
		WordRoom& w = words.emplace_back();
		D3D12_HEAP_PROPERTIES own{ D3D12_HEAP_TYPE_DEFAULT }, back{ D3D12_HEAP_TYPE_READBACK };
		D3D12_RESOURCE_DESC d{};
		d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
		d.Width = sizeof(uint32_t);
		d.Height = d.DepthOrArraySize = d.MipLevels = 1u;
		d.SampleDesc.Count = 1u;
		d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
		Check(device->CreateCommittedResource(&back, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&w.back)), "a buffer");
		d.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
		Check(device->CreateCommittedResource(&own, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&w.own)), "a buffer");
		return static_cast<uint32_t>(words.size() - 1u);
	}
	void GiveWord(NGXParameter& parameters, const char* name, uint32_t word) override
	{
		parameters.Set(name, words[word].own.Get());
		Go({ words[word].own, {} }, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	}
	void TakeWord(uint32_t word) override
	{
		const WordRoom& w = words[word];
		Go({ w.own, {} }, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
		list->CopyBufferRegion(w.back.Get(), 0u, w.own.Get(), 0u, sizeof(uint32_t));
		Go({ w.own, {} }, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
	}
	uint32_t ReadWord(uint32_t word) override
	{
		const uint32_t* p = nullptr;
		Check(words[word].back->Map(0u, nullptr, reinterpret_cast<void**>(const_cast<uint32_t**>(&p))), "Map");
		const uint32_t value = *p;
		words[word].back->Unmap(0u, nullptr);
		return value;
	}
	NGXResult Create(NGXParameter& parameters) override
	{
		Begin();
		const NGXResult r = create(list, NGX_FEATURE_FRAME_GENERATION, &parameters, &feature);
		Run();
		Wait();
		return r == NGX_SUCCESS && !feature ? NGX_FAIL : r;
	}
	NGXResult Evaluate(NGXParameter& parameters) override
	{
		vtables.insert(*reinterpret_cast<void***>(list));
		return evaluate(list, feature, &parameters, nullptr);
	}
	size_t Vtables() const { return vtables.size(); } // of the command lists that the mod was given
	void Release() override { release(feature); }

	void Stamp() override
	{
		if (!stampHeap)
		{
			D3D12_QUERY_HEAP_DESC d{ D3D12_QUERY_HEAP_TYPE_TIMESTAMP, kStamps };
			Check(device->CreateQueryHeap(&d, IID_PPV_ARGS(&stampHeap)), "CreateQueryHeap");
			D3D12_HEAP_PROPERTIES heap{ D3D12_HEAP_TYPE_READBACK };
			D3D12_RESOURCE_DESC b{};
			b.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
			b.Width = kStamps * 8u;
			b.Height = b.DepthOrArraySize = b.MipLevels = 1u;
			b.SampleDesc.Count = 1u;
			b.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
			Check(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &b, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&stampBack)), "a buffer");
		}
		if (stamps < kStamps) list->EndQuery(stampHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, stamps++);
	}
	std::vector<double> Stamps() override
	{
		std::vector<double> ms(stamps);
		if (ms.empty()) return ms;
		Begin();
		list->ResolveQueryData(stampHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0u, stamps, stampBack.Get(), 0u);
		Run();
		Wait();
		uint64_t frequency = 0u;
		const uint64_t* p = nullptr;
		Check(queue->GetTimestampFrequency(&frequency), "GetTimestampFrequency");
		Check(stampBack->Map(0u, nullptr, reinterpret_cast<void**>(const_cast<uint64_t**>(&p))), "Map");
		for (uint32_t i = 0; i < stamps; ++i) ms[i] = static_cast<double>(p[i] - p[0]) * 1000.0 / static_cast<double>(frequency);
		stampBack->Unmap(0u, nullptr);
		stamps = 0u;
		return ms;
	}

	std::vector<uint32_t> Read(uint32_t texture) override { return Read<uint32_t>(textures[texture].resource.Get(), textures[texture].state); }
	template <class T> std::vector<T> Read(ID3D12Resource* texture, D3D12_RESOURCE_STATES state)
	{
		const Tex t{ texture, state };
		D3D12_PLACED_SUBRESOURCE_FOOTPRINT at{};
		uint64_t row = 0u;
		auto back = Room(texture, D3D12_HEAP_TYPE_READBACK, at, row);
		Begin();
		Go(t, state, D3D12_RESOURCE_STATE_COPY_SOURCE);
		D3D12_TEXTURE_COPY_LOCATION from{ texture, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX }, to{ back.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT };
		to.PlacedFootprint = at;
		list->CopyTextureRegion(&to, 0u, 0u, 0u, &from, nullptr);
		Go(t, D3D12_RESOURCE_STATE_COPY_SOURCE, state);
		Run();
		Wait();
		std::vector<T> out(size_t(row) * at.Footprint.Height / sizeof(T));
		uint8_t* p = nullptr;
		Check(back->Map(0u, nullptr, reinterpret_cast<void**>(&p)), "Map");
		for (uint32_t y = 0; y < at.Footprint.Height; ++y)
			std::memcpy(reinterpret_cast<uint8_t*>(out.data()) + size_t(y) * size_t(row), p + size_t(y) * at.Footprint.RowPitch, size_t(row));
		back->Unmap(0u, nullptr);
		return out;
	}

	ID3D12Device* Device() const { return device.Get(); }
	ID3D12GraphicsCommandList* List() const { return list; }

	uint64_t Complaints() override
	{
		uint64_t errors = 0u;
		std::map<int, uint32_t> seen;
		for (uint64_t i = 0; messages && i < messages->GetNumStoredMessages(); ++i)
		{
			size_t bytes = 0u;
			messages->GetMessage(i, nullptr, &bytes);
			std::vector<uint8_t> room(bytes);
			auto* m = reinterpret_cast<D3D12_MESSAGE*>(room.data());
			if (FAILED(messages->GetMessage(i, m, &bytes)) || m->Severity > D3D12_MESSAGE_SEVERITY_ERROR) continue;
			++errors;
			if (seen[m->ID]++ == 0u && seen.size() <= 12u)
				std::printf("  debug layer %d: %.*s\n", static_cast<int>(m->ID), static_cast<int>((std::min)(m->DescriptionByteLength, size_t(600))), m->pDescription);
		}
		for (const auto& [id, n] : seen)
			if (n > 1u) std::printf("  debug layer %d: %u times\n", id, n);
		if (messages) messages->ClearStoredMessages();
		return errors;
	}

private:
	struct WordRoom { Ptr<ID3D12Resource> own, back; };
	std::vector<WordRoom> words;
	struct Tex
	{
		Ptr<ID3D12Resource> resource;
		D3D12_RESOURCE_STATES state; // between the lists
	};

	static void Check(HRESULT hr, const char* what) { if (FAILED(hr)) Stop(what, hr); }
	// The fastest one by Windows' settings, none if there's only a software renderer
	static Ptr<IDXGIAdapter> Card(IDXGIFactory4* factory)
	{
		Ptr<IDXGIFactory6> by;
		Ptr<IDXGIAdapter1> a;
		if (SUCCEEDED(factory->QueryInterface(IID_PPV_ARGS(&by))))
			for (UINT i = 0; by->EnumAdapterByGpuPreference(i, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&a)) != DXGI_ERROR_NOT_FOUND; ++i)
			{
				DXGI_ADAPTER_DESC1 d{};
				if (SUCCEEDED(a->GetDesc1(&d)) && !(d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) return a;
			}
		std::printf("no graphics card, on WARP\n");
		return nullptr;
	}
	void Go(const Tex& t, D3D12_RESOURCE_STATES from, D3D12_RESOURCE_STATES to)
	{
		if (from == to) return;
		D3D12_RESOURCE_BARRIER b{};
		b.Transition = { t.resource.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, from, to };
		list->ResourceBarrier(1u, &b);
	}
	// row: how many bytes of one there are without what fills it up
	Ptr<ID3D12Resource> Room(ID3D12Resource* of, D3D12_HEAP_TYPE type, D3D12_PLACED_SUBRESOURCE_FOOTPRINT& at, uint64_t& row)
	{
		const D3D12_RESOURCE_DESC t = of->GetDesc();
		D3D12_HEAP_PROPERTIES heap{ type };
		D3D12_RESOURCE_DESC d{};
		device->GetCopyableFootprints(&t, 0u, 1u, 0u, &at, nullptr, &row, &d.Width);
		d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
		d.Height = d.DepthOrArraySize = d.MipLevels = 1u;
		d.SampleDesc.Count = 1u;
		d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
		Ptr<ID3D12Resource> r;
		Check(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &d, type == D3D12_HEAP_TYPE_UPLOAD ? D3D12_RESOURCE_STATE_GENERIC_READ : D3D12_RESOURCE_STATE_COPY_DEST,
			nullptr, IID_PPV_ARGS(&r)), "a buffer");
		return r;
	}

	static constexpr uint32_t kStamps = 512u;
	bool listen, gpuBased, longer, card, typeless;
	Ptr<ID3D12QueryHeap> stampHeap;
	Ptr<ID3D12Resource> stampBack;
	uint32_t stamps = 0u;
	Ptr<ID3D12Device> device;
	Ptr<ID3D12CommandQueue> queue;
	Ptr<ID3D12InfoQueue> messages;
	Ptr<ID3D12Fence> fence;
	uint64_t value = 0u;
	HANDLE event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
	std::vector<Ptr<ID3D12CommandAllocator>> allocators;
	std::vector<Ptr<ID3D12GraphicsCommandList>> lists;
	uint32_t used = 0u, many, from = 0u;
	std::set<void**> vtables;
	ID3D12GraphicsCommandList* list = nullptr;
	std::vector<Ptr<ID3D12Resource>> kept; // until the queue is empty
	std::vector<Tex> textures;

	NGXResult (*create)(ID3D12GraphicsCommandList*, uint32_t, NGXParameter*, NGXHandle**) = nullptr;
	NGXResult (*evaluate)(ID3D12GraphicsCommandList*, const NGXHandle*, NGXParameter*, void*) = nullptr;
	NGXResult (*release)(NGXHandle*) = nullptr;
	NGXHandle* feature = nullptr;
};
