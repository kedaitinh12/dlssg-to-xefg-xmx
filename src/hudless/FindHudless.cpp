// SPDX-License-Identifier: GPL-3.0-or-later
// See FindHudless.h. The hooks are in the vtables of the device and of its command lists, where OptiScaler's own are in the functions behind them, so both
// see every call
#include "FindHudless.h"

#include "FindHudlessPolicy.h"
#include "FindHudlessShared.h"
#include "../D3DCompilerLoader.h"
#include "../HudShaderCache.h"
#include "../Log.h"
#include "../Plugin.h"
#include "../QueueHooks.h"
#include "../StackRoom.h"
#include "../Util.h"
#include "../VtableHooks.h"

#include <d3dcompiler.h>
#include <wrl/client.h>
#if defined(_MSC_VER)
#include <intrin.h>
#define XEFG_RETURN_ADDRESS() _ReturnAddress()
#else
#define XEFG_RETURN_ADDRESS() __builtin_return_address(0)
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <format>
#include <iterator>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

namespace
{
	using namespace find_hudless;
	using Microsoft::WRL::ComPtr;

	// ---- The comparison -----------------------------------------------------------------------------------------------------------------------

	// Measured as third_party/scene_feed/scene_feed/shaders/layers.hlsl does (MFG-Unlocker, MIT)
	constexpr char kFindHudlessHlsl[] = R"(
// The picture that was found and the shown one, at 128 x 72 places: where the two differ, where they did in the frame before, and where the scene moved.
// The words: four counts, the frame's number, then from byte 32 on a word for each place of what it was. Bit 31: they differed, bits 0 to 7: how bright the
// scene was there
Texture2D<float4> bare : register(t0);
Texture2D<float4> shown : register(t1);
RWByteAddressBuffer words : register(u0);
cbuffer Constants : register(b0)
{
	uint frame;
	uint history; // the frame before was compared too, with a picture from the same place
};
groupshared uint4 votes[256];

[numthreads(32, 8, 1)]
void CompareCS(uint3 id : SV_GroupThreadID, uint i : SV_GroupIndex)
{
	uint w, h;
	shown.GetDimensions(w, h);
	uint4 sum = 0;
	for (uint y = id.y; y < 72; y += 8)
		for (uint x = id.x; x < 128; x += 32)
		{
			const uint at = 32 + 4 * (128 * y + x);
			const uint old = history ? words.Load(at) : 0;
			const int3 p = int3((uint2(x * 2 + 1, y * 2 + 1) * uint2(w, h)) / uint2(256, 144), 0);
			const float3 a = bare.Load(p).rgb, b = shown.Load(p).rgb;
			const uint differs = any(abs(a - b) > 0.00024 * max(1.0, max(abs(a), abs(b)))) ? 1 : 0;
			const float luma = max(0.0, dot(a, float3(0.2126, 0.7152, 0.0722)));
			const uint level = uint(round(255.0 * luma / (0.7 + luma)));
			const uint differed = old >> 31;
			const uint moved = history && (differed | differs) == 0 && abs(int(level) - int(old & 255)) >= 8 ? 1 : 0;
			sum += uint4(differs, differs & differed, differed, moved);
			words.Store(at, (differs << 31) | level);
		}
	votes[i] = sum;
	GroupMemoryBarrierWithGroupSync();
	[unroll] for (uint size = 128; size > 0; size >>= 1)
	{
		if (i < size)
			votes[i] += votes[i + size];
		GroupMemoryBarrierWithGroupSync();
	}
	if (i == 0)
	{
		words.Store4(0, votes[0]);
		words.Store(16, frame);
	}
}
)";

	struct Source { const char* text; size_t length; const char* entry; };
	constexpr Source kPasses[] = { { kFindHudlessHlsl, sizeof(kFindHudlessHlsl) - 1, "CompareCS" } };

	void Transit(ID3D12GraphicsCommandList* list, ID3D12Resource* resource, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after) noexcept
	{
		if (before == after)
			return;
		D3D12_RESOURCE_BARRIER b{};
		b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
		b.Transition = { resource, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, before, after };
		list->ResourceBarrier(1u, &b);
	}

	template <class T> void LetGo(ComPtr<T>& object)
	{
		if (object)
			DeferredDestroy::Add(std::make_shared<ComPtr<T>>(std::move(object)));
		object.Reset();
	}

	// Compares on the GPU, and hands out what it counted some frames later
	class Comparison
	{
	public:
		struct Result { Counts counts; uint64_t frame = 0u; uint32_t source = 0u; };

		void Reset()
		{
			LetGo(words_);
			LetGo(back_);
			LetGo(heap_);
			LetGo(pipeline_);
			LetGo(root_);
			*this = {};
		}

		template <class F> void Collect(F&& f) noexcept
		{
			for (uint64_t i = kFlights; read_ && i-- > 0u;)
			{
				if (frame_ < i)
					continue;
				Flight& flight = flights_[(frame_ - i) % kFlights];
				const volatile uint32_t* const at = read_ + (flight.frame % kFlights) * 8u;
				// There's no fence on the game's queue. The number is part of the same copy, and a look later all of that is there
				if (!flight.frame || at[4] != static_cast<uint32_t>(flight.frame))
					continue;
				if (!std::exchange(flight.seen, true))
					continue;
				f(Result{ { at[0], at[1], at[2], at[3] }, flight.frame, flight.source });
				flight = {};
			}
		}

		bool Record(ID3D12Device* device, ID3D12GraphicsCommandList* list, ID3D12Resource* bare, ID3D12Resource* shown, DXGI_FORMAT format, uint32_t source) noexcept
		{
			if (failed_ || (!words_ && !Ensure(device)))
			{
				failed_ = true;
				return false;
			}
			const bool goesOn = before_ && source_ == source;
			++frame_;
			before_ = true;
			source_ = source;
			flights_[frame_ % kFlights] = { frame_, source, false };

			auto cpu = heap_->GetCPUDescriptorHandleForHeapStart();
			auto gpu = heap_->GetGPUDescriptorHandleForHeapStart();
			const uint32_t at = static_cast<uint32_t>(frame_ % kFlights) * 2u;
			cpu.ptr += static_cast<SIZE_T>(at) * step_;
			gpu.ptr += static_cast<UINT64>(at) * step_;
			for (ID3D12Resource* const picture : { bare, shown })
			{
				D3D12_SHADER_RESOURCE_VIEW_DESC view{};
				view.Format = format;
				view.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
				view.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
				view.Texture2D.MipLevels = 1u;
				device->CreateShaderResourceView(picture, &view, cpu);
				cpu.ptr += step_;
			}
			const uint32_t constants[2]{ static_cast<uint32_t>(frame_), goesOn ? 1u : 0u };
			ID3D12DescriptorHeap* heaps[] = { heap_.Get() };
			Transit(list, words_.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
			list->SetDescriptorHeaps(1u, heaps);
			list->SetComputeRootSignature(root_.Get());
			list->SetPipelineState(pipeline_.Get());
			list->SetComputeRoot32BitConstants(0u, 2u, constants, 0u);
			list->SetComputeRootDescriptorTable(1u, gpu);
			list->SetComputeRootUnorderedAccessView(2u, words_->GetGPUVirtualAddress());
			list->Dispatch(1u, 1u, 1u);
			Transit(list, words_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
			list->CopyBufferRegion(back_.Get(), (frame_ % kFlights) * 32u, words_.Get(), 0u, 32u);
			Transit(list, words_.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
			return true;
		}

		void Skipped() noexcept { before_ = false; }
		bool Failed() const noexcept { return failed_; }

	private:
		static constexpr uint64_t kFlights = 8u;
		struct Flight { uint64_t frame = 0u; uint32_t source = 0u; bool seen = false; };

		static ComPtr<ID3D12Resource> Buffer(ID3D12Device* device, uint64_t bytes, bool readback) noexcept
		{
			ComPtr<ID3D12Resource> buffer;
			D3D12_HEAP_PROPERTIES heap{};
			heap.Type = readback ? D3D12_HEAP_TYPE_READBACK : D3D12_HEAP_TYPE_DEFAULT;
			D3D12_RESOURCE_DESC desc{};
			desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
			desc.Width = bytes;
			desc.Height = desc.DepthOrArraySize = desc.MipLevels = 1u;
			desc.SampleDesc.Count = 1u;
			desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
			desc.Flags = readback ? D3D12_RESOURCE_FLAG_NONE : D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
			if (FAILED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, readback ? D3D12_RESOURCE_STATE_COPY_DEST : D3D12_RESOURCE_STATE_COMMON, nullptr,
				IID_PPV_ARGS(&buffer))))
				return nullptr;
			return buffer;
		}

		bool Ensure(ID3D12Device* device)
		{
			D3D12_DESCRIPTOR_RANGE range{ D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 2u, 0u, 0u, 0u };
			D3D12_ROOT_PARAMETER p[3]{};
			p[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
			p[0].Constants = { 0u, 0u, 2u };
			p[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
			p[1].DescriptorTable = { 1u, &range };
			p[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
			p[2].Descriptor = { 0u, 0u };
			D3D12_ROOT_SIGNATURE_DESC rd{};
			rd.NumParameters = 3u;
			rd.pParameters = p;
			ComPtr<ID3DBlob> blob, error, code;
			if (FAILED(D3D12SerializeRootSignature(&rd, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &error)) ||
				FAILED(device->CreateRootSignature(0u, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(root_.ReleaseAndGetAddressOf()))))
				return false;
			const auto& pass = kPasses[0];
			D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
			pd.pRootSignature = root_.Get();
			const auto hit = hud_shaders::FindPrecompiledHudShader(pass.text, pass.length, pass.entry, "cs_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL3);
			pd.CS = { hit.bytes, hit.size };
			if (!hit.bytes)
			{
				const auto compile = LoadSystemD3DCompile();
				if (!compile || FAILED(compile(pass.text, pass.length, "FindHudless.hlsl", nullptr, nullptr, pass.entry, "cs_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL3, 0u, &code, &error)))
					return false;
				pd.CS = { code->GetBufferPointer(), code->GetBufferSize() };
			}
			D3D12_DESCRIPTOR_HEAP_DESC hd{};
			hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
			hd.NumDescriptors = static_cast<UINT>(kFlights) * 2u;
			hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
			step_ = device->GetDescriptorHandleIncrementSize(hd.Type);
			back_ = Buffer(device, kFlights * 32u, true);
			void* mapped = nullptr;
			if (FAILED(stack_room::ComputePipeline(device, &pd, IID_PPV_ARGS(pipeline_.ReleaseAndGetAddressOf()))) ||
				FAILED(device->CreateDescriptorHeap(&hd, IID_PPV_ARGS(heap_.ReleaseAndGetAddressOf()))) || !back_ || FAILED(back_->Map(0u, nullptr, &mapped)))
				return false;
			std::memset(mapped, 0, kFlights * 32u);
			read_ = static_cast<const volatile uint32_t*>(mapped);
			words_ = Buffer(device, 32u + 4u * kPlaces, false);
			return words_ != nullptr;
		}

		ComPtr<ID3D12RootSignature> root_;
		ComPtr<ID3D12PipelineState> pipeline_;
		ComPtr<ID3D12DescriptorHeap> heap_;
		ComPtr<ID3D12Resource> words_, back_;
		const volatile uint32_t* read_ = nullptr;
		uint32_t step_ = 0u, source_ = 0u;
		uint64_t frame_ = 0u; // counts from 1
		Flight flights_[kFlights]{};
		bool failed_ = false, before_ = false;
	};

	// ---- What is known of the game's pictures -------------------------------------------------------------------------------------------------

	class Guard
	{
	public:
		Guard(SRWLOCK& lock, bool shared) noexcept : lock_(lock), shared_(shared) { shared ? AcquireSRWLockShared(&lock) : AcquireSRWLockExclusive(&lock); }
		~Guard() { shared_ ? ReleaseSRWLockShared(&lock_) : ReleaseSRWLockExclusive(&lock_); }
		Guard(const Guard&) = delete;
		Guard& operator=(const Guard&) = delete;

	private:
		SRWLOCK& lock_;
		const bool shared_;
	};

	// By a descriptor's place: the picture that a view to draw into is of. Without one: it's of something else
	struct Target
	{
		ID3D12Resource* picture = nullptr;
		uint32_t width = 0u, height = 0u;
		DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
	};
	class Targets
	{
	public:
		void Put(SIZE_T at, const Target& target)
		{
			Shard& s = Of(at);
			if (!target.picture)
			{
				{
					Guard guard(s.lock, true);
					if (!s.map.count(at))
						return;
				}
				Guard guard(s.lock, false);
				s.map.erase(at);
				return;
			}
			Guard guard(s.lock, false);
			s.map[at] = target;
		}
		Target Get(SIZE_T at)
		{
			Shard& s = Of(at);
			Guard guard(s.lock, true);
			const auto found = s.map.find(at);
			return found == s.map.end() ? Target{} : found->second;
		}

	private:
		struct Shard
		{
			SRWLOCK lock = SRWLOCK_INIT;
			std::unordered_map<SIZE_T, Target> map;
		};
		Shard& Of(SIZE_T at) { return shards_[(at >> 5u ^ at >> 11u) % std::size(shards_)]; }
		Shard shards_[16];
	};

	// What a command list does to the pictures that count. Only its thread writes it, and who hands it to a queue reads it after that
	struct Record
	{
		static constexpr uint32_t kTouched = 8u, kCopies = 4u;
		struct Touched { ID3D12Resource* picture = nullptr; bool over = false; }; // something is drawn over its scene already, as far as this list goes

		bool direct = false, own = false; // own: what it does is for the generated frames
		bool inPass = false, hasDepth = false, wants = false, views = false, cuts = false;
		ID3D12PipelineState* pipeline = nullptr;
		ID3D12Resource* target = nullptr; // that is drawn into, if it counts
		uint32_t width = 0u, height = 0u;
		D3D12_VIEWPORT view{};
		D3D12_RECT cut{};
		Touched touched[kTouched];
		uint32_t touchedCount = 0u, copies = 0u;
		std::vector<Note> notes;
		std::vector<uint32_t> handed; // the mod's copies that it makes

		void Begin(ID3D12PipelineState* first, bool ours) noexcept
		{
			Clear(first);
			own = ours;
			touchedCount = copies = 0u;
			notes.clear();
			handed.clear();
		}
		void Clear(ID3D12PipelineState* first) noexcept
		{
			pipeline = first;
			target = nullptr;
			inPass = hasDepth = wants = views = cuts = false;
		}
		Touched* Of(ID3D12Resource* picture) noexcept
		{
			for (uint32_t i = 0u; i < touchedCount; ++i)
				if (touched[i].picture == picture)
					return &touched[i];
			if (touchedCount == kTouched)
				return nullptr;
			touched[touchedCount] = { picture, false };
			return &touched[touchedCount++];
		}
		void Add(What what, ID3D12Resource* picture, uint32_t copy = 0u, ID3D12Resource* from = nullptr)
		{
			const Note n{ what, copy, reinterpret_cast<Id>(picture), reinterpret_cast<Id>(from) };
			// The same over and over tells nothing new
			if (!notes.empty() && copy == 0u && !from && notes.back().what == what && notes.back().picture == n.picture && what != What::Finished)
				return;
			if (notes.size() < 4096u)
				notes.push_back(n);
		}
	};
	// Where a list's is stays the same as long as the dll is there
	class Records
	{
	public:
		Record* Of(ID3D12CommandList* list, bool make)
		{
			thread_local ID3D12CommandList* lastList = nullptr;
			thread_local Record* last = nullptr;
			if (list == lastList)
				return last;
			Shard& s = shards_[(reinterpret_cast<uintptr_t>(list) >> 6u) % std::size(shards_)];
			Record* found = nullptr;
			{
				Guard guard(s.lock, true);
				if (const auto at = s.map.find(list); at != s.map.end())
					found = at->second.get();
			}
			if (!found && make)
			{
				Guard guard(s.lock, false);
				auto& at = s.map[list];
				if (!at)
					at = std::make_unique<Record>();
				found = at.get();
			}
			if (found)
			{
				lastList = list;
				last = found;
			}
			return found;
		}

	private:
		struct Shard
		{
			SRWLOCK lock = SRWLOCK_INIT;
			std::unordered_map<ID3D12CommandList*, std::unique_ptr<Record>> map;
		};
		Shard shards_[16];
	};

	// The mod's copies. Who finds one only reads it before the frame after the next, so the GPU is past that when it's written again
	class Copies
	{
	public:
		ComPtr<ID3D12Resource> Hand(ID3D12Device* device, uint32_t& copy) noexcept
		{
			std::scoped_lock guard(lock_);
			if (!format_ || inFrame_ >= kInFrame)
				return nullptr;
			Slot* best = nullptr;
			for (Slot& s : slots_)
				if (s.texture && s.frame + kStays <= frame_ && (!best || s.frame < best->frame))
					best = &s;
			if (!best)
				for (Slot& s : slots_)
					if (!s.texture)
					{
						if (!Make(device, s.texture))
							return nullptr;
						best = &s;
						break;
					}
			if (!best)
				return nullptr;
			++inFrame_;
			best->frame = frame_;
			best->copy = copy = ++count_;
			return best->texture;
		}
		bool Has(uint32_t copy) noexcept
		{
			std::scoped_lock guard(lock_);
			return copy && std::any_of(slots_, slots_ + kMost, [=](const Slot& s) { return s.copy == copy; });
		}
		// For as long as it takes to read it
		ID3D12Resource* Use(uint32_t copy) noexcept
		{
			std::scoped_lock guard(lock_);
			for (Slot& s : slots_)
				if (copy && s.copy == copy)
				{
					s.frame = frame_;
					return s.texture.Get();
				}
			return nullptr;
		}
		void Shown() noexcept
		{
			std::scoped_lock guard(lock_);
			++frame_;
			inFrame_ = 0u;
		}
		void Size(uint32_t width, uint32_t height, DXGI_FORMAT format)
		{
			std::scoped_lock guard(lock_);
			for (Slot& s : slots_)
			{
				LetGo(s.texture);
				s = {};
			}
			width_ = width;
			height_ = height;
			format_ = format;
		}

	private:
		static constexpr uint32_t kMost = 12u, kInFrame = 4u;
		static constexpr uint64_t kStays = 3u;
		struct Slot { ComPtr<ID3D12Resource> texture; uint32_t copy = 0u; uint64_t frame = 0u; };

		bool Make(ID3D12Device* device, ComPtr<ID3D12Resource>& texture) const noexcept
		{
			D3D12_HEAP_PROPERTIES heap{};
			heap.Type = D3D12_HEAP_TYPE_DEFAULT;
			D3D12_RESOURCE_DESC desc{};
			desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
			desc.Width = width_;
			desc.Height = height_;
			desc.DepthOrArraySize = desc.MipLevels = 1u;
			desc.Format = format_;
			desc.SampleDesc.Count = 1u;
			if (FAILED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&texture))))
				return false;
			texture->SetName(L"XeMFG the game's picture without HUD");
			return true;
		}

		std::mutex lock_;
		Slot slots_[kMost];
		uint64_t frame_ = kStays;
		uint32_t count_ = 0u, inFrame_ = 0u, width_ = 0u, height_ = 0u;
		DXGI_FORMAT format_ = DXGI_FORMAT_UNKNOWN;
	};

	// Everything below is there from the first hook to the end of the process: a hook can be called at any time
	struct All
	{
		SRWLOCK lock = SRWLOCK_INIT; // of what follows
		Pictures order;
		Trial trial;
		Comparison comparison;
		ComPtr<ID3D12Device> device;
		uint32_t width = 0u, height = 0u, frames = 0u;
		DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
		struct { ID3D12Resource* picture = nullptr; ID3D12Resource* shared = nullptr; uint32_t source = 0u; } judged; // what was found last. shared: it is still to be copied from there
		uint32_t toldTimes = 0u, without = 0u; // without: frames that Direct3D 12 had nothing for
		bool eleven = false; // the last one came from Direct3D 11

		Targets targets;
		Records records;
		Copies copies;
		std::mutex watching;
		ID3D12Device* watched = nullptr;
		bool tooOld = false;
	};
	All& Everything()
	{
		static All& all = *new All;
		return all;
	}

	// The picture's, for who records: 0 while there's nothing to look for
	std::atomic<uint64_t> gSize{ 0u }, gUntil{ 0u };
	std::atomic<uint32_t> gSource{ kNoSource };
	std::atomic<bool> gNewBarriers{ false }; // the game goes by layouts, which the older barriers don't know

	constexpr uint64_t Packed(uint32_t width, uint32_t height, DXGI_FORMAT format) noexcept
	{
		return static_cast<uint64_t>(width) << 32u | static_cast<uint64_t>(height) << 8u | (static_cast<uint32_t>(format) & 255u);
	}
	bool Active() noexcept { return gSize.load(std::memory_order_relaxed) != 0u && GetTickCount64() < gUntil.load(std::memory_order_relaxed); }
	// As a picture that is shown
	bool Fits(const D3D12_RESOURCE_DESC& d) noexcept
	{
		return d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && d.SampleDesc.Count == 1u && d.DepthOrArraySize == 1u && d.MipLevels == 1u &&
			Packed(static_cast<uint32_t>(d.Width), d.Height, PictureFormat(d.Format)) == gSize.load(std::memory_order_relaxed);
	}

	// ---- The methods --------------------------------------------------------------------------------------------------------------------------

	enum DeviceMethod : size_t { MakeGraphics, MakeList, MakeTarget, CopyMany, CopySimple, MakeStream, MakeClosedList, DeviceMethods };
	constexpr size_t DeviceSlots[DeviceMethods]{ 10, 12, 20, 23, 24, 47, 51 };
	enum ListMethod : size_t
	{
		Reset, ClearState, DrawInstanced, DrawIndexedInstanced, CopyTextureRegion, CopyResource, ResolveSubresource, SetViewports, SetScissorRects, SetPipelineState,
		ResourceBarrier, ExecuteBundle, SetRenderTargets, ClearRenderTarget, ExecuteIndirect, BeginRenderPass, EndRenderPass, ListMethods
	};
	constexpr size_t ListSlots[ListMethods]{ 10, 11, 12, 13, 16, 17, 19, 21, 22, 25, 26, 27, 46, 48, 59, 68, 69 };
	constexpr size_t SlotBarrier = 80; // ID3D12GraphicsCommandList7's

	VtableHooks::Classes<DeviceMethods> devices;
	VtableHooks::Classes<ListMethods, 512> lists;
	VtableHooks::Classes<1, 512> newerLists;

	template <class F> F Was(ID3D12Device* device, DeviceMethod m) { return reinterpret_cast<F>(devices.Original(device, m)); }
	template <class F> F Was(ID3D12GraphicsCommandList* list, ListMethod m) { return reinterpret_cast<F>(lists.Original(list, m)); }

	using BarrierFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, UINT, const D3D12_RESOURCE_BARRIER*);
	using CopyRegionFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, const D3D12_TEXTURE_COPY_LOCATION*, UINT, UINT, UINT, const D3D12_TEXTURE_COPY_LOCATION*, const D3D12_BOX*);

	// ---- Pipelines ----------------------------------------------------------------------------------------------------------------------------

	constexpr GUID PipelineId{ 0x5c6b0f5d, 0x8b1e, 0x4c4f, { 0x9a, 0x3d, 0x41, 0x7e, 0x0c, 0x52, 0xd8, 0x6a } };

	bool ByDepth(const D3D12_DEPTH_STENCIL_DESC& d) noexcept
	{
		return d.DepthEnable && !(d.DepthFunc == D3D12_COMPARISON_FUNC_ALWAYS && d.DepthWriteMask == D3D12_DEPTH_WRITE_MASK_ZERO);
	}
	void Mark(void* made, bool depth, bool blends) noexcept
	{
		const uint32_t bits = 1u | (depth ? 2u : 0u) | (blends ? 4u : 0u);
		static_cast<ID3D12Object*>(static_cast<ID3D12PipelineState*>(made))->SetPrivateData(PipelineId, sizeof(bits), &bits);
	}
	Pipeline FactsOf(ID3D12PipelineState* pipeline) noexcept
	{
		uint32_t bits = 0u;
		UINT size = sizeof(bits);
		if (!pipeline || FAILED(pipeline->GetPrivateData(PipelineId, &size, &bits)) || size != sizeof(bits))
			bits = 0u;
		return { (bits & 1u) != 0u, (bits & 2u) != 0u, (bits & 4u) != 0u };
	}

	HRESULT STDMETHODCALLTYPE HookMakeGraphics(ID3D12Device* device, const D3D12_GRAPHICS_PIPELINE_STATE_DESC* desc, REFIID iid, void** out)
	{
		const HRESULT r = Was<decltype(&HookMakeGraphics)>(device, MakeGraphics)(device, desc, iid, out);
		if (SUCCEEDED(r) && desc && out && *out)
			Mark(*out, ByDepth(desc->DepthStencilState) && desc->DSVFormat != DXGI_FORMAT_UNKNOWN,
				desc->BlendState.RenderTarget[0].BlendEnable || desc->BlendState.RenderTarget[0].LogicOpEnable);
		return r;
	}

	// The parts that count of a description that is a row of them, each with its kind before it
	template <class T> constexpr size_t PartSize() noexcept
	{
		struct Part { UINT kind; T value; };
		return (sizeof(Part) + alignof(void*) - 1u) / alignof(void*) * alignof(void*);
	}
	size_t PartSize(UINT kind) noexcept
	{
		switch (kind)
		{
		case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE: return PartSize<ID3D12RootSignature*>();
		case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS:
		case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS:
		case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DS:
		case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_HS:
		case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS:
		case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CS:
		case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS:
		case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS: return PartSize<D3D12_SHADER_BYTECODE>();
		case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_STREAM_OUTPUT: return PartSize<D3D12_STREAM_OUTPUT_DESC>();
		case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND: return PartSize<D3D12_BLEND_DESC>();
		case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK:
		case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_NODE_MASK: return PartSize<UINT>();
		case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER: return PartSize<D3D12_RASTERIZER_DESC>();
		case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL: return PartSize<D3D12_DEPTH_STENCIL_DESC>();
		case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT: return PartSize<D3D12_INPUT_LAYOUT_DESC>();
		case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE: return PartSize<D3D12_INDEX_BUFFER_STRIP_CUT_VALUE>();
		case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY: return PartSize<D3D12_PRIMITIVE_TOPOLOGY_TYPE>();
		case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS: return PartSize<D3D12_RT_FORMAT_ARRAY>();
		case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT: return PartSize<DXGI_FORMAT>();
		case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC: return PartSize<DXGI_SAMPLE_DESC>();
		case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CACHED_PSO: return PartSize<D3D12_CACHED_PIPELINE_STATE>();
		case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_FLAGS: return PartSize<D3D12_PIPELINE_STATE_FLAGS>();
		case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1: return PartSize<D3D12_DEPTH_STENCIL_DESC1>();
		case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VIEW_INSTANCING: return PartSize<D3D12_VIEW_INSTANCING_DESC>();
		default: return 0u; // a newer one, which ends the reading
		}
	}
	template <class T> T PartOf(const uint8_t* at) noexcept
	{
		struct Part { UINT kind; T value; } part{};
		std::memcpy(static_cast<void*>(&part), at, sizeof(part));
		return part.value;
	}

	HRESULT STDMETHODCALLTYPE HookMakeStream(ID3D12Device* device, const D3D12_PIPELINE_STATE_STREAM_DESC* desc, REFIID iid, void** out)
	{
		const HRESULT r = Was<decltype(&HookMakeStream)>(device, MakeStream)(device, desc, iid, out);
		if (FAILED(r) || !desc || !out || !*out)
			return r;
		const auto* const parts = static_cast<const uint8_t*>(desc->pPipelineStateSubobjectStream);
		bool depth = true, blends = false, whole = false; // without the part that says it, a pipeline goes by depth
		for (size_t at = 0u; parts && at + sizeof(UINT) <= desc->SizeInBytes;)
		{
			UINT kind = 0u;
			std::memcpy(&kind, parts + at, sizeof(kind));
			const size_t size = PartSize(kind);
			if (!size || at + size > desc->SizeInBytes)
				break;
			if (kind == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CS && PartOf<D3D12_SHADER_BYTECODE>(parts + at).BytecodeLength)
				return r;
			if (kind == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND)
			{
				const auto blend = PartOf<D3D12_BLEND_DESC>(parts + at).RenderTarget[0];
				blends = blend.BlendEnable || blend.LogicOpEnable;
			}
			else if (kind == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL)
				depth = ByDepth(PartOf<D3D12_DEPTH_STENCIL_DESC>(parts + at));
			else if (kind == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1)
			{
				const auto d = PartOf<D3D12_DEPTH_STENCIL_DESC1>(parts + at);
				depth = d.DepthEnable && !(d.DepthFunc == D3D12_COMPARISON_FUNC_ALWAYS && d.DepthWriteMask == D3D12_DEPTH_WRITE_MASK_ZERO);
			}
			at += size;
			whole = at >= desc->SizeInBytes;
		}
		if (whole)
			Mark(*out, depth, blends);
		return r;
	}

	// ---- Views to draw into -------------------------------------------------------------------------------------------------------------------

	void STDMETHODCALLTYPE HookMakeTarget(ID3D12Device* device, ID3D12Resource* picture, const D3D12_RENDER_TARGET_VIEW_DESC* desc, D3D12_CPU_DESCRIPTOR_HANDLE at)
	{
		Was<decltype(&HookMakeTarget)>(device, MakeTarget)(device, picture, desc, at);
		try
		{
			Target t;
			if (picture && (!desc || (desc->ViewDimension == D3D12_RTV_DIMENSION_TEXTURE2D && desc->Texture2D.MipSlice == 0u)))
			{
				const auto d = picture->GetDesc();
				if (d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && d.SampleDesc.Count == 1u && d.DepthOrArraySize == 1u && d.MipLevels == 1u && d.Width >= 256u &&
					d.Height >= 128u && PictureFormat(d.Format) != DXGI_FORMAT_UNKNOWN)
					t = { picture, static_cast<uint32_t>(d.Width), d.Height, PictureFormat(d.Format) };
			}
			Everything().targets.Put(at.ptr, t);
		}
		catch (...)
		{
		}
	}

	void CopyTargets(ID3D12Device* device, D3D12_CPU_DESCRIPTOR_HANDLE to, D3D12_CPU_DESCRIPTOR_HANDLE from, UINT count)
	{
		const SIZE_T step = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
		auto& targets = Everything().targets;
		for (UINT i = 0u; i < count; ++i)
			targets.Put(to.ptr + i * step, targets.Get(from.ptr + i * step));
	}
	void STDMETHODCALLTYPE HookCopyMany(ID3D12Device* device, UINT toCount, const D3D12_CPU_DESCRIPTOR_HANDLE* to, const UINT* toSizes, UINT fromCount,
		const D3D12_CPU_DESCRIPTOR_HANDLE* from, const UINT* fromSizes, D3D12_DESCRIPTOR_HEAP_TYPE type)
	{
		Was<decltype(&HookCopyMany)>(device, CopyMany)(device, toCount, to, toSizes, fromCount, from, fromSizes, type);
		if (type != D3D12_DESCRIPTOR_HEAP_TYPE_RTV || !to || !from)
			return;
		try
		{
			const SIZE_T step = device->GetDescriptorHandleIncrementSize(type);
			UINT i = 0u, j = 0u, toAt = 0u, fromAt = 0u;
			while (i < toCount && j < fromCount)
			{
				const UINT toSize = toSizes ? toSizes[i] : 1u, fromSize = fromSizes ? fromSizes[j] : 1u, n = (std::min)(toSize - toAt, fromSize - fromAt);
				CopyTargets(device, { to[i].ptr + toAt * step }, { from[j].ptr + fromAt * step }, n);
				toAt += n;
				fromAt += n;
				if (toAt >= toSize) ++i, toAt = 0u;
				if (fromAt >= fromSize) ++j, fromAt = 0u;
			}
		}
		catch (...)
		{
		}
	}
	void STDMETHODCALLTYPE HookCopySimple(ID3D12Device* device, UINT count, D3D12_CPU_DESCRIPTOR_HANDLE to, D3D12_CPU_DESCRIPTOR_HANDLE from, D3D12_DESCRIPTOR_HEAP_TYPE type)
	{
		Was<decltype(&HookCopySimple)>(device, CopySimple)(device, count, to, from, type);
		if (type == D3D12_DESCRIPTOR_HEAP_TYPE_RTV)
			try { CopyTargets(device, to, from, count); } catch (...) {}
	}

	// ---- Recording ----------------------------------------------------------------------------------------------------------------------------

	// The list's, if it counts now
	Record* Recording(ID3D12GraphicsCommandList* list) noexcept
	{
		if (!Active())
			return nullptr;
		Record* const r = Everything().records.Of(list, false);
		return r && r->direct && !r->own ? r : nullptr;
	}

	struct Role { bool counts = false, wants = false; }; // what is done to the picture matters, and it is to be copied
	Role RoleOf(ID3D12Resource* picture, bool over) noexcept
	{
		All& all = Everything();
		const Id id = reinterpret_cast<Id>(picture);
		const uint32_t source = gSource.load(std::memory_order_relaxed);
		Guard guard(all.lock, true);
		const bool chained = all.order.Chained(id);
		if (source == kNoSource)
			return { chained, false };
		if (OverOnly(source))
			return { chained, chained && over };
		const bool side = all.order.Side(id, source - kSide);
		return { chained || side, side };
	}

#ifdef __ID3D12GraphicsCommandList7_INTERFACE_DEFINED__
	using NewBarrierFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList7*, UINT32, const D3D12_BARRIER_GROUP*);

	void Transit(ID3D12GraphicsCommandList* list, ID3D12Resource* picture, D3D12_BARRIER_SYNC syncBefore, D3D12_BARRIER_ACCESS before, D3D12_BARRIER_LAYOUT layoutBefore,
		D3D12_BARRIER_SYNC syncAfter, D3D12_BARRIER_ACCESS after, D3D12_BARRIER_LAYOUT layoutAfter)
	{
		D3D12_TEXTURE_BARRIER b{};
		b.SyncBefore = syncBefore;
		b.SyncAfter = syncAfter;
		b.AccessBefore = before;
		b.AccessAfter = after;
		b.LayoutBefore = layoutBefore;
		b.LayoutAfter = layoutAfter;
		b.pResource = picture;
		b.Subresources.IndexOrFirstMipLevel = 0xffffffffu;
		D3D12_BARRIER_GROUP g{};
		g.Type = D3D12_BARRIER_TYPE_TEXTURE;
		g.NumBarriers = 1u;
		g.pTextureBarriers = &b;
		reinterpret_cast<NewBarrierFn>(newerLists.Original(list, 0))(static_cast<ID3D12GraphicsCommandList7*>(list), 1u, &g);
	}
#endif

	// Copies picture into one of the mod's. Its number, 0: there's none free, or it can't be done here
	uint32_t Keep(ID3D12GraphicsCommandList* list, Record& r, ID3D12Resource* picture, D3D12_RESOURCE_STATES state)
	{
		if (r.inPass || r.copies >= Record::kCopies)
			return 0u;
		ComPtr<ID3D12Device> device;
		if (FAILED(list->GetDevice(IID_PPV_ARGS(&device))))
			return 0u;
		uint32_t copy = 0u;
		const ComPtr<ID3D12Resource> to = Everything().copies.Hand(device.Get(), copy);
		if (!to)
			return 0u;
		D3D12_TEXTURE_COPY_LOCATION target{ to.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {} }, source{ picture, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {} };
		const auto copyRegion = Was<CopyRegionFn>(list, CopyTextureRegion);
#ifdef __ID3D12GraphicsCommandList7_INTERFACE_DEFINED__
		if (gNewBarriers.load(std::memory_order_relaxed) && newerLists.Knows(list))
		{
			const bool drawn = state == D3D12_RESOURCE_STATE_RENDER_TARGET;
			const auto sync = drawn ? D3D12_BARRIER_SYNC_RENDER_TARGET : D3D12_BARRIER_SYNC_ALL_SHADING;
			const auto access = drawn ? D3D12_BARRIER_ACCESS_RENDER_TARGET : D3D12_BARRIER_ACCESS_UNORDERED_ACCESS;
			const auto layout = drawn ? D3D12_BARRIER_LAYOUT_RENDER_TARGET : D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS;
			Transit(list, picture, sync, access, layout, D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_SOURCE, D3D12_BARRIER_LAYOUT_COPY_SOURCE);
			copyRegion(list, &target, 0u, 0u, 0u, &source, nullptr);
			Transit(list, picture, D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_SOURCE, D3D12_BARRIER_LAYOUT_COPY_SOURCE, sync, access, layout);
		}
		else
#endif
		{
			const auto barrier = Was<BarrierFn>(list, ResourceBarrier);
			D3D12_RESOURCE_BARRIER b{};
			b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
			b.Transition = { picture, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, state, D3D12_RESOURCE_STATE_COPY_SOURCE };
			barrier(list, 1u, &b);
			copyRegion(list, &target, 0u, 0u, 0u, &source, nullptr);
			std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
			barrier(list, 1u, &b);
		}
		++r.copies;
		return copy;
	}

	void Touch(ID3D12GraphicsCommandList* list, Record& r, ID3D12Resource* picture, bool wants, Draw kind)
	{
		if (kind == Draw::Nothing)
			return;
		const bool over = kind == Draw::Interface || (kind == Draw::Wash && gSource.load(std::memory_order_relaxed) != kOverWash);
		Record::Touched* const t = r.Of(picture);
		if (over && t && !t->over && wants)
			if (const uint32_t copy = Keep(list, r, picture, D3D12_RESOURCE_STATE_RENDER_TARGET))
				r.Add(What::Kept, picture, copy);
		if (t && (over || kind == Draw::Scene))
			t->over = over;
		r.Add(kind == Draw::Scene ? What::Scene : kind == Draw::Wash ? What::Wash : What::Interface, picture);
	}

	void OnDraw(ID3D12GraphicsCommandList* list, Record& r, Call call) noexcept
	{
		try
		{
			call.hasDepth = r.hasDepth;
			const float w = static_cast<float>(r.width), h = static_cast<float>(r.height);
			call.whole = r.views && r.cuts && r.view.TopLeftX <= 0.01f && r.view.TopLeftY <= 0.01f && r.view.TopLeftX + r.view.Width >= w - 0.01f &&
				r.view.TopLeftY + r.view.Height >= h - 0.01f && r.cut.left <= 0 && r.cut.top <= 0 && r.cut.right >= static_cast<LONG>(r.width) &&
				r.cut.bottom >= static_cast<LONG>(r.height);
			Touch(list, r, r.target, r.wants, KindOf(FactsOf(r.pipeline), call));
		}
		catch (...)
		{
		}
	}

	// The picture is to be drawn into from here on
	void Bind(Record& r, D3D12_CPU_DESCRIPTOR_HANDLE at, bool depth)
	{
		r.target = nullptr;
		r.hasDepth = depth;
		const Target t = Everything().targets.Get(at.ptr);
		if (!t.picture || Packed(t.width, t.height, t.format) != gSize.load(std::memory_order_relaxed))
			return;
		const Role role = RoleOf(t.picture, true);
		if (!role.counts)
			return;
		r.target = t.picture;
		r.wants = role.wants;
		r.width = t.width;
		r.height = t.height;
	}

	// The picture's last writes are done, and the list goes on to something else with it
	void OnFinished(ID3D12GraphicsCommandList* list, Record& r, ID3D12Resource* picture, D3D12_RESOURCE_STATES state)
	{
		if (!picture || !Fits(picture->GetDesc()))
			return;
		const Role role = RoleOf(picture, false);
		Record::Touched* const t = r.Of(picture);
		if (state == D3D12_RESOURCE_STATE_UNORDERED_ACCESS)
		{
			r.Add(What::Scene, picture);
			if (t)
				t->over = false;
		}
		const uint32_t copy = role.wants && t && !t->over ? Keep(list, r, picture, state) : 0u;
		r.Add(What::Finished, picture, copy);
	}

	// The whole of one into another one
	void OnCopied(Record& r, ID3D12Resource* to, ID3D12Resource* from)
	{
		const auto d = to->GetDesc();
		if (!Fits(d))
			return;
		const auto f = from->GetDesc();
		if (Record::Touched* const t = r.Of(to))
			t->over = false;
		if (Fits(f))
			r.Add(What::Copied, to, 0u, from);
		else
			r.Add(What::Scene, to);
	}

	HRESULT STDMETHODCALLTYPE HookReset(ID3D12GraphicsCommandList* list, ID3D12CommandAllocator* allocator, ID3D12PipelineState* first)
	{
		const void* const caller = XEFG_RETURN_ADDRESS();
		const HRESULT r = Was<decltype(&HookReset)>(list, Reset)(list, allocator, first);
		if (SUCCEEDED(r))
			try
			{
				Record* const record = Everything().records.Of(list, true);
				record->direct = list->GetType() == D3D12_COMMAND_LIST_TYPE_DIRECT;
				record->Begin(first, Ours(caller));
			}
			catch (...)
			{
			}
		return r;
	}
	void STDMETHODCALLTYPE HookClearState(ID3D12GraphicsCommandList* list, ID3D12PipelineState* first)
	{
		Was<decltype(&HookClearState)>(list, ClearState)(list, first);
		if (Record* const r = Recording(list))
			r->Clear(first);
	}
	void STDMETHODCALLTYPE HookSetPipelineState(ID3D12GraphicsCommandList* list, ID3D12PipelineState* pipeline)
	{
		Was<decltype(&HookSetPipelineState)>(list, SetPipelineState)(list, pipeline);
		if (Record* const r = Recording(list))
			r->pipeline = pipeline;
	}
	void STDMETHODCALLTYPE HookSetViewports(ID3D12GraphicsCommandList* list, UINT count, const D3D12_VIEWPORT* views)
	{
		Was<decltype(&HookSetViewports)>(list, SetViewports)(list, count, views);
		if (Record* const r = Recording(list); r && (r->views = count && views))
			r->view = views[0];
	}
	void STDMETHODCALLTYPE HookSetScissorRects(ID3D12GraphicsCommandList* list, UINT count, const D3D12_RECT* cuts)
	{
		Was<decltype(&HookSetScissorRects)>(list, SetScissorRects)(list, count, cuts);
		if (Record* const r = Recording(list); r && (r->cuts = count && cuts))
			r->cut = cuts[0];
	}
	void STDMETHODCALLTYPE HookSetRenderTargets(ID3D12GraphicsCommandList* list, UINT count, const D3D12_CPU_DESCRIPTOR_HANDLE* at, BOOL oneRange,
		const D3D12_CPU_DESCRIPTOR_HANDLE* depth)
	{
		Was<decltype(&HookSetRenderTargets)>(list, SetRenderTargets)(list, count, at, oneRange, depth);
		if (Record* const r = Recording(list))
		{
			r->target = nullptr;
			if (count && at)
				try { Bind(*r, at[0], depth && depth->ptr); } catch (...) {}
		}
	}
	void STDMETHODCALLTYPE HookDrawInstanced(ID3D12GraphicsCommandList* list, UINT vertices, UINT instances, UINT first, UINT firstInstance)
	{
		if (Record* const r = Recording(list); r && r->target)
			OnDraw(list, *r, { vertices, instances });
		Was<decltype(&HookDrawInstanced)>(list, DrawInstanced)(list, vertices, instances, first, firstInstance);
	}
	void STDMETHODCALLTYPE HookDrawIndexedInstanced(ID3D12GraphicsCommandList* list, UINT indices, UINT instances, UINT first, INT base, UINT firstInstance)
	{
		if (Record* const r = Recording(list); r && r->target)
			OnDraw(list, *r, { indices, instances });
		Was<decltype(&HookDrawIndexedInstanced)>(list, DrawIndexedInstanced)(list, indices, instances, first, base, firstInstance);
	}
	void STDMETHODCALLTYPE HookExecuteIndirect(ID3D12GraphicsCommandList* list, ID3D12CommandSignature* signature, UINT most, ID3D12Resource* arguments, UINT64 at,
		ID3D12Resource* counts, UINT64 countAt)
	{
		if (Record* const r = Recording(list); r && r->target)
			OnDraw(list, *r, { 0u, 0u, true });
		Was<decltype(&HookExecuteIndirect)>(list, ExecuteIndirect)(list, signature, most, arguments, at, counts, countAt);
	}
	void STDMETHODCALLTYPE HookExecuteBundle(ID3D12GraphicsCommandList* list, ID3D12GraphicsCommandList* bundle)
	{
		Record* const r = Recording(list);
		if (r && r->target)
		{
			r->pipeline = nullptr; // a bundle brings its own, and leaves it
			OnDraw(list, *r, { 0u, 0u, true });
		}
		Was<decltype(&HookExecuteBundle)>(list, ExecuteBundle)(list, bundle);
		if (r)
			r->pipeline = nullptr;
	}
	void STDMETHODCALLTYPE HookClearRenderTarget(ID3D12GraphicsCommandList* list, D3D12_CPU_DESCRIPTOR_HANDLE at, const FLOAT color[4], UINT count, const D3D12_RECT* parts)
	{
		if (Record* const r = Recording(list); r && !count)
			try
			{
				const Target t = Everything().targets.Get(at.ptr);
				if (t.picture && Packed(t.width, t.height, t.format) == gSize.load(std::memory_order_relaxed) && RoleOf(t.picture, false).counts)
					Touch(list, *r, t.picture, false, Draw::Scene);
			}
			catch (...)
			{
			}
		Was<decltype(&HookClearRenderTarget)>(list, ClearRenderTarget)(list, at, color, count, parts);
	}
	void STDMETHODCALLTYPE HookCopyResource(ID3D12GraphicsCommandList* list, ID3D12Resource* to, ID3D12Resource* from)
	{
		Was<decltype(&HookCopyResource)>(list, CopyResource)(list, to, from);
		if (Record* const r = Recording(list); r && to && from)
			try { OnCopied(*r, to, from); } catch (...) {}
	}
	void STDMETHODCALLTYPE HookCopyTextureRegion(ID3D12GraphicsCommandList* list, const D3D12_TEXTURE_COPY_LOCATION* to, UINT x, UINT y, UINT z,
		const D3D12_TEXTURE_COPY_LOCATION* from, const D3D12_BOX* part)
	{
		Was<CopyRegionFn>(list, CopyTextureRegion)(list, to, x, y, z, from, part);
		if (x || y || z || !to || !from || to->Type != D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX || to->SubresourceIndex || !to->pResource || !from->pResource)
			return;
		if (Record* const r = Recording(list))
			try
			{
				const uint64_t size = gSize.load(std::memory_order_relaxed);
				const uint32_t w = static_cast<uint32_t>(size >> 32u), h = static_cast<uint32_t>(size >> 8u) & 0xffffffu;
				if (part && (part->left || part->top || part->right < w || part->bottom < h))
					return;
				if (from->Type == D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX)
					return from->SubresourceIndex ? void() : OnCopied(*r, to->pResource, from->pResource);
				if (from->PlacedFootprint.Footprint.Width >= w && from->PlacedFootprint.Footprint.Height >= h && Fits(to->pResource->GetDesc()))
				{
					if (Record::Touched* const t = r->Of(to->pResource))
						t->over = false;
					r->Add(What::Scene, to->pResource);
				}
			}
			catch (...)
			{
			}
	}
	void STDMETHODCALLTYPE HookResolveSubresource(ID3D12GraphicsCommandList* list, ID3D12Resource* to, UINT toAt, ID3D12Resource* from, UINT fromAt, DXGI_FORMAT format)
	{
		Was<decltype(&HookResolveSubresource)>(list, ResolveSubresource)(list, to, toAt, from, fromAt, format);
		if (Record* const r = Recording(list); r && to && !toAt)
			try
			{
				if (Fits(to->GetDesc()))
				{
					if (Record::Touched* const t = r->Of(to))
						t->over = false;
					r->Add(What::Scene, to);
				}
			}
			catch (...)
			{
			}
	}
	void STDMETHODCALLTYPE HookResourceBarrier(ID3D12GraphicsCommandList* list, UINT count, const D3D12_RESOURCE_BARRIER* barriers)
	{
		if (Record* const r = Recording(list); r && barriers && !r->inPass)
			try
			{
				for (UINT i = 0u; i < count; ++i)
				{
					const auto& b = barriers[i];
					if (b.Type != D3D12_RESOURCE_BARRIER_TYPE_TRANSITION || b.Flags & D3D12_RESOURCE_BARRIER_FLAG_END_ONLY || b.Transition.StateAfter == b.Transition.StateBefore)
						continue;
					if (b.Transition.StateBefore == D3D12_RESOURCE_STATE_RENDER_TARGET || b.Transition.StateBefore == D3D12_RESOURCE_STATE_UNORDERED_ACCESS)
						OnFinished(list, *r, b.Transition.pResource, b.Transition.StateBefore);
				}
			}
			catch (...)
			{
			}
		Was<BarrierFn>(list, ResourceBarrier)(list, count, barriers);
	}
#ifdef __ID3D12GraphicsCommandList7_INTERFACE_DEFINED__
	void STDMETHODCALLTYPE HookBarrier(ID3D12GraphicsCommandList7* list, UINT32 count, const D3D12_BARRIER_GROUP* groups)
	{
		if (Record* const r = Recording(list); r && groups && !r->inPass)
			try
			{
				for (UINT32 i = 0u; i < count; ++i)
					for (UINT32 j = 0u; groups[i].Type == D3D12_BARRIER_TYPE_TEXTURE && j < groups[i].NumBarriers; ++j)
					{
						const auto& b = groups[i].pTextureBarriers[j];
						const bool drawn = b.LayoutBefore == D3D12_BARRIER_LAYOUT_RENDER_TARGET, written = b.LayoutBefore == D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS ||
							b.LayoutBefore == D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS;
						if (!b.pResource || b.LayoutBefore == b.LayoutAfter || b.SyncBefore == D3D12_BARRIER_SYNC_SPLIT || !(drawn || written))
							continue;
						if (!gNewBarriers.load(std::memory_order_relaxed) && Fits(b.pResource->GetDesc()))
							gNewBarriers.store(true, std::memory_order_relaxed);
						if (b.LayoutBefore != D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS)
							OnFinished(list, *r, b.pResource, drawn ? D3D12_RESOURCE_STATE_RENDER_TARGET : D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
					}
			}
			catch (...)
			{
			}
		reinterpret_cast<NewBarrierFn>(newerLists.Original(list, 0))(list, count, groups);
	}
#endif
	void STDMETHODCALLTYPE HookBeginRenderPass(ID3D12GraphicsCommandList4* list, UINT count, const D3D12_RENDER_PASS_RENDER_TARGET_DESC* targets,
		const D3D12_RENDER_PASS_DEPTH_STENCIL_DESC* depth, D3D12_RENDER_PASS_FLAGS flags)
	{
		Record* const r = Recording(list);
		if (r)
		{
			r->target = nullptr;
			if (count && targets)
				try
				{
					Bind(*r, targets[0].cpuDescriptor, depth != nullptr);
					if (r->target && targets[0].BeginningAccess.Type != D3D12_RENDER_PASS_BEGINNING_ACCESS_TYPE_PRESERVE)
						Touch(list, *r, r->target, false, Draw::Scene);
					// Nothing can be copied in the pass, so that is done before one that may be the interface's. If it has the scene in it, the copy is dropped
					else if (Record::Touched* const t = r->target && r->wants ? r->Of(r->target) : nullptr; t && !t->over)
						if (const uint32_t copy = Keep(list, *r, r->target, D3D12_RESOURCE_STATE_RENDER_TARGET))
							r->Add(What::Kept, r->target, copy);
				}
				catch (...)
				{
				}
			r->inPass = true;
		}
		Was<decltype(&HookBeginRenderPass)>(list, BeginRenderPass)(list, count, targets, depth, flags);
	}
	void STDMETHODCALLTYPE HookEndRenderPass(ID3D12GraphicsCommandList4* list)
	{
		Was<decltype(&HookEndRenderPass)>(list, EndRenderPass)(list);
		if (Record* const r = Everything().records.Of(list, false))
		{
			r->inPass = false;
			r->target = nullptr;
		}
	}

	// ---- Hooking ------------------------------------------------------------------------------------------------------------------------------

	bool HookList(ID3D12GraphicsCommandList* list)
	{
		static const VtableHooks::Classes<ListMethods>::Hooks hooks{
			{ ListSlots[Reset], reinterpret_cast<void*>(&HookReset) }, { ListSlots[ClearState], reinterpret_cast<void*>(&HookClearState) },
			{ ListSlots[DrawInstanced], reinterpret_cast<void*>(&HookDrawInstanced) }, { ListSlots[DrawIndexedInstanced], reinterpret_cast<void*>(&HookDrawIndexedInstanced) },
			{ ListSlots[CopyTextureRegion], reinterpret_cast<void*>(&HookCopyTextureRegion) }, { ListSlots[CopyResource], reinterpret_cast<void*>(&HookCopyResource) },
			{ ListSlots[ResolveSubresource], reinterpret_cast<void*>(&HookResolveSubresource) }, { ListSlots[SetViewports], reinterpret_cast<void*>(&HookSetViewports) },
			{ ListSlots[SetScissorRects], reinterpret_cast<void*>(&HookSetScissorRects) }, { ListSlots[SetPipelineState], reinterpret_cast<void*>(&HookSetPipelineState) },
			{ ListSlots[ResourceBarrier], reinterpret_cast<void*>(&HookResourceBarrier) }, { ListSlots[ExecuteBundle], reinterpret_cast<void*>(&HookExecuteBundle) },
			{ ListSlots[SetRenderTargets], reinterpret_cast<void*>(&HookSetRenderTargets) }, { ListSlots[ClearRenderTarget], reinterpret_cast<void*>(&HookClearRenderTarget) },
			{ ListSlots[ExecuteIndirect], reinterpret_cast<void*>(&HookExecuteIndirect) }, { ListSlots[BeginRenderPass], reinterpret_cast<void*>(&HookBeginRenderPass) },
			{ ListSlots[EndRenderPass], reinterpret_cast<void*>(&HookEndRenderPass) } };
		ComPtr<ID3D12GraphicsCommandList4> passes;
		if (FAILED(list->QueryInterface(IID_PPV_ARGS(&passes))) || !lists.Hook(list, hooks))
			return false;
#ifdef __ID3D12GraphicsCommandList7_INTERFACE_DEFINED__
		static const VtableHooks::Classes<1>::Hooks newer{ { SlotBarrier, reinterpret_cast<void*>(&HookBarrier) } };
		ComPtr<ID3D12GraphicsCommandList7> layouts;
		if (SUCCEEDED(list->QueryInterface(IID_PPV_ARGS(&layouts))))
			newerLists.Hook(list, newer);
#endif
		return true;
	}
	void OnList(void* made, ID3D12PipelineState* first, bool ours) noexcept
	{
		try
		{
			ComPtr<ID3D12GraphicsCommandList> list;
			if (FAILED(static_cast<IUnknown*>(made)->QueryInterface(IID_PPV_ARGS(&list))) || !HookList(list.Get()))
				return;
			Record* const r = Everything().records.Of(list.Get(), true);
			r->direct = list->GetType() == D3D12_COMMAND_LIST_TYPE_DIRECT;
			r->Begin(first, ours);
		}
		catch (...)
		{
		}
	}
	HRESULT STDMETHODCALLTYPE HookMakeList(ID3D12Device* device, UINT nodes, D3D12_COMMAND_LIST_TYPE type, ID3D12CommandAllocator* allocator, ID3D12PipelineState* first, REFIID iid,
		void** out)
	{
		const void* const caller = XEFG_RETURN_ADDRESS();
		const HRESULT r = Was<decltype(&HookMakeList)>(device, MakeList)(device, nodes, type, allocator, first, iid, out);
		if (SUCCEEDED(r) && out && *out && type == D3D12_COMMAND_LIST_TYPE_DIRECT)
			OnList(*out, first, Ours(caller));
		return r;
	}
	HRESULT STDMETHODCALLTYPE HookMakeClosedList(ID3D12Device4* device, UINT nodes, D3D12_COMMAND_LIST_TYPE type, D3D12_COMMAND_LIST_FLAGS flags, REFIID iid, void** out)
	{
		const void* const caller = XEFG_RETURN_ADDRESS();
		const HRESULT r = Was<decltype(&HookMakeClosedList)>(device, MakeClosedList)(device, nodes, type, flags, iid, out);
		if (SUCCEEDED(r) && out && *out && type == D3D12_COMMAND_LIST_TYPE_DIRECT)
			OnList(*out, nullptr, Ours(caller));
		return r;
	}

	void OnExecute(ID3D12CommandQueue* queue, UINT count, ID3D12CommandList* const* submitted) noexcept
	{
		if (!Active() || !queue || queue->GetDesc().Type != D3D12_COMMAND_LIST_TYPE_DIRECT)
			return;
		try
		{
			All& all = Everything();
			for (UINT i = 0u; i < count; ++i)
			{
				Record* const r = submitted[i] ? all.records.Of(submitted[i], false) : nullptr;
				if (r)
				{
					Guard guard(all.lock, false);
					for (const Note& n : r->notes)
						// One that is handed in twice may have copies that went to others since
						if (!n.copy || all.copies.Has(n.copy))
							all.order.Put(n);
				}
				// It was made before the hooks were there. From its next time on it counts
				else if (ComPtr<ID3D12GraphicsCommandList> list; submitted[i] && SUCCEEDED(submitted[i]->QueryInterface(IID_PPV_ARGS(&list))) && !lists.Knows(list.Get()))
					HookList(list.Get());
			}
		}
		catch (...)
		{
		}
	}

	bool HookAll(ID3D12Device* device)
	{
		static const VtableHooks::Classes<DeviceMethods>::Hooks hooks{
			{ DeviceSlots[MakeGraphics], reinterpret_cast<void*>(&HookMakeGraphics) }, { DeviceSlots[MakeList], reinterpret_cast<void*>(&HookMakeList) },
			{ DeviceSlots[MakeTarget], reinterpret_cast<void*>(&HookMakeTarget) }, { DeviceSlots[CopyMany], reinterpret_cast<void*>(&HookCopyMany) },
			{ DeviceSlots[CopySimple], reinterpret_cast<void*>(&HookCopySimple) }, { DeviceSlots[MakeStream], reinterpret_cast<void*>(&HookMakeStream) },
			{ DeviceSlots[MakeClosedList], reinterpret_cast<void*>(&HookMakeClosedList) } };
		ComPtr<ID3D12Device4> newer;
		if (FAILED(device->QueryInterface(IID_PPV_ARGS(&newer))))
			return false;
		// Lists that there are already: most share their class with this one
		ComPtr<ID3D12CommandAllocator> allocator;
		ComPtr<ID3D12GraphicsCommandList> list;
		ComPtr<ID3D12CommandQueue> queue;
		D3D12_COMMAND_QUEUE_DESC q{};
		q.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
		if (FAILED(device->CreateCommandQueue(&q, IID_PPV_ARGS(&queue))) || FAILED(device->CreateCommandAllocator(q.Type, IID_PPV_ARGS(&allocator))) ||
			FAILED(device->CreateCommandList(0u, q.Type, allocator.Get(), nullptr, IID_PPV_ARGS(&list))))
			return false;
		list->Close();
		return QueueHooks::ObserveExecute(queue.Get(), &OnExecute) && HookList(list.Get()) && devices.Hook(device, hooks);
	}

	std::atomic<int> gState{ static_cast<int>(State::Waiting) };
	std::atomic<uint32_t> gFoundBy{ 0u };
} // namespace

namespace find_hudless
{
	bool Wanted() noexcept { return Plugin::options.findHudless.load(std::memory_order_relaxed); }
	uint32_t SourceNow() noexcept { return gSource.load(std::memory_order_relaxed); }
	bool Ours(const void* code) noexcept
	{
		static const auto range = []() noexcept {
			std::pair<uintptr_t, uintptr_t> r{};
			HMODULE module = nullptr;
			if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, reinterpret_cast<LPCWSTR>(&Ours), &module) && module)
			{
				const auto base = reinterpret_cast<uintptr_t>(module);
				const auto* const dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
				r = { base, base + reinterpret_cast<const IMAGE_NT_HEADERS*>(base + static_cast<uintptr_t>(dos->e_lfanew))->OptionalHeader.SizeOfImage };
			}
			return r;
		}();
		const auto at = reinterpret_cast<uintptr_t>(code);
		return at >= range.first && at < range.second;
	}

	void Say(State state, uint32_t source) noexcept
	{
		gFoundBy.store(source, std::memory_order_relaxed);
		gState.store(static_cast<int>(state), std::memory_order_relaxed);
	}

	void Tell(bool found, uint32_t source)
	{
		if (found)
			Log::Info("The picture without HUD is found: {}", source == kOver ? "what is shown, from before the HUD is drawn over it" :
				source == kOverWash ? "what is shown, from before the HUD and after what goes over the whole picture" :
				std::format("the picture that the game finished {} before the shown one", source - kSide + 1u));
		else
			Log::Info("The picture without HUD isn't what it was, so it's looked for again");
	}

	std::string Says()
	{
		switch (static_cast<State>(gState.load(std::memory_order_relaxed)))
		{
		case State::Given: return "not needed: the game gives one";
		case State::Looking: return "looking for it";
		case State::Found:
			return gFoundBy.load(std::memory_order_relaxed) < kSide ? "found: from before the HUD is drawn over it" : "found: a picture that the game finished before the shown one";
		case State::Covered: return "found: not used while something covers the scene";
		case State::NotFound: return "not found, it looks again now and then";
		case State::NotHere: return "not possible here";
		case State::NextStart: return "from the game's next start";
		default: return "waiting for the game's frames";
		}
	}

	void Watch(ID3D12Device* device) noexcept
	{
		if (!device || !Wanted())
			return;
		try
		{
			All& all = Everything();
			std::scoped_lock guard(all.watching);
			if (all.watched == device)
				return;
			all.watched = device;
			all.tooOld = !HookAll(device);
			if (all.tooOld)
				Log::Warn("The picture without HUD can't be looked for: this Direct3D 12 is too old, or another mod is in the way");
			else
				Log::Info("The picture without HUD is looked for in what the game draws, where the game gives none");
		}
		catch (...)
		{
		}
	}

	void NotNeeded(bool given) noexcept
	{
		if (!gSize.exchange(0u, std::memory_order_relaxed) && !given)
			return;
		gSource.store(kNoSource, std::memory_order_relaxed);
		Say(given ? State::Given : State::Waiting);
	}

	void Skip(ID3D12GraphicsCommandList* list) noexcept
	{
		if (!list || !Active())
			return;
		if (Record* const r = Everything().records.Of(list, false))
			r->own = true;
	}

	ID3D12Resource* Find(ID3D12Device* device, ID3D12Resource* shown) noexcept
	{
		if (!Wanted() || !device || !shown)
		{
			NotNeeded(false);
			return nullptr;
		}
		try
		{
			Watch(device);
			All& all = Everything();
			Guard guard(all.lock, false);
			const auto d = shown->GetDesc();
			const DXGI_FORMAT format = PictureFormat(d.Format);
			if (all.tooOld || all.comparison.Failed() || format == DXGI_FORMAT_UNKNOWN || d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || d.SampleDesc.Count != 1u ||
				d.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE)
			{
				gSize.store(0u, std::memory_order_relaxed);
				Say(State::NotHere);
				return nullptr;
			}
			const auto width = static_cast<uint32_t>(d.Width), height = d.Height;
			if (all.device.Get() != device || all.width != width || all.height != height || all.format != format)
			{
				if (all.device.Get() != device)
					all.comparison.Reset();
				all.device = device;
				all.width = width;
				all.height = height;
				all.format = format;
				all.order.Clear();
				all.trial.Clear();
				all.copies.Size(width, height, format);
				all.judged = {};
			}

			const bool sure = all.trial.Sure();
			all.comparison.Collect([&](const Comparison::Result& r) { all.trial.Compared(r.counts, r.frame, r.source); });
			if (all.trial.Sure() != sure && all.toldTimes++ < 12u)
				Tell(!sure, all.trial.Source());

			const Id id = reinterpret_cast<Id>(shown);
			const uint32_t source = all.trial.Source();
			ID3D12Resource* picture = nullptr;
			ID3D12Resource* shared = nullptr;
			if (!all.trial.Rests())
				picture = all.copies.Use(all.order.Copy(id, source));
			// The game may draw with that, and OptiScaler shows it with Direct3D 12. Then it's looked for from the beginning
			if (!picture && ++all.without == 30u && d3d11::Watch())
				all.trial.Clear();
			// It is told of each frame, whatever comes of it. Once one is believed, it isn't taken for what the other one of the two has
			const auto kept = d3d11::Find(device, width, height, format, source);
			if (all.trial.Sure() && all.eleven)
				picture = nullptr;
			if (kept.picture && !picture && !all.trial.Rests() && (!all.trial.Sure() || all.eleven))
				if (uint32_t copy = 0u; const auto to = all.copies.Hand(device, copy))
				{
					picture = to.Get();
					shared = kept.picture;
				}
			if (picture && !all.trial.Sure())
				all.eleven = shared != nullptr;
			all.order.Shown(id);
			all.copies.Shown();
			all.trial.Shown(picture != nullptr);
			all.judged = { picture, shared, source };
			if (!picture)
				all.comparison.Skipped();

			gSize.store(Packed(width, height, format), std::memory_order_relaxed);
			gSource.store(all.trial.Rests() ? kNoSource : all.trial.Source(), std::memory_order_relaxed);
			gUntil.store(GetTickCount64() + find_hudless::kFollowsMs, std::memory_order_relaxed);
			const bool found = all.trial.Sure() && !all.trial.Doubts();
			Say(found ? State::Found : all.trial.Sure() ? State::Covered : all.trial.Rounds() ? State::NotFound : State::Looking, all.trial.Source());
			return found ? picture : nullptr;
		}
		catch (...)
		{
			return nullptr;
		}
	}

	bool Judge(ID3D12GraphicsCommandList* list, ID3D12Resource* shown, D3D12_RESOURCE_STATES state) noexcept
	{
		if (!list || !shown || !gSize.load(std::memory_order_relaxed))
			return false;
		try
		{
			All& all = Everything();
			Guard guard(all.lock, false);
			const auto judged = std::exchange(all.judged, {});
			if (!judged.picture || !all.device || !Fits(shown->GetDesc()))
				return false;
			Skip(list);
			constexpr auto read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
			if (judged.shared)
			{
				Transit(list, judged.shared, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE);
				list->CopyResource(judged.picture, judged.shared);
				Transit(list, judged.shared, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
			}
			Transit(list, judged.picture, D3D12_RESOURCE_STATE_COPY_DEST, read);
			Transit(list, shown, state, read);
			const bool recorded = all.comparison.Record(all.device.Get(), list, judged.picture, shown, all.format, judged.source);
			Transit(list, shown, read, state);
			Transit(list, judged.picture, read, D3D12_RESOURCE_STATE_COPY_DEST);
			if (!recorded)
				Log::Warn("The picture without HUD can't be looked for: what compares it couldn't be created");
			return recorded;
		}
		catch (...)
		{
			return false;
		}
	}
} // namespace find_hudless
