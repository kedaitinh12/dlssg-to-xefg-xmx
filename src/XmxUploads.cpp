// SPDX-License-Identifier: GPL-3.0-or-later
// Ported from upstream dlssg-to-xefg (src/XmxUploads.cpp and src/BarrierHook.cpp, FakeMichau, GPL-3.0), see NOTICE.md.
#include "XmxUploads.h"
#include "Log.h"
#include "VtableHooks.h"

#include <Windows.h>

#include <algorithm>
#include <atomic>
#include <format>
#include <utility>
#include <vector>

using namespace XmxUploads;

namespace
{
	constexpr UINT64 SlotSize = 256;

	// What XeFG says the constants' buffers are in outside of a copy
	constexpr auto ShaderRead = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;

	// What that is corrected to. Intel's driver only invalidates the constant cache for a barrier that names
	// VERTEX_AND_CONSTANT_BUFFER. D3D12 has no such transition on compute lists, there it's COMMON, which a buffer is
	// promoted from by the read
	D3D12_RESOURCE_STATES ConstantRead(ID3D12GraphicsCommandList* list)
	{
		return list->GetType() == D3D12_COMMAND_LIST_TYPE_DIRECT ? ShaderRead | D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER
			: D3D12_RESOURCE_STATE_COMMON;
	}

	using CreateCbvFn = void(STDMETHODCALLTYPE*)(ID3D12Device*, const D3D12_CONSTANT_BUFFER_VIEW_DESC*,
		D3D12_CPU_DESCRIPTOR_HANDLE);
	using CopyBufferFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, ID3D12Resource*, UINT64, ID3D12Resource*,
		UINT64, UINT64);

	using BarrierFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, UINT, const D3D12_RESOURCE_BARRIER*);

	// Vtable slots: ID3D12Device's CreateConstantBufferView, ID3D12GraphicsCommandList's CopyBufferRegion and ResourceBarrier
	constexpr size_t SlotCreateCbv = 17, SlotCopyBuffer = 15, SlotBarrier = 26;

	VtableHooks::Classes<1> devices;
	VtableHooks::Classes<2> lists;

	CreateCbvFn createCbv(ID3D12Device* device) { return reinterpret_cast<CreateCbvFn>(devices.Original(device, 0)); }
	CopyBufferFn copyBuffer(ID3D12GraphicsCommandList* list) { return reinterpret_cast<CopyBufferFn>(lists.Original(list, 0)); }
	BarrierFn barrier(ID3D12GraphicsCommandList* list) { return reinterpret_cast<BarrierFn>(lists.Original(list, 1)); }

	// The buffer whose state barrier changes around a copy of constants. XeFG copies into nothing else in Execute
	ID3D12Resource* CopiedBuffer(const D3D12_RESOURCE_BARRIER& barrier, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after)
	{
		const auto& transition = barrier.Transition;
		return barrier.Type == D3D12_RESOURCE_BARRIER_TYPE_TRANSITION && transition.StateBefore == before &&
			transition.StateAfter == after && transition.pResource &&
			transition.pResource->GetDesc().Dimension == D3D12_RESOURCE_DIMENSION_BUFFER ? transition.pResource : nullptr;
	}

	ID3D12Resource* BeforeCopy(const D3D12_RESOURCE_BARRIER& b) { return CopiedBuffer(b, ShaderRead, D3D12_RESOURCE_STATE_COPY_DEST); }
	ID3D12Resource* AfterCopy(const D3D12_RESOURCE_BARRIER& b) { return CopiedBuffer(b, D3D12_RESOURCE_STATE_COPY_DEST, ShaderRead); }

	bool InUploadHeap(ID3D12Resource* resource)
	{
		D3D12_HEAP_PROPERTIES heap{};
		return SUCCEEDED(resource->GetHeapProperties(&heap, nullptr)) && heap.Type == D3D12_HEAP_TYPE_UPLOAD;
	}
} // namespace

// The Execute under way on this thread. XeFG's order is CBV of the new slot, barrier, copy, barrier (1.3.1 and 1.3.4)
struct XmxUploads::Recorder
{
	Context* context = nullptr;
	ID3D12Device* device = nullptr;
	ID3D12GraphicsCommandList* list = nullptr;

	// The last CBV, as XeFG wrote it
	D3D12_CONSTANT_BUFFER_VIEW_DESC view{};
	D3D12_CPU_DESCRIPTOR_HANDLE descriptor{};

	D3D12_RESOURCE_BARRIER held{}; // the barrier in front of a copy that may be redirected, until the copy tells
	bool holding = false;
	ID3D12Resource* redirected = nullptr; // the barrier after its copy is still to come, and left out too
	ID3D12Resource* correct = nullptr;    // the buffer whose copy comes between corrected barriers

	void WriteView(D3D12_GPU_VIRTUAL_ADDRESS address) const
	{
		const D3D12_CONSTANT_BUFFER_VIEW_DESC desc{ address, view.SizeInBytes };
		createCbv(device)(device, &desc, descriptor);
	}

	void View(const D3D12_CONSTANT_BUFFER_VIEW_DESC& desc, D3D12_CPU_DESCRIPTOR_HANDLE handle)
	{
		view = desc;
		descriptor = handle;
		const auto slot = context->slots.find(desc.BufferLocation);
		WriteView(slot == context->slots.end() ? desc.BufferLocation : slot->second);
	}

	void Record(UINT count, const D3D12_RESOURCE_BARRIER* barriers)
	{
		const auto copy = [](const D3D12_RESOURCE_BARRIER& b) { return BeforeCopy(b) || AfterCopy(b); };
		if (std::none_of(barriers, barriers + count, copy))
			return barrier(list)(list, count, barriers);

		const auto read = ConstantRead(list);
		std::vector<D3D12_RESOURCE_BARRIER> corrected(barriers, barriers + count);
		for (auto& b : corrected)
		{
			if (const auto buffer = BeforeCopy(b))
				b.Transition.StateBefore = read, correct = buffer;
			else if (AfterCopy(b))
				b.Transition.StateAfter = read;
		}
		barrier(list)(list, count, corrected.data());
	}

	void Flush()
	{
		if (std::exchange(holding, false))
			Record(1, &held);
	}

	void Barriers(UINT count, const D3D12_RESOURCE_BARRIER* barriers)
	{
		Flush();

		if (count == 1 && redirected && AfterCopy(*barriers) == redirected)
		{
			redirected = nullptr;
			return;
		}

		if (const auto buffer = count == 1 && context->mode >= Mode::Redirect ? BeforeCopy(*barriers) : nullptr;
			buffer && descriptor.ptr && view.BufferLocation - buffer->GetGPUVirtualAddress() < buffer->GetDesc().Width)
		{
			held = *barriers;
			holding = true;
			return;
		}

		Record(count, barriers);
	}

	void Probe()
	{
		if (context->mode != Mode::Probe || !context->probeSource || !context->probeDestination)
			return;

		D3D12_RESOURCE_BARRIER b{ D3D12_RESOURCE_BARRIER_TYPE_TRANSITION };
		b.Transition = { context->probeDestination.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, ConstantRead(list),
			D3D12_RESOURCE_STATE_COPY_DEST };
		barrier(list)(list, 1, &b);
		copyBuffer(list)(list, context->probeDestination.Get(), 0, context->probeSource.Get(), 0, SlotSize);
		std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
		barrier(list)(list, 1, &b);
		context->counts.probes++;
	}

	// The copy is the one of the constants the last CBV is for, and the CBV can read them where they come from
	bool Redirect(ID3D12Resource* destination, UINT64 destinationOffset, ID3D12Resource* source, UINT64 sourceOffset, UINT64 size)
	{
		if (!holding || held.Transition.pResource != destination || !source || size > SlotSize ||
			view.BufferLocation != destination->GetGPUVirtualAddress() + destinationOffset || view.SizeInBytes > SlotSize ||
			size > view.SizeInBytes || sourceOffset % D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT != 0 || !InUploadHeap(source))
			return false;

		const auto desc = source->GetDesc();
		const auto address = source->GetGPUVirtualAddress();
		if (desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER || !address || sourceOffset + view.SizeInBytes > desc.Width)
			return false;

		const auto [changed, added] = context->changed.try_emplace(destination, context->set);
		if (!added && changed->second != Context::Never && changed->second == context->set)
		{
			Log::Warn("XMX constant uploads: a buffer changed twice in one set, it keeps XeFG's copies from now on");
			changed->second = Context::Never;
		}
		if (changed->second == Context::Never)
			return false;

		changed->second = context->set;
		context->slots[view.BufferLocation] = address + sourceOffset;
		WriteView(address + sourceOffset);
		return true;
	}

	void Copy(ID3D12Resource* destination, UINT64 destinationOffset, ID3D12Resource* source, UINT64 sourceOffset, UINT64 size)
	{
		if (context->mode >= Mode::Redirect && destination)
		{
			if (Redirect(destination, destinationOffset, source, sourceOffset, size))
			{
				holding = false;
				redirected = destination;
				context->counts.redirected++;
				Probe();
				return;
			}

			// The slot's own memory gets the constants, a CBV that was redirected for the slot's last ones goes back to it
			const auto slot = destination->GetGPUVirtualAddress() + destinationOffset;
			if (context->slots.erase(slot) && descriptor.ptr && view.BufferLocation == slot)
				WriteView(slot);
		}

		Flush();
		(correct && correct == destination ? context->counts.corrected : context->counts.passed)++;
		copyBuffer(list)(list, destination, destinationOffset, source, sourceOffset, size);
	}
};

namespace
{
	thread_local Recorder* recorder = nullptr;

	// Hands the recorder a call. The methods it calls itself, and what other mods' hooks behind them do with the list or
	// the device, pass through
	template <class F> void Handle(F&& f)
	{
		Recorder* const r = std::exchange(recorder, nullptr);
		f(*r);
		recorder = r;
	}

	// The hooks run for everyone's lists and devices of the class. Unless an Execute of this dll is under way with them on
	// this thread they only tail call the original, so hooks behind them see their caller's return address and no frame of
	// the dll's. The rest is in functions of its own, which keep the hooks free of anything needing a frame

	__declspec(noinline) void CbvSeen(const D3D12_CONSTANT_BUFFER_VIEW_DESC& desc, D3D12_CPU_DESCRIPTOR_HANDLE handle)
	{
		Handle([&](Recorder& r) { r.View(desc, handle); });
	}

	void STDMETHODCALLTYPE HookCreateCbv(ID3D12Device* device, const D3D12_CONSTANT_BUFFER_VIEW_DESC* desc,
		D3D12_CPU_DESCRIPTOR_HANDLE handle)
	{
		if (recorder && desc && recorder->device == device)
			return CbvSeen(*desc, handle);
		return createCbv(device)(device, desc, handle);
	}

	__declspec(noinline) void CopySeen(ID3D12Resource* destination, UINT64 destinationOffset, ID3D12Resource* source,
		UINT64 sourceOffset, UINT64 size)
	{
		Handle([&](Recorder& r) { r.Copy(destination, destinationOffset, source, sourceOffset, size); });
	}

	void STDMETHODCALLTYPE HookCopyBuffer(ID3D12GraphicsCommandList* list, ID3D12Resource* destination,
		UINT64 destinationOffset, ID3D12Resource* source, UINT64 sourceOffset, UINT64 size)
	{
		if (recorder && recorder->list == list)
			return CopySeen(destination, destinationOffset, source, sourceOffset, size);
		return copyBuffer(list)(list, destination, destinationOffset, source, sourceOffset, size);
	}

	__declspec(noinline) void BarriersSeen(UINT count, const D3D12_RESOURCE_BARRIER* barriers)
	{
		Handle([&](Recorder& r) { r.Barriers(count, barriers); });
	}

	void STDMETHODCALLTYPE HookBarrier(ID3D12GraphicsCommandList* list, UINT count, const D3D12_RESOURCE_BARRIER* barriers)
	{
		if (recorder && recorder->list == list && barriers)
			return BarriersSeen(count, barriers);
		return barrier(list)(list, count, barriers);
	}

	bool HookDevice(ID3D12Device* device)
	{
		static const VtableHooks::Classes<1>::Hooks hooks{ { SlotCreateCbv, reinterpret_cast<void*>(&HookCreateCbv) } };
		return devices.Hook(device, hooks);
	}

	// Both or neither: without the copies the barriers around them must not be held back
	bool HookList(ID3D12GraphicsCommandList* list)
	{
		static const VtableHooks::Classes<2>::Hooks hooks{ { SlotCopyBuffer, reinterpret_cast<void*>(&HookCopyBuffer) },
			{ SlotBarrier, reinterpret_cast<void*>(&HookBarrier) } };
		return lists.Hook(list, hooks);
	}
} // namespace

Mode XmxUploads::ModeOf(int32_t setting) noexcept
{
	static const int32_t environment = []
		{
			for (const char* name : { "XEFG_XMX_UPLOADS", "DLSSG_TO_XEFG_XMX_UPLOADS" })
			{
				char value[8]{};
				if (GetEnvironmentVariableA(name, value, sizeof(value)) == 1 && value[0] >= '0' && value[0] <= '3')
					return value[0] - '0';
			}
			return -1;
		}();
	const int32_t mode = environment >= 0 ? environment : setting;
	return mode >= 0 && mode <= 3 ? static_cast<Mode>(mode) : Mode::Redirect;
}

const char* XmxUploads::Name(Mode mode)
{
	switch (mode)
	{
	case Mode::States: return "copied by XeFG, corrected states";
	case Mode::Redirect: return "read from the upload buffer, no copies";
	case Mode::Probe: return "read from the upload buffer, test copies beside them";
	default: return "copied by XeFG";
	}
}

void Context::BeginSet()
{
	set++;
	counts = {};
}

void Context::EndSet(uint32_t frameCount)
{
	if (frameCount == loggedFrames || mode == Mode::XeFG)
		return;

	Log::Info("XMX constant uploads, {} with {} generated: {} redirected, {} copied with corrected states, {} as XeFG "
		"does{}", loggedFrames ? "first frames" : "the context's first frames", frameCount, counts.redirected,
		counts.corrected, counts.passed, mode == Mode::Probe ? std::format(", {} test copies", counts.probes) : "");
	loggedFrames = frameCount;
}

Scope::Scope(Context* context, ID3D12GraphicsCommandList* list, const xefgd_exec_params_t& params) : context(context)
{
	if (!context || !list)
		return;

	lock = std::unique_lock(context->busy);
	if (params.firstFrameIndex == 0)
		context->BeginSet();
	const uint32_t frames = params.numInterpolatedFrames;
	if (!params.frameCount || params.firstFrameIndex + params.frameCount >= frames)
		last = frames;

	if (const auto type = list->GetType(); type != std::exchange(context->listType, (int32_t)type))
		Log::Info("XMX network: records into a {} list", type == D3D12_COMMAND_LIST_TYPE_DIRECT ? "direct"
			: type == D3D12_COMMAND_LIST_TYPE_COMPUTE ? "compute" : std::format("type {}", (int32_t)type));

	if (context->mode == Mode::XeFG)
		return;

	// Without its hooks a list gets XeFG's copies. CBVs of slots redirected before are still right: XeFG has written the
	// upload buffer whatever happens to the copy
	const bool device = HookDevice(context->device), recorded = HookList(list);
	if (!device || !recorded)
	{
		static const bool logged = (Log::Warn("XMX constant uploads: too many command list or device classes, XeFG copies"), true);
		(void)logged;
	}
	if (!device)
		return;

	static thread_local Recorder r;
	r = Recorder{ context, context->device, list };

	if (context->mode == Mode::Probe && recorded)
	{
		const auto create = [device = context->device](D3D12_HEAP_TYPE type, D3D12_RESOURCE_STATES state, auto& buffer)
			{
				const D3D12_HEAP_PROPERTIES heap{ type };
				const D3D12_RESOURCE_DESC desc{ D3D12_RESOURCE_DIMENSION_BUFFER, 0, SlotSize, 1, 1, 1, DXGI_FORMAT_UNKNOWN,
					{ 1, 0 }, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_RESOURCE_FLAG_NONE };
				if (!buffer)
					device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, nullptr, IID_PPV_ARGS(&buffer));
			};
		create(D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, context->probeSource);
		create(D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, context->probeDestination);
		r.Probe();
	}

	recorder = &r;
}

Scope::~Scope()
{
	if (recorder)
		Handle([](Recorder& r) { r.Flush(); });
	recorder = nullptr;
	if (lock && last)
		context->EndSet(last);
}
