// SPDX-License-Identifier: GPL-3.0-or-later
// Ported from upstream dlssg-to-xefg (src/NetworkPort.cpp: BeginCm and what goes with it, commit 39dcd73, FakeMichau, GPL-3.0), see NOTICE.md.
#include "XmxPasses.h"
#include "../Log.h"
#include "../VtableHooks.h"
#include "../MfgPort/XeFGSplatPadded.h"
#include "../MfgPort/XeFGSplatPaddedInverted.h"
#include "XeFGFlowScale.h"
#include "XeFGSplatPaddedCm.h"

#include <Windows.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstring>
#include <format>
#include <map>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

using Microsoft::WRL::ComPtr;
using namespace XmxPasses;

namespace
{
	enum class Pass : uint32_t { None, Splat, Stem };

	// The XMX network's passes in HLSL, by the size and FNV-1a 64 of the whole program (XeFG 1.3.4)
	struct Known
	{
		size_t size;
		uint64_t hash;
		Pass pass;
		std::span<const uint8_t> padded = {}; // a splat's
		bool standIn = false;                 // model 18's, see StandIn
	};

	constexpr Known KnownPasses[] = {
		{ 4016, 0x038bee45bfe0ecb3, Pass::Splat, XeFGSplatPadded17 },
		{ 4020, 0xda46b1d8e75e9201, Pass::Splat, XeFGSplatPadded17Inverted }, // where depth 1 is near
		// The stems for inputs of the output's size, and for smaller ones by the depth's direction. The larger of each is for 10-bit outputs
		{ 38704, 0xe5cfb545ab35dd80, Pass::Stem },
		{ 38884, 0x0d7fde1edd9732f1, Pass::Stem },
		{ 41884, 0xc4b8a68d0f8a0cec, Pass::Stem },
		{ 41884, 0xe839142b5f2bafeb, Pass::Stem },
		{ 42068, 0xc13490f3679c79c9, Pass::Stem },
		{ 42068, 0x05c7b908bda8f49d, Pass::Stem },
		// Model 18's
		{ 4000, 0xde5e3e4d72bb12dc, Pass::Splat, XeFGSplatPadded, true },
		{ 4004, 0x93ba36c35641a467, Pass::Splat, XeFGSplatPaddedInverted, true },
		{ 38704, 0x3a472f124f694e8a, Pass::Stem, {}, true },
		{ 38888, 0x237a19e6b6f21bfc, Pass::Stem, {}, true },
		{ 41888, 0x34de9edabd9d6241, Pass::Stem, {}, true },
		{ 41888, 0x0e500914f10bb805, Pass::Stem, {}, true },
		{ 42068, 0xeb22e9f2b50412ad, Pass::Stem, {}, true },
		{ 42068, 0x650b97d5a03a5927, Pass::Stem, {}, true },
	};

	// Words of the root constants: the splat's have the scale of the vectors, the stem's that and the time, and the size of the flows
	constexpr size_t SplatWords = 10, SplatScale = 4;
	constexpr size_t StemWords = 51, StemScale = 20, StemFlowWidth = 36, StemFlowHeight = 37, StemFlowRow = 46, StemTime = 50;

	constexpr float Middle = 0.5f, Near = 1e-4f;
	bool IsMiddle(float time) { return std::abs(time - Middle) < Near; }

	// What hangs on XeFG's pipelines
	constexpr GUID KindId{ 0x6d1f0a52, 0x3c1e, 0x4b57, { 0x9a, 0x0e, 0x51, 0x7c, 0x2d, 0x88, 0x41, 0x17 } };
	constexpr GUID PaddedId{ 0x6d1f0a53, 0x3c1e, 0x4b57, { 0x9a, 0x0e, 0x51, 0x7c, 0x2d, 0x88, 0x41, 0x17 } };
	constexpr GUID ScaleId{ 0x6d1f0a54, 0x3c1e, 0x4b57, { 0x9a, 0x0e, 0x51, 0x7c, 0x2d, 0x88, 0x41, 0x17 } };
	constexpr GUID ScaleSignatureId{ 0x6d1f0a55, 0x3c1e, 0x4b57, { 0x9a, 0x0e, 0x51, 0x7c, 0x2d, 0x88, 0x41, 0x17 } };

	std::atomic_uint32_t padded{ 0 }, scales{ 0 }, stems{ 0 };

	std::mutex statusLock;
	Status status;

	uint64_t Fnv(const void* data, size_t size)
	{
		uint64_t hash = 0xCBF29CE484222325;
		for (size_t i = 0; i < size; i++)
			hash = (hash ^ static_cast<const uint8_t*>(data)[i]) * 0x100000001B3;
		return hash;
	}

	template <class T> ComPtr<T> Hanging(ID3D12PipelineState* pso, const GUID& id)
	{
		// GetPrivateData adds a reference to an interface
		ComPtr<T> object;
		UINT size = sizeof(T*);
		if (FAILED(pso->GetPrivateData(id, &size, object.ReleaseAndGetAddressOf())) || size != sizeof(T*))
			return nullptr;
		return object;
	}

	Pass PassOf(ID3D12PipelineState* pso)
	{
		uint32_t kind = 0;
		UINT size = sizeof(kind);
		return pso && SUCCEEDED(pso->GetPrivateData(KindId, &size, &kind)) && size == sizeof(kind) ? static_cast<Pass>(kind) : Pass::None;
	}

	using SetPipelineStateFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, ID3D12PipelineState*);
	using SetRootSignatureFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, ID3D12RootSignature*);
	using SetTableFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, UINT, D3D12_GPU_DESCRIPTOR_HANDLE);
	using SetConstantFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, UINT, UINT, UINT);
	using SetConstantsFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, UINT, UINT, const void*, UINT);
	using SetViewFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, UINT, D3D12_GPU_VIRTUAL_ADDRESS);
	using DispatchFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, UINT, UINT, UINT);
	using BarrierFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, UINT, const D3D12_RESOURCE_BARRIER*);
	using SetHeapsFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, UINT, ID3D12DescriptorHeap* const*);

	// Of each command list class XeFG has recorded into. A method's slot is in Slots
	enum Method : size_t { SetPipelineState, SetRootSignature, SetTable, SetConstant, SetConstants, SetCbv, SetSrv, SetUav, Dispatch, Barrier, SetHeaps, Methods };
	constexpr size_t Slots[Methods]{ 25, 29, 31, 33, 35, 37, 39, 41, 14, 26, 28 };
	VtableHooks::Classes<Methods> lists;

	// Calls a list's original method, whichever class it is of
	template <class F, Method M> struct Original;
	template <class... Args, Method M> struct Original<void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, Args...), M>
	{
		using F = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, Args...);
		void operator()(ID3D12GraphicsCommandList* list, Args... args) const { reinterpret_cast<F>(lists.Original(list, M))(list, args...); }
	};

	constexpr Original<SetPipelineStateFn, SetPipelineState> setPipelineState;
	constexpr Original<SetRootSignatureFn, SetRootSignature> setRootSignature;
	constexpr Original<SetTableFn, SetTable> setTable;
	constexpr Original<SetConstantFn, SetConstant> setConstant;
	constexpr Original<SetConstantsFn, SetConstants> setConstants;
	constexpr Original<SetViewFn, SetCbv> setCbv;
	constexpr Original<SetViewFn, SetSrv> setSrv;
	constexpr Original<SetViewFn, SetUav> setUav;
	constexpr Original<DispatchFn, Dispatch> dispatch;
	constexpr Original<BarrierFn, Barrier> barrier;
	constexpr Original<SetHeapsFn, SetHeaps> setHeaps;

	// A root argument as XeFG set it
	struct Arg
	{
		D3D12_ROOT_PARAMETER_TYPE type = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
		uint64_t value = 0; // GPU descriptor handle or virtual address
		std::vector<uint32_t> constants;
	};

	struct State
	{
		ID3D12RootSignature* rootSignature = nullptr;
		ID3D12PipelineState* pso = nullptr;
		std::map<UINT, Arg> args;
	};

	void Apply(ID3D12GraphicsCommandList* list, const State& state)
	{
		// The pipeline before its root signature. Intel has a second D3D12 driver, igd12umt64.dll, which it loads for a list of games on
		// Battlemage and Panther Lake (Control is one). There, setting a root signature that a CM pipeline was created with reads data of the
		// bound pipeline which only CM pipelines have: after one of the mod's own passes that is a null pointer, and the game is gone
		if (state.pso)
			setPipelineState(list, state.pso);
		if (state.rootSignature)
			setRootSignature(list, state.rootSignature);
		for (const auto& [i, a] : state.args)
		{
			switch (a.type)
			{
			case D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE: setTable(list, i, { a.value }); break;
			case D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS: setConstants(list, i, UINT(a.constants.size()), a.constants.data(), 0); break;
			case D3D12_ROOT_PARAMETER_TYPE_CBV: setCbv(list, i, a.value); break;
			case D3D12_ROOT_PARAMETER_TYPE_SRV: setSrv(list, i, a.value); break;
			case D3D12_ROOT_PARAMETER_TYPE_UAV: setUav(list, i, a.value); break;
			}
		}
	}

	// A pass's root constants, null unless there are as many as expected
	uint32_t* Constants(State& state, size_t count)
	{
		for (auto& [index, arg] : state.args)
			if (arg.type == D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS && arg.constants.size() == count)
				return arg.constants.data();
		return nullptr;
	}
} // namespace

// The Execute under way on this thread
struct XmxPasses::Recording
{
	Context* context = nullptr;
	ID3D12GraphicsCommandList* list = nullptr;
	Frame frame;
	float time = 0.0f;   // the frame's
	bool pad = false;    // XeFG's splat is the padded one
	bool flows = false;  // the flow nets run at 0.5, else XeFG's passes have the times that it gave them
	bool reuse = false;  // and are left out, their buffers hold the pair's flows
	uint32_t ran = 0;

	State now;           // as XeFG left it. Where the padded splat is set, pso is still XeFG's
	Pass pass = Pass::None;
	std::vector<ID3D12DescriptorHeap*> heaps;

	std::vector<ID3D12PipelineState*> before; // of the dispatches before the splat
	ID3D12Resource* written = nullptr;        // the buffer that last went from a UAV to being read
	bool left = false;                        // flow nets were left out
	bool passed = false;                      // XeFG has recorded its splat
	bool pending = false;                     // which waits for the stem, with the barriers since
	bool shareable = false;                   // the pair's other frames can go by this one
	State splat;
	UINT groups[3]{};
	ComPtr<ID3D12PipelineState> paddedSplat, scale;
	ComPtr<ID3D12RootSignature> scaleSignature;
	std::vector<D3D12_RESOURCE_BARRIER> held;

	void Fail(std::string_view what)
	{
		context->why = what;
		if (!std::exchange(context->flowsOff, true))
			Log::Error("XMX passes: {}, XeFG's flow nets get each frame's own time from now on", what);
	}

	void RecordSplat()
	{
		State state = splat;
		if (pad && paddedSplat)
			state.pso = paddedSplat.Get(), ran |= RanSplat;
		Apply(list, state);
		dispatch(list, groups[0], groups[1], groups[2]);
		if (!held.empty())
			barrier(list, UINT(held.size()), held.data());
		held.clear();
	}

	// The pass before the splat was the flow upsample, and what it wrote is what the stem reads
	bool Scalable(const uint32_t* stem) const
	{
		if (before.size() != FlowPasses + (frame.index == 1 ? 1 : 0) || !written || !scale || !scaleSignature)
			return false;
		const auto desc = written->GetDesc();
		const uint32_t width = stem[StemFlowWidth], height = stem[StemFlowHeight], row = stem[StemFlowRow];
		return desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER && (desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) && width && height &&
			row >= width && desc.Width >= uint64_t(row) * height * 8;
	}

	// The flows of one time as those of another
	void Scale(const uint32_t* stem, float from, float to)
	{
		const uint32_t width = stem[StemFlowWidth], height = stem[StemFlowHeight], row = stem[StemFlowRow];
		D3D12_RESOURCE_BARRIER transition{ D3D12_RESOURCE_BARRIER_TYPE_TRANSITION };
		transition.Transition = { written, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
			D3D12_RESOURCE_STATE_UNORDERED_ACCESS };
		barrier(list, 1, &transition);

		const uint32_t constants[] = { width, height, row, std::bit_cast<uint32_t>(to / from),
			std::bit_cast<uint32_t>((1.0f - to) / (1.0f - from)) };
		setRootSignature(list, scaleSignature.Get());
		setPipelineState(list, scale.Get());
		setConstants(list, 0, UINT(std::size(constants)), constants, 0);
		setUav(list, 1, written->GetGPUVirtualAddress());
		dispatch(list, (width + 7) / 8, (height + 7) / 8, 1);

		std::swap(transition.Transition.StateBefore, transition.Transition.StateAfter);
		barrier(list, 1, &transition);
		ran |= RanScaled;

		static std::atomic_bool logged = false;
		if (!logged.exchange(true))
			Log::Info("XMX passes: XeFG's flow nets run at 0.5, their {}x{} flows are scaled to each frame's time", width, height);
	}

	// The splat that waited, and what the stem needs before it. stem: that's the pass XeFG has set up now
	void Resolve(bool stem)
	{
		uint32_t* const splatWords = Constants(splat, SplatWords);
		uint32_t* const stemWords = stem ? Constants(now, StemWords) : nullptr;
		pending = false;

		if (const float got = stemWords ? std::bit_cast<float>(stemWords[StemTime]) : 0.0f; splatWords && got > 0.0f && got < 1.0f)
		{
			const bool asked = IsMiddle(got), scalable = Scalable(stemWords);
			// The passes that were left out ran at 0.5
			const float flowsAt = left || asked ? Middle : got;
			const float base = asked ? Middle : got;
			const float at = !scalable ? flowsAt : asked ? time : got;

			if (!asked)
				Fail(std::format("XeFG ran at {:.4f} instead of 0.5", got));
			else if (!scalable)
				Fail(std::format("the flows can't be scaled ({} passes before the splat)", before.size()));
			shareable = asked && scalable;

			if (at != got)
			{
				// XeFG multiplied the vectors' scales by the way from its frame to the next one
				for (uint32_t* words : { splatWords + SplatScale, stemWords + StemScale })
					for (uint32_t i = 0; i < 2; i++)
						words[i] = std::bit_cast<uint32_t>(std::bit_cast<float>(words[i]) * ((1.0f - at) / (1.0f - base)));
				stemWords[StemTime] = std::bit_cast<uint32_t>(at);
			}

			RecordSplat();
			if (std::abs(at - flowsAt) >= Near / 2)
				Scale(stemWords, flowsAt, at);
		}
		else
		{
			Fail("XeFG's splat and stem aren't the ones that the mod knows");
			RecordSplat();
		}

		// Back to the pass XeFG has set up
		Apply(list, now);
	}

	void Dispatched(UINT x, UINT y, UINT z)
	{
		if (pending)
			Resolve(pass == Pass::Stem);
		else if (flows && !passed && pass == Pass::Splat)
		{
			passed = true;
			scale = Hanging<ID3D12PipelineState>(now.pso, ScaleId);
			scaleSignature = Hanging<ID3D12RootSignature>(now.pso, ScaleSignatureId);
			splat = now;
			groups[0] = x, groups[1] = y, groups[2] = z;
			pending = true;
			return;
		}
		else if (flows && !passed)
		{
			const size_t at = before.size();
			before.push_back(now.pso);
			if (reuse)
			{
				const bool same = at < FlowPasses && context->pipelines[at] == now.pso;
				if (same && at < FlowPasses - 1)
				{
					left = true;
					return;
				}
				// What was left out so far still has the pair's results in its buffers
				if (!same)
				{
					reuse = false;
					context->why = std::format("another pass {} than in the pair's first frame", at);
					if (!std::exchange(context->shareOff, true))
						Log::Error("XMX passes: XeFG recorded {}, every generated frame runs the flow nets from now on", context->why);
				}
			}
		}
		else if (pass == Pass::Splat && pad && paddedSplat)
			ran |= RanSplat;

		dispatch(list, x, y, z);
	}

	void Barriers(UINT count, const D3D12_RESOURCE_BARRIER* barriers)
	{
		if (pending)
		{
			// XeFG makes what a pass wrote readable right after it: the splat's barriers wait with it. Those around a copy of constants don't
			const auto copy = [](const D3D12_RESOURCE_BARRIER& b)
				{
					return b.Type == D3D12_RESOURCE_BARRIER_TYPE_TRANSITION &&
						(b.Transition.StateBefore == D3D12_RESOURCE_STATE_COPY_DEST || b.Transition.StateAfter == D3D12_RESOURCE_STATE_COPY_DEST);
				};
			std::vector<D3D12_RESOURCE_BARRIER> through;
			for (UINT i = 0; i < count; i++)
				(copy(barriers[i]) ? through : held).push_back(barriers[i]);
			if (!through.empty())
				barrier(list, UINT(through.size()), through.data());
			return;
		}

		for (UINT i = 0; i < count && flows && !passed; i++)
			if (barriers[i].Type == D3D12_RESOURCE_BARRIER_TYPE_TRANSITION &&
				barriers[i].Transition.StateBefore == D3D12_RESOURCE_STATE_UNORDERED_ACCESS &&
				barriers[i].Transition.StateAfter == D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)
				written = barriers[i].Transition.pResource;
		barrier(list, count, barriers);
	}

	void Heaps(UINT count, ID3D12DescriptorHeap* const* set)
	{
		std::vector<ID3D12DescriptorHeap*> next(set, set + (set ? count : 0));
		// The splat's tables are of the heaps that were set when XeFG recorded it
		if (pending && next != heaps)
			Resolve(false);
		heaps = std::move(next);
		setHeaps(list, count, set);
	}

	ID3D12PipelineState* Pipeline(ID3D12PipelineState* pso)
	{
		now.pso = pso;
		pass = PassOf(pso);
		if (pass != Pass::Splat || !pad)
			return pso;
		paddedSplat = Hanging<ID3D12PipelineState>(pso, PaddedId);
		return paddedSplat ? paddedSplat.Get() : pso;
	}

	void RootSignature(ID3D12RootSignature* rootSignature)
	{
		// The same one again keeps what is bound
		if (std::exchange(now.rootSignature, rootSignature) != rootSignature)
			now.args.clear();
	}

	void Constant(UINT i, UINT count, const void* values, UINT offset)
	{
		auto& a = now.args[i];
		a.type = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
		if (a.constants.size() < size_t(offset) + count)
			a.constants.resize(size_t(offset) + count);
		memcpy(a.constants.data() + offset, values, size_t(count) * 4);
	}

	void Finish(bool ok)
	{
		if (pending)
			Resolve(false);
		// An evaluation XeFG records nothing in, after a cut for one, has no splat either
		if (flows && !passed && !before.empty())
			Fail("XeFG's splat isn't the one that the mod knows");
		if (left)
			ran |= RanShared;

		if (!ok || !flows)
			context->pair = 0;
		else if (frame.index == 1)
		{
			context->pair = shareable && !context->flowsOff && frame.shareFlows ? frame.pair : 0;
			if (context->pair)
				std::copy(before.begin() + 1, before.end(), context->pipelines.begin());
		}
	}
};

namespace
{
	thread_local Recording current;
	thread_local Recording* recording = nullptr; // it, inside of a Scope

	Recording* On(ID3D12GraphicsCommandList* list) { return recording && recording->list == list ? recording : nullptr; }

	// The hooks run for every list of the class, the game's and other mods' too. Unless XeFG records into it they only tail call the original, so
	// hooks behind them see their caller's return address and no frame of the dll's. The recording's work is in functions of its own, which keep
	// the hooks free of anything needing a frame

	__declspec(noinline) ID3D12PipelineState* PipelineSeen(Recording& r, ID3D12PipelineState* pso) { return r.Pipeline(pso); }

	void STDMETHODCALLTYPE HookSetPipelineState(ID3D12GraphicsCommandList* list, ID3D12PipelineState* pso)
	{
		if (auto r = On(list))
			pso = PipelineSeen(*r, pso);
		return setPipelineState(list, pso);
	}

	__declspec(noinline) void RootSignatureSeen(Recording& r, ID3D12RootSignature* rootSignature) { r.RootSignature(rootSignature); }

	void STDMETHODCALLTYPE HookSetRootSignature(ID3D12GraphicsCommandList* list, ID3D12RootSignature* rootSignature)
	{
		if (auto r = On(list))
			RootSignatureSeen(*r, rootSignature);
		return setRootSignature(list, rootSignature);
	}

	__declspec(noinline) void ArgSeen(Recording& r, UINT i, D3D12_ROOT_PARAMETER_TYPE type, uint64_t value) { r.now.args[i] = { type, value, {} }; }

	void STDMETHODCALLTYPE HookSetTable(ID3D12GraphicsCommandList* list, UINT i, D3D12_GPU_DESCRIPTOR_HANDLE handle)
	{
		if (auto r = On(list))
			ArgSeen(*r, i, D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE, handle.ptr);
		return setTable(list, i, handle);
	}

	__declspec(noinline) void ConstantsSeen(Recording& r, UINT i, UINT count, const void* values, UINT offset) { r.Constant(i, count, values, offset); }

	void STDMETHODCALLTYPE HookSetConstant(ID3D12GraphicsCommandList* list, UINT i, UINT value, UINT offset)
	{
		if (auto r = On(list))
			ConstantsSeen(*r, i, 1, &value, offset);
		return setConstant(list, i, value, offset);
	}

	void STDMETHODCALLTYPE HookSetConstants(ID3D12GraphicsCommandList* list, UINT i, UINT count, const void* values, UINT offset)
	{
		if (auto r = On(list); r && values)
			ConstantsSeen(*r, i, count, values, offset);
		return setConstants(list, i, count, values, offset);
	}

	void STDMETHODCALLTYPE HookSetCbv(ID3D12GraphicsCommandList* list, UINT i, D3D12_GPU_VIRTUAL_ADDRESS address)
	{
		if (auto r = On(list))
			ArgSeen(*r, i, D3D12_ROOT_PARAMETER_TYPE_CBV, address);
		return setCbv(list, i, address);
	}

	void STDMETHODCALLTYPE HookSetSrv(ID3D12GraphicsCommandList* list, UINT i, D3D12_GPU_VIRTUAL_ADDRESS address)
	{
		if (auto r = On(list))
			ArgSeen(*r, i, D3D12_ROOT_PARAMETER_TYPE_SRV, address);
		return setSrv(list, i, address);
	}

	void STDMETHODCALLTYPE HookSetUav(ID3D12GraphicsCommandList* list, UINT i, D3D12_GPU_VIRTUAL_ADDRESS address)
	{
		if (auto r = On(list))
			ArgSeen(*r, i, D3D12_ROOT_PARAMETER_TYPE_UAV, address);
		return setUav(list, i, address);
	}

	__declspec(noinline) void DispatchSeen(Recording& r, UINT x, UINT y, UINT z) { r.Dispatched(x, y, z); }

	void STDMETHODCALLTYPE HookDispatch(ID3D12GraphicsCommandList* list, UINT x, UINT y, UINT z)
	{
		if (auto r = On(list))
			return DispatchSeen(*r, x, y, z);
		return dispatch(list, x, y, z);
	}

	__declspec(noinline) void BarriersSeen(Recording& r, UINT count, const D3D12_RESOURCE_BARRIER* barriers) { r.Barriers(count, barriers); }

	void STDMETHODCALLTYPE HookBarrier(ID3D12GraphicsCommandList* list, UINT count, const D3D12_RESOURCE_BARRIER* barriers)
	{
		if (auto r = On(list); r && barriers)
			return BarriersSeen(*r, count, barriers);
		return barrier(list, count, barriers);
	}

	__declspec(noinline) void HeapsSeen(Recording& r, UINT count, ID3D12DescriptorHeap* const* heaps) { r.Heaps(count, heaps); }

	void STDMETHODCALLTYPE HookSetHeaps(ID3D12GraphicsCommandList* list, UINT count, ID3D12DescriptorHeap* const* heaps)
	{
		if (auto r = On(list))
			return HeapsSeen(*r, count, heaps);
		return setHeaps(list, count, heaps);
	}

	bool HookList(ID3D12GraphicsCommandList* list)
	{
		static const VtableHooks::Classes<Methods>::Hooks hooks{
			{ Slots[SetPipelineState], reinterpret_cast<void*>(&HookSetPipelineState) }, { Slots[SetRootSignature], reinterpret_cast<void*>(&HookSetRootSignature) },
			{ Slots[SetTable], reinterpret_cast<void*>(&HookSetTable) }, { Slots[SetConstant], reinterpret_cast<void*>(&HookSetConstant) },
			{ Slots[SetConstants], reinterpret_cast<void*>(&HookSetConstants) }, { Slots[SetCbv], reinterpret_cast<void*>(&HookSetCbv) },
			{ Slots[SetSrv], reinterpret_cast<void*>(&HookSetSrv) }, { Slots[SetUav], reinterpret_cast<void*>(&HookSetUav) },
			{ Slots[Dispatch], reinterpret_cast<void*>(&HookDispatch) }, { Slots[Barrier], reinterpret_cast<void*>(&HookBarrier) },
			{ Slots[SetHeaps], reinterpret_cast<void*>(&HookSetHeaps) } };
		return lists.Hook(list, hooks);
	}

	void Tell(uint32_t ran, const std::string& why)
	{
		std::scoped_lock guard(statusLock);
		status.ran = ran;
		if (status.why != why)
			status.why = why;
	}
} // namespace

bool XmxPasses::StandIn() noexcept
{
	static const bool on = []
		{
			char value[4]{};
			return GetEnvironmentVariableA("XEFG_XMX_PASSES", value, sizeof(value)) == 2 && value[0] == '1' && value[1] == '8';
		}();
	return on;
}

void XmxPasses::OnPipeline(ID3D12PipelineState* pso, ID3D12RootSignature* rootSignature, const void* blob, size_t size) noexcept
try
{
	if (!pso || !blob || std::ranges::none_of(KnownPasses, [size](const Known& k) { return k.size == size; }))
		return;
	const uint64_t hash = Fnv(blob, size);
	const auto known = std::ranges::find_if(KnownPasses, [&](const Known& k) { return k.size == size && k.hash == hash; });
	if (known == std::end(KnownPasses) || (known->standIn && !StandIn()))
		return;

	if (known->pass == Pass::Splat)
	{
		ComPtr<ID3D12Device> device;
		if (FAILED(pso->GetDevice(IID_PPV_ARGS(&device))))
			return;

		// It runs under the root signature XeFG sets, which has to be the very one it's created with. The one in XeFG's program can be another:
		// ReShade addons like RenoDX add parameters to those created through ReShade's device
		D3D12_COMPUTE_PIPELINE_STATE_DESC desc{};
		desc.pRootSignature = rootSignature;
		desc.CS = { known->padded.data(), known->padded.size() };
		ComPtr<ID3D12PipelineState> pipeline;
		if (rootSignature && SUCCEEDED(device->CreateComputePipelineState(&desc, IID_PPV_ARGS(&pipeline))) &&
			SUCCEEDED(pso->SetPrivateDataInterface(PaddedId, pipeline.Get())))
			padded++;
		else
			Log::Warn("XMX passes: the padded splat's pipeline couldn't be created, XeFG's own is used");

		ComPtr<ID3D12RootSignature> signature;
		ComPtr<ID3D12PipelineState> scale;
		const bool made = SUCCEEDED(device->CreateRootSignature(0, XeFGFlowScale, sizeof(XeFGFlowScale), IID_PPV_ARGS(&signature)));
		desc.pRootSignature = signature.Get();
		desc.CS = { XeFGFlowScale, sizeof(XeFGFlowScale) };
		if (made && SUCCEEDED(device->CreateComputePipelineState(&desc, IID_PPV_ARGS(&scale))) &&
			SUCCEEDED(pso->SetPrivateDataInterface(ScaleSignatureId, signature.Get())) && SUCCEEDED(pso->SetPrivateDataInterface(ScaleId, scale.Get())))
			scales++;
		else
			Log::Warn("XMX passes: the flow scaling's pipeline couldn't be created, XeFG's flow nets get each frame's time");
	}

	const uint32_t kind = static_cast<uint32_t>(known->pass);
	if (SUCCEEDED(pso->SetPrivateData(KindId, sizeof(kind), &kind)) && known->pass == Pass::Stem)
		stems++;
}
catch (...)
{
}

Seen XmxPasses::Count() noexcept { return { padded.load(), scales.load(), stems.load() }; }

Status XmxPasses::Last()
{
	std::scoped_lock guard(statusLock);
	return status;
}

void XmxPasses::ClearStatus() noexcept
{
	std::scoped_lock guard(statusLock);
	status.ran = 0;
	status.why.clear();
}

void Context::Forget() noexcept
{
	std::scoped_lock guard(busy);
	pair = 0;
}

Scope::Scope(Context* owner, ID3D12GraphicsCommandList* list, const Frame& frame)
{
	if (!owner || !list || recording || !frame.index || frame.index > frame.count)
		return;

	lock = std::unique_lock(owner->busy);
	const Seen seen = Count();
	const float time = frame.time > 0.0f && frame.time < 1.0f ? frame.time : float(frame.index) / float(frame.count + 1);
	const bool pad = frame.padSplat && seen.padded > owner->before.padded;
	// Without the two passes that need the time back XeFG keeps it. At 2X the only frame is the middle one, as XeFG runs it
	const bool known = seen.scales > owner->before.scales && seen.stems > owner->before.stems;
	const bool scaled = frame.scaleFlows && known && !owner->flowsOff && (frame.count > 1 || !IsMiddle(time));
	if (!pad && !scaled)
	{
		owner->pair = 0;
		Tell(0, !owner->why.empty() ? owner->why : frame.scaleFlows && !known ? "this version of XeFG isn't one that the mod knows" : "");
		return;
	}
	if (!HookList(list))
	{
		static std::atomic_bool logged = false;
		if (!logged.exchange(true))
			Log::Warn("XMX passes: XeFG records into a command list class that can't be hooked, its own passes run");
		owner->pair = 0;
		Tell(0, "the command list can't be hooked");
		return;
	}

	context = owner;
	flows = scaled;
	current = Recording{};
	current.context = owner;
	current.list = list;
	current.frame = frame;
	current.time = time;
	current.pad = pad;
	current.flows = scaled;
	current.reuse = scaled && frame.shareFlows && !owner->shareOff && frame.index > 1 && owner->pair && owner->pair == frame.pair;
	recording = &current;
}

uint32_t Scope::Finish(bool ok)
{
	if (!context)
		return 0;
	// What it records from here on isn't XeFG's
	recording = nullptr;
	current.Finish(ok);
	const uint32_t ran = current.ran;
	Tell(ran, context->why);
	current = Recording{};
	context = nullptr;
	lock.unlock();
	return ran;
}

Scope::~Scope() { Finish(false); }
