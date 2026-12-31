// SPDX-License-Identifier: GPL-3.0-or-later
// Ported from upstream dlssg-to-xefg (src/NetworkPort.cpp: BeginCm and what goes with it, commit 39dcd73, FakeMichau, GPL-3.0), see NOTICE.md.
#include "XmxPasses.h"
#include "../Log.h"
#include "../VtableHooks.h"
#include "../MfgPort/XeFGSplatPadded.h"
#include "../MfgPort/XeFGSplatPaddedInverted.h"
#include "SharpBlendCm.h"
#include "XeFGFlowScale.h"
#include "XeFGLastLayer.h"
#include "XeFGMotionMap.h"
#include "XeFGSplatPaddedCm.h"
#include "XeFGStemMapCm.h"

#include <Windows.h>
#include <intrin.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstring>
#include <deque>
#include <format>
#include <initializer_list>
#include <map>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

using Microsoft::WRL::ComPtr;
using namespace XmxPasses;

namespace
{
	// The XMX network's passes in HLSL, by the size and FNV-1a 64 of the whole program (XeFG 1.3.4)
	struct Program
	{
		size_t size;
		uint64_t hash;
		Known known;
	};

	constexpr Known StemOf(bool standIn, bool low, bool inverted, bool separate) { return { Pass::Stem, {}, standIn, low, inverted, separate }; }
	constexpr Program Programs[] = {
		{ 4016, 0x038bee45bfe0ecb3, { Pass::Splat, XeFGSplatPadded17 } },
		{ 4020, 0xda46b1d8e75e9201, { Pass::Splat, XeFGSplatPadded17Inverted, false, false, true } },
		{ 38704, 0xe5cfb545ab35dd80, StemOf(false, false, false, false) },
		{ 38884, 0x0d7fde1edd9732f1, StemOf(false, false, false, true) },
		{ 41884, 0xc4b8a68d0f8a0cec, StemOf(false, true, false, false) },
		{ 41884, 0xe839142b5f2bafeb, StemOf(false, true, true, false) },
		{ 42068, 0xc13490f3679c79c9, StemOf(false, true, false, true) },
		{ 42068, 0x05c7b908bda8f49d, StemOf(false, true, true, true) },
		// Model 18's
		{ 4000, 0xde5e3e4d72bb12dc, { Pass::Splat, XeFGSplatPadded, true } },
		{ 4004, 0x93ba36c35641a467, { Pass::Splat, XeFGSplatPaddedInverted, true, false, true } },
		{ 38704, 0x3a472f124f694e8a, StemOf(true, false, false, false) },
		{ 38888, 0x237a19e6b6f21bfc, StemOf(true, false, false, true) },
		{ 41888, 0x34de9edabd9d6241, StemOf(true, true, false, false) },
		{ 41888, 0x0e500914f10bb805, StemOf(true, true, true, false) },
		{ 42068, 0xeb22e9f2b50412ad, StemOf(true, true, false, true) },
		{ 42068, 0x650b97d5a03a5927, StemOf(true, true, true, true) },
	};

	// Where the root signature of XeFG's stem puts a register: root parameter and descriptor in its table
	struct Place
	{
		int32_t parameter = -1;
		uint32_t offset = 0;
	};
	struct StemLayout
	{
		Place srv[9], cbv[5], uav; // t0 to t8, b0 to b4, u0
		uint32_t standIn = 0, low = 0, inverted = 0, separate = 0;
	};

	// Words of the root constants: the splat's have the scale of the vectors, the stem's that and the time, and the size of the flows
	constexpr size_t SplatWords = 10, SplatScale = 4;
	constexpr size_t StemWords = 51, StemScale = 20, StemFlowWidth = 36, StemFlowHeight = 37, StemFlowRow = 46, StemTime = 50;

	constexpr float Middle = 0.5f, Near = 1e-4f;
	bool IsMiddle(float time) { return std::abs(time - Middle) < Near; }

	// What hangs on XeFG's pipelines
	constexpr GUID LayoutId{ 0x6d1f0a56, 0x3c1e, 0x4b57, { 0x9a, 0x0e, 0x51, 0x7c, 0x2d, 0x88, 0x41, 0x17 } };
	constexpr GUID KindId{ 0x6d1f0a52, 0x3c1e, 0x4b57, { 0x9a, 0x0e, 0x51, 0x7c, 0x2d, 0x88, 0x41, 0x17 } };
	constexpr GUID PaddedId{ 0x6d1f0a53, 0x3c1e, 0x4b57, { 0x9a, 0x0e, 0x51, 0x7c, 0x2d, 0x88, 0x41, 0x17 } };
	constexpr GUID ScaleId{ 0x6d1f0a54, 0x3c1e, 0x4b57, { 0x9a, 0x0e, 0x51, 0x7c, 0x2d, 0x88, 0x41, 0x17 } };
	constexpr GUID ScaleSignatureId{ 0x6d1f0a55, 0x3c1e, 0x4b57, { 0x9a, 0x0e, 0x51, 0x7c, 0x2d, 0x88, 0x41, 0x17 } };

	std::atomic_uint32_t padded{ 0 }, scales{ 0 }, stems{ 0 }, made{ 0 };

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
	using CreatePipelineFn = HRESULT(STDMETHODCALLTYPE*)(ID3D12Device*, const D3D12_COMPUTE_PIPELINE_STATE_DESC*, REFIID, void**);
	using CreateSrvFn = void(STDMETHODCALLTYPE*)(ID3D12Device*, ID3D12Resource*, const D3D12_SHADER_RESOURCE_VIEW_DESC*, D3D12_CPU_DESCRIPTOR_HANDLE);

	// Of each command list class XeFG has recorded into. A method's slot is in Slots
	enum Method : size_t { SetPipelineState, SetRootSignature, SetTable, SetConstant, SetConstants, SetCbv, SetSrv, SetUav, Dispatch, Barrier, SetHeaps, Methods };
	constexpr size_t Slots[Methods]{ 25, 29, 31, 33, 35, 37, 39, 41, 14, 26, 28 };
	VtableHooks::Classes<Methods> lists;
	constexpr size_t SlotCreateSrv = 18;
	VtableHooks::Classes<1> devices;
	constexpr size_t SlotCreatePipeline = 11;
	VtableHooks::Classes<1> makers;
	std::atomic<uintptr_t> xefgFrom{ 0 }, xefgTo{ 0 }; // where XeFG's dll is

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

// The mod's pipelines on one device. They are made on a thread of their own, a driver can take longer than a frame for one
struct XmxPasses::Kernels
{
	struct Kernel
	{
		ComPtr<ID3D12RootSignature> rootSignature;
		ComPtr<ID3D12PipelineState> pso;
		bool done = false;
	};

	std::mutex lock;
	std::map<const uint8_t*, Kernel> made; // by the program. Once done an entry doesn't change
	std::deque<std::span<const uint8_t>> wanted;
	bool running = false;
	int half = -1; // whether the device has 16-bit floats, -1: not asked yet

	static void Work(std::shared_ptr<Kernels> self, ComPtr<ID3D12Device> device)
	{
		for (;;)
		{
			std::span<const uint8_t> program;
			{
				std::scoped_lock guard(self->lock);
				if (self->wanted.empty())
				{
					self->running = false;
					return;
				}
				program = self->wanted.front();
				self->wanted.pop_front();
			}
			Kernel kernel;
			if (SUCCEEDED(device->CreateRootSignature(0, program.data(), program.size(), IID_PPV_ARGS(&kernel.rootSignature))))
			{
				D3D12_COMPUTE_PIPELINE_STATE_DESC desc{};
				desc.pRootSignature = kernel.rootSignature.Get();
				desc.CS = { program.data(), program.size() };
				if (const HRESULT hr = device->CreateComputePipelineState(&desc, IID_PPV_ARGS(&kernel.pso)); FAILED(hr))
					Log::Error("XMX passes: a pipeline couldn't be created ({:08X}, {} bytes)", uint32_t(hr), program.size());
			}
			kernel.done = true;
			std::scoped_lock guard(self->lock);
			self->made[program.data()] = std::move(kernel);
		}
	}

	enum class State { Later, Failed, Ready };

	// Ready: all of programs have their pipelines. The ones that aren't there are asked for
	static State Have(const std::shared_ptr<Kernels>& self, ID3D12Device* device, std::initializer_list<std::span<const uint8_t>> programs)
	{
		State state = State::Ready;
		std::scoped_lock guard(self->lock);
		for (const auto& program : programs)
		{
			const auto [it, added] = self->made.try_emplace(program.data());
			if (added)
				self->wanted.push_back(program);
			if (it->second.done && !it->second.pso)
				return State::Failed;
			if (!it->second.done)
				state = State::Later;
		}
		if (!self->wanted.empty() && !self->running)
		{
			try
			{
				std::thread(Work, self, ComPtr<ID3D12Device>(device)).detach();
				self->running = true;
				PinThisModule(); // the thread runs the dll's code
			}
			catch (const std::exception&)
			{
				return State::Failed;
			}
		}
		return state;
	}

	const Kernel& Of(std::span<const uint8_t> program)
	{
		std::scoped_lock guard(lock);
		return made.at(program.data());
	}

	bool Half(ID3D12Device* device)
	{
		if (half < 0)
		{
			D3D12_FEATURE_DATA_D3D12_OPTIONS4 options{};
			half = SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS4, &options, sizeof(options))) && options.Native16BitShaderOpsSupported;
		}
		return half == 1;
	}
};

// The Execute under way on this thread
struct XmxPasses::Recording
{
	// What recording one of Sharper motion's passes gave. All but Done: nothing is recorded, XeFG's has to run. For Mismatch it isn't what the mod
	// knows, so it does for good
	enum class Result { Mismatch, Later, Refused, Done };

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

	bool sharp = false;   // the blend is the mod's
	bool hasStem = false; // XeFG recorded its stem, or the mod its own
	bool mapped = false;  // that went by the motion map and stored no warps
	bool blended = false; // XeFG came to its blend
	State stem;           // the sharper blend needs what the stem was bound to
	StemLayout layout;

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

		if (!sharp || !(pass == Pass::Stem ? Stem(x, y, z) : Blend()))
			dispatch(list, x, y, z);
	}

	void SharpFail(std::string_view what)
	{
		context->sharpWhy = what;
		if (!std::exchange(context->sharpOff, true))
			Log::Error("XMX passes: Sharper motion: {}, XeFG's own stem and blend run from now on", what);
	}

	// XeFG's stem is set up. True: the mod's is recorded, with XeFG's state as it left it
	bool Stem(UINT x, UINT y, UINT z)
	{
		UINT size = sizeof(layout);
		if (hasStem || FAILED(now.pso->GetPrivateData(LayoutId, &size, &layout)) || size != sizeof(layout) || layout.standIn)
			return false;
		hasStem = true;
		stem = now;
		mapped = RecordStem(x, y, z) == Result::Done;
		if (!mapped)
			return false;
		ran |= RanMap;
		Apply(list, now);
		return true;
	}

	bool Blend()
	{
		if (!hasStem || blended || !IsBlend())
			return false;
		blended = true;
		const char* why = "";
		const Result result = RecordBlend(why);
		// Refused: only this pipeline is missing, the ones for the map may be there
		context->blendedStem = result == Result::Done || result == Result::Refused ? stem.pso : nullptr;
		if (result == Result::Mismatch)
			SharpFail(why);
		else
			context->sharpWhy = result == Result::Refused ? "one of its pipelines couldn't be created" : "";
		if (result != Result::Done)
			return false;
		ran |= RanSharp;
		Apply(list, now);
		return true;
	}

	// XeFG's blend is the last layer of its fusion network and the blend in one CM kernel, whose program isn't seen. It's the one pass after the stem
	// with this many tables of one descriptor, the network's others have 8. By root parameter:
	// 1 constants. 2 to 4 weights, scale and bias of the network's layer, 5 to 7 of the blend. 8 the network's output so far, 9 the stem's. 10 to 13
	// the stem's warps. 14 the output. 15 to 17 HUD-less color, UI and back buffer. 18 and 19 the real frames
	bool IsBlend() const
	{
		constexpr UINT BlendTables = 19;
		for (UINT i = 1; i <= BlendTables; i++)
			if (const auto arg = now.args.find(i); arg == now.args.end() || arg->second.type != D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE)
				return false;
		return true;
	}

	D3D12_GPU_DESCRIPTOR_HANDLE Descriptor(const Place& place) const
	{
		const auto arg = place.parameter < 0 ? stem.args.end() : stem.args.find(UINT(place.parameter));
		if (arg == stem.args.end() || arg->second.type != D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE)
			return { 0 };
		const uint64_t step = context->device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
		return { arg->second.value + place.offset * step };
	}

	// A buffer of XeFG's by its descriptor, for shaders that take it by its address. Null: XeFG didn't write that descriptor for this pair
	const Context::View* ViewOf(D3D12_GPU_DESCRIPTOR_HANDLE table) const
	{
		for (ID3D12DescriptorHeap* const heap : heaps)
		{
			const auto desc = heap->GetDesc();
			if (desc.Type != D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
				continue;
			const uint64_t step = context->device->GetDescriptorHandleIncrementSize(desc.Type), from = heap->GetGPUDescriptorHandleForHeapStart().ptr;
			if (table.ptr < from || table.ptr - from >= desc.NumDescriptors * step)
				continue;
			const SIZE_T descriptor = heap->GetCPUDescriptorHandleForHeapStart().ptr + SIZE_T(table.ptr - from);
			// The last one written there
			const auto& views = context->views;
			const auto view = std::find_if(views.rbegin(), views.rend(), [&](const Context::View& v) { return v.descriptor == descriptor; });
			return view == views.rend() ? nullptr : &*view;
		}
		return nullptr;
	}

	void Use(std::span<const uint8_t> program)
	{
		const auto& kernel = context->kernels->Of(program);
		setRootSignature(list, kernel.rootSignature.Get());
		setPipelineState(list, kernel.pso.Get());
	}

	void UavBarrier()
	{
		D3D12_RESOURCE_BARRIER b{ D3D12_RESOURCE_BARRIER_TYPE_UAV };
		barrier(list, 1, &b);
	}

	// Full video memory is a matter of moments: what needs a buffer goes without until the next try, not for good
	bool Buffer(ComPtr<ID3D12Resource>& buffer, uint64_t size)
	{
		if (buffer && buffer->GetDesc().Width >= size)
			return true;
		if (GetTickCount64() < context->memoryAt)
			return false;
		const D3D12_HEAP_PROPERTIES heap{ D3D12_HEAP_TYPE_DEFAULT };
		const D3D12_RESOURCE_DESC desc{ D3D12_RESOURCE_DIMENSION_BUFFER, 0, size, 1, 1, 1, DXGI_FORMAT_UNKNOWN, { 1, 0 }, D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
			D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS };
		ComPtr<ID3D12Resource> made;
		if (FAILED(context->device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&made))))
		{
			context->memoryAt = GetTickCount64() + 2000;
			return false;
		}
		if (buffer) // the card may still read it
			DeferredDestroy::Add(std::make_shared<ComPtr<ID3D12Resource>>(std::move(buffer)));
		buffer = std::move(made);
		return true;
	}

	std::span<const uint8_t> SharpProgram(bool byMap, bool whole) const
	{
		const bool half = context->kernels->Half(context->device);
		using Bytes = std::span<const uint8_t>;
		if (!byMap)
			return half ? Bytes(SharpBlend17Half) : Bytes(SharpBlend17);
		if (whole)
			return half ? Bytes(SharpBlend17MapWholeHalf) : Bytes(SharpBlend17MapWhole);
		return half ? Bytes(SharpBlend17MapHalf) : Bytes(SharpBlend17Map);
	}

	// The two real frames are all of their textures, by the stem's constants
	static bool WholeFrames(const uint32_t* s)
	{
		const auto whole = [s](size_t rect, size_t texel)
			{
				return !s[rect] && !s[rect + 1] && std::abs(std::bit_cast<float>(s[texel]) * float(s[rect + 2]) - 1.0f) < 1e-4f &&
					std::abs(std::bit_cast<float>(s[texel + 1]) * float(s[rect + 3]) - 1.0f) < 1e-4f;
			};
		return whole(0, 42) && whole(4, 44);
	}

	static Result Of(Kernels::State state)
	{
		return state == Kernels::State::Ready ? Result::Done : state == Kernels::State::Failed ? Result::Refused : Result::Later;
	}

	// XeFG's stem by a motion map (shaders/XeFGMotionMap.hlsl), without the textures it stores its four warps in: the sharper blend samples the ones it
	// reads itself. XeFG's own blend couldn't run after it, so only once the sharper one ran after this stem, which says that all it takes is there
	Result RecordStem(UINT x, UINT y, UINT z)
	{
		const uint32_t* const s = Constants(stem, StemWords);
		if (!s || !layout.low || context->blendedStem != stem.pso)
			return Result::Mismatch;

		const auto value = [s](size_t i) { return std::bit_cast<float>(s[i]); };
		const uint32_t width = s[12], height = s[13];
		// The splat has a cell for every motion vector, and the jitter takes no pixel past the map's border
		if (!width || !height || s[16] != width || s[17] != height || !(std::abs(value(22)) < 1.0f) || !(std::abs(value(23)) < 1.0f) ||
			!(value(StemTime) > 0.0f && value(StemTime) < 1.0f))
			return Result::Mismatch;

		const bool whole = WholeFrames(s);
		const std::span<const uint8_t> map = layout.inverted ? std::span<const uint8_t>(XeFGMotionMapInverted) : std::span<const uint8_t>(XeFGMotionMap);
		const std::span<const uint8_t> own = whole ? std::span<const uint8_t>(XeFGStemMap17Whole) : std::span<const uint8_t>(XeFGStemMap17);
		if (const Result ready = Of(Kernels::Have(context->kernels, context->device, { map, own, SharpProgram(true, whole), XeFGLastLayer })); ready != Result::Done)
			return ready;

		const D3D12_GPU_DESCRIPTOR_HANDLE mapInputs[] = { Descriptor(layout.srv[4]), Descriptor(layout.srv[5]), Descriptor(layout.srv[8]) };
		const D3D12_GPU_DESCRIPTOR_HANDLE inputs[] = { Descriptor(layout.srv[2]), Descriptor(layout.srv[3]), Descriptor(layout.srv[4]), Descriptor(layout.srv[6]),
			Descriptor(layout.cbv[2]), Descriptor(layout.cbv[3]), Descriptor(layout.cbv[4]), Descriptor(layout.uav) };
		const auto missing = [](const D3D12_GPU_DESCRIPTOR_HANDLE& d) { return !d.ptr; };
		const Context::View* const flowsOf = ViewOf(Descriptor(layout.srv[0]));
		if (std::ranges::any_of(mapInputs, missing) || std::ranges::any_of(inputs, missing) || !flowsOf)
			return Result::Mismatch;

		// Four words a cell, and one of border on each side
		if (!Buffer(context->motionMap, uint64_t(width + 2) * (height + 2) * 16))
			return Result::Later;

		static std::atomic_bool logged = false;
		if (!logged.exchange(true))
			Log::Info("XMX passes: the stem goes by a motion map of {}x{}, the sharper blend warps the frames itself", width, height);

		// The blend of the evaluation before read the map
		UavBarrier();
		Use(map);
		setConstants(list, 0, UINT(StemWords), s, 0);
		for (UINT i = 0; i < std::size(mapInputs); i++)
			setTable(list, 1 + i, mapInputs[i]);
		setUav(list, 1 + UINT(std::size(mapInputs)), context->motionMap->GetGPUVirtualAddress());
		// Groups of 16x16 cells
		dispatch(list, (width + 2 + 15) / 16, (height + 2 + 15) / 16, 1);
		UavBarrier();

		Use(own);
		setConstants(list, 0, UINT(StemWords), s, 0);
		setSrv(list, 1, flowsOf->address);
		for (UINT i = 0; i < std::size(inputs); i++)
			setTable(list, 2 + i, inputs[i]);
		setUav(list, 2 + UINT(std::size(inputs)), context->motionMap->GetGPUVirtualAddress());
		dispatch(list, x, y, z);
		return Result::Done;
	}

	// XeFG's blend as two passes: the network's last layer into a buffer of the mod's, and the sharper blend, which takes that and the weights from
	// buffers. why: what isn't as expected, for Mismatch
	Result RecordBlend(const char*& why)
	{
		const uint32_t* const s = Constants(stem, StemWords);
		why = "the stem isn't one that the mod knows";
		if (!s)
			return Result::Mismatch;

		const auto table = [this](UINT i) { return D3D12_GPU_DESCRIPTOR_HANDLE{ now.args.at(i).value }; };
		const Context::View* buffers[8]; // root parameters 2 to 9
		for (UINT i = 0; i < std::size(buffers); i++)
			if (buffers[i] = ViewOf(table(2 + i)); !buffers[i])
			{
				why = "a buffer of XeFG's blend wasn't found";
				return Result::Mismatch;
			}
		const auto& [weights, scalesOf, biases, headWeights, headScales, headBiases, low, features] = buffers;
		const Context::View* const flowsOf = ViewOf(Descriptor(layout.srv[0]));

		// The stem's rows have a border of a pixel on both sides, and so have those of the network's output at half of the size in between
		const uint32_t width = (frame.width + 1) / 2, height = (frame.height + 1) / 2, row = s[30], rows = s[31];
		const uint32_t lowRow = row / 2 + 1, lowRows = rows / 2 + 1;
		if (width < 1 || height < 1 || row < width + 2 || rows < height + 2 || row % 2 || rows % 2 || features->size != uint64_t(row) * rows * 16 ||
			low->size != uint64_t(lowRow) * lowRows * 16)
		{
			why = "XeFG's tensors have another size than expected";
			return Result::Mismatch;
		}

		// 20 outputs of the blend are 2 tiles of 16 or 3 of 8, 512 or 256 bytes each (shaders/XeFGCmWeights.hlsli)
		const bool wide = headWeights->size == 1024;
		if ((!wide && headWeights->size != 768) || weights->size != 9 * 512 || scalesOf->size < 64 || biases->size < 64 || headScales->size < 80 ||
			headBiases->size < 80)
		{
			why = "XeFG's weights have another size than expected";
			return Result::Mismatch;
		}
		const uint32_t tile[2] = { wide ? 32u : 256u, wide ? 64u : 32u };

		std::vector<D3D12_GPU_DESCRIPTOR_HANDLE> tables{ Descriptor(layout.srv[2]), Descriptor(layout.srv[3]), Descriptor(layout.srv[4]), Descriptor(layout.srv[6]),
			table(14) };
		if (!mapped)
			tables.insert(tables.end(), { Descriptor(layout.srv[8]), table(10), table(11), table(12), table(13) });
		const float t = std::bit_cast<float>(s[StemTime]);
		if (std::ranges::any_of(tables, [](const auto& d) { return !d.ptr; }) || (mapped && !flowsOf) || !(t > 0.0f && t < 1.0f))
		{
			why = "an input of the stem wasn't found";
			return Result::Mismatch;
		}

		const std::span<const uint8_t> program = SharpProgram(mapped, mapped && WholeFrames(s));
		if (const Result ready = Of(Kernels::Have(context->kernels, context->device, { XeFGLastLayer, program })); ready != Result::Done)
			return ready;
		if (!Buffer(context->lastLayer, uint64_t(width) * height * 16))
			return Result::Later;

		// shaders/SharpBlend.hlsl's. The picture is as large as the real frames', which can be a part of the output's size
		std::vector<uint32_t> constants{
			(std::min)(s[8], frame.width), (std::min)(s[9], frame.height), frame.baseX, frame.baseY, // the output's size and base
			s[0], s[1], s[4], s[5],     // the two real frames' bases
			s[2], s[3], s[6], s[7],     // and sizes
			s[42], s[43], s[44], s[45], // 1 / their textures' sizes
			s[12], s[13], s[32], s[33], // the motion vectors' size and base
			s[16], s[17], s[20], s[21], // the splat's size, the vectors' scale to it
			s[26], s[27], s[22], s[23], // a cell in output pixels, their offset
			std::bit_cast<uint32_t>(t / (1.0f - t)), layout.low ? 0u : 1u,
			tile[0], tile[1], width, 0u, // how the weights lie, the row of the last layer's buffer
			0u, 0u, 0u };
		if (mapped)
			constants.insert(constants.end(), { s[StemFlowRow], s[36], s[37], s[38], s[39], // the flow's row, its size and the output's that belongs to it
				s[10], s[11], s[47], s[StemTime] });                                         // 1 / the output's size, the flow's scale, the time
		else
			constants.push_back(layout.separate);

		static std::atomic_bool logged = false;
		if (!logged.exchange(true))
			Log::Info("XMX passes: Sharper motion: {}x{}, motion vectors {}x{}, {} bit floats, the network's last layer in tiles of {}", constants[0], constants[1],
				constants[16], constants[17], context->kernels->Half(context->device) ? 16 : 32, wide ? 16 : 8);

		// The blend of the evaluation before read this buffer through a UAV
		UavBarrier();
		Use(XeFGLastLayer);
		const uint32_t layer[] = { width, height, row, lowRow, tile[0], tile[1] };
		setConstants(list, 0, UINT(std::size(layer)), layer, 0);
		setSrv(list, 1, low->address);
		setSrv(list, 2, features->address);
		setSrv(list, 3, weights->address);
		setSrv(list, 4, scalesOf->address);
		setSrv(list, 5, biases->address);
		setUav(list, 6, context->lastLayer->GetGPUVirtualAddress());
		dispatch(list, (width + 7) / 8, (height + 7) / 8, 1);
		UavBarrier();

		Use(program);
		setConstants(list, 0, UINT(constants.size()), constants.data(), 0);
		setUav(list, 1, context->lastLayer->GetGPUVirtualAddress());
		setSrv(list, 2, headWeights->address);
		setSrv(list, 3, headScales->address);
		setSrv(list, 4, headBiases->address);
		for (UINT i = 0; i < tables.size(); i++)
			setTable(list, 5 + i, tables[i]);
		if (mapped)
		{
			setSrv(list, 10, flowsOf->address);
			setUav(list, 11, context->motionMap->GetGPUVirtualAddress());
		}
		// 8x8 threads of 2x2 pixels
		dispatch(list, (constants[0] + 15) / 16, (constants[1] + 15) / 16, 1);
		return Result::Done;
	}

	ID3D12Device* Device() const { return context->device; }

	void Viewed(ID3D12Resource* buffer, const D3D12_SHADER_RESOURCE_VIEW_DESC& desc, D3D12_CPU_DESCRIPTOR_HANDLE descriptor)
	{
		const auto& view = desc.Buffer;
		const uint64_t element = view.StructureByteStride ? view.StructureByteStride : view.Flags & D3D12_BUFFER_SRV_FLAG_RAW ? 4 :
			desc.Format == DXGI_FORMAT_R8_SINT || desc.Format == DXGI_FORMAT_R8_UINT || desc.Format == DXGI_FORMAT_R8_TYPELESS ? 1 : 0;
		if (element)
			context->views.push_back({ descriptor.ptr, buffer->GetGPUVirtualAddress() + view.FirstElement * element, view.NumElements * element });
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
		if (sharp && ok && hasStem && !blended)
		{
			context->blendedStem = nullptr;
			SharpFail("XeFG's blend isn't the one that the mod knows");
		}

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

	// While the splat waits nothing that XeFG sets up for the next pass is recorded: Resolve does it, once the splat's barriers are
	__declspec(noinline) bool PipelineSeen(Recording& r, ID3D12PipelineState*& pso)
	{
		pso = r.Pipeline(pso);
		return r.pending;
	}

	void STDMETHODCALLTYPE HookSetPipelineState(ID3D12GraphicsCommandList* list, ID3D12PipelineState* pso)
	{
		if (auto r = On(list); r && PipelineSeen(*r, pso))
			return;
		return setPipelineState(list, pso);
	}

	__declspec(noinline) bool RootSignatureSeen(Recording& r, ID3D12RootSignature* rootSignature)
	{
		r.RootSignature(rootSignature);
		return r.pending;
	}

	void STDMETHODCALLTYPE HookSetRootSignature(ID3D12GraphicsCommandList* list, ID3D12RootSignature* rootSignature)
	{
		if (auto r = On(list); r && RootSignatureSeen(*r, rootSignature))
			return;
		return setRootSignature(list, rootSignature);
	}

	__declspec(noinline) bool ArgSeen(Recording& r, UINT i, D3D12_ROOT_PARAMETER_TYPE type, uint64_t value)
	{
		r.now.args[i] = { type, value, {} };
		return r.pending;
	}

	void STDMETHODCALLTYPE HookSetTable(ID3D12GraphicsCommandList* list, UINT i, D3D12_GPU_DESCRIPTOR_HANDLE handle)
	{
		if (auto r = On(list); r && ArgSeen(*r, i, D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE, handle.ptr))
			return;
		return setTable(list, i, handle);
	}

	__declspec(noinline) bool ConstantsSeen(Recording& r, UINT i, UINT count, const void* values, UINT offset)
	{
		r.Constant(i, count, values, offset);
		return r.pending;
	}

	void STDMETHODCALLTYPE HookSetConstant(ID3D12GraphicsCommandList* list, UINT i, UINT value, UINT offset)
	{
		if (auto r = On(list); r && ConstantsSeen(*r, i, 1, &value, offset))
			return;
		return setConstant(list, i, value, offset);
	}

	void STDMETHODCALLTYPE HookSetConstants(ID3D12GraphicsCommandList* list, UINT i, UINT count, const void* values, UINT offset)
	{
		if (auto r = On(list); r && values && ConstantsSeen(*r, i, count, values, offset))
			return;
		return setConstants(list, i, count, values, offset);
	}

	void STDMETHODCALLTYPE HookSetCbv(ID3D12GraphicsCommandList* list, UINT i, D3D12_GPU_VIRTUAL_ADDRESS address)
	{
		if (auto r = On(list); r && ArgSeen(*r, i, D3D12_ROOT_PARAMETER_TYPE_CBV, address))
			return;
		return setCbv(list, i, address);
	}

	void STDMETHODCALLTYPE HookSetSrv(ID3D12GraphicsCommandList* list, UINT i, D3D12_GPU_VIRTUAL_ADDRESS address)
	{
		if (auto r = On(list); r && ArgSeen(*r, i, D3D12_ROOT_PARAMETER_TYPE_SRV, address))
			return;
		return setSrv(list, i, address);
	}

	void STDMETHODCALLTYPE HookSetUav(ID3D12GraphicsCommandList* list, UINT i, D3D12_GPU_VIRTUAL_ADDRESS address)
	{
		if (auto r = On(list); r && ArgSeen(*r, i, D3D12_ROOT_PARAMETER_TYPE_UAV, address))
			return;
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

	__declspec(noinline) void ViewSeen(Recording& r, ID3D12Resource* buffer, const D3D12_SHADER_RESOURCE_VIEW_DESC& desc, D3D12_CPU_DESCRIPTOR_HANDLE descriptor)
	{
		r.Viewed(buffer, desc, descriptor);
	}

	void STDMETHODCALLTYPE HookCreateSrv(ID3D12Device* device, ID3D12Resource* resource, const D3D12_SHADER_RESOURCE_VIEW_DESC* desc,
		D3D12_CPU_DESCRIPTOR_HANDLE descriptor)
	{
		if (recording && recording->sharp && recording->Device() == device && resource && desc && desc->ViewDimension == D3D12_SRV_DIMENSION_BUFFER)
			ViewSeen(*recording, resource, *desc, descriptor);
		return reinterpret_cast<CreateSrvFn>(devices.Original(device, 0))(device, resource, desc, descriptor);
	}

	bool HookDevice(ID3D12Device* device)
	{
		static const VtableHooks::Classes<1>::Hooks hooks{ { SlotCreateSrv, reinterpret_cast<void*>(&HookCreateSrv) } };
		return devices.Hook(device, hooks);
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
		if (!lists.Hook(list, hooks))
			return false;
		static std::atomic_bool told = false;
		if (VtableHooks::otherMethods.load(std::memory_order_relaxed) != 0u && !told.exchange(true))
			Log::Info("XMX passes: command lists don't all have the same methods here, this one is of type {}", static_cast<int>(list->GetType()));
		return true;
	}

	void Tell(Status now)
	{
		std::scoped_lock guard(statusLock);
		status = std::move(now);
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

bool XmxPasses::Wanted(bool setting) noexcept
{
	static const int environment = []
		{
			char value[4]{};
			return StandIn() ? 1 : GetEnvironmentVariableA("XEFG_XMX_PASSES", value, sizeof(value)) == 1 && (value[0] == '0' || value[0] == '1') ? value[0] - '0' : -1;
		}();
	return environment >= 0 ? environment == 1 : setting;
}

void XmxPasses::OnPipeline(ID3D12PipelineState* pso, ID3D12RootSignature* rootSignature, const void* blob, size_t size) noexcept
try
{
	if (!pso || !blob || std::ranges::none_of(Programs, [size](const Program& p) { return p.size == size; }))
		return;
	const uint64_t hash = Fnv(blob, size);
	const auto program = std::ranges::find_if(Programs, [&](const Program& p) { return p.size == size && p.hash == hash; });
	if (program != std::end(Programs) && (!program->known.standIn || StandIn()))
		Learn(pso, rootSignature, program->known, blob, size);
}
catch (...)
{
}

namespace
{
	// Where signature puts the registers that the stem's place is taken with
	StemLayout LayoutOf(const Known& known, const void* signature, size_t size)
	{
		StemLayout layout;
		layout.standIn = known.standIn, layout.low = known.low, layout.inverted = known.inverted, layout.separate = known.separate;
		ComPtr<ID3D12VersionedRootSignatureDeserializer> deserializer;
		const D3D12_VERSIONED_ROOT_SIGNATURE_DESC* desc = nullptr;
		if (FAILED(D3D12CreateVersionedRootSignatureDeserializer(signature, size, IID_PPV_ARGS(&deserializer))) ||
			FAILED(deserializer->GetRootSignatureDescAtVersion(D3D_ROOT_SIGNATURE_VERSION_1_1, &desc)) || !desc)
			return layout;

		for (UINT i = 0; i < desc->Desc_1_1.NumParameters; i++)
		{
			const auto& parameter = desc->Desc_1_1.pParameters[i];
			if (parameter.ParameterType != D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE)
				continue;
			UINT offset = 0;
			for (UINT k = 0; k < parameter.DescriptorTable.NumDescriptorRanges; k++)
			{
				const auto& range = parameter.DescriptorTable.pDescriptorRanges[k];
				if (range.OffsetInDescriptorsFromTableStart != D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND)
					offset = range.OffsetInDescriptorsFromTableStart;
				const auto put = [&](Place* places, UINT count)
					{
						for (UINT r = 0; r < count; r++)
							if (r >= range.BaseShaderRegister && r - range.BaseShaderRegister < range.NumDescriptors && places[r].parameter < 0)
								places[r] = { int32_t(i), offset + r - range.BaseShaderRegister };
					};
				if (range.RegisterSpace == 0 && range.RangeType == D3D12_DESCRIPTOR_RANGE_TYPE_SRV)
					put(layout.srv, UINT(std::size(layout.srv)));
				else if (range.RegisterSpace == 0 && range.RangeType == D3D12_DESCRIPTOR_RANGE_TYPE_CBV)
					put(layout.cbv, UINT(std::size(layout.cbv)));
				else if (range.RegisterSpace == 0 && range.RangeType == D3D12_DESCRIPTOR_RANGE_TYPE_UAV)
					put(&layout.uav, 1);
				offset += range.NumDescriptors;
			}
		}
		return layout;
	}
} // namespace

void XmxPasses::Learn(ID3D12PipelineState* pso, ID3D12RootSignature* rootSignature, const Known& known, const void* programSignature, size_t size)
{
	if (known.pass == Pass::Splat)
	{
		ComPtr<ID3D12Device> device;
		if (FAILED(pso->GetDevice(IID_PPV_ARGS(&device))))
			return;

		// It runs under the root signature XeFG sets, which has to be the very one it's created with. The one in XeFG's program can be another:
		// ReShade addons like RenoDX add parameters to those created through ReShade's device
		D3D12_COMPUTE_PIPELINE_STATE_DESC desc{};
		desc.pRootSignature = rootSignature;
		desc.CS = { known.padded.data(), known.padded.size() };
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

	if (known.pass == Pass::Stem)
	{
		const StemLayout layout = LayoutOf(known, programSignature, size);
		pso->SetPrivateData(LayoutId, sizeof(layout), &layout);
	}
	const uint32_t kind = static_cast<uint32_t>(known.pass);
	if (SUCCEEDED(pso->SetPrivateData(KindId, sizeof(kind), &kind)) && known.pass == Pass::Stem)
		stems++;
}

Seen XmxPasses::Count() noexcept { return { padded.load(), scales.load(), stems.load(), made.load() }; }

namespace
{
	__declspec(noinline) HRESULT CreateXeFGs(ID3D12Device* device, const D3D12_COMPUTE_PIPELINE_STATE_DESC* desc, REFIID riid, void** out)
	{
		const HRESULT hr = reinterpret_cast<CreatePipelineFn>(makers.Original(device, 0))(device, desc, riid, out);
		ComPtr<ID3D12PipelineState> pso;
		if (SUCCEEDED(hr) && out && *out && SUCCEEDED(static_cast<IUnknown*>(*out)->QueryInterface(IID_PPV_ARGS(&pso))))
		{
			made++;
			XmxPasses::OnPipeline(pso.Get(), desc->pRootSignature, desc->CS.pShaderBytecode, desc->CS.BytecodeLength);
		}
		return hr;
	}

	// As the lists' hooks: everyone else's calls go on as they came
	HRESULT STDMETHODCALLTYPE HookCreatePipeline(ID3D12Device* device, const D3D12_COMPUTE_PIPELINE_STATE_DESC* desc, REFIID riid, void** out)
	{
		if (const auto from = reinterpret_cast<uintptr_t>(_ReturnAddress()); desc && from >= xefgFrom && from < xefgTo)
			return CreateXeFGs(device, desc, riid, out);
		return reinterpret_cast<CreatePipelineFn>(makers.Original(device, 0))(device, desc, riid, out);
	}
} // namespace

bool XmxPasses::Watch(ID3D12Device* device, HMODULE xefg) noexcept
{
	if (!device || !xefg)
		return false;
	const auto base = reinterpret_cast<uintptr_t>(xefg);
	const auto dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
	const auto nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(base + dos->e_lfanew);
	xefgTo = base + nt->OptionalHeader.SizeOfImage;
	xefgFrom = base;
	static const VtableHooks::Classes<1>::Hooks hooks{ { SlotCreatePipeline, reinterpret_cast<void*>(&HookCreatePipeline) } };
	if (makers.Hook(device, hooks))
		return true;
	Log::Warn("XMX passes: the device can't be hooked, XeFG's own passes run");
	return false;
}

Status XmxPasses::Last()
{
	std::scoped_lock guard(statusLock);
	return status;
}

void XmxPasses::ClearStatus() noexcept
{
	std::scoped_lock guard(statusLock);
	status = Status{};
}

Context::Context(ID3D12Device* device, const Seen& before) : device(device), before(before), kernels(std::make_shared<Kernels>()) {}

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
	const std::string unknown = "this version of XeFG isn't one that the mod knows";
	const bool hasStem = seen.stems > owner->before.stems;
	if (frame.index == 1)
	{
		owner->sharpPair = frame.sharp && hasStem && !owner->sharpOff && frame.width && frame.height && owner->device && HookDevice(owner->device) ? frame.pair : 0;
		owner->views.clear();
	}
	const bool sharpened = owner->sharpPair && owner->sharpPair == frame.pair && !owner->sharpOff;
	if (!pad && !scaled && !sharpened)
	{
		owner->pair = 0;
		Tell({ 0, !owner->why.empty() ? owner->why : frame.scaleFlows && !known ? unknown : "", frame.sharp,
			!owner->sharpWhy.empty() ? owner->sharpWhy : frame.sharp && !hasStem ? unknown : "" });
		return;
	}
	if (!HookList(list))
	{
		static std::atomic_bool logged = false;
		if (!logged.exchange(true))
			Log::Warn("XMX passes: XeFG records into a command list class that can't be hooked, its own passes run");
		owner->pair = 0;
		Tell({ 0, "the command list can't be hooked", frame.sharp, "the command list can't be hooked" });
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
	current.sharp = sharpened;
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
	Tell({ ran, context->why, current.frame.sharp, context->sharpWhy });
	current = Recording{};
	context = nullptr;
	lock.unlock();
	return ran;
}

Scope::~Scope() { Finish(false); }
