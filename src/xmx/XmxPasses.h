#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
// Ported from upstream dlssg-to-xefg (src/NetworkPort.cpp: BeginCm and what goes with it, commit 39dcd73, FakeMichau, GPL-3.0), see NOTICE.md.

#include <d3d12.h>
#include <wrl/client.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <vector>

// XeFG's own XMX network (model 17, "XMX (native)", Intel GPUs with XMX, DirectX 12) with passes of the mod's.
//
// The flow nets and the flow upsample are CM kernels there: XeFG makes their pipelines through Intel's driver extension, so their programs
// aren't seen, and their time is in constant buffers. Only two of its passes are HLSL, the splat of the motion vectors and the stem, and they're
// the only others that take the time, in root constants.
//
// - Flows once for a pair: XeFG gets 0.5 as every frame's time, and the splat and the stem get the real one back here. The flows are scaled in
//   place just before the stem reads them. The splat comes before the stem and doesn't tell the time that it's for, so it waits for the stem:
//   what the two and the flows get always belongs together. All but the first frame of a pair then leave the flow nets out: their buffers
//   still hold what the first one wrote.
// - The padded splat (MfgPort/XeFGSplatPadded.hlsl) in place of XeFG's, where motion vectors are smaller than the output.
// - Sharper motion: the stem goes by a map of the motion, and the blend, which is one CM kernel with the network's last layer, is two passes of the
//   mod's (shaders/XeFGLastLayer.hlsl, shaders/SharpBlend.hlsl). They take XeFG's weights, by the views that XeFG writes for its own kernel.
//   XeFG's own stem runs until the sharper blend ran after it, so that XeFG's blend always finds what it reads.
//
// Anything unexpected: the frame at hand is XeFG's own at the time it ran at, and from the next one on XeFG gets its own times again.
namespace XmxPasses
{
	// The frame that is about to be generated
	struct Frame
	{
		uint64_t pair = 0;       // another number for every two real frames, never 0
		uint32_t index = 1;      // of count, from 1
		uint32_t count = 1;
		float time = 0.0f;       // what was asked for, 0: index / (count + 1)
		bool padSplat = false;   // its inputs are smaller than the output
		bool scaleFlows = false; // flows once for a pair is allowed: XeFG takes a time
		bool shareFlows = false; // and the pair's other frames leave the flow nets out
		bool sharp = false;      // Sharper motion, where XeFG composes no interface and draws no lines. A pair goes by its first frame
		uint32_t width = 0;      // the output's, which XeFG's context was made for
		uint32_t height = 0;
		uint32_t baseX = 0, baseY = 0; // of the picture in it
	};

	// What of the above ran in a frame
	enum Ran : uint32_t
	{
		RanSplat = 1u << 0,
		RanScaled = 1u << 1, // flows of nets that ran at 0.5
		RanShared = 1u << 2, // those of the pair's first frame
		RanSharp = 1u << 3,  // the sharper blend
		RanMap = 1u << 4,    // and the stem before it by the motion map
	};

	// Before a context of the XMX network is made: from now on OnPipeline gets the pipelines that xefg, XeFG's dll, creates on device. The other
	// networks' come from cuda_route.cpp, whose hooks aren't there on an Intel card. False: device can't be hooked
	bool Watch(ID3D12Device* device, HMODULE xefg) noexcept;

	// XeFG created a compute pipeline. Only the ones of the XMX network are looked at. The mod's hang on them and go with them
	void OnPipeline(ID3D12PipelineState* pso, ID3D12RootSignature* rootSignature, const void* blob, size_t size) noexcept;

	// What OnPipeline does with one that it knows, for the test (tests/xmx)
	enum class Pass : uint32_t { None, Splat, Stem };
	struct Known
	{
		Pass pass = Pass::None;
		std::span<const uint8_t> padded = {}; // a splat's
		bool standIn = false;                 // model 18's, see StandIn
		bool low = false;                     // a stem for motion vectors smaller than the output
		bool inverted = false;                // depth 1 is near
		bool separate = false;                // for 10-bit outputs: one of the warps is in a texture of its own
	};
	// signature: a program with its root signature in it, or a root signature alone
	void Learn(ID3D12PipelineState* pso, ID3D12RootSignature* rootSignature, const Known& known, const void* signature, size_t size);

	// XEFG_XMX_PASSES=18, for the tests: model 18's evaluations go through here too. It has the same passes in the same order, on any graphics card
	bool StandIn() noexcept;
	// The setting, or XEFG_XMX_PASSES where that is 0 or 1
	bool Wanted(bool setting) noexcept;

	// Pipelines known so far. A context only counts what came since it was begun
	struct Seen
	{
		uint32_t padded = 0, scales = 0, stems = 0;
		uint32_t made = 0; // all that XeFG created under Watch
	};
	Seen Count() noexcept;

	// What the last frame had, and why something is off, empty: nothing is. For the menu
	struct Status
	{
		uint32_t ran = 0;
		std::string why;
		bool sharp = false; // it was asked for
		std::string sharpWhy;
	};
	Status Last();
	void ClearStatus() noexcept;

	struct Recording;
	struct Kernels;

	constexpr size_t FlowPasses = 22; // of an evaluation: the flow nets', the last is the flow upsample

	// Of one XeFG context, to be destroyed with it
	class Context
	{
	public:
		// device: that XeFG's context is on. before: Count from before it was made
		Context(ID3D12Device* device, const Seen& before);

		bool CanPad() const noexcept { return Count().padded > before.padded; }
		// XeFG failed, or a list with a frame on it isn't submitted: nothing is shared with the frames after it
		void Forget() noexcept;

	private:
		friend class Scope;
		friend struct Recording;

		// A buffer of XeFG's in the heap that its passes read
		struct View
		{
			SIZE_T descriptor = 0; // where XeFG wrote it
			D3D12_GPU_VIRTUAL_ADDRESS address = 0;
			uint64_t size = 0;
		};

		std::mutex busy; // an evaluation at a time: the DIRECT queue's bridge records on the game's submitting thread
		ID3D12Device* const device;
		const Seen before;
		bool flowsOff = false, shareOff = false;
		std::string why;

		// The pair whose flows the nets' buffers hold, and the pipelines that wrote them. Only compared, XeFG owns them
		uint64_t pair = 0;
		std::array<ID3D12PipelineState*, FlowPasses> pipelines{};

		// Sharper motion's. XeFG writes the views in a pair's first evaluation, for all of them
		bool sharpOff = false;
		std::string sharpWhy;
		uint64_t sharpPair = 0;                      // the pair that has it
		ID3D12PipelineState* blendedStem = nullptr;  // the stem that the sharper blend ran after the last time
		std::vector<View> views;
		std::shared_ptr<Kernels> kernels;
		Microsoft::WRL::ComPtr<ID3D12Resource> motionMap, lastLayer;
		uint64_t memoryAt = 0;                       // after a failed allocation the tick from which on the next one is tried
	};

	// Around XeFG::Execute, inside of XmxUploads::Scope
	class Scope
	{
	public:
		// context: null for another network
		Scope(Context* context, ID3D12GraphicsCommandList* list, const Frame& frame);
		~Scope();
		Scope(const Scope&) = delete;
		Scope& operator=(const Scope&) = delete;

		// The time that XeFG has to be given, where asked is what it would get
		float Time(float asked) const noexcept { return flows ? 0.5f : asked; }
		// XeFG is through. ok: it took the frame. Returns Ran
		uint32_t Finish(bool ok);

	private:
		Context* context = nullptr;
		std::unique_lock<std::mutex> lock;
		bool flows = false;
	};
} // namespace XmxPasses
