#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
// Ported from upstream dlssg-to-xefg (src/NetworkPort.cpp: BeginCm and what goes with it, commit 39dcd73, FakeMichau, GPL-3.0), see NOTICE.md.

#include <d3d12.h>
#include <wrl/client.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>

// XeFG's own XMX network (model 17, "XMX (native)", Intel GPUs with XMX, DirectX 12) with two passes of the mod's.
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
	};

	// What of the above ran in a frame
	enum Ran : uint32_t
	{
		RanSplat = 1u << 0,
		RanScaled = 1u << 1, // flows of nets that ran at 0.5
		RanShared = 1u << 2, // those of the pair's first frame
	};

	// XeFG created a compute pipeline. Only the ones of the XMX network are looked at. The mod's hang on them and go with them
	void OnPipeline(ID3D12PipelineState* pso, ID3D12RootSignature* rootSignature, const void* blob, size_t size) noexcept;

	// XEFG_XMX_PASSES=18, for the tests: model 18's evaluations go through here too. It has the same passes in the same order, on any graphics card
	bool StandIn() noexcept;

	// Pipelines known so far. A context only counts what came since it was begun
	struct Seen
	{
		uint32_t padded = 0, scales = 0, stems = 0;
	};
	Seen Count() noexcept;

	// What the last frame had, and why something is off, empty: nothing is. For the menu
	struct Status
	{
		uint32_t ran = 0;
		std::string why;
	};
	Status Last();
	void ClearStatus() noexcept;

	struct Recording;

	constexpr size_t FlowPasses = 22; // of an evaluation: the flow nets', the last is the flow upsample

	// Of one XeFG context, to be destroyed with it
	class Context
	{
	public:
		// before: Count from before the context was made
		explicit Context(const Seen& before) : before(before) {}

		bool CanPad() const noexcept { return Count().padded > before.padded; }
		// XeFG failed, or a list with a frame on it isn't submitted: nothing is shared with the frames after it
		void Forget() noexcept;

	private:
		friend class Scope;
		friend struct Recording;

		std::mutex busy; // an evaluation at a time: the DIRECT queue's bridge records on the game's submitting thread
		const Seen before;
		bool flowsOff = false, shareOff = false;
		std::string why;

		// The pair whose flows the nets' buffers hold, and the pipelines that wrote them. Only compared, XeFG owns them
		uint64_t pair = 0;
		std::array<ID3D12PipelineState*, FlowPasses> pipelines{};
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
