#pragma once

#include "WaveMatrix.h"

#include "Platform.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

// Runs whole parts of XeFG's network with kernels of its own: on int8 cooperative matrices (once a self-test on the GPU found the
// layout the kernels need), on int8 dot products, or with its convolutions on NVIDIA's tensor cores through CUDA kernels (NvCuda.h, after
// a self-test too; the rest as on dot products): while
// XeFG records a frame into the game's command list, the dispatches of a ported part are captured instead of recorded
// (their bindings and root constants), and at the part's last one the port records its own chain, which reads XeFG's
// inputs and writes XeFG's output of that part through XeFG's own descriptors, same bits. XeFG's weights are repacked
// into the port's layouts on the GPU the first time. Ported: the coarse flow net (6468, 11764, 12068 x6, 6972) and
// the refinement flow net (16432, 20336, 20832 x6, 5860) and the fusion U-Net (47728 .. 35852, 12 dispatches).
// The kernels are created on a worker thread, a part runs XeFG's own shaders until all of its kernels are there.
// DLSSG_TO_XEFG_PORT=0 turns the port off for good
namespace NetworkPort
{
	// libxess_fg created pipeline state pso from shader blob (its own bytecode, before any replacement) and rootSignature,
	// the one it sets for it. replaced: it was created from Replacement's instead
	void OnPipeline(ID3D12PipelineState* pso, ID3D12RootSignature* rootSignature, const void* blob, size_t size, bool replaced);

	// The dll's shader for one of XeFG's (blob) that is replaced whatever the path, empty for every other: the flow
	// upsample, which then scales its flows (XeFGFlowUp.hlsl)
	std::span<const uint8_t> Replacement(ID3D12Device* device, const void* blob, size_t size);

	// XeFG has a new context on device, maybe of another size or variant, which can take other kernels: parts that ran XeFG's shaders
	// for one that couldn't be created are tried again
	void ContextCreated(ID3D12Device* device);

	// The pipeline of the shader Replacement gave couldn't be created on device, where XeFG's own runs from now on and
	// flows aren't scaled. why: for the log
	void ReplacementFailed(ID3D12Device* device, const char* why);

	// The sets of dot product kernels for RDNA2 on RADV beside the ones for every GPU, with the same outputs to the bit. On an
	// RX 6700M Fewer takes about 6% less time than Present, Tuned 1 to 3%
	enum class KernelSet : uint32_t
	{
		Present,
		Tuned, // other tiles, upsamples two bytes at a time and more of them inside the conv (shaders/PortDotRdna2.h)
		Fewer, // these, and U-Net layers with fewer products, made from XeFG's weights (Products.h)
	};
	constexpr uint32_t KernelSets = 3;

	// XeFG records into list between Begin and End on this thread; path: the wave matrices or dot products the port's
	// kernels use, None records XeFG's own dispatches. time: the generated frame's interpolation time when it isn't one of those
	// XeFG's 2X to 4X use, 0 when it is. XeFG's flow nets are only accurate at those, so for any other time they run
	// at 0.5 and the flow upsample scales their flows to it. DLSSG_TO_XEFG_FLOW_TIME=0 gives them the frame's time
	// instead
	//
	// pair: with a key, the generated frames of a pair share the flow nets when those run at 0.5 (time above 0): the
	// evaluation with first set runs them, the ones after it with the same key leave their dispatches out and scale the
	// flows XeFG's buffers still hold. They must be evaluations of the same two real frames on the same XeFG context
	struct Pair
	{
		const void* key = nullptr; // null: every evaluation runs the flow nets
		bool first = true;
	};

	//
	// paddedSplat: XeFG's motion vector splat is recorded as the dll's own (shaders/XeFGSplatPadded.hlsl), for depth
	// and motion vectors smaller than the output. DLSSG_TO_XEFG_PADDED_SPLAT=0 keeps XeFG's
	//
	// sharp: the generated frame's final blend is the dll's (shaders/SharpBlend.hlsl), which keeps the detail of moving
	// textures
	//
	// motionMap: with sharp, motion is looked up in a map where that can run. Cleaner UI needs it, with stillUi it does
	// whatever this says
	//
	// quarters: the depth says which quarters of a cell its pixels cover (shaders/HalfInputs.hlsl), for the padded splat and the
	// motion map. Only where QuartersUsable says so
	//
	// xefgUpsample: XeFG's flow upsample is its own shader, not the dll's (Replacement). For flows that aren't scaled
	//
	// stillUi: Cleaner UI. Interface that stays in its place between the two real frames is kept as it is and not taken along with the
	// scene (shaders/XeFGStillUi.hlsl), with sharp and where the map can run
	//
	// centre: of the game's image without interface where it gives one, the middle square, for crosshairs and hit markers
	// (shaders/XeFGCentre.hlsl). side 0: none
	struct Centre
	{
		ID3D12Resource* older = nullptr;
		ID3D12Resource* newer = nullptr;
		uint32_t from[2]{}; // its first pixel in the output
		uint32_t side = 0;
		uint32_t format = 0; // XeFGCentre.hlsl's
	};
	// The square's side for an output: 256 at 1440p. Rows of whole 256 bytes, what a copy to a buffer takes. 0: too small for one
	constexpr uint32_t CentreSide(uint32_t width, uint32_t height)
	{
		const uint32_t side = (height * 8 / 45 + 32) / 64 * 64;
		return side < 128 ? (height >= 256 && width >= 256 ? 128u : 0u) : side > width ? 0u : side;
	}
	struct StillUi
	{
		bool on = false;
		bool first = true; // of the pair's evaluations
		uint32_t strength = 100; // the tab's, in %, up to 200
		bool overlay = false; // colors what is marked
		Centre centre;
	};
	//
	// model: 16 is XeFG's multi-frame network. Only its U-Net runs on the port's kernels, and sharp and the scaled flows aren't for it
	//
	// choice: what runs in the place of what always does, any real frame can have another. All give the same frames. A kernel that
	// isn't there yet or can't be created leaves what always runs
	struct Choice
	{
		KernelSet kernels = KernelSet::Present; // see DefaultKernels
		// The motion map, the stem and the blend with their reads asked for together
		bool newPasses = false;
		bool trial = false;   // only a test asks for this: see EndTrials

		bool operator==(const Choice&) const = default;
	};
	void Begin(ID3D12GraphicsCommandList* list, WaveMatrix::Path path, float time, Pair pair = {}, bool paddedSplat = false,
		bool sharp = false, bool motionMap = true, bool quarters = false, bool xefgUpsample = false, StillUi stillUi = {}, Choice choice = {},
		uint32_t model = 18);

	// Whether Choice::newPasses is known to be faster on the device's GPU: on AMD's RDNA2, RDNA3 and RDNA4 and NVIDIA's RTX 50. By
	// 0.7 to 1.7% in six tests on an RX 6700M, an RX 6650 XT and an RX 7900 XT, 1 to 2% on an RX 9070 XT, and 2.2% in one test on an
	// RTX 5070 Ti
	bool NewPasses(ID3D12Device* device);

	// There are sets beside Present on device for that path
	bool HasKernelSets(ID3D12Device* device, WaveMatrix::Path path);
	// The one that is known to be the fastest on the device's GPU
	KernelSet DefaultKernels(ID3D12Device* device);
	// The first Begin that asks for one has it made, on the worker. Then what each of its layers writes is compared with the
	// present kernels' on the GPU, in three generated frames, and a kernel that couldn't be created or gives anything else is
	// replaced by the present one. Until that is through Present runs, whatever Begin gets, and this is false. Only another size,
	// device or set asked for is a reason to do it again. True while nobody asked
	bool KernelSetsSettled();
	// What that found: how many layers' outputs were alike, and which of them run on present kernels after all and why. Empty while
	// nobody asked
	std::string KernelSetsCheck();

	// The test is over. With the next evaluation all goes that only trials asked for: kernels, the sets above, counters
	void EndTrials();

	// What kernels that couldn't be created on device were for, for the test's line. Lost: another one, not of the port's
	std::string NotCreated(ID3D12Device* device);
	void Lost(ID3D12Device* device, const char* what);

	// The last generated frame of the sharp blend had the padded splat and the motion map, which can both take quarters
	bool QuartersUsable();

	// What of the dll's ran between Begin and End, which says it
	enum Ran : uint32_t
	{
		RanPart = 1u << 0, // the port's kernels for the network's first part, the next bits for the others
		RanSharp = 1u << 3,
		RanMap = 1u << 4,
		RanClean = 1u << 5, // Cleaner UI, whether or not it found any
		RanSplat = 1u << 6, // the padded one
		RanScaled = 1u << 7, // flows of nets that ran at 0.5
		RanShared = 1u << 8, // those of the pair's first evaluation, the nets were left out
		RanQuarters = 1u << 9, // the splat and the map by quarters of a cell
		RanTuned = 1u << 10, // kernels only KernelSet::Tuned has
		RanFewer = 1u << 11, // and Fewer
		RanGrouped = 1u << 13, // the motion map and what goes by it with Choice::newPasses
		RanGroupedInputs = 1u << 14, // and the inputs' lowering
	};
	uint32_t End();

	// The caller is done with the dll for now: what the port has on its device goes to DeferredDestroy. DropReleased, once
	// that is through and XeFG's contexts are gone with it, lets go of XeFG's pipelines. A device the game releases then ends,
	// D3D12 gives the same one out again as long as anything holds it
	void Shutdown();
	void DropReleased();

	// Drops everything the port holds of device (kernels, buffers, XeFG's pipelines, what failed on it) and waits for the
	// worker to be done with it: for a device whose owner is about to destroy what it stands on (D3D12OnVk)
	void Release(ID3D12Device* device);

	// The subgroup size one of the port's SPIR-V kernels (blob) is built for: the dot product kernels' own, 32 for the
	// others, whose 16x16x16 cooperative matrices are spread over 32 invocations
	uint32_t SubgroupSize(const void* blob);

	// The cooperative matrix self-test found another layout than the kernels' on device, or never answered: they stay off
	// there. Remembered for as long as the device is there, wherever XeFG runs meanwhile, and so is CudaFailed
	bool MatricesFailed(ID3D12Device* device);

	// Something of the CUDA kernels failed on device (a kernel's creation, a launch, the self-test): XeFG's shaders run
	// there while they stay the path, so Auto goes on to what it has after them
	bool CudaFailed(ID3D12Device* device);

	// How many of the network's 3 parts (coarse flow net, refinement flow net, fusion U-Net) the port's kernels ran
	// when XeFG last recorded them
	uint32_t PortedParts();
	constexpr uint32_t Parts = 3;

	constexpr const char* PathName(WaveMatrix::Path path)
	{
		using enum WaveMatrix::Path;
		return path == CooperativeMatrix ? "cooperative matrices" : path == DotProduct ? "int8 dot products"
			: path == Cuda ? "CUDA kernels" : "XeFG's shaders";
	}

	// Kernels created of the ones queued since the queue was last empty, 0 of 0 when idle
	struct KernelProgress
	{
		uint32_t done = 0;
		uint32_t total = 0;
	};

	KernelProgress Progress();
} // namespace NetworkPort
