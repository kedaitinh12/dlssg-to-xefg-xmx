// SPDX-License-Identifier: GPL-3.0-or-later
//
// Trimmed upstream dlssg-to-xefg D3D12 NetworkPort for Model 18
// (coarse flow net, refinement flow net, fusion U-Net; INT8 DP4A DotProduct + SM 6.10 LinAlg DXIL).
// Ported from upstream dlssg-to-xefg src/NetworkPort.cpp (2026-12-13 / #207).
//
// Key adaptations:
// - D3D12 DotProduct and SM 6.10 LinAlg paths (no AmdIntrinsics, CooperativeMatrix, SPIR-V, or vkd3d).
// - Zero command-list or device vtable hooking; receives events from wmma_route.cpp and cuda_route.cpp.
// - Per-part kernel creation failure isolation: if CreateRootSignature or CreateComputePipelineState
//   fails for a kernel, only the affected part(s) fall back to XeFG stock shaders (logged once).
// - A kernel that the driver crashed in counts as one that failed, from the next session on (KernelAllowed, Dp4aPort.h).
// - The faster kernels run where they are faster by the graphics card's own clock (KernelTrialPolicy.h). There can be more than one set of them:
//   an RX 6000 on DX12 has Delta-FG's and upstream's in waves of 64, and each of the three networks keeps the quickest.
// - So does this port, for each of the three networks: where it takes longer than what the card ran before, the dispatches go through untouched.

#include "Dp4aNetworkPort.h"
#include "Aco/AcoRdna2Policy.h"
#include "Aco/AcoUNetD3d12.h"
#include "AdapterArch.h"
#include "Cuda/cuda_route.h"
#include "DeltaFgPayload.h"
#include "Dp4aFastKernels.h"
#include "Dp4aPerformancePolicy.h"
#include "Dp4aPort.h"
#include "KernelCreate.h"
#include "KernelTimes.h"
#include "KernelTrialPolicy.h"
#include "Sha256.h"
#include "UNetProducts.h"
#include "../Timing/FeatureMeasure.h"

#if defined(_WIN32) || defined(XEFG_LINUX_SYNTAX_CHECK)
#include "Dp4aShaders/PortDot.h"

#ifndef XEFG_LINUX_SYNTAX_CHECK
#include "Dp4aShaders/PortCoarse.h"
#include "Dp4aShaders/PortConvLinAlg.h"
#include "Dp4aShaders/PortConvLinAlgK32.h"
#include "Dp4aShaders/PortConvLinAlgK32Emu.h"
#include "Dp4aShaders/PortConvLinAlgK32EmuRtx50.h"
#include "Dp4aShaders/PortConvLinAlgK32Rtx50.h"
#include "Dp4aShaders/PortDotDxil.h"
#include "Dp4aShaders/PortHead16.h"
#include "Dp4aShaders/PortLinAlgK32Emu.h"
#include "Dp4aShaders/PortRefine.h"
#include "Dp4aShaders/PortRefineDot.h"
#include "Dp4aShaders/PortRefineLinAlg.h"
#include "Dp4aShaders/PortSums.h"
#include "Dp4aShaders/PortUNetLinAlg.h"
#include "Dp4aShaders/PortUNetLinAlgK32.h"
#include "Dp4aShaders/PortUNetLinAlgK32Emu.h"
#include "Dp4aShaders/PortUNetLinAlgK32EmuRtx50.h"
#include "Dp4aShaders/PortUNetLinAlgK32Rtx50.h"
#include "Dp4aShaders/PortUNetScale.h"
#include "Dp4aShaders/PortUNetUp.h"
#else
// Lightweight stubs for Linux check_syntax.sh so multi-MB DXIL headers are not parsed by g++/clang++.
#ifndef PORT_UNET_VARIANT
#define PORT_UNET_VARIANT
#include <cstddef>
struct PortUNetVariant { const uint8_t* blob; size_t size; uint32_t MT, NT, WAVES; bool fused; };
#endif
namespace
{
inline constexpr uint8_t PortCoarseIn[4]{};
inline constexpr uint8_t PortCoarseHead[4]{};
inline constexpr uint8_t PortRepack6468[4]{};
inline constexpr uint8_t PortRepackConv[4]{};
inline constexpr uint8_t PortRepackConvK32[4]{};
inline constexpr uint8_t PortRepackParams[4]{};
inline constexpr uint8_t PortRepackHead[4]{};
inline constexpr uint8_t PortRepackHeadBias[4]{};
inline constexpr uint8_t PortRepack16432[4]{};
inline constexpr uint8_t PortHead16[4]{};
inline constexpr uint8_t PortRepackHead16[4]{};
inline constexpr uint8_t PortRepackUNet[4]{};
inline constexpr uint8_t PortRepackUNetK32[4]{};
inline constexpr uint8_t PortRepackUNetParams[4]{};
inline constexpr uint8_t PortRefineInDot[4]{};
inline constexpr uint8_t PortRefineInLinAlg[4]{};
inline constexpr uint8_t PortRefineInLinAlgK32[4]{};
inline constexpr uint8_t PortRefineInLinAlgK32Emu[4]{};
inline constexpr uint8_t PortRefineHead[4]{};
inline constexpr uint8_t PortTensorSums[4]{};
inline constexpr uint8_t PortTextureSums[4]{};
inline constexpr uint8_t PortUNetUp[4]{};
inline constexpr uint8_t PortUNetUpTex[4]{};
inline constexpr PortDotConv PortDotDxilConvs[2][4][3]{};
inline constexpr PortUNetDotVariant PortUNetDotDxilLayers[2][3][12]{};
inline constexpr uint8_t PortUNetDown[4]{};
inline constexpr uint8_t PortUNetUpscale[4]{};
struct PortUNetScaleLayers { PortUNetDotVariant first, last; };
inline constexpr PortUNetScaleLayers PortUNetScaleDxilLayers[2][3]{};
#define XEFG_STUB_LINALG_CONV_FAMILY(prefix) \
	inline constexpr uint8_t prefix##In224Small[4]{}; \
	inline constexpr uint8_t prefix##In224Medium[4]{}; \
	inline constexpr uint8_t prefix##In224Large[4]{}; \
	inline constexpr uint8_t prefix##Stride2In112Small[4]{}; \
	inline constexpr uint8_t prefix##Stride2In112Medium[4]{}; \
	inline constexpr uint8_t prefix##Stride2In112Large[4]{}; \
	inline constexpr uint8_t prefix##In64Small[4]{}; \
	inline constexpr uint8_t prefix##In64Medium[4]{}; \
	inline constexpr uint8_t prefix##In64Large[4]{}; \
	inline constexpr uint8_t prefix##Stride2In32Small[4]{}; \
	inline constexpr uint8_t prefix##Stride2In32Medium[4]{}; \
	inline constexpr uint8_t prefix##Stride2In32Large[4]{}
XEFG_STUB_LINALG_CONV_FAMILY(PortConvLinAlg);
XEFG_STUB_LINALG_CONV_FAMILY(PortConvLinAlgK32);
XEFG_STUB_LINALG_CONV_FAMILY(PortConvLinAlgK32Rtx50);
XEFG_STUB_LINALG_CONV_FAMILY(PortConvLinAlgK32Emu);
XEFG_STUB_LINALG_CONV_FAMILY(PortConvLinAlgK32EmuRtx50);
#undef XEFG_STUB_LINALG_CONV_FAMILY
inline constexpr PortUNetVariant PortUNetLinAlgLayers[3][12]{};
inline constexpr PortUNetVariant PortUNetLinAlgK32Layers[3][12]{};
inline constexpr PortUNetVariant PortUNetLinAlgK32Rtx50Layers[3][12]{};
inline constexpr PortUNetVariant PortUNetLinAlgK32EmuLayers[3][12]{};
inline constexpr PortUNetVariant PortUNetLinAlgK32EmuRtx50Layers[3][12]{};
} // namespace
#endif

#include <wrl/client.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace xefg_dp4a_port
{
namespace
{
using Microsoft::WRL::ComPtr;

constexpr uint32_t kParts = xefg_dp4a_perf::kDotPortTotalParts; // 0=coarse, 1=refine, 2=unet
constexpr uint32_t kMostFlowLayers = 11u;
// Of either flow network: its input's layer, one of stride 2, 3x3 convs and its head, eight of them for model 16 and six for model 18
constexpr uint32_t FlowLayers(int32_t model) noexcept { return model == xefg_network_port::kPortedXmxModel ? 11u : 9u; }
constexpr uint32_t kUNetLayers = 12u;

enum class Layer : uint8_t
{
	CoarseIn,
	CoarseDown,
	CoarseConv,
	CoarseHead,
	RefineIn,
	RefineDown,
	RefineConv,
	RefineHead,
	UNet0,
	UNet1,
	UNet2,
	UNet3,
	UNet4,
	UNet5,
	UNet6,
	UNet7,
	UNet8,
	UNet9,
	UNet10,
};

struct Known
{
	size_t size;
	uint64_t hash;
	Layer layer;
	uint32_t clamp;
};

// XeFG 1.3.4 Model-18 shaders (AMD and generic sets; FlowUp is handled by wmma_route).
constexpr Known kKnownShaders[] = {
	{ 6468,  0x021b07c6f988f1b3ULL, Layer::CoarseIn,   65536 },
	{ 11764, 0xd4442f2667a7866cULL, Layer::CoarseDown, 131072 },
	{ 12068, 0x1f938761d8d596fbULL, Layer::CoarseConv, 65536 },
	{ 12068, 0xff2addc12427364cULL, Layer::CoarseConv, 131072 },
	{ 6972,  0x230a9c2c11eaaf3eULL, Layer::CoarseHead, 131072 },
	{ 16432, 0x060fddff6d47a1b9ULL, Layer::RefineIn,   131072 },
	{ 20336, 0x84c9f8bc7a65a6e8ULL, Layer::RefineDown, 131072 },
	{ 20832, 0x8fa295ed29c0e8feULL, Layer::RefineConv, 65536 },
	{ 20832, 0x4716f16ed792e49fULL, Layer::RefineConv, 131072 },
	{ 5860,  0x70ecb216a19116adULL, Layer::RefineHead, 131072 },
	{ 7004,  0xba22b3367bf2b905ULL, Layer::CoarseIn,   65536 },
	{ 13592, 0x2c92381e99dfe77dULL, Layer::CoarseDown, 131072 },
	{ 13704, 0x11e9e499a6cc469eULL, Layer::CoarseConv, 65536 },
	{ 13704, 0xf751af3965a7e809ULL, Layer::CoarseConv, 131072 },
	{ 18264, 0x39a241b9b28c52e6ULL, Layer::RefineIn,   131072 },
	{ 23508, 0xce3d0c05362738f7ULL, Layer::RefineDown, 131072 },
	{ 23912, 0xadd67a1f7bdd508aULL, Layer::RefineConv, 65536 },
	{ 23912, 0xacdcb7bf292678d8ULL, Layer::RefineConv, 131072 },
	// Model 16's flow networks, which have the programs with 131072 of the middle layers in common with model 18's. The clamp is 2^31 / 2^shift
	// everywhere, as it is in cuda_layers.h
	{ 9204,  0x5e189d8a81460728ULL, Layer::CoarseIn,   131072 },
	{ 15788, 0x7f4199616a67be6dULL, Layer::CoarseDown, 65536 },
	{ 15948, 0x81e9a5303a944296ULL, Layer::CoarseConv, 262144 },
	{ 15948, 0xf50bdd3c5aa3bb06ULL, Layer::CoarseConv, 524288 },
	{ 7332,  0x497868e3a255bc4aULL, Layer::CoarseHead, 131072 },
	{ 20372, 0x5cf8f2083ee5c33eULL, Layer::RefineIn,   131072 },
	{ 26164, 0xbd23d6b85a99917bULL, Layer::RefineConv, 131072 },
	{ 26164, 0xee61bd0be41f0940ULL, Layer::RefineConv, 262144 },
	{ 6848,  0xe534f9caaeda6089ULL, Layer::RefineHead, 65536 },
	// The U-Net, the same programs for both models
	{ 47728, 0xe1baf9b34c7b55d1ULL, Layer::UNet0,      0 },
	{ 53304, 0xc186d009be4ccbd1ULL, Layer::UNet1,      0 },
	{ 54196, 0x10c80c9b41dc5a1fULL, Layer::UNet2,      0 },
	{ 54224, 0x4aad591e03412844ULL, Layer::UNet3,      0 },
	{ 56256, 0x48ee9d2890e51bd3ULL, Layer::UNet4,      0 },
	{ 57376, 0x7f5d33a6c12587b0ULL, Layer::UNet5,      0 },
	{ 56280, 0xa363875501e17d22ULL, Layer::UNet6,      0 },
	{ 57372, 0x82deeaebb53c1497ULL, Layer::UNet7,      0 },
	{ 35316, 0xcab87d4c156b9173ULL, Layer::UNet8,      0 },
	{ 35852, 0x1f9af5ebb3b64e33ULL, Layer::UNet9,      0 },
	{ 28764, 0xb162cac2c4a02dadULL, Layer::UNet10,     0 },
};

constexpr uint32_t PartOf(Layer layer) noexcept
{
	return layer <= Layer::CoarseHead ? 0u : layer <= Layer::RefineHead ? 1u : 2u;
}

struct Range
{
	D3D12_DESCRIPTOR_RANGE_TYPE type;
	UINT base, count, space, offset;
};

struct Param
{
	D3D12_ROOT_PARAMETER_TYPE type;
	UINT reg = 0, space = 0;
	std::vector<Range> ranges;
};

struct Shader
{
	Layer layer;
	uint32_t clamp;
	std::vector<Param> params;
	ComPtr<ID3D12PipelineState> pso;
};

struct Arg
{
	D3D12_ROOT_PARAMETER_TYPE type = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
	uint64_t value = 0;
	std::vector<uint32_t> constants;
};

struct Capture
{
	const Shader* shader = nullptr;
	ID3D12RootSignature* rootSignature = nullptr;
	ID3D12PipelineState* pso = nullptr;
	std::map<UINT, Arg> args;
	UINT groups[3]{};
};

// A part whose dispatches go to the list as they come, because it's the turn of the way without the port, or because that one has won
struct Untouched
{
	static constexpr uint32_t kNone = ~0u;
	uint32_t part = kNone, dispatches = 0u;
	bool last = false; // the dispatch that comes now is the part's last one
};

// The sets of kernels that a part can run, by their numbers in KernelContest. Vulkan has one faster set, which is 1 whatever it is
constexpr uint32_t kUsual = 0u, kDeltaFg = 1u, kWave64 = 2u, kLoops = 3u, kAco = 4u, kSets = 5u; // kLoops: Delta-FG's for the motion networks with loops (kLoopItems)
// kAco: machine code for RDNA 2 by ACO, Mesa's compiler (Aco/AcoRdna2Policy.h), which AMD's driver takes as it is. All of the layers but those with XeFG's textures
static_assert(kSets <= xefg_dp4a_perf::KernelContest::kMost);
constexpr const char* kSetNames[kSets] = { "usual", "delta_fg", "wave64", "loops", "aco" }; // for the log
constexpr uint8_t SetBit(uint32_t set) noexcept { return static_cast<uint8_t>(1u << set); }

struct Recording
{
	ID3D12GraphicsCommandList* list = nullptr;
	CmdListOrig orig{};
	RunConfig cfg{};
	ID3D12PipelineState* pso = nullptr;
	ID3D12RootSignature* rootSignature = nullptr;
	const Shader* shader = nullptr;
	std::map<UINT, Arg> args;
	std::vector<Capture> captured;
	const xefg_dp4a_fast::Kernels* sets[kSets]{};  // DX12: the faster ones that may run
	const xefg_dp4a_fast::Kernels* fast = nullptr; // the one of them that a part is recorded by. Null: only upstream's kernels, in waves of RunConfig::dotWaveSize
	uint32_t set = kUsual;                         // and its number, on Vulkan too
	bool suspended = false; // gModel16Suspended as it began: it may change on another thread halfway
	bool trial = false; // the part that was just recorded ran faster kernels that have yet to be compared
	bool faster = false; // and whether it ran any at all
	bool timed = false;  // and whether it and the usual ones are being timed against each other
	bool rivals = false; // and whether it has any that can run
	Untouched untouched;
	uint32_t turn = 0u;                                 // KernelTrial::Turn::tag of the part that is being captured, or goes through untouched
	uint32_t place = xefg_dp4a_perf::KernelTimes::kNone; // and where its time goes
	std::shared_ptr<const VulkanDp4aPolicy::VulkanDotTables> allowed; // cfg.vulkanTables, where those are the port's own (AllowedTables)
};

struct Kernel
{
	ComPtr<ID3D12RootSignature> rootSignature;
	ComPtr<ID3D12PipelineState> pso;
	const xefg_aco::AcoRdna2Kernel* aco = nullptr; // it is machine code: everything that it is given is among 48 root constants
	bool standIn = false;                          // but for a test on Windows' software renderer, where the usual kernel of its layer is in its place
	PortDotConv usualConv{};                       // that one's shape
	PortUNetDotVariant usualUNet{};
};

struct Tensor
{
	ComPtr<ID3D12Resource> buffer;
	uint32_t width = 0, height = 0, channels = 0, padded = 0, rows = 0;
};

struct Part
{
	ComPtr<ID3D12Resource> weights[kUNetLayers];
	ComPtr<ID3D12Resource> params[kUNetLayers];
	Tensor tensors[kUNetLayers];
	Tensor ups[kUNetLayers];
	Tensor reduced[3]; // the U-Net at a smaller size: layer 0's input, the last layer's skip and its output
	bool repacked = false;
	bool k32 = false;
	bool logged = false;
	int32_t model = 0; // whose weights these are
};

// A layer of the U-Net with fewer products (UNetProducts.h), by the weights of one model
struct ProductsLayer
{
	VulkanDp4aPolicy::UNetProductsEntry entry;
	uint32_t cin = 0u, cout = 0u;
	bool rows = false;            // the last layer's second one, for small pictures
	std::vector<int8_t> weights;  // the port's, from the GPU
	std::vector<float> scales;    // the scale of each output, then the bias of each
	std::vector<uint32_t> params; // what its kernels read of them
	uint64_t paramsAt = 0u;       // where that is in Products::params
	std::vector<Kernel> kernels;  // one for each 16 outputs
};

// The kernels have the weights in them, and those only the GPU has. They're copied once to where the CPU reads them, some recordings later the worker makes the
// kernels, and those run once all of them are there. Nothing waits for it: until then, and if anything of it fails, the kernels that read the weights run,
// which write the same bytes
struct Products
{
	enum class State : uint8_t { Idle, Reading, Starved, Making, Made, Ready, Failed } state = State::Idle;
	std::shared_ptr<std::vector<ProductsLayer>> layers; // the worker's while they're made
	ComPtr<ID3D12Resource> weights, params, upload;
	uint32_t recordings = 0u; // since the weights were copied
	uint32_t starved = 0u;    // how often there was no memory for the kernels
};

// The faster kernels of a part, before they run alone. In a few recordings they run first and the usual ones after them, for the same inputs, so the
// frame is made of what the usual ones wrote. What each layer wrote is summed up on the GPU, and some recordings later the CPU compares the sums. A kernel that
// gave other bytes, by a mistake of the driver's compiler or of ours, never makes a frame. After FakeMichau's dlssg-to-xefg (39dcd73)
struct Trial
{
	static constexpr uint32_t kRecordings = 3u, kWords = 4u; // two sums and how many pixels were summed up
	enum class State : uint8_t { Recording, Waiting } state = State::Recording;
	std::vector<std::string> kernels;                   // the faster one of each layer, empty where there is none
	std::vector<uint32_t> pixels;                       // what each layer's third number has to be, 0 where nothing was summed up
	ComPtr<ID3D12Resource> sums, read, zeros;
	uint32_t recorded = 0u, waited = 0u, lost = 0u;     // recordings with both, those since the last of them, and how often nothing came
	bool proven = false, fewer = false;                 // what it runs now, and whether that has layers with fewer products
};

// The faster kernels of a part against the usual ones by the graphics card's clock. They write the same bytes, so only that decides between them
struct Speed
{
	xefg_dp4a_perf::KernelContest contest;
	std::unique_ptr<xefg_dp4a_perf::KernelTimes> times;
	std::array<uint8_t, xefg_dp4a_perf::KernelTrial::kTurns> whose{}; // turn each was
	uint64_t of = 0u; // the size and the kernels that it's about
	uint32_t said = 0u; // whose trials are in the log, a bit for each set
	uint32_t usualLanes = 0u; // DX12
	bool waits = false; // for the faster kernels
};

// The first recordings of a part by its usual or by its faster kernels. A driver that made a kernel can still crash when it's run, and that is some recordings
// later, so for that long the part is in the kernels' crash latch
struct FirstRuns
{
	static constexpr uint32_t kCount = 30u;
	enum class State : uint8_t { New, Allowed, LeftOut, Running, Over } state = State::New;
	uint32_t recorded = 0u;
};
constexpr const char* kRuns[kParts][kSets] = { { "run_coarse", "run_coarse_faster", "run_coarse_wave64", "run_coarse_loops", "run_coarse_aco" },
	{ "run_refine", "run_refine_faster", "run_refine_wave64", "run_refine_loops", "run_refine_aco" }, { "run_unet", "run_unet_faster", "run_unet_wave64", "run_unet_loops", "run_unet_aco" } };

// Vulkan's faster kernels without those that the driver crashed in. The usual one is in the place of each
struct AllowedTables
{
	const VulkanDp4aPolicy::VulkanDotTables* of = nullptr;
	std::shared_ptr<const VulkanDp4aPolicy::VulkanDotTables> tables; // null: none is missing
	bool none = false; // they can't be compared any more, so none of them runs
};

struct Blob
{
	const uint8_t* data = nullptr;
	size_t size = 0;
	const char* variant = nullptr; // non-null for Vulkan raw SPIR-V dot variants
	uint8_t fast = 0u;             // only for these faster sets of DX12, a bit for each: a part can do without it
	bool smaller = false;          // for the U-Net at a part of its size, and so can it without this

	constexpr bool IsVulkanVariant() const noexcept
	{
		return variant != nullptr && variant[0] != '\0';
	}
};

template <size_t N>
constexpr Blob B(const uint8_t (&blob)[N], bool smaller = false) noexcept
{
	return { blob, N, nullptr, 0u, smaller };
}

struct Port
{
	ID3D12Device* device = nullptr;
	UINT increment = 0;
	uint32_t dotTable = 0; // 0 = wave32, 1 = wave64
	xefg_dp4a_fast::Kernels wide; // upstream's in waves of 64, for the sizes of the recording that is on (Widen)
	xefg_dp4a_fast::Kernels aco;  // and ACO's (ByAco)
	ComPtr<ID3D12Resource> magic; // dummy 4 KiB UAV buffer for UNet layer 0 in / layer 11 out
	std::unordered_map<const uint8_t*, Kernel> kernels;
	std::unordered_set<const uint8_t*> failedBlobs;
	std::unordered_map<std::string, Kernel> vkKernels;
	std::unordered_set<std::string> vkFailedVariants;
	Part coarse, refine, unet;
	std::vector<ComPtr<ID3D12Resource>> retired;
	uint8_t partFailedMask = 0u;
	bool bufferFailed = false;
	xefg_dp4a_perf::MemoryRetry memory;
	bool lacksMemory = false; // what is being recorded got no buffer for want of memory
	std::unordered_map<const uint8_t*, uint32_t> starved;            // how often a kernel had no memory
	std::unordered_map<std::string, uint32_t> starvedVariants;
	std::unordered_map<int32_t, Products> products; // by the model
	std::array<Trial, kSets> trials[kParts]; // nothing in the usual set's
	std::unordered_set<std::string> proven; // faster kernels that gave the usual ones' bytes
	Speed speeds[kParts];
	Speed without[kParts];           // the port, whichever kernels it has settled on, against the way without it
	uint32_t runs[kParts]{};         // the set of kernels that is
	bool settled[kParts]{};          // the last recording of the part by the port had nothing left to compile, to compare or to time
	FirstRuns firstRuns[kParts][kSets];
	struct // the U-Net of the side frames, which has another size, and what is known of its faster kernels at that size
	{
		Tensor tensors[kUNetLayers], ups[kUNetLayers], reduced[3];
		std::array<Trial, kSets> trials;
		Speed speed;
	} side;
	Tensor deep[xefg_deep_reuse::kPlaces]; // layer 6's output of each place between two real frames, while the setting is on
};

struct Job
{
	uint64_t generation = 0;
	ComPtr<ID3D12Device> device;
	Blob blob;
	uint8_t partMask = 0u;
	std::string variant;
	RunConfig::VulkanVariantReaderFn readVulkanVariant = nullptr;
	std::shared_ptr<std::vector<ProductsLayer>> products; // to make these kernels, and nothing of the above but the device
	int32_t model = 0;                                    // whose they are
};

struct Queue
{
	std::mutex mutex;
	std::condition_variable wake;
	std::condition_variable idle;
	std::deque<Job> jobs;
	std::set<std::pair<uint64_t, const uint8_t*>> pending;
	std::set<std::pair<uint64_t, std::string>> pendingVariants;
	bool started = false;
	bool busy = false;
};

std::atomic<LogFn> gLog{ nullptr };
std::mutex gLock;
std::unordered_map<ID3D12PipelineState*, Shader> gShaders;
Port gPort;
AllowedTables& gAllowed = *new AllowedTables; // with gLock held
std::array<std::atomic<bool>, kParts> gPartOff{ false, false, false };
std::array<std::atomic<bool>, kParts> gPartPorted{ false, false, false };
std::atomic<uint64_t> gGeneration{ 0u };
std::atomic<int32_t> gUNetScale{ 0 };         // xefg_network_port::ScaledUNetSize
std::atomic<int32_t> gUNetModel{ 0 };         // whose U-Net this has recorded last
std::atomic<bool> gUNetScaleSuspended{ false }; // M1 compares with and without
std::atomic<bool> gUNetSideHalf{ false };
std::atomic<uint64_t> gUNetSideSizes{ 0 };      // as gUNetSizes
struct PairFrames
{
	xefg_deep_reuse::Frame first; // BeginPairFrames
	uint32_t unets = 0u;          // that have begun since
};
thread_local PairFrames tPairFrames;
std::atomic<int32_t> gDeepReuse{ 1 };
std::atomic<uint64_t> gDeepTaken{ 0u }, gDeepMade{ 0u };
std::mutex gDeepLock;
xefg_deep_reuse::Places gDeepPlaces;
std::atomic<int32_t> gCoarseReuse{ 1 };
std::atomic<uint64_t> gCoarseTaken{ 0u }, gCoarseMade{ 0u };
xefg_deep_reuse::Coarse gCoarseKept; // with gDeepLock, too
std::atomic<bool> gModel16Suspended{ false };
std::atomic<bool> gTimed{ true };             // SetTimed
std::array<std::atomic<bool>, kParts> gPartLost{ false, false, false }; // the way without the port runs, which is quicker
std::atomic<uint64_t> gUNetSizes{ 0u };       // of the last one: XeFG's and the one that ran, 16 bits each
Queue& gQueue = *new Queue;

// The faster kernels of DX12. Never destroyed: the pipelines are created from the blobs on the worker thread
struct FastNetworks
{
	std::atomic<bool> enabled{ false };
	std::atomic<bool> suspended{ false };
	std::atomic<uint8_t> sets{ 0u };           // those that this card has, a bit for each
	std::atomic<uint8_t> failedSets{ 0u };     // a pipeline failed on the current device, or one gave other bytes
	std::atomic<bool> failed{ false };         // so it was with all of them
	std::atomic<uint8_t> partsReady[kSets]{};  // parts whose kernels are all compiled on the current device
	std::atomic<uint8_t> partsProven[kSets]{}; // and those whose kernels gave the usual ones' bytes there
	std::atomic<uint32_t> test{ 0u };          // XEFG_FAST_NETWORKS_TEST, see KernelTest
	std::atomic<bool> others{ false };         // the last recording's card is neither RDNA 2 nor RDNA 3
	std::atomic<const char*> reason{ "off_in_menu" };
	std::mutex mutex;                          // the members below; taken before nothing else
	std::filesystem::path dir;
	bool read = false, valid = false;
	std::vector<uint8_t> files[xefg_dp4a_fast::kItemCount];
	xefg_dp4a_fast::Kernels kernels;
	std::vector<uint8_t> loopFiles[xefg_dp4a_fast::kLoopItemCount];
	xefg_dp4a_fast::Kernels loops = xefg_dp4a_fast::WithoutUNet();
	bool hasLoops = false;
	std::atomic<bool> acoWanted{ false };      // SetAcoKernels
	std::atomic<uint8_t> acoParts{ 0u };       // the parts whose last recording ran on them
	bool acoRead = false;
	std::atomic<bool> acoReady{ false };       // the four below are there, and never change after that
	std::vector<uint8_t> acoFile;              // aco_rdna2.bin
	xefg_aco::Pack acoPack;                    // empty: it isn't there, or isn't what it should be
	xefg_aco::Chip acoChip;                    // of the card that it was read for
	bool acoStandIns = false;                  // Kernel::standIn
};
FastNetworks& gFast = *new FastNetworks;

thread_local Recording* gRecording = nullptr;
thread_local bool gCreatingKernel = false;

void EmitLog(const char* stage, const std::string& fields) noexcept
{
	if (const auto fn = gLog.load(std::memory_order_acquire))
		fn(stage, fields);
}

std::string HexHr(HRESULT hr)
{
	char buf[16]{};
	std::snprintf(buf, sizeof(buf), "0x%08x", static_cast<unsigned>(hr));
	return std::string(buf);
}

uint64_t Fnv1a64(const void* data, size_t size) noexcept
{
	uint64_t h = 0xcbf29ce484222325ULL;
	const auto* bytes = static_cast<const uint8_t*>(data);
	for (size_t i = 0; i < size; ++i)
		h = (h ^ bytes[i]) * 0x100000001b3ULL;
	return h;
}

// With gLock held
void NoMemory(const char* what, uint64_t size) noexcept
{
	if (!gPort.memory.Lacked(GetTickCount64()))
		return;
	try
	{
		char buf[160]{};
		std::snprintf(buf, sizeof(buf), "\"state\":\"waiting\",\"for\":\"%s\",\"kb\":%llu,\"retry_ms\":%llu,\"until_then\":\"stock\"", what,
			static_cast<unsigned long long>((size + 1023u) / 1024u), static_cast<unsigned long long>(xefg_dp4a_perf::MemoryRetry::kWaitMs));
		EmitLog("dp4a_port_memory", buf);
	}
	catch (...)
	{
	}
}

void HasMemory() noexcept
{
	if (!gPort.memory.Worked())
		return;
	try
	{
		EmitLog("dp4a_port_memory", "\"state\":\"there_again\"");
	}
	catch (...)
	{
	}
}

// With gLock held, as everything of gPort
ComPtr<ID3D12Resource> CreateBuffer(uint64_t size, D3D12_HEAP_TYPE type = D3D12_HEAP_TYPE_DEFAULT) noexcept
{
	if (gPort.memory.Waits(GetTickCount64()))
	{
		gPort.lacksMemory = true;
		return {};
	}
	D3D12_HEAP_PROPERTIES heap{};
	heap.Type = type;
	D3D12_RESOURCE_DESC desc{};
	desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
	desc.Width = size;
	desc.Height = 1;
	desc.DepthOrArraySize = 1;
	desc.MipLevels = 1;
	desc.Format = DXGI_FORMAT_UNKNOWN;
	desc.SampleDesc = { 1, 0 };
	desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
	desc.Flags = type == D3D12_HEAP_TYPE_DEFAULT ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE;
	const D3D12_RESOURCE_STATES state = type == D3D12_HEAP_TYPE_UPLOAD ? D3D12_RESOURCE_STATE_GENERIC_READ :
		type == D3D12_HEAP_TYPE_READBACK ? D3D12_RESOURCE_STATE_COPY_DEST : D3D12_RESOURCE_STATE_COMMON;
	ComPtr<ID3D12Resource> resource;
	const HRESULT hr = gPort.device ? gPort.device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc,
		state, nullptr, IID_PPV_ARGS(&resource)) : E_FAIL;
	if (FAILED(hr))
	{
		if (hr == E_OUTOFMEMORY)
		{
			gPort.lacksMemory = true;
			NoMemory("a buffer", size);
		}
		return {};
	}
	HasMemory();
	return resource;
}

// These run no more on this device. From the next frame on it's the others, or upstream's again where none is left
void FailSets(uint8_t sets) noexcept
{
	const uint8_t failed = static_cast<uint8_t>(gFast.failedSets.fetch_or(sets, std::memory_order_acq_rel) | sets);
	if ((gFast.sets.load(std::memory_order_acquire) & ~failed) == 0)
		gFast.failed.store(true, std::memory_order_release);
}

// The names of the sets in a mask, for the log
std::string NamesOf(uint8_t sets)
{
	std::string names;
	for (uint32_t set = kUsual + 1u; set < kSets; ++set)
		if ((sets & SetBit(set)) != 0u)
			names += (names.empty() ? "" : "+") + std::string(kSetNames[set]);
	return names;
}

// Whether that is the machine code of one of ACO's kernels, by where it is in their file
const xefg_aco::AcoRdna2Kernel* AcoKernelOf(const uint8_t* data) noexcept
{
	if (!data || !gFast.acoReady.load(std::memory_order_acquire))
		return nullptr;
	const auto& file = gFast.acoFile;
	if (std::less<>{}(data, file.data()) || !std::less<>{}(data, file.data() + file.size()))
		return nullptr;
	for (size_t i = 0u; i < xefg_aco::kRdna2Kernels; ++i)
		if (gFast.acoPack.Find(i, gFast.acoChip.machine).elf.data() == data)
			return &xefg_aco::kAcoRdna2Kernels[i];
	return nullptr;
}

// What a kernel is called in the crash latch. Vulkan's and Delta-FG's have names, the ones in the dll go by what they are, which is the same as long as the
// build is, and so is the latch
std::string KernelName(const Blob& blob)
{
	if (blob.IsVulkanVariant())
		return blob.variant;
	if (const auto* const aco = AcoKernelOf(blob.data))
		return std::string("rdna2_") + aco->name; // Vulkan has the same names for its own
	for (uint32_t i = 0u; blob.fast && i < xefg_dp4a_fast::kItemCount; ++i) // read once and never changed after that
		if (gFast.files[i].data() == blob.data)
			return xefg_dp4a_fast::kItems[i].name;
	char name[32];
	std::snprintf(name, sizeof(name), "port_%016llx", static_cast<unsigned long long>(Fnv1a64(blob.data, blob.size)));
	return name;
}

// XEFG_KERNEL_CRASH_TEST: the process ends where the driver would make this kernel, as if it had crashed there
void CrashTest(const std::string& name) noexcept
{
	char asked[96]{};
	const DWORD n = GetEnvironmentVariableA("XEFG_KERNEL_CRASH_TEST", asked, sizeof(asked));
	if (n != 0u && n < sizeof(asked) && name == asked)
		TerminateProcess(GetCurrentProcess(), 3u);
}

struct KernelCreateResult
{
	bool ok = false;
	const char* stage = "";
	HRESULT hr = S_OK;
};

xefg_kernel_create::Methods KernelMethods(ID3D12Device* device) noexcept
{
	return { xefg_cuda::DeviceMethodBefore(device, static_cast<int>(xefg_kernel_create::PipelineSlot)),
		xefg_cuda::DeviceMethodBefore(device, static_cast<int>(xefg_kernel_create::RootSignatureSlot)) };
}

// Each is tried twice (KernelCreate.h). The marker keeps the mod's own hook from taking the pipeline for XeFG's
HRESULT CreateRootSignature(const Job& job, const void* data, size_t size, Kernel& kernel)
{
	char name[64];
	std::snprintf(name, sizeof(name), "parts_%02x_%zu", static_cast<unsigned>(job.partMask), job.blob.size);
	return xefg_kernel_create::Twice(job.device.Get(), KernelMethods(job.device.Get()), job.variant.empty() ? name : job.variant.c_str(), /*pipeline=*/false,
		[&] { return job.device->CreateRootSignature(0, data, size, IID_PPV_ARGS(&kernel.rootSignature)); },
		[](const std::string& fields) { EmitLog("kernel_create", fields); });
}

HRESULT CreatePipeline(const Job& job, const void* data, size_t size, Kernel& kernel)
{
	char name[64];
	std::snprintf(name, sizeof(name), "parts_%02x_%zu", static_cast<unsigned>(job.partMask), job.blob.size);
	D3D12_COMPUTE_PIPELINE_STATE_DESC desc{};
	desc.pRootSignature = kernel.rootSignature.Get();
	desc.CS = { data, size };
	const std::string latched = job.variant.empty() ? KernelName(job.blob) : job.variant;
	xefg_dp4a_perf::KernelEnter(latched);
	CrashTest(latched);
	const HRESULT result = xefg_kernel_create::Twice(job.device.Get(), KernelMethods(job.device.Get()), job.variant.empty() ? name : job.variant.c_str(), /*pipeline=*/true,
		[&] {
			gCreatingKernel = true;
			const HRESULT hr = job.device->CreateComputePipelineState(&desc, IID_PPV_ARGS(&kernel.pso));
			gCreatingKernel = false;
			return hr;
		},
		[](const std::string& fields) { EmitLog("kernel_create", fields); });
	xefg_dp4a_perf::KernelLeave(latched);
	return result;
}

// One of ACO's: AMD's driver gets the machine code, with the root signature that the other cards' kernels of ACO's have
constexpr uint32_t kCoarseRow = 0u, kCoarseDownRow = 1u, kRefineRow = 2u, kRefineDownRow = 3u; // of PortDotDxilConvs, as UpstreamConvRow has them
KernelCreateResult CreateAcoKernel(const Job& job, const xefg_aco::AcoRdna2Kernel& aco, Kernel& kernel) noexcept
{
	kernel.aco = &aco;
	if (gFast.acoStandIns)
	{
		using What = xefg_aco::AcoRdna2Kernel;
		Blob usual = B(PortUNetUp);
		if (aco.what == What::Motion)
		{
			const bool halves = std::string_view(aco.name).ends_with("Stride2"), refine = std::string_view(aco.name).find("Refine") != std::string_view::npos;
			kernel.usualConv = PortDotDxilConvs[0][refine ? (halves ? kRefineDownRow : kRefineRow) : (halves ? kCoarseDownRow : kCoarseRow)][0];
			usual = { kernel.usualConv.blob, kernel.usualConv.size };
		}
		else if (aco.what == What::UNet)
		{
			// Those that enlarge what they read by themselves are Delta-FG's
			kernel.usualUNet = aco.TW != 0u ? gFast.kernels.unet[aco.layer] : PortUNetDotDxilLayers[0][0][aco.layer];
			usual = { kernel.usualUNet.blob, kernel.usualUNet.size };
		}
		kernel.standIn = true;
		if (!usual.data)
			return { false, "stand_in", E_FAIL };
		if (const HRESULT hr = CreateRootSignature(job, usual.data, usual.size, kernel); FAILED(hr) || !kernel.rootSignature)
			return { false, "root_signature", hr };
		const HRESULT hr = CreatePipeline(job, usual.data, usual.size, kernel);
		return FAILED(hr) || !kernel.pso ? KernelCreateResult{ false, "pso", hr } : KernelCreateResult{ true, "", S_OK };
	}
	if (const HRESULT hr = xefg_aco::MakeRoot(job.device.Get(), kernel.rootSignature); FAILED(hr) || !kernel.rootSignature)
		return { false, "root_signature", hr };
	const std::string latched = KernelName(job.blob);
	xefg_dp4a_perf::KernelEnter(latched);
	CrashTest(latched);
	const HRESULT hr = xefg_aco::MakeFromElf(job.device.Get(), gFast.acoChip, { job.blob.data, job.blob.size }, aco.threads, kernel.pso.ReleaseAndGetAddressOf());
	xefg_dp4a_perf::KernelLeave(latched);
	return FAILED(hr) || !kernel.pso ? KernelCreateResult{ false, "aco_elf", hr } : KernelCreateResult{ true, "", S_OK };
}

KernelCreateResult CreateKernel(const Job& job, Kernel& kernel) noexcept
{
	if (const auto* const aco = job.variant.empty() ? AcoKernelOf(job.blob.data) : nullptr)
		return CreateAcoKernel(job, *aco, kernel);
	if (!job.variant.empty())
	{
		if (!job.readVulkanVariant)
			return { false, "vulkan_reader_missing", E_INVALIDARG };
		std::vector<uint32_t> spv;
		std::vector<uint8_t> rs;
		uint32_t lanes = 0u;
		if (!job.readVulkanVariant(job.device.Get(), job.variant.c_str(), spv, rs, lanes) ||
		    spv.empty() || rs.empty())
			return { false, "vulkan_variant_read", E_FAIL };

		HRESULT hr = CreateRootSignature(job, rs.data(), rs.size(), kernel);
		if (FAILED(hr) || !kernel.rootSignature)
			return { false, "root_signature", hr };

		hr = CreatePipeline(job, spv.data(), spv.size() * sizeof(uint32_t), kernel);
		if (FAILED(hr) || !kernel.pso)
			return { false, "pso", hr };
		return { true, "", S_OK };
	}

	const void* data = job.blob.data;
	const size_t size = job.blob.size;
	HRESULT hr = CreateRootSignature(job, data, size, kernel);
	if (FAILED(hr) || !kernel.rootSignature)
		return { false, "root_signature", hr };

	hr = CreatePipeline(job, data, size, kernel);
	if (FAILED(hr) || !kernel.pso)
		return { false, "pso", hr };
	return { true, "", S_OK };
}

void ProductsFailed(int32_t model, const char* reason, const char* variant, HRESULT hr) noexcept
{
	try
	{
		EmitLog("dp4a_port_fewer_products", "\"state\":\"off\",\"model\":" + std::to_string(model) + ",\"reason\":\"" + reason + "\",\"kernel\":\"" + variant +
			"\",\"hr\":\"" + HexHr(hr) + "\",\"instead\":\"kernels_that_read_the_weights\"");
	}
	catch (...)
	{
	}
}

// On the worker's thread: the kernels of every layer with fewer products
void MakeProducts(const Job& job) noexcept
{
	const auto began = std::chrono::steady_clock::now();
	const char* reason = nullptr;
	const char* variant = "";
	HRESULT hr = S_OK;
	uint32_t made = 0u;
	try
	{
		for (ProductsLayer& layer : *job.products)
		{
			variant = layer.entry.variant.c_str();
			layer.kernels.clear();
			std::vector<uint32_t> spv;
			std::vector<uint8_t> rs;
			uint32_t lanes = 0u;
			if (!job.readVulkanVariant || !job.readVulkanVariant(job.device.Get(), variant, spv, rs, lanes) || spv.empty() || rs.empty())
			{
				reason = "vulkan_variant_read";
				break;
			}
			const auto lists = xefg_unet_products::MakeLists(layer.weights, layer.cin, layer.cout, layer.entry.layer == 0u);
			if (lists.products.empty())
			{
				reason = "weights";
				break;
			}
			layer.params = xefg_unet_products::MakeParams(layer.scales, lists);
			const size_t count = xefg_unet_products::ProductsPerSlice(layer.cin);
			for (uint32_t slice = 0u; slice < layer.cout / 16u && !reason; ++slice)
			{
				if (job.generation != gGeneration.load(std::memory_order_acquire))
					return;
				const auto code = xefg_unet_products::Fill(spv, slice, std::span(lists.products).subspan(slice * count, count));
				Job named = job; // the name is for the log
				named.variant = layer.entry.variant;
				Kernel kernel;
				if (code.empty())
					reason = "template";
				else if (hr = CreateRootSignature(named, rs.data(), rs.size(), kernel); FAILED(hr) || !kernel.rootSignature)
					reason = "root_signature";
				else if (hr = CreatePipeline(named, code.data(), code.size() * sizeof(uint32_t), kernel); FAILED(hr) || !kernel.pso)
					reason = "pso";
				else
				{
					layer.kernels.push_back(std::move(kernel));
					++made;
				}
			}
			if (reason)
				break;
		}
	}
	catch (...)
	{
		reason = "exception";
	}

	{
		std::scoped_lock guard(gLock);
		const auto it = gPort.products.find(job.model);
		if (job.generation != gGeneration.load(std::memory_order_acquire) || it == gPort.products.end() || it->second.layers != job.products)
			return;
		if (reason && hr == E_OUTOFMEMORY && ++it->second.starved < xefg_dp4a_perf::MemoryRetry::kMostTries)
		{
			NoMemory("a kernel", 0u);
			it->second.state = Products::State::Starved;
			return;
		}
		it->second.state = reason ? Products::State::Failed : Products::State::Made;
	}
	if (reason)
		ProductsFailed(job.model, reason, variant, hr);
	else
	{
		char buf[128]{};
		std::snprintf(buf, sizeof(buf), "\"state\":\"made\",\"model\":%d,\"kernels\":%u,\"ms\":%.0f", job.model, made,
			std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - began).count());
		EmitLog("dp4a_port_fewer_products", buf);
	}
}

void Work() noexcept
{
	std::chrono::steady_clock::time_point started;
	uint32_t created = 0u;

	for (;;)
	{
		Job job;
		{
			std::unique_lock guard(gQueue.mutex);
			gQueue.wake.wait(guard, [] { return !gQueue.jobs.empty(); });
			job = std::move(gQueue.jobs.front());
			gQueue.jobs.pop_front();
			gQueue.busy = true;
		}

		if (job.products)
		{
			MakeProducts(job);
			job = {};
			{
				std::scoped_lock guard(gQueue.mutex);
				gQueue.busy = false;
			}
			gQueue.idle.notify_all();
			continue;
		}

		const bool stale = job.generation != gGeneration.load(std::memory_order_acquire);
		Kernel kernel;
		KernelCreateResult res{ true, "", S_OK };
		if (!stale)
		{
			if (!created)
				started = std::chrono::steady_clock::now();
			res = CreateKernel(job, kernel);
			if (res.ok)
				++created;
		}

		uint8_t newlyFailedParts = 0u;
		bool again = false; // it had no memory and is asked for once more later (Ready)
		{
			std::scoped_lock guard(gLock);
			if (job.generation == gGeneration.load(std::memory_order_acquire))
			{
				if (!res.ok && res.hr == E_OUTOFMEMORY)
				{
					auto& tries = job.variant.empty() ? gPort.starved[job.blob.data] : gPort.starvedVariants[job.variant];
					again = ++tries < xefg_dp4a_perf::MemoryRetry::kMostTries;
				}
				if (again)
					NoMemory("a kernel", job.blob.size);
				else if (res.ok)
				{
					HasMemory();
					if (!job.variant.empty())
						gPort.vkKernels[job.variant] = std::move(kernel);
					else
						gPort.kernels[job.blob.data] = std::move(kernel);
				}
				else
				{
					const bool isFastDelta = job.blob.fast || job.blob.smaller || VulkanDp4aPolicy::IsFastVariant(job.variant);
					if (job.blob.fast)
						FailSets(job.blob.fast);
					if (!job.variant.empty())
						gPort.vkFailedVariants.insert(job.variant);
					else
						gPort.failedBlobs.insert(job.blob.data);
					if (!isFastDelta)
					{
						newlyFailedParts = xefg_dp4a_perf::ApplyDotPortKernelFailure(gPort.partFailedMask, job.partMask);
						for (uint32_t p = 0u; p < kParts; ++p)
						{
							if ((newlyFailedParts & (1u << p)) != 0u)
							{
								gPartOff[p].store(true, std::memory_order_release);
								gPartPorted[p].store(false, std::memory_order_release);
							}
						}
					}
				}
			}
		}

		if (!res.ok && !stale && !again && (job.blob.fast || job.blob.smaller))
		{
			try
			{
				EmitLog(job.blob.fast ? "dp4a_fast_networks" : "dp4a_port_unet_scale", std::string("\"api\":\"d3d12\",\"state\":\"off\",\"reason\":\"pipeline_failed\",\"stage\":\"") +
					res.stage + "\",\"hr\":\"" + HexHr(res.hr) + "\"" + (job.blob.fast ? ",\"kernels\":\"" + NamesOf(job.blob.fast) + "\"" : ""));
			}
			catch (...)
			{
			}
		}
		if (!res.ok && !stale && newlyFailedParts != 0u)
		{
			for (uint32_t p = 0u; p < kParts; ++p)
			{
				if ((newlyFailedParts & (1u << p)) != 0u)
				{
					try
					{
						EmitLog("dp4a_port_part_failed",
							std::string("\"part\":\"") + xefg_dp4a_perf::DotPortPartName(p) +
							"\",\"stage\":\"" + res.stage +
							"\",\"hr\":\"" + HexHr(res.hr) +
							"\",\"fallback\":\"stock\"");
					}
					catch (...)
					{
					}
				}
			}
		}

		job.device.Reset();
		kernel = {};

		bool drained = false;
		{
			std::scoped_lock guard(gQueue.mutex);
			if (!job.variant.empty())
				gQueue.pendingVariants.erase({ job.generation, job.variant });
			else
				gQueue.pending.erase({ job.generation, job.blob.data });
			drained = gQueue.jobs.empty();
			gQueue.busy = false;
		}
		gQueue.idle.notify_all();

		if (drained && created > 0u)
		{
			const double ms = std::chrono::duration<double, std::milli>(
				std::chrono::steady_clock::now() - started).count();
			try
			{
				char buf[64]{};
				std::snprintf(buf, sizeof(buf), "\"kernels\":%u,\"ms\":%.0f", created, ms);
				EmitLog("dp4a_port_kernels", buf);
			}
			catch (...)
			{
			}
			created = 0u;
		}
	}
}

// With the queue's mutex held
bool StartWorker() noexcept
{
	if (gQueue.started)
		return true;
	try
	{
		std::thread(Work).detach();
	}
	catch (...)
	{
		return false;
	}
	gQueue.started = true;
	return true;
}

// Before the worker gets a kernel. One that the driver crashed in counts as one that it refused: whoever needs it does without
bool MayMake(const Blob& blob)
{
	if (xefg_dp4a_perf::KernelAllowed(KernelName(blob)))
		return true;
	if (blob.IsVulkanVariant())
		gPort.vkFailedVariants.insert(blob.variant);
	else
		gPort.failedBlobs.insert(blob.data);
	return false;
}

bool Enqueue(ID3D12Device* device, const std::vector<Blob>& blobs, uint32_t part,
	RunConfig::VulkanVariantReaderFn vkReader = nullptr) noexcept
{
	const uint8_t partBit = static_cast<uint8_t>(1u << part);
	if (gPort.memory.Waits(GetTickCount64()))
		return true; // they stay missing, so they come again
	std::scoped_lock guard(gQueue.mutex);
	if (!StartWorker())
		return false;
	const uint64_t gen = gGeneration.load(std::memory_order_acquire);
	bool added = false;
	for (const auto& blob : blobs)
	{
		if (blob.IsVulkanVariant())
		{
			std::string vname(blob.variant);
			if (!gQueue.pendingVariants.contains({ gen, vname }))
			{
				if (!MayMake(blob))
					continue;
				gQueue.pendingVariants.insert({ gen, vname });
				gQueue.jobs.push_back({ gen, device, blob, partBit, std::move(vname), vkReader });
				added = true;
			}
			else
			{
				for (auto& existing : gQueue.jobs)
				{
					if (existing.generation == gen && existing.variant == vname)
					{
						existing.partMask = static_cast<uint8_t>(existing.partMask | partBit);
						break;
					}
				}
			}
			continue;
		}
		if (!blob.data || blob.size == 0u)
			continue;
		if (!gQueue.pending.contains({ gen, blob.data }))
		{
			if (!MayMake(blob))
				continue;
			gQueue.pending.insert({ gen, blob.data });
			gQueue.jobs.push_back({ gen, device, blob, partBit, {}, nullptr });
			added = true;
		}
		else
		{
			// Merge partBit into any already-queued job so a shared kernel failure disables every dependent part.
			for (auto& existing : gQueue.jobs)
			{
				if (existing.generation == gen && existing.variant.empty() && existing.blob.data == blob.data)
				{
					existing.partMask = static_cast<uint8_t>(existing.partMask | partBit);
					break;
				}
			}
		}
	}
	if (added)
		gQueue.wake.notify_one();
	return true;
}

enum class ReadyState : uint8_t { Ready, NotReady, Failed };

ReadyState Ready(ID3D12Device* device, const std::vector<Blob>& blobs, uint32_t part,
	RunConfig::VulkanVariantReaderFn vkReader = nullptr) noexcept
{
	auto markCachedFail = [&]() noexcept {
		const uint8_t partBit = static_cast<uint8_t>(1u << part);
		const uint8_t newly = xefg_dp4a_perf::ApplyDotPortKernelFailure(gPort.partFailedMask, partBit);
		gPartOff[part].store(true, std::memory_order_release);
		gPartPorted[part].store(false, std::memory_order_release);
		if (newly != 0u)
		{
			try
			{
				EmitLog("dp4a_port_part_failed",
					std::string("\"part\":\"") + xefg_dp4a_perf::DotPortPartName(part) +
					"\",\"stage\":\"cached_kernel_failure\",\"fallback\":\"stock\"");
			}
			catch (...)
			{
			}
		}
		return ReadyState::Failed;
	};

	std::vector<Blob> missing;
	for (const auto& blob : blobs)
	{
		if (blob.IsVulkanVariant())
		{
			const std::string vname(blob.variant);
			if (gPort.vkFailedVariants.contains(vname))
			{
				// Failed would turn the whole part off for the session. Replay the stock shaders for this
				// recording; the next BeginDotPort sees the failure and goes back to the normal tables.
				if (VulkanDp4aPolicy::IsFastVariant(vname))
					return ReadyState::NotReady;
				return markCachedFail();
			}
			if (!gPort.vkKernels.contains(vname))
				missing.push_back(blob);
			continue;
		}
		if (!blob.data || blob.size == 0u)
			return ReadyState::Failed;
		if (gPort.failedBlobs.contains(blob.data))
			return markCachedFail();
		if (!gPort.kernels.contains(blob.data))
			missing.push_back(blob);
	}
	if (missing.empty())
		return ReadyState::Ready;
	if (!Enqueue(device, missing, part, vkReader))
		return ReadyState::Failed;
	return ReadyState::NotReady;
}

template <typename VariantT>
Blob FastBlob(const VariantT& v, uint32_t set) noexcept
{
	return { v.blob, v.size, nullptr, SetBit(set) };
}

// A part's faster kernels on DX12, without those that are left out
std::vector<Blob> FastOf(const xefg_dp4a_fast::Kernels& fast, uint32_t set, uint32_t part)
{
	std::vector<Blob> found;
	const auto add = [&](const auto& v) {
		if (v.blob)
			found.push_back(FastBlob(v, set));
	};
	if (part == xefg_dp4a_perf::kDotPortPartCoarse)
	{
		add(fast.coarseDown);
		add(fast.coarseConv);
	}
	else if (part == xefg_dp4a_perf::kDotPortPartRefine)
	{
		add(fast.refineDown);
		add(fast.refineConv);
	}
	else
	{
		for (const auto& v : fast.unet)
			add(v);
		add(fast.up);
	}
	return found;
}

// What sums up the output of a part's layers on DX12, for the trial of its faster kernels. Without these none of them runs, so they count as such
std::vector<Blob> SumsOf(uint32_t part)
{
	constexpr uint8_t kAll = SetBit(kDeltaFg) | SetBit(kWave64) | SetBit(kLoops) | SetBit(kAco);
	std::vector<Blob> sums{ { PortTensorSums, sizeof(PortTensorSums), nullptr, kAll } };
	if (part == xefg_dp4a_perf::kDotPortPartUNet)
		sums.push_back({ PortTextureSums, sizeof(PortTextureSums), nullptr, kAll });
	return sums;
}

// All of a set's kernels for this part are compiled
void SetReady(uint32_t set, uint32_t part)
{
	if ((gFast.partsReady[set].fetch_or(static_cast<uint8_t>(1u << part), std::memory_order_acq_rel) | (1u << part)) != xefg_dp4a_fast::kAllParts)
		return;
	static uint8_t sLogged = 0u; // with gLock held
	if ((sLogged & SetBit(set)) != 0u)
		return;
	sLogged |= SetBit(set);
	const bool wide = set == kWave64;
	EmitLog("dp4a_fast_networks", "\"api\":\"d3d12\",\"state\":\"on\",\"kernels\":" + std::to_string(wide ? 4u + kUNetLayers : set == kAco ? 5u + kUNetLayers - 2u : set == kLoops ? xefg_dp4a_fast::kLoopItemCount : xefg_dp4a_fast::kItemCount) +
		(wide ? ",\"wave\":64" : set == kAco ? ",\"with\":\"aco\"" : set == kLoops ? ",\"with\":\"loops\"" : ""));
}

// Whether a part runs its faster kernels in this recording: all of them are compiled. The ones that aren't go to the worker, behind
// upstream's, which run until then
bool FastReady(ID3D12Device* device, const Recording& r, uint32_t part)
{
	if (!r.fast)
		return false;
	std::vector<Blob> wanted = FastOf(*r.fast, r.set, part); // it has some: RivalsOf
	if (!gPort.trials[part][r.set].proven)
		for (const Blob& b : SumsOf(part))
			wanted.push_back(b);
	std::vector<Blob> missing;
	bool all = true;
	for (const Blob& b : wanted)
	{
		if (gPort.kernels.contains(b.data))
			continue;
		all = false;
		if (!gPort.failedBlobs.contains(b.data))
			missing.push_back(b);
	}
	if (!missing.empty())
		Enqueue(device, missing, part);
	if (all)
		SetReady(r.set, part);
	return all;
}

const Kernel& K(const uint8_t* blob)
{
	return gPort.kernels.at(blob);
}

const Kernel& K(const Blob& blob)
{
	if (blob.IsVulkanVariant())
		return gPort.vkKernels.at(blob.variant);
	return gPort.kernels.at(blob.data);
}

// In the order of VulkanDp4aPolicy's conv tables. Upstream's go another way: UpstreamConvRow
enum class ConvKind : uint8_t
{
	Stride2In112 = 0,
	In224 = 1,
	Stride2In32 = 2,
	In64 = 3,
};

constexpr int CoarseSizeClass(uint32_t width) noexcept { return width <= 32u ? 0 : width <= 48u ? 1 : 2; }
constexpr int RefineSizeClass(uint32_t width) noexcept { return width <= 128u ? 0 : width <= 192u ? 1 : 2; }

// U-Net size class by the pixels of its half-resolution input, as upstream (1080p: 518400, 1440p: 921600, 4K: 2073600)
constexpr int UNetSizeClass(uint32_t width, uint32_t height) noexcept
{
	const uint64_t pixels = static_cast<uint64_t>(width) * height;
	return pixels <= 700000ULL ? 0 : pixels <= 1500000ULL ? 1 : 2;
}
static_assert(UNetSizeClass(960, 540) == 0 && UNetSizeClass(1280, 720) == 1 && UNetSizeClass(1920, 1080) == 2);

constexpr bool IsLinAlg(const RunConfig& cfg) noexcept
{
	return cfg.backend == xefg_network_port::NetworkPortBackend::LinAlg;
}

constexpr bool IsK32(const RunConfig& cfg) noexcept
{
	return IsLinAlg(cfg) && xefg_network_port::IsLinAlgK32Shape(cfg.linAlgShape);
}

constexpr bool Repacked(const Part& part, bool k32) noexcept
{
	return part.repacked && part.k32 == k32;
}

// The row of a conv in the tables that come from upstream (PortDotDxil.h, and NetworkPortPolicy.h's for LinAlg):
// [In224, Stride2In112, In64, Stride2In32]
constexpr uint32_t UpstreamConvRow(ConvKind kind) noexcept
{
	switch (kind)
	{
	case ConvKind::In224: return 0u;
	case ConvKind::Stride2In112: return 1u;
	case ConvKind::In64: return 2u;
	case ConvKind::Stride2In32: return 3u;
	}
	return 0u;
}

const PortDotConv& DotConv(ConvKind kind, int sizeClass, const xefg_dp4a_fast::Kernels* fast = nullptr) noexcept
{
	if (fast)
		if (const PortDotConv& own = kind == ConvKind::Stride2In112 ? fast->coarseDown : kind == ConvKind::In224 ? fast->coarseConv : kind == ConvKind::Stride2In32 ? fast->refineDown : fast->refineConv; own.blob)
			return own;
	return PortDotDxilConvs[gPort.dotTable][UpstreamConvRow(kind)][sizeClass];
}

#ifndef XEFG_LINUX_SYNTAX_CHECK // The real tables. A kernel of another conv reads past the weights and writes a flow that means nothing
static_assert(UpstreamConvRow(ConvKind::In224) == kCoarseRow && UpstreamConvRow(ConvKind::Stride2In112) == kCoarseDownRow && UpstreamConvRow(ConvKind::In64) == kRefineRow &&
	UpstreamConvRow(ConvKind::Stride2In32) == kRefineDownRow);
static_assert(PortDotDxilConvs[0][UpstreamConvRow(ConvKind::In224)][0].blob == PortConvDotDxil32In224Small &&
	PortDotDxilConvs[0][UpstreamConvRow(ConvKind::Stride2In112)][0].blob == PortConvDotDxil32Stride2In112Small &&
	PortDotDxilConvs[0][UpstreamConvRow(ConvKind::In64)][0].blob == PortConvDotDxil32In64Small &&
	PortDotDxilConvs[0][UpstreamConvRow(ConvKind::Stride2In32)][0].blob == PortConvDotDxil32Stride2In32Small &&
	PortDotDxilConvs[1][UpstreamConvRow(ConvKind::In224)][0].blob == PortConvDotDxil64In224Small &&
	PortDotDxilConvs[1][UpstreamConvRow(ConvKind::Stride2In112)][0].blob == PortConvDotDxil64Stride2In112Small &&
	PortDotDxilConvs[1][UpstreamConvRow(ConvKind::In64)][0].blob == PortConvDotDxil64In64Small &&
	PortDotDxilConvs[1][UpstreamConvRow(ConvKind::Stride2In32)][0].blob == PortConvDotDxil64Stride2In32Small,
	"The order of PortDotDxil.h's convs changed");
#endif

Blob LinAlgConvBlob(const RunConfig& cfg, ConvKind kind, int sizeClass) noexcept
{
#define XEFG_PORT_CONV(prefix, suffix) \
	{ B(prefix##suffix##Small), B(prefix##suffix##Medium), B(prefix##suffix##Large) }
	static constexpr Blob kLinAlg[4][3] = {
		XEFG_PORT_CONV(PortConvLinAlg, In224),
		XEFG_PORT_CONV(PortConvLinAlg, Stride2In112),
		XEFG_PORT_CONV(PortConvLinAlg, In64),
		XEFG_PORT_CONV(PortConvLinAlg, Stride2In32),
	};
	static constexpr Blob kLinAlgK32[2][4][3] = {
		{
			XEFG_PORT_CONV(PortConvLinAlgK32, In224),
			XEFG_PORT_CONV(PortConvLinAlgK32, Stride2In112),
			XEFG_PORT_CONV(PortConvLinAlgK32, In64),
			XEFG_PORT_CONV(PortConvLinAlgK32, Stride2In32),
		},
		{
			XEFG_PORT_CONV(PortConvLinAlgK32Rtx50, In224),
			XEFG_PORT_CONV(PortConvLinAlgK32Rtx50, Stride2In112),
			XEFG_PORT_CONV(PortConvLinAlgK32Rtx50, In64),
			XEFG_PORT_CONV(PortConvLinAlgK32Rtx50, Stride2In32),
		},
	};
	static constexpr Blob kLinAlgK32Emu[2][4][3] = {
		{
			XEFG_PORT_CONV(PortConvLinAlgK32Emu, In224),
			XEFG_PORT_CONV(PortConvLinAlgK32Emu, Stride2In112),
			XEFG_PORT_CONV(PortConvLinAlgK32Emu, In64),
			XEFG_PORT_CONV(PortConvLinAlgK32Emu, Stride2In32),
		},
		{
			XEFG_PORT_CONV(PortConvLinAlgK32EmuRtx50, In224),
			XEFG_PORT_CONV(PortConvLinAlgK32EmuRtx50, Stride2In112),
			XEFG_PORT_CONV(PortConvLinAlgK32EmuRtx50, In64),
			XEFG_PORT_CONV(PortConvLinAlgK32EmuRtx50, Stride2In32),
		},
	};
#undef XEFG_PORT_CONV

	const uint32_t k = UpstreamConvRow(kind);
	const int sc = (sizeClass >= 0 && sizeClass < 3) ? sizeClass : 0;
	const int tuning = cfg.linAlgRtx50 ? 1 : 0;
	switch (cfg.linAlgShape)
	{
	case xefg_network_port::LinAlgShape::K32:
		return kLinAlgK32[tuning][k][sc];
	case xefg_network_port::LinAlgShape::K32Emu:
		return kLinAlgK32Emu[tuning][k][sc];
	case xefg_network_port::LinAlgShape::K16:
	default:
		return kLinAlg[k][sc];
	}
}

Blob RefineInBlob(const RunConfig& cfg) noexcept
{
	if (!IsLinAlg(cfg))
		return B(PortRefineInDot);
	switch (cfg.linAlgShape)
	{
	case xefg_network_port::LinAlgShape::K32:
		return B(PortRefineInLinAlgK32);
	case xefg_network_port::LinAlgShape::K32Emu:
		return B(PortRefineInLinAlgK32Emu);
	case xefg_network_port::LinAlgShape::K16:
	default:
		return B(PortRefineInLinAlg);
	}
}

using UNetLayerTable = const PortUNetVariant (*)[12];

UNetLayerTable UNetLinAlgVariants(const RunConfig& cfg) noexcept
{
	switch (cfg.linAlgShape)
	{
	case xefg_network_port::LinAlgShape::K32:
		return cfg.linAlgRtx50 ? PortUNetLinAlgK32Rtx50Layers : PortUNetLinAlgK32Layers;
	case xefg_network_port::LinAlgShape::K32Emu:
		return cfg.linAlgRtx50 ? PortUNetLinAlgK32EmuRtx50Layers : PortUNetLinAlgK32EmuLayers;
	case xefg_network_port::LinAlgShape::K16:
	default:
		return PortUNetLinAlgLayers;
	}
}

// Everything of a device goes, and with it the first recordings that had yet to come through
void ForgetDevice() noexcept
{
	for (uint32_t p = 0u; p < kParts; ++p)
		for (uint32_t set = 0u; set < kSets; ++set)
			if (gPort.firstRuns[p][set].state == FirstRuns::State::Running)
				xefg_dp4a_perf::KernelLeave(kRuns[p][set]);
	gPort = Port{};
}

bool Prepare(ID3D12Device* device, uint32_t waveSize) noexcept
{
	if (gPort.device != device)
	{
		ForgetDevice();
		gPort.device = device;
		gGeneration.fetch_add(1u, std::memory_order_acq_rel);
		for (uint32_t p = 0u; p < kParts; ++p)
		{
			gPartOff[p].store(false, std::memory_order_release);
			gPartPorted[p].store(false, std::memory_order_release);
			gPartLost[p].store(false, std::memory_order_release);
		}
		gPort.increment = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
		gPort.dotTable = (waveSize == 64u) ? 1u : 0u;
		gFast.failedSets.store(0u, std::memory_order_release);
		gFast.failed.store(false, std::memory_order_release);
		for (uint32_t set = 0u; set < kSets; ++set)
		{
			gFast.partsReady[set].store(0u, std::memory_order_release);
			gFast.partsProven[set].store(0u, std::memory_order_release);
		}
	}
	if (!gPort.magic && !gPort.bufferFailed && !(gPort.magic = CreateBuffer(4096)) && !gPort.lacksMemory)
	{
		gPort.bufferFailed = true;
		try
		{
			EmitLog("dp4a_port_error", "\"reason\":\"buffer_alloc_failed\",\"fallback\":\"stock\"");
		}
		catch (...)
		{
		}
	}
	return gPort.magic != nullptr;
}

constexpr auto kSrv = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
constexpr auto kUav = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;

D3D12_GPU_DESCRIPTOR_HANDLE Descriptor(const Capture& c, D3D12_DESCRIPTOR_RANGE_TYPE type, UINT reg) noexcept
{
	for (UINT i = 0; i < static_cast<UINT>(c.shader->params.size()); ++i)
	{
		const auto& p = c.shader->params[i];
		const auto arg = c.args.find(i);
		if (p.type != D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE || arg == c.args.end())
			continue;
		for (const auto& r : p.ranges)
		{
			if (r.type == type && r.space == 0 && reg >= r.base && reg - r.base < r.count)
				return { arg->second.value + static_cast<uint64_t>(r.offset + reg - r.base) * gPort.increment };
		}
	}
	return { 0 };
}

const std::vector<uint32_t>* Constants(const Capture& c) noexcept
{
	for (UINT i = 0; i < static_cast<UINT>(c.shader->params.size()); ++i)
	{
		const auto& p = c.shader->params[i];
		const auto arg = c.args.find(i);
		if (p.type == D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS && p.reg == 0 && p.space == 0 && arg != c.args.end())
			return &arg->second.constants;
	}
	return nullptr;
}

bool AllConstants(const std::vector<Capture>& c, const std::vector<uint32_t>* (&k)[kMostFlowLayers]) noexcept
{
	for (size_t i = 0; i < c.size(); ++i)
	{
		k[i] = Constants(c[i]);
		if (!k[i] || k[i]->size() < (i == 0 ? 12u : i + 1 == c.size() ? 9u : 11u))
			return false;
	}
	return true;
}

void UavBarrier(const Recording& r) noexcept
{
	D3D12_RESOURCE_BARRIER b{};
	b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
	b.UAV.pResource = nullptr;
	if (r.orig.resourceBarrier)
		r.orig.resourceBarrier(r.list, 1, &b);
}

void Use(const Recording& r, const Kernel& kernel) noexcept
{
	r.orig.setRootSig(r.list, kernel.rootSignature.Get());
	r.orig.bind(r.list, kernel.pso.Get());
}

struct Given
{
	uint32_t binding; // of the kernel's GLSL
	ID3D12Resource* buffer;
	uint64_t at = 0u;
};

// A layer on one of ACO's kernels, which makes width x height x channels. k: what the usual kernel has for constants
void RunAco(const Recording& r, const Kernel& kernel, std::span<const uint32_t> k, std::initializer_list<Given> buffers, uint32_t width, uint32_t height, uint32_t channels) noexcept
{
	using What = xefg_aco::AcoRdna2Kernel;
	const What& aco = *kernel.aco;
	xefg_aco::Rdna2Words words;
	words.Constants(k);
	for (const Given& b : buffers)
		words.Buffer(b.binding, gFast.acoChip, { b.buffer->GetGPUVirtualAddress() + b.at, b.buffer->GetDesc().Width - b.at });
	if (!words.valid) // nothing is written then, and the comparison sees it
		return;
	Use(r, kernel);
	const auto groups = [&](const auto& conv, const auto& unet) noexcept {
		return aco.what == What::Motion ? xefg_network_port::ConvDotGroups(conv, width, height, channels) : aco.what == What::UNet ?
			xefg_network_port::UNetDotGroups(unet, width, height, channels) : xefg_network_port::DotGroups{ (width * height + 63u) / 64u, channels / 16u };
	};
	if (kernel.standIn)
	{
		// The same from the 48 constants: what is wrong in them makes another picture
		r.orig.setConstants(r.list, 0, 12, words.words, 0);
		for (const Given& b : buffers)
		{
			const uint32_t* const d = words.words + 16u + 4u * b.binding;
			const D3D12_GPU_VIRTUAL_ADDRESS va = uint64_t{ d[1] } << 32u | d[0];
			const bool read = aco.what == What::Motion ? b.binding == 2u || b.binding == 3u : aco.what == What::UNet && b.binding >= 2u && b.binding <= 4u;
			(read ? r.orig.setRootSrv : r.orig.setRootUav)(r.list, b.binding, va);
		}
		const auto g = groups(kernel.usualConv, kernel.usualUNet);
		r.orig.dispatch(r.list, g.x, g.y, 1);
		return;
	}
	r.orig.setConstants(r.list, 0, words.used, words.words, 0);
	const auto g = groups(aco, aco);
	r.orig.dispatch(r.list, aco.channelsFirst ? g.y : g.x, aco.channelsFirst ? g.x : g.y, 1);
}

bool EnsureTensor(Tensor& t, uint32_t width, uint32_t height, uint32_t channels, uint32_t halo = 2u) noexcept
{
	if (t.buffer && t.width == width && t.height == height && t.channels == channels && t.rows == height + halo)
		return true;
	if (t.buffer)
		gPort.retired.push_back(std::move(t.buffer));
	t = { nullptr, width, height, channels, (width + 15u) / 16u * 16u + 18u, height + halo };
	t.buffer = CreateBuffer(static_cast<uint64_t>(channels / 16u) * t.rows * t.padded * 16u + 65536ULL);
	return t.buffer != nullptr;
}

void Repack(const Recording& r, const Kernel& kernel, ID3D12Resource* out, uint32_t count,
	uint32_t cout, uint32_t chunks, uint32_t group, D3D12_GPU_DESCRIPTOR_HANDLE t0,
	D3D12_GPU_DESCRIPTOR_HANDLE t1 = {}) noexcept
{
	Use(r, kernel);
	const uint32_t constants[4] = { count, cout, chunks, group };
	r.orig.setConstants(r.list, 0, 4, constants, 0);
	r.orig.setRootTable(r.list, 1, t0);
	r.orig.setRootTable(r.list, 2, t1.ptr ? t1 : t0);
	r.orig.setRootUav(r.list, 3, out->GetGPUVirtualAddress());
	r.orig.dispatch(r.list, (count + 63u) / 64u, 1, 1);
}

bool CreateLayer(Part& part, uint32_t i, uint64_t weightBytes, uint64_t paramBytes) noexcept
{
	if (part.weights[i])
		gPort.retired.push_back(std::move(part.weights[i]));
	if (part.params[i])
		gPort.retired.push_back(std::move(part.params[i]));
	part.weights[i] = CreateBuffer(weightBytes);
	part.params[i] = CreateBuffer(paramBytes);
	return part.weights[i] && part.params[i];
}

void ToRead(const Recording& r, Part& part, bool k32)
{
	std::vector<D3D12_RESOURCE_BARRIER> barriers;
	for (uint32_t i = 0; i < kUNetLayers; ++i)
	{
		for (ID3D12Resource* res : { part.weights[i].Get(), part.params[i].Get() })
		{
			if (res)
			{
				D3D12_RESOURCE_BARRIER b{};
				b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
				b.Transition.pResource = res;
				b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
				b.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
				b.Transition.StateAfter = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
				barriers.push_back(b);
			}
		}
	}
	if (!barriers.empty() && r.orig.resourceBarrier)
		r.orig.resourceBarrier(r.list, static_cast<UINT>(barriers.size()), barriers.data());
	part.repacked = true;
	part.k32 = k32;
}

void RecordConv(const Recording& r, const Kernel& kernel, ConvKind kind, int sizeClass, bool fast,
	const Tensor& src, const Tensor& dst, ID3D12Resource* weights, ID3D12Resource* params,
	uint32_t posScale, uint32_t shifts, uint32_t clamp) noexcept
{
	if (kernel.aco)
	{
		const uint32_t k[9] = { dst.width, dst.height, dst.padded, posScale, shifts, 0u, src.height, src.padded, clamp };
		RunAco(r, kernel, k, { { 1u, src.buffer.Get() }, { 2u, weights }, { 3u, params }, { 4u, dst.buffer.Get() } }, dst.width, dst.height, dst.channels);
		UavBarrier(r);
		return;
	}
	Use(r, kernel);
	const bool linAlg = IsLinAlg(r.cfg);
	const auto laCfg = linAlg
		? xefg_network_port::ResolveLinAlgConvConfig(
			r.cfg.linAlgShape, r.cfg.linAlgRtx50, UpstreamConvRow(kind), sizeClass)
		: xefg_network_port::LinAlgConvConfig{};
	const uint32_t unitsX = linAlg ? (((dst.width + 15u) / 16u + laCfg.MT - 1u) / laCfg.MT) : 0u;
	const uint32_t k[12] = { dst.width, dst.height, dst.padded, posScale, shifts, unitsX,
		src.height, src.padded, clamp, 0u, 0u, 0u };
	r.orig.setConstants(r.list, 0, 12, k, 0);
	r.orig.setRootUav(r.list, 1, src.buffer->GetGPUVirtualAddress());
	r.orig.setRootSrv(r.list, 2, weights->GetGPUVirtualAddress());
	r.orig.setRootSrv(r.list, 3, params->GetGPUVirtualAddress());
	r.orig.setRootUav(r.list, 4, dst.buffer->GetGPUVirtualAddress());
	if (linAlg)
	{
		const uint32_t perGroup = laCfg.WAVES / laCfg.KSPLIT;
		r.orig.dispatch(r.list, (unitsX * dst.height + perGroup - 1u) / perGroup, dst.channels / 16u / laCfg.NT, 1);
	}
	else if (r.cfg.vulkan)
	{
		const auto& dotCfg = r.cfg.vulkanTables->conv[gPort.dotTable][static_cast<size_t>(kind)][sizeClass];
		const auto groups = xefg_network_port::ConvDotGroups(dotCfg, dst.width, dst.height, dst.channels);
		r.orig.dispatch(r.list, dotCfg.channelsFirst ? groups.y : groups.x, dotCfg.channelsFirst ? groups.x : groups.y, 1);
	}
	else
	{
		const auto& dotCfg = DotConv(kind, sizeClass, fast ? r.fast : nullptr);
		const auto groups = xefg_network_port::ConvDotGroups(dotCfg, dst.width, dst.height, dst.channels);
		r.orig.dispatch(r.list, groups.x, groups.y, 1);
	}
	UavBarrier(r);
}

enum class Result : uint8_t { Failed, NotReady, Done };

constexpr const char* kTensorSums = "AcoTensorSums"; // PortTensorSums.comp
constexpr const char* kTextureSums = "AcoTextureSums";
constexpr uint32_t kMostWaits = 10u; // times RunConfig::trialWait, for what a list copies that may never be run

Blob VulkanBlob(const char* variant) noexcept
{
	return Blob{ nullptr, 0u, variant };
}

// A layer with fewer products has the weights of one model in its kernels
std::string ProductsName(const ProductsLayer& layer, int32_t model)
{
	return layer.entry.variant + "/" + std::to_string(model);
}

// Whether all of a part's faster kernels were compared
bool IsProven(const Recording& r, uint32_t part, std::vector<std::string>& kernels)
{
	Trial& trial = gPort.trials[part][r.set];
	trial.proven = std::all_of(kernels.begin(), kernels.end(), [](const std::string& k) { return k.empty() || gPort.proven.contains(k); });
	trial.fewer = std::any_of(kernels.begin(), kernels.end(), [](const std::string& k) { return k.find('/') != std::string::npos; });
	if (trial.proven)
		trial.kernels = std::move(kernels);
	return trial.proven;
}

// This recording is one in which they are
void Compare(Recording& r, uint32_t part, std::vector<std::string> kernels)
{
	Trial& trial = gPort.trials[part][r.set];
	if (trial.kernels != kernels) // new, or another size of the picture
	{
		for (ComPtr<ID3D12Resource>* buffer : { std::addressof(trial.sums), std::addressof(trial.read), std::addressof(trial.zeros) })
			if (*buffer)
				gPort.retired.push_back(std::move(*buffer));
		trial = {};
		trial.kernels = std::move(kernels);
	}
	r.trial = true;
}

// Before a part records its layers on Vulkan: whether its faster kernels were compared, or may be in this recording, for which it takes the usual ones
Result Prove(Recording& r, ID3D12Device* device, uint32_t part, std::vector<std::string> kernels, std::vector<Blob> usual)
{
	if (IsProven(r, part, kernels))
		return Result::Done;
	usual.push_back(VulkanBlob(kTensorSums));
	if (part == xefg_dp4a_perf::kDotPortPartUNet)
		usual.push_back(VulkanBlob(kTextureSums));
	if (const ReadyState state = Ready(device, usual, part, r.cfg.readVulkanVariant); state != ReadyState::Ready)
		return state == ReadyState::NotReady ? Result::NotReady : Result::Failed;
	Compare(r, part, std::move(kernels));
	return Result::Done;
}

// The same on DX12, where the usual kernels and those for the sums are there by now
void ProveDx12(Recording& r, uint32_t part, std::vector<std::string> kernels)
{
	if (IsProven(r, part, kernels))
		gFast.partsProven[r.set].fetch_or(static_cast<uint8_t>(1u << part), std::memory_order_acq_rel);
	else
		Compare(r, part, std::move(kernels));
}

// The same for a flow net: one kernel for the layer that halves the picture and one for all after it, between the first layer and the head
Result ProveConvs(Recording& r, ID3D12Device* device, uint32_t part, uint32_t head, const Blob& down, const Blob& conv, ConvKind downKind, ConvKind convKind, int sizeClass)
{
	std::vector<std::string> kernels(head);
	for (uint32_t i = 1u; i < head; ++i)
		if (const std::string name = (i == 1u ? down : conv).variant; VulkanDp4aPolicy::IsFastVariant(name))
			kernels[i] = name;
	const auto& usual = r.cfg.vulkanUsualTables->conv[gPort.dotTable];
	return Prove(r, device, part, std::move(kernels), { VulkanBlob(usual[static_cast<size_t>(downKind)][sizeClass].variant.c_str()),
		VulkanBlob(usual[static_cast<size_t>(convKind)][sizeClass].variant.c_str()) });
}

constexpr uint64_t kTrialRecordingBytes = uint64_t{ 2u } * kUNetLayers * Trial::kWords * sizeof(uint32_t), kTrialBytes = kTrialRecordingBytes * Trial::kRecordings;

void Transit(const Recording& r, ID3D12Resource* buffer, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after) noexcept
{
	D3D12_RESOURCE_BARRIER b{};
	b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
	b.Transition = { buffer, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, before, after };
	r.orig.resourceBarrier(r.list, 1, &b);
}

// Vulkan has no states here. On DX12 the sums are in COMMON between two recordings, which may be in one list
void CopySums(const Recording& r, ID3D12Resource* to, uint64_t toAt, ID3D12Resource* from, uint64_t fromAt, uint64_t bytes) noexcept
{
	if (r.orig.copyBuffer)
		r.orig.copyBuffer(r.list, to, toAt, from, fromAt, bytes);
	else
		r.list->CopyBufferRegion(to, toAt, from, fromAt, bytes);
}

// The sums of this recording start at 0
bool StartSums(const Recording& r, Trial& trial)
{
	for (ComPtr<ID3D12Resource>* const buffer : { std::addressof(trial.zeros), std::addressof(trial.read) })
	{
		if (*buffer)
			continue;
		ComPtr<ID3D12Resource> made = CreateBuffer(kTrialBytes, buffer == std::addressof(trial.zeros) ? D3D12_HEAP_TYPE_UPLOAD : D3D12_HEAP_TYPE_READBACK);
		void* data = nullptr;
		if (!made || FAILED(made->Map(0, nullptr, &data)) || !data)
			return false;
		std::memset(data, 0, kTrialBytes);
		made->Unmap(0, nullptr);
		*buffer = std::move(made);
	}
	if (!trial.sums && !(trial.sums = CreateBuffer(kTrialBytes)))
		return false;
	trial.pixels.resize(trial.kernels.size());
	UavBarrier(r);
	if (!r.cfg.vulkan)
		Transit(r, trial.sums.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
	CopySums(r, trial.sums.Get(), trial.recorded * kTrialRecordingBytes, trial.zeros.Get(), 0u, kTrialRecordingBytes);
	if (!r.cfg.vulkan)
		Transit(r, trial.sums.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	return true;
}

// Sums up what every layer with a faster kernel has written. usual: by the usual kernels, after the faster ones
void SumUp(const Recording& r, uint32_t part, bool usual)
{
	Trial& trial = gPort.trials[part][r.set];
	const Part& p = part == xefg_dp4a_perf::kDotPortPartCoarse ? gPort.coarse : part == xefg_dp4a_perf::kDotPortPartRefine ? gPort.refine : gPort.unet;
	const std::vector<Blob> dx12 = SumsOf(xefg_dp4a_perf::kDotPortPartUNet);
	UavBarrier(r);
	for (uint32_t i = 0u; i < trial.kernels.size(); ++i)
	{
		if (trial.kernels[i].empty())
			continue;
		const uint32_t at = ((trial.recorded * 2u + (usual ? 1u : 0u)) * kUNetLayers + i) * Trial::kWords;
		if (part == xefg_dp4a_perf::kDotPortPartUNet && i == kUNetLayers - 1u) // XeFG's texture
		{
			const auto& size = *Constants(r.captured[i]);
			Use(r, K(r.cfg.vulkan ? VulkanBlob(kTextureSums) : dx12[1]));
			const uint32_t k[12] = { size[0], size[1], 0u, 0u, at };
			r.orig.setConstants(r.list, 0, 12, k, 0);
			r.orig.setRootUav(r.list, 1, trial.sums->GetGPUVirtualAddress());
			r.orig.setRootTable(r.list, 2, Descriptor(r.captured[i], kUav, 0));
			r.orig.dispatch(r.list, (size[0] * size[1] + 63u) / 64u, 1, 1);
			trial.pixels[i] = size[0] * size[1];
			continue;
		}
		const Tensor& t = p.tensors[i];
		Use(r, K(r.cfg.vulkan ? VulkanBlob(kTensorSums) : dx12[0]));
		const uint32_t wrong = !usual ? r.cfg.trialFails >> r.set & 1u : 0u; // the workflow's: it reads other pixels
		const uint32_t k[12] = { t.width, t.height, t.padded - wrong, t.rows, at, usual ? 1u : 0u };
		r.orig.setConstants(r.list, 0, 12, k, 0);
		r.orig.setRootUav(r.list, 1, t.buffer->GetGPUVirtualAddress());
		r.orig.setRootUav(r.list, 2, trial.sums->GetGPUVirtualAddress());
		r.orig.dispatch(r.list, (t.width * t.height + 63u) / 64u, t.channels / 16u, 1);
		trial.pixels[i] = t.width * t.height * (t.channels / 16u);
	}
	UavBarrier(r);
}

// Once the GPU is long done: which kernels have proven themselves. False while there is nothing to read
bool Judge(Recording& r, uint32_t part)
{
	constexpr uint32_t kLost = 3u;
	Trial& trial = gPort.trials[part][r.set];
	if (++trial.waited % r.cfg.trialWait != 0u)
		return false;
	const uint32_t* words = nullptr;
	if (FAILED(trial.read->Map(0, nullptr, reinterpret_cast<void**>(const_cast<uint32_t**>(&words)))) || !words)
		return false;
	uint32_t other = kUNetLayers;
	bool all = true;
	for (uint32_t recording = 0u; recording < Trial::kRecordings; ++recording)
		for (uint32_t i = 0u; i < trial.kernels.size(); ++i)
		{
			const uint32_t* const faster = words + (recording * 2u * kUNetLayers + i) * Trial::kWords;
			const uint32_t* const usual = faster + kUNetLayers * Trial::kWords;
			if (trial.kernels[i].empty())
				continue;
			if (faster[2] != trial.pixels[i] || usual[2] != trial.pixels[i])
				all = false; // the GPU never ran that list
			else if (std::memcmp(faster, usual, 2u * sizeof(uint32_t)) != 0)
				other = (std::min)(other, i); // the layers after it read what it wrote
		}
	trial.read->Unmap(0, nullptr);
	const char* reason = "other_bytes";
	if (!all && other == kUNetLayers)
	{
		if (trial.waited < r.cfg.trialWait * kMostWaits)
			return false;
		if (++trial.lost < kLost)
		{
			trial.state = Trial::State::Recording;
			trial.recorded = trial.waited = 0u;
			return true;
		}
		reason = "nothing_to_compare";
		other = static_cast<uint32_t>(std::find_if(trial.kernels.begin(), trial.kernels.end(), [](const std::string& k) { return !k.empty(); }) - trial.kernels.begin());
	}

	const std::string where = std::string("\"api\":\"") + (r.cfg.vulkan ? "vulkan" : "d3d12") + "\",\"part\":\"" + xefg_dp4a_perf::DotPortPartName(part) + "\"" +
		(r.cfg.vulkan ? "" : std::string(",\"kernels\":\"") + kSetNames[r.set] + "\"");
	if (other == kUNetLayers)
	{
		for (const std::string& kernel : trial.kernels)
			if (!kernel.empty())
				gPort.proven.insert(kernel);
		EmitLog("dp4a_fast_networks", where + ",\"state\":\"proven\",\"recordings\":" + std::to_string(Trial::kRecordings));
	}
	else
	{
		const std::string kernel = trial.kernels[other];
		EmitLog("dp4a_fast_networks", where + ",\"state\":\"off\",\"reason\":\"" + reason + "\",\"layer\":" + std::to_string(other) + ",\"kernel\":\"" + kernel + "\"");
		if (const auto slash = kernel.find('/'); slash != std::string::npos) // of the layers with fewer products, which the others can do without
		{
			const int32_t model = std::atoi(kernel.c_str() + slash + 1u);
			gPort.products[model].state = Products::State::Failed;
			ProductsFailed(model, reason, kernel.substr(0u, slash).c_str(), S_OK);
		}
		else if (r.cfg.vulkan)
			gPort.vkFailedVariants.insert(kernel); // the usual tables from the next recording on, as if the driver had refused it
		else
			FailSets(SetBit(r.set)); // the same
	}
	for (ComPtr<ID3D12Resource>* buffer : { std::addressof(trial.sums), std::addressof(trial.read), std::addressof(trial.zeros) })
		if (*buffer)
			gPort.retired.push_back(std::move(*buffer));
	trial = {};
	return true;
}

using RecordFn = Result (*)(Recording&);

// Records a part, with its faster kernels only once they are proven
Result RecordProven(Recording& r, uint32_t part, RecordFn record)
{
	if (!r.cfg.vulkanUsualTables && !r.fast)
		return record(r);
	Trial& trial = gPort.trials[part][r.set];
	const auto byUsual = [&] { // what it finds out isn't about the faster ones
		Recording usual = r;
		if (r.cfg.vulkanUsualTables)
			usual.cfg.vulkanTables = r.cfg.vulkanUsualTables;
		usual.cfg.vulkanUsualTables = nullptr;
		usual.fast = nullptr;
		return record(usual);
	};
	if (trial.state == Trial::State::Waiting && !Judge(r, part))
		return byUsual();
	r.trial = false;
	const Result faster = record(r); // sets r.trial, and may start another trial
	if (faster != Result::Done || !r.trial)
		return faster;
	if (!StartSums(r, trial))
		return byUsual(); // another time
	SumUp(r, part, false);
	if (const Result by = byUsual(); by != Result::Done)
		return by;
	SumUp(r, part, true);
	const bool last = ++trial.recorded == Trial::kRecordings;
	if (!r.cfg.vulkan)
		Transit(r, trial.sums.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, last ? D3D12_RESOURCE_STATE_COPY_SOURCE : D3D12_RESOURCE_STATE_COMMON);
	if (last)
	{
		CopySums(r, trial.read.Get(), 0u, trial.sums.Get(), 0u, kTrialBytes);
		if (!r.cfg.vulkan)
			Transit(r, trial.sums.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
		UavBarrier(r);
		trial.state = Trial::State::Waiting;
		trial.waited = 0u;
	}
	return Result::Done;
}

// The recording by one set of its kernels, until the end of the scope
struct WithSet
{
	Recording& r;
	const VulkanDp4aPolicy::VulkanDotTables* const tables;
	const VulkanDp4aPolicy::VulkanDotTables* const usual;
	const xefg_dp4a_fast::Kernels* const fast;

	WithSet(Recording& recording, uint32_t set) noexcept
		: r(recording), tables(r.cfg.vulkanTables), usual(r.cfg.vulkanUsualTables), fast(r.fast)
	{
		r.set = set; // and it stays: what ran last
		r.fast = r.sets[set];
		if (set != kUsual)
			return;
		if (usual)
			r.cfg.vulkanTables = usual;
		r.cfg.vulkanUsualTables = nullptr;
	}
	~WithSet()
	{
		r.cfg.vulkanTables = tables;
		r.cfg.vulkanUsualTables = usual;
		r.fast = fast;
	}
	WithSet(const WithSet&) = delete;
	WithSet& operator=(const WithSet&) = delete;
};

// The size of a part, by what XeFG would have dispatched, and which faster kernels it has
uint64_t SpeedKey(const Recording& r, uint32_t part) noexcept
{
	uint64_t key = Fnv1a64(&r.cfg.model, sizeof(r.cfg.model));
	const auto add = [&key](const void* data, size_t size) { key = key * 0x100000001b3ULL ^ Fnv1a64(data, size); };
	for (const Capture& c : r.captured)
		add(c.groups, sizeof(c.groups));
	if (r.cfg.vulkan)
		for (const std::string& kernel : gPort.trials[part][kDeltaFg].kernels)
			add(kernel.data(), kernel.size());
	if (const int32_t scale = WantedUNetScale(); part == xefg_dp4a_perf::kDotPortPartUNet)
		add(&scale, sizeof(scale));
	return key;
}

// The pixels or channels side by side in a set's groups on DX12
uint32_t LanesOf(uint32_t set, uint32_t usual) noexcept { return set == kUsual ? usual : set == kWave64 ? 64u : 32u; }

// What became of a part's faster kernels, each set of them once
void SaySpeed(const Recording& r, uint32_t part, Speed& speed)
{
	using State = xefg_dp4a_perf::KernelTrial::State;
	const auto& contest = speed.contest;
	for (uint32_t set = kUsual + 1u; set < kSets; ++set)
	{
		const auto& met = contest.Of(set);
		if ((speed.said & SetBit(set)) != 0u || met.state == State::Running)
			continue;
		speed.said |= SetBit(set);
		const uint32_t runs = met.state == State::Fast || (met.state == State::NoTimes && met.against == kUsual) ? set : met.against;
		char numbers[128]{}, which[160]{};
		std::snprintf(numbers, sizeof(numbers), ",\"less_time_percent\":%.1f,\"give_or_take\":%.1f,\"compared\":%u", 100.0 * met.gain, 100.0 * met.spread, met.compared);
		if (!r.cfg.vulkan)
			std::snprintf(which, sizeof(which), ",\"kernels\":\"%s\",\"wave\":%u,\"tried\":\"%s\",\"against\":\"%s\"", kSetNames[runs], LanesOf(runs, speed.usualLanes), kSetNames[set],
				kSetNames[met.against]);
		EmitLog("dp4a_fast_networks", std::string("\"api\":\"") + (r.cfg.vulkan ? "vulkan" : "d3d12") + "\",\"part\":\"" + xefg_dp4a_perf::DotPortPartName(part) + "\",\"state\":\"timed\",\"runs\":\"" +
			(runs == kUsual ? "usual" : "faster") + "\"" + which + (met.state == State::NoTimes ? ",\"reason\":\"no_times\"" : numbers));
	}
}

// The times that came since the last recording of the part. takes: as RunConfig's
void ReadTimes(const Recording& r, Speed& speed, const std::array<double, xefg_dp4a_perf::KernelContest::kMost>& takes)
{
	using namespace xefg_dp4a_perf;
	if (!speed.times)
	{
		speed.times = std::make_unique<KernelTimes>();
		ComPtr<ID3D12Device> device;
		ComPtr<ID3D12CommandQueue> queue; // only asked how fast its clock runs
		const D3D12_COMMAND_QUEUE_DESC desc{ r.list->GetType() };
		if (SUCCEEDED(r.list->GetDevice(IID_PPV_ARGS(&device))) && SUCCEEDED(device->CreateCommandQueue(&desc, IID_PPV_ARGS(&queue))))
			speed.times->Start(device.Get(), queue.Get());
	}
	for (const KernelTimes::Time& time : speed.times->Read())
		speed.contest.Took(time.tag, time.seconds * takes[speed.whose[((time.tag & 0xffffu) - 1u) % KernelTrial::kTurns]]);
}

// The quickest set so far runs until the one that is on trial is compiled and proven
Result RecordRival(Recording& r, ID3D12Device* device, uint32_t part, uint32_t rival, uint32_t best, RecordFn record)
{
	if (best != kUsual)
	{
		const WithSet scope(r, rival);
		if (FastReady(device, r, part) && (gPort.trials[part][rival].state != Trial::State::Waiting || Judge(r, part)))
			best = kUsual;
	}
	const WithSet scope(r, best != kUsual ? best : rival);
	return RecordProven(r, part, record);
}

// A part that has faster kernels: rivals, a bit for each set. Once one is there and proven, it and the quickest so far, which are the usual ones to begin
// with, take turns until it's known which take less time. Then it's the next one's turn
Result RecordFaster(Recording& r, ID3D12Device* device, uint32_t part, uint32_t rivals, RecordFn record)
{
	using namespace xefg_dp4a_perf;
	Speed& speed = gPort.speeds[part];
	KernelContest& contest = speed.contest;
	const auto there = [&](uint32_t rival) {
		speed.waits = true;
		const Trial& trial = gPort.trials[part][rival];
		if (r.cfg.vulkanUsualTables)
		{
			if (!trial.proven)
				return false;
			if (std::all_of(trial.kernels.begin(), trial.kernels.end(), [](const std::string& kernel) { return kernel.empty(); }))
				return speed.waits = false; // all of them are left out
			// The U-Net's layers with fewer products are still to come, and once the usual kernels have won nobody would ask for them
			const auto products = gPort.products.find(r.cfg.model);
			if (part == kDotPortPartUNet && !trial.fewer && !r.cfg.vulkanTables->products.empty() && r.cfg.shaderInt16 &&
				(products == gPort.products.end() || products->second.state != Products::State::Failed))
				return false;
		}
		else
		{
			const std::vector<Blob> kernels = FastOf(*r.sets[rival], rival, part);
			if (!trial.proven || !std::all_of(kernels.begin(), kernels.end(), [](const Blob& b) { return gPort.kernels.contains(b.data); }))
				return false;
		}
		speed.waits = false;
		return true;
	};
	// M1 compares with and without them itself, and whatever else it measures needs the same kernels in every frame
	if (xefg_measure::IsMeasuringOnRoute(r.cfg.vulkan ? xefg_measure::Route::Vulkan : xefg_measure::Route::DlssgD3D12) ||
		(!r.cfg.vulkan && xefg_measure::IsMeasuringOnRoute(xefg_measure::Route::Host)))
	{
		const uint32_t best = contest.Best();
		const WithSet scope(r, (rivals >> best & 1u) != 0u ? best : static_cast<uint32_t>(std::countr_zero(rivals)));
		return RecordProven(r, part, record);
	}

	const auto about = [&] {
		const uint64_t key = SpeedKey(r, part);
		if (contest.For(key, rivals))
			speed.said = 0u;
		speed.of = key;
		speed.usualLanes = r.cfg.vulkan ? 0u : r.cfg.dotWaveSize;
	};
	if (!r.cfg.vulkan) // there only the proof says which kernels it's about
		about();
	const uint32_t rival = r.cfg.vulkan ? kDeltaFg : contest.Rival();
	if (rival == kUsual)
		speed.waits = false;
	else if (!there(rival))
		return RecordRival(r, device, part, rival, r.cfg.vulkan ? kUsual : contest.Best(), record);
	if (r.cfg.vulkan)
		about();

	if (contest.Rival() != kUsual)
		ReadTimes(r, speed, r.cfg.takes);
	// Where these times have settled it, the next one has yet to be there
	const KernelContest::Turn turn = contest.Rival() == rival ? contest.Next() : KernelContest::Turn{ contest.Best(), 0u };
	r.timed = contest.Rival() != kUsual;
	SaySpeed(r, part, speed);
	uint32_t place = KernelTimes::kNone;
	if (turn.tag != 0u)
	{
		speed.whose[((turn.tag & 0xffffu) - 1u) % KernelTrial::kTurns] = static_cast<uint8_t>(turn.kernel);
		place = speed.times->Begin(r.list, turn.tag);
	}
	Result result = Result::Failed;
	{
		const WithSet scope(r, turn.kernel);
		result = turn.kernel != kUsual ? RecordProven(r, part, record) : record(r);
	}
	if (place != KernelTimes::kNone)
		speed.times->End(r.list, place);
	// Not the time of these kernels: there is none, nothing was recorded, or both were for a comparison
	if (turn.tag != 0u && (place == KernelTimes::kNone || result != Result::Done || r.trial || r.faster != (turn.kernel != kUsual)))
		contest.Took(turn.tag, 0.0);
	return result;
}

// False: the driver crashed in an earlier session while a part ran by these kernels for the first times
bool MayRun(uint32_t part, uint32_t set)
{
	FirstRuns& runs = gPort.firstRuns[part][set];
	if (runs.state == FirstRuns::State::New)
		runs.state = xefg_dp4a_perf::KernelAllowed(kRuns[part][set]) ? FirstRuns::State::Allowed : FirstRuns::State::LeftOut;
	return runs.state != FirstRuns::State::LeftOut;
}

// After a part was recorded, by the sets of kernels in the mask
void HasRun(uint32_t part, uint32_t sets)
{
	for (uint32_t set = 0u; set < kSets; ++set)
	{
		FirstRuns& runs = gPort.firstRuns[part][set];
		if (runs.state == FirstRuns::State::Allowed && (sets & SetBit(set)) != 0u)
		{
			xefg_dp4a_perf::KernelEnter(kRuns[part][set]);
			runs.state = FirstRuns::State::Running;
		}
		else if (runs.state == FirstRuns::State::Running && ++runs.recorded == FirstRuns::kCount)
		{
			xefg_dp4a_perf::KernelLeave(kRuns[part][set]);
			runs.state = FirstRuns::State::Over;
		}
	}
}

// Upstream's kernels in waves of 64, where a card isn't told beforehand which waves suit it: the same arithmetic as in waves of 32, with as many pixels again in
// a group. Which row of its tables goes by the size, as there. Another row than the part then takes would still give the same bytes. False: the part won't
// be recorded at all
bool Widen(const Recording& r, uint32_t part) noexcept
{
	xefg_dp4a_fast::Kernels& wide = gPort.wide;
	const bool unet = part == xefg_dp4a_perf::kDotPortPartUNet;
	const std::vector<uint32_t>* const k = r.captured.size() > 1u ? Constants(r.captured[unet ? 0u : 1u]) : nullptr;
	if (!k || k->size() < (unet ? 2u : 6u))
		return false;
	if (unet)
	{
		const int32_t scale = WantedUNetScale();
		const uint32_t w = xefg_network_port::ScaledUNetSize((*k)[0], scale), h = xefg_network_port::ScaledUNetSize((*k)[1], scale);
		const auto& layers = PortUNetDotDxilLayers[1][UNetSizeClass(w, h)];
		std::copy(std::begin(layers), std::end(layers), wide.unet);
		wide.scaled = w != (*k)[0] || h != (*k)[1];
		if (wide.scaled)
		{
			const auto& own = PortUNetScaleDxilLayers[1][UNetSizeClass(w, h)];
			wide.unet[0] = own.first;
			wide.unet[kUNetLayers - 1u] = own.last;
		}
		return true;
	}
	const bool coarse = part == xefg_dp4a_perf::kDotPortPartCoarse;
	const int size = coarse ? CoarseSizeClass((*k)[4]) : RefineSizeClass((*k)[4]);
	(coarse ? wide.coarseDown : wide.refineDown) = PortDotDxilConvs[1][UpstreamConvRow(coarse ? ConvKind::Stride2In112 : ConvKind::Stride2In32)][size];
	(coarse ? wide.coarseConv : wide.refineConv) = PortDotDxilConvs[1][UpstreamConvRow(coarse ? ConvKind::In224 : ConvKind::In64)][size];
	return true;
}

// ACO's kernels for the sizes of the recording that is on. False: the part won't be recorded at all
bool ByAco(const Recording& r, uint32_t part) noexcept
{
	xefg_dp4a_fast::Kernels& aco = gPort.aco;
	const bool unet = part == xefg_dp4a_perf::kDotPortPartUNet;
	const std::vector<uint32_t>* const k = r.captured.size() > 1u ? Constants(r.captured[unet ? 0u : 1u]) : nullptr;
	if (!k || k->size() < (unet ? 2u : 6u))
		return false;
	const auto elf = [](int8_t kernel) noexcept { return gFast.acoPack.Find(static_cast<size_t>(kernel), gFast.acoChip.machine).elf; };
	const auto conv = [&](int8_t kernel) noexcept -> PortDotConv {
		const auto& a = xefg_aco::kAcoRdna2Kernels[kernel];
		return { elf(kernel).data(), elf(kernel).size(), a.OC, a.PX, a.LANES, a.WAVES, a.KSPLIT };
	};
	if (unet)
	{
		const int32_t scale = WantedUNetScale();
		const auto& size = xefg_aco::kAcoRdna2Sizes[UNetSizeClass(xefg_network_port::ScaledUNetSize((*k)[0], scale), xefg_network_port::ScaledUNetSize((*k)[1], scale))];
		for (uint32_t i = 0u; i < kUNetLayers; ++i)
		{
			aco.unet[i] = {};
			if (size.unet[i] < 0)
				continue;
			const auto& a = xefg_aco::kAcoRdna2Kernels[size.unet[i]];
			aco.unet[i] = { elf(size.unet[i]).data(), elf(size.unet[i]).size(), a.OC, a.PX, a.LANES, a.WAVES, a.OSPLIT, a.BSPLIT, a.TW, a.patch, a.TW != 0u };
		}
		aco.up = { elf(xefg_aco::kAcoRdna2Up).data(), elf(xefg_aco::kAcoRdna2Up).size() };
		return true;
	}
	if (part == xefg_dp4a_perf::kDotPortPartCoarse)
	{
		aco.coarseDown = conv(xefg_aco::kAcoRdna2CoarseDown);
		aco.coarseConv = conv(xefg_aco::kAcoRdna2Sizes[CoarseSizeClass((*k)[4])].coarse);
		return true;
	}
	aco.refineDown = conv(xefg_aco::kAcoRdna2RefineDown);
	aco.refineConv = conv(xefg_aco::kAcoRdna2Refine);
	return true;
}

// The faster sets that a part can be recorded by, a bit for each
uint32_t RivalsOf(const Recording& r, uint32_t part)
{
	if (r.cfg.vulkan)
		return r.cfg.vulkanUsualTables && MayRun(part, kDeltaFg) ? SetBit(kDeltaFg) : 0u;
	uint32_t rivals = 0u;
	for (uint32_t set = kUsual + 1u; set < kSets; ++set)
	{
		if (!r.sets[set] || (gFast.failedSets.load(std::memory_order_acquire) & SetBit(set)) != 0 || !MayRun(part, set) || (set == kWave64 && !Widen(r, part)) || (set == kAco && !ByAco(r, part)))
			continue;
		const std::vector<Blob> kernels = FastOf(*r.sets[set], set, part), sums = SumsOf(part);
		if (kernels.empty()) // all of them are left out, and nothing is waited for
		{
			SetReady(set, part);
			gFast.partsProven[set].fetch_or(static_cast<uint8_t>(1u << part), std::memory_order_acq_rel);
			continue;
		}
		// One that the driver crashed in never comes, and neither does what it takes to compare them
		const auto lacks = [](const Blob& b) { return gPort.failedBlobs.contains(b.data); };
		if (std::none_of(kernels.begin(), kernels.end(), lacks) && (gPort.trials[part][set].proven || std::none_of(sums.begin(), sums.end(), lacks)))
			rivals |= SetBit(set);
	}
	return rivals;
}

// The side frames' U-Net in the place of the other one, until the end of the scope
struct SideUNet
{
	const bool on;

	explicit SideUNet(bool on) noexcept : on(on) { Swap(); }
	~SideUNet() { Swap(); }
	SideUNet(const SideUNet&) = delete;
	SideUNet& operator=(const SideUNet&) = delete;

	void Swap() const noexcept
	{
		if (!on)
			return;
		std::swap(gPort.unet.tensors, gPort.side.tensors);
		std::swap(gPort.unet.ups, gPort.side.ups);
		std::swap(gPort.unet.reduced, gPort.side.reduced);
		std::swap(gPort.trials[xefg_dp4a_perf::kDotPortPartUNet], gPort.side.trials);
		std::swap(gPort.speeds[xefg_dp4a_perf::kDotPortPartUNet], gPort.side.speed);
	}
};

// Its memory, once nobody wants it any more
void RetireSideUNet()
{
	if (!gPort.side.tensors[0].buffer)
		return;
	const auto retire = [](auto& tensors) {
		for (Tensor& tensor : tensors)
		{
			if (tensor.buffer)
				gPort.retired.push_back(std::move(tensor.buffer));
			tensor = {};
		}
	};
	retire(gPort.side.tensors);
	retire(gPort.side.ups);
	retire(gPort.side.reduced);
}

Result RecordPart(Recording& r, uint32_t part, RecordFn record)
{
	// Another device than before, and all that is known of the kernels begins anew: before anything here goes by it
	ComPtr<ID3D12Device> device;
	if (FAILED(r.list->GetDevice(IID_PPV_ARGS(&device))) || !Prepare(device.Get(), r.cfg.dotWaveSize) || !MayRun(part, kUsual))
		return Result::Failed;
	if (!gUNetSideHalf.load(std::memory_order_acquire))
		RetireSideUNet();
	if (gDeepReuse.load(std::memory_order_acquire) < 2)
		for (Tensor& deep : gPort.deep)
			if (deep.buffer)
				gPort.retired.push_back(std::move(std::exchange(deep, {}).buffer));
	const bool hasSmaller = r.cfg.vulkan ? r.cfg.vulkanTables && r.cfg.vulkanTables->hasScaled : !IsLinAlg(r.cfg);
	const SideUNet side(part == xefg_dp4a_perf::kDotPortPartUNet && hasSmaller && IsSideUNet());
	r.trial = r.faster = r.timed = false;
	Result result = Result::Failed;
	const uint32_t rivals = RivalsOf(r, part);
	r.rivals = rivals != 0u;
	if (r.rivals)
		result = RecordFaster(r, device.Get(), part, rivals, record);
	else
	{
		const WithSet scope(r, kUsual);
		result = record(r);
	}
	if (result == Result::Done)
		HasRun(part, (!r.faster || r.trial ? SetBit(kUsual) : 0u) | (r.faster ? SetBit(r.set) : 0u));
	return result;
}

// ---- The port against the way without it. That one is whatever a dispatch of XeFG's becomes when the port leaves it alone: XeFG's own shader, or on an
// RX 7000 the one that wmma_route.cpp has for it. So it isn't replayed from what was captured, which would be XeFG's own shader everywhere: the
// dispatches of the part go through as they come

// Whether nothing of the part's kernels is still being compiled, compared or timed against each other. After it was recorded
bool FasterSettled(const Recording& r, uint32_t part) noexcept
{
	if (r.trial || r.timed)
		return false;
	const Speed& speed = gPort.speeds[part];
	return !r.rivals || (!speed.waits && speed.contest.Rival() == kUsual);
}

// M1 compares by itself and needs the same in every frame. A U-Net at a part of its size, or a net without some of its layers, only the port has
bool IsTimedWithout(const Recording& r, uint32_t part) noexcept
{
	if (!r.cfg.timed || !gPort.settled[part])
		return false;
	if (part == xefg_dp4a_perf::kDotPortPartUNet && (gUNetScale.load(std::memory_order_acquire) != 0 || gUNetSideHalf.load(std::memory_order_acquire) || gDeepReuse.load(std::memory_order_acquire) > 1))
		return false;
	if (part == xefg_dp4a_perf::kDotPortPartCoarse && gCoarseReuse.load(std::memory_order_acquire) > 1)
		return false;
	return !xefg_measure::IsMeasuringOnRoute(r.cfg.vulkan ? xefg_measure::Route::Vulkan : xefg_measure::Route::DlssgD3D12) &&
		(r.cfg.vulkan || !xefg_measure::IsMeasuringOnRoute(xefg_measure::Route::Host));
}

// The size of the part, by its first dispatch, and what the port runs it by
uint64_t WithoutKey(const Recording& r, uint32_t part, const std::array<UINT, 3>& groups) noexcept
{
	uint32_t offered = r.cfg.vulkanUsualTables ? SetBit(kDeltaFg) : 0u;
	for (uint32_t set = kUsual + 1u; set < kSets; ++set)
		offered |= r.sets[set] ? SetBit(set) : 0u;
	const uint32_t what[] = { static_cast<uint32_t>(r.cfg.model), groups[0], groups[1], groups[2], static_cast<uint32_t>(r.cfg.backend), static_cast<uint32_t>(r.cfg.linAlgShape),
		r.cfg.dotWaveSize, offered, gPort.runs[part] };
	return Fnv1a64(what, sizeof(what)) | 1u;
}

// What came of it, once. In this contest 0 is the way without the port, and 1 the port
constexpr uint32_t kPort = 1u;

void SayWithout(const Recording& r, uint32_t part, Speed& speed)
{
	using State = xefg_dp4a_perf::KernelTrial::State;
	const auto& met = speed.contest.Of(kPort);
	const State state = met.state;
	if (speed.said != 0u || state == State::Running)
		return;
	speed.said = SetBit(kPort);
	gPartLost[part].store(state == State::Ordinary, std::memory_order_release);
	char numbers[128]{};
	std::snprintf(numbers, sizeof(numbers), ",\"less_time_percent\":%.1f,\"give_or_take\":%.1f,\"compared\":%u", 100.0 * met.gain, 100.0 * met.spread, met.compared);
	EmitLog("network_port_timed", std::string("\"api\":\"") + (r.cfg.vulkan ? "vulkan" : "d3d12") + "\",\"model\":" + std::to_string(r.cfg.model) + ",\"part\":\"" + xefg_dp4a_perf::DotPortPartName(part) +
		"\",\"runs\":\"" + (state == State::Ordinary ? "without_port" : "port") + "\"" + (state == State::NoTimes ? ",\"reason\":\"no_times\"" : numbers));
}

// Starts the clock of a part, for either way behind the same wait
void StartTurn(Recording& r, uint32_t part)
{
	r.place = xefg_dp4a_perf::KernelTimes::kNone;
	if (r.turn == 0u)
		return;
	UavBarrier(r);
	r.place = gPort.without[part].times ? gPort.without[part].times->Begin(r.list, r.turn) : r.place;
}

// And stops it. good: what was recorded is what the turn was for
void EndTurn(Recording& r, uint32_t part, bool good)
{
	Speed& speed = gPort.without[part];
	if (r.place != xefg_dp4a_perf::KernelTimes::kNone && speed.times)
		speed.times->End(r.list, r.place);
	if (r.turn != 0u && (!good || r.place == xefg_dp4a_perf::KernelTimes::kNone))
		speed.contest.Took(r.turn, 0.0);
	r.turn = 0u;
	r.place = xefg_dp4a_perf::KernelTimes::kNone;
}

constexpr bool IsFirstLayer(Layer layer) noexcept
{
	return layer == Layer::CoarseIn || layer == Layer::RefineIn || layer == Layer::UNet0;
}

// Asked for every dispatch of a part. True: it goes to the list as it is
bool GoesUntouched(Recording& r, uint32_t part, const std::array<UINT, 3>& groups)
{
	using namespace xefg_dp4a_perf;
	const Layer layer = r.shader->layer;
	const bool first = IsFirstLayer(layer);
	if (r.untouched.part == part && !first)
	{
		++r.untouched.dispatches;
		r.untouched.last = layer == Layer::CoarseHead || layer == Layer::RefineHead || (layer == Layer::UNet9 && r.untouched.dispatches == kUNetLayers);
		return true;
	}
	if (!r.captured.empty())
		return false;
	r.untouched = {};
	r.turn = 0u;
	r.place = KernelTimes::kNone;
	if (!first)
		return false;

	std::scoped_lock guard(gLock);
	if (!IsTimedWithout(r, part))
		return false;
	Speed& speed = gPort.without[part];
	speed.of = WithoutKey(r, part, groups);
	if (speed.contest.For(speed.of, SetBit(kPort)))
	{
		speed.said = 0u;
		gPartLost[part].store(false, std::memory_order_release);
	}
	if (speed.contest.Rival() != 0u)
		ReadTimes(r, speed, { 1.0, r.cfg.portTakes });
	const KernelContest::Turn turn = speed.contest.Next();
	SayWithout(r, part, speed);
	r.turn = turn.tag;
	if (turn.tag != 0u)
		speed.whose[((turn.tag & 0xffffu) - 1u) % KernelTrial::kTurns] = static_cast<uint8_t>(turn.kernel);
	if (turn.kernel == kPort)
		return false; // StartTurn once all of it is captured
	StartTurn(r, part);
	r.untouched = { part, 1u, false };
	return true;
}

// Model 16's heads, twelve outputs of the last layer alone (PortCoarse.hlsl, KIND 4). blocks: that one's channels / 16
constexpr uint32_t kHead16Outputs = 12u;

bool RepackHead16(const Recording& r, Part& part, uint32_t head, uint32_t blocks)
{
	const auto w = Descriptor(r.captured[head], kSrv, 1u), bias = Descriptor(r.captured[head], kSrv, 2u);
	const uint32_t dwords = kHead16Outputs * blocks * 4u;
	if (!w.ptr || !bias.ptr || !CreateLayer(part, head, dwords * 4ULL, kHead16Outputs * 4ULL))
		return false;
	Repack(r, K(PortRepackHead16), part.weights[head].Get(), dwords, kHead16Outputs, blocks * 4u, 0, w);
	Repack(r, K(PortRepackHeadBias), part.params[head].Get(), kHead16Outputs, kHead16Outputs, 0, 0, bias);
	return true;
}

void RecordHead16(const Recording& r, const Part& part, uint32_t head, uint32_t blocks, D3D12_GPU_DESCRIPTOR_HANDLE out, bool third) noexcept
{
	const auto& c = r.captured[head];
	const auto& k = *Constants(c);
	const auto& in = part.tensors[head - 1u];
	// XeFG's threads, 8 x 8 a group, as far as its grid of cells goes: two by two of them a pixel
	const uint32_t gx = (std::min)(c.groups[0] * 8u, k[2] / 2u), gy = (std::min)(c.groups[1] * 8u, k[5] / 2u);
	Use(r, K(PortHead16));
	const uint32_t ch[12] = { in.width, in.height, k[2], k[7], k[8], in.padded, blocks, c.shader->clamp, gx, gy, third ? 1u : 0u, 0 };
	r.orig.setConstants(r.list, 0, 12, ch, 0);
	r.orig.setRootUav(r.list, 1, in.buffer->GetGPUVirtualAddress());
	r.orig.setRootSrv(r.list, 2, part.weights[head]->GetGPUVirtualAddress());
	r.orig.setRootSrv(r.list, 3, part.params[head]->GetGPUVirtualAddress());
	r.orig.setRootTable(r.list, 4, out);
	r.orig.dispatch(r.list, (gx * gy * 4u + 63u) / 64u, 1, 1);
	UavBarrier(r);
}

bool RepackCoarse(const Recording& r, const std::vector<Capture>& c, bool k32)
{
	auto& part = gPort.coarse;
	const bool model16 = r.cfg.model == xefg_network_port::kPortedXmxModel;
	const uint32_t head = static_cast<uint32_t>(c.size()) - 1u;
	if (model16 && !RepackHead16(r, part, head, 14u))
		return false;
	for (uint32_t i = 0; i < head + (model16 ? 0u : 1u); ++i)
	{
		const auto& l = c[i];
		const auto w = Descriptor(l, kSrv, i == head ? 2u : 1u);
		const auto bias = Descriptor(l, kSrv, i == head ? 3u : 2u);
		const auto neg = Descriptor(l, kSrv, 3u);
		if (!w.ptr || !bias.ptr || (i < head && !neg.ptr))
			return false;

		const uint32_t cout = i == 0u ? 128u : i == head ? 20u : 224u;
		const uint32_t chunks = i == 1u ? 7u : 14u;
		const uint64_t weightBytes = i == 0u ? 128ULL * 9 * 4 : i == head ? 20ULL * 56 * 4 :
			static_cast<uint64_t>(cout) * chunks * (k32 ? 6ULL * 32 : 9ULL * 16);
		if (!CreateLayer(part, i, weightBytes, i == head ? 20ULL * 4 : static_cast<uint64_t>(cout) * 8))
			return false;

		const uint32_t dwords = static_cast<uint32_t>(weightBytes / 4);
		if (i == 0u)
			Repack(r, K(PortRepack6468), part.weights[i].Get(), dwords, cout, 0, 0, w);
		else if (i == head)
			Repack(r, K(PortRepackHead), part.weights[i].Get(), dwords, cout, 0, 0, w);
		else
			Repack(r, K(k32 ? PortRepackConvK32 : PortRepackConv), part.weights[i].Get(), dwords, cout, chunks, 8, w);

		if (i == head)
			Repack(r, K(PortRepackHeadBias), part.params[i].Get(), 20, 20, 0, 0, bias);
		else
			Repack(r, K(PortRepackParams), part.params[i].Get(), cout, cout, 0, 0, bias, neg);
	}
	ToRead(r, part, k32);
	return true;
}

// Asked once for the coarse net that is about to be recorded, before the U-Net of its frame begins: whether what it found for an earlier picture will do
bool TakeCoarseLayers(uint64_t size) noexcept
{
	const int32_t every = gUNetScaleSuspended.load(std::memory_order_acquire) ? 1 : gCoarseReuse.load(std::memory_order_acquire);
	if (every < 2)
		return false;
	xefg_deep_reuse::Frame f = tPairFrames.first;
	f.place += tPairFrames.unets;
	std::scoped_lock guard(gDeepLock);
	const bool taken = gCoarseKept.Take(every, f, size);
	(taken ? gCoarseTaken : gCoarseMade).fetch_add(1u, std::memory_order_relaxed);
	return taken;
}

Result RecordCoarse(Recording& r)
{
	ComPtr<ID3D12Device> device;
	if (FAILED(r.list->GetDevice(IID_PPV_ARGS(&device))) || !Prepare(device.Get(), r.cfg.dotWaveSize))
		return Result::Failed;

	const auto& c = r.captured;
	const std::vector<uint32_t>* k[kMostFlowLayers]{};
	const bool model16 = r.cfg.model == xefg_network_port::kPortedXmxModel;
	const uint32_t head = static_cast<uint32_t>(c.size()) - 1u; // the layer, so one more than its input's
	const auto features = Descriptor(c[0], kSrv, 0);
	const auto flow = Descriptor(c[head], kUav, 0);
	if (!AllConstants(c, k) || !features.ptr || !flow.ptr)
		return Result::Failed;

	const auto& k0 = *k[0];
	const uint32_t w0 = k0[4], h0 = k0[5], w1 = (*k[1])[4], h1 = (*k[1])[5];
	const int sizeClass = CoarseSizeClass(w1);
	const bool linAlg = !r.cfg.vulkan && IsLinAlg(r.cfg);
	const bool k32 = !r.cfg.vulkan && IsK32(r.cfg);
	if (r.cfg.vulkan && (!r.cfg.vulkanTables || !r.cfg.vulkanTables->valid || !r.cfg.readVulkanVariant))
		return Result::Failed;
	Blob convDown = r.cfg.vulkan
		? Blob{ nullptr, 0u, r.cfg.vulkanTables->conv[gPort.dotTable][static_cast<size_t>(ConvKind::Stride2In112)][sizeClass].variant.c_str() }
		: linAlg
			? LinAlgConvBlob(r.cfg, ConvKind::Stride2In112, sizeClass)
			: Blob{ DotConv(ConvKind::Stride2In112, sizeClass).blob, DotConv(ConvKind::Stride2In112, sizeClass).size };
	Blob conv = r.cfg.vulkan
		? Blob{ nullptr, 0u, r.cfg.vulkanTables->conv[gPort.dotTable][static_cast<size_t>(ConvKind::In224)][sizeClass].variant.c_str() }
		: linAlg
			? LinAlgConvBlob(r.cfg, ConvKind::In224, sizeClass)
			: Blob{ DotConv(ConvKind::In224, sizeClass).blob, DotConv(ConvKind::In224, sizeClass).size };
	const auto readyState = Ready(device.Get(), {
		B(PortCoarseIn), model16 ? B(PortHead16) : B(PortCoarseHead), B(PortRepack6468),
		k32 ? B(PortRepackConvK32) : B(PortRepackConv),
		B(PortRepackParams), model16 ? B(PortRepackHead16) : B(PortRepackHead), B(PortRepackHeadBias),
		convDown, conv
	}, xefg_dp4a_perf::kDotPortPartCoarse, r.cfg.readVulkanVariant);
	if (readyState == ReadyState::NotReady)
		return Result::NotReady;
	if (readyState == ReadyState::Failed)
		return Result::Failed;
	if (r.cfg.vulkanUsualTables)
		if (const Result proof = ProveConvs(r, device.Get(), xefg_dp4a_perf::kDotPortPartCoarse, head, convDown, conv, ConvKind::Stride2In112, ConvKind::In224, sizeClass);
			proof != Result::Done)
			return proof;

	const bool fast = FastReady(device.Get(), r, xefg_dp4a_perf::kDotPortPartCoarse);
	r.faster = fast || r.cfg.vulkanUsualTables;
	if (fast)
	{
		std::vector<std::string> kernels(head);
		convDown = FastBlob(r.fast->coarseDown, r.set);
		kernels[1] = KernelName(convDown);
		if (r.fast->coarseConv.blob)
		{
			conv = FastBlob(r.fast->coarseConv, r.set);
			std::fill(kernels.begin() + 2, kernels.end(), KernelName(conv));
		}
		ProveDx12(r, xefg_dp4a_perf::kDotPortPartCoarse, std::move(kernels));
	}

	auto& part = gPort.coarse;
	auto& t = part.tensors;
	const ComPtr<ID3D12Resource> firstBefore = t[1].buffer, lastBefore = t[head - 1u].buffer;
	if (!EnsureTensor(t[0], w0, h0, 128))
		return Result::Failed;
	for (uint32_t i = 1; i < head; ++i)
	{
		if (!EnsureTensor(t[i], w1, h1, 224))
			return Result::Failed;
	}
	// All but the last layer from an earlier picture, whose output is still in the two tensors that it reads. Not while kernels are compared or timed: those need
	// the same work every time
	const bool taken = Repacked(part, k32) && !r.trial && !r.timed &&
		TakeCoarseLayers(uint64_t{ w1 } << 40u | uint64_t{ h1 } << 16u | static_cast<uint64_t>(r.cfg.backend) << 8u | static_cast<uint32_t>(r.cfg.model)) &&
		firstBefore == t[1].buffer && lastBefore == t[head - 1u].buffer; // new ones have nothing in them

	if (!Repacked(part, k32) && !RepackCoarse(r, c, k32))
	{
		part.repacked = false; // some of its buffers may be new ones
		return Result::Failed;
	}

	if (!part.logged)
	{
		part.logged = true;
		char buf[192]{};
		if (linAlg)
		{
			std::snprintf(buf, sizeof(buf),
				"\"part\":\"coarse\",\"model\":%d,\"backend\":\"linalg\",\"shape\":\"%s\",\"tuning\":\"%s\",\"in\":\"%ux%u\",\"mid\":\"%ux%u\",\"out\":\"%ux%u\"",
				r.cfg.model, xefg_network_port::LinAlgShapeName(r.cfg.linAlgShape), r.cfg.linAlgRtx50 ? "rtx50" : "rtx30",
				k0[2], k0[3], w0, h0, w1, h1);
		}
		else
		{
			std::snprintf(buf, sizeof(buf),
				"\"part\":\"coarse\",\"model\":%d,\"backend\":\"dot\",\"api\":\"%s\",\"in\":\"%ux%u\",\"mid\":\"%ux%u\",\"out\":\"%ux%u\",\"wave\":%u",
				r.cfg.model, r.cfg.vulkan ? "vulkan" : "d3d12", k0[2], k0[3], w0, h0, w1, h1, gPort.dotTable ? 64u : 32u);
		}
		EmitLog("dp4a_port_active", buf);
	}

	UavBarrier(r);

	if (!taken)
	{
		Use(r, K(PortCoarseIn));
		const uint32_t c0[12] = { w0, h0, t[0].padded, k0[9], k0[10], k0[2], k0[3], k0[6], k0[7], k0[11],
			c[0].shader->clamp, 0 };
		r.orig.setConstants(r.list, 0, 12, c0, 0);
		r.orig.setRootTable(r.list, 1, features);
		r.orig.setRootSrv(r.list, 2, part.weights[0]->GetGPUVirtualAddress());
		r.orig.setRootSrv(r.list, 3, part.params[0]->GetGPUVirtualAddress());
		r.orig.setRootUav(r.list, 4, t[0].buffer->GetGPUVirtualAddress());
		r.orig.dispatch(r.list, (w0 * h0 + 63u) / 64u, 128u / 16u, 1);
		UavBarrier(r);
	}

	for (uint32_t i = 1; i < head && !taken; ++i)
	{
		const ConvKind kind = (i == 1u) ? ConvKind::Stride2In112 : ConvKind::In224;
		const Blob& b = (i == 1u) ? convDown : conv;
		RecordConv(r, K(b), kind, sizeClass, fast, t[i - 1], t[i],
			part.weights[i].Get(), part.params[i].Get(), (*k[i])[9], (*k[i])[10], c[i].shader->clamp);
	}

	if (model16)
	{
		RecordHead16(r, part, head, 14u, flow, true);
		return Result::Done;
	}
	const auto& kh = *k[head];
	Use(r, K(PortCoarseHead));
	const uint32_t ch[12] = { t[head - 1u].width, t[head - 1u].height, kh[2], kh[7], kh[8], t[head - 1u].padded, t[1].padded,
		c[head].shader->clamp, 0, 0, 0, 0 };
	r.orig.setConstants(r.list, 0, 12, ch, 0);
	r.orig.setRootUav(r.list, 1, t[head - 1u].buffer->GetGPUVirtualAddress());
	r.orig.setRootUav(r.list, 2, t[1].buffer->GetGPUVirtualAddress());
	r.orig.setRootSrv(r.list, 3, part.weights[head]->GetGPUVirtualAddress());
	r.orig.setRootSrv(r.list, 4, part.params[head]->GetGPUVirtualAddress());
	r.orig.setRootTable(r.list, 5, flow);
	r.orig.dispatch(r.list, kh[2] / 2u * t[head - 1u].height, 1, 1);
	UavBarrier(r);
	return Result::Done;
}

bool RepackRefine(const Recording& r, const std::vector<Capture>& c, bool k32)
{
	auto& part = gPort.refine;
	const uint32_t head = static_cast<uint32_t>(c.size()) - 1u;
	if (r.cfg.model == xefg_network_port::kPortedXmxModel && !RepackHead16(r, part, head, 4u))
		return false;
	for (uint32_t i = 0; i < head; ++i)
	{
		const auto w = Descriptor(c[i], kSrv, 1), bias = Descriptor(c[i], kSrv, 2), neg = Descriptor(c[i], kSrv, 3);
		if (!w.ptr || !bias.ptr || !neg.ptr)
			return false;

		const uint32_t cout = i == 0u ? 32u : 64u;
		const uint32_t chunks = i == 1u ? 2u : 4u;
		const uint64_t weightBytes = i == 0u ? static_cast<uint64_t>(cout) * 10 * 8 :
			static_cast<uint64_t>(cout) * chunks * (k32 ? 6ULL * 32 : 9ULL * 16);
		// The 16x32x8 input kernel's last A row reads 16 bytes past 16432's weights.
		if (!CreateLayer(part, i, weightBytes + (i == 0u ? 16ULL : 0ULL), static_cast<uint64_t>(cout) * 8))
			return false;

		if (i == 0u)
			Repack(r, K(PortRepack16432), part.weights[i].Get(), static_cast<uint32_t>(weightBytes / 4), cout, 0, 0, w);
		else
			Repack(r, K(k32 ? PortRepackConvK32 : PortRepackConv), part.weights[i].Get(),
				static_cast<uint32_t>(weightBytes / 4), cout, chunks, 16, w);
		Repack(r, K(PortRepackParams), part.params[i].Get(), cout, cout, 0, 0, bias, neg);
	}
	ToRead(r, part, k32);
	return true;
}

Result RecordRefine(Recording& r)
{
	ComPtr<ID3D12Device> device;
	if (FAILED(r.list->GetDevice(IID_PPV_ARGS(&device))) || !Prepare(device.Get(), r.cfg.dotWaveSize))
		return Result::Failed;

	const auto& c = r.captured;
	const std::vector<uint32_t>* k[kMostFlowLayers]{};
	const bool model16 = r.cfg.model == xefg_network_port::kPortedXmxModel;
	const uint32_t head = static_cast<uint32_t>(c.size()) - 1u;
	const auto flow = Descriptor(c[0], kSrv, 0), features = Descriptor(c[0], kSrv, 4);
	const auto headWeights = Descriptor(c[head], kSrv, model16 ? 1u : 2u), headBias = Descriptor(c[head], kSrv, model16 ? 2u : 3u);
	const auto out = Descriptor(c[head], kUav, 0);
	if (!AllConstants(c, k) || !flow.ptr || !features.ptr ||
		!headWeights.ptr || !headBias.ptr || !out.ptr)
		return Result::Failed;

	const auto& k0 = *k[0];
	const uint32_t w0 = k0[4], h0 = k0[5], w1 = (*k[1])[4], h1 = (*k[1])[5];
	for (uint32_t i = 2; i < head; ++i)
	{
		if ((*k[i])[4] != w1 || (*k[i])[5] != h1)
			return Result::Failed;
	}

	const int sizeClass = RefineSizeClass(w1);
	const bool linAlg = !r.cfg.vulkan && IsLinAlg(r.cfg);
	const bool k32 = !r.cfg.vulkan && IsK32(r.cfg);
	if (r.cfg.vulkan && (!r.cfg.vulkanTables || !r.cfg.vulkanTables->valid || !r.cfg.readVulkanVariant))
		return Result::Failed;
	const Blob refineIn = r.cfg.vulkan ? B(PortRefineInDot) : RefineInBlob(r.cfg);
	Blob convDown = r.cfg.vulkan
		? Blob{ nullptr, 0u, r.cfg.vulkanTables->conv[gPort.dotTable][static_cast<size_t>(ConvKind::Stride2In32)][sizeClass].variant.c_str() }
		: linAlg
			? LinAlgConvBlob(r.cfg, ConvKind::Stride2In32, sizeClass)
			: Blob{ DotConv(ConvKind::Stride2In32, sizeClass).blob, DotConv(ConvKind::Stride2In32, sizeClass).size };
	Blob conv = r.cfg.vulkan
		? Blob{ nullptr, 0u, r.cfg.vulkanTables->conv[gPort.dotTable][static_cast<size_t>(ConvKind::In64)][sizeClass].variant.c_str() }
		: linAlg
			? LinAlgConvBlob(r.cfg, ConvKind::In64, sizeClass)
			: Blob{ DotConv(ConvKind::In64, sizeClass).blob, DotConv(ConvKind::In64, sizeClass).size };
	const auto readyState = Ready(device.Get(), {
		model16 ? B(PortHead16) : B(PortRefineHead), B(PortRepack16432),
		k32 ? B(PortRepackConvK32) : B(PortRepackConv),
		B(PortRepackParams), model16 ? B(PortRepackHead16) : B(PortRepackParams), model16 ? B(PortRepackHeadBias) : B(PortRepackParams), refineIn, convDown, conv
	}, xefg_dp4a_perf::kDotPortPartRefine, r.cfg.readVulkanVariant);
	if (readyState == ReadyState::NotReady)
		return Result::NotReady;
	if (readyState == ReadyState::Failed)
		return Result::Failed;
	if (r.cfg.vulkanUsualTables)
		if (const Result proof = ProveConvs(r, device.Get(), xefg_dp4a_perf::kDotPortPartRefine, head, convDown, conv, ConvKind::Stride2In32, ConvKind::In64, sizeClass);
			proof != Result::Done)
			return proof;

	const bool fast = FastReady(device.Get(), r, xefg_dp4a_perf::kDotPortPartRefine);
	r.faster = fast || r.cfg.vulkanUsualTables;
	if (fast)
	{
		std::vector<std::string> kernels(head);
		if (r.fast->refineDown.blob)
		{
			convDown = FastBlob(r.fast->refineDown, r.set);
			kernels[1] = KernelName(convDown);
		}
		if (r.fast->refineConv.blob)
		{
			conv = FastBlob(r.fast->refineConv, r.set);
			std::fill(kernels.begin() + 2, kernels.end(), KernelName(conv));
		}
		ProveDx12(r, xefg_dp4a_perf::kDotPortPartRefine, std::move(kernels));
	}

	auto& part = gPort.refine;
	auto& t = part.tensors;
	if (!EnsureTensor(t[0], w0, h0, 32))
		return Result::Failed;
	for (uint32_t i = 1; i < head; ++i)
	{
		if (!EnsureTensor(t[i], w1, h1, 64))
			return Result::Failed;
	}

	if (!Repacked(part, k32) && !RepackRefine(r, c, k32))
	{
		part.repacked = false; // some of its buffers may be new ones
		return Result::Failed;
	}

	if (!part.logged)
	{
		part.logged = true;
		char buf[192]{};
		if (linAlg)
		{
			std::snprintf(buf, sizeof(buf),
				"\"part\":\"refine\",\"model\":%d,\"backend\":\"linalg\",\"shape\":\"%s\",\"tuning\":\"%s\",\"in\":\"%ux%u\",\"out\":\"%ux%u\"",
				r.cfg.model, xefg_network_port::LinAlgShapeName(r.cfg.linAlgShape), r.cfg.linAlgRtx50 ? "rtx50" : "rtx30",
				w0, h0, w1, h1);
		}
		else
		{
			std::snprintf(buf, sizeof(buf),
				"\"part\":\"refine\",\"model\":%d,\"backend\":\"dot\",\"api\":\"%s\",\"in\":\"%ux%u\",\"out\":\"%ux%u\",\"wave\":%u",
				r.cfg.model, r.cfg.vulkan ? "vulkan" : "d3d12", w0, h0, w1, h1, gPort.dotTable ? 64u : 32u);
		}
		EmitLog("dp4a_port_active", buf);
	}

	UavBarrier(r);

	Use(r, K(refineIn.data));
	uint32_t c0[16]{};
	std::copy_n(k0.begin(), 12, c0);
	c0[12] = t[0].padded;
	c0[13] = (w0 + 15u) / 16u;
	r.orig.setConstants(r.list, 0, 16, c0, 0);
	r.orig.setRootTable(r.list, 1, flow);
	r.orig.setRootTable(r.list, 2, features);
	r.orig.setRootSrv(r.list, 3, part.weights[0]->GetGPUVirtualAddress());
	r.orig.setRootSrv(r.list, 4, part.params[0]->GetGPUVirtualAddress());
	r.orig.setRootUav(r.list, 5, t[0].buffer->GetGPUVirtualAddress());
	if (linAlg)
		r.orig.dispatch(r.list, (c0[13] * h0 + 3u) / 4u, 1, 1);
	else
		r.orig.dispatch(r.list, (w0 * h0 + 63u) / 64u, 32u / 16u, 1);
	UavBarrier(r);

	for (uint32_t i = 1; i < head; ++i)
	{
		const ConvKind kind = (i == 1u) ? ConvKind::Stride2In32 : ConvKind::In64;
		const Blob& b = (i == 1u) ? convDown : conv;
		RecordConv(r, K(b), kind, sizeClass, fast, t[i - 1], t[i],
			part.weights[i].Get(), part.params[i].Get(), (*k[i])[9], (*k[i])[10], c[i].shader->clamp);
	}

	if (model16)
	{
		RecordHead16(r, part, head, 4u, out, false);
		return Result::Done;
	}
	const auto& kh = *k[head];
	Use(r, K(PortRefineHead));
	uint32_t ch[16]{};
	std::copy_n(kh.begin(), (std::min)(kh.size(), size_t(12)), ch);
	const uint32_t gx = c[head].groups[0] * 8u, gy = c[head].groups[1] * 8u;
	ch[12] = t[head - 1u].padded;
	ch[13] = t[1].padded;
	ch[14] = h1;
	ch[15] = gx | (gy << 16);
	r.orig.setConstants(r.list, 0, 16, ch, 0);
	r.orig.setRootUav(r.list, 1, t[head - 1u].buffer->GetGPUVirtualAddress());
	r.orig.setRootUav(r.list, 2, t[1].buffer->GetGPUVirtualAddress());
	r.orig.setRootTable(r.list, 3, headWeights);
	r.orig.setRootTable(r.list, 4, headBias);
	r.orig.setRootTable(r.list, 5, out);
	r.orig.dispatch(r.list, (gx * (std::min)(kh[5] / 2u, gy) * 4u + 63u) / 64u, 1, 1);
	UavBarrier(r);
	return Result::Done;
}

enum class UNetKind : uint8_t { Pool, Conv, Up };

struct UNetLayer
{
	uint32_t cin, cout;
	UNetKind kind;
	int skip;
};

constexpr UNetLayer kUNetDefs[kUNetLayers] = {
	{ 16, 16, UNetKind::Pool, 0 }, { 16, 32, UNetKind::Pool, 0 }, { 32, 64, UNetKind::Pool, 0 },
	{ 64, 128, UNetKind::Pool, 0 }, { 128, 64, UNetKind::Conv, 0 }, { 64, 64, UNetKind::Up, 2 },
	{ 64, 32, UNetKind::Conv, 0 }, { 32, 32, UNetKind::Up, 1 }, { 32, 16, UNetKind::Conv, 0 },
	{ 16, 16, UNetKind::Up, 0 }, { 16, 16, UNetKind::Conv, 0 }, { 16, 16, UNetKind::Up, -1 },
};

bool RepackUNet(const Recording& r, const std::vector<Capture>& c, bool k32)
{
	auto& part = gPort.unet;
	for (uint32_t i = 0; i < kUNetLayers; ++i)
	{
		const auto w = Descriptor(c[i], kSrv, 1), scale = Descriptor(c[i], kSrv, 2), bias = Descriptor(c[i], kSrv, 3);
		if (!w.ptr || !scale.ptr || !bias.ptr)
			return false;

		const auto& d = kUNetDefs[i];
		const uint32_t dwords = d.cout * d.cin * (k32 ? 12u : 9u) / 4u;
		if (!CreateLayer(part, i, static_cast<uint64_t>(dwords) * 4, static_cast<uint64_t>(d.cout) * 8))
			return false;

		Repack(r, K(k32 ? PortRepackUNetK32 : PortRepackUNet), part.weights[i].Get(), dwords, d.cout, d.cin, 0, w);
		Repack(r, K(PortRepackUNetParams), part.params[i].Get(), 2u * d.cout, d.cout, 0, 0, scale, bias);
	}
	ToRead(r, part, k32);
	return true;
}

// The U-Net's layers with fewer products that this recording can run, null: none (yet). Before anything of the U-Net is recorded: it copies
const Products* ReadyProducts(const Recording& r, ID3D12Device* device, const Part& part)
{
	using State = Products::State;
	const auto* const tables = r.cfg.vulkan ? r.cfg.vulkanTables : nullptr;
	if (!tables || tables->products.empty() || !r.cfg.shaderInt16 || !r.orig.copyBuffer)
		return nullptr;
	Products& p = gPort.products[r.cfg.model];
	const auto fail = [&](const char* reason) -> const Products* {
		p.state = State::Failed;
		ProductsFailed(r.cfg.model, reason, "", S_OK);
		return nullptr;
	};

	if (p.state == State::Idle)
	{
		if (!Repacked(part, false)) // by a recording before this one
			return nullptr;
		auto layers = std::make_shared<std::vector<ProductsLayer>>();
		uint64_t bytes = 0u;
		for (const auto& entry : tables->products)
		{
			ProductsLayer& layer = layers->emplace_back();
			layer.entry = entry;
			layer.cin = kUNetDefs[entry.layer].cin;
			layer.cout = kUNetDefs[entry.layer].cout;
			layer.weights.resize(xefg_unet_products::WeightBytes(layer.cin, layer.cout));
			layer.scales.resize(size_t{ layer.cout } * 2u);
			bytes += layer.weights.size() + layer.scales.size() * sizeof(float);
		}
		p.weights = CreateBuffer(bytes, D3D12_HEAP_TYPE_READBACK);
		if (!p.weights)
			return nullptr; // another time
		UavBarrier(r);
		uint64_t at = 0u;
		for (const ProductsLayer& layer : *layers)
			for (const auto& [from, size] : { std::pair{ part.weights[layer.entry.layer].Get(), uint64_t{ layer.weights.size() } },
				std::pair{ part.params[layer.entry.layer].Get(), uint64_t{ layer.scales.size() * sizeof(float) } } })
			{
				r.orig.copyBuffer(r.list, p.weights.Get(), at, from, 0u, size);
				at += size;
			}
		p.layers = std::move(layers);
		p.recordings = 0u;
		p.state = State::Reading;
	}
	else if (p.state == State::Reading)
	{
		if (++p.recordings % r.cfg.trialWait != 0u)
			return nullptr;
		const uint8_t* data = nullptr;
		if (FAILED(p.weights->Map(0, nullptr, reinterpret_cast<void**>(const_cast<uint8_t**>(&data)))) || !data)
			return fail("reading_the_weights");
		bool all = true;
		for (ProductsLayer& layer : *p.layers)
		{
			std::memcpy(layer.weights.data(), data, layer.weights.size());
			data += layer.weights.size();
			std::memcpy(layer.scales.data(), data, layer.scales.size() * sizeof(float));
			data += layer.scales.size() * sizeof(float);
			all = all && std::any_of(layer.weights.begin(), layer.weights.end(), [](int8_t w) { return w != 0; });
		}
		p.weights->Unmap(0, nullptr);
		if (!all) // a list that was never run leaves them 0
			return p.recordings >= r.cfg.trialWait * kMostWaits ? fail("the_weights_never_came") : nullptr;
		gPort.retired.push_back(std::move(p.weights));
		if (!tables->productRows.variant.empty())
			for (size_t i = 0u, n = p.layers->size(); i < n; ++i)
				if ((*p.layers)[i].entry.layer == tables->productRows.layer)
				{
					ProductsLayer rows = (*p.layers)[i];
					rows.entry = tables->productRows;
					rows.rows = true;
					p.layers->push_back(std::move(rows));
				}
		p.state = State::Starved;
	}
	else if (p.state == State::Made)
	{
		uint64_t bytes = 0u;
		for (ProductsLayer& layer : *p.layers)
		{
			layer.paramsAt = bytes;
			bytes += (layer.params.size() * sizeof(uint32_t) + 255u) / 256u * 256u;
		}
		if (!p.params)
			p.params = CreateBuffer(bytes);
		if (!p.upload)
			p.upload = CreateBuffer(bytes, D3D12_HEAP_TYPE_UPLOAD);
		uint8_t* data = nullptr;
		if (!p.params || !p.upload)
			return nullptr; // another time
		if (FAILED(p.upload->Map(0, nullptr, reinterpret_cast<void**>(&data))) || !data)
			return fail("writing_the_parameters");
		for (const ProductsLayer& layer : *p.layers)
			std::memcpy(data + layer.paramsAt, layer.params.data(), layer.params.size() * sizeof(uint32_t));
		p.upload->Unmap(0, nullptr);
		r.orig.copyBuffer(r.list, p.params.Get(), 0u, p.upload.Get(), 0u, bytes);
		UavBarrier(r);
		p.state = State::Ready;
		EmitLog("dp4a_port_fewer_products", "\"state\":\"on\",\"model\":" + std::to_string(r.cfg.model));
	}

	if (p.state == State::Starved && !gPort.memory.Waits(GetTickCount64()))
	{
		Job job{};
		job.generation = gGeneration.load(std::memory_order_acquire);
		job.device = device;
		job.readVulkanVariant = r.cfg.readVulkanVariant;
		job.products = p.layers;
		job.model = r.cfg.model;
		std::scoped_lock guard(gQueue.mutex);
		if (!StartWorker())
			return fail("worker_thread");
		gQueue.jobs.push_back(std::move(job));
		gQueue.wake.notify_one();
		p.state = State::Making;
	}
	return p.state == State::Ready ? &p : nullptr;
}

Result RecordUNet(Recording& r)
{
	ComPtr<ID3D12Device> device;
	if (FAILED(r.list->GetDevice(IID_PPV_ARGS(&device))) || !Prepare(device.Get(), r.cfg.dotWaveSize))
		return Result::Failed;

	const auto& c = r.captured;
	const auto input = Descriptor(c[0], kSrv, 0), output = Descriptor(c[11], kUav, 0);
	const std::vector<uint32_t>* k[kUNetLayers]{};
	for (uint32_t i = 0; i < kUNetLayers; ++i)
	{
		k[i] = Constants(c[i]);
		if (!k[i] || k[i]->size() < 2u)
			return Result::Failed;
	}
	if (!input.ptr || !output.ptr)
		return Result::Failed;

	const uint32_t fullW = (*k[0])[0], fullH = (*k[0])[1];
	const bool linAlg = !r.cfg.vulkan && IsLinAlg(r.cfg);
	const bool k32 = !r.cfg.vulkan && IsK32(r.cfg);
	// Delta-FG's smaller U-Net, for the dot product kernels: XeFG's input is made smaller, every layer runs at that size, and the last one's output
	// becomes XeFG's size again
	int32_t scale = linAlg ? 0 : WantedUNetScale();
	const auto scaledVk = [&](int32_t by) noexcept -> const VulkanDp4aPolicy::ScaledUNetEntry& { // Vulkan's kernels for the layers that have XeFG's textures otherwise
		return r.cfg.vulkanTables->scaled[gPort.dotTable][UNetSizeClass(xefg_network_port::ScaledUNetSize(fullW, by), xefg_network_port::ScaledUNetSize(fullH, by))];
	};
	if (scale != 0 && r.cfg.vulkan)
	{
		if (!r.cfg.vulkanTables || !r.cfg.vulkanTables->hasScaled || gPort.vkFailedVariants.contains(scaledVk(scale).first.variant) ||
			gPort.vkFailedVariants.contains(scaledVk(scale).last.variant) || gPort.failedBlobs.contains(PortUNetDown) || gPort.failedBlobs.contains(PortUNetUpscale))
			scale = 0; // whole then
	}
	else if (scale != 0)
	{
		const auto& own = PortUNetScaleDxilLayers[gPort.dotTable][UNetSizeClass(xefg_network_port::ScaledUNetSize(fullW, scale), xefg_network_port::ScaledUNetSize(fullH, scale))];
		for (const uint8_t* const blob : { own.first.blob, own.last.blob, B(PortUNetDown).data, B(PortUNetUpscale).data })
			if (gPort.failedBlobs.contains(blob))
				scale = 0; // whole then
	}
	const uint32_t W = xefg_network_port::ScaledUNetSize(fullW, scale), H = xefg_network_port::ScaledUNetSize(fullH, scale);
	const bool scaled = W != fullW || H != fullH;
	const uint32_t pictureW = (*k[kUNetLayers - 1u])[0], pictureH = (*k[kUNetLayers - 1u])[1]; // the picture, without what its input is padded by
	const uint32_t scaledPictureW = xefg_network_port::ScaledUNetPicture(pictureW, fullW, W), scaledPictureH = xefg_network_port::ScaledUNetPicture(pictureH, fullH, H);
	const int sizeClass = UNetSizeClass(W, H);
	if (r.cfg.vulkan && (!r.cfg.vulkanTables || !r.cfg.vulkanTables->valid || !r.cfg.readVulkanVariant))
		return Result::Failed;
	const auto& upstreamDots = PortUNetDotDxilLayers[gPort.dotTable][sizeClass];
	const auto& scaledDots = PortUNetScaleDxilLayers[gPort.dotTable][sizeClass];
	bool fast = false; // settled once upstream's kernels are there
	const auto dotOf = [&](uint32_t i) noexcept -> const PortUNetDotVariant& {
		const bool ends = i == 0u || i == kUNetLayers - 1u; // with a smaller U-Net these have buffers where the others have XeFG's textures
		if (fast && r.fast->unet[i].LANES && (!ends || r.fast->scaled == scaled))
			return r.fast->unet[i];
		return !scaled || !ends ? upstreamDots[i] : i == 0u ? scaledDots.first : scaledDots.last;
	};
	const auto* vkDots = r.cfg.vulkan ? &r.cfg.vulkanTables->unet[gPort.dotTable][sizeClass] : nullptr;
	const auto vkDotOf = [&](uint32_t i) noexcept -> const VulkanDp4aPolicy::UNetDotTableEntry& {
		return !scaled || (i != 0u && i != kUNetLayers - 1u) ? (*vkDots)[i] : i == 0u ? scaledVk(scale).first : scaledVk(scale).last;
	};
	const auto& laVariants = UNetLinAlgVariants(r.cfg)[sizeClass];
	const auto blobOf = [&](uint32_t i) noexcept -> Blob {
		if (vkDots)
			return Blob{ nullptr, 0u, vkDotOf(i).variant.c_str(), false, scaled && (i == 0u || i == kUNetLayers - 1u) };
		if (linAlg)
			return Blob{ laVariants[i].blob, laVariants[i].size };
		return Blob{ dotOf(i).blob, dotOf(i).size, nullptr, 0u, scaled && (i == 0u || i == kUNetLayers - 1u) };
	};
	const Products* fewer = nullptr; // settled once the usual kernels are there, too
	const auto productsOf = [&](uint32_t i) noexcept -> const ProductsLayer* {
		const ProductsLayer* found = nullptr;
		if (fewer && !(scaled && (i == 0u || i == kUNetLayers - 1u))) // these read and write XeFG's textures
			for (const ProductsLayer& layer : *fewer->layers) // the one by rows is after the other one
				if (layer.entry.layer == i && (!layer.rows || (W <= VulkanDp4aPolicy::kProductRowsWidth && H <= VulkanDp4aPolicy::kProductRowsHeight)))
					found = &layer;
		return found;
	};
	const auto isFusedLayer = [&](uint32_t i) noexcept -> bool {
		if (productsOf(i))
			return kUNetDefs[i].kind == UNetKind::Up;
		if (vkDots)
			return vkDotOf(i).fused;
		return linAlg ? laVariants[i].fused : dotOf(i).fused;
	};

	auto& part = gPort.unet;
	auto& t = part.tensors;
	uint32_t widths[kUNetLayers]{}, heights[kUNetLayers]{};
	// The sizes that XeFG says have to be those of its input's; with a smaller U-Net the sizes to run at are worked out after that.
	// Model 16's input is padded (512 x 192 for 320 x 180): what goes up again has only the picture's size
	const auto layerSizes = [&](const uint32_t W, const uint32_t H, const uint32_t shownW, const uint32_t shownH, const bool check) noexcept -> bool {
		uint32_t w = W, h = H;
		for (uint32_t i = 0; i < kUNetLayers; ++i)
		{
			const auto& d = kUNetDefs[i];
			if (check && d.kind == UNetKind::Pool && ((*k[i])[0] != w || (*k[i])[1] != h))
				return false;
			if (d.kind == UNetKind::Pool)
			{
				w = (w + 1u) / 2u;
				h = (h + 1u) / 2u;
			}
			else if (d.kind == UNetKind::Up)
			{
				const uint32_t part = 1u << static_cast<uint32_t>(d.skip + 1);
				const uint32_t upW = (shownW + part - 1u) / part, upH = (shownH + part - 1u) / part;
				if (upW > (d.skip < 0 ? W : widths[d.skip]) || upH > (d.skip < 0 ? H : heights[d.skip]) || upW > 2u * w || upH > 2u * h)
					return false;
				w = upW;
				h = upH;
			}
			if (check && d.kind != UNetKind::Pool && ((*k[i])[0] != w || (*k[i])[1] != h))
				return false;
			widths[i] = w;
			heights[i] = h;
		}
		return true;
	};
	if (!layerSizes(fullW, fullH, pictureW, pictureH, true) || (scaled && !layerSizes(W, H, scaledPictureW, scaledPictureH, false)))
		return Result::Failed;

	const Blob upsample = r.cfg.vulkan && r.cfg.shaderInt16 && r.cfg.vulkanTables && !r.cfg.vulkanTables->up.empty()
		? Blob{ nullptr, 0u, r.cfg.vulkanTables->up.c_str() } : B(PortUNetUp);
	std::vector<Blob> wanted = {
		k32 ? B(PortRepackUNetK32) : B(PortRepackUNet),
		B(PortRepackUNetParams), upsample, B(PortUNetUpTex)
	};
	for (uint32_t i = 0; i < kUNetLayers; ++i)
		wanted.push_back(blobOf(i));
	if (scaled)
	{
		wanted.push_back(B(PortUNetDown, true));
		wanted.push_back(B(PortUNetUpscale, true));
	}

	const auto readyState = Ready(device.Get(), wanted, xefg_dp4a_perf::kDotPortPartUNet, r.cfg.readVulkanVariant);
	if (readyState == ReadyState::NotReady)
		return Result::NotReady;
	if (readyState == ReadyState::Failed)
		return Result::Failed;

	fast = FastReady(device.Get(), r, xefg_dp4a_perf::kDotPortPartUNet);
	r.faster = fast || r.cfg.vulkanUsualTables;
	if (fast)
	{
		std::vector<std::string> kernels(kUNetLayers);
		for (uint32_t i = 0u; i < kUNetLayers; ++i)
			if (const PortUNetDotVariant& dot = dotOf(i); &dot == &r.fast->unet[i])
				kernels[i] = KernelName(FastBlob(dot, r.set));
		ProveDx12(r, xefg_dp4a_perf::kDotPortPartUNet, std::move(kernels));
	}
	fewer = ReadyProducts(r, device.Get(), part);
	if (r.cfg.vulkanUsualTables)
	{
		std::vector<std::string> kernels(kUNetLayers);
		std::vector<Blob> usual{ B(PortUNetUp) };
		for (uint32_t i = 0u; i < kUNetLayers; ++i)
		{
			if (const ProductsLayer* const products = productsOf(i))
				kernels[i] = ProductsName(*products, r.cfg.model);
			else if (VulkanDp4aPolicy::IsFastVariant(vkDotOf(i).variant))
				kernels[i] = vkDotOf(i).variant;
			else if (kUNetDefs[i].kind == UNetKind::Up && kUNetDefs[i].skip >= 0 && !isFusedLayer(i) && upsample.IsVulkanVariant())
				kernels[i] = upsample.variant;
			usual.push_back(VulkanBlob(r.cfg.vulkanUsualTables->unet[gPort.dotTable][sizeClass][i].variant.c_str()));
		}
		if (const Result proof = Prove(r, device.Get(), xefg_dp4a_perf::kDotPortPartUNet, std::move(kernels), std::move(usual)); proof != Result::Done)
			return proof;
	}

	// The inner layers from an earlier frame, but not while kernels are compared or timed: those need the same work every time
	xefg_deep_reuse::Layers deep;
	if (!r.trial && !r.timed)
		deep = TakeDeepLayers(W, H);
	Tensor& inner = deep.place != 0u ? gPort.deep[deep.place - 1u] : t[xefg_deep_reuse::kLast];
	const auto tensorOf = [&](uint32_t i) noexcept -> Tensor& { return i == xefg_deep_reuse::kLast ? inner : t[i]; };
	if (const Tensor before = inner; deep.place != 0u)
	{
		const uint32_t last = xefg_deep_reuse::kLast;
		if (!EnsureTensor(inner, widths[last], heights[last], kUNetDefs[last].cout, 4u))
			return Result::Failed;
		deep.taken = deep.taken && before.buffer == inner.buffer; // a new one has nothing in it
	}

	for (uint32_t i = 0; i < kUNetLayers; ++i)
	{
		const auto& d = kUNetDefs[i];
		if (d.kind == UNetKind::Up && !isFusedLayer(i) && !EnsureTensor(part.ups[i], widths[i], heights[i], d.cin, 4u))
			return Result::Failed;
		if (i < kUNetLayers - 1u && !EnsureTensor(tensorOf(i), widths[i], heights[i], d.cout, 4u))
			return Result::Failed;
	}
	for (Tensor& reduced : part.reduced)
	{
		const bool made = &reduced == &part.reduced[2];
		if (scaled && !EnsureTensor(reduced, made ? scaledPictureW : W, made ? scaledPictureH : H, 16u, 4u))
			return Result::Failed;
	}

	if (!Repacked(part, k32) && !RepackUNet(r, c, k32))
	{
		part.repacked = false; // some of its buffers may be new ones
		return Result::Failed;
	}

	if (!part.logged)
	{
		part.logged = true;
		char buf[192]{};
		if (linAlg)
		{
			std::snprintf(buf, sizeof(buf),
				"\"part\":\"unet\",\"backend\":\"linalg\",\"shape\":\"%s\",\"tuning\":\"%s\",\"size\":\"%ux%u\",\"model\":%d",
				xefg_network_port::LinAlgShapeName(r.cfg.linAlgShape), r.cfg.linAlgRtx50 ? "rtx50" : "rtx30", W, H, r.cfg.model);
		}
		else
		{
			std::snprintf(buf, sizeof(buf),
				"\"part\":\"unet\",\"backend\":\"dot\",\"api\":\"%s\",\"size\":\"%ux%u\",\"wave\":%u,\"model\":%d",
				r.cfg.vulkan ? "vulkan" : "d3d12", W, H, gPort.dotTable ? 64u : 32u, r.cfg.model);
		}
		EmitLog("dp4a_port_active", buf);
	}
	ReportUNetSizes(pictureW, pictureH, scaledPictureW, scaledPictureH);

	gUNetModel.store(r.cfg.model, std::memory_order_release);

	UavBarrier(r);

	if (scaled)
	{
		// XeFG's input -> what layer 0 and the last layer's skip read
		const Tensor& in = part.reduced[0];
		Use(r, K(PortUNetDown));
		const uint32_t kd[12] = { fullW, fullH, W, H, in.padded, in.rows };
		r.orig.setConstants(r.list, 0, 12, kd, 0);
		r.orig.setRootUav(r.list, 1, in.buffer->GetGPUVirtualAddress());
		r.orig.setRootUav(r.list, 2, part.reduced[1].buffer->GetGPUVirtualAddress());
		r.orig.setRootUav(r.list, 3, gPort.magic->GetGPUVirtualAddress()); // not used
		r.orig.setRootTable(r.list, 4, input);
		r.orig.dispatch(r.list, (in.padded + 7u) / 8u, (in.rows + 7u) / 8u, 1u);
		UavBarrier(r);
	}

	for (uint32_t i = 0; i < kUNetLayers; ++i)
	{
		const auto& d = kUNetDefs[i];
		const bool isFused = isFusedLayer(i);
		if (deep.taken && i >= xefg_deep_reuse::kFirst && i <= xefg_deep_reuse::kLast)
			continue;
		const Tensor* in = i > 0u ? &tensorOf(i - 1u) : scaled ? &part.reduced[0] : nullptr;
		const Tensor* skip = d.kind != UNetKind::Up ? nullptr : d.skip >= 0 ? &t[d.skip] : scaled ? &part.reduced[1] : nullptr;

		if (d.kind == UNetKind::Up && !isFused)
		{
			const Tensor& up = part.ups[i];
			const uint32_t ku[12] = { up.width, up.height, up.padded, up.rows, in->padded, in->rows,
				skip ? skip->padded : 0u, skip ? skip->rows : 0u, 0u, 0u, 0u, 0u };
			if (fast && skip && r.fast->up.blob)
				RunAco(r, K(r.fast->up.blob), ku, { { 1u, in->buffer.Get() }, { 2u, skip->buffer.Get() }, { 3u, up.buffer.Get() } }, up.width, up.height, d.cin);
			else
			{
				Use(r, skip ? K(upsample) : K(PortUNetUpTex));
				r.orig.setConstants(r.list, 0, 12, ku, 0);
				r.orig.setRootUav(r.list, 1, in->buffer->GetGPUVirtualAddress());
				r.orig.setRootUav(r.list, 2, (skip ? skip : in)->buffer->GetGPUVirtualAddress());
				r.orig.setRootUav(r.list, 3, up.buffer->GetGPUVirtualAddress());
				if (!skip)
					r.orig.setRootTable(r.list, 4, input);
				r.orig.dispatch(r.list, (up.width * up.height + 63u) / 64u, d.cin / 16u, 1);
			}
			UavBarrier(r);
			in = &up;
		}

		const bool pool = d.kind == UNetKind::Pool;
		const bool vertical = pool || isFused;
		const uint32_t outW = widths[i], outH = heights[i];
		const uint32_t convW = pool ? 2u * outW : outW;
		const uint32_t convH = pool ? 2u * outH : outH;
		const auto& v = laVariants[i];
		const uint32_t tilesX = (convW + 15u) / 16u;
		const uint32_t unitsX = linAlg ? (vertical ? tilesX : (tilesX + v.MT - 1u) / v.MT) : 0u;
		const uint32_t unitsY = linAlg ? (pool ? outH : vertical ? (convH + v.MT - 1u) / v.MT : convH) : 0u;
		const Tensor* out = i < kUNetLayers - 1u ? &tensorOf(i) : scaled ? &part.reduced[2] : nullptr;
		const uint32_t kc[12] = { convW, convH, out ? out->padded : 0u, unitsX,
			in ? in->rows : 0u, in ? in->padded : 0u,
			outW, outH, out ? out->rows : 0u, unitsY,
			skip ? skip->padded : 0u, skip ? skip->rows : 0u };
		const auto bind = [&](const Kernel& kernel, D3D12_GPU_VIRTUAL_ADDRESS params, uint64_t second) {
			Use(r, kernel);
			r.orig.setConstants(r.list, 0, 12, kc, 0);
			r.orig.setRootUav(r.list, 1, (in ? in->buffer : gPort.magic)->GetGPUVirtualAddress());
			r.orig.setRootSrv(r.list, 2, part.weights[i]->GetGPUVirtualAddress());
			r.orig.setRootSrv(r.list, 3, params);
			r.orig.setRootSrv(r.list, 4, params + second);
			r.orig.setRootUav(r.list, 5, (out ? out->buffer : gPort.magic)->GetGPUVirtualAddress());
			UINT slot = 6;
			if ((i == 0u && !scaled) || (isFused && !skip))
				r.orig.setRootTable(r.list, slot++, input);
			else if (isFused)
				r.orig.setRootUav(r.list, slot++, skip->buffer->GetGPUVirtualAddress());
			if (!out)
				r.orig.setRootTable(r.list, slot++, output);
		};
		if (const ProductsLayer* const products = productsOf(i))
		{
			// The kernels write next to each other, so nothing has to wait between them
			for (const Kernel& kernel : products->kernels)
			{
				bind(kernel, fewer->params->GetGPUVirtualAddress() + products->paramsAt, uint64_t{ d.cout } * 8u);
				r.orig.dispatch(r.list, (outW + products->entry.wide - 1u) / products->entry.wide, (outH + products->entry.tall - 1u) / products->entry.tall, 1);
			}
			UavBarrier(r);
			continue;
		}
		if (const Kernel& kernel = K(blobOf(i)); kernel.aco) // these have neither of XeFG's textures
		{
			ID3D12Resource* const params = part.params[i].Get();
			const Given in1{ 1u, in->buffer.Get() }, biases{ 4u, params, uint64_t{ d.cout } * 4u };
			RunAco(r, kernel, kc, { in1, { 2u, part.weights[i].Get() }, { 3u, params }, biases, { 5u, out->buffer.Get() }, isFused ? Given{ 6u, skip->buffer.Get() } : in1 }, outW, outH, d.cout);
			UavBarrier(r);
			continue;
		}
		bind(K(blobOf(i)), part.params[i]->GetGPUVirtualAddress(), uint64_t{ d.cout } * 4u);
		if (vkDots)
		{
			const auto groups = xefg_network_port::UNetDotGroups(vkDotOf(i), outW, outH, d.cout);
			r.orig.dispatch(r.list, groups.x, groups.y, 1);
		}
		else if (linAlg)
			r.orig.dispatch(r.list, (unitsX * unitsY + v.WAVES - 1u) / v.WAVES, d.cout / 16u / v.NT, 1);
		else
		{
			const auto groups = xefg_network_port::UNetDotGroups(dotOf(i), outW, outH, d.cout);
			r.orig.dispatch(r.list, groups.x, groups.y, 1);
		}
		UavBarrier(r);
	}

	if (scaled)
	{
		// The last layer's output -> XeFG's output texture, with that layer's root signature when it writes the texture itself
		const Tensor& out = part.reduced[2];
		const auto params = part.params[kUNetLayers - 1u]->GetGPUVirtualAddress();
		Use(r, K(PortUNetUpscale));
		const uint32_t ku[12] = { pictureW, pictureH, scaledPictureW, scaledPictureH, out.padded, out.rows,
			std::bit_cast<uint32_t>(static_cast<float>(W) / static_cast<float>(fullW)), std::bit_cast<uint32_t>(static_cast<float>(H) / static_cast<float>(fullH)) };
		r.orig.setConstants(r.list, 0, 12, ku, 0);
		r.orig.setRootUav(r.list, 1, out.buffer->GetGPUVirtualAddress());
		r.orig.setRootSrv(r.list, 2, part.weights[kUNetLayers - 1u]->GetGPUVirtualAddress());
		r.orig.setRootSrv(r.list, 3, params);
		r.orig.setRootSrv(r.list, 4, params + static_cast<uint64_t>(kUNetDefs[kUNetLayers - 1u].cout) * 4u);
		r.orig.setRootUav(r.list, 5, gPort.magic->GetGPUVirtualAddress());
		r.orig.setRootTable(r.list, 6, output);
		r.orig.dispatch(r.list, (pictureW + 7u) / 8u, (pictureH + 7u) / 8u, 1u);
		UavBarrier(r);
	}
	return Result::Done;
}

void Apply(const Recording& r, ID3D12RootSignature* rootSignature, ID3D12PipelineState* pso,
	const std::map<UINT, Arg>& args) noexcept
{
	if (rootSignature)
		r.orig.setRootSig(r.list, rootSignature);
	for (const auto& [i, a] : args)
	{
		if (a.type == D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE)
			r.orig.setRootTable(r.list, i, { a.value });
		else if (a.type == D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS && !a.constants.empty())
			r.orig.setConstants(r.list, i, static_cast<UINT>(a.constants.size()), a.constants.data(), 0);
		else if (a.type == D3D12_ROOT_PARAMETER_TYPE_CBV)
			r.orig.setRootCbv(r.list, i, a.value);
		else if (a.type == D3D12_ROOT_PARAMETER_TYPE_SRV)
			r.orig.setRootSrv(r.list, i, a.value);
		else if (a.type == D3D12_ROOT_PARAMETER_TYPE_UAV)
			r.orig.setRootUav(r.list, i, a.value);
	}
	if (pso)
		r.orig.bind(r.list, pso);
}

void Replay(const Recording& r) noexcept
{
	for (const auto& c : r.captured)
	{
		Apply(r, c.rootSignature, c.pso, c.args);
		r.orig.dispatch(r.list, c.groups[0], c.groups[1], c.groups[2]);
		UavBarrier(r);
	}
}

bool IsPart(const std::vector<Capture>& c, Layer first, int32_t model) noexcept
{
	const uint32_t layers = FlowLayers(model);
	if (c.size() != layers || c[0].shader->layer != first ||
		static_cast<uint8_t>(c[1].shader->layer) != static_cast<uint8_t>(first) + 1u ||
		static_cast<uint8_t>(c[layers - 1u].shader->layer) != static_cast<uint8_t>(first) + 3u)
		return false;
	for (uint32_t i = 2; i + 1u < layers; ++i)
	{
		if (static_cast<uint8_t>(c[i].shader->layer) != static_cast<uint8_t>(first) + 2u)
			return false;
	}
	return true;
}

bool IsUNet(const std::vector<Capture>& c) noexcept
{
	if (c.size() != kUNetLayers)
		return false;
	for (uint32_t i = 0; i < 11; ++i)
	{
		if (static_cast<uint8_t>(c[i].shader->layer) != static_cast<uint8_t>(Layer::UNet0) + i)
			return false;
	}
	return c[11].shader->layer == Layer::UNet9;
}

void FailPart(Recording& r, uint32_t part) noexcept
{
	const bool wasOff = gPartOff[part].exchange(true, std::memory_order_acq_rel);
	gPartPorted[part].store(false, std::memory_order_release);
	if (!wasOff)
	{
		try
		{
			EmitLog("dp4a_port_part_failed",
				std::string("\"part\":\"") + xefg_dp4a_perf::DotPortPartName(part) +
				"\",\"stage\":\"dispatch_shape_or_alloc\",\"fallback\":\"stock\"");
		}
		catch (...)
		{
		}
	}
	Replay(r);
	r.captured.clear();
	Apply(r, r.rootSignature, r.pso, r.args);
}

} // namespace

void SetLog(LogFn fn) noexcept
{
	gLog.store(fn, std::memory_order_release);
}

xefg_dp4a_perf::DotSupportDecision CheckDotProducts(ID3D12Device* device, uint32_t vendorId) noexcept
{
	xefg_dp4a_perf::DotSupportInput in{};
	in.hasDevice = (device != nullptr);

	if (device)
	{
		const auto info = adapter_arch::ClassifyAdapterInfo(device->GetAdapterLuid());
		const uint32_t effectiveVendor = (info.vendorId != 0u) ? info.vendorId : vendorId;
		in.isRdna2 = (effectiveVendor == xefg_dp4a_perf::kVendorAmd) && (info.arch == VulkanPolicy::AmdArch::Rdna2);
		in.archName = adapter_arch::AmdArchLogName(info.arch);
		in.deviceId = info.deviceId;
		D3D12_FEATURE_DATA_SHADER_MODEL sm{ D3D_SHADER_MODEL_6_6 };
		in.sm66 = SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof(sm))) &&
			sm.HighestShaderModel >= D3D_SHADER_MODEL_6_6;

		D3D12_FEATURE_DATA_D3D12_OPTIONS1 opt1{};
		if (SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, &opt1, sizeof(opt1))))
		{
			in.waveOps = (opt1.WaveOps != FALSE);
			in.waveMin = opt1.WaveLaneCountMin;
			in.waveMax = opt1.WaveLaneCountMax;
		}
	}

	auto readEnvOpt = [](const wchar_t* name, std::string& storage) -> std::optional<std::string_view>
	{
		wchar_t buf[64]{};
		const DWORD len = GetEnvironmentVariableW(name, buf, static_cast<DWORD>(std::size(buf)));
		if (len == 0u || len >= std::size(buf))
			return std::nullopt;
		storage.clear();
		storage.reserve(len);
		for (DWORD i = 0; i < len; ++i)
			storage.push_back(buf[i] < 0x80 ? static_cast<char>(buf[i]) : '?');
		return std::string_view(storage);
	};

	std::string primaryStorage;
	std::string aliasStorage;
	std::string waveStorage;
	in.primaryEnv = readEnvOpt(L"XEFG_DOT_PORT", primaryStorage);
	in.aliasEnv = readEnvOpt(L"DLSSG_TO_XEFG_DOT", aliasStorage);
	in.waveEnv = readEnvOpt(L"DLSSG_TO_XEFG_DOT_WAVE", waveStorage);

	const auto decision = xefg_dp4a_perf::ResolveDotSupport(in);
	EmitLog("dot_port", xefg_dp4a_perf::FormatDotPortSupportLog(decision));
	return decision;
}

static std::atomic<uint64_t> gPsoCoarseCount{0};
static std::atomic<uint64_t> gPsoRefineCount{0};
static std::atomic<uint64_t> gPsoUNetCount{0};

bool IsCreatingKernel() noexcept
{
	return gCreatingKernel;
}

void ResetPipelineStats() noexcept
{
	gPsoCoarseCount.store(0, std::memory_order_relaxed);
	gPsoRefineCount.store(0, std::memory_order_relaxed);
	gPsoUNetCount.store(0, std::memory_order_relaxed);
}

PipelineStats GetPipelineStats() noexcept
{
	return PipelineStats{
		gPsoCoarseCount.load(std::memory_order_relaxed),
		gPsoRefineCount.load(std::memory_order_relaxed),
		gPsoUNetCount.load(std::memory_order_relaxed),
	};
}

void OnPipeline(ID3D12PipelineState* pso, const void* blob, size_t size) noexcept
{
	if (!pso || !blob || size == 0u || gCreatingKernel)
		return;
	try
	{
		const uint64_t hash = Fnv1a64(blob, size);
		const Known* known = nullptr;
		for (const auto& k : kKnownShaders)
		{
			if (k.size == size && k.hash == hash)
			{
				known = &k;
				break;
			}
		}
		if (!known)
			return;

		Shader shader{ known->layer, known->clamp, {}, pso };
		ComPtr<ID3D12VersionedRootSignatureDeserializer> deserializer;
		const D3D12_VERSIONED_ROOT_SIGNATURE_DESC* desc = nullptr;
		if (FAILED(D3D12CreateVersionedRootSignatureDeserializer(blob, size, IID_PPV_ARGS(&deserializer))) ||
			!deserializer ||
			FAILED(deserializer->GetRootSignatureDescAtVersion(D3D_ROOT_SIGNATURE_VERSION_1_1, &desc)) ||
			!desc)
			return;

		for (UINT i = 0; i < desc->Desc_1_1.NumParameters; ++i)
		{
			const auto& rp = desc->Desc_1_1.pParameters[i];
			Param param{ rp.ParameterType };
			if (rp.ParameterType == D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE)
			{
				UINT offset = 0;
				for (UINT k = 0; k < rp.DescriptorTable.NumDescriptorRanges; ++k)
				{
					const auto& range = rp.DescriptorTable.pDescriptorRanges[k];
					if (range.OffsetInDescriptorsFromTableStart != D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND)
						offset = range.OffsetInDescriptorsFromTableStart;
					param.ranges.push_back({ range.RangeType, range.BaseShaderRegister, range.NumDescriptors,
						range.RegisterSpace, offset });
					offset += range.NumDescriptors;
				}
			}
			else if (rp.ParameterType == D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS)
			{
				param.reg = rp.Constants.ShaderRegister;
				param.space = rp.Constants.RegisterSpace;
			}
			else
			{
				param.reg = rp.Descriptor.ShaderRegister;
				param.space = rp.Descriptor.RegisterSpace;
			}
			shader.params.push_back(std::move(param));
		}

		{
			std::scoped_lock guard(gLock);
			gShaders[pso] = std::move(shader);
		}
		switch (known->layer)
		{
		case Layer::CoarseIn:
		case Layer::CoarseDown:
		case Layer::CoarseConv:
		case Layer::CoarseHead:
			gPsoCoarseCount.fetch_add(1u, std::memory_order_relaxed);
			break;
		case Layer::RefineIn:
		case Layer::RefineDown:
		case Layer::RefineConv:
		case Layer::RefineHead:
			gPsoRefineCount.fetch_add(1u, std::memory_order_relaxed);
			break;
		default:
			gPsoUNetCount.fetch_add(1u, std::memory_order_relaxed);
			break;
		}
	}
	catch (...)
	{
	}
}

namespace
{
// Reads the faster kernels the first time they may run. Null when a file is missing or isn't the one of the manifest
const xefg_dp4a_fast::Kernels* ReadFastKernels() noexcept
{
	std::scoped_lock guard(gFast.mutex);
	if (gFast.read)
		return gFast.valid ? &gFast.kernels : nullptr;
	if (gFast.dir.empty())
		return nullptr;
	gFast.read = true;
	try
	{
		std::string manifest;
		bool ok = delta_fg_payload::ReadManifest(gFast.dir, manifest);
		for (uint32_t i = 0u; ok && i < xefg_dp4a_fast::kItemCount; ++i)
		{
			const std::string name = xefg_dp4a_fast::kItems[i].name;
			ok = delta_fg_payload::ReadVerifiedDxil(manifest, gFast.dir, name, name + ".dxil", gFast.files[i]);
			if (!ok)
				continue;
			if (xefg_dp4a_perf::KernelAllowed(name))
				xefg_dp4a_fast::SetBlob(gFast.kernels, i, gFast.files[i].data(), gFast.files[i].size());
			else if (xefg_dp4a_fast::kItems[i].part == xefg_dp4a_perf::kDotPortPartUNet)
				gFast.kernels.unet[xefg_dp4a_fast::kItems[i].unetLayer] = {}; // upstream's runs this layer
		}
		gFast.valid = ok;
		// These by themselves: a package without them is as good as before
		for (uint32_t i = 0u; ok && i < xefg_dp4a_fast::kLoopItemCount; ++i)
		{
			const std::string name = xefg_dp4a_fast::kLoopItems[i];
			ok = xefg_dp4a_perf::KernelAllowed(name) && delta_fg_payload::ReadVerifiedDxil(manifest, gFast.dir, name, name + ".dxil", gFast.loopFiles[i]);
			if (ok)
				xefg_dp4a_fast::SetBlob(gFast.loops, i, gFast.loopFiles[i].data(), gFast.loopFiles[i].size());
		}
		gFast.hasLoops = ok;
	}
	catch (...)
	{
		gFast.valid = false;
	}
	return gFast.valid ? &gFast.kernels : nullptr;
}

// ACO's kernels for the card of this device, read the first time that they may run. Null: there are none for it, or the file isn't the one of this build.
// standIns: for the test on Windows' software renderer
const xefg_dp4a_fast::Kernels* ReadAcoKernels(ID3D12Device* device, bool standIns) noexcept
{
	const auto card = adapter_arch::ClassifyAdapterInfo(device->GetAdapterLuid());
	const xefg_aco::Chip chip = xefg_aco::Rdna2ChipOf(standIns ? 0x1002u : card.vendorId, standIns ? 0x73bfu : card.deviceId);
	std::scoped_lock guard(gFast.mutex);
	if (!chip || gFast.dir.empty())
		return nullptr;
	if (!gFast.acoRead)
	{
		gFast.acoRead = true;
		gFast.acoChip = chip;
		gFast.acoStandIns = standIns;
		try
		{
			std::ifstream file(gFast.dir.parent_path() / L"wmma" / L"unet_chain" / L"aco" / L"aco_rdna2.bin", std::ios::binary);
			std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(file)), {});
			xefg_aco::PackHead head;
			sha256_util::Digest sum;
			if (xefg_aco::Pack::Head(bytes, head) && sha256_util::Compute(xefg_aco::Pack::Summed(bytes).data(), xefg_aco::Pack::Summed(bytes).size(), sum) &&
				std::memcmp(sum.data(), head.sha256, sum.size()) == 0)
				gFast.acoFile = std::move(bytes);
			bool whole = !gFast.acoFile.empty() && gFast.acoPack.Open(gFast.acoFile, xefg_aco::kRdna2Kernels);
			for (size_t i = 0u; whole && i < xefg_aco::kRdna2Kernels; ++i)
			{
				const auto object = gFast.acoPack.Find(i, chip.machine);
				whole = !object.elf.empty() && object.threads == xefg_aco::kAcoRdna2Kernels[i].threads;
			}
			gFast.acoReady.store(whole, std::memory_order_release);
			EmitLog("dp4a_aco", std::string("\"chip\":\"") + chip.name + "\",\"file\":\"" + (whole ? "read" : "missing_or_damaged") + "\"" + (standIns ? ",\"stand_ins\":true" : ""));
		}
		catch (...)
		{
		}
	}
	return gFast.acoReady.load(std::memory_order_acquire) && chip.machine == gFast.acoChip.machine ? &gPort.aco : nullptr;
}

// XEFG_FAST_NETWORKS_TEST, only on Windows' software renderer: it takes the kernels for RDNA 2, as a device that is the CPU does on Vulkan. With 1 to 3 those
// are Delta-FG's alone, with 4 it takes those for RDNA 3. From 5 on it's an RX 6000 as they are, which has waves of 64, too: these are the quickest, Delta-FG's
// are, or with 7 the ones in waves of 64 write something else. With 8 the ones with loops are the quickest, with 9 ACO's are, for which the usual kernels stand in.
// With 10 it's a card that is neither RDNA 2 nor RDNA 3, whose waves are of 32
uint32_t KernelTest(ID3D12Device* device) noexcept
{
	static const uint32_t sAsked = []() noexcept {
		wchar_t buf[8]{};
		const DWORD n = GetEnvironmentVariableW(L"XEFG_FAST_NETWORKS_TEST", buf, 8u);
		return n == 1u && buf[0] >= L'1' && buf[0] <= L'9' ? static_cast<uint32_t>(buf[0] - L'0') : n == 2u && std::wcscmp(buf, L"10") == 0 ? 10u : 0u;
	}();
	return sAsked != 0u && adapter_arch::ClassifyAdapterInfo(device->GetAdapterLuid()).vendorId == 0x1414u ? sAsked : 0u;
}

// The option for ACO's kernels, which XEFG_ACO_UNET goes before. Wine's Direct3D has no driver of AMD's below it, and Linux' own compiles by ACO anyway
bool AcoWanted() noexcept
{
	static const int sEnv = []() noexcept {
		wchar_t buf[8]{};
		return GetEnvironmentVariableW(L"XEFG_ACO_UNET", buf, 8u) == 1u && buf[0] >= L'0' && buf[0] <= L'2' ? buf[0] - L'0' : -1;
	}();
	return sEnv >= 0 ? sEnv != 0 : gFast.acoWanted.load(std::memory_order_acquire);
}

// Windows' software renderer. On Vulkan the caller says it
bool IsSoftware(ID3D12GraphicsCommandList* list, const RunConfig& cfg) noexcept
{
	ComPtr<ID3D12Device> device;
	return !cfg.vulkan && SUCCEEDED(list->GetDevice(IID_PPV_ARGS(&device))) && device && adapter_arch::ClassifyAdapterInfo(device->GetAdapterLuid()).vendorId == 0x1414u;
}

// The faster kernels that this recording may use, in Recording::sets. Same rules as on Vulkan
void FindFastKernels(Recording& r) noexcept
{
	RunConfig& cfg = r.cfg;
	if (cfg.vulkan)
		return;
	static const int sEnv = []() noexcept {
		wchar_t buf[8]{};
		const DWORD n = GetEnvironmentVariableW(L"XEFG_FAST_NETWORKS_D3D12", buf, 8u);
		return n != 1u ? -1 : buf[0] == L'1' ? 1 : buf[0] == L'0' ? 0 : -1;
	}();
	VulkanDp4aPolicy::FastNetworksGateInput in{};
	in.iniEnabled = gFast.enabled.load(std::memory_order_acquire);
	in.envSet = sEnv >= 0;
	in.envValue = sEnv == 1;
	in.waveSize = cfg.backend == xefg_network_port::NetworkPortBackend::DotProduct ? cfg.dotWaveSize : 0u;
	in.pipelineFailed = gFast.failed.load(std::memory_order_acquire);
	const xefg_dp4a_fast::Kernels* sets[kSets]{};
	if (!in.pipelineFailed && (in.envSet ? in.envValue : in.iniEnabled))
	{
		// Asked only now: they take a device and files
		uint32_t test = 0u;
		ComPtr<ID3D12Device> device;
		if (SUCCEEDED(r.list->GetDevice(IID_PPV_ARGS(&device))) && device)
		{
			test = KernelTest(device.Get());
			gFast.test.store(test, std::memory_order_release);
			if (test != 0u)
			{
				cfg.trialWait = 6u;
				cfg.trialFails = test == 2u ? ~0u : test == 7u ? SetBit(kWave64) : 0u;
				cfg.takes[kDeltaFg] = test == 3u ? 2.0 : 0.5;
				cfg.takes[kWave64] = test == 4u ? 0.5 : test == 5u ? 0.25 : 1.0;
				cfg.takes[kLoops] = test == 8u ? 0.25 : 1.0;
				cfg.takes[kAco] = test == 9u ? 0.25 : 1.0;
			}
			const auto arch = test == 0u ? adapter_arch::ClassifyAdapter(device->GetAdapterLuid()) : test == 4u ? VulkanPolicy::AmdArch::Rdna3 : test == 10u ?
				VulkanPolicy::AmdArch::Unknown : VulkanPolicy::AmdArch::Rdna2;
			in.isRdna2 = arch == VulkanPolicy::AmdArch::Rdna2;
			in.isRdna3 = arch == VulkanPolicy::AmdArch::Rdna3;
			// NVIDIA's, Intel's and AMD's older and newer ones. Windows' software renderer has nothing to gain, and each set that it tries costs it minutes
			in.others = !in.isRdna2 && !in.isRdna3 && (test != 0u || adapter_arch::ClassifyAdapterInfo(device->GetAdapterLuid()).vendorId != 0x1414u);
			gFast.others.store(in.others, std::memory_order_release);
			D3D12_FEATURE_DATA_D3D12_OPTIONS1 waves{};
			in.takesWave64 = (test == 0u || (test >= 4u && test != 10u)) && SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, &waves, sizeof(waves))) &&
				waves.WaveLaneCountMin <= 64u && waves.WaveLaneCountMax >= 64u;
		}
		if (in.waveSize == 32u)
		{
			sets[kDeltaFg] = in.isRdna2 || in.others || (in.isRdna3 && test == 0u) ? ReadFastKernels() : nullptr;
			sets[kLoops] = sets[kDeltaFg] && gFast.hasLoops && (test == 0u || test == 8u) ? &gFast.loops : nullptr;
			sets[kWave64] = in.takesWave64 ? &gPort.wide : nullptr;
			sets[kAco] = in.isRdna2 && sets[kDeltaFg] && (test == 9u || (test == 0u && AcoWanted())) ? ReadAcoKernels(device.Get(), test == 9u) : nullptr;
		}
		const uint32_t has = (sets[kDeltaFg] ? SetBit(kDeltaFg) : 0u) | (sets[kWave64] ? SetBit(kWave64) : 0u) | (sets[kLoops] ? SetBit(kLoops) : 0u) | (sets[kAco] ? SetBit(kAco) : 0u);
		in.hasFastPayload = has != 0u;
		if (has != 0u)
			gFast.sets.store(static_cast<uint8_t>(has), std::memory_order_release);
	}
	const auto decision = VulkanDp4aPolicy::ResolveFastNetworksGate(in);
	if (gFast.reason.exchange(decision.reason, std::memory_order_acq_rel) != decision.reason && !decision.enabled &&
		std::strcmp(decision.reason, "off_in_menu") != 0 && std::strcmp(decision.reason, "pipeline_failed") != 0)
	{
		try
		{
			EmitLog("dp4a_fast_networks", std::string("\"api\":\"d3d12\",\"state\":\"off\",\"reason\":\"") + decision.reason + "\"");
		}
		catch (...)
		{
		}
	}
	if (decision.enabled && !gFast.suspended.load(std::memory_order_acquire))
		std::copy(std::begin(sets), std::end(sets), r.sets);
}

// Vulkan's faster kernels but for those that the driver crashed in. With gLock held
void LeaveOutCrashed(Recording& r)
{
	RunConfig& cfg = r.cfg;
	const auto* const usual = cfg.vulkanUsualTables;
	if (!usual || !cfg.vulkanTables)
		return;
	if (gAllowed.of != cfg.vulkanTables)
	{
		auto tables = std::make_shared<VulkanDp4aPolicy::VulkanDotTables>(*cfg.vulkanTables);
		bool fewer = false;
		const auto left = [](const std::string& variant) { return VulkanDp4aPolicy::IsFastVariant(variant) && !xefg_dp4a_perf::KernelAllowed(variant); };
		const auto instead = [&](auto& entry, const auto& other) {
			if (!left(entry.variant))
				return;
			entry = other;
			fewer = true;
		};
		for (size_t wave = 0u; wave < tables->conv.size(); ++wave)
			for (size_t kind = 0u; kind < tables->conv[wave].size(); ++kind)
				for (size_t size = 0u; size < tables->conv[wave][kind].size(); ++size)
					instead(tables->conv[wave][kind][size], usual->conv[wave][kind][size]);
		for (size_t wave = 0u; wave < tables->unet.size(); ++wave)
			for (size_t size = 0u; size < tables->unet[wave].size(); ++size)
				for (size_t layer = 0u; layer < tables->unet[wave][size].size(); ++layer)
					instead(tables->unet[wave][size][layer], usual->unet[wave][size][layer]);
		if (left(tables->up))
		{
			tables->up.clear();
			fewer = true;
		}
		fewer = std::erase_if(tables->products, [&](const VulkanDp4aPolicy::UNetProductsEntry& entry) { return left(entry.variant); }) != 0u || fewer;
		instead(tables->productRows, VulkanDp4aPolicy::UNetProductsEntry{});
		const bool none = left(kTensorSums) || left(kTextureSums);
		gAllowed = { cfg.vulkanTables, fewer ? std::move(tables) : nullptr, none };
	}
	if (gAllowed.none)
	{
		cfg.vulkanTables = usual;
		cfg.vulkanUsualTables = nullptr;
	}
	else if (gAllowed.tables)
	{
		r.allowed = gAllowed.tables; // for as long as this recording takes
		cfg.vulkanTables = r.allowed.get();
	}
}
} // namespace

void ConfigureFastNetworks(bool enabled, const std::filesystem::path& dir) noexcept
{
	gFast.enabled.store(enabled, std::memory_order_release);
	try
	{
		std::scoped_lock guard(gFast.mutex);
		if (!dir.empty() && !gFast.read)
			gFast.dir = dir;
	}
	catch (...)
	{
	}
}

void SetUNetScale(int32_t scale) noexcept
{
	gUNetScale.store(scale == 1 || scale == 2 ? scale : 0, std::memory_order_release);
}

int32_t WantedUNetScale() noexcept
{
	return gUNetScaleSuspended.load(std::memory_order_acquire) ? 0 : IsSideUNet() ? 2 : gUNetScale.load(std::memory_order_acquire);
}

void SetUNetSideHalf(bool on) noexcept
{
	gUNetSideHalf.store(on, std::memory_order_release);
	if (!on)
		gUNetSideSizes.store(0u, std::memory_order_release);
}

void BeginPairFrames(const xefg_deep_reuse::Frame& first) noexcept
{
	static std::atomic<uint64_t> pictures{ 0u };
	tPairFrames = { first, 0u };
	tPairFrames.first.picture = first.place == 1u ? pictures.fetch_add(1u, std::memory_order_relaxed) + 1u : pictures.load(std::memory_order_relaxed);
}

void DescribePair(uint64_t of, float turn, bool cut) noexcept
{
	tPairFrames.first.of = of;
	tPairFrames.first.turn = turn;
	tPairFrames.first.cut = cut;
}

void NextUNet() noexcept
{
	++tPairFrames.unets;
}

bool IsSideUNet() noexcept
{
	const PairFrames& pair = tPairFrames;
	return gUNetSideHalf.load(std::memory_order_acquire) && !gUNetScaleSuspended.load(std::memory_order_acquire) && gUNetScale.load(std::memory_order_acquire) != 2 &&
		pair.unets != 0u && xefg_network_port::IsSideFrame(pair.first.place + pair.unets - 1u, pair.first.count);
}

void SetDeepReuse(int32_t every) noexcept
{
	every = std::clamp(every, 1, xefg_deep_reuse::kMostOf);
	if (gDeepReuse.exchange(every, std::memory_order_acq_rel) == every)
		return;
	gDeepTaken.store(0u, std::memory_order_relaxed);
	gDeepMade.store(0u, std::memory_order_relaxed);
}

xefg_deep_reuse::Layers TakeDeepLayers(uint32_t width, uint32_t height) noexcept
{
	const int32_t every = gUNetScaleSuspended.load(std::memory_order_acquire) ? 1 : gDeepReuse.load(std::memory_order_acquire);
	if (every < 2 || tPairFrames.unets == 0u)
		return {};
	xefg_deep_reuse::Frame f = tPairFrames.first;
	f.place += tPairFrames.unets - 1u;
	if (f.place > xefg_deep_reuse::kPlaces || f.place > f.count)
		return {};
	std::scoped_lock guard(gDeepLock);
	const bool taken = gDeepPlaces.Take(every, f, uint64_t{ width } << 32u | height);
	(taken ? gDeepTaken : gDeepMade).fetch_add(1u, std::memory_order_relaxed);
	return { f.place, taken };
}

DeepReuseCounts GetDeepReuse() noexcept
{
	return { gDeepTaken.load(std::memory_order_relaxed), gDeepMade.load(std::memory_order_relaxed) };
}

void SetCoarseReuse(int32_t every) noexcept
{
	every = std::clamp(every, 1, xefg_deep_reuse::kMostOfCoarse);
	if (gCoarseReuse.exchange(every, std::memory_order_acq_rel) == every)
		return;
	gCoarseTaken.store(0u, std::memory_order_relaxed);
	gCoarseMade.store(0u, std::memory_order_relaxed);
}

DeepReuseCounts GetCoarseReuse() noexcept
{
	return { gCoarseTaken.load(std::memory_order_relaxed), gCoarseMade.load(std::memory_order_relaxed) };
}

void ReportUNetSizes(uint32_t fullWidth, uint32_t fullHeight, uint32_t width, uint32_t height) noexcept
{
	const uint64_t sizes = uint64_t{ fullWidth } << 48u | uint64_t{ fullHeight & 0xFFFFu } << 32u | uint64_t{ width & 0xFFFFu } << 16u | (height & 0xFFFFu);
	const bool side = IsSideUNet();
	const uint64_t before = (side ? gUNetSideSizes : gUNetSizes).exchange(sizes, std::memory_order_acq_rel);
	const auto isPart = [](uint64_t s) noexcept { return uint32_t(s) != uint32_t(s >> 32u); };
	if (before == sizes || (!isPart(sizes) && !isPart(before)))
		return;
	char buf[128]{};
	std::snprintf(buf, sizeof(buf), "\"size\":\"%ux%u\",\"of\":\"%ux%u\"%s", width, height, fullWidth, fullHeight, side ? ",\"frames\":\"side\"" : "");
	EmitLog("dp4a_port_unet_scale", buf);
}

int32_t GetUNetModel() noexcept
{
	return gUNetModel.load(std::memory_order_acquire);
}

void SetUNetScaleMeasureSuspended(bool suspended) noexcept
{
	gUNetScaleSuspended.store(suspended, std::memory_order_release);
}

void SetModel16MeasureSuspended(bool suspended) noexcept
{
	gModel16Suspended.store(suspended, std::memory_order_release);
}

static UNetSizes SizesOf(uint64_t s) noexcept
{
	return { static_cast<uint32_t>(s >> 48u), static_cast<uint32_t>(s >> 32u) & 0xFFFFu, static_cast<uint32_t>(s >> 16u) & 0xFFFFu, static_cast<uint32_t>(s) & 0xFFFFu };
}

UNetSizes GetUNetSizes() noexcept
{
	return SizesOf(gUNetSizes.load(std::memory_order_acquire));
}

UNetSizes GetUNetSideSizes() noexcept
{
	return SizesOf(gUNetSideSizes.load(std::memory_order_acquire));
}

void SetFastNetworksMeasureSuspended(bool suspended) noexcept
{
	gFast.suspended.store(suspended, std::memory_order_release);
}

bool IsTestingFastNetworks() noexcept
{
	return gFast.test.load(std::memory_order_acquire) != 0u;
}

bool AreFastNetworksForOthers() noexcept
{
	return gFast.others.load(std::memory_order_acquire);
}

bool AreFastNetworksWide() noexcept
{
	return gFast.test.load(std::memory_order_acquire) == 4u;
}

void SetAcoKernels(bool on) noexcept
{
	gFast.acoWanted.store(on, std::memory_order_release);
}

std::string GetAcoStatus()
{
	if (!AcoWanted() && gFast.test.load(std::memory_order_acquire) != 9u)
		return "off";
	if (std::strcmp(gFast.reason.load(std::memory_order_acquire), "on") != 0)
		return "off: the faster networks are off";
	if ((gFast.sets.load(std::memory_order_acquire) & SetBit(kAco)) == 0u)
		return "off: aco_rdna2.bin is missing or damaged, or has nothing for this card";
	if ((gFast.failedSets.load(std::memory_order_acquire) & SetBit(kAco)) != 0u)
		return "off: AMD's driver doesn't take them, or they write something else";
	if (gFast.partsReady[kAco].load(std::memory_order_acquire) != xefg_dp4a_fast::kAllParts)
		return "getting ready";
	if (gFast.partsProven[kAco].load(std::memory_order_acquire) != xefg_dp4a_fast::kAllParts)
		return "being compared with the usual shaders";
	const int parts = std::popcount(gFast.acoParts.load(std::memory_order_relaxed));
	return parts == 0 ? "timed, other shaders are as quick or quicker on this card" : "on for " + std::to_string(parts) + " of the 3 networks, same image";
}

FastNetworksStatus GetFastNetworksStatus() noexcept
{
	FastNetworksStatus s{};
	try
	{
		s.reason = gFast.reason.load(std::memory_order_acquire);
		if (s.reason != "on")
			return s;
		// The first set that can run: those after it come while it runs already
		const uint32_t sets = gFast.sets.load(std::memory_order_acquire) & ~uint32_t{ gFast.failedSets.load(std::memory_order_acquire) };
		const uint32_t set = sets != 0u ? static_cast<uint32_t>(std::countr_zero(sets)) : kDeltaFg;
		if (PortedParts() != kParts)
			s.reason = "needs_dp4a_performance";
		else if (gFast.partsReady[set].load(std::memory_order_acquire) != xefg_dp4a_fast::kAllParts)
			s.reason = "compiling";
		else if (gFast.partsProven[set].load(std::memory_order_acquire) != xefg_dp4a_fast::kAllParts)
			s.reason = "comparing_with_the_usual_shaders";
		else
			s.usable = true;
	}
	catch (...)
	{
	}
	return s;
}

void Begin(ID3D12GraphicsCommandList* list, const CmdListOrig& orig, const RunConfig& cfg) noexcept
{
	if (!list || cfg.backend == xefg_network_port::NetworkPortBackend::None ||
		!orig.bind || !orig.setRootSig || !orig.setRootTable || !orig.setConstants ||
		!orig.setRootSrv || !orig.setRootUav || !orig.dispatch || !orig.resourceBarrier)
		return;
	try
	{
		static thread_local Recording sRec;
		sRec = Recording{};
		sRec.list = list;
		sRec.orig = orig;
		sRec.cfg = cfg;
		sRec.suspended = gModel16Suspended.load(std::memory_order_acquire);
		FindFastKernels(sRec);
		// Not where somebody has chosen the port, nor where the workflow looks at its faster kernels
		RunConfig& own = sRec.cfg;
		own.timed = own.timed && gTimed.load(std::memory_order_acquire) && (own.vulkan || gFast.test.load(std::memory_order_acquire) == 0u);
		if (const uint32_t test = TimesTest(); test != 0u && (own.software || IsSoftware(list, own)))
		{
			own.timed = true;
			own.portTakes = test == 2u ? 4.0 : 0.25; // on lavapipe the port's U-Net can really take less than half the time. KernelTrial drops what is over a second
		}
		gRecording = &sRec;

		std::scoped_lock guard(gLock);
		for (auto it = gShaders.begin(); it != gShaders.end();)
		{
			it->second.pso->AddRef();
			it = (it->second.pso->Release() == 1u) ? gShaders.erase(it) : std::next(it);
		}
		if (gPort.retired.size() > 64u)
			gPort.retired.erase(gPort.retired.begin(), gPort.retired.begin() + 32);
		LeaveOutCrashed(sRec);
		Part* const parts[kParts] = { &gPort.coarse, &gPort.refine, &gPort.unet };
		for (uint32_t p = 0u; p < kParts; ++p)
		{
			Part& part = *parts[p];
			if (part.model == cfg.model) // else the same programs, other weights
				continue;
			if (part.model != 0)
				gPartOff[p].store(false, std::memory_order_release);
			part.model = cfg.model;
			part.repacked = part.logged = false;
		}
	}
	catch (...)
	{
		gRecording = nullptr;
	}
}

void End() noexcept
{
	auto* r = gRecording;
	gRecording = nullptr;
	if (!r || r->captured.empty())
		return;
	try
	{
		const uint32_t part = PartOf(r->captured.front().shader->layer);
		FailPart(*r, part);
	}
	catch (...)
	{
	}
}

void OnResetOrClear() noexcept
{
	auto* r = gRecording;
	if (!r)
		return;
	r->pso = nullptr;
	r->shader = nullptr;
	r->rootSignature = nullptr;
	r->args.clear();
}

void OnSetPipelineState(ID3D12PipelineState* pso) noexcept
{
	auto* r = gRecording;
	if (!r)
		return;
	r->pso = pso;
	r->shader = nullptr;
	if (!pso)
		return;
	std::scoped_lock guard(gLock);
	const auto it = gShaders.find(pso);
	if (it != gShaders.end())
		r->shader = &it->second;
}

void OnSetRootSignature(ID3D12RootSignature* rootSignature) noexcept
{
	auto* r = gRecording;
	if (!r)
		return;
	r->rootSignature = rootSignature;
	r->args.clear();
}

void OnSetTable(UINT rootParamIndex, D3D12_GPU_DESCRIPTOR_HANDLE baseDescriptor) noexcept
{
	auto* r = gRecording;
	if (!r)
		return;
	try
	{
		r->args[rootParamIndex] = { D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE, baseDescriptor.ptr, {} };
	}
	catch (...)
	{
	}
}

void OnSetConstant(UINT rootParamIndex, UINT srcData, UINT destOffset) noexcept
{
	auto* r = gRecording;
	if (!r)
		return;
	try
	{
		auto& a = r->args[rootParamIndex];
		a.type = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
		if (a.constants.size() <= destOffset)
			a.constants.resize(static_cast<size_t>(destOffset) + 1u);
		a.constants[destOffset] = srcData;
	}
	catch (...)
	{
	}
}

void OnSetConstants(UINT rootParamIndex, UINT num32BitValues, const void* pSrcData, UINT destOffset) noexcept
{
	auto* r = gRecording;
	if (!r || !pSrcData || num32BitValues == 0u)
		return;
	try
	{
		auto& a = r->args[rootParamIndex];
		a.type = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
		const size_t needed = static_cast<size_t>(destOffset) + num32BitValues;
		if (a.constants.size() < needed)
			a.constants.resize(needed);
		std::memcpy(a.constants.data() + destOffset, pSrcData, static_cast<size_t>(num32BitValues) * sizeof(uint32_t));
	}
	catch (...)
	{
	}
}

void OnSetCbv(UINT rootParamIndex, D3D12_GPU_VIRTUAL_ADDRESS bufferLocation) noexcept
{
	auto* r = gRecording;
	if (!r)
		return;
	try
	{
		r->args[rootParamIndex] = { D3D12_ROOT_PARAMETER_TYPE_CBV, bufferLocation, {} };
	}
	catch (...)
	{
	}
}

void OnSetSrv(UINT rootParamIndex, D3D12_GPU_VIRTUAL_ADDRESS bufferLocation) noexcept
{
	auto* r = gRecording;
	if (!r)
		return;
	try
	{
		r->args[rootParamIndex] = { D3D12_ROOT_PARAMETER_TYPE_SRV, bufferLocation, {} };
	}
	catch (...)
	{
	}
}

void OnSetUav(UINT rootParamIndex, D3D12_GPU_VIRTUAL_ADDRESS bufferLocation) noexcept
{
	auto* r = gRecording;
	if (!r)
		return;
	try
	{
		r->args[rootParamIndex] = { D3D12_ROOT_PARAMETER_TYPE_UAV, bufferLocation, {} };
	}
	catch (...)
	{
	}
}

bool OnDispatch(ID3D12GraphicsCommandList* list, UINT x, UINT y, UINT z) noexcept
{
	auto* r = gRecording;
	if (!r || r->list != list)
		return false;

	try
	{
		if (!r->captured.empty() &&
			(!r->shader || PartOf(r->shader->layer) != PartOf(r->captured.front().shader->layer)))
		{
			FailPart(*r, PartOf(r->captured.front().shader->layer));
		}

		if (!r->shader)
			return false;

		const uint32_t part = PartOf(r->shader->layer);
		if (gPartOff[part].load(std::memory_order_acquire) || (r->cfg.model == xefg_network_port::kPortedXmxModel && r->suspended))
			return false;
		if (GoesUntouched(*r, part, { x, y, z }))
			return false;

		r->captured.push_back({ r->shader, r->rootSignature, r->pso, r->args, { x, y, z } });

		const Layer layer = r->shader->layer;
		const bool unetDone = (layer == Layer::UNet9 && r->captured.size() == kUNetLayers);
		if (layer != Layer::CoarseHead && layer != Layer::RefineHead && !unetDone)
			return true;

		Result res = Result::Failed;
		{
			std::scoped_lock guard(gLock);
			gPort.lacksMemory = false;
			StartTurn(*r, part);
			if (!gPort.bufferFailed)
			{
				if (layer == Layer::CoarseHead)
					res = IsPart(r->captured, Layer::CoarseIn, r->cfg.model) ? RecordPart(*r, part, RecordCoarse) : Result::Failed;
				else if (layer == Layer::RefineHead)
					res = IsPart(r->captured, Layer::RefineIn, r->cfg.model) ? RecordPart(*r, part, RecordRefine) : Result::Failed;
				else
				{
					NextUNet();
					res = IsUNet(r->captured) ? RecordPart(*r, part, RecordUNet) : Result::Failed;
				}
				if (res == Result::Failed && gPort.lacksMemory)
					res = Result::NotReady; // for this frame alone: what was recorded so far only wrote to the port's own buffers
			}
			gPort.settled[part] = res == Result::Done && FasterSettled(*r, part);
			EndTurn(*r, part, gPort.settled[part]);
			if (gPort.settled[part])
				gPort.runs[part] = r->faster ? r->set : kUsual;
				if (const uint8_t bit = static_cast<uint8_t>(1u << part); gPort.runs[part] == kAco)
					gFast.acoParts.fetch_or(bit, std::memory_order_relaxed);
				else
					gFast.acoParts.fetch_and(static_cast<uint8_t>(~bit), std::memory_order_relaxed);
		}

		gPartPorted[part].store(res == Result::Done, std::memory_order_release);
		if (res == Result::NotReady)
		{
			Replay(*r);
			r->captured.clear();
			Apply(*r, r->rootSignature, r->pso, r->args);
			return true;
		}
		if (res == Result::Failed)
		{
			FailPart(*r, part);
			return true;
		}

		r->captured.clear();
		Apply(*r, r->rootSignature, r->pso, r->args);
		return true;
	}
	catch (...)
	{
		if (!r->captured.empty())
			FailPart(*r, PartOf(r->captured.front().shader->layer));
		return true;
	}
}

void AfterDispatch() noexcept
{
	auto* r = gRecording;
	if (!r || !r->untouched.last)
		return;
	const uint32_t part = r->untouched.part;
	r->untouched = {};
	try
	{
		std::scoped_lock guard(gLock);
		if (r->place != xefg_dp4a_perf::KernelTimes::kNone)
			UavBarrier(*r);
		EndTurn(*r, part, true);
	}
	catch (...)
	{
	}
}

void SetTimed(bool timed) noexcept
{
	gTimed.store(timed, std::memory_order_release);
}

uint32_t TimesTest() noexcept
{
	static const uint32_t sAsked = []() noexcept {
		wchar_t buf[8]{};
		return GetEnvironmentVariableW(L"XEFG_NETWORK_TIMES_TEST", buf, 8u) == 1u && (buf[0] == L'1' || buf[0] == L'2') ? static_cast<uint32_t>(buf[0] - L'0') : 0u;
	}();
	return sAsked;
}

bool HasFailedVulkanFastVariant() noexcept
{
	std::scoped_lock lock(gLock);
	for (const auto& v : gPort.vkFailedVariants)
		if (VulkanDp4aPolicy::IsFastVariant(v))
			return true;
	return false;
}

VulkanFastKernels GetVulkanFastKernels() noexcept
{
	std::scoped_lock lock(gLock);
	if (!std::all_of(std::begin(gPort.trials), std::end(gPort.trials), [](const auto& t) { return t[kDeltaFg].proven; }))
		return VulkanFastKernels::Compared;
	return gPort.trials[xefg_dp4a_perf::kDotPortPartUNet][kDeltaFg].fewer ? VulkanFastKernels::InUseWithFewerProducts : VulkanFastKernels::InUse;
}

std::string GetFastNetworksSpeed() noexcept
try
{
	using State = xefg_dp4a_perf::KernelTrial::State;
	constexpr const char* kNames[kParts] = { "coarse motion", "fine motion", "U-Net" };
	std::string faster, usual, all;
	bool running = false;
	std::scoped_lock lock(gLock);
	for (uint32_t p = 0u; p < kParts; ++p)
	{
		const Speed& speed = gPort.speeds[p];
		running = running || speed.waits;
		if (speed.of == 0u)
			continue;
		const uint32_t best = speed.contest.Best();
		running = running || speed.contest.Rival() != kUsual;
		const std::string lanes = speed.usualLanes != 0u ? " (" + std::to_string(LanesOf(best, speed.usualLanes)) + " lanes)" : ""; // DX12
		if (best == kUsual)
		{
			usual += std::string(usual.empty() ? "" : ", ") + kNames[p] + lanes;
			all = lanes;
		}
		else if (speed.contest.Of(best).state == State::Fast)
		{
			char percent[24];
			std::snprintf(percent, sizeof(percent), " %.0f %%", 100.0 * speed.contest.Gain());
			faster += std::string(faster.empty() ? "" : ", ") + kNames[p] + lanes + percent;
		}
	}
	if (running)
		return ", being timed against the usual shaders";
	if (faster.empty())
		return usual.empty() ? "" : ", but not faster on this card: the usual shaders run" + all;
	return ", less time on this card: " + faster + (usual.empty() ? "" : "; the usual shaders run where these aren't faster: " + usual);
}
catch (...)
{
	return {};
}

std::string GetPortSpeed() noexcept
try
{
	using State = xefg_dp4a_perf::KernelTrial::State;
	constexpr const char* kNames[kParts] = { "coarse motion", "fine motion", "U-Net" };
	std::string port, without;
	bool running = false;
	std::scoped_lock lock(gLock);
	for (uint32_t p = 0u; p < kParts; ++p)
	{
		const Speed& speed = gPort.without[p];
		if (speed.of == 0u)
			continue;
		const State state = speed.contest.Of(kPort).state;
		running = running || state == State::Running;
		if (state == State::Ordinary)
			without += std::string(without.empty() ? "" : ", ") + kNames[p];
		else if (state == State::Fast)
		{
			char percent[24];
			std::snprintf(percent, sizeof(percent), " %.0f %%", 100.0 * speed.contest.Gain());
			port += std::string(port.empty() ? "" : ", ") + kNames[p] + percent;
		}
	}
	if (running)
		return ", being timed against the way without them";
	if (port.empty())
		return without.empty() ? "" : ", but not faster on this card: left out for " + without;
	return ", less time on this card: " + port + (without.empty() ? "" : "; left out where they aren't faster: " + without);
}
catch (...)
{
	return {};
}

uint32_t RunningParts() noexcept
{
	uint32_t count = 0u;
	for (uint32_t p = 0u; p < kParts; ++p)
		count += gPartPorted[p].load(std::memory_order_acquire) && !gPartLost[p].load(std::memory_order_acquire) ? 1u : 0u;
	return count;
}

uint32_t PortedParts() noexcept
{
	uint32_t count = 0u;
	for (uint32_t p = 0u; p < kParts; ++p)
		count += gPartPorted[p].load(std::memory_order_acquire) ? 1u : 0u;
	return count;
}

void Release(ID3D12Device* device) noexcept
{
	{
		std::scoped_lock guard(gLock);
		if (device && gPort.device != device)
		{
			for (auto it = gShaders.begin(); it != gShaders.end();)
			{
				ComPtr<ID3D12Device> psoDev;
				if (it->second.pso && SUCCEEDED(it->second.pso->GetDevice(IID_PPV_ARGS(&psoDev))) && psoDev.Get() == device)
					it = gShaders.erase(it);
				else
					++it;
			}
			return;
		}
		ForgetDevice();
		gGeneration.fetch_add(1u, std::memory_order_acq_rel);
		gShaders.clear();
		for (uint32_t p = 0u; p < kParts; ++p)
		{
			gPartOff[p].store(false, std::memory_order_release);
			gPartPorted[p].store(false, std::memory_order_release);
			gPartLost[p].store(false, std::memory_order_release);
		}
	}
	std::unique_lock guard(gQueue.mutex);
	gQueue.jobs.clear();
	gQueue.pending.clear();
	gQueue.pendingVariants.clear();
	gQueue.idle.wait(guard, [] { return !gQueue.busy; });
}

} // namespace xefg_dp4a_port
#endif
