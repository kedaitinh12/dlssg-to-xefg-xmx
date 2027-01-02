#include "NetworkPort.h"
#include "Plugin.h"
#include "D3D12OnVk.h"
#include "D3D12Vtables.h"
#include "Log.h"
#include "NvCuda.h"
#include "Products.h"
#include "Settings.h"
#include "Timing.h"
#include "Util.h"
#include "VtableHooks.h"
#include "shaders/PortCoarse.h"
#include "shaders/PortCoop.h"
#include "shaders/PortCoopRdna3.h"
#include "shaders/PortCudaCopy.h"
#include "shaders/PortCudaLayout.h"
#include "shaders/PortDot.h"
#include "shaders/PortDotRdna2.h"
#include "shaders/PortRefine.h"
#include "shaders/PortRefineDot.h"
#include "shaders/PortTensorHash.h"
#include "shaders/PortUNetProducts.h"
#include "shaders/SharpBlend.h"
#include "shaders/XeFGFlowUp.h"
#include "shaders/XeFGSplatPadded.h"
#include "shaders/XeFGSplatPaddedInverted.h"
#include "shaders/XeFGSplatPaddedQuarters.h"
#include "shaders/XeFGMotionMap.h"
#include "shaders/XeFGStemMap.h"
#include "shaders/XeFGCentre.h"
#include "shaders/XeFGPanels.h"
#include "shaders/XeFGStillUi.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <format>
#include <initializer_list>
#include <list>
#include <map>
#include <mutex>
#include <ranges>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

using Microsoft::WRL::ComPtr;
using Path = WaveMatrix::Path;

namespace
{
	// XeFG 1.3.4's shaders the port replaces, by size and FNV-1a 64 hash of the whole blob. The flow nets' shaders come
	// in two sets, XeFG creates one by the DXGI adapter's vendor (AMD, any other): same dispatches, bindings, constants
	// and weights, and the same outputs, only the shader code differs. The heads and the U-Net's are the same blobs in
	// both. The size comments are those of the AMD set
	enum class Layer : uint8_t
	{
		CoarseIn,    // 6468
		CoarseDown,  // 11764
		CoarseConv,  // 12068
		CoarseHead,  // 6972
		RefineIn,    // 16432
		RefineDown,  // 20336
		RefineConv,  // 20832
		RefineHead,  // 5860
		UNet0,       // 47728, the fusion U-Net's layers in XeFG's order (35852 is layers 9 and 11)
		UNet1,       // 53304
		UNet2,       // 54196
		UNet3,       // 54224
		UNet4,       // 56256
		UNet5,       // 57376
		UNet6,       // 56280
		UNet7,       // 57372
		UNet8,       // 35316
		UNet9,       // 35852
		UNet10,      // 28764
		FlowUp,      // 3892, not ported: replaced by XeFGFlowUp.hlsl, which scales the flows
		Stem,        // 38704. The sharp blend needs what it was bound to (SharpBlend.hlsl)
		StemLow,     // 41888, the same for depth and motion vectors smaller than the output (two, by the depth's direction)
		Blend,       // 6032, replaced by SharpBlend.hlsl while that is on
	};

	struct Known
	{
		size_t size;
		uint64_t hash;
		Layer layer;
		uint32_t clamp; // of the sums before requantizing
	};

	constexpr Known KnownShaders[] = {
		{ 6468, 0x021b07c6f988f1b3, Layer::CoarseIn, 65536 },
		{ 11764, 0xd4442f2667a7866c, Layer::CoarseDown, 131072 },
		{ 12068, 0x1f938761d8d596fb, Layer::CoarseConv, 65536 },
		{ 12068, 0xff2addc12427364c, Layer::CoarseConv, 131072 },
		{ 6972, 0x230a9c2c11eaaf3e, Layer::CoarseHead, 131072 },
		{ 16432, 0x060fddff6d47a1b9, Layer::RefineIn, 131072 },
		{ 20336, 0x84c9f8bc7a65a6e8, Layer::RefineDown, 131072 },
		{ 20832, 0x8fa295ed29c0e8fe, Layer::RefineConv, 65536 },
		{ 20832, 0x4716f16ed792e49f, Layer::RefineConv, 131072 },
		{ 5860, 0x70ecb216a19116ad, Layer::RefineHead, 131072 },
		{ 7004, 0xba22b3367bf2b905, Layer::CoarseIn, 65536 },
		{ 13592, 0x2c92381e99dfe77d, Layer::CoarseDown, 131072 },
		{ 13704, 0x11e9e499a6cc469e, Layer::CoarseConv, 65536 },
		{ 13704, 0xf751af3965a7e809, Layer::CoarseConv, 131072 },
		{ 18264, 0x39a241b9b28c52e6, Layer::RefineIn, 131072 },
		{ 23508, 0xce3d0c05362738f7, Layer::RefineDown, 131072 },
		{ 23912, 0xadd67a1f7bdd508a, Layer::RefineConv, 65536 },
		{ 23912, 0xacdcb7bf292678d8, Layer::RefineConv, 131072 },
		{ 47728, 0xe1baf9b34c7b55d1, Layer::UNet0, 0 },
		{ 53304, 0xc186d009be4ccbd1, Layer::UNet1, 0 },
		{ 54196, 0x10c80c9b41dc5a1f, Layer::UNet2, 0 },
		{ 54224, 0x4aad591e03412844, Layer::UNet3, 0 },
		{ 56256, 0x48ee9d2890e51bd3, Layer::UNet4, 0 },
		{ 57376, 0x7f5d33a6c12587b0, Layer::UNet5, 0 },
		{ 56280, 0xa363875501e17d22, Layer::UNet6, 0 },
		{ 57372, 0x82deeaebb53c1497, Layer::UNet7, 0 },
		{ 35316, 0xcab87d4c156b9173, Layer::UNet8, 0 },
		{ 35852, 0x1f9af5ebb3b64e33, Layer::UNet9, 0 },
		{ 28764, 0xb162cac2c4a02dad, Layer::UNet10, 0 },
		{ 3892, 0x0b7ec63a601e6fc4, Layer::FlowUp, 0 },
		{ 38704, 0x3a472f124f694e8a, Layer::Stem, 0 },
		{ 41888, 0x34de9edabd9d6241, Layer::StemLow, 0 },
		{ 41888, 0x0e500914f10bb805, Layer::StemLow, 0 },
		{ 6032, 0xd18d9634b80ffd65, Layer::Blend, 0 },
		// The same for 10-bit outputs
		{ 38888, 0x237a19e6b6f21bfc, Layer::Stem, 0 },
		{ 42068, 0xeb22e9f2b50412ad, Layer::StemLow, 0 },
		{ 42068, 0x650b97d5a03a5927, Layer::StemLow, 0 },
		{ 6108, 0x1213971ea7ad8726, Layer::Blend, 0 },
	};

	// XeFG's stems that can go by the motion map (RecordStem): the ones for depth and motion vectors smaller than the
	// output
	struct StemShader
	{
		size_t size;
		uint64_t hash;
		bool inverted;   // depth 1 is near
	};

	constexpr StemShader StemShaders[] = {
		{ 41888, 0x34de9edabd9d6241, false },
		{ 41888, 0x0e500914f10bb805, true },
		// for 10-bit outputs
		{ 42068, 0xeb22e9f2b50412ad, false },
		{ 42068, 0x650b97d5a03a5927, true },
	};

	// Where PortUNetUp's QUAD kernels run. They take about a third less time than the others on RDNA4 (RX 9070 XT), but 40% more
	// on RDNA2 (RX 6700M). On RDNA3 (RX 7900 XTX) they were only timed together with a stem that is gone, 11% more for a whole
	// fake frame. Other GPUs keep the old ones until somebody measures them there
	bool IsRdna4(ID3D12Device* device)
	{
		// Navi 48 and 44
		const uint32_t ids = D3D12OnVk::PciIds(device), id = ids & 0xFFFF;
		return ids >> 16 == D3D12OnVk::Amd && ((id >= 0x7550 && id <= 0x755F) || (id >= 0x7590 && id <= 0x759F));
	}

	// By PCI device: Navi 31 to 33, then the APUs: Phoenix and Hawk Point, Strix Point, Strix Halo, Krackan Point
	bool IsRdna3(uint32_t id)
	{
		return (id >= 0x7440 && id <= 0x749F) || id == 0x73F0 || id == 0x15BF || id == 0x15C8 || id == 0x1900 || id == 0x1901 || id == 0x150E ||
			id == 0x1586 || id == 0x1114 || id == 0x1902;
	}

	// By PCI device: NVIDIA's GB202, GB203, GB206 and GB207, then GB205, with their laptop and workstation cards. Not GB20B, which
	// shares the CPU's memory
	bool IsRtx50(uint32_t id) { return (id >= 0x2B80 && id <= 0x2DFF) || (id >= 0x2F00 && id <= 0x2F7F); }

	// DLSSG_TO_XEFG_QUAD_UPS, 0 or 1, decides for any GPU, to compare
	bool QuadUps(bool byDefault)
	{
		return Settings::Switch("QUAD_UPS").value_or(byDefault);
	}

	// Where XeFG's root signature puts a register: root parameter and descriptor offset in its table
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
		bool separate = false; // Blend and Stem: the one for 10-bit outputs
		// Held so that no other pipeline gets its address while it's known (XeFG recreates its pipelines with its
		// context)
		ComPtr<ID3D12PipelineState> pso;
		bool map = false, inverted = false; // Stem: it can go by the motion map (RecordStem), depth 1 is near
		mutable bool blended = false;       // and the sharp blend ran after it the last time
		// FlowUp: its pso is the dll's, which scales the flows. If that couldn't be created it's XeFG's
		bool scales = false;
		// and what XeFG's own is created from once it's asked for (OwnUpsample)
		std::vector<uint8_t> code;
		ComPtr<ID3D12RootSignature> rootSignature;
		ComPtr<ID3D12PipelineState> own;
	};

	// A root argument as XeFG set it
	struct Arg
	{
		D3D12_ROOT_PARAMETER_TYPE type = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
		uint64_t value = 0; // GPU descriptor handle or virtual address
		std::vector<uint32_t> constants;
	};

	// One of XeFG's dispatches that wasn't recorded
	struct Capture
	{
		const Shader* shader = nullptr;
		ID3D12RootSignature* rootSignature = nullptr;
		ID3D12PipelineState* pso = nullptr;
		std::map<UINT, Arg> args;
		UINT groups[3]{};
	};

	using NetworkPort::Parts;
	using NetworkPort::PathName;

	// The layers by part: coarse flow net, refinement flow net, fusion U-Net
	constexpr uint32_t PartOf(Layer layer)
	{
		return layer <= Layer::CoarseHead ? 0 : layer <= Layer::RefineHead ? 1 : 2;
	}
	// The parts the port's kernels run on a path: every part on every path but None
	constexpr bool Ports(Path path, uint32_t)
	{
		return path != Path::None;
	}
	constexpr const char* PartNames[Parts] = { "coarse flow net", "refinement flow net", "fusion U-Net" };
	constexpr const char* LayerNames[] = { "CoarseIn", "CoarseDown", "CoarseConv", "CoarseHead", "RefineIn", "RefineDown",
		"RefineConv", "RefineHead", "UNet0", "UNet1", "UNet2", "UNet3", "UNet4", "UNet5", "UNet6", "UNet7", "UNet8", "UNet9",
		"UNet10", "FlowUp", "Stem", "StemLow", "Blend" };

	// Every compute pipeline XeFG created, by blob size and hash: what a part that didn't match should have found
	struct Seen
	{
		size_t size;
		uint64_t hash;
		bool known;
	};

	std::mutex lock;
	// Never destroyed, as the port below
	auto& shaders = *new std::unordered_map<ID3D12PipelineState*, Shader>;
	auto& seen = *new std::vector<Seen>;
	constexpr size_t MaxSeen = 512;
	std::atomic_bool off = false;

	// XeFG's motion vector splats and the dll's padded ones for the same root signatures, which take their place on a
	// list while padSplat is set (shaders/XeFGSplatPadded.hlsl). splatLock is its own lock: the hook that reads the
	// pairs also runs for pipelines the port sets while it holds lock
	struct SplatShader
	{
		size_t size;
		uint64_t hash;
		std::span<const uint8_t> padded;
		std::span<const uint8_t> quarters = {}; // padded, for depth that says which quarters of a cell its pixels cover
	};

	constexpr SplatShader SplatShaders[] = {
		{ 4000, 0xde5e3e4d72bb12dc, XeFGSplatPadded, XeFGSplatPaddedQuarters },
		{ 4004, 0x93ba36c35641a467, XeFGSplatPaddedInverted, XeFGSplatPaddedQuartersInverted }, // and with inverted depth
	};

	struct Splat
	{
		ComPtr<ID3D12PipelineState> xefg, padded; // no padded one: it couldn't be created
		ComPtr<ID3D12PipelineState> quarters;     // nor this one
	};
	auto& splats = *new std::list<Splat>; // the entries stay where they are, a recording points to its own
	std::mutex splatLock;
	thread_local bool padSplat = false, quarterSplat = false; // and the one for quarters
	std::atomic_bool quartersUsable = false; // see QuartersUsable
	thread_local bool ownUpsample = false;
	thread_local uint32_t ran = 0; // NetworkPort::Ran, from Begin to End

	// What went wrong on a device and stays off there. It outlives the port, which only knows the device it is on: XeFG can
	// move between vkd3d-proton's D3D12 and its Vulkan device, and must not come back to what failed there. The device's
	// end clears it (DeviceEnd, Release), a new device starts with nothing
	struct Failures
	{
		std::atomic_bool matrices = false; // the cooperative matrix self-test
		std::atomic_bool cuda = false;     // anything of the CUDA kernels: one's creation, a launch, their self-test
		std::atomic_bool upsample = false; // the dll's flow upsample couldn't be created
		// XeFG didn't record the flow nets the same way in a later evaluation of a pair: every evaluation runs them
		std::atomic_bool share = false;
		// Bit by part. mismatched: XeFG recorded it in another way than the port knows, its shaders run for good. refused:
		// one of the kernels it takes couldn't be created. Another size or variant can take others, so XeFG's next
		// context asks again
		std::atomic_uint32_t mismatched = 0, refused = 0;

		std::set<const uint8_t*> kernels; // that couldn't be created, by blob. With lock held
		std::map<const uint8_t*, uint32_t> starvedKernels; // how often one had no memory. With lock held
		std::set<std::string> said;       // what goes without one, in the log already. With lock held
		std::set<std::string> lost;       // what those kernels were for, see NotCreated. With lock held
	};

	std::mutex failuresLock; // no other lock is taken while it's held
	// Never destroyed, as the port below
	auto& failures = *new std::map<ID3D12Device*, std::shared_ptr<Failures>>;

	void ForgetFailures(ID3D12Device* device)
	{
		std::scoped_lock guard(failuresLock);
		failures.erase(device);
	}

	std::shared_ptr<Failures> FailuresOf(ID3D12Device* device)
	{
		{
			std::scoped_lock guard(failuresLock);
			auto& known = failures[device];
			if (known)
				return known;
			known = std::make_shared<Failures>();
		}

		std::scoped_lock guard(failuresLock);
		auto& known = failures[device];
		if (!known)
			known = std::make_shared<Failures>();
		return known;
	}

	// Without a new entry
	std::shared_ptr<Failures> KnownFailures(ID3D12Device* device)
	{
		std::scoped_lock guard(failuresLock);
		const auto it = failures.find(device);
		return it == failures.end() ? nullptr : it->second;
	}

	// DLSSG_TO_XEFG_FAIL, for development: what is made to fail, as words. coarse, refine, unet, map, blend, clean, grouped: the
	// first kernel created for it, once in the process. memory: the first large buffer. upsample: the dll's flow upsample, once.
	// matrices: the cooperative matrix self-test's answer, always. Of the other kernel sets, tuned and products: a kernel of
	// KernelSet::Tuned and Fewer, weights: one layer's don't fit in Fewer's, check: the comparison finds another value, compare: it
	// can't be made
	bool FailOnPurpose(std::string_view word)
	{
		static const std::string setting = Settings::Variable("FAIL").value_or("");
		return !setting.empty() && setting.find(word) != std::string::npos;
	}

	// A part whose dispatches the port's kernels took when XeFG last recorded it
	std::atomic_bool partPorted[Parts];

	// Command list methods, hooked process wide; they only do something on the list and thread XeFG records into
	using SetPipelineStateFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, ID3D12PipelineState*);
	using SetRootSignatureFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, ID3D12RootSignature*);
	using SetTableFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, UINT, D3D12_GPU_DESCRIPTOR_HANDLE);
	using SetConstantFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, UINT, UINT, UINT);
	using SetConstantsFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, UINT, UINT, const void*, UINT);
	using SetViewFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, UINT, D3D12_GPU_VIRTUAL_ADDRESS);
	using DispatchFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, UINT, UINT, UINT);

	enum Method { SetPipelineState, SetRootSignature, SetTable, SetConstant, SetConstants, SetCbv, SetSrv, SetUav,
		Dispatch, Methods };
	VtableHooks::Class<Methods> lists;

	// Calls a list's original method, whichever class it is of
	template <class F, Method M> struct Original;
	template <class R, class... Args, Method M>
	struct Original<R(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, Args...), M>
	{
		using F = R(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, Args...);
		R operator()(ID3D12GraphicsCommandList* list, Args... args) const
		{
			return reinterpret_cast<F>(lists.Original(M))(list, args...);
		}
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
	constexpr auto barrier = [](ID3D12GraphicsCommandList* list, UINT count, const D3D12_RESOURCE_BARRIER* barriers)
		{ list->ResourceBarrier(count, barriers); };

	using NetworkPort::KernelSet;
	using NetworkPort::KernelSets;

	// What XeFG set on the list it records into, from Begin to End
	struct Recording
	{
		ID3D12GraphicsCommandList* list = nullptr;
		Path path = Path::None;
		float time = 0.0f;         // the frame's interpolation time when the flows are scaled to it, 0: XeFG's nets get it
		uint32_t retimed = 0;      // flow nets given 0.5 instead of time so far
		ID3D12RootSignature* rootSignature = nullptr;
		ID3D12PipelineState* pso = nullptr;
		const Shader* shader = nullptr;
		std::map<UINT, Arg> args;
		std::vector<Capture> captured;

		// Sharing the flow nets between the generated frames of a pair, see PairFlows
		const void* pair = nullptr;    // the pair's key, null: not shared
		bool reuse = false;            // the flow nets' dispatches are left out, XeFG's buffers hold the pair's flows
		bool between = false;          // inside the flow nets: after the coarse net's first dispatch, before the flow upsample
		bool left = false;             // the flow nets were left out in this evaluation
		bool scaled = false;           // the flow upsample got its scales
		uint32_t span = 0;             // dispatches of the flow nets: counted while they run, expected while left out
		std::vector<Capture> skipped;  // the dispatches left out so far, should XeFG record something else than expected

		std::shared_ptr<Failures> failures; // the list's device's
		uint32_t without = 0;               // bit by part: XeFG's own shaders run it in this evaluation, not captured

		bool sharp = false; // the blend is SharpBlend.hlsl's
		bool blended = false; // XeFG's blend was one the sharp one can replace
		Capture stem;       // XeFG's stem: the sharp blend needs what it was bound to
		bool motionMap = true;
		KernelSet kernels = KernelSet::Present; // that run, choice.kernels is what was asked for
		NetworkPort::StillUi stillUi; // Cleaner UI's
		bool still = false;     // port.stillUi is this pair's, and the blend's kernel that takes it is there
		NetworkPort::Choice choice;
		bool grouped = false;   // the map and the stem ran with choice.newPasses, the blend's kernel for it is there
		bool mapped = false; // it went by the motion map (RecordStem) and stored no warps
		bool canQuarter = false; // the splat is a padded one that has a twin for quarters
		bool quarters = false;   // which ran
		bool sharperEdge = false; // the map and the stem ran with Plugin::Options::sharperEdge, the blend has to as well
		bool splat = false;       // the pipeline set is XeFG's splat

	};

	thread_local Recording current;
	thread_local Recording* recording = nullptr; // it, between Begin and End

	Recording* On(ID3D12GraphicsCommandList* list)
	{
		return recording && recording->list == list ? recording : nullptr;
	}

	// The port's kernels, buffers and repacked weights on one device
	constexpr uint32_t Layers = 9;      // XeFG's dispatches per ported flow net
	constexpr uint32_t UNetLayers = 12; // and of the U-Net

	struct Kernel
	{
		ComPtr<ID3D12RootSignature> rootSignature;
		ComPtr<ID3D12PipelineState> pso;
		NvCuda::Kernel cuda; // instead of the two: a kernel of shaders/PortCuda.cu
	};

	struct Tensor
	{
		ComPtr<ID3D12Resource> buffer;
		uint32_t width = 0, height = 0, channels = 0, padded = 0, rows = 0; // padded: WP, pixels per buffer row; rows
		                                                                // per channel block, halo included
	};

	// A ported part's repacked weights and params per layer and its tensors between the layers (ups: the U-Net's up
	// layers' inputs)
	struct Part
	{
		ComPtr<ID3D12Resource> weights[UNetLayers], params[UNetLayers];
		Tensor tensors[UNetLayers], ups[UNetLayers];
		uint32_t idle[UNetLayers]{}; // evaluations in a row that had no use for one of the ups
		bool repacked = false, logged = false;

		// The CUDA kernels' (Path::Cuda): the convs' weights and params repacked once more for them, and their tensors,
		// which have another layout (shaders/PortCudaLayout.h). pm: the convs' outputs by layer, and after them a
		// flow net's first tensor or the copy of the U-Net's input texture; pmUps: the up layers' inputs
		ComPtr<ID3D12Resource> cudaWeights[UNetLayers], cudaParams[UNetLayers];
		Tensor pm[UNetLayers + 1], pmUps[UNetLayers];
		bool cudaRepacked = false;
		uint32_t cudaWaited = 0; // recordings since the port's own repack, which the CUDA kernels' reads the output of
	};

	// The 3x3 convs (PortConv*.h)
	enum class ConvKind
	{
		In224,        // 12068
		Stride2In112, // 11764
		In64,         // 20832
		Stride2In32,  // 20336
	};

	// A kernel of shaders/PortCuda.cu, created with blocks of warps * 32 threads
	struct CudaSpec
	{
		const char* name;
		uint32_t warps;
	};

	// A kernel to create: a DXIL or SPIR-V blob, or (cuda, size 0) a CUDA kernel, whose data is its CudaSpec's address
	struct Blob
	{
		const uint8_t* data;
		size_t size;
		const CudaSpec* cuda = nullptr;
		std::span<const uint8_t> rootSignature{}; // of a SPIR-V kernel that isn't in a table: ProductKernels'
	};

	template <size_t N> constexpr Blob B(const uint8_t (&blob)[N]) { return { blob, N }; }
	const uint8_t* Key(const CudaSpec& spec) { return reinterpret_cast<const uint8_t*>(&spec); }
	Blob C(const CudaSpec& spec) { return { Key(spec), 0, &spec }; }

	// The convs a CUDA kernel runs, and which one: per family of GPUs and size class, see shaders/PortCudaTuning.inc
	enum class CudaLayer : uint8_t
	{
		CoarseDown, CoarseConv, RefineDown, RefineConv, UNet0, UNet1, UNet2, UNet3, UNet4, UNet5, UNet6, UNet7, UNet8, UNet9,
		UNet10, UNet11,
	};
	enum class CudaFamily : uint8_t { Blackwell, Ampere, Turing };

	struct CudaPick
	{
		CudaFamily family;
		CudaLayer layer;
		int sizeClass;
		CudaSpec spec;
		uint32_t pl; // units a warp makes one after another
		const PortCuda::Variant* variant;
	};

	constexpr CudaPick CudaPicks[] = {
#define PICK(family, layer, size, kernel, warps, pl) \
		{ CudaFamily::family, CudaLayer::layer, size, { #kernel, warps }, pl, PortCuda::Find(#kernel) },
#include "shaders/PortCudaTuning.inc"
#undef PICK
	};
	static_assert(std::all_of(std::begin(CudaPicks), std::end(CudaPicks), [](const CudaPick& p) { return p.variant != nullptr; }),
		"PortCudaTuning.inc names a kernel PortCudaVariants.inc doesn't have");

	// The kernels around the convs
	constexpr CudaSpec CudaUp{ "up", 4 }, CudaToPm{ "to_pm", 4 }, CudaFromPm{ "from_pm", 4 }, CudaRepackW{ "repack_w", 4 },
		CudaRepackP{ "repack_p", 1 }, CudaTestFill{ "selftest_fill", 1 }, CudaTestRun{ "selftest", 1 };

	// The CUDA kernels' self-test: its launches recorded, its answer copied to where the CPU reads it, read
	enum class CudaTest { NotRun, Recorded, Copied, Passed, Failed };

	// Whether the GPU's cooperative matrices have the layout the Vulkan kernels are written for, AMD's of RDNA4
	// (PortMatrixSelfTest.comp): asked once per device, in the game's command buffer, answered some frames later
	enum class MatrixTest { NotRun, Recorded, Passed, Failed };

	// Which of the two layouts the Vulkan kernels are built for the self-test found: an invocation's accumulator
	// elements in consecutive rows (RDNA4) or in every other row (RDNA3), see shaders/PortMatrix.glsl. Rdna3Emulated:
	// the RDNA3 kernels on a GPU with the other layout, which shuffles them the elements (dev builds,
	// DLSSG_TO_XEFG_COOP_RDNA3_EMU=1)
	enum class MatrixLayout { Rdna4, Rdna3, Rdna3Emulated };

	// KernelSet::Fewer's kernels of the U-Net's layers with fewer products (Products.h), made from XeFG's weights
	struct ProductKernels
	{
		struct Layer
		{
			std::vector<std::vector<uint32_t>> code; // for every 16 output channels, empty: the weights don't fit
			uint64_t params = 0;                     // where the layer's start in params
		} layers[std::size(PortUNetProducts)];
		std::vector<uint32_t> params;
	};

	constexpr uint32_t Bit(KernelSet set) { return 1u << uint32_t(set); }

	// The kernel sets beside the present one (NetworkPort::KernelSet)
	struct Sets
	{
		uint32_t asked = 0;      // Bit by set: made and compared, or on their way
		uint32_t kept = 0;       // the ones that not only a trial asked for, which FreeTrials leaves
		bool off = false;        // given up, for as long as the port has its device
		bool ready = false;      // compared, they can run
		uint32_t settled = 0;    // bit by part: its kernels are created or given up
		uint32_t sizes[Parts]{}; // bit by size class: a part's that settled
		std::vector<std::string> notes; // see KernelSetsCheck
		uint32_t layers = 0;            // whose outputs were compared
		uint64_t ran[KernelSets]{};     // evaluations

		// Not to run: [Tuned's kernel, Fewer's][part][layer, or 0 for a flow net's first conv and 1 for the others]
		bool banned[2][Parts][UNetLayers]{};

		// The comparison: hashes of what every set's layers wrote for the same inputs
		uint32_t checking = 0, pending = 0; // the sets it's of, in the evaluation being recorded and in one the GPU may not be through
		uint32_t compared = 0, waited = 0;  // times they were all alike, evaluations since the last one
		uint32_t tries = 0;
		uint32_t unsettled = 0;             // evaluations in a row without all kernels, since
		ULONGLONG since = 0;
		ComPtr<ID3D12Resource> hashes;
		uint32_t* words = nullptr; // theirs, mapped: SetHash
		std::function<bool()> done;

		// Fewer's: XeFG's weights copied to where the CPU reads them, the kernels made from them, their parameters
		struct Products
		{
			ComPtr<ID3D12Resource> weights, upload, params;
			std::function<bool()> copied;
			uint32_t waited = 0;
			bool making = false, off = false, ready = false;
			std::shared_ptr<const ProductKernels> kernels;
		} products;
	};

	struct Port
	{
		uint32_t model = 18; // whose weights the parts hold
		ID3D12Device* device = nullptr;
		UINT increment = 0;
		std::map<const uint8_t*, Kernel> kernels; // the created ones, by blob
		std::set<const uint8_t*> wanted;          // the ones that not only a trial (Choice::trial) asked for
		ComPtr<ID3D12Resource> magic;             // a UAV for what a layer doesn't have
		int rdna4 = -1;                           // IsRdna4, -1: not asked yet
		ComPtr<ID3D12Resource> matrixTestOut;     // the self-test's answer, mapped
		MatrixTest matrixTest = MatrixTest::NotRun;
		MatrixLayout matrixLayout = MatrixLayout::Rdna4;
		uint32_t matrixTestFrames = 0;            // recordings since the test's
		uint32_t dotTable = 0;                    // PortDotConvs' for the device's subgroup size: 0 for 32, 1 for 64
		CudaTest cudaTest = CudaTest::NotRun;
		ComPtr<ID3D12Resource> cudaTestData, cudaTestOut, cudaTestReadback;
		uint32_t cudaTestFrames = 0;              // recordings since the test's last step
		uint32_t cudaSm = 0;                      // what the CUDA kernels the driver picked are built for: 75, 86, 89, 120
		// The last launches' arguments: NVAPI is said to copy them when a launch is recorded, these outlive the command
		// list in case it doesn't
		std::deque<std::array<uint64_t, 9>> cudaArguments;
		Part coarse, refine, unet;
		Sets sets;
		ComPtr<ID3D12Resource> motionMap; // XeFGMotionMap.hlsl's
		ComPtr<ID3D12Resource> lastLayer; // XeFGLastLayer.hlsl's
		ComPtr<ID3D12Resource> stillUi; // XeFGStillUi.hlsl's, of the pair being recorded once stillMade
		uint32_t stillSize[2]{}; // the output it's laid out for
		bool stillMade = false;
		bool centreMade = false; // and has XeFGCentre.hlsl's square
		uint32_t stillTurn = 0; // which of its two states is the last pair's
		std::shared_ptr<Failures> failures; // the device's
		std::function<bool()> done;         // whether the GPU is through the last evaluation that used the port
		bool tracked = false;               // and whether that is more than a guess (DeferredDestroy::Entry)
		uint64_t memoryAt = 0;  // after a failed allocation the tick (GetTickCount64) from which on the next one is tried
		uint32_t starved = 0;   // bit by part: it had no memory then
	};

	// Never destroyed: at process exit the device may be gone before static destructors run
	Port& port = *new Port;

	// What the GPU may still use of the port's: kept by DeferredDestroy until it's done with it. The list is for Release,
	// after which nothing of its device may be left
	struct Retired
	{
		ID3D12Device* device;
		ComPtr<ID3D12Resource> buffer;
		std::unique_ptr<Port> port;
	};
	auto& retired = *new std::vector<std::weak_ptr<Retired>>; // with lock held

	void Retire(std::shared_ptr<Retired> what, std::function<bool()> done, bool tracked)
	{
		std::erase_if(retired, [](const auto& r) { return r.expired(); });
		retired.push_back(what);
		DeferredDestroy::Add(std::move(what), std::move(done), tracked);
	}

	// A buffer that others take the place of, in the evaluation being recorded
	void Retire(ComPtr<ID3D12Resource>& buffer)
	{
		if (buffer)
			Retire(std::make_shared<Retired>(Retired{ port.device, std::move(buffer), nullptr }), DeferredDestroy::currentDone,
				DeferredDestroy::currentTracked);
		buffer.Reset();
	}

	uint64_t Fnv(const void* data, size_t size)
	{
		uint64_t hash = 0xCBF29CE484222325;
		for (size_t i = 0; i < size; i++)
			hash = (hash ^ static_cast<const uint8_t*>(data)[i]) * 0x100000001B3;
		return hash;
	}

	// Full video memory is a matter of moments. What needs a buffer goes without until the next try, not for good
	bool WaitsForMemory() { return GetTickCount64() < port.memoryAt; }

	void NoMemory(const char* what, uint64_t size, HRESULT hr)
	{
		constexpr uint64_t RetryMs = 2000;
		// A small buffer can still fit between two tries of a large one: this and the line below take turns then, for as long
		// as it lasts
		if (!port.memoryAt)
			Log::Counted("warn", std::format("Network port: creating {} of {} KB failed ({:08X}), what needs it runs XeFG's shaders "
				"until it works. It's tried again every {} s", what, (size + 1023) / 1024, uint32_t(hr), RetryMs / 1000));
		port.memoryAt = GetTickCount64() + RetryMs;
	}

	ComPtr<ID3D12Resource> CreateBuffer(uint64_t size, D3D12_HEAP_TYPE type = D3D12_HEAP_TYPE_DEFAULT,
		D3D12_RESOURCE_STATES state = D3D12_RESOURCE_STATE_COMMON,
		D3D12_RESOURCE_FLAGS flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)
	{
		if (WaitsForMemory())
			return nullptr;

		D3D12_HEAP_PROPERTIES heap{ type };
		D3D12_RESOURCE_DESC desc{ D3D12_RESOURCE_DIMENSION_BUFFER, 0, size, 1, 1, 1, DXGI_FORMAT_UNKNOWN, { 1, 0 },
			D3D12_TEXTURE_LAYOUT_ROW_MAJOR, flags };
		ComPtr<ID3D12Resource> buffer;

		static bool failedOnce = false;
		const bool fail = size > 1 << 20 && !failedOnce && FailOnPurpose("memory") && (failedOnce = true);
		// Committed resources start zeroed: the tensors' halos stay zero, the kernels never write them
		if (const HRESULT hr = fail ? E_OUTOFMEMORY : port.device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc,
			state, nullptr, IID_PPV_ARGS(&buffer)); FAILED(hr))
		{
			NoMemory("a buffer", size, hr);
			return nullptr;
		}
		if (std::exchange(port.memoryAt, 0))
			Log::Counted("info", "Network port: there is memory again");
		buffer->SetName(L"XeMFG network port");
		return buffer;
	}

	// The kernels a part needs are created on a worker thread; until they're all there the part runs XeFG's own shaders
	struct Job
	{
		uint64_t generation;
		ComPtr<ID3D12Device> device;
		Blob blob;
		const char* what; // it's for
		uint64_t trial = 0;               // for one, which FreeTrials ends: trials then
		std::shared_ptr<const void> keep; // what the blob is in, where that isn't the dll
		std::function<void()> make;       // to do instead of creating a kernel, the blob is only its name
	};

	std::tuple<uint64_t, uint64_t, const uint8_t*> Name(const Job& job) { return { job.generation, job.trial, job.blob.data }; }

	struct Queue
	{
		std::mutex mutex; // never held together with lock the other way round: lock, then this
		std::condition_variable wake, idle;
		std::deque<Job> jobs;
		std::set<std::tuple<uint64_t, uint64_t, const uint8_t*>> pending; // queued or being created: Name
		std::atomic_uint32_t total = 0, done = 0;              // of the work since the queue was last empty
		bool started = false;
		ID3D12Device* busy = nullptr; // the device of the job the worker holds
	};

	// Never destroyed, the worker waits on it for the life of the process
	Queue& queue = *new Queue;
	// Counts the port's devices: a job of an older one is dropped instead of written into the port
	std::atomic_uint64_t generation = 0;
	// and how often what trials asked for was freed, the same way
	std::atomic_uint64_t trials = 1;

	// NetworkPort::EndTrials was called. The next evaluation frees, not the caller: one that is being recorded may be between two
	// passes that need each other
	std::atomic_bool trialsEnded = false;

	bool Stale(const Job& job) { return job.generation != generation || (job.trial && job.trial != trials); }

	// Set while this thread creates one of the port's own pipelines, which OnPipeline then leaves alone
	thread_local bool creatingKernel = false;

	// What some kernels are for, in the log and in the test's line (NotCreated)
	constexpr const char *TunedName = "RDNA2 kernels", *ProductsName = "fewer products", *HashName = "kernel check",
		*GroupedName = "new passes";

	HRESULT CreateKernel(const Job& job, Kernel& kernel)
	{
		// See FailOnPurpose, by the names Ready gets
		constexpr std::pair<const char*, const char*> Words[] = { { "coarse", "coarse flow net" }, { "refine", "refinement flow net" },
			{ "unet", "fusion U-Net" }, { "tuned", TunedName }, { "products", ProductsName }, { "map", "motion map" },
			{ "compare", HashName }, { "blend", "sharp blend" }, { "clean", "Cleaner UI" }, { "grouped", GroupedName } };
		static bool failedOnce[std::size(Words)]{};
		for (size_t i = 0; i < std::size(Words); i++)
			if (!failedOnce[i] && !strcmp(Words[i].second, job.what) && FailOnPurpose(Words[i].first))
			{
				failedOnce[i] = true;
				return E_FAIL;
			}

		if (job.blob.cuda)
		{
			kernel.cuda = NvCuda::Create(job.device.Get(), job.blob.cuda->name, job.blob.cuda->warps * 32);
			return kernel.cuda ? S_OK : E_FAIL;
		}

		const auto data = job.blob.data;
		const auto size = job.blob.size;
		// DXIL carries its root signature, the SPIR-V kernels' are apart
		Blob rootSignature = job.blob;
		const auto find = [&](std::span<const PortCoopKernel> kernels)
			{
				for (const auto& k : kernels)
					if (k.blob == data)
						rootSignature = { k.rootSignature, k.size };
			};
		find(PortCoopKernels);
		find(PortCoopRdna3Kernels);
		find(PortDotKernels);
		find(PortDotRdna2Kernels);
		find(PortTensorHashKernels);
		if (!job.blob.rootSignature.empty())
			rootSignature = { job.blob.rootSignature.data(), job.blob.rootSignature.size() };

		if (const HRESULT hr = job.device->CreateRootSignature(0, rootSignature.data, rootSignature.size,
			IID_PPV_ARGS(&kernel.rootSignature)); FAILED(hr))
			return hr;

		D3D12_COMPUTE_PIPELINE_STATE_DESC desc{ kernel.rootSignature.Get(), { data, size } };
		creatingKernel = true;
		const HRESULT result = job.device->CreateComputePipelineState(&desc, IID_PPV_ARGS(&kernel.pso));
		creatingKernel = false;
		return result;
	}

	void Work()
	{
		std::chrono::steady_clock::time_point started;
		uint32_t created = 0;

		for (;;)
		{
			Job job;
			{
				std::unique_lock guard(queue.mutex);
				queue.wake.wait(guard, [] { return !queue.jobs.empty(); });
				job = std::move(queue.jobs.front());
				queue.jobs.pop_front();
				queue.busy = job.device.Get();
			}

			const bool stale = Stale(job);
			Kernel kernel;
			HRESULT result = S_OK;
			if (!stale && job.make)
				job.make();
			else if (!stale)
			{
				if (!created)
					started = std::chrono::steady_clock::now();
				result = CreateKernel(job, kernel);
				created++;
			}

			// A driver can say so of a kernel it never creates, which mustn't be tried for the rest of the session
			constexpr uint32_t MemoryTries = 30;
			bool again = false;
			{
				std::scoped_lock guard(lock);
				if (!Stale(job) && !job.make)
				{
					again = result == E_OUTOFMEMORY && !job.blob.cuda && ++port.failures->starvedKernels[job.blob.data] < MemoryTries;
					// It's there already where a trial and the settings asked for it at once
					if (SUCCEEDED(result))
						port.kernels.try_emplace(job.blob.data, std::move(kernel));
					// The CUDA path goes as a whole
					else if (job.blob.cuda)
						port.failures->cuda = true;
					else if (again)
						NoMemory("a kernel", job.blob.size, result);
					// Only what needs this one goes without, see Ready
					else
						port.failures->kernels.insert(job.blob.data), port.failures->lost.insert(job.what);
				}
			}

			if (FAILED(result) && job.blob.cuda)
				Log::Error("Network port: creating the CUDA kernel {} failed, the CUDA kernels stay off on this device", job.blob.cuda->name);
			else if (FAILED(result) && !again)
				Log::Error("Network port: {}: creating a kernel failed ({:08X}, {} bytes, {:016x})", job.what, uint32_t(result),
					job.blob.size, Fnv(job.blob.data, job.blob.size));

			// Nothing of the job's device is held once the worker is idle (Release waits for that)
			job.device.Reset();
			job.keep.reset();
			kernel = {};

			bool drained;
			{
				std::scoped_lock guard(queue.mutex);
				queue.pending.erase(Name(job));
				queue.done++;
				if ((drained = queue.jobs.empty()))
					queue.total = queue.done = 0;
				queue.busy = nullptr;
			}
			queue.idle.notify_all();

			if (drained && created)
			{
				const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
				Log::Info("Network port: {} kernels created in {:.0f} ms", created, ms);
				created = 0;
			}
		}
	}

	// Queues the kernels that aren't queued yet, with lock held. False: no worker
	bool Enqueue(std::vector<Job> jobs)
	{
		std::scoped_lock guard(queue.mutex);
		if (!queue.started)
		{
			try
			{
				std::thread(Work).detach();
			}
			catch (const std::exception&)
			{
				return false;
			}
			queue.started = true;
			// The worker runs dll code, which must stay mapped for as long as it does
			PinThisModule();
		}

		for (auto& job : jobs)
			if (queue.pending.insert(Name(job)).second)
			{
				queue.jobs.push_back(std::move(job));
				queue.total++;
			}
		queue.wake.notify_one();
		return true;
	}

	// Takes the jobs which says back that no worker has begun, with queue.mutex held
	void Unqueue(const std::function<bool(const Job&)>& which)
	{
		std::erase_if(queue.jobs, [&](const Job& job)
			{
				if (!which(job))
					return false;
				queue.pending.erase(Name(job));
				queue.total--;
				return true;
			});
		if (queue.jobs.empty() && !queue.busy)
			queue.total = queue.done = 0;
	}

	// What recording a part or a pass gave. All but Done: nothing recorded that matters, XeFG's dispatches run. For Mismatch
	// it isn't what the port knows, so they do for good
	enum class Result
	{
		Mismatch,
		NotReady, // for this frame only, kernels are still being created
		NoMemory, // for a moment
		Refused,  // one of its kernels couldn't be created on this device
		Done
	};

	// Done: the kernels are all created. The ones that aren't are queued, with lock held. what goes by them, for the log
	Result Ready(ID3D12Device* device, const std::vector<Blob>& blobs, const char* what)
	{
		const bool trial = recording && recording->choice.trial;
		std::vector<Job> missing;
		for (const auto& blob : blobs)
		{
			if (!trial)
				port.wanted.insert(blob.data);
			if (port.kernels.contains(blob.data))
				continue;
			if (port.failures->kernels.contains(blob.data))
			{
				if (port.failures->said.insert(what).second)
					Log::Error("Network port: {}: off on this device, one of its kernels couldn't be created", what);
				return Result::Refused;
			}
			missing.push_back({ generation, device, blob, what, trial ? trials.load() : 0 });
		}

		if (missing.empty())
			return Result::Done;

		if (!WaitsForMemory() && !Enqueue(std::move(missing)))
		{
			static const bool logged = (Log::Error("Network port: its worker thread doesn't start, XeFG's shaders run until it does"), true);
			(void)logged;
		}
		return Result::NotReady;
	}

	const Kernel& K(const uint8_t* blob) { return port.kernels.at(blob); }

	// Size classes of the 3x3 convs by tensor width: 1/64 (coarse net) and 1/16 (refinement net) of about 1080p,
	// 1440p, 4K
	int CoarseSizeClass(uint32_t width) { return width <= 32 ? 0 : width <= 48 ? 1 : 2; }
	int RefineSizeClass(uint32_t width) { return width <= 128 ? 0 : width <= 192 ? 1 : 2; }
	// and of the U-Net by the pixels of its half-resolution input (1080p: 518400, 1440p: 921600, 4K: 2073600)
	int UNetSizeClass(uint32_t width, uint32_t height)
	{
		const uint64_t pixels = uint64_t(width) * height;
		return pixels <= 700000 ? 0 : pixels <= 1500000 ? 1 : 2;
	}

	// The dot product kernels have no MT and NT but OC, PX and LANES (PortConvDot.comp)
	struct ConvConfig
	{
		uint32_t MT, NT, WAVES, KSPLIT;
		uint32_t OC = 0, PX = 0, LANES = 0;
	};

	// The cooperative matrix kernels of the layout the self-test found
	const PortCoopConv& CoopConv(ConvKind kind, int sizeClass)
	{
		switch (port.matrixLayout)
		{
		case MatrixLayout::Rdna3:
			return PortCoopRdna3Convs[int(kind)][sizeClass];
		default:
			return PortCoopConvs[int(kind)][sizeClass];
		}
	}

	Blob CoopRefineIn()
	{
		switch (port.matrixLayout)
		{
		case MatrixLayout::Rdna3:
			return B(PortRefineInCoopRdna3);
		default:
			return B(PortRefineInCoop);
		}
	}

	// The set of kernels being recorded, while one of these is alive
	KernelSet recorded = KernelSet::Present; // with lock held
	struct Kernels
	{
		explicit Kernels(KernelSet set) { recorded = set; }
		~Kernels() { recorded = KernelSet::Present; }
	};

	// blob, the tuned kernel of a layer (Sets::banned's), is to run in the present one's place
	bool Tuned(uint32_t part, uint32_t layer, const uint8_t* blob)
	{
		return recorded != KernelSet::Present && !port.sets.banned[0][part][layer] && port.kernels.contains(blob);
	}

	// blob was recorded, for NetworkPort::Ran
	void RanKernel(const uint8_t* blob)
	{
		if (recorded != KernelSet::Present && std::ranges::any_of(PortDotRdna2Kernels, [blob](const auto& k) { return k.blob == blob; }))
			ran |= NetworkPort::RanTuned;
	}

	const PortDotConv& DotConv(ConvKind kind, int sizeClass)
	{
		if (recorded != KernelSet::Present)
		{
			const bool down = kind == ConvKind::Stride2In112 || kind == ConvKind::Stride2In32;
			const auto& tuned = PortDotRdna2Convs[int(kind)][sizeClass];
			if (Tuned(kind == ConvKind::In224 || kind == ConvKind::Stride2In112 ? 0 : 1, down ? 0 : 1, tuned.blob))
				return tuned;
		}
		return PortDotConvs[port.dotTable][int(kind)][sizeClass];
	}

	// As build.py compiles them
	ConvConfig Config(Path path, ConvKind kind, int sizeClass)
	{
		if (path == Path::CooperativeMatrix)
		{
			const auto& conv = CoopConv(kind, sizeClass);
			return { conv.MT, conv.NT, conv.WAVES, conv.KSPLIT };
		}
		const auto& conv = DotConv(kind, sizeClass);
		return { 0, 0, conv.WAVES, conv.KSPLIT, conv.OC, conv.PX, conv.LANES };
	}

	Blob ConvBlob(Path path, ConvKind kind, int sizeClass)
	{
		if (path == Path::CooperativeMatrix)
			return { CoopConv(kind, sizeClass).blob, CoopConv(kind, sizeClass).size };
		return { DotConv(kind, sizeClass).blob, DotConv(kind, sizeClass).size };
	}

	// The cooperative matrices' kernels of the U-Net per size class and layer
	const PortUNetVariant (*UNetVariants())[12]
	{
		return port.matrixLayout == MatrixLayout::Rdna3 ? PortUNetCoopRdna3Layers : PortUNetCoopLayers;
	}

	// PortUNetConvDot.comp's groups along x for outW x outH output pixels (its header comment)
	uint32_t UNetDotGroups(const PortUNetDotVariant& v, uint32_t outW, uint32_t outH)
	{
		const auto up = [](uint32_t a, uint32_t b) { return (a + b - 1) / b; };
		const uint32_t threads = v.LANES * v.WAVES / (v.OSPLIT * v.BSPLIT);
		if (v.TW)
		{
			const uint32_t tileW = v.patch ? v.TW * v.PX : v.TW, tileH = v.patch ? threads / v.TW : threads * v.PX / v.TW;
			return up(outW, tileW) * up(outH, tileH);
		}
		return v.patch ? up(up(outW, v.PX) * outH, threads) : up(outW * outH, threads * v.PX);
	}

	void LogSets()
	{
		if (const auto& ran = port.sets.ran; ran[1] || ran[2])
			Log::Info("Network port: kernel sets: {} generated frames on the present kernels, {} on the ones tuned for RDNA2, {} with fewer "
				"products too", ran[0], ran[1], ran[2]);
	}

	// Lists that use what the port has on its device may still run
	void LeaveDevice()
	{
		if (port.device)
		{
			LogSets();
			// By the old device's evaluations, the one being recorded can be another's
			auto done = std::move(port.done);
			const bool tracked = port.tracked;
			ID3D12Device* const old = port.device;
			Retire(std::make_shared<Retired>(Retired{ old, nullptr, std::make_unique<Port>(std::move(port)) }), std::move(done), tracked);
		}
		port = Port{};
		generation++;
	}

	uint32_t model = 18; // whose weights the parts get, see Begin

	// Moves the port to a device, or to another model there: the weights it has repacked are of one. Its kernels come from the worker as
	// they're needed (Ready)
	void Prepare(ID3D12Device* device)
	{
		if (port.device == device && port.model == model)
		{
			port.done = DeferredDestroy::currentDone;
			port.tracked = DeferredDestroy::currentTracked;
			return;
		}

		LeaveDevice();
		port.device = device;
		port.model = model;
		port.failures = FailuresOf(device);
		port.done = DeferredDestroy::currentDone;
		port.tracked = DeferredDestroy::currentTracked;
		port.increment = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
		port.dotTable = D3D12OnVk::DotSubgroupSize(device) == 64;
	}

	// For the registers of the U-Net's kernels that a layer has nothing for
	bool EnsureMagic() { return port.magic || (port.magic = CreateBuffer(4096)); }

	// XeFG's descriptor for register reg of type type in the captured dispatch
	D3D12_GPU_DESCRIPTOR_HANDLE Descriptor(const Capture& c, D3D12_DESCRIPTOR_RANGE_TYPE type, UINT reg)
	{
		for (UINT i = 0; i < c.shader->params.size(); i++)
		{
			const auto& p = c.shader->params[i];
			auto arg = c.args.find(i);
			if (p.type != D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE || arg == c.args.end())
				continue;
			for (const auto& r : p.ranges)
				if (r.type == type && r.space == 0 && reg >= r.base && reg - r.base < r.count)
					return { arg->second.value + uint64_t(r.offset + reg - r.base) * port.increment };
		}
		return { 0 };
	}

	constexpr auto Srv = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
	constexpr auto Uav = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;

	// XeFG's root constants (b0, or another register) of the captured dispatch
	const std::vector<uint32_t>* Constants(const Capture& c, UINT reg = 0)
	{
		for (UINT i = 0; i < c.shader->params.size(); i++)
		{
			const auto& p = c.shader->params[i];
			auto arg = c.args.find(i);
			if (p.type == D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS && p.reg == reg && p.space == 0 && arg != c.args.end())
				return &arg->second.constants;
		}
		return nullptr;
	}

	// XeFG's root constants of every captured dispatch, at least count words each
	bool AllConstants(const std::vector<Capture>& c, const std::vector<uint32_t>* (&k)[Layers], const uint32_t (&count)[Layers])
	{
		for (uint32_t i = 0; i < Layers; i++)
			if (k[i] = Constants(c[i]); !k[i] || k[i]->size() < count[i])
				return false;
		return true;
	}

	void UavBarrier(ID3D12GraphicsCommandList* list)
	{
		D3D12_RESOURCE_BARRIER b{ D3D12_RESOURCE_BARRIER_TYPE_UAV };
		barrier(list, 1, &b);
	}

	void Use(ID3D12GraphicsCommandList* list, const Kernel& kernel)
	{
		setRootSignature(list, kernel.rootSignature.Get());
		setPipelineState(list, kernel.pso.Get());
	}

	// The cooperative matrices of list's device have the kernels' layout. Until the self-test has answered they don't:
	// it's recorded into list once its kernel is there, and read on a later recording, when the GPU has run it
	bool MatricesTested(ID3D12GraphicsCommandList* list)
	{
		std::scoped_lock guard(lock);
		ComPtr<ID3D12Device> device;
		if (FAILED(list->GetDevice(IID_PPV_ARGS(&device))))
			return false;
		Prepare(device.Get());
		if (port.failures->matrices)
			return false;

		constexpr uint32_t Words = 33, Sentinel = 0xD0E5 | 32 << 16, WaitFrames = 240;
		if (port.matrixTest == MatrixTest::NotRun)
		{
			const Result ready = Ready(device.Get(), { B(PortMatrixSelfTest) }, "cooperative matrix path");
			port.failures->matrices = ready == Result::Refused;
			// Only D3D12OnVk takes a shader's writes into mapped memory, and only it has cooperative matrices
			if (ready != Result::Done || !(port.matrixTestOut = CreateBuffer(4096, D3D12_HEAP_TYPE_READBACK)))
				return false;

			Use(list, K(PortMatrixSelfTest));
			setUav(list, 0, port.matrixTestOut->GetGPUVirtualAddress());
			dispatch(list, 1, 1, 1);
			UavBarrier(list);
			port.matrixTest = MatrixTest::Recorded;
		}
		else if (port.matrixTest == MatrixTest::Recorded)
		{
			const uint32_t* words = nullptr;
			if (FAILED(port.matrixTestOut->Map(0, nullptr, reinterpret_cast<void**>(const_cast<uint32_t**>(&words)))))
				words = nullptr;

			if (words && words[Words - 1] == Sentinel)
			{
				const auto all = [words](uint32_t code)
					{ return std::all_of(words, words + Words - 1, [code](uint32_t w) { return w >> 16 == code; }); };
				const bool rdna4 = all(0x600D), rdna3 = all(0x600E), ok = (rdna4 || rdna3) && !FailOnPurpose("matrices");
				port.matrixTest = ok ? MatrixTest::Passed : MatrixTest::Failed;
				port.matrixLayout = rdna3 ? MatrixLayout::Rdna3 : MatrixLayout::Rdna4;
				if (ok)
					Log::Info("Network port: cooperative matrices have the kernels' {} layout",
						port.matrixLayout == MatrixLayout::Rdna4 ? "RDNA4" :
						port.matrixLayout == MatrixLayout::Rdna3 ? "RDNA3" : "RDNA3 (emulated by shuffles)");
				else
					Log::Warn("Network port: cooperative matrices have another layout ({:08X} {:08X} .. {:08X}), they stay off on "
						"this device", words[0], words[1], words[31]);
			}
			else if (!words || ++port.matrixTestFrames > WaitFrames)
			{
				port.matrixTest = MatrixTest::Failed;
				Log::Warn("Network port: the cooperative matrix self-test never answered, they stay off on this device");
			}
			if (port.matrixTest == MatrixTest::Failed)
				port.failures->matrices = true;
		}

		return port.matrixTest == MatrixTest::Passed;
	}

	// halo: rows of zeros around the image (the U-Net's pooling convs read 2 past it)
	bool EnsureTensor(Tensor& t, uint32_t width, uint32_t height, uint32_t channels, uint32_t halo = 2)
	{
		if (t.buffer && t.width == width && t.height == height && t.channels == channels && t.rows == height + halo)
			return true;
		Retire(t.buffer);
		t = { nullptr, width, height, channels, (width + 15) / 16 * 16 + 18, height + halo };
		// The tail takes the reads of pixels past the image and the convs' stores of lanes outside it
		t.buffer = CreateBuffer(uint64_t(channels / 16) * t.rows * t.padded * 16 + 65536);
		return t.buffer != nullptr;
	}

	// One repacking dispatch (PortCoarse.hlsl KIND 10..17): count threads, XeFG's buffers t0 / t1 -> out
	void Repack(ID3D12GraphicsCommandList* list, const Kernel& kernel, ID3D12Resource* out, uint32_t count,
		uint32_t cout, uint32_t chunks, uint32_t group, D3D12_GPU_DESCRIPTOR_HANDLE t0, D3D12_GPU_DESCRIPTOR_HANDLE t1 = {})
	{
		Use(list, kernel);
		const uint32_t constants[4] = { count, cout, chunks, group };
		setConstants(list, 0, 4, constants, 0);
		setTable(list, 1, t0);
		setTable(list, 2, t1.ptr ? t1 : t0);
		setUav(list, 3, out->GetGPUVirtualAddress());
		dispatch(list, (count + 63) / 64, 1, 1);
	}

	// A layer's buffers; the ones it had may still be in flight
	bool CreateLayer(Part& part, uint32_t i, uint64_t weightBytes, uint64_t paramBytes)
	{
		Retire(part.weights[i]);
		Retire(part.params[i]);
		part.weights[i] = CreateBuffer(weightBytes);
		part.params[i] = CreateBuffer(paramBytes);
		return part.weights[i] && part.params[i];
	}

	// The repacked buffers are read-only from here on: after each ExecuteCommandLists they decay to common and get
	// promoted on reads
	void ToRead(ID3D12GraphicsCommandList* list, Part& part)
	{
		// The CUDA kernels' weights are made from these
		part.cudaRepacked = false;
		part.cudaWaited = 0;
		std::vector<D3D12_RESOURCE_BARRIER> barriers;
		for (uint32_t i = 0; i < UNetLayers; i++)
			for (ID3D12Resource* r : { part.weights[i].Get(), part.params[i].Get() })
				if (r)
				{
					D3D12_RESOURCE_BARRIER b{ D3D12_RESOURCE_BARRIER_TYPE_TRANSITION };
					b.Transition = { r, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
						D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE };
					barriers.push_back(b);
				}
		barrier(list, UINT(barriers.size()), barriers.data());
		part.repacked = true;
	}

	// One of the port's 3x3 convs (PortConv.hlsl, PortConvDot.comp / .hlsl) from tensor src to dst, UAV barrier after it
	void RecordConv(ID3D12GraphicsCommandList* list, Path path, const Kernel& kernel, const ConvConfig& cfg,
		const Tensor& src, const Tensor& dst, ID3D12Resource* weights, ID3D12Resource* params, uint32_t posScale,
		uint32_t shifts, uint32_t clamp)
	{
		Use(list, kernel);
		const bool dot = path == Path::DotProduct;
		const uint32_t unitsX = dot ? 0 : ((dst.width + 15) / 16 + cfg.MT - 1) / cfg.MT;
		const uint32_t k[12] = { dst.width, dst.height, dst.padded, posScale, shifts, unitsX, src.height, src.padded,
			clamp, 0, 0, 0 };
		setConstants(list, 0, 12, k, 0);
		setUav(list, 1, src.buffer->GetGPUVirtualAddress());
		setSrv(list, 2, weights->GetGPUVirtualAddress());
		setSrv(list, 3, params->GetGPUVirtualAddress());
		setUav(list, 4, dst.buffer->GetGPUVirtualAddress());
		if (dot)
		{
			// Pixels of the row-major image and OC output channels per group
			const uint32_t pixels = cfg.LANES * cfg.WAVES / cfg.KSPLIT * cfg.PX;
			dispatch(list, (dst.width * dst.height + pixels - 1) / pixels, dst.channels / cfg.OC, 1);
		}
		else
		{
			const uint32_t perGroup = cfg.WAVES / cfg.KSPLIT;
			dispatch(list, (unitsX * dst.height + perGroup - 1) / perGroup, dst.channels / 16 / cfg.NT, 1);
		}
		UavBarrier(list);
	}

	// ---- The kernel sets beside the present one (NetworkPort::KernelSet) ----

	constexpr uint32_t HashWords = KernelSets * Parts * UNetLayers * 4;
	// PortTensorHash.comp's sums for what a layer of a set wrote, the third counts the pixels
	uint32_t* SetHash(KernelSet set, uint32_t part, uint32_t layer)
	{
		return port.sets.words + ((uint32_t(set) * Parts + part) * UNetLayers + layer) * 4;
	}

	void SetNote(std::string text)
	{
		auto& notes = port.sets.notes;
		if (std::ranges::find(notes, text) != notes.end())
			return;
		Log::Warn("Network port: kernel sets: {}, the present one runs there", text);
		notes.push_back(std::move(text));
	}

	void GiveSetsUp(const char* why)
	{
		auto& s = port.sets;
		s.off = true;
		s.ready = false;
		s.checking = 0;
		s.notes = { std::format("all kernels: {}", why) };
		Log::Warn("Network port: kernel sets: given up ({}), the present one runs", why);
	}

	// What only trials asked for (NetworkPort::EndTrials), which the lists before may still use
	void FreeTrials()
	{
		trials++;
		{
			std::scoped_lock guard(queue.mutex);
			Unqueue([](const Job& job) { return job.trial != 0; });
		}

		auto& s = port.sets;
		auto old = std::make_unique<Port>();
		for (auto it = port.kernels.begin(); it != port.kernels.end();)
			if (const auto kernel = it++; !port.wanted.contains(kernel->first))
				old->kernels.insert(port.kernels.extract(kernel));
		if (!(s.kept & Bit(KernelSet::Fewer)))
		{
			for (size_t n = 0; s.products.kernels && n < std::size(PortUNetProducts); n++)
				for (const auto& code : s.products.kernels->layers[n].code)
				{
					// Something else can get its address
					const auto blob = reinterpret_cast<const uint8_t*>(code.data());
					port.failures->kernels.erase(blob);
					port.failures->starvedKernels.erase(blob);
				}
			old->sets.products = std::exchange(s.products, {});
		}
		if (!s.kept)
		{
			LogSets();
			old->sets.hashes = std::move(s.hashes);
			s = {};
		}
		s.asked = s.kept;
		if (const size_t count = old->kernels.size())
			Log::Info("Network port: {} kernels that only the test ran are freed", count);
		Retire(std::make_shared<Retired>(Retired{ port.device, nullptr, std::move(old) }), port.done, port.tracked);
	}

	enum class Made { Yes, No, NotYet };

	// A kernel of the sets: there, given up, or on its way from now on. kept: one of them stays after a trial
	Made MakeKernel(ID3D12Device* device, const Blob& blob, const char* what, bool kept, std::shared_ptr<const void> keep = nullptr)
	{
		if (kept)
			port.wanted.insert(blob.data);
		if (port.kernels.contains(blob.data))
			return Made::Yes;
		if (port.failures->kernels.contains(blob.data))
			return Made::No;
		if (!WaitsForMemory())
			Enqueue({ { generation, device, blob, what, kept ? 0 : trials.load(), std::move(keep) } });
		return Made::NotYet;
	}

	// A tuned kernel, of a layer or a flow net's convs (what). sets: a Bit for each it's for
	struct SetKernel
	{
		Blob blob;
		uint32_t sets;
		const char* what;
		int layer = -1;
	};

	// Gets a part's kernels made, each by itself: the present one stands in for one that can't be. more: something of the part's
	// is still to come
	void SettlePart(ID3D12Device* device, uint32_t part, int sizeClass, const std::vector<SetKernel>& kernels, bool more = false)
	{
		auto& s = port.sets;
		bool settled = !more;
		for (const auto& blob : { B(PortTensorHash), B(PortTextureHash) })
		{
			const Made made = MakeKernel(device, blob, HashName, s.kept != 0);
			if (made == Made::No)
				return GiveSetsUp("they can't be compared");
			settled &= made == Made::Yes;
		}
		for (const auto& kernel : kernels)
		{
			if (!(kernel.sets & s.asked))
				continue;
			const Made made = MakeKernel(device, kernel.blob, TunedName, (kernel.sets & s.kept) != 0);
			if (made == Made::No)
				SetNote(std::format("tuned, {} {}{}: its kernel couldn't be created", PartNames[part], kernel.what,
					kernel.layer < 0 ? "" : std::format(" {}", kernel.layer)));
			settled &= made != Made::NotYet;
		}

		// Another size can take other kernels. One that was compared before counts, two contexts could take turns
		if (settled && !(s.sizes[part] & 1u << sizeClass))
			s.compared = s.tries = 0;
		s.sizes[part] |= settled ? 1u << sizeClass : 0;
		s.settled = settled ? s.settled | 1u << part : s.settled & ~(1u << part);
	}

	// Hashes a layer's output for the comparison. texture: the U-Net's, of the tensor's size
	void HashTensor(ID3D12GraphicsCommandList* list, uint32_t part, uint32_t layer, const Tensor& t, D3D12_GPU_DESCRIPTOR_HANDLE texture = {})
	{
		Use(list, K(texture.ptr ? PortTextureHash : PortTensorHash));
		const uint32_t blocks = texture.ptr ? 1 : t.channels / 16;
		const uint32_t k[12] = { t.width, t.height, t.padded, t.rows, blocks, uint32_t(SetHash(recorded, part, layer) - port.sets.words) };
		setConstants(list, 0, 12, k, 0);
		if (texture.ptr)
			setTable(list, 6, texture);
		else
			setUav(list, 1, t.buffer->GetGPUVirtualAddress());
		setUav(list, texture.ptr ? 5 : 3, port.sets.hashes->GetGPUVirtualAddress());
		dispatch(list, (t.width * t.height + 63) / 64, blocks, 1);
		UavBarrier(list);
	}

	const ProductKernels::Layer* ProductLayer(uint32_t layer)
	{
		const auto& s = port.sets;
		for (size_t n = 0; s.products.ready && !s.banned[1][2][layer] && n < std::size(PortUNetProducts); n++)
			if (PortUNetProducts[n].layer == layer && !s.products.kernels->layers[n].code.empty())
				return &s.products.kernels->layers[n];
		return nullptr;
	}

	constexpr uint32_t Comparisons = 3; // evaluations whose layers have to be alike

	// What the comparison found, once the GPU is through it
	void CompareSets()
	{
		constexpr uint32_t Tensors[Parts] = { 8, 8, UNetLayers };
		auto& s = port.sets;
		const uint32_t sets = std::exchange(s.pending, 0);
		// One was asked for or freed since: another time
		if (sets != s.asked)
			return;
		// The first of them, whose flow nets are the others' too
		const KernelSet flows = sets & Bit(KernelSet::Tuned) ? KernelSet::Tuned : KernelSet::Fewer;

		static bool failedOnce = false;
		if (FailOnPurpose("check") && !std::exchange(failedOnce, true))
			SetHash(KernelSet::Fewer, 2, 1)[0]++;

		uint32_t tensors = 0;
		bool same = true;
		for (const KernelSet set : { KernelSet::Tuned, KernelSet::Fewer })
			for (uint32_t part = 0; part < Parts && (sets & Bit(set)); part++)
				// A flow net's first tensor is its input layer's, the same kernel's
				for (uint32_t i = part == 2 ? 0 : 1; i < Tensors[part] && (part == 2 || set == flows); i++)
				{
					const uint32_t* const present = SetHash(KernelSet::Present, part, i);
					const uint32_t* const other = SetHash(set, part, i);
					// Not all of it was recorded, or run: another time
					if (!present[2] || !other[2])
						return;
					tensors++;
					if (std::equal(present, present + 3, other))
						continue;
					same = false;
					const uint32_t layer = part == 2 ? i : i == 1 ? 0 : 1;
					const bool products = part == 2 && set == KernelSet::Fewer && ProductLayer(i);
					s.banned[products][part][layer] = true;
					SetNote(std::format("{}, {} layer {}: IT GIVES OTHER VALUES THAN THE PRESENT ONE", products ? "fewer products" : "tuned",
						PartNames[part], i));
					// The layers after it had other inputs
					break;
				}

		// Every ban takes a kernel out, so this ends
		s.compared = same ? s.compared + 1 : 0;
		s.layers = tensors;
		if (s.compared == Comparisons)
			Log::Info("Network port: kernel sets: ready, {} layers' outputs are the present kernels' to the bit in {} generated frames",
				tensors, Comparisons);
	}

	// For an evaluation about to be recorded on dot products, first: of a pair. Returns the set it runs with, choice's once that is
	// ready, and has it compare the sets where that is due
	KernelSet BeginSets(const NetworkPort::Choice& choice, bool first)
	{
		constexpr uint32_t Wait = 48;
		// Far more than a comparison takes that finds something: each time it can also find nothing in the hashes
		constexpr uint32_t MostTries = 100;
		auto& s = port.sets;
		s.checking = 0;
		if (choice.kernels != KernelSet::Present && !s.off)
		{
			const uint32_t bit = Bit(choice.kernels);
			if (!(s.asked & bit))
			{
				if (!NetworkPort::HasKernelSets(port.device, Path::DotProduct))
					return KernelSet::Present;
				// All are compared together, so the ones that ran wait for the new one
				s.asked |= bit;
				s.settled = s.compared = s.tries = 0;
				Log::Info("Network port: kernel sets: making the {}", choice.kernels == KernelSet::Fewer ? ProductsName : TunedName);
			}
			s.kept |= choice.trial ? 0 : bit;
		}
		if (!s.asked || s.off)
			return KernelSet::Present;

		s.waited++;
		if (s.pending && s.waited >= Wait && (!s.done || s.done()))
			CompareSets();
		const bool settled = s.settled == (1u << Parts) - 1;
		s.ready = settled && s.compared >= Comparisons;
		if (s.ready)
			return choice.kernels;
		// A part whose present kernels can't be created never gets to these. Both limits: the game can also have been paused
		if (settled)
			s.unsettled = 0;
		else if (!s.unsettled++)
			s.since = GetTickCount64();
		else if (s.unsettled > 2000 && GetTickCount64() - s.since > 90000)
		{
			GiveSetsUp("some of the network's kernels are missing");
			return KernelSet::Present;
		}
		if (!settled || s.pending || s.waited < Wait || !first)
			return KernelSet::Present;

		if (!s.hashes)
		{
			// D3D12OnVk's kernels write into mapped memory
			if (!(s.hashes = CreateBuffer(HashWords * 4, D3D12_HEAP_TYPE_READBACK)))
				return KernelSet::Present;
			if (FAILED(s.hashes->Map(0, nullptr, reinterpret_cast<void**>(&s.words))) || !s.words)
			{
				GiveSetsUp("they can't be compared");
				return KernelSet::Present;
			}
		}
		if (++s.tries > MostTries)
		{
			GiveSetsUp("the comparison doesn't come to an end");
			return KernelSet::Present;
		}
		std::fill_n(s.words, HashWords, 0);
		s.waited = 0;
		s.checking = s.asked;
		return KernelSet::Present;
	}

	// The seven 3x3 convs of a flow net (part) on wave matrices or dot products
	void RecordConvs(Recording& r, uint32_t index, Part& part, ConvKind down, ConvKind conv, int sizeClass,
		const std::vector<uint32_t>* (&k)[Layers])
	{
		const auto run = [&](KernelSet set)
			{
				const Kernels with(set);
				for (uint32_t i = 1; i < 8; i++)
				{
					const ConvKind kind = i == 1 ? down : conv;
					const Blob blob = ConvBlob(r.path, kind, sizeClass);
					RecordConv(r.list, r.path, K(blob.data), Config(r.path, kind, sizeClass), part.tensors[i - 1], part.tensors[i],
						part.weights[i].Get(), part.params[i].Get(), (*k[i])[9], (*k[i])[10], r.captured[i].shader->clamp);
					RanKernel(blob.data);
				}
				for (uint32_t i = 1; i < 8 && port.sets.checking; i++)
					HashTensor(r.list, index, i, part.tensors[i]);
			};
		if (const uint32_t sets = port.sets.checking)
		{
			// The flow nets are the same in both
			const uint32_t before = ran;
			run(sets & Bit(KernelSet::Tuned) ? KernelSet::Tuned : KernelSet::Fewer);
			ran = before;
		}
		run(r.kernels);
	}

	void SettleConvs(ID3D12Device* device, uint32_t index, ConvKind down, ConvKind conv, int sizeClass)
	{
		if (!port.sets.asked || port.sets.off)
			return;
		const auto& first = PortDotRdna2Convs[int(down)][sizeClass];
		const auto& others = PortDotRdna2Convs[int(conv)][sizeClass];
		SettlePart(device, index, sizeClass, { { { first.blob, first.size }, ~0u, "first conv" }, { { others.blob, others.size }, ~0u, "six convs" } });
	}

	// ---- The convs on CUDA kernels (Path::Cuda, NvCuda.h): shaders/PortCuda.cu's, with tensors and weights in layouts
	// of their own (shaders/PortCudaLayout.h). A part's other kernels stay the DXIL ones the dot product path has, so
	// a flow net's first tensor is converted for its convs and their outputs the head reads converted back, and the
	// U-Net's ends copy XeFG's textures (shaders/PortCudaCopy.hlsl) ----

	// Where a CUDA kernel reaches a buffer, for its arguments. A D3D12OnVk device's root descriptors take another
	// address, GetGPUVirtualAddress's
	uint64_t Address(const ComPtr<ID3D12Resource>& buffer) { return NvCuda::Address(buffer.Get()); }
	uint64_t Address(const Tensor& t) { return Address(t.buffer); }

	const CudaPick& Pick(CudaLayer layer, int sizeClass)
	{
		// By what the kernels the driver picked are built for: Ada's (sm_89) take Ampere's picks
		const CudaFamily family = port.cudaSm < 80 ? CudaFamily::Turing : port.cudaSm < 100 ? CudaFamily::Ampere
			: CudaFamily::Blackwell;
		for (const auto& pick : CudaPicks)
			if (pick.family == family && pick.layer == layer && pick.sizeClass == sizeClass)
				return pick;
		return CudaPicks[0];
	}

	// A tensor of the CUDA kernels: rows x padded pixels of channels bytes, the image at (1, 1), zeros around it
	bool EnsurePm(Tensor& t, uint32_t width, uint32_t height, uint32_t channels)
	{
		if (t.buffer && t.width == width && t.height == height && t.channels == channels)
			return true;
		Retire(t.buffer);
		t = { nullptr, width, height, channels, (width + 15) / 16 * 16 + 18, height + 4 };
		t.buffer = CreateBuffer(PortCuda::TensorBytes(t.padded, t.rows, channels));
		return t.buffer != nullptr;
	}

	// A launch of a created kernel, UAV barrier after it. NVAPI gets the list without the port looking on: what it
	// calls on it isn't XeFG's. D3D12OnVk records its launch with barriers of its own around it
	bool Launch(ID3D12GraphicsCommandList* list, const CudaSpec& spec, const PortCuda::Launch& launch)
	{
		auto& arguments = port.cudaArguments.emplace_back();
		std::copy_n(launch.args, launch.count, arguments.begin());
		if (port.cudaArguments.size() > 4096)
			port.cudaArguments.pop_front();

		Recording* const suspended = std::exchange(recording, nullptr);
		const bool ok = NvCuda::Launch(list, K(Key(spec)).cuda, launch.gridX, launch.gridY, { arguments.data(), launch.count });
		recording = suspended;
		UavBarrier(list);
		if (!ok && !port.failures->cuda.exchange(true))
		{
			Log::Error("Network port: the driver refused the launch of the CUDA kernel {}, the CUDA kernels stay off "
				"on this device", spec.name);
		}
		return ok;
	}

	// The CUDA kernels run on list's device and give the right answer (shaders/PortCuda.cu selftest: buffers reached
	// by their addresses, the matrix multiply's registers where the kernels expect them). Until that is known they
	// don't: the test is recorded into list once its kernels are there, its answer copied and read on later
	// recordings, when the GPU has run it
	bool CudaTested(ID3D12GraphicsCommandList* list)
	{
		std::scoped_lock guard(lock);
		ComPtr<ID3D12Device> device;
		if (FAILED(list->GetDevice(IID_PPV_ARGS(&device))))
			return false;
		Prepare(device.Get());
		if (port.failures->cuda)
			return false;

		// Recordings between the steps: several go into one command list, which the GPU runs after the last of them
		constexpr uint32_t Between = 8, WaitFrames = 240;
		if (port.cudaTest == CudaTest::NotRun &&
			Ready(device.Get(), { C(CudaTestFill), C(CudaTestRun) }, "CUDA kernels") == Result::Done)
		{
			port.cudaTestData = CreateBuffer(4096);
			port.cudaTestOut = CreateBuffer(4096);
			port.cudaTestReadback = CreateBuffer(4096, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE);
			if (!port.cudaTestData || !port.cudaTestOut || !port.cudaTestReadback)
				return false;

			PortCuda::Launch fill{ 1, 1, 1 }, test{ 1, 1, 2 };
			fill.args[0] = test.args[0] = Address(port.cudaTestData);
			test.args[1] = Address(port.cudaTestOut);
			if (!test.args[0] || !test.args[1])
			{
				port.cudaTest = CudaTest::Failed;
				port.failures->cuda = true;
				Log::Error("Network port: the device gives no addresses of buffers for CUDA kernels, they stay off on it");
				return false;
			}

			const bool recorded = Launch(list, CudaTestFill, fill) && Launch(list, CudaTestRun, test);
			port.cudaTest = recorded ? CudaTest::Recorded : CudaTest::Failed;
			port.cudaTestFrames = 0;
		}
		else if (port.cudaTest == CudaTest::Recorded && ++port.cudaTestFrames >= Between)
		{
			list->CopyBufferRegion(port.cudaTestReadback.Get(), 0, port.cudaTestOut.Get(), 0, PortCuda::SelfTestWords * 4);
			port.cudaTest = CudaTest::Copied;
			port.cudaTestFrames = 0;
		}
		else if (port.cudaTest == CudaTest::Copied && ++port.cudaTestFrames >= Between)
		{
			const uint32_t* words = nullptr;
			const D3D12_RANGE range{ 0, PortCuda::SelfTestWords * 4 };
			if (FAILED(port.cudaTestReadback->Map(0, &range, reinterpret_cast<void**>(const_cast<uint32_t**>(&words)))))
				words = nullptr;

			if (words && words[128] >> 16 == 0xC0DA)
			{
				uint32_t sm = 0;
				const bool ok = PortCuda::SelfTestPasses(words, sm);
				port.cudaTest = ok ? CudaTest::Passed : CudaTest::Failed;
				port.cudaSm = sm;
				if (ok)
					Log::Info("Network port: the CUDA kernels (built for sm_{}) give the right answer", sm);
				else
					Log::Warn("Network port: the CUDA kernels (sm_{}) give another answer than expected ({:08X} {:08X} .. "
						"{:08X}), they stay off on this device", sm, words[0], words[1], words[127]);
			}
			else if (!words || port.cudaTestFrames > WaitFrames)
			{
				port.cudaTest = CudaTest::Failed;
				Log::Warn("Network port: the CUDA self-test never answered, they stay off on this device");
			}

			if (words)
			{
				const D3D12_RANGE none{};
				port.cudaTestReadback->Unmap(0, &none);
			}
		}

		if (port.cudaTest == CudaTest::Failed)
			port.failures->cuda = true;

		return port.cudaTest == CudaTest::Passed;
	}

	// A launch was refused, which turned the CUDA kernels off (Launch), or a buffer couldn't be created. The part at hand
	// runs XeFG's own shaders, whatever of it was recorded so far only wrote the port's own buffers
	Result CudaStopped() { return port.failures->cuda ? Result::NotReady : Result::NoMemory; }

	// Whether the port's own repack of part, which the CUDA kernels' repack reads the output of, ran long enough ago
	// for the GPU to have surely run it: the two are recorded several recordings apart, so that weights made once
	// don't hang on how a Dispatch and a launch are ordered within one command list
	bool CudaRepackDue(Part& part)
	{
		constexpr uint32_t Recordings = 8;
		return part.cudaRepacked || part.cudaWaited++ >= Recordings;
	}

	// A conv's weights and params for the CUDA kernels, from the port's own (RepackCoarse, RepackRefine, RepackUNet).
	// ordered: its input tensor is one a CUDA kernel wrote; split: the params are the U-Net's
	struct CudaLayerShape
	{
		uint32_t i, cin, cout;
		bool ordered, split;
	};

	bool RepackCuda(ID3D12GraphicsCommandList* list, Part& part, std::span<const CudaLayerShape> layers)
	{
		UavBarrier(list);
		for (const auto& l : layers)
		{
			// The ones it had may still be in flight
			Retire(part.cudaWeights[l.i]);
			Retire(part.cudaParams[l.i]);
			part.cudaWeights[l.i] = CreateBuffer(PortCuda::WeightBytes(l.cin, l.cout, port.cudaSm));
			part.cudaParams[l.i] = CreateBuffer(l.cout * 8);
			if (!part.cudaWeights[l.i] || !part.cudaParams[l.i])
				return false;
			if (!Launch(list, CudaRepackW, PortCuda::RepackWeights(l.cin, l.cout, l.ordered, port.cudaSm,
					Address(part.weights[l.i]), Address(part.cudaWeights[l.i]), CudaRepackW.warps)) ||
				!Launch(list, CudaRepackP, PortCuda::RepackParams(l.cout, l.split, Address(part.params[l.i]),
					Address(part.cudaParams[l.i]), CudaRepackP.warps)))
				return false;
		}
		part.cudaRepacked = true;
		return true;
	}

	// A flow net's seven convs (its layers 1 to 7, the first of them strided, cin -> cout channels, then cout -> cout)
	// on CUDA kernels: tensors[0] -> pm[0] -> the convs through pm[1 .. 7] -> tensors[1] and tensors[7], which the
	// head reads. k, c: XeFG's constants and captured dispatches of the layers
	bool EnsureFlowPm(Part& part, uint32_t cin, uint32_t cout)
	{
		const auto& t = part.tensors;
		if (!EnsurePm(part.pm[0], t[0].width, t[0].height, cin))
			return false;
		for (uint32_t i = 1; i < 8; i++)
			if (!EnsurePm(part.pm[i], t[1].width, t[1].height, cout))
				return false;
		return true;
	}

	bool RepackCudaFlow(ID3D12GraphicsCommandList* list, Part& part, uint32_t cin, uint32_t cout)
	{
		CudaLayerShape layers[7];
		for (uint32_t i = 1; i < 8; i++)
			layers[i - 1] = { i, i == 1 ? cin : cout, cout, i != 1, false };
		return RepackCuda(list, part, layers);
	}

	// False: a launch was refused
	bool RecordCudaFlow(ID3D12GraphicsCommandList* list, Part& part, const CudaPick& down, const CudaPick& same, uint32_t cin,
		const std::vector<uint32_t>* const k[Layers], const std::vector<Capture>& c)
	{
		const auto& t = part.tensors;
		const auto& pm = part.pm;
		const uint32_t w = t[1].width, h = t[1].height, cout = t[1].channels;
		if (!Launch(list, CudaToPm, PortCuda::Convert(false, t[0].width, t[0].height, cin, t[0].padded, t[0].rows, pm[0].padded,
			Address(t[0]), Address(pm[0]), CudaToPm.warps)))
			return false;
		for (uint32_t i = 1; i < 8; i++)
		{
			const CudaPick& pick = i == 1 ? down : same;
			if (!Launch(list, pick.spec, PortCuda::Conv(*pick.variant, w, h, pm[i - 1].padded, pm[i].padded, Address(pm[i - 1]),
				Address(part.cudaWeights[i]), Address(part.cudaParams[i]), Address(pm[i]),
				pick.spec.warps, pick.pl, { (*k[i])[9], (*k[i])[10], int32_t(c[i].shader->clamp), 0 })))
				return false;
		}
		for (const uint32_t i : { 1u, 7u })
			if (!Launch(list, CudaFromPm, PortCuda::Convert(true, w, h, cout, t[i].padded, t[i].rows, pm[i].padded, Address(pm[i]),
				Address(t[i]), CudaFromPm.warps)))
				return false;
		return true;
	}

	// XeFG's weights of the coarse net -> the port's layouts, on the GPU, once, in the game's list ahead of the chain
	Result RepackCoarse(ID3D12GraphicsCommandList* list, const std::vector<Capture>& c)
	{
		auto& part = port.coarse;
		for (uint32_t i = 0; i < Layers; i++)
		{
			const auto& l = c[i];
			const auto w = Descriptor(l, Srv, i == 8 ? 2 : 1);
			const auto bias = Descriptor(l, Srv, i == 8 ? 3 : 2);
			const auto neg = Descriptor(l, Srv, 3);
			if (!w.ptr || !bias.ptr || (i < 8 && !neg.ptr))
				return Result::Mismatch;

			const uint32_t cout = i == 0 ? 128 : i == 8 ? 20 : 224, chunks = i == 1 ? 7 : 14;
			// The 3x3 convs' tiles: 9 taps of 16 bytes per chunk and output channel
			const uint64_t weightBytes = i == 0 ? 128 * 9 * 4 : i == 8 ? 20 * 56 * 4 : uint64_t(cout) * chunks * 9 * 16;
			if (!CreateLayer(part, i, weightBytes, i == 8 ? 20 * 4 : cout * 8))
				return Result::NoMemory;

			const uint32_t dwords = uint32_t(weightBytes / 4);
			if (i == 0)
				Repack(list, K(PortRepack6468), part.weights[i].Get(), dwords, cout, 0, 0, w);
			else if (i == 8)
				Repack(list, K(PortRepackHead), part.weights[i].Get(), dwords, cout, 0, 0, w);
			else
				Repack(list, K(PortRepackConv), part.weights[i].Get(), dwords, cout, chunks, 8, w);

			if (i == 8)
				Repack(list, K(PortRepackHeadBias), part.params[i].Get(), 20, 20, 0, 0, bias);
			else
				Repack(list, K(PortRepackParams), part.params[i].Get(), cout, cout, 0, 0, bias, neg);
		}
		ToRead(list, part);
		return Result::Done;
	}

	// The captured coarse net, the port's way. Mismatch: nothing recorded
	Result RecordCoarse(Recording& r)
	{
		// Before any descriptor offset: it sets the descriptor size
		ComPtr<ID3D12Device> device;
		if (FAILED(r.list->GetDevice(IID_PPV_ARGS(&device))))
			return Result::Mismatch;
		Prepare(device.Get());

		const auto& c = r.captured;
		const std::vector<uint32_t>* k[Layers];
		const auto features = Descriptor(c[0], Srv, 0);
		const auto flow = Descriptor(c[8], Uav, 0);
		if (!AllConstants(c, k, { 12, 11, 11, 11, 11, 11, 11, 11, 9 }) || !features.ptr || !flow.ptr)
			return Result::Mismatch;

		const auto& k0 = *k[0];
		const uint32_t w0 = k0[4], h0 = k0[5], w1 = (*k[1])[4], h1 = (*k[1])[5];
		const int sizeClass = CoarseSizeClass(w1);
		const bool cuda = r.path == Path::Cuda;
		const CudaPick* const pickDown = cuda ? &Pick(CudaLayer::CoarseDown, sizeClass) : nullptr;
		const CudaPick* const pickConv = cuda ? &Pick(CudaLayer::CoarseConv, sizeClass) : nullptr;
		const Blob convDown = cuda ? C(pickDown->spec) : ConvBlob(r.path, ConvKind::Stride2In112, sizeClass);
		const Blob conv = cuda ? C(pickConv->spec) : ConvBlob(r.path, ConvKind::In224, sizeClass);
		std::vector<Blob> wanted = { B(PortCoarseIn), B(PortCoarseHead), B(PortRepack6468), B(PortRepackConv),
			B(PortRepackParams), B(PortRepackHead), B(PortRepackHeadBias), convDown, conv };
		if (cuda)
			wanted.insert(wanted.end(), { C(CudaToPm), C(CudaFromPm), C(CudaRepackW), C(CudaRepackP) });
		if (const Result ready = Ready(device.Get(), wanted, PartNames[0]); ready != Result::Done)
			return ready;
		if (!EnsureMagic())
			return Result::NoMemory;

		auto& part = port.coarse;
		auto& t = part.tensors;
		if (!EnsureTensor(t[0], w0, h0, 128))
			return Result::NoMemory;
		for (uint32_t i = 1; i < 8; i++)
			if (!EnsureTensor(t[i], w1, h1, 224))
				return Result::NoMemory;
		// The stride 2 conv reads 112 of the first tensor's 128 channels
		if (cuda && (port.failures->cuda || !EnsureFlowPm(part, 112, 224)))
			return CudaStopped();

		auto list = r.list;
		if (!part.repacked)
			if (const Result repacked = RepackCoarse(list, c); repacked != Result::Done)
				return repacked;
		if (cuda && !CudaRepackDue(part))
			return Result::NotReady;
		if (cuda && !part.cudaRepacked && !RepackCudaFlow(list, part, 112, 224))
			return CudaStopped();

		if (!part.logged)
		{
			part.logged = true;
			Log::Info("Network port ({}): coarse flow net {}x{} -> {}x{} -> {}x{} on the port's kernels",
				PathName(r.path), k0[2], k0[3], w0, h0, w1, h1);
		}

		SettleConvs(device.Get(), 0, ConvKind::Stride2In112, ConvKind::In224, sizeClass);
		UavBarrier(list);

		// 6468: features + t -> 128 channels
		Use(list, K(PortCoarseIn));
		const uint32_t c0[12] = { w0, h0, t[0].padded, k0[9], k0[10], k0[2], k0[3], k0[6], k0[7], k0[11],
			c[0].shader->clamp, 0 };
		setConstants(list, 0, 12, c0, 0);
		setTable(list, 1, features);
		setSrv(list, 2, part.weights[0]->GetGPUVirtualAddress());
		setSrv(list, 3, part.params[0]->GetGPUVirtualAddress());
		setUav(list, 4, t[0].buffer->GetGPUVirtualAddress());
		dispatch(list, (w0 * h0 + 63) / 64, 128 / 16, 1);
		UavBarrier(list);

		// 11764 and 12068 x6: 3x3 convs on wave matrices, dot products or CUDA kernels
		if (cuda && !RecordCudaFlow(list, part, *pickDown, *pickConv, 112, k, c))
			return CudaStopped();
		if (!cuda)
			RecordConvs(r, 0, part, ConvKind::Stride2In112, ConvKind::In224, sizeClass, k);

		// 6972: head on (last + first 224-channel tensor) -> XeFG's flow buffer
		const auto& kh = *k[8];
		Use(list, K(PortCoarseHead));
		const uint32_t ch[12] = { t[7].width, t[7].height, kh[2], kh[7], kh[8], t[7].padded, t[1].padded,
			c[8].shader->clamp, 0, 0, 0, 0 };
		setConstants(list, 0, 12, ch, 0);
		setUav(list, 1, t[7].buffer->GetGPUVirtualAddress());
		setUav(list, 2, t[1].buffer->GetGPUVirtualAddress());
		setSrv(list, 3, part.weights[8]->GetGPUVirtualAddress());
		setSrv(list, 4, part.params[8]->GetGPUVirtualAddress());
		setTable(list, 5, flow);
		dispatch(list, kh[2] / 2 * t[7].height, 1, 1);
		UavBarrier(list);
		return Result::Done;
	}

	// XeFG's weights of the refinement net's layers 0..7 -> the port's layouts (5860 reads XeFG's own)
	Result RepackRefine(ID3D12GraphicsCommandList* list, const std::vector<Capture>& c)
	{
		auto& part = port.refine;
		for (uint32_t i = 0; i < 8; i++)
		{
			const auto w = Descriptor(c[i], Srv, 1), bias = Descriptor(c[i], Srv, 2), neg = Descriptor(c[i], Srv, 3);
			if (!w.ptr || !bias.ptr || !neg.ptr)
				return Result::Mismatch;

			const uint32_t cout = i == 0 ? 32 : 64, chunks = i == 1 ? 2 : 4;
			const uint64_t weightBytes = i == 0 ? cout * 10 * 8 : uint64_t(cout) * chunks * 9 * 16;
			if (!CreateLayer(part, i, weightBytes, cout * 8))
				return Result::NoMemory;

			if (i == 0)
				Repack(list, K(PortRepack16432), part.weights[i].Get(), uint32_t(weightBytes / 4), cout, 0, 0, w);
			else
				Repack(list, K(PortRepackConv), part.weights[i].Get(), uint32_t(weightBytes / 4), cout, chunks, 16, w);
			Repack(list, K(PortRepackParams), part.params[i].Get(), cout, cout, 0, 0, bias, neg);
		}
		ToRead(list, part);
		return Result::Done;
	}

	// The captured refinement net, the port's way. Mismatch: nothing recorded
	Result RecordRefine(Recording& r)
	{
		ComPtr<ID3D12Device> device;
		if (FAILED(r.list->GetDevice(IID_PPV_ARGS(&device))))
			return Result::Mismatch;
		Prepare(device.Get());

		const auto& c = r.captured;
		const std::vector<uint32_t>* k[Layers];
		const auto flow = Descriptor(c[0], Srv, 0), features = Descriptor(c[0], Srv, 4);
		const auto headWeights = Descriptor(c[8], Srv, 2), headBias = Descriptor(c[8], Srv, 3);
		const auto out = Descriptor(c[8], Uav, 0);
		if (!AllConstants(c, k, { 12, 11, 11, 11, 11, 11, 11, 11, 9 }) || !flow.ptr || !features.ptr ||
			!headWeights.ptr || !headBias.ptr || !out.ptr)
			return Result::Mismatch;

		const auto& k0 = *k[0];
		const uint32_t w0 = k0[4], h0 = k0[5], w1 = (*k[1])[4], h1 = (*k[1])[5];
		for (uint32_t i = 2; i < 8; i++)
			if ((*k[i])[4] != w1 || (*k[i])[5] != h1)
				return Result::Mismatch;

		const int sizeClass = RefineSizeClass(w1);
		// The CUDA path's input layer is the dot product one
		const bool cuda = r.path == Path::Cuda, dotIn = r.path == Path::DotProduct || cuda;
		const Blob in = r.path == Path::CooperativeMatrix ? CoopRefineIn() : B(PortRefineInDot);
		const CudaPick* const pickDown = cuda ? &Pick(CudaLayer::RefineDown, sizeClass) : nullptr;
		const CudaPick* const pickConv = cuda ? &Pick(CudaLayer::RefineConv, sizeClass) : nullptr;
		const Blob convDown = cuda ? C(pickDown->spec) : ConvBlob(r.path, ConvKind::Stride2In32, sizeClass);
		const Blob conv = cuda ? C(pickConv->spec) : ConvBlob(r.path, ConvKind::In64, sizeClass);
		std::vector<Blob> wanted = { B(PortRefineHead), B(PortRepack16432), B(PortRepackConv),
			B(PortRepackParams), in, convDown, conv };
		if (cuda)
			wanted.insert(wanted.end(), { C(CudaToPm), C(CudaFromPm), C(CudaRepackW), C(CudaRepackP) });
		if (const Result ready = Ready(device.Get(), wanted, PartNames[1]); ready != Result::Done)
			return ready;
		if (!EnsureMagic())
			return Result::NoMemory;

		auto& part = port.refine;
		auto& t = part.tensors;
		if (!EnsureTensor(t[0], w0, h0, 32))
			return Result::NoMemory;
		for (uint32_t i = 1; i < 8; i++)
			if (!EnsureTensor(t[i], w1, h1, 64))
				return Result::NoMemory;
		if (cuda && (port.failures->cuda || !EnsureFlowPm(part, 32, 64)))
			return CudaStopped();

		auto list = r.list;
		if (!part.repacked)
			if (const Result repacked = RepackRefine(list, c); repacked != Result::Done)
				return repacked;
		if (cuda && !CudaRepackDue(part))
			return Result::NotReady;
		if (cuda && !part.cudaRepacked && !RepackCudaFlow(list, part, 32, 64))
			return CudaStopped();

		if (!part.logged)
		{
			part.logged = true;
			Log::Info("Network port ({}): refinement flow net {}x{} -> {}x{} on the port's kernels",
				PathName(r.path), w0, h0, w1, h1);
		}

		SettleConvs(device.Get(), 1, ConvKind::Stride2In32, ConvKind::In64, sizeClass);
		UavBarrier(list);

		// 16432: warped features + 1/4 flow + t -> 32 channels, on wave matrices or (one thread per pixel and 16
		// channels) dot products
		Use(list, K(in.data));
		uint32_t c0[16] = {};
		std::copy_n(k0.begin(), 12, c0);
		c0[12] = t[0].padded, c0[13] = (w0 + 15) / 16;
		setConstants(list, 0, 16, c0, 0);
		setTable(list, 1, flow);
		setTable(list, 2, features);
		setSrv(list, 3, part.weights[0]->GetGPUVirtualAddress());
		setSrv(list, 4, part.params[0]->GetGPUVirtualAddress());
		setUav(list, 5, t[0].buffer->GetGPUVirtualAddress());
		if (dotIn)
			dispatch(list, (w0 * h0 + 63) / 64, 32 / 16, 1);
		else
			dispatch(list, (c0[13] * h0 + 3) / 4, 1, 1);
		UavBarrier(list);

		// 20336 and 20832 x6
		if (cuda && !RecordCudaFlow(list, part, *pickDown, *pickConv, 32, k, c))
			return CudaStopped();
		if (!cuda)
			RecordConvs(r, 1, part, ConvKind::Stride2In32, ConvKind::In64, sizeClass, k);

		// 5860: head on (last + first 64-channel tensor) -> XeFG's flow buffer
		const auto& kh = *k[8];
		Use(list, K(PortRefineHead));
		uint32_t ch[16] = {};
		std::copy_n(kh.begin(), (std::min)(kh.size(), size_t(12)), ch);
		// XeFG's threads: 8 x 8 per group of its dispatch
		const uint32_t gx = c[8].groups[0] * 8, gy = c[8].groups[1] * 8;
		ch[12] = t[7].padded, ch[13] = t[1].padded, ch[14] = h1, ch[15] = gx | gy << 16;
		setConstants(list, 0, 16, ch, 0);
		setUav(list, 1, t[7].buffer->GetGPUVirtualAddress());
		setUav(list, 2, t[1].buffer->GetGPUVirtualAddress());
		setTable(list, 3, headWeights);
		setTable(list, 4, headBias);
		setTable(list, 5, out);
		dispatch(list, (gx * (std::min)(kh[5] / 2, gy) * 4 + 63) / 64, 1, 1);
		UavBarrier(list);
		return Result::Done;
	}

	// The U-Net's layers: channels, kind, the layer whose output an up layer adds (-1: XeFG's input texture)
	enum class UNetKind : uint8_t { Pool, Conv, Up };

	struct UNetLayer
	{
		uint32_t cin, cout;
		UNetKind kind;
		int skip;
	};

	constexpr UNetLayer UNetDefs[UNetLayers] = {
		{ 16, 16, UNetKind::Pool, 0 }, { 16, 32, UNetKind::Pool, 0 }, { 32, 64, UNetKind::Pool, 0 },
		{ 64, 128, UNetKind::Pool, 0 }, { 128, 64, UNetKind::Conv, 0 }, { 64, 64, UNetKind::Up, 2 },
		{ 64, 32, UNetKind::Conv, 0 }, { 32, 32, UNetKind::Up, 1 }, { 32, 16, UNetKind::Conv, 0 },
		{ 16, 16, UNetKind::Up, 0 }, { 16, 16, UNetKind::Conv, 0 }, { 16, 16, UNetKind::Up, -1 },
	};

	// XeFG's U-Net weights -> the port's tiles, its scales and biases -> one buffer per layer (scale, then bias)
	Result RepackUNet(ID3D12GraphicsCommandList* list, const std::vector<Capture>& c)
	{
		auto& part = port.unet;
		for (uint32_t i = 0; i < UNetLayers; i++)
		{
			const auto w = Descriptor(c[i], Srv, 1), scale = Descriptor(c[i], Srv, 2), bias = Descriptor(c[i], Srv, 3);
			if (!w.ptr || !scale.ptr || !bias.ptr)
				return Result::Mismatch;

			const auto& d = UNetDefs[i];
			const uint32_t dwords = d.cout * d.cin * 9 / 4;
			if (!CreateLayer(part, i, uint64_t(dwords) * 4, d.cout * 8))
				return Result::NoMemory;

			Repack(list, K(PortRepackUNet), part.weights[i].Get(), dwords, d.cout, d.cin, 0, w);
			Repack(list, K(PortRepackUNetParams), part.params[i].Get(), 2 * d.cout, d.cout, 0, 0, scale, bias);
		}
		ToRead(list, part);
		return Result::Done;
	}

	// For the worker: Fewer's kernels from XeFG's weights and scales as PrepareProducts copied them
	ProductKernels MakeProducts(std::vector<int8_t> weights)
	{
		// A sum that three weights can't make, in layer 1
		if (FailOnPurpose("weights"))
		{
			const size_t at = PortUNetProducts[0].cin * PortUNetProducts[0].cout * 9 + PortUNetProducts[0].cout * 8;
			weights[at] = weights[at + 512] = 127, weights[at + 256] = -128;
		}

		ProductKernels made;
		const int8_t* data = weights.data();
		for (size_t n = 0; n < std::size(PortUNetProducts); n++)
		{
			const auto& l = PortUNetProducts[n];
			auto& layer = made.layers[n];
			const auto lists = Products::MakeLists(data, l.cin, l.cout, l.layer == 0);
			data += l.cin * l.cout * 9;
			std::vector<float> scales(l.cout * 2); // then the biases
			std::memcpy(scales.data(), data, scales.size() * 4);
			data += scales.size() * 4;

			const size_t slices = l.cout / 16, count = lists.products.size() / slices;
			for (uint32_t slice = 0; slice < slices && count; slice++)
			{
				auto code = Products::Fill(l.code, slice, std::span(lists.products).subspan(slice * count, count));
				if (code.empty())
				{
					layer.code.clear();
					break;
				}
				layer.code.push_back(std::move(code));
			}
			if (layer.code.empty())
				continue;

			// The shader's sums are twice the conv's
			layer.params = made.params.size() * 4;
			for (uint32_t i = 0; i < l.cout; i++)
				for (const float value : { scales[i] * 0.5f, scales[l.cout + i] })
					made.params.push_back(std::bit_cast<uint32_t>(value));
			for (const int32_t value : lists.start)
				made.params.push_back(uint32_t(value));
		}
		return made;
	}

	// Gets Fewer's layers ready to run. They have XeFG's weights in their code, which only the GPU has: copied once, read some
	// evaluations later. False: not there yet
	bool PrepareProducts(ID3D12GraphicsCommandList* list, ID3D12Device* device)
	{
		constexpr uint32_t WaitEvaluations = 30, MostEvaluations = 600;
		auto& p = port.sets.products;
		const auto& part = port.unet;
		if (p.off || p.ready)
			return true;

		const bool kept = port.sets.kept & Bit(KernelSet::Fewer);
		const auto off = [&p](const char* what)
			{
				p.off = true;
				SetNote(std::format("fewer products, all layers: {}", what));
				return true;
			};

		size_t bytes = 0;
		for (const auto& l : PortUNetProducts)
			bytes += l.cin * l.cout * 9 + l.cout * 8;

		if (!p.weights && !p.making)
		{
			if (!(p.weights = CreateBuffer(bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE)))
				return false;
			UavBarrier(list);
			uint64_t at = 0;
			for (const auto& l : PortUNetProducts)
				for (const auto& [from, size] : { std::pair{ part.weights[l.layer].Get(), l.cin * l.cout * 9 },
					std::pair{ part.params[l.layer].Get(), l.cout * 8 } })
				{
					list->CopyBufferRegion(p.weights.Get(), at, from, 0, size);
					at += size;
				}
			p.copied = DeferredDestroy::currentDone;
			return false;
		}

		if (!p.making)
		{
			if (++p.waited > MostEvaluations)
				return off("their weights never came");
			if (p.waited % WaitEvaluations || (p.copied && !p.copied()))
				return false;
			const int8_t* data = nullptr;
			if (FAILED(p.weights->Map(0, nullptr, reinterpret_cast<void**>(const_cast<int8_t**>(&data)))) || !data)
				return off("their weights can't be read");
			// Still zero: the list with the copy never ran, or not yet
			const auto& first = PortUNetProducts[0];
			if (std::all_of(data, data + first.cin * first.cout * 9, [](int8_t w) { return !w; }))
				return false;

			Job job{ generation, device, { reinterpret_cast<const uint8_t*>(PortUNetProducts), 0 }, ProductsName, kept ? 0 : trials.load() };
			job.make = [weights = std::vector(data, data + bytes), of = job.generation, trial = job.trial]
				{
					auto made = std::make_shared<const ProductKernels>(MakeProducts(weights));
					std::scoped_lock guard(lock);
					if (of == generation && (!trial || trial == trials))
						port.sets.products.kernels = std::move(made);
				};
			std::vector<Job> jobs;
			jobs.push_back(std::move(job));
			p.making = Enqueue(std::move(jobs));
			return false;
		}

		if (!p.kernels)
			return false;
		Retire(p.weights);
		if (p.kernels->params.empty())
			return off("the weights don't fit in any");

		bool there = true;
		for (size_t n = 0; n < std::size(PortUNetProducts); n++)
		{
			const auto& l = PortUNetProducts[n];
			if (p.kernels->layers[n].code.empty())
				SetNote(std::format("fewer products, {} layer {}: the weights don't fit", PartNames[2], l.layer));
			for (const auto& code : p.kernels->layers[n].code)
			{
				const Made made = MakeKernel(device, { reinterpret_cast<const uint8_t*>(code.data()), code.size() * 4, nullptr,
					l.rootSignature }, ProductsName, kept, p.kernels);
				if (made == Made::No)
				{
					port.sets.banned[1][2][l.layer] = true;
					SetNote(std::format("fewer products, {} layer {}: a kernel couldn't be created", PartNames[2], l.layer));
				}
				there &= made != Made::NotYet;
			}
		}
		if (!there)
			return false;

		const auto& params = p.kernels->params;
		void* mapped = nullptr;
		if (!p.upload)
			p.upload = CreateBuffer(params.size() * 4, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_FLAG_NONE);
		if (!p.params)
			p.params = CreateBuffer(params.size() * 4);
		if (!p.upload || !p.params || FAILED(p.upload->Map(0, nullptr, &mapped)))
			return false;
		std::memcpy(mapped, params.data(), params.size() * 4);
		p.upload->Unmap(0, nullptr);
		list->CopyBufferRegion(p.params.Get(), 0, p.upload.Get(), 0, params.size() * 4);
		UavBarrier(list);
		Retire(p.upload);
		p.ready = true;
		return true;
	}

	// The U-Net's kernels of the sets, of a size class
	void SettleUNet(ID3D12GraphicsCommandList* list, ID3D12Device* device, int sizeClass)
	{
		auto& s = port.sets;
		if (!s.asked || s.off)
			return;
		const bool fewer = s.asked & Bit(KernelSet::Fewer);
		const bool products = !fewer || PrepareProducts(list, device);
		std::vector<SetKernel> kernels;
		for (uint32_t i = 0; i < UNetLayers; i++)
		{
			// Fewer has the present kernel where one of its own is missing
			const bool own = std::ranges::find(PortUNetProducts, i, &PortUNetProduct::layer) != std::end(PortUNetProducts);
			const uint32_t sets = own ? Bit(KernelSet::Tuned) : ~0u;
			const auto& tuned = PortUNetDotRdna2Layers[sizeClass][i];
			kernels.push_back({ { tuned.blob, tuned.size }, sets, "layer", int(i) });
			if (UNetDefs[i].kind == UNetKind::Up && !tuned.fused)
				kernels.push_back({ UNetDefs[i].skip < 0 ? B(PortUNetUpTexPacked) : B(PortUNetUpPacked), sets, "upsample of layer", int(i) });
		}
		SettlePart(device, 2, sizeClass, kernels, !products);
	}

	// The captured U-Net on CUDA kernels (Path::Cuda): XeFG's input texture -> pm[UNetLayers], channels in order with
	// 0x80808080 added to every dword as XeFG's first layer reads them -> the twelve convs through pm[0 .. 11], an up
	// layer's input (pmUps) from the layer before it and its skip, which for the last one is the input's copy ->
	// XeFG's output texture
	Result RecordCudaUNet(Recording& r, ID3D12Device* device, const std::vector<Capture>& c, D3D12_GPU_DESCRIPTOR_HANDLE input,
		D3D12_GPU_DESCRIPTOR_HANDLE output, uint32_t W, uint32_t H, const uint32_t (&widths)[UNetLayers],
		const uint32_t (&heights)[UNetLayers], int sizeClass)
	{
		const CudaPick* picks[UNetLayers];
		std::vector<Blob> wanted = { B(PortRepackUNet), B(PortRepackUNetParams), B(PortCudaIn), B(PortCudaOut), C(CudaUp),
			C(CudaRepackW), C(CudaRepackP) };
		for (uint32_t i = 0; i < UNetLayers; i++)
		{
			picks[i] = &Pick(CudaLayer(uint32_t(CudaLayer::UNet0) + i), sizeClass);
			wanted.push_back(C(picks[i]->spec));
		}
		if (port.failures->cuda)
			return Result::NotReady;
		if (const Result ready = Ready(device, wanted, PartNames[2]); ready != Result::Done)
			return ready;

		auto& part = port.unet;
		auto& pm = part.pm;
		Tensor& copy = pm[UNetLayers];
		bool tensors = EnsurePm(copy, W, H, 16);
		for (uint32_t i = 0; i < UNetLayers && tensors; i++)
		{
			const auto& d = UNetDefs[i];
			tensors = EnsurePm(pm[i], widths[i], heights[i], d.cout) &&
				(d.kind != UNetKind::Up || EnsurePm(part.pmUps[i], widths[i], heights[i], d.cin));
		}
		if (!tensors)
			return CudaStopped();

		auto list = r.list;
		if (!part.repacked)
			if (const Result repacked = RepackUNet(list, c); repacked != Result::Done)
				return repacked;
		if (!CudaRepackDue(part))
			return Result::NotReady;
		if (!part.cudaRepacked)
		{
			CudaLayerShape layers[UNetLayers];
			for (uint32_t i = 0; i < UNetLayers; i++)
				layers[i] = { i, UNetDefs[i].cin, UNetDefs[i].cout, i != 0, true };
			if (!RepackCuda(list, part, layers))
				return CudaStopped();
		}

		if (!part.logged)
		{
			part.logged = true;
			Log::Info("Network port ({}): fusion U-Net {}x{} on the port's kernels", PathName(r.path), W, H);
		}

		UavBarrier(list);

		// The texture and the texels around it that the first conv's positions reach
		Use(list, K(PortCudaIn));
		const uint32_t ki[4] = { W, H, copy.padded, 0 };
		setConstants(list, 0, 4, ki, 0);
		setTable(list, 1, input);
		setUav(list, 2, copy.buffer->GetGPUVirtualAddress());
		dispatch(list, (W + 3 + 7) / 8, (H + 4 + 7) / 8, 1);
		UavBarrier(list);

		for (uint32_t i = 0; i < UNetLayers; i++)
		{
			const auto& d = UNetDefs[i];
			const Tensor* in = i ? &pm[i - 1] : &copy;
			if (d.kind == UNetKind::Up)
			{
				// The last one's skip is XeFG's input, as its copy holds it (mode 1)
				const Tensor& skip = d.skip < 0 ? copy : pm[d.skip];
				const Tensor& up = part.pmUps[i];
				if (!Launch(list, CudaUp, PortCuda::Up(up.width, up.height, d.cin, d.skip < 0 ? 1 : 0, in->padded, skip.padded,
					up.padded, Address(*in), Address(skip), Address(up), CudaUp.warps)))
					return CudaStopped();
				in = &up;
			}

			// The layers before an up layer keep their sign (XeFG's 56280, 35316, 28764), the others are clamped at 0
			const int32_t lo = i == 6 || i == 8 || i == 10 ? -128 : 0;
			const CudaPick& pick = *picks[i];
			if (!Launch(list, pick.spec, PortCuda::Conv(*pick.variant, widths[i], heights[i], in->padded, pm[i].padded,
				Address(*in), Address(part.cudaWeights[i]), Address(part.cudaParams[i]), Address(pm[i]), pick.spec.warps,
				pick.pl, { 0, 0, 0, lo })))
				return CudaStopped();
		}

		const Tensor& last = pm[UNetLayers - 1];
		Use(list, K(PortCudaOut));
		const uint32_t ko[4] = { W, H, last.padded, 0 };
		setConstants(list, 0, 4, ko, 0);
		setUav(list, 1, last.buffer->GetGPUVirtualAddress());
		setTable(list, 2, output);
		dispatch(list, (W + 7) / 8, (H + 7) / 8, 1);
		UavBarrier(list);
		return Result::Done;
	}

	// The captured U-Net, the port's way: XeFG's input texture (R81, half resolution, 16 channels) -> its output
	// texture, the 11 textures between them (read by nothing else) stay unwritten. Mismatch: nothing recorded
	Result RecordUNet(Recording& r)
	{
		ComPtr<ID3D12Device> device;
		if (FAILED(r.list->GetDevice(IID_PPV_ARGS(&device))))
			return Result::Mismatch;
		Prepare(device.Get());

		const auto& c = r.captured;
		const auto input = Descriptor(c[0], Srv, 0), output = Descriptor(c[11], Uav, 0);
		const std::vector<uint32_t>* k[UNetLayers];
		for (uint32_t i = 0; i < UNetLayers; i++)
			if (k[i] = Constants(c[i]); !k[i] || k[i]->size() < 2)
				return Result::Mismatch;
		if (!input.ptr || !output.ptr)
			return Result::Mismatch;

		// Sizes from the input's: pooling halves (rounding up), up layers take their skip's; XeFG's constants hold each
		// layer's input size for the pooling ones and the output size for the others
		const uint32_t W = (*k[0])[0], H = (*k[0])[1];
		const int sizeClass = UNetSizeClass(W, H);
		const bool dot = r.path == Path::DotProduct;
		const auto& variants = UNetVariants()[sizeClass];
		const auto& dots = PortUNetDotLayers[port.dotTable][sizeClass];
		// A layer's kernel, and whether it computes the up layer's input itself
		const auto dotsOf = [&](uint32_t i) -> const PortUNetDotVariant&
			{
				const auto& tuned = PortUNetDotRdna2Layers[sizeClass][i];
				return Tuned(2, i, tuned.blob) ? tuned : dots[i];
			};
		const auto blobOf = [&](uint32_t i)
			{ return dot ? Blob{ dotsOf(i).blob, dotsOf(i).size } : Blob{ variants[i].blob, variants[i].size }; };
		const auto fused = [&](uint32_t i) { return dot ? dotsOf(i).fused : variants[i].fused; };
		auto& part = port.unet;
		auto& t = part.tensors;
		uint32_t widths[UNetLayers], heights[UNetLayers];
		uint32_t w = W, h = H;
		bool cropped = false;
		for (uint32_t i = 0; i < UNetLayers; i++)
		{
			const auto& d = UNetDefs[i];
			if (d.kind == UNetKind::Pool && ((*k[i])[0] != w || (*k[i])[1] != h))
				return Result::Mismatch;
			if (d.kind == UNetKind::Pool)
				w = (w + 1) / 2, h = (h + 1) / 2;
			else if (d.kind == UNetKind::Up)
			{
				// Model 16's layers down have rounded up sizes, those after them the image's: a corner of what they add
				w = (*k[i])[0], h = (*k[i])[1];
				const uint32_t skipW = d.skip < 0 ? W : widths[d.skip], skipH = d.skip < 0 ? H : heights[d.skip];
				if (w > skipW || h > skipH || (w + 1) / 2 > widths[i - 1] || (h + 1) / 2 > heights[i - 1])
					return Result::Mismatch;
				cropped |= w != skipW || h != skipH;
			}
			if (d.kind != UNetKind::Pool && ((*k[i])[0] != w || (*k[i])[1] != h))
				return Result::Mismatch;
			widths[i] = w, heights[i] = h;
		}

		if (r.path == Path::Cuda && cropped)
			return Result::Mismatch;
		if (r.path == Path::Cuda)
			return RecordCudaUNet(r, device.Get(), c, input, output, W, H, widths, heights, sizeClass);

		if (port.rdna4 < 0)
			port.rdna4 = IsRdna4(device.Get());
		const bool quads = QuadUps(port.rdna4 != 0);
		const Blob upKernel = quads ? B(PortUNetUpQuadCoop) : B(PortUNetUpCoop);
		const Blob upTexKernel = quads ? B(PortUNetUpTexQuadCoop) : B(PortUNetUpTexCoop);
		std::vector<Blob> wanted = { B(PortRepackUNet), B(PortRepackUNetParams), upKernel, upTexKernel };
		for (uint32_t i = 0; i < UNetLayers; i++)
			wanted.push_back(blobOf(i));
		if (const Result ready = Ready(device.Get(), wanted, PartNames[2]); ready != Result::Done)
			return ready;
		if (!EnsureMagic())
			return Result::NoMemory;

		// Longer than a test takes to come back to a set that needs them
		constexpr uint32_t IdleEvaluations = 2000;
		for (uint32_t i = 0; i < UNetLayers; i++)
		{
			const auto& d = UNetDefs[i];
			if (d.kind == UNetKind::Up)
			{
				// The set's conv may make its input itself, the present one can be recorded for the comparison
				const Kernels with(r.kernels);
				const bool own = fused(i) || (!port.sets.checking && recorded == KernelSet::Fewer && ProductLayer(i));
				part.idle[i] = own ? part.idle[i] + 1 : 0;
				if (part.idle[i] > IdleEvaluations)
					Retire(part.ups[i].buffer);
				if (!own && !EnsureTensor(part.ups[i], widths[i], heights[i], d.cin, 4))
					return Result::NoMemory;
			}
			if (i < UNetLayers - 1 && !EnsureTensor(t[i], widths[i], heights[i], d.cout, 4))
				return Result::NoMemory;
		}

		auto list = r.list;
		if (!part.repacked)
			if (const Result repacked = RepackUNet(list, c); repacked != Result::Done)
				return repacked;

		if (!part.logged)
		{
			part.logged = true;
			Log::Info("Network port ({}): fusion U-Net {}x{} on the port's kernels",
				PathName(r.path), W, H);
		}

		SettleUNet(list, device.Get(), sizeClass);
		UavBarrier(list);

		const auto run = [&](KernelSet set)
			{
				const Kernels with(set);
				for (uint32_t i = 0; i < UNetLayers; i++)
				{
					const auto& d = UNetDefs[i];
					const auto& v = variants[i];
					const auto* fewer = recorded == KernelSet::Fewer ? ProductLayer(i) : nullptr; // makes an up layer's input itself
					const bool ownUp = d.kind == UNetKind::Up && (fused(i) || fewer);
					const Tensor* in = i > 0 ? &t[i - 1] : nullptr;
					const Tensor* skip = d.kind == UNetKind::Up && d.skip >= 0 ? &t[d.skip] : nullptr;

					if (d.kind == UNetKind::Up && !ownUp)
					{
						// skip + upsampled previous output -> the conv's input
						const Tensor& up = part.ups[i];
						const uint8_t* const packed = skip ? PortUNetUpPacked : PortUNetUpTexPacked;
						const uint8_t* const upBlob = !quads && Tuned(2, i, packed) ? packed : (skip ? upKernel : upTexKernel).data;
						Use(list, K(upBlob));
						const uint32_t ku[12] = { up.width, up.height, up.padded, up.rows, in->padded, in->rows,
							skip ? skip->padded : 0, skip ? skip->rows : 0, 0, 0, 0, 0 };
						setConstants(list, 0, 12, ku, 0);
						setUav(list, 1, in->buffer->GetGPUVirtualAddress());
						setUav(list, 2, (skip ? skip : in)->buffer->GetGPUVirtualAddress());
						setUav(list, 3, up.buffer->GetGPUVirtualAddress());
						if (!skip)
							setTable(list, 4, input);
						// A thread per pixel, or per low-res one
						const uint32_t threads = quads ? (up.width + 1) / 2 * ((up.height + 1) / 2) : up.width * up.height;
						dispatch(list, (threads + 63) / 64, d.cin / 16, 1);
						UavBarrier(list);
						RanKernel(upBlob);
						in = &up;
					}

					// Conv positions in units of MT x 16 pixels of a row, or (pooling, fused up) 16 pixels x MT rows; the dot
					// product kernels have no units
					const bool pool = d.kind == UNetKind::Pool, vertical = pool || fused(i);
					const uint32_t outW = widths[i], outH = heights[i];
					const uint32_t convW = pool ? 2 * outW : outW, convH = pool ? 2 * outH : outH;
					const uint32_t tilesX = (convW + 15) / 16;
					const uint32_t unitsX = dot ? 0 : vertical ? tilesX : (tilesX + v.MT - 1) / v.MT;
					const uint32_t unitsY = dot ? 0 : pool ? outH : vertical ? (convH + v.MT - 1) / v.MT : convH;
					const Tensor* out = i < UNetLayers - 1 ? &t[i] : nullptr;
					const uint32_t kc[12] = { convW, convH, out ? out->padded : 0, unitsX, in ? in->rows : 0, in ? in->padded : 0,
						outW, outH, out ? out->rows : 0, unitsY, skip ? skip->padded : 0, skip ? skip->rows : 0 };
					const auto params = fewer ? port.sets.products.params->GetGPUVirtualAddress() + fewer->params : part.params[i]->GetGPUVirtualAddress();
					const auto bind = [&](const uint8_t* blob)
						{
							Use(list, K(blob));
							setConstants(list, 0, 12, kc, 0);
							setUav(list, 1, (in ? in->buffer : port.magic)->GetGPUVirtualAddress());
							setSrv(list, 2, part.weights[i]->GetGPUVirtualAddress());
							setSrv(list, 3, params);
							setSrv(list, 4, params + d.cout * (fewer ? 8 : 4));
							setUav(list, 5, (out ? out->buffer : port.magic)->GetGPUVirtualAddress());
							UINT slot = 6;
							if (i == 0 || (ownUp && !skip))
								setTable(list, slot++, input);
							else if (ownUp)
								setUav(list, slot++, skip->buffer->GetGPUVirtualAddress());
							if (!out)
								setTable(list, slot++, output);
						};
					if (fewer)
					{
						// A kernel for every 16 output channels, side by side: one barrier after all of them
						const auto& l = *std::ranges::find(PortUNetProducts, i, &PortUNetProduct::layer);
						for (const auto& code : fewer->code)
						{
							bind(reinterpret_cast<const uint8_t*>(code.data()));
							dispatch(list, (outW + l.wide - 1) / l.wide, (outH + l.tall - 1) / l.tall, 1);
						}
						ran |= NetworkPort::RanFewer;
					}
					else
					{
						bind(blobOf(i).data);
						if (dot)
							dispatch(list, UNetDotGroups(dotsOf(i), outW, outH), d.cout / (dotsOf(i).OC * dotsOf(i).OSPLIT), 1);
						else
							dispatch(list, (unitsX * unitsY + v.WAVES - 1) / v.WAVES, d.cout / 16 / v.NT, 1);
						RanKernel(blobOf(i).data);
					}
					UavBarrier(list);
				}
				for (uint32_t i = 0; i < UNetLayers && port.sets.checking; i++)
				{
					const bool last = i == UNetLayers - 1;
					HashTensor(list, 2, i, last ? Tensor{ nullptr, widths[i], heights[i], 16 } : t[i], last ? output : D3D12_GPU_DESCRIPTOR_HANDLE{});
				}
			};
		auto& sets = port.sets;
		if (sets.checking)
		{
			const uint32_t before = ran;
			for (const KernelSet set : { KernelSet::Tuned, KernelSet::Fewer })
				if (sets.checking & Bit(set))
					run(set);
			ran = before;
			sets.pending = sets.checking;
			sets.done = DeferredDestroy::currentDone;
		}
		run(r.kernels);
		sets.ran[uint32_t(r.kernels)] += sets.asked != 0;
		return Result::Done;
	}

	void Apply(ID3D12GraphicsCommandList* list, ID3D12RootSignature* rootSignature, ID3D12PipelineState* pso,
		const std::map<UINT, Arg>& args)
	{
		// The pipeline before its root signature. Intel has a second D3D12 driver, igd12umt64.dll, which it loads for a list of
		// games on Battlemage and Panther Lake (Control is one). There, setting a root signature that a CM pipeline was created
		// with reads data of the bound pipeline which only CM pipelines have: after one of the dll's own passes that is a null
		// pointer, and the game is gone
		if (pso)
			setPipelineState(list, pso);
		if (rootSignature)
			setRootSignature(list, rootSignature);
		for (const auto& [i, a] : args)
		{
			switch (a.type)
			{
			case D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE: setTable(list, i, { a.value }); break;
			case D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS:
				setConstants(list, i, UINT(a.constants.size()), a.constants.data(), 0);
				break;
			case D3D12_ROOT_PARAMETER_TYPE_CBV: setCbv(list, i, a.value); break;
			case D3D12_ROOT_PARAMETER_TYPE_SRV: setSrv(list, i, a.value); break;
			case D3D12_ROOT_PARAMETER_TYPE_UAV: setUav(list, i, a.value); break;
			}
		}
	}

	// XeFG's own dispatches as captured, when the port can't take them
	void Replay(Recording& r)
	{
		for (const auto& c : r.captured)
		{
			Apply(r.list, c.rootSignature, c.pso, c.args);
			dispatch(r.list, c.groups[0], c.groups[1], c.groups[2]);
			UavBarrier(r.list);
		}
	}

	// The captured dispatches are a whole part: first, down, 6 convs, head (the head is the last one captured)
	bool IsPart(const std::vector<Capture>& c, Layer first)
	{
		if (c.size() != Layers || c[0].shader->layer != first || c[1].shader->layer != Layer(int(first) + 1))
			return false;
		for (uint32_t i = 2; i < 8; i++)
			if (c[i].shader->layer != Layer(int(first) + 2))
				return false;
		return true;
	}

	// The captured dispatches are the whole U-Net (the last one is its second 35852)
	bool IsUNet(const std::vector<Capture>& c)
	{
		if (c.size() != UNetLayers)
			return false;
		for (uint32_t i = 0; i < UNetLayers; i++)
			if (c[i].shader->layer != (i < 11 ? Layer(int(Layer::UNet0) + i) : Layer::UNet9))
				return false;
		return true;
	}

	// What XeFG recorded of a part that didn't match and every pipeline it created: no entry of the part's first shader's
	// size means the pipelines never reached OnPipeline or are other blobs
	void LogSeen(uint32_t part, const std::vector<Capture>& c)
	{
		// The sizes of the part's first layer, in every set
		std::set<size_t> firsts;
		const Layer first = Layer(part == 0 ? int(Layer::CoarseIn) : part == 1 ? int(Layer::RefineIn) : int(Layer::UNet0));
		for (const auto& k : KnownShaders)
			if (k.layer == first)
				firsts.insert(k.size);

		std::string layers;
		for (const auto& cap : c)
			layers += std::format("{}{}", layers.empty() ? "" : ", ", LayerNames[int(cap.shader->layer)]);

		std::vector<Seen> list;
		{
			std::scoped_lock guard(lock);
			list = seen;
		}

		const auto sameSize = std::ranges::count_if(list, [&](const Seen& s) { return firsts.contains(s.size); });
		Log::Info("Network port: {} captured [{}], XeFG created {} distinct compute pipelines, {} of the first shader's sizes "
			"(size:hash, ? unknown)", PartNames[part], layers, list.size(), sameSize);

		std::string line;
		uint32_t n = 0;
		for (const auto& s : list)
		{
			line += std::format("{}{}:{:016x}{}", line.empty() ? "" : " ", s.size, s.hash, s.known ? "" : "?");
			if (++n % 6 == 0 || n == list.size())
			{
				Log::Info("Network port: pipelines {}", line);
				line.clear();
			}
		}
	}

	// A part that didn't match: its captured dispatches run as XeFG recorded them, from now on its shaders are left alone
	void Fail(Recording& r, uint32_t part)
	{
		Log::Error("Network port: XeFG's {} wasn't as expected ({} dispatches), XeFG's shaders run from now on",
			PartNames[part], r.captured.size());
		LogSeen(part, r.captured);
		r.failures->mismatched |= 1u << part;
		r.without |= 1u << part;
		Replay(r);
		r.captured.clear();
		// XeFG's state as it left it
		Apply(r.list, r.rootSignature, r.pso, r.args);
	}

	// With both flow nets at 0.5 their outputs don't depend on the generated frame: the coarse flow at 1/4 and the
	// refinement's residual at 1/16 are the same for every frame of a pair, and nothing but the nets writes XeFG's two
	// buffers that hold them. So only a pair's first evaluation runs the nets (with what feeds them: the coarse flow's
	// upsamples and the feature warp), the others leave everything from the coarse net's first dispatch up to the flow
	// upsample out and only scale the flows again. This is the pair whose flows the buffers hold
	struct PairFlows
	{
		const void* key = nullptr;
		uint32_t dispatches = 0; // of the flow nets in the first evaluation
	};
	PairFlows pairFlows;

	// XeFG recorded something else than the first evaluation's flow nets: the dispatches left out run after all, as
	// XeFG set them up (with the frame's own time, so its flows aren't scaled either)
	void Unshare(Recording& r)
	{
		Log::Error("Network port: XeFG recorded {} dispatches where the pair's first evaluation had {} for its flow nets, "
			"every generated frame runs them from now on", r.skipped.size(), r.span);
		r.failures->share = true;
		for (const auto& c : r.skipped)
		{
			Apply(r.list, c.rootSignature, c.pso, c.args);
			dispatch(r.list, c.groups[0], c.groups[1], c.groups[2]);
			UavBarrier(r.list);
		}
		r.skipped.clear();
		r.reuse = r.between = false;
		r.time = 0.0f;
		// XeFG's state as it left it
		Apply(r.list, r.rootSignature, r.pso, r.args);
	}

	using D3D12OnVk::HalfFloats;

	// The sharp blend for stem s, by its constants: mapped, it warps by the motion map. grouped: Choice::newPasses
	Blob SharpBlendFor(ID3D12Device* device, bool mapped, bool whole, bool grouped = false)
	{
		const bool half = HalfFloats(device);
		if (grouped && whole)
			return half ? B(SharpBlendMapWholeHalfGrouped) : B(SharpBlendMapWholeGrouped);
		if (grouped)
			return half ? B(SharpBlendMapHalfGrouped) : B(SharpBlendMapGrouped);
		if (!mapped)
			return half ? B(SharpBlendHalf) : B(SharpBlend);
		if (whole)
			return half ? B(SharpBlendMapWholeHalf) : B(SharpBlendMapWhole);
		return half ? B(SharpBlendMapHalf) : B(SharpBlendMap);
	}

	// The one with Cleaner UI, only for whole frames with a motion map
	Blob StillBlendFor(ID3D12Device* device, bool grouped)
	{
		const bool half = HalfFloats(device);
		if (grouped)
			return half ? B(SharpBlendStillHalfGrouped) : B(SharpBlendStillGrouped);
		return half ? B(SharpBlendStillHalf) : B(SharpBlendStill);
	}

	// The two real frames are all of their textures, by the stem's constants
	bool WholeFrames(const std::vector<uint32_t>& s)
	{
		const auto whole = [&s](size_t rect, size_t texel)
			{
				return !s[rect] && !s[rect + 1] && std::abs(std::bit_cast<float>(s[texel]) * float(s[rect + 2]) - 1.0f) < 1e-4f &&
					std::abs(std::bit_cast<float>(s[texel + 1]) * float(s[rect + 3]) - 1.0f) < 1e-4f;
			};
		return whole(0, 42) && whole(4, 44);
	}

	// XeFG's stem by a motion map (shaders/XeFGMotionMap.hlsl), without the textures it stores its four warps in: the sharp
	// blend samples the ones it reads itself. XeFG's own blend couldn't run after it, so only once the sharp one ran after
	// this stem, which says that all it takes is there. Cleaner UI needs it whatever the setting says. Done: r has
	// XeFG's state no more. Else nothing was recorded
	Result RecordStem(Recording& r)
	{
		ComPtr<ID3D12Device> device;
		const auto* s = Constants(r.stem, 6);
		if (!r.stem.shader->map || !r.stem.shader->blended || !s ||
			!(r.stillUi.on || r.motionMap) || s->size() < 51 || FAILED(r.list->GetDevice(IID_PPV_ARGS(&device))))
			return Result::Mismatch;
		Prepare(device.Get());

		const auto value = [s](size_t i) { return std::bit_cast<float>((*s)[i]); };
		const uint32_t width = (*s)[12], height = (*s)[13];
		// The splat has a cell for every motion vector, and the jitter takes no pixel past the map's border
		if (!width || !height || (*s)[16] != width || (*s)[17] != height || !(std::abs(value(22)) < 1.0f) ||
			!(std::abs(value(23)) < 1.0f) || !(value(50) > 0.0f && value(50) < 1.0f))
			return Result::Mismatch;

		const bool whole = WholeFrames(*s);
		Blob map = r.stem.shader->inverted ? B(XeFGMotionMapInverted) : B(XeFGMotionMap);
		Blob stem = whole ? B(XeFGStemMapWhole) : B(XeFGStemMap);
		std::vector<Blob> kernels{ map, stem, SharpBlendFor(device.Get(), true, whole) };

		bool grouped = r.choice.newPasses;
		if (grouped)
		{
			const std::vector<Blob> others{ r.stem.shader->inverted ? B(XeFGMotionMapInvertedGrouped) : B(XeFGMotionMapGrouped),
				whole ? B(XeFGStemMapWholeGrouped) : B(XeFGStemMapGrouped), SharpBlendFor(device.Get(), true, whole, true) };
			const Result ready = Ready(device.Get(), others, GroupedName);
			// While they're created the ones above run if they're there, they aren't created for that
			if (ready == Result::NotReady && !std::ranges::all_of(kernels, [](const Blob& k) { return port.kernels.contains(k.data); }))
				return ready;
			if ((grouped = ready == Result::Done))
				map = others[0], stem = others[1];
		}
		if (!grouped)
			if (const Result ready = Ready(device.Get(), kernels, "motion map"); ready != Result::Done)
				return ready;

		// Cleaner UI, without it until its kernels are there
		bool still = r.stillUi.on && whole;
		if (r.stillUi.first)
			port.stillMade = port.centreMade = false;
		const uint32_t side = NetworkPort::CentreSide((*s)[8], (*s)[9]);
		if (still)
		{
			still = Ready(device.Get(), { B(XeFGStillUi), B(XeFGStillUiKnown), B(XeFGStillUiGrown), B(XeFGPanels), B(XeFGPanelsFound), StillBlendFor(device.Get(), grouped) },
				"Cleaner UI") == Result::Done;
			// Twenty words for each 16x16 pixels, and for the panels eight for each 4x4
			// And the middle square's tiles, six words each, and two images
			const uint64_t size = uint64_t(((*s)[8] + 15) / 16) * (((*s)[9] + 15) / 16) * 20 * 4 +
				uint64_t(((*s)[8] + 3) / 4) * (((*s)[9] + 3) / 4) * 8 * 4 + (uint64_t(side / 8) * (side / 8) * 6 + uint64_t(side) * side * 2) * 4;
			// A new one for another output, smaller too: what was learned stands elsewhere there. New ones are all 0
			if (still && (!port.stillUi || port.stillSize[0] != (*s)[8] || port.stillSize[1] != (*s)[9]))
			{
				Retire(port.stillUi);
				port.stillUi = CreateBuffer(size);
				port.stillSize[0] = (*s)[8], port.stillSize[1] = (*s)[9];
				port.stillMade = port.centreMade = false;
				still = port.stillUi != nullptr;
			}
		}

		constexpr auto Cbv = D3D12_DESCRIPTOR_RANGE_TYPE_CBV;
		const D3D12_GPU_DESCRIPTOR_HANDLE mapInputs[] = { Descriptor(r.stem, Srv, 4), Descriptor(r.stem, Srv, 5),
			Descriptor(r.stem, Srv, 8) };
		const D3D12_GPU_DESCRIPTOR_HANDLE inputs[] = { Descriptor(r.stem, Srv, 0), Descriptor(r.stem, Srv, 2),
			Descriptor(r.stem, Srv, 3), Descriptor(r.stem, Srv, 4), Descriptor(r.stem, Srv, 6), Descriptor(r.stem, Cbv, 2),
			Descriptor(r.stem, Cbv, 3), Descriptor(r.stem, Cbv, 4), Descriptor(r.stem, Uav, 0) };
		const auto missing = [](const auto& d) { return !d.ptr; };
		if (std::ranges::any_of(mapInputs, missing) || std::ranges::any_of(inputs, missing))
			return Result::Mismatch;
		// Four words a cell, two more for its quarters, and one of border on each side
		const uint64_t size = uint64_t(width + 2) * (height + 2) * (r.quarters ? 24 : 16);
		auto constants = *s;
		r.sharperEdge = Plugin::options.sharperEdge;
		constants[49] |= (r.quarters ? 2u : 0u) | (r.sharperEdge ? 4u : 0u);
		if (still)
			constants[49] |= r.stillUi.strength << 8 | (port.stillTurn ^ 1) << 17;
		if (!port.motionMap || port.motionMap->GetDesc().Width < size)
		{
			Retire(port.motionMap);
			port.motionMap = CreateBuffer(size);
			if (!port.motionMap)
				return Result::NoMemory;
		}

		static bool logged = false;
		if (!std::exchange(logged, true))
			Log::Info("Stem: by a motion map of {}x{}, the sharp blend warps the frames itself{}", width, height,
				grouped ? ", with grouped reads" : "");

		Timing::Enter(r.list, Timing::MotionMap);
		Use(r.list, K(map.data));
		setConstants(r.list, 0, 51, constants.data(), 0);
		for (UINT i = 0; i < std::size(mapInputs); i++)
			setTable(r.list, 1 + i, mapInputs[i]);
		setUav(r.list, 1 + UINT(std::size(mapInputs)), port.motionMap->GetGPUVirtualAddress());
		// Groups of 16x16 cells
		dispatch(r.list, (width + 2 + 15) / 16, (height + 2 + 15) / 16, 1);
		if (still && !std::exchange(port.stillMade, true))
		{
			// Beside the map, neither reads the other's
			const D3D12_GPU_DESCRIPTOR_HANDLE stillInputs[] = { Descriptor(r.stem, Srv, 2), Descriptor(r.stem, Srv, 3), Descriptor(r.stem, Srv, 4) };
			Timing::Enter(r.list, Timing::StillUi);
			Use(r.list, K(XeFGStillUi));
			setConstants(r.list, 0, 51, constants.data(), 0);
			for (UINT i = 0; i < std::size(stillInputs); i++)
				setTable(r.list, 1 + i, stillInputs[i]);
			setUav(r.list, 1 + UINT(std::size(stillInputs)), port.stillUi->GetGPUVirtualAddress());
			const uint32_t columns = ((*s)[8] + 15) / 16, rows = ((*s)[9] + 15) / 16;
			dispatch(r.list, (columns + 1) / 2, rows, 1);
			Use(r.list, K(XeFGPanels));
			setConstants(r.list, 0, 51, constants.data(), 0);
			for (UINT i = 0; i < std::size(stillInputs); i++)
				setTable(r.list, 1 + i, stillInputs[i]);
			setUav(r.list, 1 + UINT(std::size(stillInputs)), port.stillUi->GetGPUVirtualAddress());
			dispatch(r.list, (((*s)[8] + 3) / 4 + 15) / 16, (((*s)[9] + 3) / 4 + 7) / 8, 1);
			const auto& centre = r.stillUi.centre;
			const uint32_t square[] = { (*s)[8], (*s)[9], centre.from[0], centre.from[1], side, centre.format };
			if (centre.older && centre.newer && centre.side == side &&
				Ready(device.Get(), { B(XeFGCentre), B(XeFGCentreSums), B(XeFGCentreMoves), B(SharpBlendCentre) }, "Cleaner UI's middle") == Result::Done)
			{
				Use(r.list, K(XeFGCentre));
				setConstants(r.list, 0, UINT(std::size(square)), square, 0);
				setTable(r.list, 1, stillInputs[0]);
				setTable(r.list, 2, stillInputs[1]);
				setSrv(r.list, 3, centre.older->GetGPUVirtualAddress());
				setSrv(r.list, 4, centre.newer->GetGPUVirtualAddress());
				setUav(r.list, 5, port.stillUi->GetGPUVirtualAddress());
				dispatch(r.list, side / 8, side / 8, 1);
				port.centreMade = true;
			}
			const uint32_t known[] = { (*s)[8], (*s)[9], port.stillTurn ^= 1 };
			// The panels' cells are 4x4 pixels, and their passes and these don't read each other's
			const uint32_t panelColumns = ((*s)[8] + 3) / 4, panelRows = ((*s)[9] + 3) / 4;
			for (const uint8_t* kernel : { XeFGStillUiKnown, XeFGStillUiGrown })
			{
				UavBarrier(r.list);
				if (kernel == XeFGStillUiKnown)
				{
					Use(r.list, K(XeFGPanelsFound));
					setConstants(r.list, 0, 3, known, 0);
					setUav(r.list, 1, port.stillUi->GetGPUVirtualAddress());
					dispatch(r.list, (panelColumns + 15) / 16, (panelRows + 7) / 8, 1);
				}
				Use(r.list, K(kernel));
				setConstants(r.list, 0, 3, known, 0);
				setUav(r.list, 1, port.stillUi->GetGPUVirtualAddress());
				dispatch(r.list, (columns + 7) / 8, (rows + 7) / 8, 1);
				// The middle's own two passes, which go by its tiles alone
				if (port.centreMade)
				{
					Use(r.list, K(kernel == XeFGStillUiKnown ? XeFGCentreSums : XeFGCentreMoves));
					setConstants(r.list, 0, UINT(std::size(square)), square, 0);
					setUav(r.list, 1, port.stillUi->GetGPUVirtualAddress());
					dispatch(r.list, (side / 8 + 7) / 8, (side / 8 + 7) / 8, 1);
				}
			}
		}
		UavBarrier(r.list);

		Timing::Enter(r.list, Timing::Stem);
		Use(r.list, K(stem.data));
		setConstants(r.list, 0, 51, constants.data(), 0);
		for (UINT i = 0; i < std::size(inputs); i++)
			setTable(r.list, 1 + i, inputs[i]);
		setUav(r.list, 1 + UINT(std::size(inputs)), port.motionMap->GetGPUVirtualAddress());
		dispatch(r.list, r.stem.groups[0], r.stem.groups[1], r.stem.groups[2]);
		r.grouped = grouped;
		r.still = still;
		if (still)
		{
			ran |= NetworkPort::RanClean;
			Plugin::cleanUiRan = true;
		}
		return Result::Done;
	}

	// The root constants of SharpBlend.hlsl, by the stem's and the blend's (b). separate: the blend for 10-bit outputs
	std::vector<uint32_t> BlendConstants(const Recording& r, const std::vector<uint32_t>* b, bool separate)
	{
		const auto* s = Constants(r.stem, 6);
		const float t = std::bit_cast<float>((*s)[50]);
		std::vector<uint32_t> constants{
			(*b)[12], (*b)[13], (*b)[8], (*b)[9],   // the output's size and base
			(*s)[0], (*s)[1], (*s)[4], (*s)[5],     // the two real frames' bases
			(*s)[2], (*s)[3], (*s)[6], (*s)[7],     // and sizes
			(*s)[42], (*s)[43], (*s)[44], (*s)[45], // 1 / their textures' sizes
			(*s)[12], (*s)[13], (*s)[32], (*s)[33], // the motion vectors' size and base
			(*s)[16], (*s)[17], (*s)[20], (*s)[21], // the splat's size, the vectors' scale to it
			(*s)[26], (*s)[27], (*s)[22], (*s)[23], // a cell in output pixels, their offset
			std::bit_cast<uint32_t>(t / (1.0f - t)), (r.stem.shader->layer == Layer::Stem ? 1u : 0u) | (r.mapped && r.quarters ? 2u : 0u) |
				(r.mapped && r.sharperEdge ? 4u : 0u) |
				(r.still ? r.stillUi.strength << 8 | (r.stillUi.overlay ? 1u << 16 : 0u) : 0u),
			(*b)[0], (*b)[1], (*b)[2], (*b)[3],     // the back buffer's and the UI's base
			(*b)[4], (*b)[5], (*b)[14] };           // the HUD-less color's, the UI mode
		if (r.mapped)
			constants.insert(constants.end(), {
				(*s)[46],                               // the flow's row
				(*s)[36], (*s)[37], (*s)[38], (*s)[39], // its size and the output's that belongs to it
				(*s)[10], (*s)[11],                     // 1 / the output's size
				(*s)[47], (*s)[50] });                  // the flow's scale, the time
		else
			constants.push_back(separate ? 1u : 0u);
		return constants;
	}

	// XeFG's blend as the dll's sharp one (shaders/SharpBlend.hlsl), which warps with the motion vectors again. All but
	// Done: XeFG's has to run. After a mapped stem its kernel is there, whatever failed since
	Result RecordBlend(Recording& r, const Capture& blend)
	{
		ComPtr<ID3D12Device> device;
		if (!r.stem.shader || FAILED(r.list->GetDevice(IID_PPV_ARGS(&device))))
			return Result::Mismatch;
		Prepare(device.Get());

		const auto* s = Constants(r.stem, 6);
		const auto* b = Constants(blend);
		// The blend's word 15 is XeFG's debug lines, which only its own blend draws. After a mapped stem they start with the next frame
		if (!s || !b || s->size() < 51 || b->size() < 16 || ((*b)[15] != 0 && !r.mapped))
			return Result::Mismatch;

		// Only the blend for 10-bit outputs reads its fourth warp from a texture, the other takes it from alphas
		const auto fourth = blend.shader->separate ? Descriptor(blend, Srv, 4) : D3D12_GPU_DESCRIPTOR_HANDLE{};
		if (blend.shader->separate && !fourth.ptr)
			return Result::Mismatch;

		// The stem's inputs, then the blend's, in the order of the shader's registers
		std::vector<D3D12_GPU_DESCRIPTOR_HANDLE> inputs{ Descriptor(r.stem, Srv, 2), Descriptor(r.stem, Srv, 3),
			Descriptor(r.stem, Srv, 4), Descriptor(r.stem, Srv, 6) };
		if (r.mapped)
			inputs.insert(inputs.end(), { Descriptor(blend, Srv, 0), Descriptor(r.stem, Srv, 0) });
		else
			inputs.insert(inputs.end(), { Descriptor(r.stem, Srv, 8), Descriptor(blend, Srv, 0), Descriptor(blend, Srv, 1),
				Descriptor(blend, Srv, 2), Descriptor(blend, Srv, 3) });
		for (UINT i = 5; i <= 10; i++)
			inputs.push_back(Descriptor(blend, Srv, i));
		if (!r.mapped)
			inputs.push_back(fourth.ptr ? fourth : Descriptor(blend, Srv, 3));
		const auto output = Descriptor(blend, Uav, 0);
		if (!output.ptr || std::ranges::any_of(inputs, [](const auto& d) { return !d.ptr; }))
			return Result::Mismatch;

		const float t = std::bit_cast<float>((*s)[50]);
		if (!(t > 0.0f && t < 1.0f))
			return Result::Mismatch;

		// Last: a stem the passes belong to can have the map also where this very kernel is missing, which it doesn't take
		const Blob kernel = r.still ? StillBlendFor(device.Get(), r.grouped)
			: SharpBlendFor(device.Get(), r.mapped, r.mapped && WholeFrames(*s), r.grouped);
		if (const Result ready = Ready(device.Get(), { kernel }, "sharp blend"); ready != Result::Done)
			return ready;

		const auto constants = BlendConstants(r, b, blend.shader->separate);
		static bool logged = false;
		if (!std::exchange(logged, true))
			Log::Info("Sharp blend: {}x{}, motion vectors {}x{}, {} bit floats", constants[0], constants[1], constants[16],
				constants[17], HalfFloats(device.Get()) ? 16 : 32);

		// Cleaner UI's go without the splat's size, see SharpBlend.hlsl
		const auto set = [&r](std::vector<uint32_t> words)
			{
				if (r.still)
					words.erase(words.begin() + 20, words.begin() + 22);
				setConstants(r.list, 0, UINT(words.size()), words.data(), 0);
			};

		Use(r.list, K(kernel.data));
		set(constants);
		for (UINT i = 0; i < inputs.size(); i++)
			setTable(r.list, 1 + i, inputs[i]);
		setTable(r.list, 1 + UINT(inputs.size()), output);
		if (r.mapped)
			setUav(r.list, 2 + UINT(inputs.size()), port.motionMap->GetGPUVirtualAddress());
		if (r.still)
			setUav(r.list, 3 + UINT(inputs.size()), port.stillUi->GetGPUVirtualAddress());
		// 8x8 threads of 2x2 pixels
		dispatch(r.list, (constants[0] + 15) / 16, (constants[1] + 15) / 16, 1);

		// The middle again where there is interface, over what that wrote
		if (r.still && port.centreMade && constants[36] < 2)
		{
			const auto& centre = r.stillUi.centre;
			auto middle = constants;
			middle[30] = centre.from[0];
			middle[31] = centre.from[1];
			middle[32] = centre.side;
			UavBarrier(r.list);
			Use(r.list, K(SharpBlendCentre));
			set(middle);
			for (UINT i = 0; i < inputs.size(); i++)
				setTable(r.list, 1 + i, inputs[i]);
			setTable(r.list, 1 + UINT(inputs.size()), output);
			setUav(r.list, 2 + UINT(inputs.size()), port.motionMap->GetGPUVirtualAddress());
			setUav(r.list, 3 + UINT(inputs.size()), port.stillUi->GetGPUVirtualAddress());
			dispatch(r.list, centre.side / 16, centre.side / 16, 1);
		}

		return Result::Done;
	}

	// True for a dispatch of the flow nets that is left out. In the evaluation that runs them it only counts them
	bool Shared(Recording& r, UINT x, UINT y, UINT z)
	{
		if (!r.pair)
			return false;

		const bool first = r.shader && r.shader->layer == Layer::CoarseIn;
		const bool up = r.shader && r.shader->layer == Layer::FlowUp;

		if (!r.reuse)
		{
			if (r.between && up)
				r.between = false;
			else if (r.between)
				r.span++;
			else if (first && r.span == 0)
				r.between = true, r.span = 1;
			return false;
		}

		if (r.between)
		{
			if (up)
			{
				r.between = false;
				if (r.skipped.size() != r.span)
					Unshare(r);
				r.skipped.clear();
				return false;
			}

			r.skipped.push_back({ r.shader, r.rootSignature, r.pso, r.args, { x, y, z } });
			if (r.skipped.size() > r.span)
				Unshare(r);
			return true;
		}

		if (!first || r.left)
			return false;

		r.between = r.left = true;
		r.skipped.push_back({ r.shader, r.rootSignature, r.pso, r.args, { x, y, z } });
		return true;
	}

	// The time XeFG's flow nets take, as their first layers get it in word 11 of their root constants
	constexpr uint32_t NetTime(float time) { return uint32_t(std::clamp(int(time * 127.0f), 0, 127)); }

	// A time to scale the flows to: the first layer of both flow nets gets 0.5 instead, and the flow upsample the scales
	// from the middle frame's flows to the time's. Just before the dispatch, when the shader and its constants are known
	void Retime(Recording& r)
	{
		if (r.time <= 0.0f || !r.shader)
			return;

		const Layer layer = r.shader->layer;
		const bool net = layer == Layer::CoarseIn || layer == Layer::RefineIn;
		if (!net && (layer != Layer::FlowUp || !r.shader->scales))
			return;

		if (net)
		{
			// Without the upsample that scales, the nets keep the time. Which context's it is isn't known here, so it takes all
			std::scoped_lock guard(lock);
			const auto upsample = [](const auto& s) { return s.second.layer == Layer::FlowUp; };
			if (std::ranges::none_of(shaders, upsample) || std::ranges::any_of(shaders, [&](const auto& s)
				{ return upsample(s) && !s.second.scales; }))
				return;
		}

		for (auto& [index, arg] : r.args)
		{
			if (arg.type != D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS)
				continue;

			if (net)
			{
				if (arg.constants.size() != 12 || arg.constants[11] != NetTime(r.time))
					continue;
				arg.constants[11] = NetTime(0.5f);
				r.retimed++;
			}
			else
			{
				// Only flows of nets that ran at 0.5 are the middle frame's
				if (arg.constants.size() != 13 || r.retimed != 2)
					continue;
				const float scales[2] = { 2.0f * r.time, 2.0f * (1.0f - r.time) };
				memcpy(&arg.constants[1], &scales[0], sizeof(float));
				memcpy(&arg.constants[5], &scales[1], sizeof(float));
				r.scaled = true;

				static bool logged = false;
				if (!std::exchange(logged, true))
					Log::Info("Interpolation time: XeFG's flow nets run at 0.5, their flows are scaled to the frame's time");
			}

			setConstants(r.list, index, UINT(arg.constants.size()), arg.constants.data(), 0);
		}
	}

	// The hooks below run for every list of the class, the game's and other mods' too. Unless XeFG records into it
	// they only tail call the original, so hooks behind them see their caller's return address and no frame of the
	// dll's. The recording's work is in functions of its own, which keep the hooks free of anything needing a frame

	ID3D12PipelineState* SetPipelineStateSeen(ID3D12GraphicsCommandList* list,
		ID3D12PipelineState* pso)
	{
		auto r = On(list);
		if (r)
		{
			r->pso = pso;
			r->splat = false;
			std::scoped_lock guard(lock);
			auto it = shaders.find(pso);
			r->shader = it == shaders.end() ? nullptr : &it->second;
		}
		if (ownUpsample)
		{
			std::scoped_lock guard(lock);
			if (const auto it = shaders.find(pso); it != shaders.end() && it->second.own)
			{
				pso = it->second.own.Get();
				if (r)
					r->pso = pso;
			}
		}
		if (padSplat || r)
		{
			std::scoped_lock guard(splatLock);
			for (const auto& splat : splats)
			{
				if (splat.xefg.Get() != pso)
					continue;
				if (r)
				{
					r->splat = true;
					r->canQuarter = padSplat && splat.quarters;
					r->quarters = r->canQuarter && quarterSplat;
				}
				if (padSplat && splat.padded)
				{
					pso = r && r->quarters ? splat.quarters.Get() : splat.padded.Get();
					ran |= NetworkPort::RanSplat;
				}
				break;
			}
		}
		return pso;
	}

	void STDMETHODCALLTYPE HookSetPipelineState(ID3D12GraphicsCommandList* list, ID3D12PipelineState* pso)
	{
		if (On(list) || padSplat || ownUpsample)
			pso = SetPipelineStateSeen(list, pso);
		return setPipelineState(list, pso);
	}

	void RootSignatureSeen(Recording& r, ID3D12RootSignature* rootSignature)
	{
		r.rootSignature = rootSignature;
		r.args.clear();
	}

	void STDMETHODCALLTYPE HookSetRootSignature(ID3D12GraphicsCommandList* list, ID3D12RootSignature* rootSignature)
	{
		if (auto r = On(list))
			RootSignatureSeen(*r, rootSignature);
		return setRootSignature(list, rootSignature);
	}

	void ArgSeen(Recording& r, UINT i, D3D12_ROOT_PARAMETER_TYPE type, uint64_t value)
	{
		r.args[i] = { type, value };
	}

	void STDMETHODCALLTYPE HookSetTable(ID3D12GraphicsCommandList* list, UINT i, D3D12_GPU_DESCRIPTOR_HANDLE handle)
	{
		if (auto r = On(list))
			ArgSeen(*r, i, D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE, handle.ptr);
		return setTable(list, i, handle);
	}

	void ConstantsSeen(Recording& r, UINT i, UINT count, const void* values, UINT offset)
	{
		auto& a = r.args[i];
		a.type = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
		if (a.constants.size() < offset + count)
			a.constants.resize(offset + count);
		memcpy(a.constants.data() + offset, values, count * 4);
	}

	void ConstantSeen(Recording& r, UINT i, UINT value, UINT offset)
	{
		auto& a = r.args[i];
		a.type = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
		if (a.constants.size() <= offset)
			a.constants.resize(offset + 1);
		a.constants[offset] = value;
	}

	void STDMETHODCALLTYPE HookSetConstant(ID3D12GraphicsCommandList* list, UINT i, UINT value, UINT offset)
	{
		if (auto r = On(list))
			ConstantSeen(*r, i, value, offset);
		return setConstant(list, i, value, offset);
	}

	void STDMETHODCALLTYPE HookSetConstants(ID3D12GraphicsCommandList* list, UINT i, UINT count, const void* values,
		UINT offset)
	{
		if (auto r = On(list))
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

	Timing::Pass PassOf(const Recording& r)
	{
		if (r.splat)
			return Timing::Splat;
		if (!r.shader || r.shader->layer == Layer::FlowUp)
			return Timing::Rest;
		const Layer layer = r.shader->layer;
		return layer <= Layer::RefineHead ? Timing::FlowNets : layer < Layer::FlowUp ? Timing::UNet
			: layer == Layer::Blend ? Timing::Blend : Timing::Stem;
	}

	void DispatchSeen(ID3D12GraphicsCommandList* list, Recording* r, UINT x, UINT y, UINT z)
	{
		if (Shared(*r, x, y, z))
			return;
		Retime(*r);
		// Also for one that is only captured: its part's kernels are recorded at the last one
		Timing::Enter(list, PassOf(*r));

		if (r->sharp && r->shader && r->captured.empty())
		{
			const Layer layer = r->shader->layer;
			if (layer == Layer::Stem || layer == Layer::StemLow)
			{
				r->stem = { r->shader, r->rootSignature, r->pso, r->args, { x, y, z } };
				{
					std::scoped_lock guard(lock);
					r->mapped = RecordStem(*r) == Result::Done;
				}
				quartersUsable = r->mapped && r->canQuarter;
				if (r->mapped)
					ran |= NetworkPort::RanMap | (r->quarters ? NetworkPort::RanQuarters : 0) | (r->grouped ? NetworkPort::RanGrouped : 0);
				if (!r->mapped)
					return dispatch(list, x, y, z);
				// XeFG's state as it left it
				return Apply(list, r->rootSignature, r->pso, r->args);
			}
			else if (layer == Layer::Blend)
			{
				Result result;
				bool lines = false;
				{
					const Capture blend{ r->shader, r->rootSignature, r->pso, r->args, { x, y, z } };
					const auto* words = Constants(blend);
					std::scoped_lock guard(lock);
					lines = words && words->size() > 15 && (*words)[15] != 0;
					result = RecordBlend(*r, blend);
					if (r->stem.shader)
						r->stem.shader->blended = (result == Result::Done || result == Result::Refused) && !lines;
				}
				// XeFG's debug lines are only in its own blend
				if (result == Result::Mismatch && !lines)
				{
					static bool logged = false;
					if (!std::exchange(logged, true))
						Log::Warn("Sharp blend: XeFG's passes weren't as expected, XeFG's own blend runs");
				}
				if (result != Result::Done)
					dispatch(list, x, y, z);
				else
				{
					Apply(list, r->rootSignature, r->pso, r->args);
					ran |= NetworkPort::RanSharp;
				}
				r->blended = true;
				return;
			}
		}

		if (r->path == Path::None)
			return dispatch(list, x, y, z);

		// A dispatch that isn't of the part being captured: the part is incomplete and must run before it
		if (!r->captured.empty() &&
			(!r->shader || PartOf(r->shader->layer) != PartOf(r->captured.front().shader->layer)))
			Fail(*r, PartOf(r->captured.front().shader->layer));

		if (!r->shader || r->shader->layer >= Layer::FlowUp || (r->without & 1u << PartOf(r->shader->layer)) ||
			!Ports(r->path, PartOf(r->shader->layer)))
			return dispatch(list, x, y, z);

		r->captured.push_back({ r->shader, r->rootSignature, r->pso, r->args, { x, y, z } });
		// The last dispatch of a part: a head, or the U-Net's second 35852
		const Layer layer = r->shader->layer;
		const bool unet = layer == Layer::UNet9 && r->captured.size() == UNetLayers;
		if (layer != Layer::CoarseHead && layer != Layer::RefineHead && !unet)
			return;

		auto result = Result::Mismatch;
		const uint32_t bit = 1u << PartOf(layer);
		{
			std::scoped_lock guard(lock);
			result = layer == Layer::CoarseHead ? IsPart(r->captured, Layer::CoarseIn) ? RecordCoarse(*r) : Result::Mismatch :
				layer == Layer::RefineHead ? IsPart(r->captured, Layer::RefineIn) ? RecordRefine(*r) : Result::Mismatch :
				IsUNet(r->captured) ? RecordUNet(*r) : Result::Mismatch;
			port.starved = result == Result::NoMemory ? port.starved | bit : port.starved & ~bit;
		}

		partPorted[PartOf(layer)] = result == Result::Done;
		if (result == Result::Mismatch)
		{
			Fail(*r, PartOf(layer));
			return;
		}
		if (result != Result::Done)
		{
			// XeFG's own shaders run meanwhile, or until its next context
			Replay(*r);
			if (result == Result::Refused)
				r->failures->refused |= bit;
		}

		r->captured.clear();
		// XeFG's state as it left it
		Apply(list, r->rootSignature, r->pso, r->args);
	}

	void STDMETHODCALLTYPE HookDispatch(ID3D12GraphicsCommandList* list, UINT x, UINT y, UINT z)
	{
		if (auto r = On(list))
			return DispatchSeen(list, r, x, y, z);
		return dispatch(list, x, y, z);
	}

	void Hook(ID3D12GraphicsCommandList* list)
	{
		static const VtableHooks::Class<Methods>::Hooks hooks{
			{ "SetPipelineState", reinterpret_cast<void*>(&HookSetPipelineState) }, { "SetComputeRootSignature", reinterpret_cast<void*>(&HookSetRootSignature) },
			{ "SetComputeRootDescriptorTable", reinterpret_cast<void*>(&HookSetTable) }, { "SetComputeRoot32BitConstant", reinterpret_cast<void*>(&HookSetConstant) },
			{ "SetComputeRoot32BitConstants", reinterpret_cast<void*>(&HookSetConstants) }, { "SetComputeRootConstantBufferView", reinterpret_cast<void*>(&HookSetCbv) },
			{ "SetComputeRootShaderResourceView", reinterpret_cast<void*>(&HookSetSrv) }, { "SetComputeRootUnorderedAccessView", reinterpret_cast<void*>(&HookSetUav) },
			{ "Dispatch", reinterpret_cast<void*>(&HookDispatch) },
		};
		lists.Hook(list, D3D12Vtables::GraphicsCommandListMethods, hooks);
	}

	// 0 in an environment variable of the dll's turns something off for good
	bool TurnedOff(const char* variable, const char* what)
	{
		const bool zero = Settings::Off(variable);
		if (zero)
			Log::Info("{} (DLSSG_TO_XEFG_{}=0)", what, variable);
		return zero;
	}

	bool OwnFlowTime()
	{
		static const bool own = TurnedOff("FLOW_TIME", "Interpolation time: XeFG's flow nets get the frame's time");
		return own;
	}

	// Until End, XeFG's splat on list is the dll's
	void PadSplat(ID3D12GraphicsCommandList* list)
	{
		static const bool own = TurnedOff("PADDED_SPLAT", "Half-res motion vectors: XeFG's own splat");
		if (own || !list)
			return;

		Hook(list);
		padSplat = true;
	}

	// Until End, XeFG's flow upsample on list is its own shader. Its pipeline is created at the first call
	void OwnUpsample(ID3D12GraphicsCommandList* list)
	{
		if (!list)
			return;

		Hook(list);
		ownUpsample = true;

		std::scoped_lock guard(lock);
		for (auto& [pso, shader] : shaders)
		{
			// The device XeFG's was created on: another context can be on another one
			ComPtr<ID3D12Device> device;
			if (shader.own || shader.code.empty() || FAILED(shader.pso->GetDevice(IID_PPV_ARGS(&device))))
				continue;
			const D3D12_COMPUTE_PIPELINE_STATE_DESC desc{ shader.rootSignature.Get(), { shader.code.data(), shader.code.size() } };
			creatingKernel = true;
			if (FAILED(device->CreateComputePipelineState(&desc, IID_PPV_ARGS(&shader.own))))
				Log::Warn("Flow upsample: XeFG's own pipeline couldn't be created, the dll's stays");
			creatingKernel = false;
			shader.code.clear();
		}
	}

	// Pairs XeFG released its pipeline of (only this list holds it): XeFG's previous contexts'
	void DropSplats()
	{
		std::scoped_lock guard(splatLock);
		std::erase_if(splats, [](const Splat& s) { s.xefg->AddRef(); return s.xefg->Release() == 1; });
	}

	// The same of the shaders, with lock held
	void DropShaders()
	{
		for (auto it = shaders.begin(); it != shaders.end();)
		{
			it->second.pso->AddRef();
			it = it->second.pso->Release() == 1 ? shaders.erase(it) : std::next(it);
		}
	}
} // namespace

void NetworkPort::OnPipeline(ID3D12PipelineState* pso, ID3D12RootSignature* xefgRootSignature, const void* blob, size_t size,
	bool replaced)
{
	if (!pso || !blob || creatingKernel)
		return;

	const uint64_t hash = Fnv(blob, size);

	for (const auto& known : SplatShaders)
	{
		if (known.size != size || known.hash != hash)
			continue;

		ComPtr<ID3D12Device> device;
		if (FAILED(pso->GetDevice(IID_PPV_ARGS(&device))))
			return;

		Splat splat{ pso };

		// It runs under the root signature XeFG sets, which has to be the very one it's created with. The one in XeFG's shader
		// can be another: ReShade addons like RenoDX add parameters to those created through ReShade's device
		D3D12_COMPUTE_PIPELINE_STATE_DESC desc{ xefgRootSignature, { known.padded.data(), known.padded.size() } };
		creatingKernel = true;
		const bool padded = xefgRootSignature && SUCCEEDED(device->CreateComputePipelineState(&desc, IID_PPV_ARGS(&splat.padded)));
		creatingKernel = false;

		if (!padded)
			Log::Warn("Padded motion vector splat: the pipeline couldn't be created, XeFG's own is used");

		if (padded && !known.quarters.empty())
		{
			desc.CS = { known.quarters.data(), known.quarters.size() };
			creatingKernel = true;
			if (FAILED(device->CreateComputePipelineState(&desc, IID_PPV_ARGS(&splat.quarters))))
				Log::Warn("Padded motion vector splat: the pipeline for quarters couldn't be created");
			creatingKernel = false;
		}

		std::scoped_lock guard(splatLock);
		splats.push_back(std::move(splat));
		return;
	}

	if (off)
		return;
	const Known* known = nullptr;
	for (const auto& k : KnownShaders)
		if (k.size == size && !known && hash == k.hash)
			known = &k;

	{
		std::scoped_lock guard(lock);
		if (seen.size() < MaxSeen && !std::ranges::any_of(seen, [&](const Seen& s) { return s.size == size && s.hash == hash; }))
			seen.push_back({ size, hash, known != nullptr });
	}

	if (!known)
		return;

	// The sizes are only those of blends and stems for 10-bit outputs
	Shader shader{ known->layer, known->clamp, {}, size == 6108 || size == 38888 || size == 42068, pso };
	ComPtr<ID3D12VersionedRootSignatureDeserializer> deserializer;
	const D3D12_VERSIONED_ROOT_SIGNATURE_DESC* desc = nullptr;
	if (FAILED(D3D12CreateVersionedRootSignatureDeserializer(blob, size, IID_PPV_ARGS(&deserializer))) ||
		FAILED(deserializer->GetRootSignatureDescAtVersion(D3D_ROOT_SIGNATURE_VERSION_1_1, &desc)))
		return;

	for (UINT i = 0; i < desc->Desc_1_1.NumParameters; i++)
	{
		const auto& rp = desc->Desc_1_1.pParameters[i];
		Param param{ rp.ParameterType };
		if (rp.ParameterType == D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE)
		{
			UINT offset = 0;
			for (UINT k = 0; k < rp.DescriptorTable.NumDescriptorRanges; k++)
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
			param.reg = rp.Constants.ShaderRegister, param.space = rp.Constants.RegisterSpace;
		else
			param.reg = rp.Descriptor.ShaderRegister, param.space = rp.Descriptor.RegisterSpace;
		shader.params.push_back(std::move(param));
	}

	for (const auto& stem : StemShaders)
		if (stem.size == size && stem.hash == hash)
		{
			shader.map = true;
			shader.inverted = stem.inverted;
		}

	if (shader.layer == Layer::FlowUp && replaced)
	{
		shader.scales = true;
		shader.code.assign(static_cast<const uint8_t*>(blob), static_cast<const uint8_t*>(blob) + size);
		shader.rootSignature = xefgRootSignature;
	}

	std::scoped_lock guard(lock);
	shaders[pso] = std::move(shader);
}

void NetworkPort::ContextCreated(ID3D12Device* device)
{
	if (const auto failed = KnownFailures(device))
		failed->refused = 0;
}

void NetworkPort::Shutdown()
{
	std::scoped_lock guard(lock);
	LeaveDevice();
}

void NetworkPort::DropReleased()
{
	DropSplats();
	std::scoped_lock guard(lock);
	DropShaders();
}

void NetworkPort::Release(ID3D12Device* device)
{
	{
		// Their Vulkan objects can't outlive the device, whatever else keeps the pipelines alive. Not only when the port
		// ran on it: the splats are kept without it too
		std::scoped_lock guard(splatLock);
		std::erase_if(splats, [device](const Splat& s)
			{
				ComPtr<ID3D12Device> owner;
				return SUCCEEDED(s.xefg->GetDevice(IID_PPV_ARGS(&owner))) && owner.Get() == device;
			});
	}

	{
		std::scoped_lock guard(lock);
		std::erase_if(shaders, [device](const auto& s)
			{
				ComPtr<ID3D12Device> owner;
				return SUCCEEDED(s.second.pso->GetDevice(IID_PPV_ARGS(&owner))) && owner.Get() == device;
			});
		if (port.device == device)
		{
			port = Port{};
			generation++;
		}

		// What DeferredDestroy still has of it, too
		for (const auto& entry : retired)
			if (const auto r = entry.lock(); r && r->device == device)
			{
				r->buffer.Reset();
				r->port.reset();
			}
	}
	ForgetFailures(device);

	// Its kernels still queued, from before the port moved to another device as well, and the one the worker may be creating
	std::unique_lock guard(queue.mutex);
	Unqueue([device](const Job& job) { return job.device.Get() == device; });
	queue.idle.wait(guard, [device] { return queue.busy != device; });
}

uint32_t NetworkPort::SubgroupSize(const void* blob)
{
	for (const auto& table : PortDotConvs)
		for (const auto& kind : table)
			for (const auto& conv : kind)
				if (conv.blob == blob)
					return conv.LANES;
	for (const auto& kind : PortDotRdna2Convs)
		for (const auto& conv : kind)
			if (conv.blob == blob)
				return conv.LANES;
	for (const auto& sizeClass : PortUNetDotRdna2Layers)
		for (const auto& layer : sizeClass)
			if (layer.blob == blob)
				return layer.LANES;
	for (const auto& table : PortUNetDotLayers)
		for (const auto& sizeClass : table)
			for (const auto& layer : sizeClass)
				if (layer.blob == blob)
					return layer.LANES;
	return 32;
}

bool NetworkPort::HasKernelSets(ID3D12Device* device, Path path)
{
	if (path != Path::DotProduct || D3D12OnVk::DotSubgroupSize(device) != 32)
		return false;
	const uint32_t ids = D3D12OnVk::PciIds(device);
	// Two of the kernels calculate in 16-bit integers
	return ids >> 16 == D3D12OnVk::Amd && WaveMatrix::IsRdna2(ids & 0xFFFF) && D3D12OnVk::ShortIntegers(device);
}

NetworkPort::KernelSet NetworkPort::DefaultKernels(ID3D12Device* device)
{
	thread_local std::pair<ID3D12Device*, bool> known{};
	if (known.first != device)
		known = { device, HasKernelSets(device, Path::DotProduct) };
	return known.second ? KernelSet::Fewer : KernelSet::Present;
}

bool NetworkPort::KernelSetsSettled()
{
	std::scoped_lock guard(lock);
	const auto& s = port.sets;
	return !s.asked || s.off || s.ready;
}

std::string NetworkPort::KernelSetsCheck()
{
	std::scoped_lock guard(lock);
	const auto& s = port.sets;
	if (!s.asked)
		return {};
	std::string text = s.off ? "none" : !s.ready ? "not through" : std::format("{} layers alike, {} frames", s.layers, Comparisons);
	for (const auto& note : s.notes)
		text += "; present kernel for " + note;
	return text;
}

void NetworkPort::EndTrials() { trialsEnded = true; }

void NetworkPort::Lost(ID3D12Device* device, const char* what)
{
	const auto failed = FailuresOf(device);
	std::scoped_lock guard(lock);
	failed->lost.insert(what);
}

std::string NetworkPort::NotCreated(ID3D12Device* device)
{
	const auto failed = KnownFailures(device);
	std::scoped_lock guard(lock);
	std::string text;
	for (const auto& what : failed ? failed->lost : std::set<std::string>())
		text += (text.empty() ? "" : ", ") + what;
	return text;
}

bool NetworkPort::MatricesFailed(ID3D12Device* device)
{
	const auto failed = KnownFailures(device);
	return failed && failed->matrices;
}

bool NetworkPort::CudaFailed(ID3D12Device* device)
{
	const auto failed = KnownFailures(device);
	return failed && failed->cuda;
}

uint32_t NetworkPort::PortedParts()
{
	uint32_t count = 0;
	for (const auto& ported : partPorted)
		count += ported;
	return count;
}

NetworkPort::KernelProgress NetworkPort::Progress()
{
	const uint32_t total = queue.total, done = (std::min)(uint32_t(queue.done), total);
	return { done, total };
}

std::span<const uint8_t> NetworkPort::Replacement(ID3D12Device* device, const void* blob, size_t size)
{
	if (!blob || std::ranges::none_of(KnownShaders, [&](const Known& k)
		{ return k.layer == Layer::FlowUp && k.size == size && Fnv(blob, size) == k.hash; }))
		return {};
	if (const auto failed = KnownFailures(device); failed && failed->upsample)
		return {};

	static std::atomic_bool failedOnce = false;
	if (FailOnPurpose("upsample") && !failedOnce.exchange(true))
	{
		ReplacementFailed(device, "made to fail");
		return {};
	}
	return XeFGFlowUp;
}

void NetworkPort::ReplacementFailed(ID3D12Device* device, const char* why)
{
	Log::Warn("Flow upsample: {}, using XeFG's shader on this device", why);
	FailuresOf(device)->upsample = true;
}

void NetworkPort::Begin(ID3D12GraphicsCommandList* list, Path path, float time, Pair pair, bool paddedSplat, bool sharp,
	bool motionMap, bool quarters, bool xefgUpsample, StillUi stillUi, Choice choice, uint32_t ofModel)
{
	ran = 0;
	for (uint32_t part = 0; part < Parts; part++)
		if (!Ports(path, part))
			partPorted[part] = false;

	if (paddedSplat)
		PadSplat(list);
	quarterSplat = quarters;
	DropSplats();

	{
		// Whatever this evaluation turns out to record, a pair's first one ends the flows of the pair before
		std::scoped_lock guard(lock);
		DropShaders();
		if (pair.first || !pair.key)
		{
			pairFlows = {};
			if (trialsEnded.exchange(false) && port.device)
				FreeTrials();
		}
	}

	if (xefgUpsample)
		OwnUpsample(list);

	static const bool disabled = TurnedOff("PORT", "Network port: off");

	if (disabled)
		path = Path::None;
	if (OwnFlowTime())
		time = 0.0f;

	if (off || (path == Path::None && time <= 0.0f && !sharp) || !list)
		return;

	Hook(list);
	ComPtr<ID3D12Device> device;
	if (off || FAILED(list->GetDevice(IID_PPV_ARGS(&device))))
		return;
	const auto failed = FailuresOf(device.Get());

	// Before XeFG sets anything on the list: the self-test leaves its own pipeline and root signature there
	if (path == Path::CooperativeMatrix && !MatricesTested(list))
		path = Path::None;
	// The same for the CUDA kernels' self-test, whose launches leave nothing on the list
	if (path == Path::Cuda && !CudaTested(list))
		path = Path::None;
	if (path == Path::None)
		for (auto& ported : partPorted)
			ported = false;
	if (path == Path::None && time <= 0.0f && !sharp)
		return;

	auto& r = current;
	r = Recording{ list, path, time };
	r.failures = failed;
	r.sharp = sharp;
	r.motionMap = motionMap;
	r.stillUi = stillUi;
	r.choice = choice;
	Plugin::cleanUiRan = false;
	recording = &r;

	std::scoped_lock guard(lock);
	if (path == Path::DotProduct && port.device == device.Get())
		r.kernels = BeginSets(choice, pair.first || !pair.key);
	model = ofModel;
	// Model 16 has flow nets of its own, which have no kernels here
	constexpr uint32_t FlowNets = 1u << 0 | 1u << 1;
	if (model != 18)
		for (uint32_t part = 0; part < Parts; part++)
			if (FlowNets & 1u << part)
				partPorted[part] = false;
	r.without = (model != 18 ? FlowNets : 0) | failed->mismatched | failed->refused | (port.device == device.Get() && WaitsForMemory() ? port.starved : 0);
	if (time > 0.0f && !failed->share)
	{
		r.pair = pair.key;
		// The buffers hold flows of nets that ran at 0.5, which is what the flow upsample scales
		if (!pair.first && pair.key && pairFlows.key == pair.key && pairFlows.dispatches)
			r.reuse = true, r.retimed = 2, r.span = pairFlows.dispatches;
	}
}

bool NetworkPort::QuartersUsable() { return quartersUsable; }

bool NetworkPort::NewPasses(ID3D12Device* device)
{
	thread_local std::pair<ID3D12Device*, bool> known{};
	if (known.first != device)
	{
		const uint32_t ids = D3D12OnVk::PciIds(device), id = ids & 0xFFFF;
		known = { device, (ids >> 16 == D3D12OnVk::Amd && (WaveMatrix::IsRdna2(id) || IsRdna3(id) || IsRdna4(device))) ||
			(ids >> 16 == D3D12OnVk::Nvidia && IsRtx50(id)) };
	}
	return known.second;
}

uint32_t NetworkPort::End()
{
	padSplat = quarterSplat = ownUpsample = false;

	if (recording)
	{
		if (recording->scaled)
			ran |= RanScaled;
		if (recording->left)
			ran |= RanShared;
	}

	if (recording && recording->pair)
	{
		auto& r = *recording;
		// XeFG never got to the flow upsample
		if (r.reuse && r.between)
			Unshare(r);

		std::scoped_lock guard(lock);
		if (!r.reuse && !r.between && r.span && r.retimed == 2 && r.scaled && !r.failures->share)
			pairFlows = { r.pair, r.span };
		else if (!r.left)
			pairFlows = {};
	}

	// An evaluation XeFG records nothing in, after a cut for one, has no stem either
	if (recording && recording->sharp && recording->stem.shader && !recording->blended)
	{
		static bool logged = false;
		if (!std::exchange(logged, true))
			Log::Warn("Sharp blend: XeFG's blend isn't one it knows, XeFG's own runs");
	}

	if (recording && !recording->captured.empty())
	{
		// XeFG stopped in the middle of a ported part: that part is XeFG's from here on, the others stay
		Log::Error("Network port: {} of XeFG's dispatches left over, recording them", recording->captured.size());
		recording->failures->mismatched |= 1u << PartOf(recording->captured.front().shader->layer);
		partPorted[PartOf(recording->captured.front().shader->layer)] = false;
		Replay(*recording);
		Apply(recording->list, recording->rootSignature, recording->pso, recording->args);
	}

	for (uint32_t part = 0; recording && recording->path != Path::None && part < Parts; part++)
		if (partPorted[part])
			ran |= RanPart << part;

	recording = nullptr;
	return ran;
}
