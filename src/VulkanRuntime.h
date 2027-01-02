// The Vulkan runtime built into this dll, what the NVSDK_NGX_VULKAN_* exports run on.
//
// XeFG only has a D3D12 API. This dll gives it one on a game's VkDevice the way MFG-Unlocker (MFGUnlocker.asi) does: a
// small D3D12-on-Vulkan layer (src/vulkan/xvk_*.cpp, MFG-Unlocker's own code) that runs XeFG's programs as the SPIR-V
// models of xefg_mfg_programs\vulkan (src/VulkanPrograms.h), and hooks that give the game's Vulkan device what those
// programs need when it is created (src/vulkan/VulkanHost.cpp). MFGUnlocker.asi isn't needed.
//
// It needs the Vulkan headers to build. A build without them has no runtime (Built() is false) and the exports fall
// back to the provider table of an MFGUnlocker.asi loaded in the game, if there is one (src/VulkanProvider.h).
//
// Nothing here includes Vulkan or Windows, the menu and the exports use it as it is.
#pragma once

#include "HudTierPolicy.h"
#include "VulkanProvider.h"

#include <cstdint>
#include <string>

struct ID3D12Device;
namespace xemfg_ssgi::route { struct Vulkan; }

namespace VulkanRuntime
{
	// This build carries the runtime
	bool Built();

	// It translates XeFG's shaders by itself where xefg_mfg_programs\vulkan has none (src/vulkan/DxilSpirv.h)
	bool TranslatesShaders();

	// The provider table of the runtime, null when it isn't built. The same shape as MFG-Unlocker's, so the exports
	// call either the same way
	const VulkanProvider::Api* Table();

	// Hooks the Vulkan loader, now when vulkan-1.dll is loaded and else as soon as it is. The game's VkInstance and
	// VkDevice must be created after this for the runtime to use them, so it is called when this dll starts running
	// (InitializeASI, OptiPluginInit) and again by NVSDK_NGX_VULKAN_Init, which is too late for a game that already has
	// its device but says so in the log. Safe to call more than once, not from DllMain
	void Start(const char* caller);

	// The hooks only pass the game's calls on while they are off. On by default; XEFG_VULKAN_HOOKS=0 in the
	// environment or VulkanHooks=0 in OptiScaler.ini turn them off
	void SetHooksEnabled(bool enabled);

	// Marks the tracked Vulkan device as abandoned when its VkInstance is destroyed, so teardown skips
	// calling back into a dead ICD (0% runtime overhead).
	void AbandonInstance(const void* instance) noexcept;

	enum class Hooks
	{
		Off,       // not started, or turned off
		Waiting,   // vulkan-1.dll isn't loaded yet, they go in when it is
		Installed,
		Failed,    // detail says why
	};

	struct Status
	{
		Hooks hooks = Hooks::Off;
		bool enabled = true;
		std::string detail;      // why they are off or failed
		uint32_t instances = 0;  // vkCreateInstance calls the hooks saw
		uint32_t devices = 0;    // vkCreateDevice calls the hooks saw
		uint32_t prepared = 0;   // of those, the devices that got what XeFG needs
		std::string refusal;     // reason code of the last device they turned down, empty when none
	};

	Status GetStatus();

	// The model the runtime runs: "port" (the XMX Port, XeFG's model 16) or "DP4a" (XeFG's stock model 18), empty until
	// the runtime has created XeFG
	std::string ModelName();

	// What became of the tensor-core route (src/vulkan/VulkanTensor.h): on an NVIDIA RTX GPU the CUDA network path runs the
	// ported model's int8 layers as CUDA kernels in the game's command buffers, instead of as SPIR-V programs
	enum class TensorState
	{
		NotAttempted, // no Vulkan device was prepared yet, or its GPU isn't an NVIDIA one (reason says which)
		Active,       // installed: it takes layers while the CUDA path is selected
		Unavailable,  // reason says why, the SPIR-V programs run the layers
		Disabled,     // XEFG_TENSOR_CORES is off in the environment
	};

	struct TensorStatus
	{
		TensorState state = TensorState::NotAttempted;
		std::string reason;       // a VulkanPolicy::DescribeTensor code, empty when it's active
		int major = 0;            // the GPU's CUDA compute capability, 0 when it isn't known
		int minor = 0;
		bool replacing = false;   // it takes layers now: active, the CUDA path selected and the ported model running
		uint64_t launches = 0;    // layers it ran on the tensor cores
		uint64_t fallbacks = 0;   // layers it left to their SPIR-V programs: a shape or a view it can't take
	};

	TensorStatus GetTensorStatus();

	// Anti-Lag 2 is on, but waits until no frames are generated (VulkanPolicy::AmdAntiLagRests)
	bool AntiLagRests() noexcept;

	// What became of the VK_KHR_cooperative_matrix route (src/vulkan/VulkanCoopMat.h): on AMD RDNA3/RDNA4 (WMMA) and
	// Intel Arc/Battlemage (XMX) GPUs, the XMX Port and XMX (native) paths run the ported model's int8 layers as
	// SPV_KHR_cooperative_matrix shaders in the game's command buffers, instead of DP4a SPIR-V programs
	struct CoopMatrixStatus
	{
		TensorState state = TensorState::NotAttempted;
		std::string reason;       // a VulkanPolicy::DescribeCoopMatrix code, empty when it's active
		int tileM = 0;            // the GPU's selected SINT8xSINT8->SINT32 cooperative matrix tile M dimension
		int tileN = 0;            // the GPU's selected SINT8xSINT8->SINT32 cooperative matrix tile N dimension
		int tileK = 0;            // the GPU's selected SINT8xSINT8->SINT32 cooperative matrix tile K dimension
		bool replacing = false;   // it takes layers now: active, the XMX Port / XMX (native) path selected and ported model running
		uint64_t launches = 0;    // layers it ran on the cooperative matrix units
		uint64_t fallbacks = 0;   // layers it left to their DP4a SPIR-V programs
	};

	CoopMatrixStatus GetCoopMatrixStatus();

	// W1: Delta-FG rewritten warp shader status on the active xvk device
	struct DeltaWarpStatus
	{
		bool evaluated = false;
		bool active = false;
		std::string reason;
	};

	DeltaWarpStatus GetDeltaWarpStatus();

	// W1c: OpticalCompose + MotionMap + Quad Composition status on the active xvk device
	struct OpticalComposeStatus
	{
		bool evaluated = false;
		bool active = false;
		std::string reason;
		std::string path;
		std::string compose;
		std::string lastFlush;
		uint64_t committed = 0;
		uint64_t mapCommitted = 0;
		uint64_t flushed = 0;
	};

	OpticalComposeStatus GetOpticalComposeStatus();
	void SetOpticalComposeMeasureSuspended(bool off) noexcept;
	void SetDeltaWarpMeasureSuspended(bool off) noexcept;
	struct SkipWaitsStatus { bool active = false; uint32_t lastAsked = 0; uint32_t lastSkipped = 0; };
	struct FastNetworksStatus { bool active = false; std::string reason = "off_in_menu"; bool others = false; }; // others: a card that isn't RDNA 2
	SkipWaitsStatus GetSkipWaitsStatus() noexcept;
	FastNetworksStatus GetFastNetworksStatus() noexcept;
	void SetSkipWaitsMeasureSuspended(bool off) noexcept;
	void SetFastNetworksMeasureSuspended(bool off) noexcept;
	bool AreFastNetworksReadyForMeasure() noexcept;
	struct ColumnSplatStatus
	{
		bool active = false;
		bool usable = false; // as active, but M1 holding it back doesn't count
		std::string reason = "off";
		uint32_t gridW = 0;
		uint32_t gridH = 0;
		uint64_t splats = 0;
		uint64_t stock = 0;
		uint64_t undone = 0;
		std::string lastUndo;
	};
	ColumnSplatStatus GetColumnSplatStatus();
	void SetColumnSplatMeasureSuspended(bool off) noexcept;
	// Sharper motion and Cleaner UI in OpticalCompose. usable is as active, but M1 holding it back doesn't count
	struct SharpUiStatus
	{
		bool evaluated = false;
		bool sharpUsable = false;
		bool sharpActive = false;
		bool sharpStraight = false; // in the form for AMD's Windows driver
		std::string sharpReason;
		uint64_t sharpFrames = 0;
		bool cleanerUiUsable = false;
		bool cleanerUiActive = false;
		bool cleanerUiRuns = false; // for the menu: a frame or two without it don't count
		HudTier::CleanerUiBy cleanerUiBy = HudTier::CleanerUiBy::Itself;
		std::string cleanerUiReason;
		uint64_t cleanerUiFrames = 0;
	};
	SharpUiStatus GetSharpUiStatus();
	void SetSharpMotionMeasureSuspended(bool off) noexcept;
	void SetCleanerUiMeasureSuspended(bool off) noexcept;
	void SetSharpUiForcedOffForMeasure(bool off) noexcept; // both, while M1 measures what they go in
	bool HasStockWarpFallback() noexcept;
	bool IsXvkDevice(ID3D12Device* device) noexcept;

	// What light and reflections (ssgi/SsgiRoute.h) need of a game's Vulkan device. Null in a build without the runtime
	const xemfg_ssgi::route::Vulkan* ForLight() noexcept;
} // namespace VulkanRuntime
