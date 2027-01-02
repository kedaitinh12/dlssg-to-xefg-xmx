// The Vulkan runtime built into this dll, see VulkanRuntime.h: XeFG on a game's VkDevice.
//
// This is MFG-Unlocker's xess/vulkan/vk_provider.cpp (MIT, Copyright (c) 2026 Michael Robles, see NOTICE.md) ported to
// this repository: XeFG is driven through XeFG.h, the ported model comes from MfgKernels, the model follows the menu's
// network path, and the programs are the ones in xefg_mfg_programs\vulkan (VulkanPrograms.h). The tensor-core route of an
// NVIDIA GPU is in (VulkanTensor.h), selected by the CUDA network path. The cooperative-matrix route of an AMD RDNA3/RDNA4
// or Intel Arc GPU is in (VulkanCoopMat.h), selected by the WMMA, XMX Port and XMX (native) network paths. Left out: its GPU
// timing and its registration as an OptiScaler provider.
//
// Every evaluation records into the VkCommandBuffer the game gives NVSDK_NGX_VULKAN_EvaluateFeature. The game's images
// are copied into images of the layer's own device, XeFG records its dispatches on a D3D12 command list of that device,
// the layer turns them into Vulkan commands in the same command buffer, and the generated frame is copied into the
// game's output. Nothing is submitted here: the game submits its command buffer.
#include "../VulkanRuntime.h"
#include "../PerfOptions.h"
#include "../Timing/FeatureMeasure.h"
#include "../Timing/MfgOutputsPolicy.h"

#include "../FrameGenerator.h"
#include "../FgResetPolicy.h"
#include "../CleanTrails.h"
#include "../CleanTrailsPolicy.h"
#include "../HudByAlpha.h"
#include "../HudGrain.h"
#include "../HudPanels.h"
#include "../LensInputs.h"
#include "../MvEdgeFixPolicy.h"
#include "../CameraRows.h"
#include "../SceneCut.h"
#include "../SkipHint.h"
#include "../StackRoom.h"
#include "../CurvedFrames.h"
#include "../StillShadows.h"
#include "../FineFlow.h"
#include "../GamePause.h"
#include "../LastView.h"
#include "../Log.h"
#include "../MfgKernels.h"
#include "../MfgPort/Cuda/cuda_route.h"
#include "../MfgPort/Dp4aPerformancePolicy.h"
#include "../MfgPort/CrashLatchPolicy.h"
#include "../MfgPort/ExecuteGuard.h"
#include "../MfgPort/OpticalD3d12Policy.h"
#include "../MfgPort/SplatPaddedPolicy.h"
#include "../NGX.h"
#include "../Plugin.h"
#include "../recording/Recording.h"
#include "../ssgi/SsgiRoute.h"
#include "../XeFgEnabler.h"
#include "../VulkanPrograms.h"
#include "../XeFG.h"
#include "FindHudlessVk.h"
#include "VulkanCoopMat.h"
#include "VulkanHost.h"
#include "VulkanInputCopy.h"
#include "VulkanPolicy.h"
#include "VulkanDp4aPolicy.h"
#include "../MfgPort/Dp4aPort.h"
#include "../MfgPort/Wmma/wmma_route.h"
#include "../EvalDiagnosticsPolicy.h"
#include "../HudTierPolicy.h"
#include "VulkanTensor.h"
#include "xvk_extra.h"

#include <dxgi1_4.h>
#include <wrl/client.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <array>
#include <cmath>
#include <atomic>
#include <cstddef>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

// P3: these two release a device's DP4A port and padded splat pairs. Declared here rather than through
// Dp4aNetworkPort.h / wmma_route.h, whose declarations are Windows-only and this file also builds in copy_test.
namespace xefg_dp4a_port { void Release(ID3D12Device* device) noexcept; }
namespace xefg_wmma { void ReleasePaddedSplats(ID3D12Device* device) noexcept; }

namespace
{
	// -1 unset, 0 off, 1 on. Beats the menu and the ini.
	int PerfEnvSwitch(const wchar_t* name) noexcept
	{
		wchar_t buf[16]{};
		const DWORD len = GetEnvironmentVariableW(name, buf, static_cast<DWORD>(std::size(buf)));
		return len > 0u && len < std::size(buf) ? xefg_perf::ParseSwitch(std::wstring_view(buf, len)) : -1;
	}

	// Sharper motion and Cleaner UI, as the menu, the ini or the environment have them. XeFG's context is made again for one that it was
	// made without: their pipelines come with its composition's
	constexpr uint32_t kWantsSharpMotion = 1u, kWantsCleanerUi = 2u;
	int SharpMotionEnv() noexcept
	{
		static const int env = PerfEnvSwitch(L"XEFG_SHARP_MOTION");
		return env;
	}
	// With the driver that gets the usual compositions wrong as well
	bool SharpMotionForced() noexcept { return SharpMotionEnv() == 1 || Plugin::options.sharpMotionOnAmd.load(std::memory_order_relaxed); }
	bool SharpMotionAsked() noexcept
	{
		const int env = SharpMotionEnv();
		return env >= 0 ? env == 1 : Plugin::options.sharpMotion.load(std::memory_order_relaxed);
	}
	// Without Sharper motion where the driver gets it wrong: nothing waits for frames of it then
	uint32_t WantedSharpUi(ID3D12Device* device) noexcept
	{
		const bool sharp = SharpMotionAsked() && xvk::SharperMotionIsRight(device, SharpMotionForced());
		return (sharp ? kWantsSharpMotion : 0u) | (Plugin::CleanerUiMayRun() ? kWantsCleanerUi : 0u);
	}

	// Options that apply without a restart; called for every evaluation.
	void ApplyLivePerfOptions(ID3D12Device* device) noexcept
	{
		static const int skipEnv = PerfEnvSwitch(L"XEFG_SKIP_WAITS");
		xvk::SetSkipWaitsEnabled(device, skipEnv >= 0 ? skipEnv == 1 : Plugin::options.skipWaits.load(std::memory_order_relaxed));
		xvk::SetFastNetworksEnabled(device, Plugin::options.fastNetworks.load(std::memory_order_relaxed));
		static const int colEnv = PerfEnvSwitch(L"XEFG_COLUMN_SPLAT");
		xvk::SetColumnSplatEnabled(device, colEnv >= 0 ? colEnv == 1 : Plugin::options.columnSplat.load(std::memory_order_relaxed));
		xvk::SetSharperMotionEnabled(device, SharpMotionAsked(), SharpMotionForced());
		xvk::SetCleanerUiWanted(device, (WantedSharpUi(device) & kWantsCleanerUi) != 0u);
	}

	using Microsoft::WRL::ComPtr;

	constexpr uint32_t MaxGenerated = VulkanPolicy::MaxGenerated;
	static_assert(MaxGenerated == FrameGenerator::MaxFrames, "the D3D12 and the Vulkan route generate the same 6x");

	// The layout the game's images are in while it evaluates, as MFG-Unlocker reads and writes them
	constexpr VkImageLayout GameLayout = VK_IMAGE_LAYOUT_GENERAL;

	// A call into XeFG that threw
	constexpr xefgd_result_t XeFGThrew = -1000;

	// VulkanPolicy.h spells the formats out so it needs neither header, these are where they are checked
	static_assert(VulkanPolicy::Vk::R8G8B8A8Unorm == static_cast<uint32_t>(VK_FORMAT_R8G8B8A8_UNORM));
	static_assert(VulkanPolicy::Vk::R8G8B8A8Srgb == static_cast<uint32_t>(VK_FORMAT_R8G8B8A8_SRGB));
	static_assert(VulkanPolicy::Vk::B8G8R8A8Unorm == static_cast<uint32_t>(VK_FORMAT_B8G8R8A8_UNORM));
	static_assert(VulkanPolicy::Vk::B8G8R8A8Srgb == static_cast<uint32_t>(VK_FORMAT_B8G8R8A8_SRGB));
	static_assert(VulkanPolicy::Vk::A2B10G10R10UnormPack32 == static_cast<uint32_t>(VK_FORMAT_A2B10G10R10_UNORM_PACK32));
	static_assert(VulkanPolicy::Vk::R16G16Sfloat == static_cast<uint32_t>(VK_FORMAT_R16G16_SFLOAT));
	static_assert(VulkanPolicy::Vk::R16G16B16A16Sfloat == static_cast<uint32_t>(VK_FORMAT_R16G16B16A16_SFLOAT));
	static_assert(VulkanPolicy::Vk::R32G32Sfloat == static_cast<uint32_t>(VK_FORMAT_R32G32_SFLOAT));
	static_assert(VulkanPolicy::Vk::R32G32B32A32Sfloat == static_cast<uint32_t>(VK_FORMAT_R32G32B32A32_SFLOAT));
	static_assert(VulkanPolicy::Vk::B10G11R11UfloatPack32 == static_cast<uint32_t>(VK_FORMAT_B10G11R11_UFLOAT_PACK32));

	static_assert(VulkanPolicy::Dxgi::Unknown == static_cast<uint32_t>(DXGI_FORMAT_UNKNOWN));
	static_assert(VulkanPolicy::Dxgi::R16G16B16A16Float == static_cast<uint32_t>(DXGI_FORMAT_R16G16B16A16_FLOAT));
	static_assert(VulkanPolicy::Dxgi::R32G32Float == static_cast<uint32_t>(DXGI_FORMAT_R32G32_FLOAT));
	static_assert(VulkanPolicy::Dxgi::R10G10B10A2Unorm == static_cast<uint32_t>(DXGI_FORMAT_R10G10B10A2_UNORM));
	static_assert(VulkanPolicy::Dxgi::R11G11B10Float == static_cast<uint32_t>(DXGI_FORMAT_R11G11B10_FLOAT));
	static_assert(VulkanPolicy::Dxgi::R8G8B8A8Unorm == static_cast<uint32_t>(DXGI_FORMAT_R8G8B8A8_UNORM));
	static_assert(VulkanPolicy::Dxgi::R16G16Float == static_cast<uint32_t>(DXGI_FORMAT_R16G16_FLOAT));
	static_assert(VulkanPolicy::Dxgi::R32Float == static_cast<uint32_t>(DXGI_FORMAT_R32_FLOAT));
	static_assert(VulkanPolicy::Dxgi::B8G8R8A8Unorm == static_cast<uint32_t>(DXGI_FORMAT_B8G8R8A8_UNORM));

	// NVSDK_NGX_Resource_VK as DLSS-G hands an image over: the view, the image, its subresource range, its format and
	// size, then which member of NVIDIA's union it is (0, an image view) and the read/write flag. Declared here because
	// NVIDIA's header isn't GPL compatible. MFG-Unlocker checks the same layout against that header
	struct NgxResource
	{
		VkImageView imageView;
		VkImage image;
		VkImageSubresourceRange range;
		VkFormat format;
		uint32_t width;
		uint32_t height;
		uint32_t type;
		bool readWrite;
	};

	static_assert(offsetof(NgxResource, image) == 8 && offsetof(NgxResource, range) == 16 &&
		offsetof(NgxResource, format) == 36 && offsetof(NgxResource, width) == 40 && offsetof(NgxResource, height) == 44 &&
		offsetof(NgxResource, type) == 48 && sizeof(NgxResource) == 56);

	constexpr uint32_t NgxResourceImageView = 0, NgxResourceBuffer = 1;

	// The other kind, which has its type at the same place
	struct NgxBuffer
	{
		VkBuffer buffer;
		uint32_t bytes;
	};

	// The device functions the runtime calls itself
#define VULKAN_RUNTIME_FNS(X)                                                                                         \
	X(vkCmdCopyImage) X(vkCmdPipelineBarrier) X(vkCmdBindPipeline) X(vkCmdPushDescriptorSetKHR) X(vkCmdPushConstants) \
	X(vkCmdDispatch) X(vkCreateSampler) X(vkDestroySampler) X(vkCreateDescriptorSetLayout)                            \
	X(vkDestroyDescriptorSetLayout) X(vkCreatePipelineLayout) X(vkDestroyPipelineLayout) X(vkCreateShaderModule)      \
	X(vkDestroyShaderModule) X(vkCreateComputePipelines) X(vkDestroyPipeline) X(vkCmdCopyBuffer) X(vkCmdFillBuffer) X(vkCmdCopyImageToBuffer)

	// A crash latch of this route: its file, and what gets past it
	struct LatchFile
	{
		const wchar_t* file;
		const wchar_t* force;
	};
	constexpr LatchFile kOpticalLatchFile{ L"optical_compose_crash_latch.txt", L"XEFG_OPTICAL_COMPOSE_FORCE" };
	constexpr LatchFile kSharpUiLatchFile{ L"vulkan_sharp_ui_crash_latch.txt", L"XEFG_VULKAN_SHARP_UI_FORCE" };

	std::filesystem::path CrashLatchPath(const LatchFile& latch) noexcept
	{
		try
		{
			wchar_t localAppData[MAX_PATH]{};
			const DWORD len = GetEnvironmentVariableW(L"LOCALAPPDATA", localAppData, MAX_PATH);
			if (len == 0 || len >= MAX_PATH)
				return {};
			std::filesystem::path dir = std::filesystem::path(localAppData) / L"dlssg-to-xefg";
			std::error_code ec;
			std::filesystem::create_directories(dir, ec);
			return dir / latch.file;
		}
		catch (...)
		{
			return {};
		}
	}

	void ReadCrashLatch(const LatchFile& latch, xefg_crash_latch::CrashLatchSession& session, uint32_t deviceId, uint32_t driverVersion) noexcept
	{
		try
		{
			xefg_crash_latch::CrashLatchKey curKey{};
			curKey.build = std::string(__DATE__) + " " + std::string(__TIME__);
			curKey.deviceId = deviceId;
			curKey.driverVersion = std::to_string(driverVersion);

			wchar_t forceBuf[32]{};
			const DWORD forceLen = GetEnvironmentVariableW(
				latch.force, forceBuf, static_cast<DWORD>(std::size(forceBuf)));
			const bool forceOverride = (forceLen > 0 && forceLen < std::size(forceBuf)) &&
				xefg_crash_latch::IsForceOverrideEnvValue(std::wstring_view(forceBuf, forceLen));

			xefg_crash_latch::CrashLatchRecord stored{};
			const auto path = CrashLatchPath(latch);
			if (!path.empty())
			{
				std::ifstream in(path);
				if (in.is_open())
				{
					std::string content((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
					stored = xefg_crash_latch::ParseCrashLatchRecord(content);
				}
			}
			session.Begin(stored, curKey, forceOverride);
		}
		catch (...)
		{
			session = {};
		}
	}

	void WriteCrashLatch(const LatchFile& latch, const xefg_crash_latch::CrashLatchRecord& record) noexcept
	{
		if (!record.key.Valid())
			return;
		try
		{
			const auto path = CrashLatchPath(latch);
			if (path.empty())
				return;
			std::ofstream out(path, std::ios::trunc);
			if (out.is_open())
			{
				const std::string body = xefg_crash_latch::FormatCrashLatchRecord(record);
				out.write(body.data(), static_cast<std::streamsize>(body.size()));
				out.flush();
			}
		}
		catch (...)
		{
		}
	}

	void DeleteCrashLatch(const LatchFile& latch) noexcept
	{
		try
		{
			const auto path = CrashLatchPath(latch);
			if (!path.empty())
				DeleteFileW(path.c_str());
		}
		catch (...)
		{
		}
	}

	struct Device
	{
		std::mutex mutex;
		bool initialized = false; // NVSDK_NGX_VULKAN_Init gave a device
		bool ready = false;       // the layer's device, XeFG and the copy pipelines exist
		std::atomic<bool> abandoned{ false }; // set on VK_ERROR_DEVICE_LOST / vkDestroyInstance; skips dead-ICD teardown
		bool bgra8StorageSupported = true;    // probed once via vkGetPhysicalDeviceFormatProperties
		bool hdrBootstrapped = false;         // one-time HDR10 1 -> MaxGenerated bootstrap reinit
		// Why it isn't ready, a VulkanPolicy::Describe code. A refusal is final for the device and, the game having
		// one device, for the process
		std::string reason = "not_initialized";
		VkInstance instance = VK_NULL_HANDLE;
		VkPhysicalDevice physical = VK_NULL_HANDLE;
		VkDevice device = VK_NULL_HANDLE;
		struct RetiredFeature
		{
			VkQueryPool profPool = VK_NULL_HANDLE;
			xefgd_handle_t context = nullptr;
		};
		std::vector<RetiredFeature> retiredFeatures;
		PFN_vkGetInstanceProcAddr gipa = nullptr;
		uint32_t family = 0;
		uint32_t vendor = 0;
		ComPtr<ID3D12Device> d3d; // the layer's recorded device on `device`
		bool driverIsCpu = false;
		bool portInstalled = false;
		// The tensor-core route (VulkanTensor.h) is installed on the layer's device. When it isn't, tensorReason is the
		// VulkanPolicy::DescribeTensor code
		bool tensorInstalled = false;
		std::string tensorReason = "not_attempted";
		// The cooperative-matrix route (VulkanCoopMat.h) is installed on the layer's device. When it isn't, coopReason
		// is the VulkanPolicy::DescribeCoopMatrix code
		bool coopInstalled = false;
		std::string coopReason = "not_attempted";
		// W1c OpticalCompose crash latch (file: optical_compose_crash_latch.txt)
		xefg_crash_latch::CrashLatchSession opticalLatch{};
		bool opticalLatchArmed = false;
		bool opticalLatchCleared = false;
		uint64_t opticalLatchFrames = 0;
		// And of Sharper motion and Cleaner UI, which go in it (file: vulkan_sharp_ui_crash_latch.txt)
		xefg_crash_latch::CrashLatchSession sharpUiLatch{};
		bool sharpUiLatchArmed = false;
		uint32_t sharpUiProven = 0; // which of them (WantedSharpUi) have run for long enough
		uint32_t sharpUiIdle = 0;   // evaluations in a row without one that hasn't

#define VULKAN_RUNTIME_FIELD(name) PFN_##name name = nullptr;
		VULKAN_RUNTIME_FNS(VULKAN_RUNTIME_FIELD)
#undef VULKAN_RUNTIME_FIELD

		VkSampler sampler = VK_NULL_HANDLE;
		VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;
		VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
		VkPipeline pipelines[VulkanInputCopy::Count] = {}; // 0 r32f (depth), 1 rg16f, 2 rg32f (motion vectors)

		// 3-Tier Adaptive HUD Protection compute pipelines (4 modes x 2 color formats: 0=rgba8/bgra8, 1=rgb10a2)
		VkDescriptorSetLayout hudSetLayout = VK_NULL_HANDLE;
		VkPipelineLayout hudPipelineLayout = VK_NULL_HANDLE;
		VkPipeline hudPipelines[4][2] = {};
		bool hudPipelinesReady = false;
		VkDescriptorSetLayout hudHybridSetLayout = VK_NULL_HANDLE;
		VkPipelineLayout hudHybridPipelineLayout = VK_NULL_HANDLE;
		VkPipeline hudHybridPipelines[2] = {};
		bool hudHybridReady = false;
		VkDescriptorSetLayout hudAlphaSetLayout = VK_NULL_HANDLE;
		VkPipelineLayout hudAlphaPipelineLayout = VK_NULL_HANDLE;
		VkPipeline hudAlphaPipelines[2] = {};
		bool hudAlphaReady = false;
		VkPipeline hudGrainPipelines[2] = {}; // whether there is a film grain (src/HudGrain.h), with the layout of hudPipelines. What goes by it is hudAlphaPipelines
		bool hudGrainReady = false;
		VkPipeline hudGrainedPipelines[2] = {}; // the picture without interface with that grain, for Cleaner UI
		bool hudGrainedReady = false;
		// Cleaner trails (CleanTrails.h): the tiles and what is around them, then into a frame of rgba8/bgra8 or rgb10a2
		VkDescriptorSetLayout trailSetLayout = VK_NULL_HANDLE;
		VkPipelineLayout trailPipelineLayout = VK_NULL_HANDLE;
		VkPipeline trailTilePipelines[2] = {}, trailFillPipelines[2] = {};
		bool trailsReady = false;
		// The vectors at the rim of what is in front (MvEdgeFixPolicy.h), for vectors of 16 and of 32 bits. With the layout above
		VkPipeline edgeFixPipelines[2] = {};
		bool edgeFixReady = false;
		// Cuts that the game doesn't tell of (SceneCut.h): the cells and the judgement, then into a frame of rgba8/bgra8 or rgb10a2. With the same layout
		VkPipeline cutPipelines[2] = {}, cutStampPipelines[2] = {};
		bool cutReady = false;
		// The depth and the vectors through the field of a game with lens distortion (LensInputs.h): the vectors with 16 bits, the same and the depth, with 32. Again the same layout
		VkPipeline lensVectorPipelines[2] = {}, lensDepthPipelines[2] = {};
		bool lensReady = false;
		// Panels of the interface that slide (HudPanels.h), by Direct3D 12's own text: what it reads, its words, and the vectors, the depth and the frame that it writes
		VkDescriptorSetLayout panelSetLayout = VK_NULL_HANDLE;
		VkPipelineLayout panelPipelineLayout = VK_NULL_HANDLE;
		VkPipeline panelPipelines[4] = {}, panelWritePipelines[2] = {}, panelStampPipelines[2] = {};
		bool panelsReady = false;
		// A picture without interface by the alpha of the shown one (HudByAlpha.h), by Direct3D 12's own text as well: counts the alphas, and makes it
		VkSampler alphaSampler = VK_NULL_HANDLE;
		VkDescriptorSetLayout alphaSetLayout = VK_NULL_HANDLE;
		VkPipelineLayout alphaPipelineLayout = VK_NULL_HANDLE;
		VkPipeline alphaPipelines[2] = {};
		bool alphaReady = false;
		// Packs a texture of the game's for a recording (recording/Recording.h)
		VkDescriptorSetLayout packSetLayout = VK_NULL_HANDLE;
		VkPipelineLayout packPipelineLayout = VK_NULL_HANDLE;
		VkPipeline packPipelines[2] = {}; // the same one
		// Light and reflections (src/ssgi): a list for its passes, and a copy of the game's picture
		ComPtr<ID3D12CommandAllocator> lightAllocator;
		ComPtr<ID3D12GraphicsCommandList> lightList;
		VkPipeline lightCopyPipelines[2] = {}; // the same one
		bool anyFormatWrites = false; // what its last pass needs of the device
		ComPtr<ID3D12Resource> recordedCounts; // the last recording's, which its last command buffer may still write

		// Tier 3 Hybrid Tone-Map Matcher pipelines (clear, accumulate, median, fill, apply[rgba8/rgb10a2])
		VkDescriptorSetLayout hudTmSetLayout = VK_NULL_HANDLE;
		VkPipelineLayout hudTmPipelineLayout = VK_NULL_HANDLE;
		VkPipeline hudTmPipelines[4] = {};      // 0=clear, 1=accumulate, 2=median, 3=fill
		VkPipeline hudTmApplyPipelines[2] = {}; // 0=rgba8, 1=rgb10a2
		bool hudToneMatchReady = false;
		VkPipeline hudBgPipelines[3] = {};      // 0=clear, 1=accum, 2=solve
		VkPipeline hudBgApplyPipelines[2] = {}; // 0=rgba8, 1=rgb10a2
		bool hudBgReady = false;

		// Optional per-stage GPU timestamp profiler (zero overhead when off)
		PFN_vkCreateQueryPool vkCreateQueryPool = nullptr;
		PFN_vkDestroyQueryPool vkDestroyQueryPool = nullptr;
		PFN_vkCmdResetQueryPool vkCmdResetQueryPool = nullptr;
		PFN_vkCmdWriteTimestamp vkCmdWriteTimestamp = nullptr;
		PFN_vkGetQueryPoolResults vkGetQueryPoolResults = nullptr;
		float timestampPeriodNs = 0.0f;
		uint32_t timestampValidBits = 64u;
		std::string gpuName;
		uint32_t driverVersion = 0u;
		uint64_t card = 0u; // its LUID, 0: not known
	};

	// The game owns the VkDevice and destroys it before the CRT is torn down. The layer's device is kept for the life of
	// the process: its destructor must not call into a dead VkDevice
	Device& gDevice = *new Device;

	// Arms the crash latch of the Vulkan warp features when one of them runs. True when this call armed it
	bool ArmWarpLatch(Device& d)
	{
		if (!d.d3d || d.opticalLatchArmed || d.opticalLatchCleared ||
		    !VulkanPolicy::WarpLatchWanted(xvk::IsOpticalComposeActive(d.d3d.Get()), xvk::IsDeltaWarpUntested(d.d3d.Get())))
			return false;
		WriteCrashLatch(kOpticalLatchFile, d.opticalLatch.Arm());
		d.opticalLatchArmed = true;
		d.opticalLatchFrames = 0;
		return true;
	}

	// The same for Sharper motion and Cleaner UI, which may be turned on long after the composition has shown that it doesn't crash.
	// which: of WantedSharpUi, the ones whose pipelines are made or that are in the frame
	bool ArmSharpUiLatch(Device& d, uint32_t which)
	{
		if (!d.d3d || d.sharpUiLatchArmed || !(which & ~d.sharpUiProven) || !xvk::IsOpticalComposeActive(d.d3d.Get()) ||
		    d.sharpUiLatch.decision == xefg_crash_latch::CrashLatchDecision::LatchedOff)
			return false;
		WriteCrashLatch(kSharpUiLatchFile, d.sharpUiLatch.Arm());
		d.sharpUiLatchArmed = true;
		d.sharpUiIdle = 0;
		return true;
	}

	// Cleaner UI may never be in a frame, or in a game's menus alone. Its latch goes after a while without it, or whatever ends the game
	// later would be put down to it. The next frame with it arms the latch again, and a retry stays one
	void IdleSharpUiLatch(Device& d, uint32_t which)
	{
		if (!d.sharpUiLatchArmed)
			return;
		d.sharpUiIdle = which & ~d.sharpUiProven ? 0u : d.sharpUiIdle + 1u;
		if (d.sharpUiIdle < VulkanPolicy::kSharpUiLatchIdleFrames)
			return;
		DeleteCrashLatch(kSharpUiLatchFile);
		d.sharpUiLatchArmed = false;
	}

	void ClearSharpUiLatch(Device& d, uint32_t proven)
	{
		if (!d.sharpUiLatchArmed)
			return;
		DeleteCrashLatch(kSharpUiLatchFile);
		d.sharpUiLatch.Reset();
		d.sharpUiLatchArmed = false;
		d.sharpUiProven |= proven;
	}

	// What the menu and supported() read, without waiting for an evaluation that holds gDevice.mutex
	std::mutex gStatusMutex;
	std::string gDeviceReason = "not_initialized";
	std::string gModelName;
	std::string gTensorReason = "not_attempted";
	std::string gCoopReason = "not_attempted";
	Microsoft::WRL::ComPtr<ID3D12Device> gStatusXvkDevice;

	// The route is replacing layers: installed, and the CUDA path selected with the ported model (ApplyTensorGate)
	std::atomic_bool gTensorGate = false;
	std::atomic_bool gCoopGate = false;

	// One real frame's inputs, kept for the next batch as its previous frame
	struct Slot
	{
		ComPtr<ID3D12Resource> backbuffer, hudless, matchedHudless, ui, depth, motion;
		ComPtr<ID3D12Resource> panelDepth, panelMotion; // the two with the panels that slide, for XeFG alone
		bool panels = false;                            // and whether they are this frame's
		ComPtr<ID3D12Resource> bare; // without interface by the shown one's alpha
		bool byAlpha = false;        // and whether it's this frame's
		VkImageView bbView = VK_NULL_HANDLE;
		VkImageView hudlessView = VK_NULL_HANDLE;
		VkImageView matchedHudlessView = VK_NULL_HANDLE;
		VkImageView depthView = VK_NULL_HANDLE;
		VkImageView motionView = VK_NULL_HANDLE;
		bool hasHudless = false;
		bool hasUi = false;
		bool rawHudRecheckRecorded = false;
		bool grained = false; // hudless has the film grain of backbuffer (RecordGrained)
		bool reset = false;
		float view[16]{};
		float projection[16]{};
		xefgd_2d_t bbBase{}, bbSize{};
		xefgd_2d_t depthBase{}, depthSize{};
		xefgd_2d_t motionBase{}, motionSize{};
		xefgd_2d_t hudlessBase{}, hudlessSize{};
		xefgd_2d_t outputBase{}, outputSize{};
		float jitterX = 0, jitterY = 0, motionScaleX = 0, motionScaleY = 0;
	};

	struct Feature
	{
		xefgd_handle_t context = nullptr;
		ComPtr<ID3D12CommandAllocator> allocator;
		ComPtr<ID3D12GraphicsCommandList> list;

		// What the context was created for, it is recreated when any of it changes
		uint32_t width = 0, height = 0;           // back buffer
		DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN; // back buffer (the UNORM view of an sRGB format)
		uint32_t depthWidth = 0, depthHeight = 0;
		DXGI_FORMAT motionFormat = DXGI_FORMAT_UNKNOWN;
		DXGI_FORMAT hudlessFormat = DXGI_FORMAT_UNKNOWN;
		DXGI_FORMAT uiFormat = DXGI_FORMAT_UNKNOWN;
		uint32_t planeChanges = 0; // of the two above since the context was made
		uint32_t uiMode = XEFGD_UI_MODE_AUTO;
		bool inverted = false;
		bool jittered = false;
		int32_t model = 0;
		int32_t loggedPath = -1;
		uint32_t sharpUi = 0; // WantedSharpUi, when it was made
		bool curved = false;  // and CurvedFrames::gOn or StillShadows::gOn: the shaders of both are the same ones
		bool createFailed = false; // retried when settings or network path (including WMMA) change

		std::array<Slot, 2> slots;
		uint32_t current = 0;
		bool havePrevious = false;
		std::array<ComPtr<ID3D12Resource>, MaxGenerated> outputs;
		std::array<VkImageView, MaxGenerated> outputViews{};

		// 3-Tier Adaptive HUD Protection (zero-PCL-overhead inline compute + 4-slot non-blocking readback)
		HudTier::StateMachine hudTierState;
		HudTier::SteadyInput hudlessSteady, uiSteady;
		NgxResource foundHudless{}; // the picture without interface that was found in what the game draws (FindHudlessVk.h)
		HudTier::OnlyByPicture onlyByHudless;
		HudTier::Decision hudDecision{};
		uint32_t cleanerUiRealPair = 0;
		// The game's pictures without interface that Cleaner UI goes by, of the pair's older frame and its newer one, or neither. Slots' own
		ID3D12Resource* cleanerUiImages[2]{};
		bool cleanerUiGrained = false; // both of them have the shown ones' film grain
		bool cleanerUiAlone = false; // by them or not at all
		bool cleanerUiByAlpha = false; // they are made of the shown ones' alphas
		OpticalD3d12Policy::HudBareWait cleanerUiWait;
		bool cleanerUiWaits = false; // for the other one
		ID3D12Resource* cleanerUiShown[2]{}; // the shown ones, if XeFG has the others in their place: then only the compositions get these
		HudTier::ActiveTier loggedHudTier = HudTier::ActiveTier::Interpolated;
		bool hasLoggedHudTier = false;
		bool loggedHudOverlay = false;
		bool loggedHudOverlayBackbuffer = false;
		ComPtr<ID3D12Resource> staticCountTex;
		VkImageView staticCountView = VK_NULL_HANDLE;
		ComPtr<ID3D12Resource> hudCounterGpu;
		VkBuffer hudCounterGpuBuf = VK_NULL_HANDLE;
		ComPtr<ID3D12Resource> hudCounterReadback[VulkanPolicy::kVkHudReadbackSlots];
		VkBuffer hudCounterReadbackBuf[VulkanPolicy::kVkHudReadbackSlots]{};
		const uint32_t* hudMappedReadback[VulkanPolicy::kVkHudReadbackSlots]{};
		bool hudReadbackHasDiff[VulkanPolicy::kVkHudReadbackSlots]{};
		bool hudReadbackDiffFromToneMatch[VulkanPolicy::kVkHudReadbackSlots]{};
		bool hudReadbackHasStatic[VulkanPolicy::kVkHudReadbackSlots]{};
		bool hudReadbackLooked[VulkanPolicy::kVkHudReadbackSlots]{};  // for a film grain
		bool hudReadbackByGrain[VulkanPolicy::kVkHudReadbackSlots]{}; // it was left alone there
		HudTier::HudGrainWatch hudGrain;
		ComPtr<ID3D12Resource> grained; // the picture without interface with that grain, on its way back to the slot's
		VkImageView grainedView = VK_NULL_HANDLE;
		uint64_t hudRealFrameCount = 0;
		EvalDiag::Tracker evalDiag;
		EvalDiag::ExecuteErrorDeduper execErrDedup;
		bool evalInDiagWindow = false;
		int32_t lastExecResult = 0;
		bool shareFlowsOff = false;
		bool shareFlowsLogged = false;
		int32_t dp4aPathLogged = -1;
		uint32_t dp4aDotPortLoggedParts = 0u;
		std::string dp4aDotPortOffReason;
		uint64_t hudDiffGuardFrameCounter = 0;
		uint32_t hudReadbackSlot = 0;
		bool hudResourcesReady = false;
		uint32_t activeBatchSlot = 0;

		// Cleaner trails: what its passes tell each other, made when it's wanted, and what they need of the last real frame
		ComPtr<ID3D12Resource> trailWords;
		VkBuffer trailWordsBuf = VK_NULL_HANDLE;
		float cameraNear = 0.0f, cameraFar = 0.0f;
		bool vectorsWhole = true; // they have the camera's motion
		// The game's vectors as they came, while the ones that XeFG gets are mended at edges. Made when that's wanted
		ComPtr<ID3D12Resource> edgeMotion;
		VkImageView edgeMotionView = VK_NULL_HANDLE;
		uint32_t edgeLogged = 0u; // the last mode that the log told of

		// Panels that slide: what the passes tell each other, and the ways that they found for the CPU
		ComPtr<ID3D12Resource> panelWords, panelBack;
		VkBuffer panelWordsBuf = VK_NULL_HANDLE, panelBackBuf = VK_NULL_HANDLE;
		const volatile uint32_t* panelFound = nullptr;
		// The picture by the frame's alpha: the counts of the alphas and behind them what each cell is believed, and the counts for the CPU
		ComPtr<ID3D12Resource> alphaWords, alphaBack;
		VkBuffer alphaWordsBuf = VK_NULL_HANDLE, alphaBackBuf = VK_NULL_HANDLE;
		const volatile uint32_t* alphaCounted = nullptr;
		HudAlphaBase alphaBase;
		bool alphaFresh = false; // the base has changed since the last picture
		uint32_t alphaFrame = 0u, alphaTold = 0u;
		bool givesHudless = false; // the game does, or OptiScaler for it
		uint32_t panelsTold = 0u;

		// Cuts to another scene: what the passes tell each other, and its beginning for the CPU
		ComPtr<ID3D12Resource> cutWords, cutBack;
		VkBuffer cutWordsBuf = VK_NULL_HANDLE, cutBackBuf = VK_NULL_HANDLE;
		const volatile uint32_t* cutFound = nullptr;
		uint32_t cutTold = 0u;
		bool cutLooked = false;   // for one between the last two real frames
		// Frames that are only the real one again (SkipHint.h)
		skip_hint::Marked skipMarks;
		bool skipTold = false; // in the log
		bool cameraMoved = false; // ever: some games give one that never does

		// Tier 3/4 Tone-Map Matcher lazy buffers (1D LUT + 3D Bilateral Grid; 0 VRAM allocated unless active)
		ComPtr<ID3D12Resource> hudTmHistogram;
		VkBuffer hudTmHistogramBuf = VK_NULL_HANDLE;
		ComPtr<ID3D12Resource> hudTmLut;
		VkBuffer hudTmLutBuf = VK_NULL_HANDLE;
		bool hudTmResourcesReady = false;
		ComPtr<ID3D12Resource> hudBgStats;
		VkBuffer hudBgStatsBuf = VK_NULL_HANDLE;
		ComPtr<ID3D12Resource> hudBgModel;
		VkBuffer hudBgModelBuf = VK_NULL_HANDLE;
		uint32_t hudBgCellsX = 0, hudBgCellsY = 0;
		uint32_t hudBgFitCountdown = 0;
		bool hudBgResourcesReady = false;
		bool hudBgHasModel = false;
		int32_t activeToneMapMode = 0; // 0=off, 1=1D LUT, 2=3D Bilateral Grid

		// Optional per-stage GPU profiler (8-slot non-blocking ring, 4-frame read delay, 4 timestamps per slot; lazy-allocated only when ON)
		static constexpr uint32_t kProfRing = 8u;
		static constexpr uint32_t kProfDelay = 4u;
		static constexpr uint32_t kProfWarmupSamples = 30u;
		static constexpr uint32_t kProfLogWindow = 60u;
		VkQueryPool profPool = VK_NULL_HANDLE;
		uint64_t profSlot = 0;
		uint32_t coopParitySeq = 0;
		FgResetPolicy::GameResetStormDetector resetStormDetector;
		game_pause::Watch gamePause;
		bool profWritten[kProfRing]{};
		bool profNotReadyCounted[kProfRing]{};
		uint32_t profGenFrames[kProfRing]{};
		// v17r84: true when the recording opened a real frame (range.first == 0). Without whole batches XeFG runs
		// once per generated frame, so samples are per recording and real frames are counted from these.
		bool profFrameStart[kProfRing]{};
		uint64_t profMeasureRealFrameId[kProfRing]{};
		uint32_t profMeasureTotalGen[kProfRing]{}; // generated frames of that real frame
		uint64_t measureRealFrameId = 0;
		uint64_t profMeasureAccumId = 0;
		double profMeasureAccumMs = 0.0;
		uint32_t profMeasureAccumGen = 0;
		VulkanPolicy::BatchStrideKind profBatchStride[kProfRing]{};
		uint32_t profWarmupRemaining = kProfWarmupSamples;
		uint32_t profWindowSamples = 0;
		uint32_t profWindowRealFrames = 0;
		uint64_t profWindowGenFrames = 0;
		double profWindowTotalMs = 0.0;
		double profWindowInterpMs = 0.0;
		double profWindowHudMs = 0.0;
		uint32_t profWindowNotReady = 0;
		uint32_t profWindowRingFull = 0;
		VulkanPolicy::BatchStrideKind coopBenchActiveStride = VulkanPolicy::BatchStrideKind::None;
		uint32_t coopBenchMixedSkipped = 0;
		uint32_t coopBenchFallbackSkipped = 0;
		std::chrono::steady_clock::time_point coopBenchSkipLastLogAt{};
		VulkanPolicy::GpuBenchWindow coopBenchWindow;
		bool profHasReading = false;
		float profTotalMs = 0.0f;
		float profInterpMs = 0.0f;
		float profHudMs = 0.0f;

		// Adaptive VRAM Guard (DXGI budget via physical device LUID, shared hysteresis/dwell with DX12)
		ComPtr<IDXGIAdapter3> vramAdapter;
		bool vramAdapterChecked = false;
		VulkanPolicy::VramGuardState vramGuard;
		VulkanPolicy::FrontBudget frontBudget;
		uint32_t vramPollCounter = 0;
		uint32_t vramClampHoldFrames = 0;
		uint32_t idleOffFrames = 0;
		uint32_t outputRecreateCooldownBatches = 0;
		uint32_t vramUsageMiB = 0;
		uint32_t vramBudgetMiB = 0;
		VulkanPolicy::VramDriftTracker vramDrift;

		uint32_t lastIndex = 0; // the previous evaluation's DLSSG.MultiFrameIndex
		uint32_t batchCount = 0;
		uint32_t requestedBatchCount = 0;
		bool batchReady = false;
		bool cameraLogged = false;
		uint64_t batches = 0, failures = 0, evaluations = 0, realCopies = 0, paused = 0;
		VkImage lastCopiedRealImage = VK_NULL_HANDLE;
		std::string fault;
		std::string initFault; // permanent missing-program failure for the current input configuration

		// Reference-mod stability guards: camera cut/teleport detector, DRS/subrect shift detector,
		// HUD-less mismatch one-shot warning, and consecutive execute-failure stall circuit breaker.
		float prevCameraPos[3]{};
		float prevCameraFwd[3]{};
		float prevCameraFov = 0.0f;
		bool hasPrevCamera = false;
		LastView lastView; // for a frame that comes without its camera
		CameraWatch cameraWatch; // whether the game's camera is its picture's
		ComPtr<ID3D12Resource> cameraRows;
		const uint8_t* cameraMapped = nullptr;
		uint64_t cameraBytes = 0;
		bool hasPrevFov = false;
		uint32_t syntheticResetQuietFrames = 0;
		XeFgEnabler::CameraMotionScale cameraMotionScale;
		XeFgEnabler::CameraTurnGuard cameraTurnGuard;
		bool hasPrevUiState = false;
		bool prevUiState = false;
		uint32_t uiTransitionCooldown = 0;
		std::array<uint32_t, 16> prevSubrects{};
		bool hasPrevSubrects = false;
		VulkanPolicy::Subrect2D outputInterpolatedSubrect{};
		bool hasOutputInterpolatedSubrect = false;
		std::chrono::steady_clock::time_point lastRealFrameTime{};
		bool hasLastRealFrameTime = false;
		bool hudlessMismatchLogged = false;
		uint32_t consecutiveFailures = 0;
		uint32_t stallCooldownBatches = 0;

		// The batch's XeFG call, kept for its later evaluations, which each record their own output. XeFG takes the same
		// output array for every call of a pair
		xefgd_exec_params_t exec{};
		std::array<ID3D12Resource*, MaxGenerated> execOutputs{};
		std::array<xefgd_2d_t, MaxGenerated> execBases{};
		uint32_t generatedThrough = 0; // the batch's outputs recorded so far

		// The game's picture for the frame that is being generated, where a composition of this mod's own may write into it (ComposeIntoOutputVulkan)
		struct
		{
			VkImageView view = VK_NULL_HANDLE;
			VkImage image = VK_NULL_HANDLE;
			VkFormat format = VK_FORMAT_UNDEFINED;
		} gamePicture;
		bool wroteGamePicture = false; // one did: nothing is left to copy
	};

	// What goes over a generated frame behind XeFG goes where that one is: in the game's picture, or in the mod's own
	class InGamePicture
	{
	public:
		InGamePicture(Feature& f, uint32_t output) noexcept : f_(f), output_(output)
		{
			if (f.wroteGamePicture && output < f.outputViews.size())
				own_ = std::exchange(f.outputViews[output], f.gamePicture.view);
		}
		~InGamePicture()
		{
			if (own_)
				f_.outputViews[output_] = own_;
		}
		InGamePicture(const InGamePicture&) = delete;
		InGamePicture& operator=(const InGamePicture&) = delete;

	private:
		Feature& f_;
		uint32_t output_;
		VkImageView own_ = VK_NULL_HANDLE;
	};

	// v17r74 (H): one line per overlay exit, after the state machine reported it (logged only if its entry was).
	void LogVkOverlayExit(Feature& f) noexcept
	{
		HudTier::OverlayExitInfo exitInfo{};
		if (!f.hudTierState.ConsumeOverlayExit(exitInfo) || !f.loggedHudOverlay)
			return;
		const char* hudlessSrc = f.loggedHudOverlayBackbuffer ? "backbuffer" : "raw";
		f.loggedHudOverlay = false;
		f.loggedHudOverlayBackbuffer = false;
		if (const char* reason = HudTier::OverlayExitReasonField(exitInfo.reason))
			Log::Info("hud_tier \"state\":\"overlay_exit\",\"frames\":{},\"ms\":{},\"hudless\":\"{}\",\"reason\":\"{}\"",
				exitInfo.frames, exitInfo.durationMs, hudlessSrc, reason);
		else
			Log::Info("hud_tier \"state\":\"overlay_exit\",\"frames\":{},\"ms\":{},\"hudless\":\"{}\"",
				exitInfo.frames, exitInfo.durationMs, hudlessSrc);
	}

	struct Inputs
	{
		const NgxResource* backbuffer = nullptr;
		const NgxResource* depth = nullptr;
		const NgxResource* motion = nullptr;
		const NgxResource* hudless = nullptr;
		const NgxResource* ui = nullptr;
	};

	// ----------------------------------------------------------------------------------------------- helpers

	HMODULE SelfModule()
	{
		HMODULE module = nullptr;
		GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
			reinterpret_cast<LPCWSTR>(&SelfModule), &module);

		return module;
	}

	bool EnvironmentOff(const wchar_t* name)
	{
		wchar_t value[16]{};
		const DWORD length = GetEnvironmentVariableW(name, value, 16);

		return length && length < 16 && (value[0] == L'0' || _wcsicmp(value, L"off") == 0 || _wcsicmp(value, L"false") == 0);
	}

	// XeFG's validators can throw out of the library, and a game's thread must not see it
	template <class Fn> xefgd_result_t CallXeFG(const char* what, Fn&& call)
	{
		try
		{
			return call();
		}
		catch (const std::exception& error)
		{
			Log::Error("XeFG {} threw: {}", what, error.what());
		}
		catch (...)
		{
			Log::Error("XeFG {} threw", what);
		}

		return XeFGThrew;
	}

	void XeFGLog(const char* message, xefgd_logging_level_t level, void*)
	{
		if (!message)
			return;

		switch (level)
		{
		case XEFGD_LOGGING_LEVEL_ERROR:
			Log::Error("XeFG: {}", message);
			break;
		case XEFGD_LOGGING_LEVEL_WARNING:
			Log::Warn("XeFG: {}", message);
			break;
		default:
			Log::Info("XeFG: {}", message);
			break;
		}
	}

	const char* ModelText(int32_t model)
	{
		return model != MfgKernels::MfgModel ? "DP4a"
		     : (Plugin::options.path.load() == Plugin::Path::Wmma && gCoopGate.load() ? "WMMA" : "port");
	}

	// With gDevice.mutex held
	void Publish(const Device& d)
	{
		std::scoped_lock lock(gStatusMutex);
		gDeviceReason = d.reason;
		gTensorReason = d.tensorReason;
		gCoopReason = d.coopReason;
		gStatusXvkDevice = d.d3d;
	}

	void SetModelName(int32_t model)
	{
		std::scoped_lock lock(gStatusMutex);
		gModelName = ModelText(model);
	}

	// A game's image the runtime can read: an image view with an image and a size
	const NgxResource* ImageParameter(const NGXParameter& parameters, const char* name)
	{
		void* value = nullptr;

		if (parameters.Get(name, &value) != NGX_SUCCESS || !value)
			return nullptr;

		const auto* resource = static_cast<const NgxResource*>(value);

		if (resource->type != NgxResourceImageView || !resource->image || !resource->width || !resource->height ||
			!resource->range.levelCount || resource->range.layerCount != 1)
			return nullptr;

		return resource;
	}

	bool SameSubresource(const NgxResource& a, const NgxResource& b)
	{
		return a.image == b.image && a.range.baseMipLevel == b.range.baseMipLevel &&
			a.range.baseArrayLayer == b.range.baseArrayLayer;
	}

	// Why a device the game created has no record: the reason the hooks gave, else what state they are in
	std::string NotPreparedReason(VkPhysicalDevice physical)
	{
		if (auto refusal = VulkanHost::RefusalFor(physical); !refusal.empty())
			return refusal;

		const auto host = VulkanHost::Snapshot();

		if (!host.enabled)
			return "hooks_off";

		if (host.hooks == VulkanRuntime::Hooks::Failed)
			return "hooks_failed";

		return "device_not_prepared";
	}

	// ------------------------------------------------------------------------------------------ recording

	void StageBarrier(const Device& d, VkCommandBuffer command,
		VkPipelineStageFlags srcStage, VkAccessFlags srcAccess,
		VkPipelineStageFlags dstStage, VkAccessFlags dstAccess)
	{
		VkMemoryBarrier memory{ VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, srcAccess, dstAccess };
		d.vkCmdPipelineBarrier(command, srcStage, dstStage, 0, 1, &memory, 0, nullptr, 0, nullptr);
	}

	void CopyImage(const Device& d, VkCommandBuffer command, VkImage source, VkImageLayout sourceLayout, VkImage target,
		VkImageLayout targetLayout, uint32_t width, uint32_t height, const NgxResource* sourceResource = nullptr,
		const NgxResource* targetResource = nullptr, uint32_t baseX = 0u, uint32_t baseY = 0u)
	{
		VkImageCopy region{};
		region.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
		region.dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
		if (sourceResource)
		{
			region.srcSubresource.mipLevel = sourceResource->range.baseMipLevel;
			region.srcSubresource.baseArrayLayer = sourceResource->range.baseArrayLayer;
		}
		if (targetResource)
		{
			region.dstSubresource.mipLevel = targetResource->range.baseMipLevel;
			region.dstSubresource.baseArrayLayer = targetResource->range.baseArrayLayer;
		}
		region.srcOffset = { static_cast<int32_t>(baseX), static_cast<int32_t>(baseY), 0 };
		region.dstOffset = { static_cast<int32_t>(baseX), static_cast<int32_t>(baseY), 0 };
		region.extent = { width, height, 1 };

		d.vkCmdCopyImage(command, source, sourceLayout, target, targetLayout, 1, &region);
	}

	// The target's width x height from the source's top left sourceWidth x sourceHeight, point sampled when they differ
	void RecordSampledCopy(const Device& d, VkCommandBuffer command, VkPipeline pipeline, VkImageView source,
		VkImageView target, uint32_t width, uint32_t height, uint32_t sourceWidth, uint32_t sourceHeight, VkImageLayout sourceLayout = GameLayout)
	{
		d.vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);

		VkDescriptorImageInfo sourceInfo{ d.sampler, source, sourceLayout };
		VkDescriptorImageInfo targetInfo{ VK_NULL_HANDLE, target, VK_IMAGE_LAYOUT_GENERAL };
		VkWriteDescriptorSet writes[2] = {
			{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 0, 0, 1,
				VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &sourceInfo },
			{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
				&targetInfo },
		};

		d.vkCmdPushDescriptorSetKHR(command, VK_PIPELINE_BIND_POINT_COMPUTE, d.pipelineLayout, 0, 2, writes);

		const uint32_t size[4] = { width, height, sourceWidth, sourceHeight };
		d.vkCmdPushConstants(command, d.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(size), size);
		d.vkCmdDispatch(command, (width + 7) / 8, (height + 7) / 8, 1);
	}

	struct VkHudPushConstants
	{
		uint32_t width;
		uint32_t height;
		float tolerance;
		uint32_t flags;
	};

	void RecordHudDispatch(const Device& d, VkCommandBuffer command, VkPipeline pipeline,
		VkImageView view0, VkImageView view1, VkImageView view2, VkBuffer counterBuf,
		uint32_t width, uint32_t height, float tolerance, uint32_t flags, uint32_t sampleStride = 1u) noexcept
	{
		if (!pipeline || !view0 || !view1 || !view2 || !counterBuf)
			return;

		d.vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);

		VkDescriptorImageInfo img0{ VK_NULL_HANDLE, view0, VK_IMAGE_LAYOUT_GENERAL };
		VkDescriptorImageInfo img1{ VK_NULL_HANDLE, view1, VK_IMAGE_LAYOUT_GENERAL };
		VkDescriptorImageInfo img2{ VK_NULL_HANDLE, view2, VK_IMAGE_LAYOUT_GENERAL };
		VkDescriptorBufferInfo buf3{ counterBuf, 0, 16 };

		VkWriteDescriptorSet writes[4] = {
			{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 0, 0, 1,
				VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &img0, nullptr, nullptr },
			{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 1, 0, 1,
				VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &img1, nullptr, nullptr },
			{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 2, 0, 1,
				VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &img2, nullptr, nullptr },
			{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 3, 0, 1,
				VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &buf3, nullptr },
		};

		d.vkCmdPushDescriptorSetKHR(command, VK_PIPELINE_BIND_POINT_COMPUTE, d.hudPipelineLayout, 0, 4, writes);
		const VkHudPushConstants pc{ width, height, tolerance, flags };
		d.vkCmdPushConstants(command, d.hudPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
		const uint32_t stride = sampleStride ? sampleStride : 1u;
		const uint32_t gridW = (width + stride - 1u) / stride;
		const uint32_t gridH = (height + stride - 1u) / stride;
		d.vkCmdDispatch(command, (gridW + 7u) / 8u, (gridH + 7u) / 8u, 1u);
	}

	void RecordHudHybridDispatch(const Device& d, VkCommandBuffer command, VkPipeline pipeline,
		VkImageView realView, VkImageView hudlessView, VkImageView outView, VkBuffer counterBuf,
		VkImageView staticCountView, uint32_t width, uint32_t height, float tolerance, uint32_t flags) noexcept
	{
		if (!pipeline || !realView || !hudlessView || !outView || !counterBuf || !staticCountView)
			return;

		d.vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);

		VkDescriptorImageInfo img0{ VK_NULL_HANDLE, realView, VK_IMAGE_LAYOUT_GENERAL };
		VkDescriptorImageInfo img1{ VK_NULL_HANDLE, hudlessView, VK_IMAGE_LAYOUT_GENERAL };
		VkDescriptorImageInfo img2{ VK_NULL_HANDLE, outView, VK_IMAGE_LAYOUT_GENERAL };
		VkDescriptorBufferInfo buf3{ counterBuf, 0, 16 };
		VkDescriptorImageInfo img4{ VK_NULL_HANDLE, staticCountView, VK_IMAGE_LAYOUT_GENERAL };

		VkWriteDescriptorSet writes[5] = {
			{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 0, 0, 1,
				VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &img0, nullptr, nullptr },
			{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 1, 0, 1,
				VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &img1, nullptr, nullptr },
			{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 2, 0, 1,
				VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &img2, nullptr, nullptr },
			{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 3, 0, 1,
				VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &buf3, nullptr },
			{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 4, 0, 1,
				VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &img4, nullptr, nullptr },
		};

		d.vkCmdPushDescriptorSetKHR(command, VK_PIPELINE_BIND_POINT_COMPUTE, d.hudHybridPipelineLayout, 0, 5, writes);
		const VkHudPushConstants pc{ width, height, tolerance, flags };
		d.vkCmdPushConstants(command, d.hudHybridPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
		d.vkCmdDispatch(command, (width + 7u) / 8u, (height + 7u) / 8u, 1u);
	}

	// Tier 2 with what is behind a translucent interface: all as big as the picture, the last two are of the frame before
	void RecordHudAlphaDispatch(const Device& d, VkCommandBuffer command, VkPipeline pipeline, VkBuffer counterBuf,
		const std::array<VkImageView, 5>& views, uint32_t width, uint32_t height, uint32_t flags, float tolerance = 0.02f) noexcept
	{
		std::array<VkDescriptorImageInfo, 5> images{};
		const VkDescriptorBufferInfo counter{ counterBuf, 0, 16 };
		std::array<VkWriteDescriptorSet, 6> writes{};
		for (uint32_t i = 0; i < 5u; ++i)
		{
			images[i] = { VK_NULL_HANDLE, views[i], VK_IMAGE_LAYOUT_GENERAL };
			writes[i] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, i < 3u ? i : i + 1u, 0, 1,
				VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &images[i], nullptr, nullptr };
		}
		writes[5] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 3, 0, 1,
			VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &counter, nullptr };

		d.vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
		d.vkCmdPushDescriptorSetKHR(command, VK_PIPELINE_BIND_POINT_COMPUTE, d.hudAlphaPipelineLayout, 0,
			static_cast<uint32_t>(writes.size()), writes.data());
		const VkHudPushConstants pc{ width, height, tolerance, flags };
		d.vkCmdPushConstants(command, d.hudAlphaPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
		d.vkCmdDispatch(command, (width + 7u) / 8u, (height + 7u) / 8u, 1u);
	}

	bool LoadSpirvFileBytes(const std::filesystem::path& path, std::vector<uint32_t>& outWords) noexcept
	{
		try
		{
			std::error_code ec;
			const auto bytes = std::filesystem::file_size(path, ec);
			if (ec || bytes < 20 || bytes > (1024u * 1024u) || (bytes % 4u) != 0)
				return false;
			std::ifstream file(path, std::ios::binary);
			if (!file)
				return false;
			outWords.resize(static_cast<size_t>(bytes / 4u));
			file.read(reinterpret_cast<char*>(outWords.data()), static_cast<std::streamsize>(bytes));
			return file.good() && outWords[0] == 0x07230203u;
		}
		catch (...)
		{
			return false;
		}
	}

	// One of the shaders that only some options need, for 8 and for 10 bits
	// Of HudPanels.cpp's shader, as it takes them
	struct PanelConstants
	{
		uint32_t size[2], vectorBase[2], vectorSize[2], depthBase[2];
		float vectorScale[2];
		float nearest, time;
	};
	static_assert(sizeof(PanelConstants) == 48u);

	// Of HudByAlpha.cpp's
	struct AlphaConstants
	{
		uint32_t size[2], vectorBase[2], vectorSize[2];
		float vectorScale[2];
		uint32_t rendered[2];
		float base;
		uint32_t history, frame;
	};
	static_assert(sizeof(AlphaConstants) == 52u);

	bool CreateHudPipelinePair(Device& d, const std::filesystem::path& hudDir, const char* const (&names)[2],
		VkPipelineLayout layout, VkPipeline (&pipelines)[2]) noexcept
	{
		std::vector<uint32_t> words;
		for (int f = 0; f < 2; ++f)
		{
			if (!LoadSpirvFileBytes(hudDir / names[f], words))
				return false;
			VkShaderModuleCreateInfo modInfo{ VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0,
				words.size() * sizeof(uint32_t), words.data() };
			VkShaderModule mod = VK_NULL_HANDLE;
			if (d.vkCreateShaderModule(d.device, &modInfo, nullptr, &mod) != VK_SUCCESS)
				return false;
			VkComputePipelineCreateInfo pipeInfo{ VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
			pipeInfo.stage = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
				VK_SHADER_STAGE_COMPUTE_BIT, mod, "main", nullptr };
			pipeInfo.layout = layout;
			const VkResult res = VulkanPolicy::CreateComputePipeline(d.vkCreateComputePipelines, d.device, VkPipelineCache{}, pipeInfo,
				&pipelines[f]);
			d.vkDestroyShaderModule(d.device, mod, nullptr);
			if (res != VK_SUCCESS)
				return false;
		}
		return true;
	}

	void CreateHudPipelines(Device& d) noexcept
	{
		d.hudPipelinesReady = false;
		if (!d.vkCmdFillBuffer || !d.vkCmdCopyBuffer)
			return;

		wchar_t modPath[MAX_PATH]{};
		if (!GetModuleFileNameW(SelfModule(), modPath, MAX_PATH))
			return;
		const std::filesystem::path baseDir = std::filesystem::path(modPath).parent_path();
		std::filesystem::path hudDir = baseDir / L"xefg_mfg_programs" / L"vulkan" / L"coopmat" / L"hud";
		std::error_code ec;
		if (!std::filesystem::is_directory(hudDir, ec))
			hudDir = baseDir / L"coopmat" / L"hud";
		if (!std::filesystem::is_directory(hudDir, ec))
			return;

		VkDescriptorSetLayoutBinding bindings[4] = {
			{ 0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
			{ 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
			{ 2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
			{ 3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
		};
		VkDescriptorSetLayoutCreateInfo setInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr,
			VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR, 4, bindings };
		VkPushConstantRange push{ VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(VkHudPushConstants) };

		if (d.vkCreateDescriptorSetLayout(d.device, &setInfo, nullptr, &d.hudSetLayout) != VK_SUCCESS)
			return;

		VkPipelineLayoutCreateInfo layoutInfo{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1,
			&d.hudSetLayout, 1, &push };
		if (d.vkCreatePipelineLayout(d.device, &layoutInfo, nullptr, &d.hudPipelineLayout) != VK_SUCCESS)
			return;

		static constexpr const char* kNames[4][2] = {
			{ "hud_diff_guard_rgba8.spv", "hud_diff_guard_rgb10a2.spv" },
			{ "hud_diff_composite_rgba8.spv", "hud_diff_composite_rgb10a2.spv" },
			{ "hud_static_update_rgba8.spv", "hud_static_update_rgb10a2.spv" },
			{ "hud_static_composite_rgba8.spv", "hud_static_composite_rgb10a2.spv" },
		};

		std::vector<uint32_t> words;
		for (int m = 0; m < 4; ++m)
		{
			for (int f = 0; f < 2; ++f)
			{
				if (!LoadSpirvFileBytes(hudDir / kNames[m][f], words))
					return;
				VkShaderModuleCreateInfo modInfo{ VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0,
					words.size() * sizeof(uint32_t), words.data() };
				VkShaderModule mod = VK_NULL_HANDLE;
				if (d.vkCreateShaderModule(d.device, &modInfo, nullptr, &mod) != VK_SUCCESS)
					return;
				VkComputePipelineCreateInfo pipeInfo{ VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
				pipeInfo.stage = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
					VK_SHADER_STAGE_COMPUTE_BIT, mod, "main", nullptr };
				pipeInfo.layout = d.hudPipelineLayout;
				const VkResult res = VulkanPolicy::CreateComputePipeline(d.vkCreateComputePipelines, d.device, VkPipelineCache{}, pipeInfo,
					&d.hudPipelines[m][f]);
				d.vkDestroyShaderModule(d.device, mod, nullptr);
				if (res != VK_SUCCESS)
					return;
			}
		}

		d.hudPipelinesReady = true;
		Log::Info("Vulkan 3-tier HUD compute pipelines ready (8/8 SPIR-V from {})", Log::PathToUtf8(hudDir));

		// Optional fused Tier 3 Hybrid Composite pipelines (2 SPIR-V files in hud/ directory)
		d.hudHybridReady = false;
		VkDescriptorSetLayoutBinding hybridBindings[5] = {
			{ 0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
			{ 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
			{ 2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
			{ 3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
			{ 4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
		};
		VkDescriptorSetLayoutCreateInfo hybridSetInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr,
			VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR, 5, hybridBindings };
		if (d.vkCreateDescriptorSetLayout(d.device, &hybridSetInfo, nullptr, &d.hudHybridSetLayout) == VK_SUCCESS)
		{
			VkPipelineLayoutCreateInfo hybridLayoutInfo{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1,
				&d.hudHybridSetLayout, 1, &push };
			if (d.vkCreatePipelineLayout(d.device, &hybridLayoutInfo, nullptr, &d.hudHybridPipelineLayout) == VK_SUCCESS)
			{
				static constexpr const char* kHybridNames[2] = {
					"hud_hybrid_composite_rgba8.spv", "hud_hybrid_composite_rgb10a2.spv"
				};
				d.hudHybridReady = CreateHudPipelinePair(d, hudDir, kHybridNames, d.hudHybridPipelineLayout, d.hudHybridPipelines);
			}
		}

		// Optional opt-in Cleaner trails (3 SPIR-V files, one of them for each of two formats)
		d.trailsReady = false;
		VkDescriptorSetLayoutBinding trailBindings[10]{};
		for (uint32_t i = 0; i < 10u; ++i)
			trailBindings[i] = { i, i < 8u ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : i == 8u ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1,
				VK_SHADER_STAGE_COMPUTE_BIT, nullptr };
		const VkDescriptorSetLayoutCreateInfo trailSetInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr,
			VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR, 10, trailBindings };
		const VkPushConstantRange trailPush{ VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(CleanTrailsPolicy::Constants) };
		if (d.vkCreateDescriptorSetLayout(d.device, &trailSetInfo, nullptr, &d.trailSetLayout) == VK_SUCCESS)
		{
			const VkPipelineLayoutCreateInfo trailLayoutInfo{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &d.trailSetLayout, 1, &trailPush };
			static constexpr const char* kTileNames[2] = { "clean_trails_tiles.spv", "clean_trails_spread.spv" };
			static constexpr const char* kFillNames[2] = { "clean_trails_fill_rgba8.spv", "clean_trails_fill_rgb10a2.spv" };
			d.trailsReady = d.vkCreatePipelineLayout(d.device, &trailLayoutInfo, nullptr, &d.trailPipelineLayout) == VK_SUCCESS &&
				CreateHudPipelinePair(d, hudDir, kTileNames, d.trailPipelineLayout, d.trailTilePipelines) &&
				CreateHudPipelinePair(d, hudDir, kFillNames, d.trailPipelineLayout, d.trailFillPipelines);
			static constexpr const char* kEdgeNames[2] = { "mv_edge_fix_rg16f.spv", "mv_edge_fix_rg32f.spv" };
			static constexpr const char* kCutNames[2] = { "scene_cut_cells.spv", "scene_cut_judge.spv" };
			static constexpr const char* kStampNames[2] = { "scene_cut_stamp_rgba8.spv", "scene_cut_stamp_rgb10a2.spv" };
			d.cutReady = d.trailPipelineLayout != VK_NULL_HANDLE && CreateHudPipelinePair(d, hudDir, kCutNames, d.trailPipelineLayout, d.cutPipelines) &&
				CreateHudPipelinePair(d, hudDir, kStampNames, d.trailPipelineLayout, d.cutStampPipelines);
			static constexpr const char* kLensVectorNames[2] = { "lens_vectors_rg16f.spv", "lens_vectors_rg32f.spv" };
			static constexpr const char* kLensDepthNames[2] = { "lens_depth_r32f.spv", "lens_depth_r32f.spv" };
			d.lensReady = d.trailPipelineLayout != VK_NULL_HANDLE && CreateHudPipelinePair(d, hudDir, kLensVectorNames, d.trailPipelineLayout, d.lensVectorPipelines) &&
				CreateHudPipelinePair(d, hudDir, kLensDepthNames, d.trailPipelineLayout, d.lensDepthPipelines);
			d.edgeFixReady = d.trailPipelineLayout != VK_NULL_HANDLE && CreateHudPipelinePair(d, hudDir, kEdgeNames, d.trailPipelineLayout, d.edgeFixPipelines);
		}

		d.panelsReady = false;
		VkDescriptorSetLayoutBinding panelBindings[8]{};
		for (uint32_t i = 0; i < 8u; ++i)
			panelBindings[i] = { i, i < 4u ? VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE : i == 4u ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1,
				VK_SHADER_STAGE_COMPUTE_BIT, nullptr };
		const VkDescriptorSetLayoutCreateInfo panelSetInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr,
			VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR, 8, panelBindings };
		const VkPushConstantRange panelPush{ VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PanelConstants) };
		if (d.vkCreateDescriptorSetLayout(d.device, &panelSetInfo, nullptr, &d.panelSetLayout) == VK_SUCCESS)
		{
			const VkPipelineLayoutCreateInfo panelLayoutInfo{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &d.panelSetLayout, 1, &panelPush };
			static constexpr const char* kPanelNames[4][2] = { { "panels_seek.spv", "panels_pick.spv" }, { "panels_match.spv", "panels_join.spv" },
				{ "panels_write_rg16f.spv", "panels_write_rg32f.spv" }, { "panels_stamp_rgba8.spv", "panels_stamp_rgb10a2.spv" } };
			VkPipeline pairs[2][2] = {};
			d.panelsReady = d.vkCreatePipelineLayout(d.device, &panelLayoutInfo, nullptr, &d.panelPipelineLayout) == VK_SUCCESS &&
				CreateHudPipelinePair(d, hudDir, kPanelNames[0], d.panelPipelineLayout, pairs[0]) && CreateHudPipelinePair(d, hudDir, kPanelNames[1], d.panelPipelineLayout, pairs[1]) &&
				CreateHudPipelinePair(d, hudDir, kPanelNames[2], d.panelPipelineLayout, d.panelWritePipelines) &&
				CreateHudPipelinePair(d, hudDir, kPanelNames[3], d.panelPipelineLayout, d.panelStampPipelines);
			for (int i = 0; i < 4; ++i)
				d.panelPipelines[i] = pairs[i / 2][i % 2];
		}

		// Optional opt-in HUD by the frame's alpha: four pictures that are read, the one that is written, its words and a sampler
		d.alphaReady = false;
		VkDescriptorSetLayoutBinding bareBindings[7]{};
		for (uint32_t i = 0; i < 7u; ++i)
			bareBindings[i] = { i, i < 4u ? VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE : i == 4u ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : i == 5u ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER :
				VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr };
		const VkDescriptorSetLayoutCreateInfo bareSetInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr,
			VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR, 7, bareBindings };
		const VkPushConstantRange barePush{ VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(AlphaConstants) };
		VkSamplerCreateInfo bareSampling{ VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
		bareSampling.magFilter = bareSampling.minFilter = VK_FILTER_LINEAR;
		bareSampling.addressModeU = bareSampling.addressModeV = bareSampling.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
		if (d.vkCreateDescriptorSetLayout(d.device, &bareSetInfo, nullptr, &d.alphaSetLayout) == VK_SUCCESS &&
			d.vkCreateSampler(d.device, &bareSampling, nullptr, &d.alphaSampler) == VK_SUCCESS)
		{
			const VkPipelineLayoutCreateInfo bareLayoutInfo{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &d.alphaSetLayout, 1, &barePush };
			static constexpr const char* kAlphaNames[2] = { "alpha_count.spv", "alpha_picture.spv" };
			d.alphaReady = d.vkCreatePipelineLayout(d.device, &bareLayoutInfo, nullptr, &d.alphaPipelineLayout) == VK_SUCCESS &&
				CreateHudPipelinePair(d, hudDir, kAlphaNames, d.alphaPipelineLayout, d.alphaPipelines);
		}

		// For the menu's "Record 8 frames": a texture and another one, and what is kept of it
		const VkDescriptorSetLayoutBinding packBindings[3] = { { 0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
			{ 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr }, { 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr } };
		const VkDescriptorSetLayoutCreateInfo packSetInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr,
			VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR, 3, packBindings };
		const VkPushConstantRange packPush{ VK_SHADER_STAGE_COMPUTE_BIT, 0, 36u };
		if (d.vkCreateDescriptorSetLayout(d.device, &packSetInfo, nullptr, &d.packSetLayout) == VK_SUCCESS)
		{
			const VkPipelineLayoutCreateInfo packLayoutInfo{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &d.packSetLayout, 1, &packPush };
			static constexpr const char* kPackNames[2] = { "record_pack.spv", "record_pack.spv" };
			if (d.vkCreatePipelineLayout(d.device, &packLayoutInfo, nullptr, &d.packPipelineLayout) != VK_SUCCESS ||
				!CreateHudPipelinePair(d, hudDir, kPackNames, d.packPipelineLayout, d.packPipelines))
				d.packPipelines[0] = VK_NULL_HANDLE;
		}

		// For light and reflections, with the layout of the copies of the game's depth and motion vectors
		static constexpr const char* kLightCopyNames[2] = { "light_copy.spv", "light_copy.spv" };
		if (!d.pipelineLayout || !CreateHudPipelinePair(d, hudDir, kLightCopyNames, d.pipelineLayout, d.lightCopyPipelines))
			d.lightCopyPipelines[0] = VK_NULL_HANDLE;

		// Optional opt-in HUD alpha blending: as Tier 2, with the real frame before in two more images
		d.hudAlphaReady = false;
		VkDescriptorSetLayoutBinding alphaBindings[6]{};
		for (uint32_t i = 0; i < 6u; ++i)
			alphaBindings[i] = { i, i == 3u ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1,
				VK_SHADER_STAGE_COMPUTE_BIT, nullptr };
		const VkDescriptorSetLayoutCreateInfo alphaSetInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr,
			VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR, 6, alphaBindings };
		if (d.vkCreateDescriptorSetLayout(d.device, &alphaSetInfo, nullptr, &d.hudAlphaSetLayout) == VK_SUCCESS)
		{
			const VkPipelineLayoutCreateInfo alphaLayoutInfo{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1,
				&d.hudAlphaSetLayout, 1, &push };
			static constexpr const char* kAlphaNames[2] = {
				"hud_alpha_composite_rgba8.spv", "hud_alpha_composite_rgb10a2.spv"
			};
			d.hudAlphaReady = d.vkCreatePipelineLayout(d.device, &alphaLayoutInfo, nullptr, &d.hudAlphaPipelineLayout) == VK_SUCCESS &&
				CreateHudPipelinePair(d, hudDir, kAlphaNames, d.hudAlphaPipelineLayout, d.hudAlphaPipelines);
			static constexpr const char* kGrainNames[2] = { "hud_grain_look_rgba8.spv", "hud_grain_look_rgb10a2.spv" };
			d.hudGrainReady = d.hudAlphaReady && CreateHudPipelinePair(d, hudDir, kGrainNames, d.hudPipelineLayout, d.hudGrainPipelines);
			static constexpr const char* kGrainedNames[2] = { "hud_grained_rgba8.spv", "hud_grained_rgb10a2.spv" };
			d.hudGrainedReady = d.hudGrainReady && CreateHudPipelinePair(d, hudDir, kGrainedNames, d.hudPipelineLayout, d.hudGrainedPipelines);
		}

		// Optional Tier 3 Hybrid Tone-Map Matcher pipelines (6 SPIR-V files in the same hud/ directory).
		struct VkToneMatchPushConstants {
			uint32_t width, height;
			float logMin, binsPerOctave;
			uint32_t bins, codes, minimumCount, unused;
		};
		VkDescriptorSetLayoutBinding tmBindings[5] = {
			{ 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
			{ 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
			{ 2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
			{ 3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
			{ 4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
		};
		VkDescriptorSetLayoutCreateInfo tmSetInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr,
			VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR, 5, tmBindings };
		VkPushConstantRange tmPush{ VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(VkToneMatchPushConstants) };
		if (d.vkCreateDescriptorSetLayout(d.device, &tmSetInfo, nullptr, &d.hudTmSetLayout) != VK_SUCCESS)
			return;
		VkPipelineLayoutCreateInfo tmLayoutInfo{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1,
			&d.hudTmSetLayout, 1, &tmPush };
		if (d.vkCreatePipelineLayout(d.device, &tmLayoutInfo, nullptr, &d.hudTmPipelineLayout) != VK_SUCCESS)
			return;

		auto loadTmPipe = [&](const char* fname, VkPipeline& outPipe) -> bool {
			if (!LoadSpirvFileBytes(hudDir / fname, words))
				return false;
			VkShaderModuleCreateInfo modInfo{ VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0,
				words.size() * sizeof(uint32_t), words.data() };
			VkShaderModule mod = VK_NULL_HANDLE;
			if (d.vkCreateShaderModule(d.device, &modInfo, nullptr, &mod) != VK_SUCCESS)
				return false;
			VkComputePipelineCreateInfo pipeInfo{ VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
			pipeInfo.stage = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
				VK_SHADER_STAGE_COMPUTE_BIT, mod, "main", nullptr };
			pipeInfo.layout = d.hudTmPipelineLayout;
			const VkResult res = VulkanPolicy::CreateComputePipeline(d.vkCreateComputePipelines, d.device, VkPipelineCache{}, pipeInfo, &outPipe);
			d.vkDestroyShaderModule(d.device, mod, nullptr);
			return res == VK_SUCCESS;
		};

		if (loadTmPipe("tonemap_clear.spv", d.hudTmPipelines[0]) &&
			loadTmPipe("tonemap_accumulate.spv", d.hudTmPipelines[1]) &&
			loadTmPipe("tonemap_median.spv", d.hudTmPipelines[2]) &&
			loadTmPipe("tonemap_fill.spv", d.hudTmPipelines[3]) &&
			loadTmPipe("tonemap_apply_rgba8.spv", d.hudTmApplyPipelines[0]) &&
			loadTmPipe("tonemap_apply_rgb10a2.spv", d.hudTmApplyPipelines[1]))
		{
			d.hudToneMatchReady = true;
			Log::Info("Vulkan Tier 3 Hybrid Tone-Map Matcher pipelines ready (6/6 SPIR-V)");
		}

		if (loadTmPipe("tonemap_bg_clear.spv", d.hudBgPipelines[0]) &&
			loadTmPipe("tonemap_bg_accum.spv", d.hudBgPipelines[1]) &&
			loadTmPipe("tonemap_bg_solve.spv", d.hudBgPipelines[2]) &&
			loadTmPipe("tonemap_bg_apply_rgba8.spv", d.hudBgApplyPipelines[0]) &&
			loadTmPipe("tonemap_bg_apply_rgb10a2.spv", d.hudBgApplyPipelines[1]))
		{
			d.hudBgReady = true;
			Log::Info("Vulkan Tier 4 3D Bilateral-Grid Tone-Map Matcher pipelines ready (5/5 SPIR-V)");
		}
	}

	bool IsVkToneMapSupported(DXGI_FORMAT bbFormat) noexcept
	{
		return bbFormat == DXGI_FORMAT_R10G10B10A2_UNORM ||
			bbFormat == DXGI_FORMAT_R8G8B8A8_UNORM ||
			bbFormat == DXGI_FORMAT_B8G8R8A8_UNORM;
	}

	bool PollVkVramGuard(const Device& d, Feature& f, uint32_t requestedCount) noexcept
	{
		if (!Plugin::options.vramGuard.load(std::memory_order_relaxed))
		{
			if (f.vramGuard.active || f.vramGuard.stepDown > 0u)
			{
				f.vramGuard.Reset();
				Log::Info("Vulkan: Adaptive VRAM guard disabled by user, restoring full MFG multiplier");
			}
			return false;
		}

		if (!f.vramAdapterChecked)
		{
			f.vramAdapterChecked = true;
			ComPtr<IDXGIFactory4> factory;
			if (d.d3d && SUCCEEDED(CreateDXGIFactory1(IID_PPV_ARGS(&factory))))
			{
				const LUID luid = d.d3d->GetAdapterLuid();
				ComPtr<IDXGIAdapter1> adapter;
				if (SUCCEEDED(factory->EnumAdapterByLuid(luid, IID_PPV_ARGS(&adapter))) && adapter)
					adapter->QueryInterface(IID_PPV_ARGS(&f.vramAdapter));
			}
		}

		if (!f.vramAdapter)
			return false;

		if ((f.vramPollCounter++ & 7u) != 0)
			return f.vramGuard.active;

		DXGI_QUERY_VIDEO_MEMORY_INFO memInfo{};
		if (FAILED(f.vramAdapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &memInfo)) || memInfo.Budget == 0)
			return f.vramGuard.active;

		f.vramUsageMiB = static_cast<uint32_t>(memInfo.CurrentUsage / (1024ull * 1024ull));
		f.vramBudgetMiB = static_cast<uint32_t>(memInfo.Budget / (1024ull * 1024ull));
		if (const auto drift = f.vramDrift.Sample(f.vramUsageMiB, f.vramBudgetMiB, 8u); drift.ready)
		{
			if (drift.warn)
				Log::Warn("Vulkan: VRAM drift check (window {}, {} consecutive rising 240-real-frame windows): {} -> {} MiB ({:+} MiB / {} MiB budget) - possible VRAM leak",
					drift.windowIndex, drift.risingStreak, drift.baselineMiB, drift.currentMiB, drift.deltaMiB, f.vramBudgetMiB);
			else
				Log::Info("Vulkan: VRAM drift baseline (240 real frames post-warmup): {} -> {} MiB ({:+} MiB / {} MiB budget)",
					drift.baselineMiB, drift.currentMiB, drift.deltaMiB, f.vramBudgetMiB);
		}

		const uint64_t nowMs = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
			std::chrono::steady_clock::now().time_since_epoch()).count());
		switch (f.vramGuard.Update(memInfo.CurrentUsage, f.frontBudget.Of(memInfo.Budget, IsGameInFront(), false), requestedCount, nowMs))
		{
		case VulkanPolicy::VramGuardState::Transition::Engaged:
			Log::Warn("Vulkan: Adaptive VRAM guard engaged ({} MiB / {} MiB budget): stepping down MFG by {} to prevent swap stutter",
				f.vramUsageMiB, f.vramBudgetMiB, f.vramGuard.stepDown);
			break;
		case VulkanPolicy::VramGuardState::Transition::Easing:
			Log::Info("Vulkan: Adaptive VRAM guard easing ({} MiB / {} MiB budget): step-down now {}",
				f.vramUsageMiB, f.vramBudgetMiB, f.vramGuard.stepDown);
			break;
		case VulkanPolicy::VramGuardState::Transition::Released:
			Log::Info("Vulkan: Adaptive VRAM guard released ({} MiB / {} MiB budget): restoring full MFG multiplier",
				f.vramUsageMiB, f.vramBudgetMiB);
			break;
		default:
			break;
		}
		return f.vramGuard.active;
	}

	// ------------------------------------------------------------------------------------------ the device

	bool CreatePipelines(Device& d)
	{
		VkSamplerCreateInfo samplerInfo{ VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
		samplerInfo.magFilter = samplerInfo.minFilter = VK_FILTER_NEAREST;
		samplerInfo.addressModeU = samplerInfo.addressModeV = samplerInfo.addressModeW =
			VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;

		VkDescriptorSetLayoutBinding bindings[2] = {
			{ 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
			{ 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
		};
		VkDescriptorSetLayoutCreateInfo setInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr,
			VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR, 2, bindings };
		VkPushConstantRange push{ VK_SHADER_STAGE_COMPUTE_BIT, 0, 16 };

		if (d.vkCreateSampler(d.device, &samplerInfo, nullptr, &d.sampler) != VK_SUCCESS ||
			d.vkCreateDescriptorSetLayout(d.device, &setInfo, nullptr, &d.setLayout) != VK_SUCCESS)
			return false;

		VkPipelineLayoutCreateInfo layoutInfo{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &d.setLayout,
			1, &push };

		if (d.vkCreatePipelineLayout(d.device, &layoutInfo, nullptr, &d.pipelineLayout) != VK_SUCCESS)
			return false;

		for (size_t i = 0; i < VulkanInputCopy::Count; ++i)
		{
			VkShaderModuleCreateInfo moduleInfo{ VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0,
				VulkanInputCopy::Bytes[i], VulkanInputCopy::Modules[i] };
			VkShaderModule module = VK_NULL_HANDLE;

			if (d.vkCreateShaderModule(d.device, &moduleInfo, nullptr, &module) != VK_SUCCESS)
				return false;

			VkComputePipelineCreateInfo pipelineInfo{ VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
			pipelineInfo.stage = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
				VK_SHADER_STAGE_COMPUTE_BIT, module, "main", nullptr };
			pipelineInfo.layout = d.pipelineLayout;

			const VkResult created = VulkanPolicy::CreateComputePipeline(d.vkCreateComputePipelines, d.device, VkPipelineCache{}, pipelineInfo,
				&d.pipelines[i]);
			d.vkDestroyShaderModule(d.device, module, nullptr);

			if (created != VK_SUCCESS)
				return false;
		}

		CreateHudPipelines(d);
		return true;
	}

	// The tensor-core route on the layer's device, on an NVIDIA GPU the hooks gave the NVX extensions: tried once per device,
	// and no failure here is one of the device's, the SPIR-V programs run the layers. Menu: CUDA greyed out when it can't
	// run, as the D3D12 probe does (a Vulkan game never gets that probe). With gDevice.mutex held
	void InstallTensorRoute(Device& d, const VulkanHost::DeviceRecord& record)
	{
		std::string reason;

		if (!d.portInstalled)
		{
			// The layers are the ported model's, XeFG's own DP4a model has none
			reason = "no_port";
			xefg_cuda::ReportVulkan(xefg_cuda::State::Unavailable, 0, 0, 0, reason.c_str());
			Log::Info("Vulkan tensor cores: unavailable, {}", VulkanPolicy::DescribeTensor(reason));
		}
		else if (record.vendor != 0x10DE)
		{
			// Not an NVIDIA GPU: the route was never an option, nothing to report
			reason = "not_nvidia";
		}
		else
		{
			d.tensorInstalled = VulkanTensor::Install(d.d3d.Get(), reason);
		}

		d.tensorReason = d.tensorInstalled ? std::string() : reason;

		auto unknown = Plugin::CudaSupport::Unknown;
		Plugin::cudaSupport.compare_exchange_strong(unknown,
			d.tensorInstalled ? Plugin::CudaSupport::Supported : Plugin::CudaSupport::Unsupported);
	}

	// The cooperative-matrix route on the layer's device, on an AMD RDNA3/RDNA4 (WMMA) or Intel Arc/Battlemage (XMX) GPU
	// the hooks gave VK_KHR_cooperative_matrix: tried once per device, with DP4a SPIR-V fallback on any layer. With gDevice.mutex held
	void InstallCoopMatrixRoute(Device& d, const VulkanHost::DeviceRecord& record)
	{
		std::string coopStatusReason;

		if (!d.portInstalled)
		{
			coopStatusReason = "no_port";
			xefg_cuda::ReportCoopMatrix(xefg_cuda::State::Unavailable, 0, 0, 0, 0, coopStatusReason.c_str());
			Log::Info("Vulkan cooperative matrix: unavailable, {}", VulkanPolicy::DescribeCoopMatrix(coopStatusReason));
		}
		else if (!record.coopMatrixExtensions || !record.coopShaderInt8)
		{
			// Cooperative matrix shaders require VK_KHR_cooperative_matrix + shaderInt8 enabled on the VkDevice.
			coopStatusReason = "no_extensions";
		}
		else
		{
			// Native Vulkan keeps the standard accumulator layout on every driver.
			d.coopInstalled = VulkanCoopMat::Install(d.d3d.Get(), coopStatusReason, xvk::MatCLayout::Unknown,
				record.coopSubgroupSizeControl, record.coopComputeFullSubgroups);
		}

		d.coopReason = d.coopInstalled ? std::string() : coopStatusReason;

		auto unknown = Plugin::WmmaSupport::Unknown;
		Plugin::wmmaSupport.compare_exchange_strong(unknown,
			d.coopInstalled ? Plugin::WmmaSupport::Supported : Plugin::WmmaSupport::Unsupported);
	}

	// ACO's kernels for the U-Net: there where the option was on when the game made its device, and idle until a picture with the XMX model. With gDevice.mutex held
	void InstallAcoRoute(Device& d, const VulkanHost::DeviceRecord& record, const LUID& adapter, uint32_t deviceId)
	{
		const char* why = record.acoReason;
		if (record.aco)
		{
			xvk::AcoOptions options;
			options.pack = MfgKernels::ProgramsDirectory() / L"wmma" / L"unet_chain" / L"aco" / L"aco_unet.bin";
			options.log = +[](const char* stage, const std::string& fields) noexcept {
				try { Log::Info("{} {},\"api\":\"vulkan\"", stage, fields); } catch (...) {}
			};
			options.begin = &xefg_wmma::ArmAcoVulkan;
			options.settled = &xefg_wmma::DisarmAcoVulkan;
			wchar_t test[MAX_PATH]{};
			if (const DWORD n = GetEnvironmentVariableW(L"XEFG_ACO_VULKAN_TEST", test, MAX_PATH);
				n != 0u && n < MAX_PATH && d.driverIsCpu)
			{
				// The folder, and behind a | the fault that its kernels make
				std::wstring folder(test, n);
				if (const auto bar = folder.find(L'|'); bar != std::wstring::npos)
				{
					options.wrong = bar + 1u < folder.size() ? static_cast<uint32_t>(folder[bar + 1u] - L'0') : 0u;
					folder.resize(bar);
				}
				options.standIns = folder;
			}
			why = xvk::InstallAco(d.d3d.Get(), options);
		}
		if (why && (record.aco || xefg_wmma::AcoVulkanWanted()))
			Log::Info("aco_unet_vulkan \"state\":\"not_here\",\"reason\":\"{}\"", why);
		xefg_wmma::BeginAcoVulkan(adapter, deviceId, why);
	}

	// The layer's device on the game's, XeFG with its model, and the copy pipelines. With gDevice.mutex held
	bool PrepareDevice(Device& d)
	{
		VulkanHost::DeviceRecord record;

		if (!VulkanHost::Find(d.device, record))
		{
			d.reason = NotPreparedReason(d.physical);
			return false;
		}

		d.physical = record.physical;
		d.instance = record.instance;
		d.gipa = record.gipa;
		d.family = record.family;
		d.vendor = record.vendor;

		auto gdpa = reinterpret_cast<PFN_vkGetDeviceProcAddr>(d.gipa(d.instance, "vkGetDeviceProcAddr"));

		if (!gdpa)
		{
			d.reason = "device_functions";
			return false;
		}

		bool complete = true;

#define VULKAN_RUNTIME_LOAD(name)                                          \
	d.name = reinterpret_cast<PFN_##name>(gdpa(d.device, #name));          \
	complete &= d.name != nullptr;
		VULKAN_RUNTIME_FNS(VULKAN_RUNTIME_LOAD)
#undef VULKAN_RUNTIME_LOAD

		if (!complete)
		{
			d.reason = "device_functions";
			return false;
		}

		// Optional timestamp query support for per-stage GPU profiler (never blocks init if unavailable)
		d.vkCreateQueryPool = reinterpret_cast<PFN_vkCreateQueryPool>(gdpa(d.device, "vkCreateQueryPool"));
		d.vkDestroyQueryPool = reinterpret_cast<PFN_vkDestroyQueryPool>(gdpa(d.device, "vkDestroyQueryPool"));
		d.vkCmdResetQueryPool = reinterpret_cast<PFN_vkCmdResetQueryPool>(gdpa(d.device, "vkCmdResetQueryPool"));
		d.vkCmdWriteTimestamp = reinterpret_cast<PFN_vkCmdWriteTimestamp>(gdpa(d.device, "vkCmdWriteTimestamp"));
		d.vkGetQueryPoolResults = reinterpret_cast<PFN_vkGetQueryPoolResults>(gdpa(d.device, "vkGetQueryPoolResults"));
		LUID dp4aAdapterLuid{};
		uint32_t dp4aDeviceId = 0u;
		uint32_t vkDriverVersion = 0u;
		if (const auto getProps2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
			d.gipa(d.instance, "vkGetPhysicalDeviceProperties2")))
		{
			VkPhysicalDeviceIDProperties idProps{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES };
			VkPhysicalDeviceProperties2 p2{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &idProps };
			getProps2(d.physical, &p2);
			d.timestampPeriodNs = p2.properties.limits.timestampPeriod;
			dp4aDeviceId = p2.properties.deviceID;
			d.driverIsCpu = p2.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU;
			if (dp4aDeviceId == 0u && d.driverIsCpu)
				dp4aDeviceId = 1u; // Mesa's software one has no number, and without one there's no crash latch
			vkDriverVersion = p2.properties.driverVersion;
			d.gpuName = p2.properties.deviceName;
			d.driverVersion = p2.properties.driverVersion;
			if (idProps.deviceLUIDValid)
			{
				std::memcpy(&dp4aAdapterLuid, idProps.deviceLUID, sizeof(dp4aAdapterLuid));
				std::memcpy(&d.card, idProps.deviceLUID, sizeof(d.card));
			}
		}
		xefg_dp4a_perf::SetLogFunction(+[](const char* stage, const std::string& fields) noexcept {
			try
			{
				if (!stage) return;
				if (fields.find("\"api\":") != std::string::npos)
					Log::Info("{} {}", stage, fields);
				else if (!fields.empty())
					Log::Info("{} {},\"api\":\"vulkan\"", stage, fields);
				else
					Log::Info("{} \"api\":\"vulkan\"", stage);
			}
			catch (...) {}
		});
		xefg_dp4a_perf::InitCrashLatch(dp4aAdapterLuid, dp4aDeviceId);
		if (const auto getQueueProps = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(
			d.gipa(d.instance, "vkGetPhysicalDeviceQueueFamilyProperties")))
		{
			uint32_t qCount = 0;
			getQueueProps(d.physical, &qCount, nullptr);
			if (qCount > 0)
			{
				std::vector<VkQueueFamilyProperties> qProps(qCount);
				getQueueProps(d.physical, &qCount, qProps.data());
				uint32_t validBits = 0u;
				for (const auto& qp : qProps)
				{
					if ((qp.queueFlags & VK_QUEUE_GRAPHICS_BIT) && qp.timestampValidBits > 0u)
					{
						validBits = qp.timestampValidBits;
						break;
					}
					if (validBits == 0u && qp.timestampValidBits > 0u)
						validBits = qp.timestampValidBits;
				}
				d.timestampValidBits = validBits;
			}
		}
		if (const auto getFmtProps = reinterpret_cast<PFN_vkGetPhysicalDeviceFormatProperties>(
			d.gipa(d.instance, "vkGetPhysicalDeviceFormatProperties")))
		{
			VkFormatProperties fp{};
			getFmtProps(d.physical, VK_FORMAT_B8G8R8A8_UNORM, &fp);
			d.bgra8StorageSupported = (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) != 0;
			if (!d.bgra8StorageSupported)
				Log::Info("Vulkan HUD: BGRA8_UNORM lacks STORAGE_IMAGE_BIT; using zero-copy RGBA8_UNORM mutable view fallback");
		}

		if (!VulkanPrograms::Installed().Usable())
		{
			d.reason = "no_vulkan_models";
			return false;
		}

		if (!XeFG::Load())
		{
			d.reason = "no_xefg";
			return false;
		}

		xvk::DeviceDesc desc;
		desc.instance = d.instance;
		desc.physicalDevice = d.physical;
		desc.device = d.device;
		desc.getInstanceProcAddr = d.gipa;
		desc.programModule = SelfModule();
		desc.recorded = true;
		desc.recordedFamily = d.family;
		// What the hooks enabled for the tensor-core route, NVIDIA GPUs only
		desc.tensorExtensions = record.tensorExtensions;
		desc.binaryImportSpec = record.binaryImportSpec;
		desc.imageViewHandleSpec = record.imageViewHandleSpec;
		// What the hooks enabled for the VK_KHR_cooperative_matrix route (AMD WMMA / Intel XMX)
		desc.coopMatrixExtensions = record.coopMatrixExtensions;
		desc.coopMatrixSpec = record.coopMatrixSpec;
		desc.pipelineExecutableProperties = record.pipelineExecutableProperties;
		desc.subgroupSizeControlEnabled = record.coopSubgroupSizeControl;
		desc.computeFullSubgroupsEnabled = record.coopComputeFullSubgroups;
		desc.shaderInt16Enabled = record.shaderInt16;
		desc.storageImageWriteWithoutFormatEnabled = record.storageImageWriteWithoutFormat;
		d.anyFormatWrites = record.storageImageWriteWithoutFormat;
		desc.storageImageExtendedFormatsEnabled = record.storageImageExtendedFormats;
		desc.rewrittenWarpEnabled = Plugin::options.rewrittenWarp.load(std::memory_order_relaxed);
		desc.rewrittenWarpAllEnabled = Plugin::options.rewrittenWarpAll.load(std::memory_order_relaxed);
		{
			const int anyAmd = PerfEnvSwitch(L"XEFG_VK_WARP_ANY_AMD");
			desc.warpAnyAmd = anyAmd >= 0 ? anyAmd == 1 : Plugin::options.vulkanWarpAnyAmd.load(std::memory_order_relaxed);
		}
		ReadCrashLatch(kOpticalLatchFile, d.opticalLatch, dp4aDeviceId, vkDriverVersion);
		if (d.opticalLatch.decision == xefg_crash_latch::CrashLatchDecision::LatchedOff)
			d.opticalLatch.CountFallback([](const auto& record) { WriteCrashLatch(kOpticalLatchFile, record); });
		d.opticalLatchArmed = false;
		d.opticalLatchCleared = false;
		ReadCrashLatch(kSharpUiLatchFile, d.sharpUiLatch, dp4aDeviceId, vkDriverVersion);
		if (d.sharpUiLatch.decision == xefg_crash_latch::CrashLatchDecision::LatchedOff)
			d.sharpUiLatch.CountFallback([](const auto& record) { WriteCrashLatch(kSharpUiLatchFile, record); });
		d.sharpUiLatchArmed = false;
		d.sharpUiProven = 0u;
		desc.opticalComposeEnabled = Plugin::options.opticalCompose.load(std::memory_order_relaxed) || Plugin::CleanerUiMayRun();
		desc.opticalComposeCrashLatched = (d.opticalLatch.decision == xefg_crash_latch::CrashLatchDecision::LatchedOff);

		if (FAILED(xvk::CreateDevice(desc, IID_PPV_ARGS(&d.d3d))) || !d.d3d)
		{
			Plugin::vulkanDp4aPerfState.store(Plugin::VulkanDp4aPerfState::Unavailable, std::memory_order_release);
			d.reason = "xvk_device";
			return false;
		}
		ApplyLivePerfOptions(d.d3d.Get());
		xvk::SetSharpHudCrashLatched(d.d3d.Get(), d.sharpUiLatch.decision == xefg_crash_latch::CrashLatchDecision::LatchedOff);
		{
			const int fn = PerfEnvSwitch(L"XEFG_FAST_NETWORKS");
			xvk::SetFastNetworksEnvOverride(d.d3d.Get(), fn >= 0, fn == 1);
		}
		Plugin::vulkanDp4aPerfState.store(
			Plugin::VulkanDp4aPerfStateFor(d.d3d != nullptr, xvk::HasFlowUpProgram(d.d3d.Get())),
			std::memory_order_release);

		ExecuteGuard::SetLog(+[](const char* stage, const std::string& fields) noexcept {
			try { Log::Info("{} {}", stage, fields); } catch (...) {}
		});
		const bool mfgYielded = ExecuteGuard::CheckForeignMods();

		// Publishing the ported model patches libxess_fg.dll process wide, so it runs before the first context. It is
		// installed even when the menu selects the DP4a model, so switching the path needs no new process
		d.portInstalled = !mfgYielded && MfgKernels::Install(XeFG::Module());

		if (d.vendor != 0)
			Plugin::gpuVendorId.store(d.vendor, std::memory_order_relaxed);

		if (!mfgYielded)
		{
			InstallTensorRoute(d, record);
			InstallCoopMatrixRoute(d, record);
			InstallAcoRoute(d, record, dp4aAdapterLuid, dp4aDeviceId);
		}

		{
			const auto curPath = Plugin::options.path.load(std::memory_order_relaxed);
			const bool vkDp4aReady = Plugin::VulkanDp4aPerfReady(d.d3d != nullptr, xvk::HasFlowUpProgram(d.d3d.Get()));
			const auto resolved = Plugin::ResolveEffectivePath(
				curPath, d.vendor, false, d.tensorInstalled, d.coopInstalled, d.portInstalled, vkDp4aReady);
			if (resolved != curPath)
			{
				if (Plugin::options.pathExplicit.load(std::memory_order_relaxed))
					Plugin::RecordPathFallback(curPath, resolved);
				Plugin::options.path.store(resolved, std::memory_order_relaxed);
				Log::Warn("Vulkan: model '{}' is not supported on GPU vendor {:#06x}; automatically switched to '{}'",
					Plugin::PathName(curPath), d.vendor, Plugin::PathName(resolved));
			}
		}

		if (!CreatePipelines(d))
		{
			d.reason = "copy_pipelines";
			return false;
		}

		d.ready = true;
		d.reason.clear();

		Plugin::CheckNgxOtaOverrideOnce();
		Log::Info("Vulkan XeMFG ready on queue family {}, vendor {:#06x}: {} programs, ported model {}, tensor cores {}, coopmat {}, up to {}x",
			d.family, d.vendor, VulkanPrograms::Installed().programs.size(), d.portInstalled ? "installed" : "not available",
			d.tensorInstalled ? "ready" : "not available", d.coopInstalled ? "ready" : "not available", MaxGenerated + 1);

		return true;
	}

	// A refusal is final for the device. With gDevice.mutex held
	bool EnsureDevice(Device& d)
	{
		if (d.ready)
			return true;

		if (!d.initialized)
		{
			d.reason = "not_initialized";
			Publish(d);
			return false;
		}

		if (d.reason != "not_initialized" && d.reason != "pending")
			return false;

		const bool prepared = stack_room::Do("the Vulkan runtime's start", [&d] { return PrepareDevice(d); });
		Publish(d);

		return prepared;
	}

	// ------------------------------------------------------------------------------------------- the images

	HRESULT CreateTexture(ID3D12Device* d3d, uint32_t width, uint32_t height, DXGI_FORMAT format,
		ComPtr<ID3D12Resource>& out)
	{
		out.Reset();

		D3D12_HEAP_PROPERTIES heap{ D3D12_HEAP_TYPE_DEFAULT };
		D3D12_RESOURCE_DESC desc{ D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, width, height, 1, 1, format, { 1, 0 },
			D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS };

		return d3d->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc,
			D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, nullptr, IID_PPV_ARGS(&out));
	}

	DXGI_FORMAT ColorFormat(const NgxResource* resource)
	{
		return resource ? static_cast<DXGI_FORMAT>(VulkanPolicy::ColorFormat(static_cast<uint32_t>(resource->format)).dxgi)
		                : DXGI_FORMAT_UNKNOWN;
	}

	// The model this evaluation runs: the ported one unless the menu picks DP4a or the port isn't there. Intel GPUs never
	// get here, so XeFG's own XMX network (17) isn't an option
	bool VulkanDp4aReady(const Device& d, bool ignoreLatch = false) noexcept
	{
		return Plugin::VulkanDp4aPerfReady(d.d3d != nullptr, d.d3d && xvk::HasFlowUpProgram(d.d3d.Get())) &&
			!xefg_dp4a_perf::IsDisabledByEnv() &&
			(ignoreLatch || !xefg_dp4a_perf::IsDegradedToFallback());
	}

	Plugin::Path EffectiveVulkanPath(const Device& d, bool ignoreLatch = false)
	{
		return Plugin::ResolveEffectivePath(
			Plugin::options.path.load(std::memory_order_relaxed),
			d.vendor,
			d.vendor == 0x8086u && d.coopInstalled,
			d.tensorInstalled,
			d.coopInstalled,
			d.portInstalled,
			VulkanDp4aReady(d, ignoreLatch));
	}

	int32_t WantedModel(const Device& d)
	{
		const auto eff = EffectiveVulkanPath(d);
		return (d.portInstalled && eff != Plugin::Path::Fallback && eff != Plugin::Path::Dp4aPerformance) ? MfgKernels::MfgModel : MfgKernels::Dp4aModel;
	}

	// The tensor-core route replaces layers while the ported model runs on the CUDA path (VulkanPolicy::UseTensorCores).
	// The path can change without a new context, CUDA, WMMA, and XMX Port run the same model and only what executes the
	// layers differs, so this is set on every batch. A layer the route can't take stays a SPIR-V program in the same frame
	void DrainRetiredFeaturesLocked(Device& d, uint64_t timeoutNs) noexcept;

	void ApplyTensorGate(const Device& d, int32_t model)
	{
		const auto path = EffectiveVulkanPath(d);
		const bool portModel = model == MfgKernels::MfgModel;
		const bool on = d.tensorInstalled && VulkanPolicy::UseTensorCores(portModel,
			path == Plugin::Path::Cuda, path == Plugin::Path::XmxNative);

		xvk::SetTensorCoresEnabled(d.d3d.Get(), on);

		if (gTensorGate.exchange(on) != on)
			Log::Info("Vulkan tensor cores: {}", on ? "on, the CUDA path runs the int8 layers on the tensor cores" : "off");

		// Native XeFG XMX is D3D12 Intel-only; on Vulkan, XMX (native) only maps to Intel cooperative-matrix hardware.
		const bool intelNativeXmx = (path == Plugin::Path::XmxNative && d.vendor == 0x8086);
		const bool coopOn = !on && d.coopInstalled && VulkanPolicy::UseCoopMatrix(portModel,
			path == Plugin::Path::XmxPort, intelNativeXmx, path == Plugin::Path::Cuda,
			path == Plugin::Path::Wmma);

		xvk::SetCoopMatrixEnabled(d.d3d.Get(), coopOn);

		if (gCoopGate.exchange(coopOn) != coopOn)
		{
			SetModelName(model);
			Log::Info("Vulkan cooperative matrix (WMMA/XMX): {}",
				coopOn ? "on, VK_KHR_cooperative_matrix runs the int8 layers on hardware matrix units" : "off");
		}
	}

	// The network the menu and OptiScaler show for the model that runs
	Plugin::Network NetworkOf(int32_t model)
	{
		if (model != MfgKernels::MfgModel)
			return EffectiveVulkanPath(gDevice) == Plugin::Path::Dp4aPerformance
				? Plugin::Network::Dp4aPerformance
				: Plugin::Network::Fallback;

		// The route turns itself off after a driver fault, then the layers are the SPIR-V ones
		if (gTensorGate.load() && xefg_cuda::VulkanActive())
			return Plugin::Network::Cuda;

		if (gCoopGate.load() && xefg_cuda::CoopMatrixActive() &&
			(Plugin::options.path.load() == Plugin::Path::Wmma || gDevice.vendor == 0x1002))
			return Plugin::Network::Wmma;

		return Plugin::Network::XmxPort;
	}

	// The game's image without its interface and its UI texture come and go (menus, cut scenes). XeFG takes what each frame gives, so its
	// context stays, which takes about 100 ms to make again, and only the copies follow (after MFG Unlock 2.0.0). The copies are kept for the
	// next time. The frame before has other inputs then, so the pair starts again. An image that can't be made is done without
	void EnsurePlanes(Device& d, Feature& f, const NgxResource* hudless, DXGI_FORMAT hudlessFormat, const NgxResource* ui, DXGI_FORMAT uiFormat)
	{
		bool changed = f.hudlessFormat != hudlessFormat || f.uiFormat != uiFormat;
		const auto ensure = [&](const NgxResource* source, DXGI_FORMAT format, ComPtr<ID3D12Resource>& plane, bool& has) {
			if (!source || format == DXGI_FORMAT_UNKNOWN)
				return false;
			if (plane)
			{
				const D3D12_RESOURCE_DESC desc = plane->GetDesc();
				if (desc.Width == source->width && desc.Height == source->height && desc.Format == format)
					return false;
			}
			plane.Reset();
			has = false;
			changed = true;
			CreateTexture(d.d3d.Get(), source->width, source->height, format, plane);
			return true;
		};
		for (Slot& slot : f.slots)
		{
			if (ensure(hudless, hudlessFormat, slot.hudless, slot.hasHudless))
				slot.hudlessView = slot.hudless ? xvk::StorageImageView(slot.hudless.Get(), static_cast<VkFormat>(
					VulkanPolicy::ColorStorageViewFormat(static_cast<uint32_t>(f.format), gDevice.bgra8StorageSupported))) : VK_NULL_HANDLE;
			ensure(ui, uiFormat, slot.ui, slot.hasUi);
		}
		if (!changed)
			return;
		f.hudlessFormat = hudlessFormat;
		f.uiFormat = uiFormat;
		f.havePrevious = false;
		f.hudTierState.NotifyTransition(GetTickCount64());
		LogVkOverlayExit(f);
		if (++f.planeChanges <= 8u || f.planeChanges % 600u == 0u)
			Log::Info("Vulkan XeFG inputs: HUDless {}, UI texture {} (change {})", hudlessFormat != DXGI_FORMAT_UNKNOWN,
				uiFormat != DXGI_FORMAT_UNKNOWN, f.planeChanges);
	}

	// The images of one feature: back buffer size and format, depth size (the motion vectors are resampled to it). XeFG's
	// context is destroyed and created again when any of them changes. Inside the recording: XeFG creates its resources and
	// uploads at Init
	bool EnsureFeature(Device& d, Feature& f, const Inputs& in, bool inverted, bool jittered,
		const NgxResource* contextHudless = nullptr, const NgxResource* contextUi = nullptr)
	{
		const auto& bb = *in.backbuffer;
		const auto& depth = *in.depth;
		const auto& motion = *in.motion;

		const auto color = VulkanPolicy::ColorFormat(static_cast<uint32_t>(bb.format));

		if (color.dxgi == VulkanPolicy::Dxgi::Unknown)
		{
			f.fault = "backbuffer_format_" + std::to_string(static_cast<int>(bb.format));
			return false;
		}

		const auto format = static_cast<DXGI_FORMAT>(color.dxgi);
		const auto motionFormat = static_cast<DXGI_FORMAT>(VulkanPolicy::MotionFormat(static_cast<uint32_t>(motion.format)));
		// Identify context and allocate slot textures from what the game supplies (contextHudless/contextUi),
		// not the active HUD tier, so tier transitions never trigger ~100ms context recreations or null derefs.
		const NgxResource* hlSrc = contextHudless ? contextHudless : in.hudless;
		const NgxResource* uiSrc = contextUi ? contextUi : in.ui;
		const DXGI_FORMAT hudlessFormat = ColorFormat(hlSrc);
		const DXGI_FORMAT uiFormat = ColorFormat(uiSrc);
		const int32_t uiAlpha = Plugin::options.uiAlphaMode.load(std::memory_order_relaxed);
		uint32_t wantedUiMode = XEFGD_UI_MODE_AUTO;
		if (uiFormat != DXGI_FORMAT_UNKNOWN)
		{
			if (uiAlpha == 1)
				wantedUiMode = XEFGD_UI_MODE_UI_TEXTURE;
			else if (uiAlpha == 2)
				wantedUiMode = XEFGD_UI_MODE_UI_TEXTURE_PREMULTIPLIED;
		}
		const int32_t model = WantedModel(d);
		const uint32_t sharpUi = d.d3d && xvk::IsOpticalComposeActive(d.d3d.Get()) &&
			d.sharpUiLatch.decision != xefg_crash_latch::CrashLatchDecision::LatchedOff ? WantedSharpUi(d.d3d.Get()) : 0u;

		const bool curved = CurvedFrames::gOn.load(std::memory_order_relaxed) || StillShadows::gOn.load(std::memory_order_relaxed);

		ApplyTensorGate(d, model);

		const auto path = static_cast<int32_t>(Plugin::options.path.load());
		if (path != f.loggedPath)
		{
			f.loggedPath = path;
			f.createFailed = false;
			SetModelName(model);
		}

		const bool sameSettings = f.width == bb.width && f.height == bb.height && f.format == format &&
			f.depthWidth == depth.width && f.depthHeight == depth.height && f.motionFormat == motionFormat &&
			f.uiMode == wantedUiMode && f.inverted == inverted && f.jittered == jittered && f.model == model &&
			!(sharpUi & ~f.sharpUi) && (f.curved || !curved);

		if (sameSettings)
		{
			if (f.context)
			{
				EnsurePlanes(d, f, hlSrc, hudlessFormat, uiSrc, uiFormat);
				return true;
			}
			if (!f.initFault.empty())
			{
				f.fault = f.initFault;
				return false;
			}
			if (f.createFailed)
				return false;
		}
		f.initFault.clear();

		if (f.context)
		{
			const bool idle = !d.d3d || xvk::WaitRecordedIdle(d.d3d.Get(), 150'000'000ull);
			if (idle)
			{
				DrainRetiredFeaturesLocked(d, 0ull);
				CallXeFG("Destroy", [&] { return XeFG::Destroy(f.context); });
			}
			else
			{
				Log::Warn("Vulkan: context settings change idle wait timed out (150 ms); deferring old XeFG context destroy");
				d.retiredFeatures.push_back({ VK_NULL_HANDLE, f.context });
			}
			f.context = nullptr;
		}

		// Clean resume after a successful resize/settings change following any prior stall or failure (RTX-Encore)
		f.havePrevious = false;
		f.createFailed = false;
		f.consecutiveFailures = 0;
		f.stallCooldownBatches = 0;
		f.hudlessMismatchLogged = false;
		f.uiMode = wantedUiMode;
		f.width = bb.width;
		f.height = bb.height;
		f.format = format;
		f.depthWidth = depth.width;
		f.depthHeight = depth.height;
		f.motionFormat = motionFormat;
		f.inverted = inverted;
		f.jittered = jittered;
		f.model = model;
		f.sharpUi = sharpUi;
		f.curved = curved;

		ID3D12Device* d3d = d.d3d.Get();
		const VkFormat motionView = motionFormat == DXGI_FORMAT_R32G32_FLOAT ? VK_FORMAT_R32G32_SFLOAT
		                                                                     : VK_FORMAT_R16G16_SFLOAT;

		for (Slot& slot : f.slots)
		{
			slot = {};

			if (FAILED(CreateTexture(d3d, f.width, f.height, format, slot.backbuffer)) ||
				FAILED(CreateTexture(d3d, f.depthWidth, f.depthHeight, DXGI_FORMAT_R32_FLOAT, slot.depth)) ||
				FAILED(CreateTexture(d3d, f.depthWidth, f.depthHeight, motionFormat, slot.motion)))
			{
				f.fault = "input_images";
				f.createFailed = true;
				return false;
			}

			const VkFormat vkColorView = static_cast<VkFormat>(
				VulkanPolicy::ColorStorageViewFormat(static_cast<uint32_t>(format), gDevice.bgra8StorageSupported));
			slot.bbView = xvk::StorageImageView(slot.backbuffer.Get(), vkColorView);
			slot.depthView = xvk::StorageImageView(slot.depth.Get(), VK_FORMAT_R32_SFLOAT);
			slot.motionView = xvk::StorageImageView(slot.motion.Get(), motionView);

			if (!slot.depthView || !slot.motionView)
			{
				f.fault = "input_views";
				f.createFailed = true;
				return false;
			}
		}

		const VkFormat vkOutColorView = static_cast<VkFormat>(
			VulkanPolicy::ColorStorageViewFormat(static_cast<uint32_t>(format), gDevice.bgra8StorageSupported));
		for (size_t i = 0; i < f.outputs.size(); ++i)
		{
			if (FAILED(CreateTexture(d3d, f.width, f.height, format, f.outputs[i])))
			{
				f.fault = "output_images";
				f.createFailed = true;
				return false;
			}
			f.outputViews[i] = xvk::StorageImageView(f.outputs[i].Get(), vkOutColorView);
		}

		// Reset lazy Tier 3 Tone-Map Matcher resources on feature recreation (re-allocated lazily only if Tier 3 needs them)
		f.hudTmResourcesReady = false;
		f.hudTmHistogram.Reset();
		f.hudTmHistogramBuf = VK_NULL_HANDLE;
		f.hudTmLut.Reset();
		f.hudTmLutBuf = VK_NULL_HANDLE;
		f.trailWords.Reset();
		f.trailWordsBuf = VK_NULL_HANDLE;
		f.edgeMotion.Reset();
		f.edgeMotionView = VK_NULL_HANDLE;
		f.edgeLogged = 0u;
		f.panelWords.Reset();
		f.panelBack.Reset();
		f.panelWordsBuf = f.panelBackBuf = VK_NULL_HANDLE;
		f.panelFound = nullptr;
		f.panelsTold = 0u;
		f.alphaWords.Reset();
		f.alphaBack.Reset();
		f.alphaWordsBuf = f.alphaBackBuf = VK_NULL_HANDLE;
		f.alphaCounted = nullptr;
		f.alphaBase = {};
		f.cutWords.Reset();
		f.cutBack.Reset();
		f.cutWordsBuf = f.cutBackBuf = VK_NULL_HANDLE;
		f.cutFound = nullptr;
		f.cutTold = 0u;
		f.cutLooked = false;

		// Allocate 3-tier HUD compute resources (R8_UINT static map + 16-byte GPU counter + 2-slot mapped readback)
		f.hudResourcesReady = false;
		f.staticCountTex.Reset();
		f.staticCountView = VK_NULL_HANDLE;
		f.cameraWatch.Drop();
		f.cameraRows.Reset();
		f.cameraMapped = nullptr;
		f.cameraBytes = 0;
		f.hudCounterGpu.Reset();
		f.hudCounterGpuBuf = VK_NULL_HANDLE;
		for (uint32_t i = 0; i < VulkanPolicy::kVkHudReadbackSlots; ++i)
		{
			f.hudCounterReadback[i].Reset();
			f.hudCounterReadbackBuf[i] = VK_NULL_HANDLE;
			f.hudMappedReadback[i] = nullptr;
			f.hudReadbackHasDiff[i] = false;
			f.hudReadbackDiffFromToneMatch[i] = false;
			f.hudReadbackHasStatic[i] = false;
			f.hudReadbackLooked[i] = f.hudReadbackByGrain[i] = false;
		}
		f.hudGrain = {};
		f.hudRealFrameCount = 0;
		f.hudDiffGuardFrameCounter = 0;
		f.hudReadbackSlot = 0;

		if (d.hudPipelinesReady && SUCCEEDED(CreateTexture(d3d, f.width, f.height, DXGI_FORMAT_R8_UINT, f.staticCountTex)))
		{
			f.staticCountView = xvk::StorageImageView(f.staticCountTex.Get(), VK_FORMAT_R8_UINT);
			D3D12_RESOURCE_DESC bufDesc{};
			bufDesc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
			bufDesc.Width = 16;
			bufDesc.Height = 1;
			bufDesc.DepthOrArraySize = 1;
			bufDesc.MipLevels = 1;
			bufDesc.SampleDesc.Count = 1;
			bufDesc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;

			D3D12_RESOURCE_DESC gpuBufDesc = bufDesc;
			gpuBufDesc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
			D3D12_HEAP_PROPERTIES defaultHeap{ D3D12_HEAP_TYPE_DEFAULT };
			D3D12_HEAP_PROPERTIES readbackHeap{ D3D12_HEAP_TYPE_READBACK };

			bool ok = (f.staticCountView != VK_NULL_HANDLE) &&
				SUCCEEDED(d3d->CreateCommittedResource(&defaultHeap, D3D12_HEAP_FLAG_NONE, &gpuBufDesc,
					D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&f.hudCounterGpu)));
			if (ok)
				f.hudCounterGpuBuf = xvk::BufferOf(f.hudCounterGpu.Get());
			ok = ok && (f.hudCounterGpuBuf != VK_NULL_HANDLE);

			for (uint32_t i = 0; ok && i < VulkanPolicy::kVkHudReadbackSlots; ++i)
			{
				ok = SUCCEEDED(d3d->CreateCommittedResource(&readbackHeap, D3D12_HEAP_FLAG_NONE, &bufDesc,
					D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&f.hudCounterReadback[i])));
				if (ok)
				{
					f.hudCounterReadbackBuf[i] = xvk::BufferOf(f.hudCounterReadback[i].Get());
					void* mapped = nullptr;
					const D3D12_RANGE range{ 0, 16 };
					ok = (f.hudCounterReadbackBuf[i] != VK_NULL_HANDLE) &&
						SUCCEEDED(f.hudCounterReadback[i]->Map(0, &range, &mapped)) && mapped != nullptr;
					if (ok)
						f.hudMappedReadback[i] = static_cast<const uint32_t*>(mapped);
				}
			}
			f.hudResourcesReady = ok;
		}

		if (!f.allocator && FAILED(d3d->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&f.allocator))))
		{
			f.fault = "allocator";
			f.createFailed = true;
			return false;
		}

		// Process wide, they also affect other XeFG contexts. Must happen before the context picks its model
		XeFG::SetMaxInterpolatedFrames(MaxGenerated);
		XeFG::OverrideModel(model);

		const auto missingBefore = xvk::MissingProgramCount();
		xefgd_handle_t context = nullptr;
		// Before XeFG builds its pipelines: a driver that crashes compiling one of the rewritten shaders must be latched too
		const bool latchArmedHere = ArmWarpLatch(gDevice);
		const bool sharpUiArmedHere = ArmSharpUiLatch(gDevice, WantedSharpUi(gDevice.d3d.Get()));
		const auto dropLatch = [&] {
			if (sharpUiArmedHere)
			{
				DeleteCrashLatch(kSharpUiLatchFile);
				gDevice.sharpUiLatchArmed = false;
			}
			if (!latchArmedHere) return; // no context, no crash
			DeleteCrashLatch(kOpticalLatchFile);
			gDevice.opticalLatchArmed = false;
		};
		xvk::SetOpticalOutput(d3d, VulkanPolicy::OpticalOutputBits(static_cast<uint32_t>(format)), inverted ? 1 : 0, model);
		xefgd_result_t result = stack_room::Do("XeFG's context", [&] { return CallXeFG("CreateContext", [&] { return XeFG::CreateContext(d3d, &context); }); });

		if (result != XEFGD_RESULT_SUCCESS || !context)
		{
			dropLatch();
			f.fault = "create_context_" + std::to_string(result);
			f.createFailed = true;
			return false;
		}

		XeFG::SetLoggingCallback(context, XEFGD_LOGGING_LEVEL_INFO, &XeFGLog);

		xefgd_init_params_t init{};
		init.outputResolution = { f.width, f.height };
		init.backBufferFormat = static_cast<uint32_t>(format);
		init.initFlags = (inverted ? XEFGD_INIT_FLAG_INVERTED_DEPTH : 0) | (jittered ? XEFGD_INIT_FLAG_JITTERED_MV : 0);
		init.maxInterpolatedFrames = MaxGenerated;
		init.creationNodeMask = init.visibleNodeMask = 1;
		// Automatic: from the inputs given, the HUDless color and the UI texture
		init.uiMode = wantedUiMode;

		// The bypass is kept per thread, so it's set where XeFG runs
		stack_room::Do("XeFG's start", [&]
		{
			MfgKernels::ScopedBypassNativeReplacements bypassNativeReplacements;
			if (VulkanPolicy::NeedsHdrBootstrapReinit(static_cast<uint32_t>(format), MaxGenerated, d.hdrBootstrapped))
			{
				xefgd_init_params_t bootInit = init;
				bootInit.maxInterpolatedFrames = 1;
				const xefgd_result_t bootRes = CallXeFG("Init", [&] { return XeFG::Init(context, bootInit); });
				if (bootRes == XEFGD_RESULT_SUCCESS)
				{
					d.hdrBootstrapped = true;
					Log::Info("Vulkan XeFG HDR10 bootstrap reinit: Init(1) -> Init({})", MaxGenerated);
				}
				else
				{
					Log::Warn("Vulkan XeFG HDR10 bootstrap Init(1) returned {}; continuing with Init({})", bootRes, MaxGenerated);
				}
			}
			result = CallXeFG("Init", [&] { return XeFG::Init(context, init); });
		});

		if (result != XEFGD_RESULT_SUCCESS)
		{
			CallXeFG("Destroy", [&] { return XeFG::Destroy(context); });
			dropLatch();
			f.fault = "init_" + std::to_string(result);
			f.createFailed = true;
			if (xvk::MissingProgramCount() != missingBefore)
			{
				f.initFault = f.fault + "_missing_spirv";
				f.fault = f.initFault;
				Log::Error("Vulkan: missing shader during XeFG Init; retries stopped for this input configuration. "
					"Install the corrected Vulkan payload and restart the game");
			}
			return false;
		}

		f.context = context;
		f.vramDrift.Reset();
		f.hudTierState.NotifyTransition(GetTickCount64());
		LogVkOverlayExit(f);
		f.outputRecreateCooldownBatches = 0;
		SetModelName(model);
		f.planeChanges = 0;
		EnsurePlanes(d, f, hlSrc, hudlessFormat, uiSrc, uiFormat);

		Log::Info("Vulkan XeFG context: {}x{}, back buffer format {}{}, depth {}x{}, motion vector format {}, HUDless {}, "
			"UI texture {}, {}{}, model {} ({})",
			f.width, f.height, static_cast<uint32_t>(format), color.srgb ? " (sRGB)" : "", f.depthWidth, f.depthHeight,
			static_cast<uint32_t>(motionFormat), hudlessFormat != DXGI_FORMAT_UNKNOWN, uiFormat != DXGI_FORMAT_UNKNOWN,
			inverted ? "inverted depth" : "regular depth", jittered ? ", jittered motion vectors" : "", model,
			ModelText(model));
		xvk::FlushPipelineCaches(d.d3d.Get());

		return true;
	}

	xefgd_resource_t Region(ID3D12Resource* resource, uint32_t width, uint32_t height,
		xefgd_2d_t base = {}, xefgd_2d_t size = {})
	{
		xefgd_resource_t out{};
		out.pResource = resource;
		out.base = base;
		out.size = (size.x > 0 && size.y > 0) ? size : xefgd_2d_t{ width, height };

		return out;
	}

	void BuildViewMatrix(const NGXParameter& params, float out[16]) noexcept
	{
		auto finite = [](float v) noexcept { return std::isfinite(v) ? v : 0.0f; };
		const float px = finite(params.GetOr<float>("DLSSG.CameraPosX", 0.0f));
		const float py = finite(params.GetOr<float>("DLSSG.CameraPosY", 0.0f));
		const float pz = finite(params.GetOr<float>("DLSSG.CameraPosZ", 0.0f));
		const float rx = finite(params.GetOr<float>("DLSSG.CameraRightX", 0.0f));
		const float ry = finite(params.GetOr<float>("DLSSG.CameraRightY", 0.0f));
		const float rz = finite(params.GetOr<float>("DLSSG.CameraRightZ", 0.0f));
		const float ux = finite(params.GetOr<float>("DLSSG.CameraUpX", 0.0f));
		const float uy = finite(params.GetOr<float>("DLSSG.CameraUpY", 0.0f));
		const float uz = finite(params.GetOr<float>("DLSSG.CameraUpZ", 0.0f));
		const float fx = finite(params.GetOr<float>("DLSSG.CameraFwdX", 0.0f));
		const float fy = finite(params.GetOr<float>("DLSSG.CameraFwdY", 0.0f));
		const float fz = finite(params.GetOr<float>("DLSSG.CameraFwdZ", 0.0f));

		// Match D3D12 FrameGenerator::GetViewMatrix so XeFG receives real 3D camera motion for disocclusion/reprojection;
		// fall back to identity only when camera vectors are absent.
		if (fx == 0.0f && fy == 0.0f && fz == 0.0f)
		{
			for (int i = 0; i < 16; ++i)
				out[i] = (i % 5 == 0) ? 1.0f : 0.0f;
			return;
		}

		const float view[16] = {
			rx, ux, fx, 0.0f,
			ry, uy, fy, 0.0f,
			rz, uz, fz, 0.0f,
			-(px * rx + py * ry + pz * rz),
			-(px * ux + py * uy + pz * uz),
			-(px * fx + py * fy + pz * fz),
			1.0f
		};
		std::memcpy(out, view, sizeof(view));
	}

	bool CameraFromViewToClip(const NGXParameter& params, float& cameraNear, float& cameraFar, float& fov) noexcept
	{
		float(*viewToClip)[4] = nullptr;
		params.Get("DLSSG.CameraViewToClip", reinterpret_cast<void**>(&viewToClip));
		if (params.GetOr<uint32_t>("DLSSG.OrthoProjection", 0) || !viewToClip)
			return false;

		float m[4][4] = {};
		if (std::memcmp(viewToClip, m, sizeof(m)) == 0)
			return false;
		m[0][0] = m[1][1] = m[2][2] = m[3][3] = 1.0f;
		if (std::memcmp(viewToClip, m, sizeof(m)) == 0)
			return false;

		const double b = viewToClip[1][1];
		const double c = viewToClip[2][2];
		const double d = viewToClip[3][2];
		const double e = viewToClip[2][3];
		if (!std::isfinite(b) || !std::isfinite(c) || !std::isfinite(d) || !std::isfinite(e) || b == 0.0)
			return false;

		const double sign = (e < 0.0) ? -1.0 : 1.0;
		const double nearDist = (c != 0.0) ? (-d / c) : 0.0;
		const double farDist = ((c - sign) != 0.0) ? (-d / (c - sign)) : 0.0;
		const double computedFov = 2.0 * std::atan(1.0 / std::abs(b));
		if (!std::isfinite(computedFov) || computedFov <= 0.0001 || computedFov >= 3.13)
			return false;

		const float n = static_cast<float>(std::abs(nearDist));
		const float f = static_cast<float>(std::abs(farDist));
		if (!std::isfinite(n) || n <= 0.0f)
			return false;
		cameraNear = n;
		cameraFar = (std::isfinite(f) && f > 0.0f) ? f : 10000.0f;
		fov = static_cast<float>(computedFov);
		return true;
	}

	void ReadClampedSubrect(const NGXParameter& params, const char* baseXKey, const char* baseYKey,
		const char* widthKey, const char* heightKey, uint32_t maxW, uint32_t maxH,
		xefgd_2d_t& outBase, xefgd_2d_t& outSize) noexcept
	{
		uint32_t bx = params.GetOr<uint32_t>(baseXKey, 0u);
		uint32_t by = params.GetOr<uint32_t>(baseYKey, 0u);
		uint32_t w = params.GetOr<uint32_t>(widthKey, 0u);
		uint32_t h = params.GetOr<uint32_t>(heightKey, 0u);
		if (bx >= maxW) bx = 0;
		if (by >= maxH) by = 0;
		if (w == 0 || bx + w > maxW) w = maxW - bx;
		if (h == 0 || by + h > maxH) h = maxH - by;
		outBase = { bx, by };
		outSize = { w, h };
	}

	bool EnsureVkToneMapResources(const Device& d, Feature& f) noexcept
	{
		if (f.hudTmResourcesReady)
			return true;
		if (!d.hudToneMatchReady || !d.d3d || f.width == 0 || f.height == 0 || !IsVkToneMapSupported(f.format))
			return false;

		ID3D12Device* d3d = d.d3d.Get();
		D3D12_HEAP_PROPERTIES defaultHeap{ D3D12_HEAP_TYPE_DEFAULT };
		auto makeBuf = [&](uint64_t bytes, ComPtr<ID3D12Resource>& res, VkBuffer& vkBuf) -> bool {
			D3D12_RESOURCE_DESC bd{};
			bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
			bd.Width = bytes;
			bd.Height = 1;
			bd.DepthOrArraySize = 1;
			bd.MipLevels = 1;
			bd.SampleDesc.Count = 1;
			bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
			bd.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
			if (FAILED(d3d->CreateCommittedResource(&defaultHeap, D3D12_HEAP_FLAG_NONE, &bd,
				D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&res))))
				return false;
			vkBuf = xvk::BufferOf(res.Get());
			return vkBuf != VK_NULL_HANDLE;
		};

		constexpr uint32_t kBins = 256u, kCodes = 1024u;
		static_assert(kBins == 256u && kCodes == 1024u, "xefg_hud_tonemap.comp assumes bins=256 and codes=1024");
		if (!makeBuf(uint64_t(3u) * kBins * kCodes * 4ull, f.hudTmHistogram, f.hudTmHistogramBuf) ||
			!makeBuf(uint64_t(3u) * kBins * 4ull, f.hudTmLut, f.hudTmLutBuf))
			return false;

		const VkFormat vkColorView = static_cast<VkFormat>(
			VulkanPolicy::ColorStorageViewFormat(static_cast<uint32_t>(f.format), gDevice.bgra8StorageSupported));
		for (Slot& s : f.slots)
		{
			if (FAILED(CreateTexture(d3d, f.width, f.height, f.format, s.matchedHudless)))
				return false;
			s.matchedHudlessView = xvk::StorageImageView(s.matchedHudless.Get(), vkColorView);
			if (!s.matchedHudlessView)
				return false;
		}
		f.hudTmResourcesReady = true;
		Log::Info("Vulkan: lazy-allocated Tier 3 Hybrid Tone-Map Matcher resources ({}x{})", f.width, f.height);
		return true;
	}

	bool EnsureVkBilateralResources(const Device& d, Feature& f) noexcept
	{
		if (f.hudBgResourcesReady)
			return true;
		if (!d.hudBgReady || !EnsureVkToneMapResources(d, f) || !d.d3d)
			return false;

		constexpr uint32_t kCell = 128u, kBins = 8u;
		const uint32_t cellsX = std::max(1u, (f.width + kCell - 1u) / kCell);
		const uint32_t cellsY = std::max(1u, (f.height + kCell - 1u) / kCell);
		const uint32_t totalCells = cellsX * cellsY * kBins;
		const uint64_t statsBytes = uint64_t(totalCells) * 22ull * 4ull;
		const uint64_t modelBytes = uint64_t(totalCells) * 12ull * 4ull;

		ID3D12Device* d3d = d.d3d.Get();
		D3D12_HEAP_PROPERTIES defaultHeap{ D3D12_HEAP_TYPE_DEFAULT };
		auto makeBuf = [&](uint64_t bytes, ComPtr<ID3D12Resource>& res, VkBuffer& vkBuf) -> bool {
			D3D12_RESOURCE_DESC bd{};
			bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
			bd.Width = bytes;
			bd.Height = 1;
			bd.DepthOrArraySize = 1;
			bd.MipLevels = 1;
			bd.SampleDesc.Count = 1;
			bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
			bd.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
			if (FAILED(d3d->CreateCommittedResource(&defaultHeap, D3D12_HEAP_FLAG_NONE, &bd,
				D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&res))))
				return false;
			vkBuf = xvk::BufferOf(res.Get());
			return vkBuf != VK_NULL_HANDLE;
		};

		if (!makeBuf(statsBytes, f.hudBgStats, f.hudBgStatsBuf) ||
			!makeBuf(modelBytes, f.hudBgModel, f.hudBgModelBuf))
			return false;

		f.hudBgCellsX = cellsX;
		f.hudBgCellsY = cellsY;
		f.hudBgHasModel = false;
		f.hudBgFitCountdown = 0;
		f.hudBgResourcesReady = true;
		Log::Info("Vulkan: lazy-allocated 3D Bilateral-Grid Tone-Map Matcher ({}x{}x{} grid)", cellsX, cellsY, kBins);
		return true;
	}

	void RecordVkToneMapMatch(const Device& d, Feature& f, VkCommandBuffer command, Slot& slot,
		VkImageView rawHudlessView, VkImageView rawBackbufferView) noexcept
	{
		if (!EnsureVkToneMapResources(d, f) || !rawHudlessView || !rawBackbufferView || !slot.matchedHudlessView)
			return;

		const int32_t tmPref = std::clamp(Plugin::options.toneMapMatchMode.load(std::memory_order_relaxed), 0, 2);
		const bool want3D = tmPref == 2;
		if (want3D && EnsureVkBilateralResources(d, f))
		{
			struct VkBilateralPushConstants {
				uint32_t width, height;
				uint32_t cellsX, cellsY;
				uint32_t cell, bins;
				float lambda;
				uint32_t totalStatsUints;
			};
			constexpr uint32_t kCell = 128u, kBins = 8u, kStride = 4u, kFitInterval = 4u;
			const uint32_t totalCells = f.hudBgCellsX * f.hudBgCellsY * kBins;
			const uint32_t totalStatsUints = totalCells * 22u;
			const VkBilateralPushConstants pc{ f.width, f.height, f.hudBgCellsX, f.hudBgCellsY, kCell, kBins, 1e-3f, totalStatsUints };
			const int fmtIdx = (f.format == DXGI_FORMAT_R10G10B10A2_UNORM) ? 1 : 0;

			VkDescriptorImageInfo img0{ d.sampler, rawHudlessView, GameLayout };
			VkDescriptorImageInfo img1{ d.sampler, rawBackbufferView, GameLayout };
			VkDescriptorImageInfo img2{ VK_NULL_HANDLE, slot.matchedHudlessView, VK_IMAGE_LAYOUT_GENERAL };
			VkDescriptorBufferInfo buf3{ f.hudBgStatsBuf, 0, VK_WHOLE_SIZE };
			VkDescriptorBufferInfo buf4{ f.hudBgModelBuf, 0, VK_WHOLE_SIZE };
			VkWriteDescriptorSet writes[5]{};
			writes[0] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &img0 };
			writes[1] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &img1 };
			writes[2] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &img2 };
			writes[3] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &buf3 };
			writes[4] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &buf4 };

			d.vkCmdPushDescriptorSetKHR(command, VK_PIPELINE_BIND_POINT_COMPUTE, d.hudTmPipelineLayout, 0, 5, writes);
			d.vkCmdPushConstants(command, d.hudTmPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);

			const bool runFit = !f.hudBgHasModel || (f.hudBgFitCountdown == 0u);
			if (runFit)
			{
				d.vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, d.hudBgPipelines[0]);
				d.vkCmdDispatch(command, (totalStatsUints + 63u) / 64u, 1u, 1u);
				StageBarrier(d, command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
					VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

				d.vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, d.hudBgPipelines[1]);
				const uint32_t sampleW = (f.width + kStride - 1u) / kStride;
				const uint32_t sampleH = (f.height + kStride - 1u) / kStride;
				d.vkCmdDispatch(command, (sampleW + 7u) / 8u, (sampleH + 7u) / 8u, 1u);
				StageBarrier(d, command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
					VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);

				d.vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, d.hudBgPipelines[2]);
				d.vkCmdDispatch(command, (totalCells + 63u) / 64u, 1u, 1u);
				StageBarrier(d, command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
					VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);

				f.hudBgHasModel = true;
				f.hudBgFitCountdown = kFitInterval - 1u;
			}
			else
			{
				--f.hudBgFitCountdown;
			}

			d.vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, d.hudBgApplyPipelines[fmtIdx]);
			d.vkCmdDispatch(command, (f.width + 7u) / 8u, (f.height + 7u) / 8u, 1u);
			StageBarrier(d, command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
				VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
			f.activeToneMapMode = 2;
			return;
		}
		f.activeToneMapMode = 1;

		struct VkToneMatchPushConstants {
			uint32_t width, height;
			float logMin, binsPerOctave;
			uint32_t bins, codes, minimumCount, unused;
		};
		constexpr uint32_t kBins = 256u, kCodes = 1024u, kStride = 4u;
		static_assert(kBins == 256u && kCodes == 1024u, "xefg_hud_tonemap.comp assumes bins=256 and codes=1024");
		const VkToneMatchPushConstants pc{ f.width, f.height, -16.0f, 12.0f, kBins, kCodes, 8u, 0u };
		const int fmtIdx = (f.format == DXGI_FORMAT_R10G10B10A2_UNORM) ? 1 : 0;

		VkDescriptorImageInfo img0{ d.sampler, rawHudlessView, GameLayout };
		VkDescriptorImageInfo img1{ d.sampler, rawBackbufferView, GameLayout };
		VkDescriptorImageInfo img2{ VK_NULL_HANDLE, slot.matchedHudlessView, VK_IMAGE_LAYOUT_GENERAL };
		VkDescriptorBufferInfo buf3{ f.hudTmHistogramBuf, 0, VK_WHOLE_SIZE };
		VkDescriptorBufferInfo buf4{ f.hudTmLutBuf, 0, VK_WHOLE_SIZE };
		VkWriteDescriptorSet writes[5]{};
		writes[0] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &img0 };
		writes[1] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &img1 };
		writes[2] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &img2 };
		writes[3] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &buf3 };
		writes[4] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &buf4 };

		d.vkCmdPushDescriptorSetKHR(command, VK_PIPELINE_BIND_POINT_COMPUTE, d.hudTmPipelineLayout, 0, 5, writes);
		d.vkCmdPushConstants(command, d.hudTmPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);

		// 1. clear
		d.vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, d.hudTmPipelines[0]);
		d.vkCmdDispatch(command, (3u * kBins * kCodes + 63u) / 64u, 1u, 1u);
		StageBarrier(d, command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
			VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

		// 2. accumulate (1/16 stride)
		d.vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, d.hudTmPipelines[1]);
		const uint32_t sampleW = (f.width + kStride - 1u) / kStride;
		const uint32_t sampleH = (f.height + kStride - 1u) / kStride;
		d.vkCmdDispatch(command, (sampleW + 7u) / 8u, (sampleH + 7u) / 8u, 1u);
		StageBarrier(d, command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
			VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

		// 3. median
		d.vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, d.hudTmPipelines[2]);
		d.vkCmdDispatch(command, kBins, 3u, 1u);
		StageBarrier(d, command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
			VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

		// 4. fill
		d.vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, d.hudTmPipelines[3]);
		d.vkCmdDispatch(command, 3u, 1u, 1u);
		StageBarrier(d, command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
			VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);

		// 5. apply
		d.vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, d.hudTmApplyPipelines[fmtIdx]);
		d.vkCmdDispatch(command, (f.width + 7u) / 8u, (f.height + 7u) / 8u, 1u);
		StageBarrier(d, command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
			VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
	}

	void DescribeFrame(const Feature& f, const Slot& slot, xefgd_frame_t& frame)
	{
		frame = {};
		ID3D12Resource* effectiveHudless = (f.hudDecision.runToneMapMatch && slot.matchedHudless)
			? slot.matchedHudless.Get()
			: (slot.hasHudless ? slot.hudless.Get() : nullptr);
		const bool useHudlessScene = (f.hudDecision.useHudlessAsSceneSource || f.cleanerUiShown[1]) && effectiveHudless != nullptr;
		frame.backBuffer = Region(useHudlessScene ? effectiveHudless : slot.backbuffer.Get(),
			f.width, f.height, slot.bbBase, slot.bbSize);
		frame.depth = Region((slot.panels ? slot.panelDepth : slot.depth).Get(), f.depthWidth, f.depthHeight, slot.depthBase, slot.depthSize);
		frame.motionVectors = Region((slot.panels ? slot.panelMotion : slot.motion).Get(), f.depthWidth, f.depthHeight, slot.motionBase, slot.motionSize);

		if (effectiveHudless && f.hudDecision.useXeFgNativeUi)
		{
			// Overlay substitution (v17r73): feed captured backbuffer copy into XeFG's HUDless slot during
			// Tier 1 Native overlay when extent, format, and resource state match; RecordHudDispatch still
			// measures raw slot.hudlessView so overlay exit cannot ping-pong.
			bool substituted = false;
			if (f.hudDecision.substituteBackbufferForHudless && slot.backbuffer)
			{
				const auto bbDesc = slot.backbuffer->GetDesc();
				const auto hlDesc = effectiveHudless->GetDesc();
				const bool stateCompat =
					bbDesc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D &&
					hlDesc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D &&
					bbDesc.SampleDesc.Count == hlDesc.SampleDesc.Count;
				if (HudTier::CanSubstituteBackbufferForHudless(
					true, static_cast<uint32_t>(bbDesc.Width), bbDesc.Height, static_cast<uint32_t>(bbDesc.Format),
					true, static_cast<uint32_t>(hlDesc.Width), hlDesc.Height, static_cast<uint32_t>(hlDesc.Format),
					stateCompat))
				{
					frame.hudlessColor = Region(slot.backbuffer.Get(), f.width, f.height, slot.bbBase, slot.bbSize);
					substituted = true;
				}
			}
			if (!substituted)
				frame.hudlessColor = Region(effectiveHudless, f.width, f.height, slot.hudlessBase, slot.hudlessSize);
		}

		if (slot.hasUi)
			frame.uiTexture = Region(slot.ui.Get(), f.width, f.height);

		std::memcpy(frame.viewMatrix, slot.view, sizeof(frame.viewMatrix));
		std::memcpy(frame.projectionMatrix, slot.projection, sizeof(frame.projectionMatrix));

		frame.outputResolution[0] = static_cast<float>(f.width);
		frame.outputResolution[1] = static_cast<float>(f.height);
		frame.jitterOffset[0] = slot.jitterX;
		frame.jitterOffset[1] = slot.jitterY;
		frame.motionVectorScale[0] = slot.motionScaleX;
		frame.motionVectorScale[1] = slot.motionScaleY;
	}

	// The game's depth and motion vectors where its field for the lens puts them, in place of copies. The vectors are in pixels of the depth then. The game's images
	// can be read by now
	void RecordLensInputs(const Device& d, const Feature& f, VkCommandBuffer command, const NGXParameter& parameters, const NgxResource& field, const NgxResource& depth,
		const NgxResource& motion, VkImageView depthTo, VkImageView motionTo) noexcept
	{
		struct Part
		{
			xefgd_2d_t base{}, size{};
		};
		struct
		{
			Part depth, vectors, field;
			float fieldScale[2], fieldBias[2], vectorScale[2];
		} constants{};
		static_assert(sizeof(constants) == 72u);
		ReadClampedSubrect(parameters, "DLSSG.DepthSubrectBaseX", "DLSSG.DepthSubrectBaseY", "DLSSG.DepthSubrectWidth", "DLSSG.DepthSubrectHeight", f.depthWidth, f.depthHeight,
			constants.depth.base, constants.depth.size);
		ReadClampedSubrect(parameters, "DLSSG.MVecsSubrectBaseX", "DLSSG.MVecsSubrectBaseY", "DLSSG.MVecsSubrectWidth", "DLSSG.MVecsSubrectHeight", motion.width, motion.height,
			constants.vectors.base, constants.vectors.size);
		ReadClampedSubrect(parameters, "DLSSG.BidirectionalDistortionFieldSubrectBaseX", "DLSSG.BidirectionalDistortionFieldSubrectBaseY",
			"DLSSG.BidirectionalDistortionFieldSubrectWidth", "DLSSG.BidirectionalDistortionFieldSubrectHeight", field.width, field.height, constants.field.base, constants.field.size);
		const auto number = [&](const char* name, float usual, bool zero) {
			const float v = parameters.GetOr<float>(name, usual);
			return std::isfinite(v) && (zero || v != 0.0f) ? v : usual;
		};
		// As LensInputs::Distort: the field is in the motion vectors' unit, and one of less precision comes with a formula
		const bool coarse = parameters.GetOr<uint32_t>("DLSSG.BidirectionalDistortionFieldLowPrecision.IsLowPrecision", 0u) != 0u;
		const float scale = coarse ? number("DLSSG.BidirectionalDistortionFieldLowPrecision.Scale", 1.0f, true) : 1.0f,
			bias = coarse ? number("DLSSG.BidirectionalDistortionFieldLowPrecision.Bias", 0.0f, true) : 0.0f;
		const float part[2] = { number("DLSSG.MvecScaleX", 1.0f, false) / static_cast<float>(constants.vectors.size.x),
			number("DLSSG.MvecScaleY", 1.0f, false) / static_cast<float>(constants.vectors.size.y) };
		for (int i = 0; i < 2; ++i)
		{
			constants.fieldScale[i] = scale * part[i];
			constants.fieldBias[i] = bias * part[i];
			constants.vectorScale[i] = part[i];
		}

		const VkDescriptorImageInfo read[3] = { { d.sampler, motion.imageView, GameLayout }, { d.sampler, depth.imageView, GameLayout }, { d.sampler, field.imageView, GameLayout } };
		for (const bool vectors : { false, true })
		{
			const VkDescriptorImageInfo to{ VK_NULL_HANDLE, vectors ? motionTo : depthTo, VK_IMAGE_LAYOUT_GENERAL };
			VkWriteDescriptorSet writes[4]{};
			for (uint32_t i = 0; i < 4u; ++i)
				writes[i] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, i == 0u ? 4u : i < 3u ? i + 5u : 9u, 0, 1,
					i < 3u ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, i < 3u ? &read[i] : &to, nullptr, nullptr };
			d.vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, vectors ? d.lensVectorPipelines[f.motionFormat == DXGI_FORMAT_R32G32_FLOAT ? 1 : 0] : d.lensDepthPipelines[0]);
			d.vkCmdPushDescriptorSetKHR(command, VK_PIPELINE_BIND_POINT_COMPUTE, d.trailPipelineLayout, 0, 4, writes);
			d.vkCmdPushConstants(command, d.trailPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(constants), &constants);
			d.vkCmdDispatch(command, (constants.depth.size.x + 7u) / 8u, (constants.depth.size.y + 7u) / 8u, 1u);
		}
		static bool said = false;
		if (!std::exchange(said, true))
			Log::Info("Lens distortion: the game gives a field of {}x{} (format {}), for a depth of {}x{} and motion vectors of {}x{}", constants.field.size.x, constants.field.size.y,
				static_cast<uint32_t>(field.format), constants.depth.size.x, constants.depth.size.y, constants.vectors.size.x, constants.vectors.size.y);
	}

	// Where the game's vectors go first if their edges are to be mended (the option "MV edge fix"). Null: they aren't
	VkImageView EdgeMotion(const Device& d, Feature& f, uint32_t mode) noexcept
	{
		if (mode == 0u || !d.edgeFixReady)
			return VK_NULL_HANDLE;
		if (!f.edgeMotion && SUCCEEDED(CreateTexture(d.d3d.Get(), f.depthWidth, f.depthHeight, f.motionFormat, f.edgeMotion)))
			f.edgeMotionView = xvk::StorageImageView(f.edgeMotion.Get(), f.motionFormat == DXGI_FORMAT_R32G32_FLOAT ? VK_FORMAT_R32G32_SFLOAT : VK_FORMAT_R16G16_SFLOAT);
		return f.edgeMotionView;
	}

	// From there into the slot's. The depth is there by then, and both may still be being written
	void RecordMvEdgeFix(const Device& d, Feature& f, VkCommandBuffer command, const Slot& slot, uint32_t mode) noexcept
	{
		const bool wide = f.motionFormat == DXGI_FORMAT_R32G32_FLOAT;
		const VkFormat format = wide ? VK_FORMAT_R32G32_SFLOAT : VK_FORMAT_R16G16_SFLOAT;
		const VkDescriptorImageInfo images[3] = { { d.sampler, xvk::SampledImageView(f.edgeMotion.Get(), format), VK_IMAGE_LAYOUT_GENERAL },
			{ d.sampler, xvk::SampledImageView(slot.depth.Get(), VK_FORMAT_R32_SFLOAT), VK_IMAGE_LAYOUT_GENERAL }, { VK_NULL_HANDLE, slot.motionView, VK_IMAGE_LAYOUT_GENERAL } };
		VkWriteDescriptorSet writes[3]{};
		for (uint32_t i = 0; i < 3u; ++i)
			writes[i] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, i == 0u ? 4u : i == 1u ? 6u : 9u, 0, 1,
				i < 2u ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &images[i], nullptr, nullptr };
		const auto planes = MvEdgeFixPolicy::ResolvePlanesForMeters(f.cameraNear, f.cameraFar); // the last frame's: this one's aren't read yet
		const struct
		{
			uint32_t size[2], flags, mode;
			float planes[2];
		} constants{ { f.depthWidth, f.depthHeight }, (f.inverted ? MvEdgeFixPolicy::kFlagDepthInverted : 0u) | (planes.ratioOnly ? MvEdgeFixPolicy::kFlagRatioOnly : 0u), mode,
			{ planes.nearPlane, planes.farPlane } };
		static_assert(sizeof(constants) == 24u);
		StageBarrier(d, command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
		d.vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, d.edgeFixPipelines[wide ? 1 : 0]);
		d.vkCmdPushDescriptorSetKHR(command, VK_PIPELINE_BIND_POINT_COMPUTE, d.trailPipelineLayout, 0, 3, writes);
		d.vkCmdPushConstants(command, d.trailPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(constants), &constants);
		d.vkCmdDispatch(command, (f.depthWidth + 7u) / 8u, (f.depthHeight + 7u) / 8u, 1u);
		if (std::exchange(f.edgeLogged, mode) != mode)
			Log::Info("mv_edge_fix \"state\":\"active\",\"api\":\"vulkan\",\"mode\":{},\"size\":\"{}x{}\",\"depth_inverted\":{},\"near\":{:.4f},\"far\":{:.4f}", mode, f.depthWidth, f.depthHeight,
				f.inverted, planes.nearPlane, planes.farPlane);
	}

	// Behind something that moves, and at the picture's edges, into the generated frames of a recording: what only one of the two real ones has (CleanTrails.h).
	// The frames are written by then, and are read or written again after it
	void RecordCleanTrails(const Device& d, Feature& f, VkCommandBuffer command, const VulkanPolicy::OutputRange& range) noexcept
	{
		const Slot& now = f.slots[f.activeBatchSlot];
		const Slot& before = f.slots[f.activeBatchSlot ^ 1u];
		if (f.exec.next.resetHistory != 0u)
			return; // no pair
		const auto whole = [&](const xefgd_2d_t& base, const xefgd_2d_t& size) { return !base.x && !base.y && size.x == f.width && size.y == f.height; };
		const auto fits = [&](const Slot& s) {
			return s.backbuffer && s.motion && s.depth && whole(s.bbBase, s.bbSize) && s.motionSize.x && s.motionSize.y && s.depthSize.x == s.motionSize.x &&
				s.depthSize.y == s.motionSize.y && s.motionScaleX != 0.0f && s.motionScaleY != 0.0f;
		};
		if (!d.trailsReady || !f.vectorsWhole || !IsVkToneMapSupported(f.format) || !fits(now) || !fits(before))
		{
			CleanTrails::Say(d.trailsReady ? CleanTrails::State::NotHere : CleanTrails::State::Failed);
			return;
		}
		if (!f.trailWords)
		{
			D3D12_HEAP_PROPERTIES heap{ D3D12_HEAP_TYPE_DEFAULT };
			D3D12_RESOURCE_DESC desc{};
			desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
			desc.Width = CleanTrailsPolicy::BufferBytes(f.width, f.height);
			desc.Height = 1;
			desc.DepthOrArraySize = 1;
			desc.MipLevels = 1;
			desc.SampleDesc.Count = 1;
			desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
			desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
			if (SUCCEEDED(d.d3d->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&f.trailWords))))
				f.trailWordsBuf = xvk::BufferOf(f.trailWords.Get());
		}

		const bool alone = now.hasHudless && before.hasHudless && whole(now.hudlessBase, now.hudlessSize) && whole(before.hudlessBase, before.hudlessSize);
		const auto color = static_cast<VkFormat>(VulkanPolicy::ColorStorageViewFormat(static_cast<uint32_t>(f.format), gDevice.bgra8StorageSupported));
		const VkFormat motion = f.motionFormat == DXGI_FORMAT_R32G32_FLOAT ? VK_FORMAT_R32G32_SFLOAT : VK_FORMAT_R16G16_SFLOAT;
		const std::pair<ID3D12Resource*, VkFormat> read[8] = { { now.backbuffer.Get(), color }, { before.backbuffer.Get(), color },
			{ (alone ? now.hudless : now.backbuffer).Get(), color }, { (alone ? before.hudless : before.backbuffer).Get(), color },
			{ now.motion.Get(), motion }, { before.motion.Get(), motion }, { now.depth.Get(), VK_FORMAT_R32_SFLOAT }, { before.depth.Get(), VK_FORMAT_R32_SFLOAT } };
		VkDescriptorImageInfo images[9]{};
		bool views = f.trailWordsBuf != VK_NULL_HANDLE;
		for (uint32_t i = 0; i < 8u; ++i)
		{
			images[i] = { d.sampler, xvk::SampledImageView(read[i].first, read[i].second), VK_IMAGE_LAYOUT_GENERAL };
			views = views && images[i].imageView != VK_NULL_HANDLE;
		}
		if (!views)
		{
			CleanTrails::Say(CleanTrails::State::Failed);
			return;
		}
		const VkDescriptorBufferInfo words{ f.trailWordsBuf, 0, VK_WHOLE_SIZE };
		VkWriteDescriptorSet writes[10]{};
		for (uint32_t i = 0; i < 10u; ++i)
		{
			writes[i] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, i, 0, 1,
				i < 8u ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : i == 8u ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
				i == 8u ? nullptr : &images[i < 8u ? i : 8u], i == 8u ? &words : nullptr, nullptr };
		}

		const auto side = [&](const Slot& s) {
			return CleanTrailsPolicy::SideOf({ s.motionBase.x, s.motionBase.y }, { s.motionSize.x, s.motionSize.y }, { s.depthBase.x, s.depthBase.y },
				{ s.motionScaleX, s.motionScaleY }, f.width, f.height);
		};
		auto constants = CleanTrailsPolicy::Make(f.width, f.height, side(now), side(before), f.inverted, f.cameraNear, f.cameraFar,
			(alone ? CleanTrailsPolicy::kWhole : 0u) | CleanTrailsPolicy::kVectorsThen | CleanTrailsPolicy::ShownParts(Plugin::options.ghostBusterShow.load(std::memory_order_relaxed)), 0.0f);
		const auto run = [&](VkPipeline pipeline, uint32_t descriptors, uint32_t each) {
			StageBarrier(d, command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
				VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
			d.vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
			d.vkCmdPushDescriptorSetKHR(command, VK_PIPELINE_BIND_POINT_COMPUTE, d.trailPipelineLayout, 0, descriptors, writes);
			d.vkCmdPushConstants(command, d.trailPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(constants), &constants);
			d.vkCmdDispatch(command, (f.width + each - 1u) / each, (f.height + each - 1u) / each, 1u);
		};
		for (const VkPipeline pipeline : d.trailTilePipelines) // for every recording: without whole batches one frame is all that it has
			run(pipeline, 9u, constants.tile * 8u);
		for (uint32_t k = 0; k < range.count; ++k)
		{
			const uint32_t outIdx = range.first + k;
			if (outIdx >= f.outputViews.size() || !f.outputViews[outIdx])
				continue;
			images[8] = { VK_NULL_HANDLE, f.outputViews[outIdx], VK_IMAGE_LAYOUT_GENERAL };
			constants.time = VulkanPolicy::TimeOfOutput(outIdx, f.exec.numInterpolatedFrames);
			run(d.trailFillPipelines[f.format == DXGI_FORMAT_R10G10B10A2_UNORM ? 1 : 0], 10u, 8u);
		}
		StageBarrier(d, command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
			VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT);
		if (CleanTrails::Now() != CleanTrails::State::On)
			Log::Info("clean_trails \"state\":\"on\",\"api\":\"vulkan\",\"size\":\"{}x{}\",\"vectors\":\"{}x{}\",\"scale\":\"{:.3f} {:.3f}\",\"inverted\":{},\"tile\":{},\"hudless\":{}", f.width, f.height,
				constants.now.vectorSize[0], constants.now.vectorSize[1], constants.now.vectorScale[0], constants.now.vectorScale[1], f.inverted, constants.tile, alone);
		CleanTrails::Say(CleanTrails::State::On);
	}

	PanelConstants PanelsOf(const Feature& f, const Slot& now, float time) noexcept
	{
		return { { f.width, f.height }, { now.motionBase.x, now.motionBase.y }, { now.motionSize.x, now.motionSize.y }, { now.depthBase.x, now.depthBase.y },
			{ now.motionScaleX * static_cast<float>(f.width) / static_cast<float>(now.motionSize.x), now.motionScaleY * static_cast<float>(f.height) / static_cast<float>(now.motionSize.y) },
			f.inverted ? 0.98f : 0.02f, time };
	}
	// What its passes have bound: the two pictures, the vectors and the depth, the words, and what is written. Null: nothing for that
	bool BindPanels(const Device& d, const Feature& f, VkCommandBuffer command, const Slot& now, const Slot& before, const PanelConstants& constants, VkImageView motionTo,
		VkImageView depthTo, VkImageView frame) noexcept
	{
		const auto color = static_cast<VkFormat>(VulkanPolicy::ColorStorageViewFormat(static_cast<uint32_t>(f.format), gDevice.bgra8StorageSupported));
		const VkFormat motion = f.motionFormat == DXGI_FORMAT_R32G32_FLOAT ? VK_FORMAT_R32G32_SFLOAT : VK_FORMAT_R16G16_SFLOAT;
		const VkImageView views[7] = { xvk::SampledImageView(now.backbuffer.Get(), color), xvk::SampledImageView(before.backbuffer.Get(), color),
			xvk::SampledImageView(now.motion.Get(), motion), xvk::SampledImageView(now.depth.Get(), VK_FORMAT_R32_SFLOAT), motionTo, depthTo, frame };
		const VkDescriptorBufferInfo words{ f.panelWordsBuf, 0, VK_WHOLE_SIZE };
		VkDescriptorImageInfo images[7]{};
		VkWriteDescriptorSet writes[8]{};
		uint32_t count = 0u;
		for (uint32_t i = 0; i < 7u; ++i)
		{
			if (!views[i] && i < 4u)
				return false;
			if (!views[i])
				continue;
			images[i] = { VK_NULL_HANDLE, views[i], VK_IMAGE_LAYOUT_GENERAL };
			writes[count++] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, i < 4u ? i : i + 1u, 0, 1,
				i < 4u ? VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &images[i], nullptr, nullptr };
		}
		writes[count++] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 4u, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &words, nullptr };
		d.vkCmdPushDescriptorSetKHR(command, VK_PIPELINE_BIND_POINT_COMPUTE, d.panelPipelineLayout, 0, count, writes);
		d.vkCmdPushConstants(command, d.panelPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(constants), &constants);
		return true;
	}

	// Now and then, whether the game's camera turns as its picture does (CameraFit.h). With a real frame, once its motion vectors are in its slot. view: as the game gave it
	void WatchCamera(const Device& d, Feature& f, VkCommandBuffer command, const Slot& slot, const float (&view)[16], bool goesOn) noexcept
	{
		try
		{
			const uint32_t old = CameraRows::Pitch(f.cameraWatch.RowBytes());
			if (f.cameraWatch.Due())
			{
				if (!f.cameraMapped)
					f.cameraWatch.Drop();
				else if (f.cameraWatch.Look(f.cameraMapped, old))
					CameraRows::Tell(f.cameraWatch);
			}
			CameraWatch::Vectors of{};
			of.format = static_cast<uint32_t>(f.motionFormat);
			of.base[0] = slot.motionBase.x;
			of.base[1] = slot.motionBase.y;
			of.size[0] = slot.motionSize.x;
			of.size[1] = slot.motionSize.y;
			of.scale[0] = slot.motionScaleX;
			of.scale[1] = slot.motionScaleY;
			const VkImage image = slot.motion ? xvk::ImageOf(slot.motion.Get()) : VK_NULL_HANDLE;
			of.usable = f.vectorsWhole && d.d3d && image != VK_NULL_HANDLE && slot.motionBase.x + slot.motionSize.x <= f.depthWidth && slot.motionBase.y + slot.motionSize.y <= f.depthHeight;
			if (!f.cameraWatch.Next(view, slot.projection, of, goesOn))
				return;
			const uint32_t pitch = CameraRows::Pitch(f.cameraWatch.RowBytes());
			const uint64_t bytes = uint64_t{ pitch } * CameraFit::kRows;
			if (f.cameraBytes != bytes) // nothing writes into the old one: a copy is looked at before the next one is wanted
			{
				f.cameraMapped = nullptr;
				f.cameraRows = CameraRows::Readback(d.d3d.Get(), bytes);
				void* mapped = nullptr;
				const D3D12_RANGE range{ 0, static_cast<SIZE_T>(bytes) };
				if (f.cameraRows && SUCCEEDED(f.cameraRows->Map(0, &range, &mapped)))
					f.cameraMapped = static_cast<const uint8_t*>(mapped);
				f.cameraBytes = f.cameraMapped ? bytes : 0;
			}
			const VkBuffer buffer = f.cameraMapped ? xvk::BufferOf(f.cameraRows.Get()) : VK_NULL_HANDLE;
			if (buffer == VK_NULL_HANDLE)
				return f.cameraWatch.Drop();
			StageBarrier(d, command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
				VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
			VkBufferImageCopy rows[CameraFit::kRows]{};
			for (uint32_t i = 0; i < CameraFit::kRows; ++i)
			{
				rows[i].bufferOffset = uint64_t{ pitch } * i;
				rows[i].imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
				rows[i].imageOffset = { static_cast<int32_t>(f.cameraWatch.Left()), static_cast<int32_t>(f.cameraWatch.Top(i)), 0 };
				rows[i].imageExtent = { f.cameraWatch.Width(), 1, 1 };
			}
			d.vkCmdCopyImageToBuffer(command, image, VK_IMAGE_LAYOUT_GENERAL, buffer, CameraFit::kRows, rows);
			StageBarrier(d, command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
		}
		catch (...)
		{
			f.cameraWatch.Drop();
		}
	}

	// Panels of the interface that slide, in a game that gives no picture without it: XeFG gets vectors and a depth that have them (HudPanels.h). With a real frame, once
	// all of it is known. possible: XeFG's picture has the interface
	void RecordPanels(const Device& d, Feature& f, VkCommandBuffer command, Slot& now, const Slot& before, bool possible) noexcept
	{
		constexpr uint32_t kReach = 40u, kSide = 2u * kReach + 1u, kChosen = 2u * kSide * kSide, kKept = 8u, kCounts = 6u; // as the shader has them
		now.panels = false;
		const auto whole = [&](const Slot& s) { return s.backbuffer && !s.bbBase.x && !s.bbBase.y && s.bbSize.x == f.width && s.bbSize.y == f.height; };
		if (!possible || !d.panelsReady || !IsVkToneMapSupported(f.format) || !whole(now) || !whole(before) || !now.motionSize.x || !now.motionSize.y ||
			now.depthSize.x != now.motionSize.x || now.depthSize.y != now.motionSize.y || now.motionScaleX == 0.0f || now.motionScaleY == 0.0f)
		{
			HudPanels::Say(d.panelsReady ? HudPanels::State::NotHere : HudPanels::State::Failed);
			return;
		}
		ID3D12Device* const d3d = d.d3d.Get();
		if (!now.panelMotion && (FAILED(CreateTexture(d3d, f.depthWidth, f.depthHeight, f.motionFormat, now.panelMotion)) ||
			FAILED(CreateTexture(d3d, f.depthWidth, f.depthHeight, DXGI_FORMAT_R32_FLOAT, now.panelDepth))))
			now.panelMotion.Reset();
		bool fresh = false;
		if (!f.panelWords)
		{
			const uint64_t tiles = uint64_t{ (f.width + 7u) / 8u } * ((f.height + 7u) / 8u);
			D3D12_RESOURCE_DESC desc{};
			desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
			desc.Width = (kChosen + kKept + kCounts + 2u * tiles) * 4u;
			desc.Height = desc.DepthOrArraySize = desc.MipLevels = 1;
			desc.SampleDesc.Count = 1;
			desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
			desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
			const D3D12_HEAP_PROPERTIES own{ D3D12_HEAP_TYPE_DEFAULT }, back{ D3D12_HEAP_TYPE_READBACK };
			void* mapped = nullptr;
			if (SUCCEEDED(d3d->CreateCommittedResource(&own, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&f.panelWords))))
				f.panelWordsBuf = xvk::BufferOf(f.panelWords.Get());
			desc.Width = (kKept + kCounts) * 4u;
			desc.Flags = D3D12_RESOURCE_FLAG_NONE;
			if (SUCCEEDED(d3d->CreateCommittedResource(&back, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&f.panelBack))) &&
				SUCCEEDED(f.panelBack->Map(0, nullptr, &mapped)) && mapped)
			{
				std::memset(mapped, 0, (kKept + kCounts) * 4u);
				f.panelBackBuf = xvk::BufferOf(f.panelBack.Get());
				f.panelFound = static_cast<const volatile uint32_t*>(mapped);
			}
			fresh = true;
		}
		const bool wide = f.motionFormat == DXGI_FORMAT_R32G32_FLOAT;
		const VkImageView motionTo = now.panelMotion ? xvk::StorageImageView(now.panelMotion.Get(), wide ? VK_FORMAT_R32G32_SFLOAT : VK_FORMAT_R16G16_SFLOAT) : VK_NULL_HANDLE,
			depthTo = now.panelDepth ? xvk::StorageImageView(now.panelDepth.Get(), VK_FORMAT_R32_SFLOAT) : VK_NULL_HANDLE;
		const PanelConstants constants = PanelsOf(f, now, 0.0f);
		if (!motionTo || !depthTo || !f.panelWordsBuf || !f.panelBackBuf || !f.panelFound || !BindPanels(d, f, command, now, before, constants, motionTo, depthTo, VK_NULL_HANDLE))
		{
			HudPanels::Say(HudPanels::State::Failed);
			return;
		}
		if (fresh)
			d.vkCmdFillBuffer(command, f.panelWordsBuf, 0, VK_WHOLE_SIZE, 0u);
		const auto run = [&](VkPipeline pipeline, uint32_t x, uint32_t y) {
			StageBarrier(d, command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
				VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
			d.vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
			d.vkCmdDispatch(command, x, y, 1u);
		};
		const auto groups = [](uint32_t pixels, uint32_t each) { return (pixels + each * 8u - 1u) / (each * 8u); };
		run(d.panelPipelines[0], groups(f.width, 16u), groups(f.height, 16u));
		run(d.panelPipelines[1], 1u, 1u);
		run(d.panelPipelines[2], groups(f.width, 8u), groups(f.height, 8u));
		run(d.panelPipelines[3], groups(f.width, 8u), groups(f.height, 8u));
		run(d.panelWritePipelines[wide ? 1 : 0], groups(now.motionSize.x, 1u), groups(now.motionSize.y, 1u));
		StageBarrier(d, command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
			VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT);
		const VkBufferCopy copy{ kChosen * 4u, 0, (kKept + kCounts) * 4u };
		d.vkCmdCopyBuffer(command, f.panelWordsBuf, f.panelBackBuf, 1, &copy);
		now.panels = true;
		if (HudPanels::Now() != HudPanels::State::Looking)
			Log::Info("hud_panels \"state\":\"looking\",\"api\":\"vulkan\",\"size\":\"{}x{}\",\"vectors\":\"{}x{}\",\"scale\":\"{:.3f} {:.3f}\",\"inverted\":{}", f.width, f.height, now.motionSize.x,
				now.motionSize.y, constants.vectorScale[0], constants.vectorScale[1], f.inverted);
		HudPanels::Say(HudPanels::State::Looking);
		// Of a frame that the GPU has got to by now
		if (const uint32_t way = f.panelFound[0]; way != 0u && way <= kSide * kSide)
		{
			HudPanels::Slid();
			if (f.panelsTold < 5u)
			{
				++f.panelsTold;
				Log::Info("hud_panels \"state\":\"found\",\"api\":\"vulkan\",\"x\":{},\"y\":{}", static_cast<int32_t>(kReach) - static_cast<int32_t>((way - 1u) % kSide),
					static_cast<int32_t>(kReach) - static_cast<int32_t>((way - 1u) / kSide));
			}
		}
	}
	// A picture without interface by the alpha of the shown one, in a game that gives none (HudByAlpha.h). With a real frame, once it's in its slot. before: the
	// slot of the one that it goes on from, or none. rendered: the size that the game renders the scene at
	void RecordAlpha(const Device& d, Feature& f, VkCommandBuffer command, Slot& now, const Slot* before, const xefgd_2d_t& rendered) noexcept
	{
		constexpr uint32_t kAlphas = 256u;
		now.byAlpha = false;
		if (!d.alphaReady || f.givesHudless || !f.hudDecision.runCleanerUi || !IsVkToneMapSupported(f.format) || !now.backbuffer || now.bbBase.x || now.bbBase.y ||
			now.bbSize.x != f.width || now.bbSize.y != f.height || !now.motion || !now.motionSize.x || !now.motionSize.y)
			return;
		ID3D12Device* const d3d = d.d3d.Get();
		if (!f.alphaWords)
		{
			D3D12_RESOURCE_DESC desc{};
			desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
			desc.Width = (kAlphas + uint64_t{ (f.width + 7u) / 8u } * ((f.height + 7u) / 8u) * 2u) * 4u; // this frame's cells and the one before's by turns
			desc.Height = desc.DepthOrArraySize = desc.MipLevels = 1;
			desc.SampleDesc.Count = 1;
			desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
			desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
			const D3D12_HEAP_PROPERTIES own{ D3D12_HEAP_TYPE_DEFAULT }, back{ D3D12_HEAP_TYPE_READBACK };
			void* mapped = nullptr;
			if (SUCCEEDED(d3d->CreateCommittedResource(&own, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&f.alphaWords))))
				f.alphaWordsBuf = xvk::BufferOf(f.alphaWords.Get());
			desc.Width = kAlphas * 4u;
			desc.Flags = D3D12_RESOURCE_FLAG_NONE;
			if (SUCCEEDED(d3d->CreateCommittedResource(&back, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&f.alphaBack))) &&
				SUCCEEDED(f.alphaBack->Map(0, nullptr, &mapped)) && mapped)
			{
				std::memset(mapped, 0, kAlphas * 4u);
				f.alphaBackBuf = xvk::BufferOf(f.alphaBack.Get());
				f.alphaCounted = static_cast<const volatile uint32_t*>(mapped);
			}
			if (f.alphaWordsBuf)
				d.vkCmdFillBuffer(command, f.alphaWordsBuf, 0, VK_WHOLE_SIZE, 0u);
			f.alphaFresh = true;
			HudByAlpha::Say(-1);
		}
		// As the pictures are, not as the passes that write them see them: this one has its colors in the usual order
		const VkFormat color = f.format == DXGI_FORMAT_R10G10B10A2_UNORM ? VK_FORMAT_A2B10G10R10_UNORM_PACK32 :
			f.format == DXGI_FORMAT_B8G8R8A8_UNORM ? VK_FORMAT_B8G8R8A8_UNORM : VK_FORMAT_R8G8B8A8_UNORM;
		constexpr VkFormat kBare = VK_FORMAT_A2B10G10R10_UNORM_PACK32;
		const VkImageView shown = xvk::SampledImageView(now.backbuffer.Get(), color),
			vectors = xvk::SampledImageView(now.motion.Get(), f.motionFormat == DXGI_FORMAT_R32G32_FLOAT ? VK_FORMAT_R32G32_SFLOAT : VK_FORMAT_R16G16_SFLOAT);
		if (!f.alphaWordsBuf || !f.alphaBackBuf || !f.alphaCounted || !shown || !vectors)
			return;

		AlphaConstants constants{ { f.width, f.height }, { now.motionBase.x, now.motionBase.y }, { now.motionSize.x, now.motionSize.y },
			{ now.motionScaleX * static_cast<float>(f.width) / static_cast<float>(now.motionSize.x), now.motionScaleY * static_cast<float>(f.height) / static_cast<float>(now.motionSize.y) },
			{ rendered.x, rendered.y }, 0.0f, 0u, 0u };
		const auto run = [&](uint32_t pass, const VkImageView (&read)[4], VkImageView to, const VkDescriptorBufferInfo& words, uint32_t x, uint32_t y) {
			VkDescriptorImageInfo images[6]{};
			VkWriteDescriptorSet writes[7]{};
			uint32_t count = 0u;
			for (uint32_t i = 0; i < 4u; ++i)
			{
				images[i] = { VK_NULL_HANDLE, read[i], VK_IMAGE_LAYOUT_GENERAL };
				writes[count++] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, i, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &images[i], nullptr, nullptr };
			}
			if (to)
			{
				images[4] = { VK_NULL_HANDLE, to, VK_IMAGE_LAYOUT_GENERAL };
				writes[count++] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 4u, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &images[4], nullptr, nullptr };
			}
			writes[count++] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 5u, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &words, nullptr };
			images[5] = { d.alphaSampler, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED };
			writes[count++] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 6u, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLER, &images[5], nullptr, nullptr };
			StageBarrier(d, command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
				VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
			d.vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, d.alphaPipelines[pass]);
			d.vkCmdPushDescriptorSetKHR(command, VK_PIPELINE_BIND_POINT_COMPUTE, d.alphaPipelineLayout, 0, count, writes);
			d.vkCmdPushConstants(command, d.alphaPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(constants), &constants);
			d.vkCmdDispatch(command, x, y, 1u);
			StageBarrier(d, command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
				VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT);
		};

		// Every frame's alphas are counted, also while they don't tell. The CPU reads what the GPU has got to by now
		run(0u, { shown, shown, shown, vectors }, VK_NULL_HANDLE, { f.alphaWordsBuf, 0, kAlphas * 4u }, ((f.width + 3u) / 4u + 7u) / 8u, ((f.height + 3u) / 4u + 7u) / 8u);
		const VkBufferCopy copy{ 0, 0, kAlphas * 4u };
		d.vkCmdCopyBuffer(command, f.alphaWordsBuf, f.alphaBackBuf, 1, &copy);
		if (f.alphaBase.Look(f.alphaCounted))
		{
			f.alphaFresh = true;
			HudByAlpha::Say(f.alphaBase.Base());
			if (f.alphaTold++ < 8u)
			{
				if (f.alphaBase.Base() < 0)
					Log::Info("Vulkan Cleaner UI: the game gives no picture without HUD, and the frame's alpha doesn't tell where the HUD is");
				else
					Log::Info("Vulkan Cleaner UI: the game gives no picture without HUD, so the HUD is looked for by the frame's alpha ({} of 255 where there's none, more on "
						"{:.1f} % of the frame)", f.alphaBase.Base(), f.alphaBase.Share() * 100.0f);
			}
		}
		if (f.alphaBase.Base() < 0)
			return;
		if (!now.bare && FAILED(CreateTexture(d3d, f.width, f.height, DXGI_FORMAT_R10G10B10A2_UNORM, now.bare)))
			return;
		const VkImageView to = xvk::StorageImageView(now.bare.Get(), kBare);
		// A picture made with another alpha has other things for interface
		const bool goesOn = before && before != &now && before->byAlpha && before->bare && before->backbuffer && !std::exchange(f.alphaFresh, false);
		const VkImageView shownBefore = goesOn ? xvk::SampledImageView(before->backbuffer.Get(), color) : shown,
			bareBefore = goesOn ? xvk::SampledImageView(before->bare.Get(), kBare) : shown;
		if (!to || !shownBefore || !bareBefore)
			return;
		constants.history = goesOn ? 1u : 0u;
		constants.base = static_cast<float>(f.alphaBase.Base()) / 255.0f;
		constants.frame = ++f.alphaFrame;
		run(1u, { shown, shownBefore, bareBefore, vectors }, to, { f.alphaWordsBuf, kAlphas * 4u, VK_WHOLE_SIZE }, (f.width + 7u) / 8u, (f.height + 7u) / 8u);
		now.byAlpha = true;
	}

	// Tier 2's and 3's pictures with a film grain that the game adds after its picture without interface (src/HudGrain.h)
	bool LooksForGrain(const Device& d) noexcept { return d.hudGrainReady && Plugin::options.hudGrain.load(std::memory_order_relaxed); }

	// The counters of what differs, before a pass that counts, and after it into this frame's place. look: with those of a grain. byGrain: that was left alone
	void ZeroHudDiff(const Device& d, const Feature& f, VkCommandBuffer command, bool look) noexcept
	{
		d.vkCmdFillBuffer(command, f.hudCounterGpuBuf, 0, 4, 0u);
		if (look)
			d.vkCmdFillBuffer(command, f.hudCounterGpuBuf, 8, 8, 0u);
	}
	void KeepHudDiff(const Device& d, Feature& f, VkCommandBuffer command, bool matched, bool look, bool byGrain) noexcept
	{
		const VkBufferCopy copy[2] = { { 0, 0, 4 }, { 8, 8, 8 } };
		d.vkCmdCopyBuffer(command, f.hudCounterGpuBuf, f.hudCounterReadbackBuf[f.hudReadbackSlot], look ? 2u : 1u, copy);
		f.hudReadbackHasDiff[f.hudReadbackSlot] = true;
		f.hudReadbackDiffFromToneMatch[f.hudReadbackSlot] = matched;
		f.hudReadbackLooked[f.hudReadbackSlot] = look;
		f.hudReadbackByGrain[f.hudReadbackSlot] = byGrain;
	}
	// One tile in sixteen, beside a pass that counts
	void RecordGrainLook(const Device& d, const Feature& f, VkCommandBuffer command, int format, VkImageView real, VkImageView hudless, uint32_t flags = 0u) noexcept
	{
		static_assert(HudTier::HudGrainWatch::kCell == 4u * 8u);
		RecordHudDispatch(d, command, d.hudGrainPipelines[format], real, hudless, real, f.hudCounterGpuBuf, f.width, f.height, HudTier::kGrainMost, flags, 4u);
	}

	// Cleaner UI takes each pixel that isn't as in the shown picture for interface, and with a film grain over that one it's all of them: nothing would be
	// of use. So where the grain has been seen, the slot's picture without interface gets it, as all that isn't interface is the shown one's there
	// False if it isn't looked for
	bool RecordGrained(const Device& d, Feature& f, VkCommandBuffer command, Slot& slot) noexcept
	{
		slot.grained = false;
		if (!f.hudDecision.runCleanerUi || !f.hudDecision.cleanerUiByImage || !slot.hasHudless || !slot.bbView || !slot.hudlessView || !d.hudGrainedReady || !LooksForGrain(d))
			return false;
		const int format = f.format == DXGI_FORMAT_R10G10B10A2_UNORM ? 1 : 0;
		ZeroHudDiff(d, f, command, true);
		StageBarrier(d, command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
		RecordGrainLook(d, f, command, format, slot.bbView, slot.hudlessView, HudTier::kHudFlagFine);
		if (f.hudGrain.On())
		{
			const D3D12_RESOURCE_DESC own = slot.hudless->GetDesc();
			const D3D12_RESOURCE_DESC there = f.grained ? f.grained->GetDesc() : D3D12_RESOURCE_DESC{};
			if (!f.grained || there.Width != own.Width || there.Height != own.Height || there.Format != own.Format)
			{
				f.grainedView = VK_NULL_HANDLE;
				f.grained.Reset();
				if (SUCCEEDED(CreateTexture(d.d3d.Get(), static_cast<uint32_t>(own.Width), own.Height, own.Format, f.grained)))
					f.grainedView = xvk::StorageImageView(f.grained.Get(), static_cast<VkFormat>(
						VulkanPolicy::ColorStorageViewFormat(static_cast<uint32_t>(f.format), gDevice.bgra8StorageSupported)));
			}
			slot.grained = f.grainedView != VK_NULL_HANDLE;
			if (slot.grained)
			{
				RecordHudDispatch(d, command, d.hudGrainedPipelines[format], slot.bbView, slot.hudlessView, f.grainedView, f.hudCounterGpuBuf, f.width, f.height, f.hudGrain.Limit(), 0u);
				HudTier::NoteHudGrain(GetTickCount64(), f.hudGrain.Steps());
			}
		}
		StageBarrier(d, command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
			VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
		KeepHudDiff(d, f, command, false, true, false);
		f.hudReadbackHasDiff[f.hudReadbackSlot] = false; // what differs isn't counted here
		if (slot.grained)
			CopyImage(d, command, xvk::ImageOf(f.grained.Get()), VK_IMAGE_LAYOUT_GENERAL, xvk::ImageOf(slot.hudless.Get()), VK_IMAGE_LAYOUT_GENERAL, f.width, f.height);
		StageBarrier(d, command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
			VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
		return true;
	}

	// A thin mark that stays while a panel slides, into the generated frames of a recording
	void StampPanels(const Device& d, const Feature& f, VkCommandBuffer command, const VulkanPolicy::OutputRange& range) noexcept
	{
		const Slot& now = f.slots[f.activeBatchSlot];
		const Slot& before = f.slots[f.activeBatchSlot ^ 1u];
		if (!now.panels || f.exec.next.resetHistory != 0u)
			return;
		for (uint32_t k = 0; k < range.count; ++k)
		{
			const uint32_t outIdx = range.first + k;
			if (outIdx >= f.outputViews.size() || !f.outputViews[outIdx] ||
				!BindPanels(d, f, command, now, before, PanelsOf(f, now, VulkanPolicy::TimeOfOutput(outIdx, f.exec.numInterpolatedFrames)), VK_NULL_HANDLE, VK_NULL_HANDLE, f.outputViews[outIdx]))
				continue;
			StageBarrier(d, command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
				VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
			d.vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, d.panelStampPipelines[f.format == DXGI_FORMAT_R10G10B10A2_UNORM ? 1 : 0]);
			d.vkCmdDispatch(command, (f.width + 7u) / 8u, (f.height + 7u) / 8u, 1u);
		}
		StageBarrier(d, command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
			VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT);
	}

	// A cut between the two real frames that neither the game nor its camera tells of: the generated frames of a recording are the newer real one then
	// (SceneCut.h). It's looked for once for a pair, with its first output. The frames are written by then, and are read or written again after it
	void RecordSceneCut(const Device& d, Feature& f, VkCommandBuffer command, const VulkanPolicy::OutputRange& range) noexcept
	{
		constexpr uint32_t kFits = 4u, kChanged = 5u, kCuts = 6u, kTold = 8u, kWords = 8u + 16u * 9u * 8u; // as the shader has them
		const Slot& now = f.slots[f.activeBatchSlot];
		const Slot& before = f.slots[f.activeBatchSlot ^ 1u];
		if (range.first == 0u)
		{
			f.cutLooked = false;
			if (f.exec.next.resetHistory != 0u)
				return; // no pair
			if (f.cameraMoved)
			{
				SceneCut::Say(SceneCut::State::CameraTells);
				return;
			}
			const auto whole = [&](const Slot& s) { return s.backbuffer && !s.bbBase.x && !s.bbBase.y && s.bbSize.x == f.width && s.bbSize.y == f.height; };
			if (!d.cutReady || !f.vectorsWhole || !IsVkToneMapSupported(f.format) || !whole(now) || !whole(before) || !now.motion || !now.motionSize.x || !now.motionSize.y ||
				now.motionScaleX == 0.0f || now.motionScaleY == 0.0f)
			{
				SceneCut::Say(d.cutReady ? SceneCut::State::NotHere : SceneCut::State::Failed);
				return;
			}
		}
		else if (!f.cutLooked)
			return;
		bool fresh = false;
		if (!f.cutWords)
		{
			D3D12_RESOURCE_DESC desc{};
			desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
			desc.Width = kWords * 4u;
			desc.Height = desc.DepthOrArraySize = desc.MipLevels = 1;
			desc.SampleDesc.Count = 1;
			desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
			desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
			const D3D12_HEAP_PROPERTIES own{ D3D12_HEAP_TYPE_DEFAULT }, back{ D3D12_HEAP_TYPE_READBACK };
			void* mapped = nullptr;
			if (SUCCEEDED(d.d3d->CreateCommittedResource(&own, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&f.cutWords))))
				f.cutWordsBuf = xvk::BufferOf(f.cutWords.Get());
			desc.Width = kTold * 4u;
			desc.Flags = D3D12_RESOURCE_FLAG_NONE;
			if (SUCCEEDED(d.d3d->CreateCommittedResource(&back, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&f.cutBack))) &&
				SUCCEEDED(f.cutBack->Map(0, nullptr, &mapped)) && mapped)
			{
				std::memset(mapped, 0, kTold * 4u);
				f.cutBackBuf = xvk::BufferOf(f.cutBack.Get());
				f.cutFound = static_cast<const volatile uint32_t*>(mapped);
			}
			fresh = true;
		}

		const auto color = static_cast<VkFormat>(VulkanPolicy::ColorStorageViewFormat(static_cast<uint32_t>(f.format), gDevice.bgra8StorageSupported));
		const VkFormat motion = f.motionFormat == DXGI_FORMAT_R32G32_FLOAT ? VK_FORMAT_R32G32_SFLOAT : VK_FORMAT_R16G16_SFLOAT;
		VkDescriptorImageInfo images[4] = { { d.sampler, xvk::SampledImageView(now.backbuffer.Get(), color), VK_IMAGE_LAYOUT_GENERAL },
			{ d.sampler, xvk::SampledImageView(before.backbuffer.Get(), color), VK_IMAGE_LAYOUT_GENERAL },
			{ d.sampler, xvk::SampledImageView(now.motion.Get(), motion), VK_IMAGE_LAYOUT_GENERAL }, {} };
		if (!f.cutWordsBuf || !f.cutBackBuf || !f.cutFound || !images[0].imageView || !images[1].imageView || !images[2].imageView)
		{
			SceneCut::Say(SceneCut::State::Failed);
			return;
		}
		const VkDescriptorBufferInfo words{ f.cutWordsBuf, 0, VK_WHOLE_SIZE };
		VkWriteDescriptorSet writes[5]{};
		for (uint32_t i = 0; i < 5u; ++i)
			writes[i] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, i < 2u ? i : i == 2u ? 4u : i == 3u ? 8u : 9u, 0, 1,
				i < 3u ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : i == 3u ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
				i == 3u ? nullptr : &images[i < 3u ? i : 3u], i == 3u ? &words : nullptr, nullptr };
		const struct
		{
			uint32_t size[2], vectorBase[2], vectorSize[2];
			float vectorScale[2];
		} constants{ { f.width, f.height }, { now.motionBase.x, now.motionBase.y }, { now.motionSize.x, now.motionSize.y },
			{ now.motionScaleX * static_cast<float>(f.width) / static_cast<float>(now.motionSize.x), now.motionScaleY * static_cast<float>(f.height) / static_cast<float>(now.motionSize.y) } };
		static_assert(sizeof(constants) == 32u);
		const auto run = [&](VkPipeline pipeline, uint32_t descriptors, uint32_t x, uint32_t y) {
			StageBarrier(d, command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
				VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
			d.vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
			d.vkCmdPushDescriptorSetKHR(command, VK_PIPELINE_BIND_POINT_COMPUTE, d.trailPipelineLayout, 0, descriptors, writes);
			d.vkCmdPushConstants(command, d.trailPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(constants), &constants);
			d.vkCmdDispatch(command, x, y, 1u);
		};
		if (fresh)
			d.vkCmdFillBuffer(command, f.cutWordsBuf, 0, VK_WHOLE_SIZE, 0u);
		if (range.first == 0u)
		{
			run(d.cutPipelines[0], 4u, 16u, 9u);
			run(d.cutPipelines[1], 4u, 1u, 1u);
			StageBarrier(d, command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
			const VkBufferCopy copy{ 0, 0, kTold * 4u };
			d.vkCmdCopyBuffer(command, f.cutWordsBuf, f.cutBackBuf, 1, &copy);
			f.cutLooked = true;
			if (SceneCut::Now() != SceneCut::State::Looking)
				Log::Info("scene_cut \"state\":\"looking\",\"api\":\"vulkan\",\"size\":\"{}x{}\",\"vectors\":\"{}x{}\",\"scale\":\"{:.3f} {:.3f}\",\"format\":{}", f.width, f.height, now.motionSize.x,
					now.motionSize.y, constants.vectorScale[0], constants.vectorScale[1], static_cast<uint32_t>(f.format));
			SceneCut::Say(SceneCut::State::Looking);
			// Of a frame that the GPU has got to by now
			if (const uint32_t seen = f.cutFound[kCuts]; seen > f.cutTold)
			{
				SceneCut::Count(seen - f.cutTold);
				if (f.cutTold < 8u)
					Log::Info("scene_cut \"state\":\"cut\",\"api\":\"vulkan\",\"count\":{},\"fits\":{:.2f},\"changed\":{:.2f}", seen, std::bit_cast<float>(static_cast<uint32_t>(f.cutFound[kFits])),
						std::bit_cast<float>(static_cast<uint32_t>(f.cutFound[kChanged])));
				f.cutTold = seen;
			}
		}
		for (uint32_t k = 0; k < range.count; ++k)
		{
			const uint32_t outIdx = range.first + k;
			if (outIdx >= f.outputViews.size() || !f.outputViews[outIdx])
				continue;
			images[3] = { VK_NULL_HANDLE, f.outputViews[outIdx], VK_IMAGE_LAYOUT_GENERAL };
			run(d.cutStampPipelines[f.format == DXGI_FORMAT_R10G10B10A2_UNORM ? 1 : 0], 5u, (f.width + 7u) / 8u, (f.height + 7u) / 8u);
		}
		StageBarrier(d, command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
			VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT);
	}

	// Tells the caller whether the frame is only the real one again: by what was made of it, or by whether the GPU found a cut in its pair (SkipHint.h)
	void TellSkip(const Device& d, Feature& f, VkCommandBuffer command, const NgxResource* given, bool skip) noexcept
	{
		if (!given || given->type != NgxResourceBuffer)
			return;
		const auto& to = *reinterpret_cast<const NgxBuffer*>(given);
		const bool cut = !skip && f.cutLooked && f.cutWordsBuf != VK_NULL_HANDLE;
		if (to.buffer == VK_NULL_HANDLE || to.bytes < sizeof(uint32_t) || !f.skipMarks.Needs(to.buffer, skip || cut))
			return;
		StageBarrier(d, command, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
			VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
		if (cut)
		{
			const VkBufferCopy verdict{ 0, 0, sizeof(uint32_t) }; // the shader's first word
			d.vkCmdCopyBuffer(command, f.cutWordsBuf, to.buffer, 1, &verdict);
		}
		else
			d.vkCmdFillBuffer(command, to.buffer, 0, sizeof(uint32_t), skip ? 1u : 0u);
		StageBarrier(d, command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
			VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
		if (skip && !std::exchange(f.skipTold, true))
			Log::Info("skip_hint \"state\":\"told\",\"api\":\"vulkan\",\"bytes\":{}", to.bytes);
	}

	// XeFG records the outputs `range` names (from output 0 also the pair's shared work) with the batch's call, into the
	// open recording
	bool RecordOutputs(Device& d, Feature& f, VkCommandBuffer command, const VulkanPolicy::OutputRange& range)
	{
		f.exec.firstFrameIndex = range.first;
		f.exec.frameCount = range.count;

		ID3D12Device* d3d = d.d3d.Get();

		if (!f.list)
		{
			if (FAILED(d3d->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, f.allocator.Get(), nullptr,
					IID_PPV_ARGS(&f.list))))
			{
				f.fault = "command_list";
				return false;
			}
		}
		else if (FAILED(f.allocator->Reset()) || FAILED(f.list->Reset(f.allocator.Get(), nullptr)))
		{
			f.fault = "command_list_reset";
			return false;
		}

		static const std::wstring sCoopBenchEnv = []() {
			wchar_t buf[16]{};
			const DWORD n = GetEnvironmentVariableW(L"XEFG_WMMA_GPU_BENCH", buf, static_cast<DWORD>(std::size(buf)));
			return (n > 0 && n < std::size(buf)) ? std::wstring(buf, n) : std::wstring();
		}();
		static const bool sGpuProfilerEnv = []() noexcept {
			wchar_t buf[16]{};
			const DWORD n = GetEnvironmentVariableW(L"XEFG_GPU_PROFILER", buf, static_cast<DWORD>(std::size(buf)));
			return n > 0 && n < std::size(buf) && VulkanPolicy::IsOnWord(std::wstring_view(buf, n));
		}();
		const bool uiGpuProfOpt = Plugin::options.gpuProfiler.load(std::memory_order_relaxed);
		const bool hudWanted = Plugin::HudTimingWanted();
		const bool vkGpuProf = VulkanPolicy::ShouldEnableVkGpuProfiler(sGpuProfilerEnv, uiGpuProfOpt, hudWanted);
		const bool uiGpuProf = uiGpuProfOpt && hudWanted;
		const bool uiWmmaBench = Plugin::options.wmmaGpuBench.load(std::memory_order_relaxed);
		const bool coopBenchWanted = d.coopInstalled && VulkanPolicy::ShouldEnableWmmaGpuBench(sCoopBenchEnv, uiWmmaBench, uiGpuProf);
		const bool measureGpuProf = xefg_measure::IsMeasuringOnRoute(xefg_measure::Route::Vulkan);
		const bool profWanted = (vkGpuProf || coopBenchWanted || measureGpuProf) &&
			d.vkCreateQueryPool && d.vkCmdResetQueryPool && d.vkCmdWriteTimestamp && d.vkGetQueryPoolResults &&
			d.timestampPeriodNs > 0.0f && d.timestampValidBits > 0u;
		bool profActive = false;
		uint32_t profBase = 0;
		uint32_t profWriteSlot = 0;
		if (profWanted)
		{
			if (!f.profPool)
			{
				VkQueryPoolCreateInfo qci{ VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO };
				qci.queryType = VK_QUERY_TYPE_TIMESTAMP;
				qci.queryCount = Feature::kProfRing * 4u;
				if (d.vkCreateQueryPool(d.device, &qci, nullptr, &f.profPool) == VK_SUCCESS)
				{
					f.profWarmupRemaining = Feature::kProfWarmupSamples;
					f.profWindowSamples = 0u;
					f.profWindowRealFrames = 0u;
					f.profWindowGenFrames = 0u;
					f.profWindowTotalMs = 0.0;
					f.profWindowInterpMs = 0.0;
					f.profWindowHudMs = 0.0;
					f.profWindowNotReady = 0u;
					f.profWindowRingFull = 0u;
				}
			}
			if (f.profPool)
			{
				const auto plan = VulkanPolicy::ProfRingSlots(f.profSlot, Feature::kProfRing, Feature::kProfDelay);
				profWriteSlot = plan.writeSlot;
				if (f.profWritten[profWriteSlot])
				{
					if (f.profWarmupRemaining == 0u)
						++f.profWindowRingFull;
					f.profWritten[profWriteSlot] = false;
					f.profNotReadyCounted[profWriteSlot] = false;
				}
				if (plan.canRead)
				{
					const uint64_t oldestSeq = f.profSlot >= (Feature::kProfRing - 1u) ? (f.profSlot - (Feature::kProfRing - 1u)) : 0ull;
					const uint64_t newestSeq = f.profSlot - Feature::kProfDelay;
					for (uint64_t qSeq = oldestSeq; qSeq <= newestSeq; ++qSeq)
					{
						const uint32_t readSlot = static_cast<uint32_t>(qSeq % Feature::kProfRing);
						if (!f.profWritten[readSlot])
							continue;
						uint64_t ts[4]{};
						const VkResult qRes = d.vkGetQueryPoolResults(d.device, f.profPool, readSlot * 4u, 4u, sizeof(ts), ts, sizeof(uint64_t),
							VK_QUERY_RESULT_64_BIT);
						if (qRes == VK_ERROR_DEVICE_LOST)
						{
							if (!d.abandoned.exchange(true, std::memory_order_acq_rel))
								Log::Warn("Vulkan: VK_ERROR_DEVICE_LOST detected in profiler query; abandoning device teardown");
							if (d.d3d)
								xvk::AbandonDevice(d.d3d.Get());
							f.fault = "device_lost";
							return false;
						}
						if (qRes == VK_NOT_READY)
						{
							if (!f.profNotReadyCounted[readSlot])
							{
								f.profNotReadyCounted[readSlot] = true;
								if (f.profWarmupRemaining == 0u)
									++f.profWindowNotReady;
							}
							break;
						}
						f.profWritten[readSlot] = false;
						f.profNotReadyCounted[readSlot] = false;
						if (qRes == VK_SUCCESS)
						{
							const float tot = VulkanPolicy::ComputeGpuTimestampMs(ts[0], ts[3], d.timestampValidBits, d.timestampPeriodNs);
							const float interp = VulkanPolicy::ComputeGpuTimestampMs(ts[1], ts[2], d.timestampValidBits, d.timestampPeriodNs);
							const float hud = VulkanPolicy::ComputeGpuTimestampMs(ts[2], ts[3], d.timestampValidBits, d.timestampPeriodNs);
							if (tot >= 0.0f && interp >= 0.0f && hud >= 0.0f)
							{
								const uint64_t mId = f.profMeasureRealFrameId[readSlot];
								if (mId != 0u)
								{
									// Only a real frame with every generated frame's reading counts: a sum with one missing would look faster
									if (f.profMeasureAccumId != mId)
									{
										f.profMeasureAccumId = mId;
										f.profMeasureAccumMs = 0.0;
										f.profMeasureAccumGen = 0u;
									}
									f.profMeasureAccumMs += static_cast<double>(tot);
									f.profMeasureAccumGen += f.profGenFrames[readSlot];
									if (f.profMeasureAccumGen == f.profMeasureTotalGen[readSlot])
										xefg_measure::OnGpuSample(xefg_measure::Route::Vulkan, mId, f.profMeasureAccumMs);
								}
								if (!f.profHasReading)
								{
									f.profTotalMs = tot;
									f.profInterpMs = interp;
									f.profHudMs = hud;
									f.profHasReading = true;
								}
								else
								{
									f.profTotalMs = f.profTotalMs * 0.85f + tot * 0.15f;
									f.profInterpMs = f.profInterpMs * 0.85f + interp * 0.15f;
									f.profHudMs = f.profHudMs * 0.85f + hud * 0.15f;
								}
								if (vkGpuProf)
								{
									if (f.profWarmupRemaining > 0u)
									{
										--f.profWarmupRemaining;
									}
									else
									{
										++f.profWindowSamples;
										if (f.profFrameStart[readSlot])
											++f.profWindowRealFrames;
										f.profWindowTotalMs += static_cast<double>(tot);
										f.profWindowInterpMs += static_cast<double>(interp);
										f.profWindowHudMs += static_cast<double>(hud);
										f.profWindowGenFrames += f.profGenFrames[readSlot];
										if (f.profWindowRealFrames >= Feature::kProfLogWindow)
										{
											// Per real frame: every recording of the window (one per generated frame without whole
											// batches) summed, divided by the real frames they belong to
											const double realFrames = static_cast<double>(f.profWindowRealFrames);
											const double avgRealMs = f.profWindowTotalMs / realFrames;
											const double avgInterpMs = f.profWindowInterpMs / realFrames;
											const double avgHudMs = f.profWindowHudMs / realFrames;
											const double avgGenMs = f.profWindowGenFrames > 0u
												? (f.profWindowInterpMs / static_cast<double>(f.profWindowGenFrames))
												: 0.0;
											Log::Info(
												"GPU time (60-frame avg): {:.3f} ms/real frame, {:.3f} ms/gen frame (stale={}) "
												"api=vulkan interp_ms={:.3f} hud_ms={:.3f} not_ready={} ring_full={}",
												avgRealMs, avgGenMs, f.profWindowRingFull,
												avgInterpMs, avgHudMs, f.profWindowNotReady, f.profWindowRingFull);
											f.profWindowSamples = 0u;
					f.profWindowRealFrames = 0u;
											f.profWindowGenFrames = 0u;
											f.profWindowTotalMs = 0.0;
											f.profWindowInterpMs = 0.0;
											f.profWindowHudMs = 0.0;
											f.profWindowNotReady = 0u;
											f.profWindowRingFull = 0u;
										}
									}
								}
							}
							if (coopBenchWanted)
							{
								const auto sampleStride = f.profBatchStride[readSlot];
								if (sampleStride == VulkanPolicy::BatchStrideKind::Mixed || sampleStride == VulkanPolicy::BatchStrideKind::Fallback)
								{
									if (sampleStride == VulkanPolicy::BatchStrideKind::Mixed)
										++f.coopBenchMixedSkipped;
									else
										++f.coopBenchFallbackSkipped;
									const auto now = std::chrono::steady_clock::now();
									if (f.coopBenchSkipLastLogAt.time_since_epoch().count() == 0 ||
										(now - f.coopBenchSkipLastLogAt) >= std::chrono::seconds(5))
									{
										Log::Info("coopmat_gpu_bench excluded non-uniform batches (mixed={}, fallback={})",
											f.coopBenchMixedSkipped, f.coopBenchFallbackSkipped);
										f.coopBenchMixedSkipped = 0;
										f.coopBenchFallbackSkipped = 0;
										f.coopBenchSkipLastLogAt = now;
									}
								}
								else if (sampleStride == VulkanPolicy::BatchStrideKind::Stride4 || sampleStride == VulkanPolicy::BatchStrideKind::Stride5)
								{
									if (f.coopBenchActiveStride != sampleStride)
									{
										f.coopBenchActiveStride = sampleStride;
										f.coopBenchWindow.Reset();
									}
									if (interp >= 0.0f)
									{
									const auto rep = f.coopBenchWindow.Sample(interp, f.profGenFrames[readSlot]);
									if (rep.ready)
									{
										Log::Info(
											"coopmat_gpu_bench \"scope\":\"xefg_execute_only\",\"stride\":{},\"batches\":{},\"gen_frames\":{},\"batch_avg_ms\":{:.3f},"
											"\"batch_p50_ms\":{:.3f},\"batch_p95_ms\":{:.3f},\"batch_min_ms\":{:.3f},"
											"\"batch_max_ms\":{:.3f},\"amortized_per_gen_frame_ms\":{:.3f}",
											VulkanPolicy::BatchStrideTag(sampleStride), rep.batches, rep.genFrames, rep.batchAvgMs, rep.batchP50Ms, rep.batchP95Ms,
											rep.batchMinMs, rep.batchMaxMs, rep.perGenFrameAvgMs);
									}
									}
								}
							}
						}
					}
				}
				if (f.exec.next.resetHistory != 0u)
				{
					f.profWarmupRemaining = Feature::kProfWarmupSamples;
					f.profWindowSamples = 0u;
					f.profWindowRealFrames = 0u;
					f.profWindowGenFrames = 0u;
					f.profWindowTotalMs = 0.0;
					f.profWindowInterpMs = 0.0;
					f.profWindowHudMs = 0.0;
					f.profWindowNotReady = 0u;
					f.profWindowRingFull = 0u;
				}
				profBase = profWriteSlot * 4u;
				if (coopBenchWanted && d.d3d)
					xvk::ResetCoopMatrixBatchStride(d.d3d.Get());
				d.vkCmdResetQueryPool(command, f.profPool, profBase, 4u);
				d.vkCmdWriteTimestamp(command, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, f.profPool, profBase + 0u);
				d.vkCmdWriteTimestamp(command, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, f.profPool, profBase + 1u);
				profActive = true;
			}
		}

		const auto vkEffPath = EffectiveVulkanPath(d);
		const bool vkLatchedFallback = vkEffPath == Plugin::Path::Fallback &&
			xefg_dp4a_perf::IsLatchedOff() && EffectiveVulkanPath(d, true) == Plugin::Path::Dp4aPerformance;
		const auto dp4aFeat = xefg_dp4a_perf::ResolveDp4aFeatures({
			static_cast<int32_t>(vkEffPath),
			Plugin::options.shareFlows.load(std::memory_order_relaxed),
			Plugin::options.shareFlowsExplicit.load(std::memory_order_relaxed),
			static_cast<int8_t>(xefg_splat_policy::ReadSplatPadOverride()),
			vkLatchedFallback
		});
		bool paddedSplat = false;
		if (d.d3d)
		{
			const auto& given = f.exec.next;
			xvk::SetSplatPadded(d.d3d.Get(), (f.model != MfgKernels::Dp4aModel || dp4aFeat.allowPaddedSplat) &&
				xefg_splat_policy::ResolveHalfInputsAndPadSplat(given.backBuffer.size.x, given.backBuffer.size.y, given.depth.size.x, given.depth.size.y,
					given.motionVectors.size.x, given.motionVectors.size.y, /*halfInputsRequested=*/false, /*paddedSplatReady=*/true,
					xefg_splat_policy::ReadSplatPadOverride()).padSplat);
			paddedSplat = xvk::IsSplatPadded(d.d3d.Get());
		}
		const bool vkFlowUpReady = d.d3d && xvk::IsFlowUpReady(d.d3d.Get());
		uint32_t vkDotWave = 0u;
		const auto vkDotSupport = d.d3d ? xvk::DotSupport(d.d3d.Get(), &vkDotWave) : xefg_dp4a_perf::DotSupportLevel::None;
		const bool vkDotPayload = d.d3d && xvk::HasDotPayload(d.d3d.Get());
		const bool vkDotWholeOff = xefg_dp4a_perf::IsDisabledByEnv();
		const bool vkDotPortOff = xefg_dp4a_perf::IsPortDisabledByEnv();
		const auto vkDotGate = VulkanDp4aPolicy::ResolveVulkanDotPortGate({
			static_cast<int32_t>(vkEffPath),
			f.model,
			vkDotSupport,
			vkDotWave,
			vkDotPayload,
			vkDotPayload,
			ExecuteGuard::IsYielded(),
			vkDotWholeOff,
			vkDotPortOff,
			f.model == MfgKernels::MfgModel && Plugin::options.model16UNet.load(std::memory_order_relaxed),
			xefg_cuda::CoopMatrixActive()
		});
		if (f.model == MfgKernels::Dp4aModel && static_cast<int32_t>(vkEffPath) != f.dp4aPathLogged)
		{
			f.dp4aPathLogged = static_cast<int32_t>(vkEffPath);
			f.dp4aDotPortLoggedParts = 0u;
			f.dp4aDotPortOffReason.clear();
			Plugin::vulkanDp4aPerfState.store(
				Plugin::VulkanDp4aPerfStateFor(d.d3d != nullptr, d.d3d && xvk::HasFlowUpProgram(d.d3d.Get())),
				std::memory_order_release);
			const bool flowUpActive = dp4aFeat.wantFlowUp && vkFlowUpReady;
			if (vkEffPath == Plugin::Path::Dp4aPerformance)
			{
				const uint32_t parts = vkDotGate.active ? std::min<uint32_t>(xvk::DotPortedParts(), 3u) : 0u;
				if (vkDotGate.active)
					f.dp4aDotPortLoggedParts = parts;
				Log::Info("dp4a_performance {},\"api\":\"vulkan\"",
					xefg_dp4a_perf::FormatDp4aPerfLogFields(dp4aFeat.wantShareFlows, flowUpActive, paddedSplat,
						vkDotGate.active, parts));
			}
			else
			{
				Log::Info("fallback {},\"api\":\"vulkan\"",
					xefg_dp4a_perf::FormatFallbackLogFields(dp4aFeat.wantShareFlows, flowUpActive, paddedSplat, dp4aFeat.conservativeFallback));
			}
		}
		if (f.model == MfgKernels::Dp4aModel && vkEffPath == Plugin::Path::Dp4aPerformance && !vkDotGate.active)
		{
			const char* supportReason = d.d3d ? xvk::DotSupportReason(d.d3d.Get()) : "no_device";
			std::string key = std::string(vkDotGate.reason ? vkDotGate.reason : "inactive") + ":" + (supportReason ? supportReason : "none");
			if (key != f.dp4aDotPortOffReason)
			{
				f.dp4aDotPortOffReason = std::move(key);
				Log::Info("dp4a_performance \"dot_port\":\"off\",\"reason\":\"{}\",\"dot_support\":\"{}\",\"api\":\"vulkan\"",
					vkDotGate.reason ? vkDotGate.reason : "inactive",
					supportReason ? supportReason : "none");
			}
		}
		const bool wantShareFlows = (f.model == MfgKernels::Dp4aModel) &&
			dp4aFeat.wantShareFlows &&
			!ExecuteGuard::IsYielded() &&
			(ExecuteGuard::SelectShareFlowsMode(/*isVulkan=*/true, /*isDx12Host=*/false) == ExecuteGuard::ShareFlowsMode::PerBatch) &&
			!f.shareFlowsOff &&
			(f.exec.numInterpolatedFrames >= FallbackFlowScale::kMinMultiGenFrames) &&
			vkFlowUpReady;
		xvk::FlowShareRecording flowShare{};
		if (wantShareFlows)
		{
			FallbackFlowScale::InitVulkanShareBatch(flowShare.batch, f.exec.numInterpolatedFrames, true, f.shareFlowsOff);
			xvk::SetCommandListFlowShare(f.list.Get(), &flowShare);
		}
		if (d.coopInstalled && d.d3d)
		{
			// The game submits this recording, so no fence of ours marks it complete: poll a slot only after
			// kCoopParityRing more recordings (several real frames at FG x2..x6); the sentinel fill in TryLaunch turns
			// a readback that is still in flight into a mismatch rather than a false match.
			constexpr uint32_t kCoopParityRing = 16u;
			const uint32_t pSlot = f.coopParitySeq % kCoopParityRing;
			if (f.coopParitySeq >= kCoopParityRing)
				xvk::PollCoopMatrixParity(d.d3d.Get(), pSlot);
			xvk::SetCoopMatrixParitySlot(d.d3d.Get(), pSlot);
			++f.coopParitySeq;
		}
		ArmWarpLatch(d);
		// The game's pair of real frames, for all that is generated between them
		const bool cleanerUi = f.hudDecision.runCleanerUi && !f.cleanerUiWaits && d.d3d;
		// After a cut the newer frame stands in for the older one, too. All of it stays in its place then, whatever the motion vectors say, and would
		// pass for something that only an interface can be, for two seconds. DirectX 12 has no such pair. The game's own pictures tell it anyway
		const bool cleanerUiPair = cleanerUi && (f.exec.next.resetHistory == 0u || f.cleanerUiImages[0]);
		const uint32_t sharpUi = (WantedSharpUi(d.d3d.Get()) & kWantsSharpMotion) | (cleanerUi ? kWantsCleanerUi : 0u);
		ArmSharpUiLatch(d, sharpUi);
		IdleSharpUiLatch(d, sharpUi);
		uint64_t cleanerUiFrames = 0u, composed = 0u;
		if (d.d3d)
		{
			xvk::SetCleanerUiPair(d.d3d.Get(), cleanerUiPair ? f.cleanerUiRealPair : 0u, f.cleanerUiImages[0], f.cleanerUiImages[1], f.cleanerUiShown[0],
				f.cleanerUiShown[1], f.cleanerUiAlone, f.cleanerUiByAlpha, f.cleanerUiGrained);
			cleanerUiFrames = cleanerUi ? xvk::GetSharpHudStats(d.d3d.Get()).cleanerUiFrames : 0u;
			composed = xvk::OpticalComposeCommitCount(d.d3d.Get());
		}
		if (d.d3d)
			xvk::OfferOutput(d.d3d.Get(), range.count == 1u ? f.gamePicture.view : VK_NULL_HANDLE, f.gamePicture.format, f.width, f.height);
		xvk::SetPairFrames(range.first + 1u, f.exec.numInterpolatedFrames);
		xvk::DescribePair(f.context, f.exec.prev.viewMatrix, f.exec.next.viewMatrix, f.exec.next.resetHistory != 0u);
		const bool dotPortBegan = vkDotGate.active && xvk::BeginDotPort(f.list.Get(), vkDotGate.waveSize, f.model);
		CurvedFrames::Begin(f.exec.prev.viewMatrix, f.exec.next.viewMatrix, f.exec.next.projectionMatrix, f.exec.next.resetHistory != 0u);
		const xefgd_result_t result = CallXeFG("Execute", [&] { return XeFG::Execute(f.context, f.list.Get(), f.exec); });
		CurvedFrames::End();
		f.wroteGamePicture = d.d3d && xvk::TakeOffered(d.d3d.Get()) && result == XEFGD_RESULT_SUCCESS;
		if (d.d3d)
			xvk::SetCleanerUiPair(d.d3d.Get(), 0u); // the slots can go before the next recording
		// XeFG's own composition has no interface then: it gets the newer frame's below
		const bool interfaceMissing = f.cleanerUiShown[1] && d.d3d && xvk::OpticalComposeCommitCount(d.d3d.Get()) - composed < range.count;
		if (d.opticalLatchArmed && !d.opticalLatchCleared && d.d3d && ++d.opticalLatchFrames &&
		    // The composition can turn itself off (never_matched, stale_read): no crash of its own, but an untested warp goes on
		    VulkanPolicy::WarpLatchDone(xvk::IsOpticalComposeActive(d.d3d.Get()), xvk::IsDeltaWarpUntested(d.d3d.Get()),
		                                xvk::OpticalComposeCommitCount(d.d3d.Get()), xvk::DeltaWarpSeenCount(d.d3d.Get()), d.opticalLatchFrames))
		{
			DeleteCrashLatch(kOpticalLatchFile);
			d.opticalLatch.Reset();
			d.opticalLatchCleared = true;
		}
		if (d.d3d && (cleanerUi || d.sharpUiLatchArmed))
		{
			const auto now = xvk::GetSharpHudStats(d.d3d.Get());
			if (cleanerUiPair && !xefg_measure::IsMeasuringOnRoute(xefg_measure::Route::Vulkan))
				f.hudTierState.NotifyCleanerUiCommit(now.cleanerUiFrames > cleanerUiFrames);
			// Enough frames of each that is in them
			if (sharpUi && (!(sharpUi & kWantsSharpMotion) || now.sharpFrames >= VulkanPolicy::kOpticalCrashLatchClearCommits) &&
			    (!(sharpUi & kWantsCleanerUi) || now.cleanerUiFrames >= VulkanPolicy::kOpticalCrashLatchClearCommits))
				ClearSharpUiLatch(d, sharpUi);
		}
		uint32_t dotPartsNow = 0u;
		if (dotPortBegan)
		{
			xvk::EndDotPort(f.list.Get());
			dotPartsNow = std::min<uint32_t>(xvk::DotPortedParts(), 3u);
			if (xefg_dp4a_perf::ShouldLogDp4aDotPortProgress(f.dp4aDotPortLoggedParts, true, dotPartsNow))
			{
				f.dp4aDotPortLoggedParts = dotPartsNow;
				Log::Info("dp4a_performance {},\"api\":\"vulkan\"", xefg_dp4a_perf::FormatDp4aDotPortFields(dotPartsNow));
			}
		}
		if (wantShareFlows)
		{
			xvk::SetCommandListFlowShare(f.list.Get(), nullptr);
			if (flowShare.batch.unshared)
			{
				f.shareFlowsOff = true;
				Log::Warn("share_flows \"state\":\"off\",\"reason\":\"span_mismatch\"");
			}
			else if (result == XEFGD_RESULT_SUCCESS && flowShare.firstSpan > 0u && !f.shareFlowsLogged)
			{
				f.shareFlowsLogged = true;
				Log::Info("share_flows \"state\":\"active\",\"api\":\"vulkan\",\"model\":18,\"span\":{}", flowShare.firstSpan);
			}
		}
		if (f.model == MfgKernels::Dp4aModel && vkEffPath == Plugin::Path::Dp4aPerformance)
		{
			const bool actualShareFlows = wantShareFlows && !flowShare.batch.unshared;
			const bool actualFlowUp = dp4aFeat.wantFlowUp && vkFlowUpReady;
			const bool anyFeatureActive = actualShareFlows || actualFlowUp || dotPortBegan;
			xefg_dp4a_perf::NoteExecuteOutcome(true, anyFeatureActive,
				result != XEFGD_RESULT_SUCCESS, result == XeFGThrew);
			xefg_dp4a_perf::UpdateRuntimeStatus(actualShareFlows, actualFlowUp, paddedSplat,
				dotPortBegan, dotPartsNow);
		}
		else if (f.model == MfgKernels::Dp4aModel && vkLatchedFallback)
			xefg_dp4a_perf::NoteExecuteOutcome(false, false, false, false);
		f.list->Close();
		if (profActive)
		{
			d.vkCmdWriteTimestamp(command, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, f.profPool, profBase + 2u);
			// Frames this recording generated (range.count), not the batch size: without whole batches one
			// recording makes one generated frame
			f.profGenFrames[profWriteSlot] = f.exec.frameCount;
			f.profFrameStart[profWriteSlot] = f.exec.firstFrameIndex == 0u;
			f.profMeasureRealFrameId[profWriteSlot] = measureGpuProf ? f.measureRealFrameId : 0u;
			f.profMeasureTotalGen[profWriteSlot] = f.exec.numInterpolatedFrames;
			if (coopBenchWanted && d.d3d)
			{
				uint32_t s4 = 0u, s5 = 0u, fb = 0u;
				xvk::ConsumeCoopMatrixBatchStride(d.d3d.Get(), s4, s5, fb);
				f.profBatchStride[profWriteSlot] = VulkanPolicy::ClassifyBatchStride(s4, s5, fb);
			}
			else
			{
				f.profBatchStride[profWriteSlot] = VulkanPolicy::BatchStrideKind::None;
			}
		}
		StageBarrier(d, command,
			VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
			VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
			VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_SHADER_READ_BIT);

		f.lastExecResult = static_cast<int32_t>(result);
		if (result != XEFGD_RESULT_SUCCESS)
		{
			const auto dedup = f.execErrDedup.Record(static_cast<int32_t>(result), f.evalInDiagWindow);
			if (dedup.hasPrevSummary)
				Log::Warn("Vulkan: XeFG Execute code {} repeated {}x", dedup.prevCode, dedup.prevSuppressed);
			if (dedup.shouldLog)
				Log::Warn("Vulkan: XeFG Execute returned {}", result);
			f.fault = "execute_" + std::to_string(result);
			return false;
		}
		if (const auto rec = f.execErrDedup.OnSuccess(); rec.hasPrevSummary)
			Log::Info("Vulkan: XeFG Execute recovered (previous code {} repeated {}x)", rec.prevCode, rec.prevSuppressed);

		const InGamePicture inGame(f, range.first);
		if (f.wroteGamePicture && xefg_mfg_outputs::gVulkanFrames.fetch_add(1u, std::memory_order_relaxed) == 0u)
			Log::Info("compose_into_output \"state\":\"on\",\"api\":\"vulkan\"");

		// A crosshair, which XeFG tears while a panel slides
		StampPanels(d, f, command, range);

		if (Plugin::options.cleanTrails.load(std::memory_order_relaxed))
			RecordCleanTrails(d, f, command, range);

		// Inline Tier 2 (HUD-Diff Composite) or Tier 3 (Static HUD Mask) on generated outputs in-place (zero extra submit / PCL).
		if (d.hudPipelinesReady && f.hudResourcesReady &&
			(f.hudDecision.runHudDiffComposite || f.hudDecision.runStaticHudComposite || interfaceMissing))
		{
			const int fmtIdx = (f.format == DXGI_FORMAT_R10G10B10A2_UNORM) ? 1 : 0;
			const Slot& curSlot = f.slots[f.activeBatchSlot];
			const bool debugMagenta = Plugin::options.hudDebugMagenta.load(std::memory_order_relaxed);
			const bool mayHaveGrain = LooksForGrain(d), grain = mayHaveGrain && f.hudGrain.On();
			bool dispatched = false;

			for (uint32_t k = 0; k < range.count; ++k)
			{
				const uint32_t outIdx = range.first + k;
				if (outIdx >= f.outputViews.size() || !f.outputViews[outIdx])
					continue;

				const bool useMatched = f.hudDecision.runToneMapMatch && curSlot.matchedHudlessView != VK_NULL_HANDLE;
				VkImageView compositeHudlessView = useMatched ? curSlot.matchedHudlessView : curSlot.hudlessView;
				const bool canRunDiff = (f.hudDecision.runHudDiffComposite || interfaceMissing) && curSlot.bbView && compositeHudlessView;
				const bool canRunStatic = f.hudDecision.runStaticHudComposite && curSlot.bbView && f.staticCountView;
				if (canRunDiff && canRunStatic && d.hudHybridReady && !grain)
				{
					// Single fused Tier 3 Hybrid pass: 1/2 VRAM bandwidth, 0 intermediate compute barrier per generated frame.
					const bool updateCounter = (outIdx == 0) && !curSlot.rawHudRecheckRecorded;
					if (updateCounter)
					{
						ZeroHudDiff(d, f, command, mayHaveGrain);
						StageBarrier(d, command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
							VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
					}
					const uint32_t flags = (updateCounter ? 1u : 0u) | (debugMagenta ? 2u : 0u);
					RecordHudHybridDispatch(d, command, d.hudHybridPipelines[fmtIdx],
						curSlot.bbView, compositeHudlessView, f.outputViews[outIdx], f.hudCounterGpuBuf,
						f.staticCountView, f.width, f.height, 0.02f, flags);
					dispatched = true;
					if (updateCounter)
					{
						if (mayHaveGrain)
							RecordGrainLook(d, f, command, fmtIdx, curSlot.bbView, compositeHudlessView);
						StageBarrier(d, command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
							VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
						KeepHudDiff(d, f, command, useMatched, mayHaveGrain, false);
					}
				}
				else
				{
					if (canRunDiff)
					{
						const bool updateCounter = (outIdx == 0) && !curSlot.rawHudRecheckRecorded;
						if (updateCounter)
						{
							ZeroHudDiff(d, f, command, mayHaveGrain);
							StageBarrier(d, command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
								VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
						}
						const uint32_t flags = (updateCounter ? 1u : 0u) | (debugMagenta ? 2u : 0u);
						bool blended = false;
						if (Plugin::options.hudAlphaComposite.load(std::memory_order_relaxed))
						{
							// Both real frames with and without the interface, and the generated one is of the scene without it
							const Slot& before = f.slots[f.activeBatchSlot ^ 1u];
							const bool both = f.havePrevious && f.hudDecision.useHudlessAsSceneSource && curSlot.hasHudless &&
								before.hasHudless && before.bbView && before.hudlessView;
							const auto plan = HudTier::EvaluateHudAlphaPlan(true, useMatched, both,
								fmtIdx ? HudTier::HudAlphaFormatKind::Hdr10Pq : HudTier::HudAlphaFormatKind::SdrUnorm, true, d.hudAlphaReady, false);
							HudTier::NoteHudAlpha(GetTickCount64(), plan);
							blended = plan.useAlpha;
							if (blended)
								RecordHudAlphaDispatch(d, command, d.hudAlphaPipelines[fmtIdx], f.hudCounterGpuBuf,
									{ curSlot.bbView, curSlot.hudlessView, f.outputViews[outIdx], before.bbView, before.hudlessView },
									f.width, f.height,
									flags | (Plugin::options.hudDebugAlphaGray.load(std::memory_order_relaxed) ? HudTier::kHudFlagDebugAlphaGray : 0u) |
										(grain ? HudTier::kHudFlagGrain : 0u), grain ? f.hudGrain.Limit() : 0.02f);
						}
						if (grain)
							HudTier::NoteHudGrain(GetTickCount64(), f.hudGrain.Steps());
						// What differs little goes along with the generated frame, which this pass reads. Nothing reads the last two
						if (grain && !blended)
							RecordHudAlphaDispatch(d, command, d.hudAlphaPipelines[fmtIdx], f.hudCounterGpuBuf,
								{ curSlot.bbView, compositeHudlessView, f.outputViews[outIdx], curSlot.bbView, compositeHudlessView },
								f.width, f.height, flags | HudTier::kHudFlagGrain | HudTier::kHudFlagOneFrame, f.hudGrain.Limit());
						else if (!blended)
							RecordHudDispatch(d, command, d.hudPipelines[1][fmtIdx],
								curSlot.bbView, compositeHudlessView, f.outputViews[outIdx], f.hudCounterGpuBuf,
								f.width, f.height, 0.02f, flags);
						dispatched = true;
						if (updateCounter)
						{
							if (mayHaveGrain)
								RecordGrainLook(d, f, command, fmtIdx, curSlot.bbView, compositeHudlessView);
							StageBarrier(d, command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
								VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
							KeepHudDiff(d, f, command, useMatched, mayHaveGrain, grain);
						}
					}
					// In Tier 3 Hybrid fallback, Static HUD Mask runs alongside Tone-Map Match to lock fixed UI sharp.
					if (canRunStatic)
					{
						if (dispatched)
						{
							StageBarrier(d, command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
								VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
						}
						const uint32_t flags = debugMagenta ? 2u : 0u;
						RecordHudDispatch(d, command, d.hudPipelines[3][fmtIdx],
							curSlot.bbView, f.staticCountView, f.outputViews[outIdx], f.hudCounterGpuBuf,
							f.width, f.height, 0.008f, flags);
						dispatched = true;
					}
				}
			}

			if (dispatched)
			{
				StageBarrier(d, command,
					VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
					VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
			}
		}

		// Nothing that XeFG and what follows it make of two scenes is of any use: the new one's real frame
		if (Plugin::options.cameraCutDetection.load(std::memory_order_relaxed))
			RecordSceneCut(d, f, command, range);

		if (profActive)
		{
			d.vkCmdWriteTimestamp(command, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, f.profPool, profBase + 3u);
			f.profWritten[profWriteSlot] = true;
			f.profNotReadyCounted[profWriteSlot] = false;
			++f.profSlot;
		}

		// Debug split-screen comparison on Vulkan (0% overhead when OFF): left = real backbuffer, right = generated/HUD output.
		if (Plugin::options.hudSplitCompare.load(std::memory_order_relaxed) && f.width > 1u && f.height > 0u)
		{
			const Slot& curSlot = f.slots[f.activeBatchSlot];
			const VkImage bbImg = curSlot.backbuffer ? xvk::ImageOf(curSlot.backbuffer.Get()) : VK_NULL_HANDLE;
			if (bbImg)
			{
				const float pos = std::clamp(Plugin::options.hudSplitPos.load(std::memory_order_relaxed), 0.05f, 0.95f);
				const uint32_t splitX = std::clamp(static_cast<uint32_t>(pos * static_cast<float>(f.width)), 1u, f.width - 1u);
				StageBarrier(d, command,
					VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
					VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
					VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
				VkImageCopy region{};
				region.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
				region.dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
				region.extent = { splitX, f.height, 1 };
				for (uint32_t k = 0; k < range.count; ++k)
				{
					const uint32_t outIdx = range.first + k;
					if (outIdx >= f.outputs.size() || !f.outputs[outIdx])
						continue;
					const VkImage outImg = f.wroteGamePicture ? f.gamePicture.image : xvk::ImageOf(f.outputs[outIdx].Get());
					if (outImg)
						d.vkCmdCopyImage(command, bbImg, VK_IMAGE_LAYOUT_GENERAL, outImg, VK_IMAGE_LAYOUT_GENERAL, 1, &region);
				}
				StageBarrier(d, command,
					VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
					VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
					VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_SHADER_READ_BIT);
			}
		}

		f.generatedThrough = range.through;
		return true;
	}

	// Into f.gamePicture, where a shader may write this frame's picture of the game: NGX says so for each. It's in the general layout, as for a copy
	void OfferGamePicture(Feature& f, const NGXParameter& parameters, uint32_t count)
	{
		f.gamePicture = {};
		const NgxResource* const given = ImageParameter(parameters, "DLSSG.OutputInterpolated");
		if (!given)
			return;
		const NgxResource& output = *given;
		xefg_mfg_outputs::GameOutput into;
		into.frameCount = count;
		into.at2x = true;
		into.on = Plugin::options.composeIntoOutputVulkan.load(std::memory_order_relaxed);
		into.has = output.imageView && output.image;
		into.uav = output.readWrite && output.range.baseMipLevel == 0u && output.range.baseArrayLayer == 0u;
		into.sameFormat = IsVkToneMapSupported(f.format) &&
			static_cast<uint32_t>(output.format) == VulkanPolicy::ColorStorageViewFormat(static_cast<uint32_t>(f.format), gDevice.bgra8StorageSupported);
		into.sameSize = output.width == f.width && output.height == f.height;
		const NgxResource* const real = ImageParameter(parameters, "DLSSG.OutputReal");
		into.isTheRealOne = real && real->image == output.image;
		for (const char* const name : { "DLSSG.Backbuffer", "DLSSG.HUDLess", "DLSSG.UI", "Opti.Hudless" })
			if (const NgxResource* const in = ImageParameter(parameters, name); in && in->image == output.image)
				into.isAnInput = true;
		into.partOnly = f.hasOutputInterpolatedSubrect && VulkanPolicy::IsStrictSubrect(f.outputInterpolatedSubrect, output.width, output.height);
		const char* const reason = xefg_mfg_outputs::CheckGameOutput(into);
		xefg_mfg_outputs::gVulkanReason.store(reason, std::memory_order_relaxed);
		if (std::strcmp(reason, "ok") == 0)
		{
			f.gamePicture.view = output.imageView;
			f.gamePicture.image = output.image;
			f.gamePicture.format = output.format;
		}
	}

	// The batch's first evaluation: the inputs into the current slot, XeFG's call for the batch, then the outputs `range`
	// names. Inside the recording
	bool GenerateBatch(Device& d, Feature& f, VkCommandBuffer command, const NGXParameter& parameters, uint32_t count,
		const VulkanPolicy::OutputRange& range)
	{
		Inputs in;
		in.backbuffer = ImageParameter(parameters, "DLSSG.Backbuffer");
		in.depth = ImageParameter(parameters, "DLSSG.Depth");
		in.motion = ImageParameter(parameters, "DLSSG.MVecs");

		const NgxResource* rawGameHudless = ImageParameter(parameters, "DLSSG.HUDLess");
		if (!rawGameHudless && in.backbuffer &&
			in.backbuffer->format != VK_FORMAT_R16G16B16A16_SFLOAT &&
			in.backbuffer->format != VK_FORMAT_A2B10G10R10_UNORM_PACK32 &&
			in.backbuffer->format != VK_FORMAT_A2R10G10B10_UNORM_PACK32)
		{
			if (const NgxResource* optiHudless = ImageParameter(parameters, "Opti.Hudless");
				optiHudless && optiHudless->image && optiHudless->image != in.backbuffer->image)
			{
				rawGameHudless = optiHudless;
				static bool loggedVkOptiHudless = false;
				if (!std::exchange(loggedVkOptiHudless, true))
					Log::Info("Vulkan UnityUpscalerBridge: using Opti.Hudless as HUD-less source (SDR)");
			}
		}
		// None: it's looked for in what the game draws
		if (rawGameHudless || !in.backbuffer)
			find_hudless::vk::NotNeeded(rawGameHudless != nullptr);
		else if (find_hudless::vk::Picture found; find_hudless::vk::Find(d.device, command, in.backbuffer->image, in.backbuffer->format, in.backbuffer->width, in.backbuffer->height, found))
		{
			f.foundHudless = *in.backbuffer;
			f.foundHudless.image = found.image;
			f.foundHudless.imageView = found.view;
			f.foundHudless.range = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };
			f.foundHudless.readWrite = false;
			rawGameHudless = &f.foundHudless;
		}
		if (!f.hudlessSteady.Use(rawGameHudless != nullptr))
			rawGameHudless = nullptr;
		const NgxResource* rawGameUi = ImageParameter(parameters, "DLSSG.UI");
		if (!f.uiSteady.Use(rawGameUi != nullptr))
			rawGameUi = nullptr;
		const auto vkHudMode = static_cast<HudTier::Mode>(
			std::clamp(Plugin::options.hudTierMode.load(std::memory_order_relaxed), 0, HudTier::kHudTierModeMax));
		if (d.d3d)
			ApplyLivePerfOptions(d.d3d.Get());
		const bool hudlessUiEnabled = Plugin::options.hudlessUi.load(std::memory_order_relaxed);
		const bool hideHudless = Plugin::options.debugHideHudless.load(std::memory_order_relaxed);
		if (hudlessUiEnabled)
		{
			in.hudless = hideHudless ? nullptr : rawGameHudless;
			in.ui = rawGameUi;
		}


		if (!in.backbuffer || !in.depth || !in.motion)
		{
			f.fault = "inputs_missing";
			return false;
		}

		if (!in.depth->imageView || !in.motion->imageView ||
			!VulkanPolicy::SampledAspect(in.depth->range.aspectMask) ||
			in.motion->range.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT ||
			in.backbuffer->range.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT)
		{
			f.fault = "input_view_or_aspect";
			return false;
		}

		// XeFG's UI inputs must cover the output extent and use a supported color format (dlssg-0.4.2 C86/C139).
		// If HUD-less is mismatched in size or format, fall back cleanly to UI Auto with a one-shot warning.
		const DXGI_FORMAT bbFormat = ColorFormat(in.backbuffer);
		auto usableUi = [&](const NgxResource* image, bool requireBbFormatMatch) {
			if (!image)
				return false;
			const DXGI_FORMAT fmt = ColorFormat(image);
			return image->width == in.backbuffer->width && image->height == in.backbuffer->height &&
				image->range.aspectMask == VK_IMAGE_ASPECT_COLOR_BIT &&
				fmt != DXGI_FORMAT_UNKNOWN &&
				(!requireBbFormatMatch || fmt == bbFormat);
		};
		static const bool isNoMansSky = []() noexcept {
			wchar_t exePath[MAX_PATH]{};
			const DWORD len = GetModuleFileNameW(nullptr, exePath, MAX_PATH);
			if (!len || len >= MAX_PATH)
				return false;
			const wchar_t* leaf = exePath;
			for (const wchar_t* p = exePath; *p; ++p)
				if (*p == L'\\' || *p == L'/')
					leaf = p + 1;
			return _wcsicmp(leaf, L"NMS.exe") == 0;
		}();
		if (in.hudless && isNoMansSky)
		{
			if (!f.hudlessMismatchLogged)
			{
				f.hudlessMismatchLogged = true;
				Log::Info("Vulkan: disabling HUD-less UI on No Man's Sky (NMS.exe) to prevent doubled outlines "
					"during camera motion (using UI Auto)");
			}
			in.hudless = nullptr;
		}
		bool vkHudlessFormatMismatch = false;
		const NgxResource* toneMatchHudless = nullptr;
		if (in.hudless)
		{
			const bool sameAsBackbuffer = (in.hudless->image == in.backbuffer->image);
			const uint32_t bbSubX = parameters.GetOr<uint32_t>("DLSSG.BackbufferSubrectBaseX", 0u);
			const uint32_t bbSubY = parameters.GetOr<uint32_t>("DLSSG.BackbufferSubrectBaseY", 0u);
			const uint32_t bbSubW = parameters.GetOr<uint32_t>("DLSSG.BackbufferSubrectWidth", in.backbuffer->width);
			const uint32_t bbSubH = parameters.GetOr<uint32_t>("DLSSG.BackbufferSubrectHeight", in.backbuffer->height);
			const uint32_t hlSubX = parameters.GetOr<uint32_t>("DLSSG.HUDLessSubrectBaseX", 0u);
			const uint32_t hlSubY = parameters.GetOr<uint32_t>("DLSSG.HUDLessSubrectBaseY", 0u);
			const uint32_t hlSubW = parameters.GetOr<uint32_t>("DLSSG.HUDLessSubrectWidth", in.hudless->width);
			const uint32_t hlSubH = parameters.GetOr<uint32_t>("DLSSG.HUDLessSubrectHeight", in.hudless->height);
			const bool baseMismatch = (hlSubX != bbSubX || hlSubY != bbSubY);
			const bool aspectBad = (in.hudless->range.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT);
			const bool hdr10Active = (parameters.GetOr<uint32_t>("DLSSG.ColorSpace", 0u) == 1u);
			const auto hlClass = VulkanPolicy::ClassifyVkColorFormat(static_cast<uint32_t>(in.hudless->format), hdr10Active);
			const auto bbClass = VulkanPolicy::ClassifyVkColorFormat(static_cast<uint32_t>(in.backbuffer->format), hdr10Active);
			const auto mismatch = VulkanPolicy::CheckHudlessCompatibility(
				hlClass, static_cast<uint32_t>(in.hudless->format), hlSubW, hlSubH,
				bbClass, static_cast<uint32_t>(in.backbuffer->format), bbSubW, bbSubH);
			const bool sizeOrGeometryBad = sameAsBackbuffer || aspectBad || baseMismatch ||
				mismatch == VulkanPolicy::HudlessMismatchReason::Size ||
				mismatch == VulkanPolicy::HudlessMismatchReason::FormatClassAndSize;
			if (sizeOrGeometryBad)
			{
				if (!f.hudlessMismatchLogged)
				{
					f.hudlessMismatchLogged = true;
					const char* reasonStr = (mismatch != VulkanPolicy::HudlessMismatchReason::None)
						? VulkanPolicy::HudlessMismatchReasonName(mismatch)
						: "geometry";
					Log::Warn("hudless_mismatch \"reason\":\"{}\",\"hudless\":\"{}x{} (VkFormat {})\",\"backbuffer\":\"{}x{} (VkFormat {})\"",
						reasonStr,
						hlSubW, hlSubH, static_cast<int>(in.hudless->format),
						bbSubW, bbSubH, static_cast<int>(in.backbuffer->format));
				}
				in.hudless = nullptr;
			}
			else if (!usableUi(in.hudless, false))
			{
				if (!f.hudlessMismatchLogged)
				{
					f.hudlessMismatchLogged = true;
					Log::Warn("hudless_mismatch \"reason\":\"unusable\",\"hudless\":\"{}x{} (VkFormat {})\",\"backbuffer\":\"{}x{} (VkFormat {})\"",
						in.hudless->width, in.hudless->height, static_cast<int>(in.hudless->format),
						in.backbuffer->width, in.backbuffer->height, static_cast<int>(in.backbuffer->format));
				}
				in.hudless = nullptr;
			}
			else if (mismatch == VulkanPolicy::HudlessMismatchReason::FormatClass)
			{
				// Same geometry/subrect, different color class (e.g. RGBA16F HUDLess + R10G10B10A2 HDR10 Backbuffer):
				// keep raw pointer for Tier 3 Hybrid Tone-Map Matcher if supported, otherwise reject cleanly.
				if (d.hudToneMatchReady && IsVkToneMapSupported(bbFormat) && in.hudless->imageView && in.backbuffer->imageView)
				{
					vkHudlessFormatMismatch = true;
					toneMatchHudless = in.hudless;
					in.hudless = nullptr; // do not copy mismatched format into slot.hudless
				}
				else
				{
					if (!f.hudlessMismatchLogged)
					{
						f.hudlessMismatchLogged = true;
						Log::Warn("hudless_mismatch \"reason\":\"format_class\",\"hudless\":\"{}x{} (VkFormat {})\",\"backbuffer\":\"{}x{} (VkFormat {})\"",
							hlSubW, hlSubH, static_cast<int>(in.hudless->format),
							bbSubW, bbSubH, static_cast<int>(in.backbuffer->format));
					}
					in.hudless = nullptr;
				}
			}
			else
			{
				toneMatchHudless = in.hudless;
			}
		}
		f.givesHudless = rawGameHudless != nullptr;
		f.cleanerUiAlone = f.onlyByHudless.Next(rawGameHudless != nullptr, in.hudless != nullptr, ImageParameter(parameters, "DLSSG.HUDLess") &&
			Plugin::HudlessFromNvngx(parameters.GetOr<void*>("DLSSG.ClipToPrevClip", nullptr), parameters.GetOr<void*>("DLSSG.PrevClipToClip", nullptr)));
		if (!usableUi(in.ui, false)) in.ui = nullptr;

		// 3-Tier Adaptive HUD Protection: poll oldest slot in the 4-slot readback ring (0 GPU stall / 0 PCL overhead)
		if (f.hudResourcesReady && VulkanPolicy::CanPollVkHudReadback(f.hudRealFrameCount) && f.width > 0 && f.height > 0)
		{
			const uint32_t rslot = VulkanPolicy::VkHudReadbackPollSlot(f.hudRealFrameCount);
			const uint64_t sampledTotal = static_cast<uint64_t>((f.width + 3u) / 4u) * static_cast<uint64_t>((f.height + 3u) / 4u);
			if (sampledTotal > 0 && f.hudMappedReadback[rslot])
			{
				if (f.hudReadbackLooked[rslot])
				{
					const uint32_t tiles = f.hudMappedReadback[rslot][2];
					const bool was = f.hudGrain.On();
					f.hudGrain.Look(tiles, f.hudMappedReadback[rslot][3], f.width, f.height);
					if (f.hudGrain.On() != was)
						Log::Info("hud_grain \"state\":\"{}\",\"steps\":{},\"tiles\":{},\"of\":{},\"api\":\"vulkan\"", was ? "gone" : "seen", f.hudGrain.Steps(), tiles,
							HudTier::HudGrainWatch::Tiles(f.width, f.height));
					// The grain was counted as interface
					if (f.hudGrain.Spoils(f.hudReadbackByGrain[rslot]))
						f.hudReadbackHasDiff[rslot] = f.hudReadbackDiffFromToneMatch[rslot] = false;
					f.hudReadbackLooked[rslot] = false;
				}
				if (f.hudReadbackHasDiff[rslot])
				{
					const float frac = std::clamp(static_cast<float>(f.hudMappedReadback[rslot][0]) / static_cast<float>(sampledTotal), 0.0f, 1.0f);
					f.hudTierState.FeedHudDiffFraction(frac, f.hudReadbackDiffFromToneMatch[rslot], false, GetTickCount64());
					f.hudReadbackHasDiff[rslot] = false;
					f.hudReadbackDiffFromToneMatch[rslot] = false;
				}
				if (f.hudReadbackHasStatic[rslot])
				{
					const float frac = std::clamp(static_cast<float>(f.hudMappedReadback[rslot][1]) / static_cast<float>(sampledTotal), 0.0f, 1.0f);
					f.hudTierState.FeedStaticHudFraction(frac);
					f.hudReadbackHasStatic[rslot] = false;
				}
			}
		}

		if (rawGameHudless && !hideHudless)
		{
			if (f.hudTierState.NotifyHudlessSource(
				static_cast<uint64_t>(reinterpret_cast<uintptr_t>(rawGameHudless->image)),
				rawGameHudless->width, rawGameHudless->height, static_cast<uint32_t>(rawGameHudless->format)))
			{
				static uint64_t sLastVkResetLogMs = 0;
				static uint32_t sVkResetCount = 0;
				++sVkResetCount;
				const uint64_t nowMs = GetTickCount64();
				if (sLastVkResetLogMs == 0 || (nowMs - sLastVkResetLogMs) >= 5000ull)
				{
					Log::Info("Vulkan HUD protection: HUDLess source changed ({}x{}, VkFormat {}); reset everHealthy latch (count={})",
						rawGameHudless->width, rawGameHudless->height, static_cast<int>(rawGameHudless->format), sVkResetCount);
					sVkResetCount = 0;
					sLastVkResetLogMs = nowMs;
				}
			}
		}

		HudTier::Inputs vkHudInputs{};
		const auto sharpUiStats = d.d3d ? xvk::GetSharpHudStats(d.d3d.Get()) : xvk::SharpHudStats{};
		vkHudInputs.cleanerUiUsable = sharpUiStats.cleanerUiReady;
		vkHudInputs.cleanerUiReason = sharpUiStats.cleanerUiReason.c_str();
		if (Plugin::options.debugLines.load(std::memory_order_relaxed)) // as on D3D12
		{
			vkHudInputs.cleanerUiUsable = false;
			vkHudInputs.cleanerUiReason = "debug_lines";
		}
		// It compares the picture pixel by pixel with the shown one: both have to be whole. Up to here they are of one size and of one place
		const auto whole = [&](const char* key, uint32_t pixels) { const uint32_t given = parameters.GetOr<uint32_t>(key, 0u); return !given || given == pixels; };
		vkHudInputs.cleanerUiByImage = sharpUiStats.cleanerUiByImage && in.hudless && !parameters.GetOr<uint32_t>("DLSSG.HUDLessSubrectBaseX", 0u) &&
			!parameters.GetOr<uint32_t>("DLSSG.HUDLessSubrectBaseY", 0u) && whole("DLSSG.HUDLessSubrectWidth", in.hudless->width) &&
			whole("DLSSG.HUDLessSubrectHeight", in.hudless->height);
		// Nothing is counted on this route, so there it isn't given up for taking too much for interface
		vkHudInputs.tier4AutoEnabled = vkHudInputs.cleanerUiFirst = Plugin::options.hudTier4Auto.load(std::memory_order_relaxed);
		vkHudInputs.mode = vkHudMode;
		vkHudInputs.hudlessUiEnabled = hudlessUiEnabled;
		vkHudInputs.hasGameHudless = !hideHudless && rawGameHudless != nullptr;
		vkHudInputs.hudlessStructurallyValid = in.hudless != nullptr;
		vkHudInputs.hudlessFormatMismatch = vkHudlessFormatMismatch;
		vkHudInputs.hasSeparateUiPlane = in.ui != nullptr;
		vkHudInputs.gpuComputeAvailable = d.hudPipelinesReady;
		vkHudInputs.toneMapMatchAvailable = d.hudToneMatchReady && IsVkToneMapSupported(bbFormat) &&
			toneMatchHudless != nullptr && toneMatchHudless->imageView != VK_NULL_HANDLE && in.backbuffer->imageView != VK_NULL_HANDLE;
		vkHudInputs.hudAlpha = d.hudPipelinesReady && d.hudAlphaReady && Plugin::options.hudAlphaComposite.load(std::memory_order_relaxed);
		f.hudDecision = f.hudTierState.Evaluate(vkHudInputs);

		if (!f.hasLoggedHudTier || f.hudDecision.activeTier != f.loggedHudTier)
		{
			f.hasLoggedHudTier = true;
			f.loggedHudTier = f.hudDecision.activeTier;
			Log::Info("Vulkan HUD protection tier: {} (reason: {}, diff={:.2f}%, static={:.2f}%)",
				HudTier::ActiveTierShortName(f.hudDecision.activeTier), f.hudDecision.reason,
				f.hudTierState.LastDiffFraction() * 100.0f, f.hudTierState.LastStaticFraction() * 100.0f);
		}
		{
			if (f.hudTierState.ConsumeRecovered())
				Log::Info("hud_tier \"state\":\"recovered\",\"diff\":{:.4f}", f.hudTierState.LastDiffFraction());
			LogVkOverlayExit(f);
			const bool nowOverlay = f.hudTierState.IsInOverlay();
			if (nowOverlay && !f.loggedHudOverlay)
			{
				const bool canSub = f.hudDecision.substituteBackbufferForHudless &&
					in.backbuffer && in.hudless &&
					HudTier::CanSubstituteBackbufferForHudless(
						true, in.backbuffer->width, in.backbuffer->height, static_cast<uint32_t>(ColorFormat(in.backbuffer)),
						true, in.hudless->width, in.hudless->height, static_cast<uint32_t>(ColorFormat(in.hudless)),
						in.backbuffer->image != VK_NULL_HANDLE && in.hudless->image != VK_NULL_HANDLE);
				f.loggedHudOverlayBackbuffer = canSub;
				if (canSub)
					Log::Info("hud_tier \"state\":\"overlay\",\"diff\":{:.4f},\"hudless\":\"backbuffer\"", f.hudTierState.LastDiffFraction());
				else
					Log::Info("hud_tier \"state\":\"overlay\",\"diff\":{:.4f},\"hudless\":\"kept\",\"reason\":\"format_mismatch\"", f.hudTierState.LastDiffFraction());
			}
			f.loggedHudOverlay = nowOverlay;
			if (!nowOverlay)
				f.loggedHudOverlayBackbuffer = false;
		}

		const NgxResource* contextHudless = in.hudless;
		const NgxResource* contextUi = in.ui;
		if (!f.hudDecision.useXeFgNativeUi && !f.hudDecision.useHudlessAsSceneSource && !f.hudDecision.runHudDiffGuard && !f.hudDecision.runToneMapMatch &&
			!f.hudDecision.cleanerUiByImage)
			in.hudless = nullptr;
		// Keep in.ui intact when the game supplies DLSSG.UI so UI_TEXTURE / PREMULTIPLIED contexts
		// always receive a valid uiTexture in DescribeFrame; exec.uiCompositionEnabled gates composition.

		const bool inverted = XeFgEnabler::ApplyTriStateOverride(
			Plugin::options.depthInvertedOverride.load(std::memory_order_relaxed),
			parameters.GetOr<uint32_t>("DLSSG.DepthInverted", 0) != 0);
		const bool jittered = XeFgEnabler::ApplyTriStateOverride(
			Plugin::options.jitteredMvOverride.load(std::memory_order_relaxed),
			parameters.GetOr<uint32_t>("DLSSG.MvecJittered", 0) != 0);

		if (!EnsureFeature(d, f, in, inverted, jittered, contextHudless, contextUi))
			return false;

		// Takes effect from XeFG's next Execute on; only call into libxess_fg.dll when the toggle changes
		const bool debugLines = Plugin::options.debugLines.load(std::memory_order_relaxed);
		static std::atomic<int> sLastDebugLines{ -1 };
		if (sLastDebugLines.exchange(debugLines ? 1 : 0, std::memory_order_relaxed) != (debugLines ? 1 : 0))
			XeFG::SetDebugLines(debugLines);
		if (d.d3d)
			xvk::SetDebugLines(d.d3d.Get(), debugLines);

		const bool ignoreGameReset = Plugin::options.ignoreGameReset.load(std::memory_order_relaxed);
		const bool rawGameReset = (parameters.GetOr<uint32_t>("DLSSG.Reset", 0) != 0);
		const auto storm = f.resetStormDetector.Observe(rawGameReset, ignoreGameReset);
		if (storm.justEnteredStorm)
			Log::Warn("fg_reset \"state\":\"game_reset_storm\",\"consecutive_frames\":{}", storm.consecutiveFrames);
		bool reset = storm.effectiveGameReset;
		bool longPause = false;

		// Long-pause / Alt+Tab / window-minimize history reset (>500 ms between real frames), matching DX12.
		const auto nowReal = std::chrono::steady_clock::now();
		if (f.hasLastRealFrameTime &&
			std::chrono::duration_cast<std::chrono::milliseconds>(nowReal - f.lastRealFrameTime).count() > 500)
		{
			reset = true;
			longPause = true;
		}
		f.lastRealFrameTime = nowReal;
		f.hasLastRealFrameTime = true;
		if (storm.effectiveGameReset || longPause)
		{
			f.hudTierState.NotifyTransition(GetTickCount64());
			LogVkOverlayExit(f);
		}

		// DRS / Subrect Change Detector (dlssg-0.4.2 M3): force history reset if any active subrect changes
		// between consecutive batches even when the game omits DLSSG.Reset.
		const VulkanPolicy::Subrect2D bbSubForOut{
			parameters.GetOr<uint32_t>("DLSSG.BackbufferSubrectBaseX", 0u),
			parameters.GetOr<uint32_t>("DLSSG.BackbufferSubrectBaseY", 0u),
			parameters.GetOr<uint32_t>("DLSSG.BackbufferSubrectWidth", in.backbuffer->width),
			parameters.GetOr<uint32_t>("DLSSG.BackbufferSubrectHeight", in.backbuffer->height),
		};
		uint32_t outSubBaseX = 0u, outSubBaseY = 0u, outSubW = 0u, outSubH = 0u;
		const bool hasOutSubBaseX = (parameters.Get("DLSSG.OutputInterpolatedSubrectBaseX", &outSubBaseX) == NGX_SUCCESS);
		const bool hasOutSubBaseY = (parameters.Get("DLSSG.OutputInterpolatedSubrectBaseY", &outSubBaseY) == NGX_SUCCESS);
		const bool hasOutSubW = (parameters.Get("DLSSG.OutputInterpolatedSubrectWidth", &outSubW) == NGX_SUCCESS);
		const bool hasOutSubH = (parameters.Get("DLSSG.OutputInterpolatedSubrectHeight", &outSubH) == NGX_SUCCESS);
		const auto resolvedOutSub = VulkanPolicy::ResolveOutputInterpolatedSubrect(
			outSubBaseX, outSubBaseY, outSubW, outSubH, hasOutSubBaseX, hasOutSubBaseY, hasOutSubW, hasOutSubH,
			bbSubForOut, in.backbuffer->width, in.backbuffer->height);
		f.outputInterpolatedSubrect = resolvedOutSub;
		f.hasOutputInterpolatedSubrect = true;
		const std::array<uint32_t, 16> curSubrects = {
			bbSubForOut.baseX,
			bbSubForOut.baseY,
			bbSubForOut.width,
			bbSubForOut.height,
			parameters.GetOr<uint32_t>("DLSSG.DepthSubrectBaseX", 0u),
			parameters.GetOr<uint32_t>("DLSSG.DepthSubrectBaseY", 0u),
			parameters.GetOr<uint32_t>("DLSSG.DepthSubrectWidth", in.depth->width),
			parameters.GetOr<uint32_t>("DLSSG.DepthSubrectHeight", in.depth->height),
			parameters.GetOr<uint32_t>("DLSSG.MVecsSubrectBaseX", 0u),
			parameters.GetOr<uint32_t>("DLSSG.MVecsSubrectBaseY", 0u),
			parameters.GetOr<uint32_t>("DLSSG.MVecsSubrectWidth", in.motion->width),
			parameters.GetOr<uint32_t>("DLSSG.MVecsSubrectHeight", in.motion->height),
			resolvedOutSub.baseX,
			resolvedOutSub.baseY,
			resolvedOutSub.width,
			resolvedOutSub.height,
		};
		if (f.hasPrevSubrects && curSubrects != f.prevSubrects)
			reset = true;
		f.prevSubrects = curSubrects;
		f.hasPrevSubrects = true;

		// Camera Cut & Teleport Detector + GhostBuster anti-ghosting (internal safety resets still apply when
		// ignoreGameReset is on; adaptive camera-step scale prevents meter-threshold false positives in UE cm-scale games)
		constexpr uint32_t kSyntheticResetQuietFrames = 4u;
		if (reset)
			f.syntheticResetQuietFrames = kSyntheticResetQuietFrames;
		else if (f.syntheticResetQuietFrames > 0u)
			--f.syntheticResetQuietFrames;

		const bool camCutOn = Plugin::options.cameraCutDetection.load(std::memory_order_relaxed);
		const bool ghostBusterOn = Plugin::options.ghostBuster.load(std::memory_order_relaxed);
		if (camCutOn || ghostBusterOn)
		{
			auto finiteOr = [](float v, float fallback) noexcept { return std::isfinite(v) ? v : fallback; };
			const float rawPx = parameters.GetOr<float>("DLSSG.CameraPosX", 0.0f);
			const float rawPy = parameters.GetOr<float>("DLSSG.CameraPosY", 0.0f);
			const float rawPz = parameters.GetOr<float>("DLSSG.CameraPosZ", 0.0f);
			const float rawFx = parameters.GetOr<float>("DLSSG.CameraFwdX", 0.0f);
			const float rawFy = parameters.GetOr<float>("DLSSG.CameraFwdY", 0.0f);
			const float rawFz = parameters.GetOr<float>("DLSSG.CameraFwdZ", 0.0f);
			const bool cameraFinite = XeFgEnabler::IsFiniteCameraPose(rawPx, rawPy, rawPz, rawFx, rawFy, rawFz);
			const float px = cameraFinite ? rawPx : 0.0f;
			const float py = cameraFinite ? rawPy : 0.0f;
			const float pz = cameraFinite ? rawPz : 0.0f;
			const float fx = cameraFinite ? rawFx : 0.0f;
			const float fy = cameraFinite ? rawFy : 0.0f;
			const float fz = cameraFinite ? rawFz : 0.0f;
			const float fwdLenSq = cameraFinite ? (fx * fx + fy * fy + fz * fz) : 0.0f;
			const bool hasCamera = cameraFinite && fwdLenSq > 1e-6f;
			if (!cameraFinite)
				XeFgEnabler::HandleNonFiniteCameraPose(camCutOn, reset, f.hasPrevCamera, f.syntheticResetQuietFrames, kSyntheticResetQuietFrames);
			float curFov = finiteOr(parameters.GetOr<float>("DLSSG.CameraFOV", 0.0f), 0.0f);
			if (curFov > 10.0f)
				curFov *= 3.14159265358979323846f / 180.0f;

			float distSq = 0.0f;
			float fwdDot = 1.0f;
			bool sustainedTurn = false;
			if (hasCamera && f.hasPrevCamera)
			{
				const float dx = px - f.prevCameraPos[0];
				const float dy = py - f.prevCameraPos[1];
				const float dz = pz - f.prevCameraPos[2];
				distSq = dx * dx + dy * dy + dz * dz;

				const float prevLenSq = f.prevCameraFwd[0] * f.prevCameraFwd[0] +
					f.prevCameraFwd[1] * f.prevCameraFwd[1] +
					f.prevCameraFwd[2] * f.prevCameraFwd[2];
				fwdDot = (prevLenSq > 1e-6f)
					? ((fx * f.prevCameraFwd[0] + fy * f.prevCameraFwd[1] + fz * f.prevCameraFwd[2]) /
					   std::sqrt(fwdLenSq * prevLenSq))
					: 1.0f;

				if (ghostBusterOn && !reset)
				{
					const float invCur = 1.0f / std::sqrt(fwdLenSq);
					const float curFwdArr[3] = { fx * invCur, fy * invCur, fz * invCur };
					const float invPrev = (prevLenSq > 1e-6f) ? (1.0f / std::sqrt(prevLenSq)) : 0.0f;
					const float prevFwdArr[3] = {
						f.prevCameraFwd[0] * invPrev,
						f.prevCameraFwd[1] * invPrev,
						f.prevCameraFwd[2] * invPrev
					};
					sustainedTurn = f.cameraTurnGuard.ObserveAndCheckSustainedTurn(curFwdArr, prevFwdArr, fwdDot);
				}
				f.cameraMoved = f.cameraMoved || distSq > 0.0f || fwdDot < 0.999999f;
				const float cutThresholdSq = f.cameraMotionScale.CutThresholdSq();
				const float hardTeleportSq = f.cameraMotionScale.HardTeleportThresholdSq();
				const bool quietActive = f.syntheticResetQuietFrames > 0u;
				if (camCutOn && !reset && (distSq > hardTeleportSq || (!quietActive && (distSq > cutThresholdSq || (!ghostBusterOn && fwdDot < -0.5f)))))
				{
					reset = true;
					f.syntheticResetQuietFrames = kSyntheticResetQuietFrames;
				}
			}

			if (ghostBusterOn && !reset && f.syntheticResetQuietFrames == 0u)
			{
				const bool camMvIncluded = parameters.GetOr<uint32_t>("DLSSG.CameraMotionIncluded", 1) != 0;
				if (XeFgEnabler::ShouldGhostBusterReset(true, hasCamera, f.hasPrevCamera, fwdDot,
					curFov, f.prevCameraFov, f.hasPrevFov, camMvIncluded, distSq,
					f.cameraMotionScale.GhostBusterMoveThresholdSq(), sustainedTurn))
				{
					reset = true;
					f.syntheticResetQuietFrames = kSyntheticResetQuietFrames;
				}
			}

			if (reset || !hasCamera || !ghostBusterOn)
				f.cameraTurnGuard.Reset();
			if (hasCamera && f.hasPrevCamera)
				f.cameraMotionScale.ObserveCandidate(std::sqrt(distSq), reset);

			if (hasCamera)
			{
				f.prevCameraPos[0] = px;
				f.prevCameraPos[1] = py;
				f.prevCameraPos[2] = pz;
				f.prevCameraFwd[0] = fx;
				f.prevCameraFwd[1] = fy;
				f.prevCameraFwd[2] = fz;
				f.hasPrevCamera = true;
			}
			if (curFov > 0.01f)
			{
				f.prevCameraFov = curFov;
				f.hasPrevFov = true;
			}
		}

		// UI / HUD-less transition cooldown (DLSS Enabler XeFG): track raw game HUD-less/UI presence
		// so internal HudTierPolicy Tier 1 <-> Tier 3 switches never trigger a 10-batch FG dropout.
		const bool curUiState = (rawGameHudless != nullptr) || (rawGameUi != nullptr);
		if (f.hasPrevUiState && curUiState != f.prevUiState &&
			Plugin::options.uiTransitionCooldown.load(std::memory_order_relaxed))
		{
			f.uiTransitionCooldown = 10u;
			Log::Info("Vulkan: HUD-less/UI state changed ({} -> {}), skipping interpolation for 10 batches",
				f.prevUiState, curUiState);
		}
		f.prevUiState = curUiState;
		f.hasPrevUiState = true;
		if (f.uiTransitionCooldown > 0u)
		{
			--f.uiTransitionCooldown;
			f.havePrevious = false;
			f.fault = "ui_transition";
			return false;
		}

		Slot& slot = f.slots[f.current];

		// The frame's inputs: wait for the game's prior writes before transfer/compute reads
		StageBarrier(d, command,
			VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
			VK_ACCESS_MEMORY_WRITE_BIT,
			VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
			VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_SHADER_READ_BIT);
		CopyImage(d, command, in.backbuffer->image, GameLayout, xvk::ImageOf(slot.backbuffer.Get()),
			VK_IMAGE_LAYOUT_GENERAL, f.width, f.height, in.backbuffer);

		slot.hasHudless = in.hudless && slot.hudless;

		if (slot.hasHudless)
			CopyImage(d, command, in.hudless->image, GameLayout, xvk::ImageOf(slot.hudless.Get()),
				VK_IMAGE_LAYOUT_GENERAL, f.width, f.height, in.hudless);

		slot.hasUi = in.ui && slot.ui;

		if (slot.hasUi)
			CopyImage(d, command, in.ui->image, GameLayout, xvk::ImageOf(slot.ui.Get()), VK_IMAGE_LAYOUT_GENERAL,
				f.width, f.height, in.ui);

		const auto& depth = *in.depth;
		const auto& motion = *in.motion;

		const NgxResource* const field = d.lensReady && LensInputs::Allowed() ? ImageParameter(parameters, "DLSSG.BidirectionalDistortionField") : nullptr;
		const bool lens = field && field->imageView;
		if (!lens)
			RecordSampledCopy(d, command, d.pipelines[0], depth.imageView, slot.depthView, f.depthWidth, f.depthHeight,
				depth.width, depth.height);
		const auto edgeMode = static_cast<uint32_t>(MvEdgeFixPolicy::Chosen(Plugin::options.mvEdgeFixMode.load(std::memory_order_relaxed),
			Plugin::options.cleanTrails.load(std::memory_order_relaxed)));
		const VkImageView edges = EdgeMotion(d, f, edgeMode);
		if (lens)
			RecordLensInputs(d, f, command, parameters, *field, depth, motion, slot.depthView, edges ? edges : slot.motionView);
		else
			RecordSampledCopy(d, command, d.pipelines[VulkanPolicy::MotionCopyShader(static_cast<uint32_t>(f.motionFormat))],
				motion.imageView, edges ? edges : slot.motionView, f.depthWidth, f.depthHeight, motion.width, motion.height);
		if (edges)
			RecordMvEdgeFix(d, f, command, slot, edgeMode);
		StageBarrier(d, command,
			VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
			VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT,
			VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
			VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

		// Record inline Tier 3 Hybrid Tone-Map Match, Tier 1 Pixel-Diff Guard, and/or Tier 3 Static-HUD update (0 extra submits / 0 PCL)
		f.activeBatchSlot = f.current;
		slot.rawHudRecheckRecorded = slot.grained = false;
		if (d.hudPipelinesReady && f.hudResourcesReady)
		{
			++f.hudRealFrameCount;
			f.hudReadbackSlot = VulkanPolicy::VkHudReadbackWriteSlot(f.hudRealFrameCount);
			const int fmtIdx = (f.format == DXGI_FORMAT_R10G10B10A2_UNORM) ? 1 : 0;
			const bool lookedForCleanerUi = RecordGrained(d, f, command, slot);

			if (f.hudDecision.runToneMapMatch && toneMatchHudless && toneMatchHudless->imageView && in.backbuffer->imageView)
			{
				RecordVkToneMapMatch(d, f, command, slot, toneMatchHudless->imageView, in.backbuffer->imageView);
			}

			const bool hudTransitionFrame = !f.havePrevious || reset;
			const bool runRawRecheck = f.hudDecision.runRawRecheck && slot.hasHudless && slot.bbView && slot.hudlessView &&
				!hudTransitionFrame && f.hudTierState.ShouldRunRawRecheck(GetTickCount64());
			const bool wantDiffGuard = !runRawRecheck && f.hudDecision.runHudDiffGuard && !f.hudDecision.runHudDiffComposite &&
				slot.hasHudless && slot.bbView && slot.hudlessView && !hudTransitionFrame;
			const bool doDiffGuard = runRawRecheck || (wantDiffGuard && f.hudTierState.ShouldRunDiffGuard(++f.hudDiffGuardFrameCounter));
			slot.rawHudRecheckRecorded = runRawRecheck;
			const bool doStaticUpdate = f.hudDecision.runStaticHudUpdate && slot.bbView && f.staticCountView;
			if (doDiffGuard || doStaticUpdate)
			{
				const VkDeviceSize fillOffset = doDiffGuard ? 0 : 4;
				const VkDeviceSize fillSize = (doDiffGuard && doStaticUpdate) ? 8 : 4;
				// It stands in for Tier 2's pass, which would leave a film grain alone
				const bool mayHaveGrain = doDiffGuard && !runRawRecheck && f.hudDecision.activeTier == HudTier::ActiveTier::Tier2DiffComposite && LooksForGrain(d);
				const bool grain = mayHaveGrain && f.hudGrain.On();
				d.vkCmdFillBuffer(command, f.hudCounterGpuBuf, fillOffset, fillSize, 0u);
				if (mayHaveGrain)
					d.vkCmdFillBuffer(command, f.hudCounterGpuBuf, 8, 8, 0u);
				StageBarrier(d, command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
					VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

				if (doDiffGuard)
				{
					// Diff guard always measures the raw game/HUDFix HUDless resource (slot.hudlessView),
					// never the backbuffer-substituted input handed to XeFG during an overlay.
					RecordHudDispatch(d, command, d.hudPipelines[0][fmtIdx],
						slot.bbView, slot.hudlessView, slot.bbView, f.hudCounterGpuBuf,
						f.width, f.height, grain ? f.hudGrain.Limit() / 0.65f : 0.02f, 1u, 4u); // it takes 0.65 of that for how much lighter or darker a pixel may be
					if (mayHaveGrain)
						RecordGrainLook(d, f, command, fmtIdx, slot.bbView, slot.hudlessView);
					f.hudReadbackHasDiff[f.hudReadbackSlot] = true;
					f.hudReadbackDiffFromToneMatch[f.hudReadbackSlot] = false;
					f.hudReadbackLooked[f.hudReadbackSlot] = mayHaveGrain || lookedForCleanerUi;
					f.hudReadbackByGrain[f.hudReadbackSlot] = grain || slot.grained; // and the guard has measured that picture then
				}
				if (doStaticUpdate)
				{
					const Slot& prevSlot = f.slots[f.current ^ 1];
					const bool staticReset = !f.havePrevious || reset || !prevSlot.bbView;
					RecordHudDispatch(d, command, d.hudPipelines[2][fmtIdx],
						slot.bbView, staticReset ? slot.bbView : prevSlot.bbView, f.staticCountView, f.hudCounterGpuBuf,
						f.width, f.height, 0.008f, staticReset ? 1u : 0u);
					f.hudReadbackHasStatic[f.hudReadbackSlot] = true;
				}

				const VkPipelineStageFlags dstStages = doStaticUpdate
					? static_cast<VkPipelineStageFlags>(VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT)
					: static_cast<VkPipelineStageFlags>(VK_PIPELINE_STAGE_TRANSFER_BIT);
				const VkAccessFlags dstAccess = doStaticUpdate
					? static_cast<VkAccessFlags>(VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_SHADER_READ_BIT)
					: static_cast<VkAccessFlags>(VK_ACCESS_TRANSFER_READ_BIT);
				StageBarrier(d, command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
					dstStages, dstAccess);
				const VkBufferCopy copy[2] = { { fillOffset, fillOffset, fillSize }, { 8, 8, 8 } };
				d.vkCmdCopyBuffer(command, f.hudCounterGpuBuf, f.hudCounterReadbackBuf[f.hudReadbackSlot], mayHaveGrain ? 2u : 1u, copy);
			}
		}

		// The frame's constants. DLSSG.MvecScale is already a pixel scale of the motion vectors' extent (not
		// Streamline's normalized one), carried to the depth size they are resampled to. XeFG's left handed projection is
		// built from DLSS-G's near, far and field of view; DLSSG.CameraViewToClip is OptiScaler's right handed one, with
		// which XeFG reconstructs depth the wrong way round
		auto sanitizeFinite = [](float v, float fallback) noexcept { return std::isfinite(v) ? v : fallback; };
		const float rawMvecX = sanitizeFinite(parameters.GetOr<float>("DLSSG.MvecScaleX", 1.0f), 1.0f);
		const float rawMvecY = sanitizeFinite(parameters.GetOr<float>("DLSSG.MvecScaleY", 1.0f), 1.0f);
		const float mvecX = (rawMvecX != 0.0f) ? rawMvecX : 1.0f;
		const float mvecY = (rawMvecY != 0.0f) ? rawMvecY : 1.0f;
		const auto [scaleX, scaleY] =
			VulkanPolicy::MotionScale(mvecX, mvecY, motion.width, motion.height, f.depthWidth, f.depthHeight);

		slot.motionScaleX = sanitizeFinite(scaleX, 1.0f);
		slot.motionScaleY = sanitizeFinite(scaleY, 1.0f);
		slot.jitterX = sanitizeFinite(parameters.GetOr<float>("DLSSG.JitterOffsetX", 0.0f), 0.0f);
		slot.jitterY = sanitizeFinite(parameters.GetOr<float>("DLSSG.JitterOffsetY", 0.0f), 0.0f);
		slot.reset = reset;
		f.cleanerUiRealPair = OpticalD3d12Policy::NextHudPair(f.cleanerUiRealPair, reset);
		f.hudTierState.NotifyCleanerUiRealPair(reset, GetTickCount64()); // for the next pair

		BuildViewMatrix(parameters, slot.view);
		float givenView[16];
		std::memcpy(givenView, slot.view, sizeof(givenView));
		if (f.cameraWatch.Wrong())
			LastView::NoTurn(slot.view);
		f.lastView.Fill(slot.view);
		ReadClampedSubrect(parameters, "DLSSG.BackbufferSubrectBaseX", "DLSSG.BackbufferSubrectBaseY",
			"DLSSG.BackbufferSubrectWidth", "DLSSG.BackbufferSubrectHeight", f.width, f.height, slot.bbBase, slot.bbSize);
		slot.outputBase = { f.outputInterpolatedSubrect.baseX, f.outputInterpolatedSubrect.baseY };
		slot.outputSize = { f.outputInterpolatedSubrect.width, f.outputInterpolatedSubrect.height };
		ReadClampedSubrect(parameters, "DLSSG.DepthSubrectBaseX", "DLSSG.DepthSubrectBaseY",
			"DLSSG.DepthSubrectWidth", "DLSSG.DepthSubrectHeight", f.depthWidth, f.depthHeight, slot.depthBase, slot.depthSize);
		// Motion vectors are resampled into f.depthWidth x f.depthHeight; scale motion subrect proportionally if present.
		ReadClampedSubrect(parameters, "DLSSG.MVecsSubrectBaseX", "DLSSG.MVecsSubrectBaseY",
			"DLSSG.MVecsSubrectWidth", "DLSSG.MVecsSubrectHeight", motion.width, motion.height, slot.motionBase, slot.motionSize);
		const xefgd_2d_t rendered = slot.motionSize; // what the game renders the scene at
		if (motion.width != f.depthWidth || motion.height != f.depthHeight)
		{
			slot.motionBase = { static_cast<uint32_t>((uint64_t(slot.motionBase.x) * f.depthWidth) / std::max(motion.width, 1u)),
				static_cast<uint32_t>((uint64_t(slot.motionBase.y) * f.depthHeight) / std::max(motion.height, 1u)) };
			slot.motionSize = { static_cast<uint32_t>((uint64_t(slot.motionSize.x) * f.depthWidth) / std::max(motion.width, 1u)),
				static_cast<uint32_t>((uint64_t(slot.motionSize.y) * f.depthHeight) / std::max(motion.height, 1u)) };
			if (slot.motionBase.x >= f.depthWidth) slot.motionBase.x = 0;
			if (slot.motionBase.y >= f.depthHeight) slot.motionBase.y = 0;
			if (slot.motionSize.x == 0 || slot.motionBase.x + slot.motionSize.x > f.depthWidth) slot.motionSize.x = f.depthWidth - slot.motionBase.x;
			if (slot.motionSize.y == 0 || slot.motionBase.y + slot.motionSize.y > f.depthHeight) slot.motionSize.y = f.depthHeight - slot.motionBase.y;
		}
		if (lens) // as RecordLensInputs left them
		{
			slot.motionBase = slot.depthBase;
			slot.motionSize = slot.depthSize;
			slot.motionScaleX = slot.motionScaleY = 1.0f;
		}
		if (slot.hasHudless)
		{
			ReadClampedSubrect(parameters, "DLSSG.HUDLessSubrectBaseX", "DLSSG.HUDLessSubrectBaseY",
				"DLSSG.HUDLessSubrectWidth", "DLSSG.HUDLessSubrectHeight", f.width, f.height, slot.hudlessBase, slot.hudlessSize);
		}

		const float defaultAspect = static_cast<float>(f.width) / static_cast<float>(f.height);
		const float rawAspect = sanitizeFinite(parameters.GetOr<float>("DLSSG.CameraAspectRatio", defaultAspect), defaultAspect);
		const float aspect = (rawAspect > 0.0f) ? rawAspect : defaultAspect;
		float cameraNear = sanitizeFinite(parameters.GetOr<float>("DLSSG.CameraNear", 0.0f), 0.0f);
		float cameraFar = sanitizeFinite(parameters.GetOr<float>("DLSSG.CameraFar", 0.0f), 0.0f);
		float fov = sanitizeFinite(parameters.GetOr<float>("DLSSG.CameraFOV", 0.0f), 0.0f);
		if (cameraNear <= 0.0f || cameraFar <= 0.0f || fov <= 0.0001f)
			CameraFromViewToClip(parameters, cameraNear, cameraFar, fov);

		VulkanPolicy::Projection(aspect, cameraNear, cameraFar, fov, inverted, slot.projection);
		f.cameraNear = cameraNear;
		f.cameraFar = cameraFar;
		xemfg_ssgi::route::TellFov(fov);
		f.vectorsWhole = parameters.GetOr<uint32_t>("DLSSG.CameraMotionIncluded", 1) != 0;

		if (!f.cameraLogged)
		{
			f.cameraLogged = true;
			Log::Info("Vulkan camera: aspect {}, near {}, far {}, field of view {}, motion vectors {}x{} scale {} x {} "
				"(DLSS-G gave {} x {}), DLSSG.OutputReal {}",
				aspect, cameraNear, cameraFar, fov, motion.width, motion.height, scaleX, scaleY, mvecX, mvecY,
				ImageParameter(parameters, "DLSSG.OutputReal") != nullptr);
		}

		// A reset, or the first frame, has no previous frame: the current one stands in for it
		const bool goesOn = f.havePrevious && !reset;
		WatchCamera(d, f, command, slot, givenView, goesOn);
		const Slot& previous = goesOn ? f.slots[f.current ^ 1] : slot;

		// Cleaner UI by the game's pictures without interface needs both, whole and of the output's size: it compares them pixel by pixel
		const auto pictureOf = [&](const Slot& s) -> ID3D12Resource* {
			const auto whole = [&](const xefgd_2d_t& base, const xefgd_2d_t& size) { return !base.x && !base.y && size.x == f.width && size.y == f.height; };
			return f.hudDecision.cleanerUiByImage && s.hasHudless && whole(s.hudlessBase, s.hudlessSize) && whole(s.bbBase, s.bbSize) ? s.hudless.Get() : nullptr;
		};
		f.cleanerUiImages[0] = pictureOf(previous);
		f.cleanerUiImages[1] = pictureOf(slot);
		f.cleanerUiWaits = f.cleanerUiWait.Wait(f.cleanerUiImages[0] != nullptr, f.cleanerUiImages[1] != nullptr);
		// Where the game gives none, the shown one's alpha may tell where the interface is
		slot.byAlpha = false;
		if (Plugin::options.hudByAlpha.load(std::memory_order_relaxed))
			RecordAlpha(d, f, command, slot, goesOn ? &previous : nullptr, rendered);
		f.cleanerUiByAlpha = goesOn && !f.cleanerUiImages[0] && !f.cleanerUiImages[1] && slot.byAlpha && previous.byAlpha;
		if (f.cleanerUiByAlpha)
		{
			f.cleanerUiImages[0] = previous.bare.Get();
			f.cleanerUiImages[1] = slot.bare.Get();
		}
		// Once they are known to be of use, XeFG's networks work on them. An interface that stands still in a picture that moves puts the motion that
		// they find beside it off, most of all beside something thin, as a crosshair
		const auto seen = d.d3d ? xvk::GetSharpHudStats(d.d3d.Get()) : xvk::SharpHudStats{};
		f.cleanerUiGrained = slot.grained && previous.grained;
		const bool feeds = f.cleanerUiImages[0] && f.cleanerUiImages[1] && !f.cleanerUiByAlpha && !f.cleanerUiWaits && f.hudDecision.runCleanerUi && seen.cleanerUiActive &&
			seen.cleanerUiBy == HudTier::CleanerUiBy::Hudless && d.hudPipelinesReady && f.hudResourcesReady && slot.bbView && slot.hudlessView;
		f.cleanerUiShown[0] = feeds ? previous.backbuffer.Get() : nullptr;
		f.cleanerUiShown[1] = feeds ? slot.backbuffer.Get() : nullptr;
		slot.panels = false;
		if (Plugin::options.hudPanels.load(std::memory_order_relaxed) && f.havePrevious && !reset)
			RecordPanels(d, f, command, slot, previous, !feeds);

		// The batch's call, kept for its later evaluations (the slots it names stay until the next batch)
		f.exec = {};
		DescribeFrame(f, previous, f.exec.prev);
		DescribeFrame(f, slot, f.exec.next);
		f.exec.prev.resetHistory = 0;
		f.exec.next.resetHistory = (reset || !f.havePrevious) ? 1 : 0;

		f.execOutputs = {};
		f.execBases = {};

		for (uint32_t i = 0; i < count; ++i)
		{
			f.execOutputs[i] = f.outputs[i].Get();
			f.execBases[i] = slot.outputBase;
		}

		f.exec.ppOutputs = f.execOutputs.data();
		f.exec.pOutputBases = f.execBases.data();
		f.exec.numInterpolatedFrames = static_cast<uint8_t>(count);
		f.exec.networkScales = FineFlow::Scales(Plugin::options.fineFlow.load(std::memory_order_relaxed), f.model);
		f.exec.uiCompositionEnabled = (f.hudDecision.useXeFgNativeUi && (slot.hasHudless || slot.hasUi)) ? 1u : 0u;

		OfferGamePicture(f, parameters, count);
		if (!RecordOutputs(d, f, command, range))
		{
			f.havePrevious = false;
			return false;
		}
		f.current ^= 1;
		f.havePrevious = true;
		return true;
	}

	// ------------------------------------------------------------------------------------- the provider table

	NGXResult Init(void* instance, void* physical, void* device, void*, void*)
	{
		try
		{
			std::scoped_lock lock(gDevice.mutex);
			Device& d = gDevice;
			const auto vkDevice = reinterpret_cast<VkDevice>(device);

			if (!vkDevice)
				return NGX_FAIL_INVALID_PARAMETER;

			// One device: the game has one
			if (d.initialized && d.device != vkDevice)
			{
				Log::Warn("Vulkan: NGX was given a second device {}, the first one stays", device);
				return NGX_FAIL_PLATFORM_ERROR;
			}

			d.initialized = true;
			d.device = vkDevice;
			d.instance = reinterpret_cast<VkInstance>(instance);
			d.physical = reinterpret_cast<VkPhysicalDevice>(physical);

			if (d.reason == "not_initialized")
				d.reason = "pending";

			// Whether the hooks prepared this device is known now: NVSDK_NGX_VULKAN_Init and the menu say so before a
			// feature is asked for
			if (!d.ready && d.reason == "pending")
			{
				VulkanHost::DeviceRecord record;

				if (!VulkanHost::Find(vkDevice, record))
					d.reason = NotPreparedReason(d.physical);
			}

			Publish(d);

			if (d.reason != "pending")
				Log::Warn("Vulkan: device {} given to NGX, XeMFG can't run on it: {}", device,
					VulkanPolicy::Describe(d.reason));
			else
				Log::Info("Vulkan: device {} given to NGX", device);

			return NGX_SUCCESS;
		}
		catch (...)
		{
			return NGX_FAIL;
		}
	}

	bool IsDeviceAbandonedLocked(Device& d, const char* site) noexcept
	{
		if (d.abandoned.load(std::memory_order_acquire))
		{
			if (d.d3d)
				xvk::AbandonDevice(d.d3d.Get());
			return true;
		}
		if (d.d3d && FAILED(d.d3d->GetDeviceRemovedReason()))
		{
			if (!d.abandoned.exchange(true, std::memory_order_acq_rel))
			{
				Log::Warn("Vulkan: device lost/removed detected at {}; abandoning further ICD calls", site);
				Log::DriverEventsNow();
			}
			xvk::AbandonDevice(d.d3d.Get());
			return true;
		}
		return false;
	}

	NGXResult CreateFeature(void* device, void*, NGXParameter*, void** feature)
	{
		if (!feature)
			return NGX_FAIL_INVALID_PARAMETER;

		*feature = nullptr;

		try
		{
			std::scoped_lock lock(gDevice.mutex);

			if (IsDeviceAbandonedLocked(gDevice, "CreateFeature"))
				return NGX_FAIL_PLATFORM_ERROR;

			if (device && gDevice.device && reinterpret_cast<VkDevice>(device) != gDevice.device)
				return NGX_FAIL_PLATFORM_ERROR;

			if (!EnsureDevice(gDevice))
			{
				static std::string logged;

				if (logged != gDevice.reason)
				{
					logged = gDevice.reason;
					Log::Warn("Vulkan: no feature, {}", VulkanPolicy::Describe(gDevice.reason));
				}

				return NGX_FAIL_FEATURE_NOT_SUPPORTED;
			}

			// XeFG's context comes with the first evaluation, once the inputs are known
			*feature = new Feature();
			return NGX_SUCCESS;
		}
		catch (...)
		{
			return NGX_FAIL;
		}
	}

	// What the recorder of a game's frames wants done on this device (recording/Recording.h)
	class RecordingCard final : public recording::VulkanCard
	{
	public:
		RecordingCard(Device& device, VkCommandBuffer commands) : d(device), command(commands) {}

		recording::VulkanTexture Given(const NGXParameter& params, const char* name) override
		{
			const NgxResource* const is = ImageParameter(params, name);
			if (!is || !is->imageView)
				return {};
			return { is, static_cast<uint32_t>(is->format), is->width, is->height };
		}

		std::shared_ptr<recording::VulkanMemory> Make(uint64_t bytes, uint32_t frames) override
		{
			const auto made = std::make_shared<Memory>();
			const auto buffer = [&](uint64_t size, D3D12_HEAP_TYPE where, ComPtr<ID3D12Resource>& out) {
				const D3D12_HEAP_PROPERTIES heap{ where };
				D3D12_RESOURCE_DESC desc{};
				desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
				desc.Width = size;
				desc.Height = desc.DepthOrArraySize = desc.MipLevels = 1;
				desc.SampleDesc.Count = 1;
				desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
				desc.Flags = where == D3D12_HEAP_TYPE_DEFAULT ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE;
				return SUCCEEDED(d.d3d->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc,
					where == D3D12_HEAP_TYPE_DEFAULT ? D3D12_RESOURCE_STATE_UNORDERED_ACCESS : D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&out)));
			};
			void *all = nullptr, *counts = nullptr;
			if (!d.packPipelines[0] || !buffer(bytes, D3D12_HEAP_TYPE_DEFAULT, made->card) || !buffer(bytes * frames, D3D12_HEAP_TYPE_READBACK, made->all) ||
				!buffer(256u, D3D12_HEAP_TYPE_READBACK, made->counts) || FAILED(made->all->Map(0, nullptr, &all)) || FAILED(made->counts->Map(0, nullptr, &counts)) || !all || !counts)
				return nullptr;
			std::memset(counts, 0, 256u);
			made->words = static_cast<uint32_t*>(all);
			made->told = static_cast<const uint32_t*>(counts);
			made->cardBuf = xvk::BufferOf(made->card.Get());
			made->allBuf = xvk::BufferOf(made->all.Get());
			made->countsBuf = xvk::BufferOf(made->counts.Get());
			return made->cardBuf && made->allBuf && made->countsBuf ? made : nullptr;
		}

		void Begin(recording::VulkanMemory& memory) override
		{
			// The frame before was copied from it
			StageBarrier(d, command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
			d.vkCmdFillBuffer(command, Of(memory).cardBuf, 0, VK_WHOLE_SIZE, 0u);
			StageBarrier(d, command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
				VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
		}

		bool Pack(recording::VulkanMemory& memory, const recording::VulkanTexture& from, const recording::VulkanTexture* other, const uint32_t (&constants)[9], uint32_t x, uint32_t y) override
		{
			const VkImageView views[2] = { static_cast<const NgxResource*>(from.image)->imageView, static_cast<const NgxResource*>((other ? *other : from).image)->imageView };
			const VkDescriptorImageInfo images[2] = { { VK_NULL_HANDLE, views[0], GameLayout }, { VK_NULL_HANDLE, views[1], GameLayout } };
			const VkDescriptorBufferInfo words{ Of(memory).cardBuf, 0, VK_WHOLE_SIZE };
			const VkWriteDescriptorSet writes[3] = {
				{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 0u, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &images[0], nullptr, nullptr },
				{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 1u, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &images[1], nullptr, nullptr },
				{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 2u, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &words, nullptr } };
			d.vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, d.packPipelines[0]);
			d.vkCmdPushDescriptorSetKHR(command, VK_PIPELINE_BIND_POINT_COMPUTE, d.packPipelineLayout, 0, 3, writes);
			d.vkCmdPushConstants(command, d.packPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(constants), constants);
			d.vkCmdDispatch(command, x, y, 1u);
			return true;
		}

		void Keep(recording::VulkanMemory& memory, uint32_t frame, uint64_t bytes) override
		{
			const Memory& m = Of(memory);
			StageBarrier(d, command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
			const VkBufferCopy whole{ 0, frame * bytes, bytes }, count{ 0, frame * 4u, 4u };
			d.vkCmdCopyBuffer(command, m.cardBuf, m.allBuf, 1, &whole);
			d.vkCmdCopyBuffer(command, m.cardBuf, m.countsBuf, 1, &count);
			StageBarrier(d, command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
				VK_ACCESS_HOST_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
		}

		void Mark(recording::VulkanMemory& memory, uint32_t place, uint32_t value) override
		{
			StageBarrier(d, command, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
			d.vkCmdFillBuffer(command, Of(memory).countsBuf, place * 4u, 4u, value);
			StageBarrier(d, command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
			d.recordedCounts = Of(memory).counts; // this very command buffer still has it
		}

	private:
		struct Memory final : recording::VulkanMemory
		{
			ComPtr<ID3D12Resource> card, all, counts;
			VkBuffer cardBuf = VK_NULL_HANDLE, allBuf = VK_NULL_HANDLE, countsBuf = VK_NULL_HANDLE;
		};
		static Memory& Of(recording::VulkanMemory& memory) { return static_cast<Memory&>(memory); }

		Device& d;
		VkCommandBuffer command;
	};

	// ------------------------------------------------------------------------------- light and reflections (src/ssgi)

	// The game's three as its upscaler gets them, and what it is to get in place of the first. An upscaler reads them as they are for being read, which
	// OptiScaler's take for granted as well
	constexpr VkImageLayout LightLayout(bool general) { return general ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL; }

	struct LightCopies
	{
		ComPtr<ID3D12Resource> of[3];
		uint32_t width[3]{}, height[3]{};
		DXGI_FORMAT motion = DXGI_FORMAT_UNKNOWN;
	};

	void TurnLight(const Device& d, VkCommandBuffer command, VkImage image, VkImageLayout from, VkImageLayout to, bool toUpscaler)
	{
		VkImageMemoryBarrier b{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER };
		b.srcAccessMask = toUpscaler ? VK_ACCESS_SHADER_WRITE_BIT : 0;
		b.dstAccessMask = toUpscaler ? VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT : VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
		b.oldLayout = from;
		b.newLayout = to;
		b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		b.image = image;
		b.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
		d.vkCmdPipelineBarrier(command, toUpscaler ? VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT : VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
			toUpscaler ? VK_PIPELINE_STAGE_ALL_COMMANDS_BIT : VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
	}

	bool RecordLight(void* commandBuffer, const void* const (&images)[3], bool general, std::shared_ptr<void>& kept,
		const std::function<ID3D12Resource*(const xemfg_ssgi::route::VulkanGuest&)>& work, unsigned char (&out)[xemfg_ssgi::route::kVulkanResource], std::string& why)
	{
		static_assert(sizeof(NgxResource) == xemfg_ssgi::route::kVulkanResource);
		const auto command = reinterpret_cast<VkCommandBuffer>(commandBuffer);
		std::scoped_lock lock(gDevice.mutex);
		Device& d = gDevice;
		if (!d.initialized)
		{
			// The game's upscaler comes before its frame generation, or there is none
			VulkanHost::DeviceRecord record;
			if (const VkDevice device = VulkanHost::DeviceOf(command, record))
			{
				d.initialized = true;
				d.device = device;
				d.instance = record.instance;
				d.physical = record.physical;
				if (d.reason == "not_initialized")
					d.reason = "pending";
			}
		}
		if (IsDeviceAbandonedLocked(d, "light") || !EnsureDevice(d) || *reinterpret_cast<const void* const*>(command) != *reinterpret_cast<const void* const*>(d.device))
		{
			why = "the mod has no part of this game's Vulkan device";
			return false;
		}
		if (!d.anyFormatWrites || !d.lightCopyPipelines[0])
		{
			why = d.anyFormatWrites ? "its shaders for Vulkan aren't in the mod's folder" : "this graphics card's Vulkan driver can't write a picture of any format";
			return false;
		}
		const NgxResource* given[3]{};
		for (uint32_t i = 0; i < 3u; ++i)
		{
			given[i] = static_cast<const NgxResource*>(images[i]);
			if (given[i]->type != NgxResourceImageView || !given[i]->imageView || !given[i]->width || !given[i]->height)
			{
				why = "the game's picture, depth or motion vectors aren't ones that can be read";
				return false;
			}
		}
		if (!kept)
			kept = std::make_shared<LightCopies>();
		LightCopies& copies = *static_cast<LightCopies*>(kept.get());
		const DXGI_FORMAT motion = given[2]->format == VK_FORMAT_R32G32_SFLOAT || given[2]->format == VK_FORMAT_R32G32B32A32_SFLOAT ? DXGI_FORMAT_R32G32_FLOAT : DXGI_FORMAT_R16G16_FLOAT;
		const DXGI_FORMAT formats[3] = { DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_R32_FLOAT, motion };
		const VkFormat views[3] = { VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R32_SFLOAT, motion == DXGI_FORMAT_R32G32_FLOAT ? VK_FORMAT_R32G32_SFLOAT : VK_FORMAT_R16G16_SFLOAT };
		const VkPipeline pipelines[3] = { d.lightCopyPipelines[0], d.pipelines[0], d.pipelines[motion == DXGI_FORMAT_R32G32_FLOAT ? 2 : 1] };
		ID3D12Device* const d3d = d.d3d.Get();
		for (uint32_t i = 0; i < 3u; ++i)
			if (!copies.of[i] || copies.width[i] != given[i]->width || copies.height[i] != given[i]->height || (i == 2u && copies.motion != motion))
			{
				if (FAILED(CreateTexture(d3d, given[i]->width, given[i]->height, formats[i], copies.of[i])))
				{
					why = "there isn't enough free video memory";
					return false;
				}
				copies.width[i] = given[i]->width;
				copies.height[i] = given[i]->height;
			}
		copies.motion = motion;
		if (!d.lightAllocator && FAILED(d3d->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&d.lightAllocator))))
			return false;
		if (!xvk::BeginRecording(d3d, command))
			return false;
		struct Ends { ID3D12Device* d3d; ~Ends() { xvk::EndRecording(d3d); } } ends{ d3d };
		if (!d.lightList ? FAILED(d3d->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, d.lightAllocator.Get(), nullptr, IID_PPV_ARGS(&d.lightList)))
			: FAILED(d.lightAllocator->Reset()) || FAILED(d.lightList->Reset(d.lightAllocator.Get(), nullptr)))
			return false;

		// The passes of the frame before may still read what is written now
		StageBarrier(d, command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
		for (uint32_t i = 0; i < 3u; ++i)
			RecordSampledCopy(d, command, pipelines[i], given[i]->imageView, xvk::StorageImageView(copies.of[i].Get(), views[i]), given[i]->width, given[i]->height, given[i]->width,
				given[i]->height, LightLayout(general));
		StageBarrier(d, command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);

		ID3D12Resource* const lit = work({ d3d, d.lightList.Get(), copies.of[0].Get(), copies.of[1].Get(), copies.of[2].Get() });
		if (FAILED(d.lightList->Close()) || !lit)
			return false;
		NgxResource is{};
		is.image = xvk::ImageOf(lit);
		is.imageView = xvk::SampledImageView(lit, VK_FORMAT_R16G16B16A16_SFLOAT);
		is.range = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
		is.format = VK_FORMAT_R16G16B16A16_SFLOAT;
		is.width = given[0]->width;
		is.height = given[0]->height;
		is.type = NgxResourceImageView;
		is.readWrite = true;
		if (!is.image || !is.imageView)
			return false;
		TurnLight(d, command, is.image, VK_IMAGE_LAYOUT_GENERAL, LightLayout(general), true);
		std::memcpy(out, &is, sizeof(is));
		return true;
	}

	void LightDone(void* commandBuffer, const unsigned char (&out)[xemfg_ssgi::route::kVulkanResource], bool general)
	{
		NgxResource is{};
		std::memcpy(&is, out, sizeof(is));
		std::scoped_lock lock(gDevice.mutex);
		TurnLight(gDevice, reinterpret_cast<VkCommandBuffer>(commandBuffer), is.image, LightLayout(general), VK_IMAGE_LAYOUT_GENERAL, false);
	}

	bool LightPrograms(const char* const* names, size_t count, std::vector<std::vector<uint32_t>>& spirv)
	{
		wchar_t path[MAX_PATH]{};
		if (!GetModuleFileNameW(SelfModule(), path, MAX_PATH))
			return false;
		const std::filesystem::path mod = std::filesystem::path(path).parent_path();
		spirv.assign(count, {});
		for (const std::filesystem::path& folder : { mod / L"xefg_mfg_programs" / L"vulkan" / L"coopmat" / L"hud", mod / L"coopmat" / L"hud" })
		{
			size_t read = 0u;
			while (read < count && LoadSpirvFileBytes(folder / (std::string("light_") + names[read] + ".spv"), spirv[read]))
				++read;
			if (read == count)
				return true;
		}
		return false;
	}

	NGXResult Evaluate(void* commandBuffer, void* handle, NGXParameter* parameters)
	{
		if (!commandBuffer || !handle || !parameters)
			return NGX_FAIL_INVALID_PARAMETER;

		auto& f = *static_cast<Feature*>(handle);
		const auto command = reinterpret_cast<VkCommandBuffer>(commandBuffer);
		bool recording = false;
		find_hudless::vk::Skip(command);

		try
		{
			std::scoped_lock lock(gDevice.mutex);
			Device& d = gDevice;

			if (!d.ready || IsDeviceAbandonedLocked(d, "Evaluate"))
				return NGX_FAIL_NOT_INITIALIZED;

			if (!d.retiredFeatures.empty())
				DrainRetiredFeaturesLocked(d, 0ull);

			const uint32_t rawCount = parameters->GetOr<uint32_t>("DLSSG.MultiFrameCount", 1u);
			const uint32_t rawIndex = parameters->GetOr<uint32_t>("DLSSG.MultiFrameIndex", 1u);
			const uint32_t count = VulkanPolicy::ClampCount(rawCount);
			const uint32_t index = VulkanPolicy::ClampIndex(rawIndex, count);

			const NgxResource* output = ImageParameter(*parameters, "DLSSG.OutputInterpolated");

			if (!output || output->range.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT)
				return NGX_FAIL_INVALID_PARAMETER;

			// Vulkan dispatchable objects from another device must never reach xvk.
			if (*reinterpret_cast<const void* const*>(command) !=
				*reinterpret_cast<const void* const*>(d.device))
				return NGX_FAIL_PLATFORM_ERROR;

			const NgxResource* real = ImageParameter(*parameters, "DLSSG.OutputReal");
			const NgxResource* backbuffer = ImageParameter(*parameters, "DLSSG.Backbuffer");

			if (!backbuffer || backbuffer->range.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT ||
				!VulkanPolicy::CopyCompatible(backbuffer->format, output->format) ||
				output->width != backbuffer->width || output->height != backbuffer->height ||
				(real && (real->range.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT ||
					!VulkanPolicy::CopyCompatible(backbuffer->format, real->format) ||
					SameSubresource(*real, *output))))
				return NGX_FAIL_INVALID_PARAMETER;

			if (!xvk::BeginRecording(d.d3d.Get(), command))
				return NGX_FAIL_PLATFORM_ERROR;

			recording = true;
			f.evaluations++;
			RecordingCard card(d, command);
			recording::EvaluateVulkan(card, *parameters);

			// DLSSG.EnableInterp 0, or a number in DLSSG.OutputDisableInterpolation (SkipHint.h), pauses generation for this frame
			// (menu, cutscene, loading screen): copy the real frame cleanly without invoking XeFG (dlssg-0.4.2 M1).
			const auto skipHint = skip_hint::Of<void>(*parameters);
			const bool disableInterp = skipHint.off;
			const bool ignoreGameResetEval = Plugin::options.ignoreGameReset.load(std::memory_order_relaxed);
			const bool resetRequested = !ignoreGameResetEval && (parameters->GetOr<uint32_t>("DLSSG.Reset", 0) != 0);
			// The same where the game only says that it shows a menu or a film (GamePause.h)
			if (index == 1u)
				game_pause::First(f.gamePause, Plugin::options.pauseInMenus.load(std::memory_order_relaxed),
					parameters->GetOr<uint32_t>("DLSSG.NotRenderingGameFrames", 0u) != 0u, [](const char* line) { Log::Info("{}", line); });
			const bool interpolate = parameters->GetOr<uint32_t>("DLSSG.EnableInterp", 1) != 0 && !disableInterp && !f.gamePause.paused;
			if (index == 1u && xefg_measure::WantsRealFrames())
			{
				++f.measureRealFrameId;
				xefg_ab::FeatureFrameInfo mInfo{};
				mInfo.realFrameId = f.measureRealFrameId;
				mInfo.mult = count + 1u;
				mInfo.width = backbuffer->width;
				mInfo.height = backbuffer->height;
				mInfo.resetHistory = resetRequested;
				mInfo.fgActive = interpolate;
				xefg_measure::SessionMeta mMeta{};
				mMeta.gpu = d.gpuName;
				mMeta.driver = std::to_string(d.driverVersion);
				mMeta.card = d.card;
				mMeta.mult = count + 1u;
				mMeta.width = backbuffer->width;
				mMeta.height = backbuffer->height;
				xefg_measure::OnRealFrame(xefg_measure::Route::Vulkan, mInfo, mMeta);
			}
			const auto evalStartEv = f.evalDiag.OnEvalStart(GetTickCount64(), count, interpolate, resetRequested);
			f.evalInDiagWindow = evalStartEv.inDiagWindow;
			if (evalStartEv.gapDetected)
				Log::Info("eval_gap [Vulkan] resumed after {} ms", evalStartEv.gapMs);
			bool didExecute = false;
			f.lastExecResult = 0;
			f.wroteGamePicture = false;
			f.gamePicture = {};

			if (!interpolate)
			{
				f.batchReady = false;
				f.havePrevious = false;
				f.generatedThrough = 0;
				f.lastCopiedRealImage = VK_NULL_HANDLE;
				f.consecutiveFailures = 0;
				f.stallCooldownBatches = 0;
				f.uiTransitionCooldown = 0;
				f.paused++;
				VulkanHost::NotifyPaused();
				if (evalStartEv.inDiagWindow)
					Log::Info("eval_diag [Vulkan] ({}) raw_count={} raw_idx={} interp=0 reset={} -> disabled",
						evalStartEv.transitionReason, rawCount, rawIndex, resetRequested ? 1 : 0);
				if (f.evalDiag.RecordOutcome(EvalDiag::EvalOutcome::Disabled, index == 1u))
					Log::Info("{}", f.evalDiag.FormatSummary("Vulkan"));

				f.idleOffFrames = VulkanPolicy::NextIdleOffFrames(f.idleOffFrames, /*interpEnabled=*/false, /*recordedFg=*/didExecute);
				bool hasReclaimable = false;
				for (uint32_t i = 0; i < MaxGenerated; ++i)
				{
					if (f.outputs[i])
					{
						hasReclaimable = true;
						break;
					}
				}
				if (VulkanPolicy::ShouldReclaimIdleOutputs(f.idleOffFrames, hasReclaimable))
				{
					uint32_t reclaimedCount = 0;
					for (uint32_t i = 0; i < MaxGenerated; ++i)
					{
						if (f.outputs[i])
						{
							f.outputs[i].Reset();
							f.outputViews[i] = VK_NULL_HANDLE;
							++reclaimedCount;
						}
					}
					if (reclaimedCount > 0u)
						Log::Info("Vulkan: reclaimed {} idle FG output buffer(s) after {} paused frames", reclaimedCount, f.idleOffFrames);
				}
			}
			else if (VulkanPolicy::NewBatch(index, f.lastIndex, count, f.requestedBatchCount, f.batches))
			{
				f.idleOffFrames = 0u;
				if (resetRequested)
				{
					f.consecutiveFailures = 0;
					f.stallCooldownBatches = 0;
				}

				const bool vramGuarded = PollVkVramGuard(d, f, count);
				uint32_t effectiveCount = vramGuarded ? f.vramGuard.EffectiveCount(count) : count;
				bool vramClamped = effectiveCount < count;
				f.vramClampHoldFrames = vramClamped ? (f.vramClampHoldFrames + 1u) : 0u;
				if (VulkanPolicy::ShouldReclaimClampedOutputs(vramClamped, f.vramClampHoldFrames))
				{
					bool reclaimedAny = false;
					for (uint32_t i = effectiveCount; i < MaxGenerated; ++i)
					{
						if (f.outputs[i])
						{
							f.outputs[i].Reset();
							f.outputViews[i] = VK_NULL_HANDLE;
							reclaimedAny = true;
						}
					}
					if (reclaimedAny)
						f.havePrevious = false;
				}
				// Lazily recreate any output slots previously reclaimed while VRAM guard was active.
				if (f.outputRecreateCooldownBatches > 0u)
				{
					--f.outputRecreateCooldownBatches;
					for (uint32_t i = 0; i < effectiveCount; ++i)
					{
						if (!f.outputs[i])
						{
							effectiveCount = i;
							break;
						}
					}
				}
				else if (d.d3d && f.format != DXGI_FORMAT_UNKNOWN)
				{
					const VkFormat vkOutColorView = static_cast<VkFormat>(
						VulkanPolicy::ColorStorageViewFormat(static_cast<uint32_t>(f.format), d.bgra8StorageSupported));
					for (uint32_t i = 0; i < effectiveCount; ++i)
					{
						if (!f.outputs[i])
						{
							if (FAILED(CreateTexture(d.d3d.Get(), f.width, f.height, f.format, f.outputs[i])))
							{
								f.outputRecreateCooldownBatches = 120u;
								effectiveCount = i;
								break;
							}
							f.outputViews[i] = xvk::StorageImageView(f.outputs[i].Get(), vkOutColorView);
						}
					}
				}
				vramClamped = effectiveCount < count;

				f.requestedBatchCount = count;
				f.batchCount = effectiveCount;
				f.fault.clear();
				f.generatedThrough = 0;
				f.lastCopiedRealImage = VK_NULL_HANDLE;

				// Stall circuit breaker (dlssg-0.4.2): after 3 consecutive Execute failures, bypass XeFG for 60 batches
				// and copy the real frame cleanly so the game never freezes or flickers.
				if (f.stallCooldownBatches > 0)
				{
					--f.stallCooldownBatches;
					f.batchReady = false;
					f.havePrevious = false;
					f.fault = "stall_cooldown";
					VulkanHost::NotifyPaused();
				}
				else if (effectiveCount == 0u)
				{
					f.batchReady = false;
					f.havePrevious = false;
					f.fault = "output_recreate_failed";
					VulkanHost::NotifyPaused();
				}
				else
				{
					f.batchReady = GenerateBatch(d, f, command, *parameters, effectiveCount,
						VulkanPolicy::ExecuteRange(true, index, effectiveCount, false));
				}
				didExecute = f.batchReady;
				f.batches++;

				const bool profOn = Plugin::options.gpuProfiler.load(std::memory_order_relaxed) && f.profHasReading;
				const int32_t tmActive = (f.hudDecision.runToneMapMatch && f.hudTmResourcesReady) ? f.activeToneMapMode : 0;
				Plugin::Report({ f.width, f.height, effectiveCount, f.hudDecision.activeTier != HudTier::ActiveTier::Interpolated,
					static_cast<int32_t>(f.hudDecision.activeTier), NetworkOf(f.model),
					f.context == nullptr, f.format == DXGI_FORMAT_R16G16B16A16_FLOAT,
					count, vramClamped, f.vramUsageMiB, f.vramBudgetMiB,
					tmActive, profOn, f.profTotalMs, f.profInterpMs, f.profHudMs });

				if (!f.batchReady)
				{
					f.havePrevious = false;
					VulkanHost::NotifyPaused();
					if (f.fault != "stall_cooldown" && f.fault != "ui_transition" && f.fault != "output_recreate_failed")
					{
						if (++f.failures <= 16)
							Log::Error("Vulkan: batch failed ({}), index {}, count {}", f.fault, index, count);
						if (++f.consecutiveFailures >= 3u)
						{
							f.stallCooldownBatches = 60u;
							f.consecutiveFailures = 0;
							Log::Warn("Vulkan: XeFG stalled after 3 consecutive batch failures ({}); pausing FG for 60 batches", f.fault);
						}
					}
				}
				else
				{
					f.consecutiveFailures = 0;
					// Streamline still submits `count` presents per real frame even when VRAM Guard clamps
					// extra slots to real-frame copies, so pass `count` to keep PresentPacer aligned.
					VulkanHost::NotifyBatchStart(count);
					if (f.batches == 1 || f.batches % 6000 == 0)
					{
						Log::Info("Vulkan: {} batches of {} generated frames, {} evaluations, {} failures, {} paused", f.batches,
							count, f.evaluations, f.failures, f.paused);
					}
				}
			}
			else if (f.batchReady && index > f.generatedThrough && index <= f.batchCount)
			{
				const auto range = VulkanPolicy::ExecuteRange(false, index, f.batchCount, false);

				if (range.record && f.context)
				{
					OfferGamePicture(f, *parameters, f.batchCount);
					if (!RecordOutputs(d, f, command, range))
					{
						f.batchReady = false;
						f.havePrevious = false;
						f.generatedThrough = 0;
						VulkanHost::NotifyPaused();
						if (++f.failures <= 16)
							Log::Error("Vulkan: output {} of {} failed ({})", index, f.batchCount, f.fault);
					}
					else
					{
						didExecute = true;
					}
				}
			}
			if (interpolate)
			{
				EvalDiag::EvalOutcome vkOutcome = EvalDiag::EvalOutcome::Interpolated;
				if (!f.batchReady || index > f.batchCount)
				{
					if (!f.context) vkOutcome = EvalDiag::EvalOutcome::NoContext;
					else if (f.fault == "stall_cooldown" || f.fault == "ui_transition" || index > f.batchCount) vkOutcome = EvalDiag::EvalOutcome::Cooldown;
					else if (f.lastExecResult > 0) vkOutcome = EvalDiag::EvalOutcome::Warning;
					else if (!f.havePrevious) vkOutcome = EvalDiag::EvalOutcome::MissingPair;
					else vkOutcome = EvalDiag::EvalOutcome::Failed;
				}
				if (evalStartEv.inDiagWindow)
				{
					Log::Info("eval_diag [Vulkan] ({}) raw_count={} raw_idx={} eff={} interp=1 reset={} -> {}",
						evalStartEv.transitionReason, rawCount, rawIndex, f.batchCount,
						resetRequested ? 1 : 0, EvalDiag::EvalOutcomeName(vkOutcome));
				}
				if (f.evalDiag.RecordOutcome(vkOutcome, index == 1u))
					Log::Info("{}", f.evalDiag.FormatSummary("Vulkan"));
			}

			if (d.abandoned.load(std::memory_order_acquire))
			{
				f.batchReady = false;
				f.havePrevious = false;
				f.generatedThrough = 0;
				if (recording)
					xvk::EndRecording(d.d3d.Get());
				return NGX_FAIL;
			}

			f.lastIndex = index;

			const bool copied = f.batchReady && index <= f.generatedThrough && index <= f.batchCount &&
				f.outputs[index - 1];
			const bool canRepeat = backbuffer && !SameSubresource(*output, *backbuffer) && VulkanPolicy::CopyCompatible(output->format, backbuffer->format);
			// A pair across a reset has nothing between its frames: XeFG only repeats the newer one, and with the interface put on it again it isn't quite that one.
			// The caller is told that it is (TellSkip), so it gets the frame itself, as on Direct3D 12
			const bool repeated = copied && interpolate && f.exec.next.resetHistory != 0u && canRepeat;
			const bool copyReal = real && !SameSubresource(*real, *backbuffer) &&
				(real->image != f.lastCopiedRealImage);
			const bool copyFallback = (!copied || repeated) && canRepeat;
			const bool inPlace = copied && f.wroteGamePicture; // the frame is in the game's picture already
			const bool anyCopy = copyReal || (copied && !inPlace) || copyFallback;

			// RecordOutputs already emits a COMPUTE -> TRANSFER barrier; only emit a pre-copy barrier when
			// no execute ran in this evaluation (paused, fallback, or pre-generated cache hit), or what ran wrote where the copy goes.
			if (anyCopy && (!didExecute || (inPlace && repeated)))
			{
				StageBarrier(d, command,
					VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
					VK_ACCESS_MEMORY_WRITE_BIT,
					VK_PIPELINE_STAGE_TRANSFER_BIT,
					VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
			}

			// Preserve the real frame before writing an interpolated output that may alias the backbuffer.
			// real and output are verified disjoint above, so both copies share one exit barrier.
			if (copyReal)
			{
				if (copied)
					CopyImage(d, command, xvk::ImageOf(f.slots[f.current ^ 1].backbuffer.Get()),
						VK_IMAGE_LAYOUT_GENERAL, real->image, GameLayout,
						std::min(f.width, real->width), std::min(f.height, real->height), nullptr, real);
				else
					CopyImage(d, command, backbuffer->image, GameLayout, real->image, GameLayout,
						std::min(backbuffer->width, real->width), std::min(backbuffer->height, real->height), backbuffer, real);
				f.lastCopiedRealImage = real->image;
				f.realCopies++;
			}

			if (inPlace)
				f.generatedThrough = index - 1u; // the mod's own has nothing of it: asked for the same one again, it's made again
			else if (copied && !repeated)
			{
				if (f.hasOutputInterpolatedSubrect &&
					VulkanPolicy::IsStrictSubrect(f.outputInterpolatedSubrect, output->width, output->height))
				{
					if (backbuffer && !SameSubresource(*output, *backbuffer))
					{
						CopyImage(d, command, backbuffer->image, GameLayout, output->image, GameLayout,
							std::min(backbuffer->width, output->width), std::min(backbuffer->height, output->height), backbuffer, output);
						StageBarrier(d, command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
							VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
					}
					CopyImage(d, command, xvk::ImageOf(f.outputs[index - 1].Get()), VK_IMAGE_LAYOUT_GENERAL, output->image,
						GameLayout, f.outputInterpolatedSubrect.width, f.outputInterpolatedSubrect.height,
						nullptr, output, f.outputInterpolatedSubrect.baseX, f.outputInterpolatedSubrect.baseY);
				}
				else
				{
					CopyImage(d, command, xvk::ImageOf(f.outputs[index - 1].Get()), VK_IMAGE_LAYOUT_GENERAL, output->image,
						GameLayout, std::min(output->width, f.width), std::min(output->height, f.height), nullptr, output);
				}
			}
			if (copyFallback)
			{
				// Paused, the batch failed, or there is no pair: the real frame takes the output's place, never its stale content
				CopyImage(d, command, backbuffer->image, GameLayout, output->image, GameLayout,
					std::min(backbuffer->width, output->width), std::min(backbuffer->height, output->height), backbuffer, output);
			}

			if (anyCopy || inPlace)
			{
				StageBarrier(d, command,
					VK_PIPELINE_STAGE_TRANSFER_BIT | (inPlace ? VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT : 0u), VK_ACCESS_TRANSFER_WRITE_BIT | (inPlace ? VK_ACCESS_SHADER_WRITE_BIT : 0u),
					VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
					VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
			}

			if (interpolate) // a pair across a reset gives the newer real frame
				TellSkip(d, f, command, static_cast<const NgxResource*>(skipHint.buffer), !copied || f.exec.next.resetHistory != 0u);

			xvk::EndRecording(d.d3d.Get());
			recording = false;

			return copied || !interpolate ? NGX_SUCCESS : NGX_FAIL;
		}
		catch (...)
		{
			std::scoped_lock lock(gDevice.mutex);
			f.batchReady = false;
			f.havePrevious = false;
			f.generatedThrough = 0;
			if (recording)
				xvk::EndRecording(gDevice.d3d.Get());

			return NGX_FAIL;
		}
	}

	void DrainRetiredFeaturesLocked(Device& d, uint64_t timeoutNs) noexcept
	{
		if (d.retiredFeatures.empty())
			return;
		if (IsDeviceAbandonedLocked(d, "DrainRetiredFeatures"))
		{
			d.retiredFeatures.clear();
			return;
		}
		if (d.d3d && !xvk::WaitRecordedIdle(d.d3d.Get(), timeoutNs))
			return;
		for (auto& rf : d.retiredFeatures)
		{
			if (rf.profPool && d.device && d.vkDestroyQueryPool)
				d.vkDestroyQueryPool(d.device, rf.profPool, nullptr);
			if (rf.context)
				CallXeFG("Destroy", [&] { return XeFG::Destroy(rf.context); });
		}
		d.retiredFeatures.clear();
	}

	NGXResult ReleaseFeature(void* handle)
	{
		xefg_measure::OnContextRecreated(xefg_measure::Route::Vulkan);
		if (!handle)
			return NGX_FAIL_INVALID_PARAMETER;

		auto* f = static_cast<Feature*>(handle);

		try
		{
			std::scoped_lock lock(gDevice.mutex);
			f->hudTierState.EndOverlay(GetTickCount64());
			LogVkOverlayExit(*f);
			if (const auto p = f->execErrDedup.FlushPending(); p.hasPrevSummary)
				Log::Warn("Vulkan: XeFG Execute code {} repeated {}x before release", p.prevCode, p.prevSuppressed);
			if (f->evalDiag.TotalEvals() > 0u)
				Log::Info("{}", f->evalDiag.FormatSummary("Vulkan", "release"));

			if (IsDeviceAbandonedLocked(gDevice, "ReleaseFeature"))
			{
				gDevice.retiredFeatures.clear();
				f->profPool = VK_NULL_HANDLE;
				f->context = nullptr;
				delete f;
				return NGX_SUCCESS;
			}

			// Drain in-flight recorded command buffers before destroying XeFG's context and internal xvk resources,
			// preventing deferred-resource buildup and XeFG "Invalid internal state" (init_-1000) after rapid
			// multiplier toggles on Vulkan. If GPU work has not finished within 150 ms, defer destruction
			// rather than freeing an in-use query pool or XeFG context.
			const bool idle = !gDevice.d3d || xvk::WaitRecordedIdle(gDevice.d3d.Get(), 150'000'000ull);
			if (idle)
			{
				DrainRetiredFeaturesLocked(gDevice, 0ull);
				if (f->profPool && gDevice.device && gDevice.vkDestroyQueryPool)
				{
					gDevice.vkDestroyQueryPool(gDevice.device, f->profPool, nullptr);
					f->profPool = VK_NULL_HANDLE;
				}

				if (f->context)
					CallXeFG("Destroy", [&] { return XeFG::Destroy(f->context); });

				f->context = nullptr;
				delete f;

				if (gDevice.d3d)
					xvk::WaitRecordedIdle(gDevice.d3d.Get(), 50'000'000ull);
			}
			else
			{
				Log::Warn("Vulkan: ReleaseFeature idle wait timed out (150 ms); deferring query pool and XeFG context destroy");
				if (f->profPool || f->context)
					gDevice.retiredFeatures.push_back({ f->profPool, f->context });
				f->profPool = VK_NULL_HANDLE;
				f->context = nullptr;
				delete f;
			}

			return NGX_SUCCESS;
		}
		catch (...)
		{
			return NGX_FAIL;
		}
	}

	NGXResult Shutdown()
	{
		try
		{
			std::scoped_lock lock(gDevice.mutex);

			if (IsDeviceAbandonedLocked(gDevice, "Shutdown"))
			{
				gDevice.retiredFeatures.clear();
				return NGX_SUCCESS;
			}

			DrainRetiredFeaturesLocked(gDevice, 2'000'000'000ull);
			if (gDevice.d3d)
			{
				xvk::WaitRecordedIdle(gDevice.d3d.Get(), 2'000'000'000ull);
				xvk::ForgetAco(gDevice.d3d.Get());
				xefg_wmma::DisarmAcoVulkan();
				xefg_dp4a_port::Release(gDevice.d3d.Get());
				xefg_wmma::ReleasePaddedSplats(gDevice.d3d.Get());
			}
			xefg_dp4a_perf::NotifyCleanExit();
			if (gDevice.opticalLatchArmed && !gDevice.opticalLatchCleared)
			{
				DeleteCrashLatch(kOpticalLatchFile);
				gDevice.opticalLatch.Reset();
				gDevice.opticalLatchCleared = true;
			}
			ClearSharpUiLatch(gDevice, 0u);
			if (!gDevice.retiredFeatures.empty())
				Log::Warn("Vulkan Shutdown: exit retire left fences_pending={}", gDevice.retiredFeatures.size());

			return NGX_SUCCESS;
		}
		catch (...)
		{
			return NGX_FAIL;
		}
	}

	// Why XeMFG can't run on Vulkan here, a VulkanPolicy::Describe code, empty when it can
	std::string Blocker()
	{
		if (!VulkanPrograms::Installed().Usable())
			return "no_vulkan_models";

		if (XeFG::State() == XeFG::LoadState::Failed)
			return "no_xefg";

		{
			std::scoped_lock lock(gStatusMutex);

			if (gDeviceReason != "not_initialized" && gDeviceReason != "pending")
				return gDeviceReason;

			// No device yet: the hooks are what can still keep it from running
			if (gDeviceReason == "not_initialized")
			{
				const auto host = VulkanHost::Snapshot();

				if (!host.enabled)
					return "hooks_off";

				if (host.hooks == VulkanRuntime::Hooks::Failed)
					return "hooks_failed";
			}
		}

		return {};
	}

	uint32_t Supported()
	{
		try
		{
			return Blocker().empty() ? MaxGenerated : 0;
		}
		catch (...)
		{
			return 0;
		}
	}

	int Reason(char* buffer, uint32_t size)
	{
		if (!buffer || !size)
			return 0;

		buffer[0] = '\0';

		try
		{
			const auto code = Blocker();

			if (code.empty())
				return 0;

			const auto text = VulkanPolicy::Describe(code);
			const size_t length = std::min<size_t>(text.size(), size - 1);
			std::memcpy(buffer, text.data(), length);
			buffer[length] = '\0';

			return 1;
		}
		catch (...)
		{
			return 0;
		}
	}
} // namespace

bool VulkanRuntime::Built()
{
	return true;
}

const VulkanProvider::Api* VulkanRuntime::Table()
{
	static const VulkanProvider::Api table = { sizeof(VulkanProvider::Api), VulkanProvider::ApiVersion, &Init,
		&CreateFeature, &Evaluate, &ReleaseFeature, &Shutdown, &Supported, &Reason };

	return &table;
}

void VulkanRuntime::Start(const char* caller)
{
	static std::once_flag once;
	std::call_once(once,
		[]
		{
			if (EnvironmentOff(L"XEFG_VULKAN_HOOKS"))
			{
				VulkanHost::SetEnabled(false);
				Log::Info("XEFG_VULKAN_HOOKS is off, the Vulkan hooks aren't installed");
			}
		});

	// Off, nothing is hooked at all
	if (!VulkanHost::Snapshot().enabled)
		return;

	VulkanHost::Start(caller);
}

void VulkanRuntime::SetHooksEnabled(bool enabled)
{
	VulkanHost::SetEnabled(enabled);
}

void VulkanRuntime::AbandonInstance(const void* instance) noexcept
{
	if (!instance)
		return;
	try
	{
		std::scoped_lock lock(gDevice.mutex);
		if (gDevice.instance && reinterpret_cast<VkInstance>(const_cast<void*>(instance)) == gDevice.instance)
		{
			if (!gDevice.abandoned.exchange(true, std::memory_order_acq_rel))
				Log::Info("Vulkan: VkInstance destroyed; abandoning tracked VkDevice so teardown skips dead ICD calls");
			if (gDevice.d3d)
				xvk::AbandonDevice(gDevice.d3d.Get());
			{
				std::scoped_lock statusLock(gStatusMutex);
				gStatusXvkDevice.Reset();
			}
		}
	}
	catch (...)
	{
	}
}

const xemfg_ssgi::route::Vulkan* VulkanRuntime::ForLight() noexcept
{
	static constexpr xemfg_ssgi::route::Vulkan kLight{ &RecordLight, &LightDone, &LightPrograms };
	return &kLight;
}

VulkanRuntime::Status VulkanRuntime::GetStatus()
{
	return VulkanHost::Snapshot();
}

std::string VulkanRuntime::ModelName()
{
	std::scoped_lock lock(gStatusMutex);
	return gModelName;
}

bool VulkanRuntime::AntiLagRests() noexcept
{
	return VulkanHost::AntiLagRests();
}

VulkanRuntime::TensorStatus VulkanRuntime::GetTensorStatus()
{
	TensorStatus status;
	const auto route = xefg_cuda::VulkanSnapshot();

	switch (route.state)
	{
	case xefg_cuda::State::Active:
		status.state = TensorState::Active;
		break;
	case xefg_cuda::State::Unavailable:
		status.state = TensorState::Unavailable;
		break;
	case xefg_cuda::State::Disabled:
		status.state = TensorState::Disabled;
		break;
	default:
		break;
	}

	status.reason = route.reason;
	status.major = route.major;
	status.minor = route.minor;
	status.launches = route.launches;
	status.fallbacks = route.fallbacks;
	status.replacing = status.state == TensorState::Active && gTensorGate.load();

	// The route reports nothing for a GPU it was never an option for, the device knows why
	if (status.state == TensorState::NotAttempted)
	{
		std::scoped_lock lock(gStatusMutex);
		status.reason = gTensorReason;
	}

	return status;
}

VulkanRuntime::CoopMatrixStatus VulkanRuntime::GetCoopMatrixStatus()
{
	CoopMatrixStatus status;
	const auto route = xefg_cuda::CoopMatrixSnapshot();

	switch (route.state)
	{
	case xefg_cuda::State::Active:
		status.state = TensorState::Active;
		break;
	case xefg_cuda::State::Unavailable:
		status.state = TensorState::Unavailable;
		break;
	case xefg_cuda::State::Disabled:
		status.state = TensorState::Disabled;
		break;
	default:
		break;
	}

	status.reason = route.reason;
	status.tileM = route.major;
	status.tileN = (route.minor >> 8) & 0xFF;
	status.tileK = route.minor & 0xFF;
	status.launches = route.launches;
	status.fallbacks = route.fallbacks;
	status.replacing = status.state == TensorState::Active && gCoopGate.load();

	if (status.state == TensorState::NotAttempted)
	{
		std::scoped_lock lock(gStatusMutex);
		status.reason = gCoopReason;
	}

	return status;
}

bool VulkanRuntime::IsXvkDevice(ID3D12Device* device) noexcept
{
	return xvk::IsXvkDevice(device);
}

VulkanRuntime::DeltaWarpStatus VulkanRuntime::GetDeltaWarpStatus()
{
	Microsoft::WRL::ComPtr<ID3D12Device> dev;
	{
		std::scoped_lock lock(gStatusMutex);
		dev = gStatusXvkDevice;
	}
	if (!dev)
		return {};

	DeltaWarpStatus status;
	status.evaluated = true;
	status.active = xvk::IsDeltaWarpActive(dev.Get());
	status.reason = xvk::DeltaWarpReason(dev.Get());
	return status;
}

VulkanRuntime::OpticalComposeStatus VulkanRuntime::GetOpticalComposeStatus()
{
	Microsoft::WRL::ComPtr<ID3D12Device> dev;
	{
		std::scoped_lock lock(gStatusMutex);
		dev = gStatusXvkDevice;
	}
	if (!dev)
		return {};

	const auto st = xvk::GetOpticalComposeStats(dev.Get());
	OpticalComposeStatus status;
	status.evaluated = true;
	status.active = st.active;
	status.reason = st.reason;
	status.path = st.path;
	status.compose = st.compose;
	status.lastFlush = st.lastFlush;
	status.committed = st.committed;
	status.mapCommitted = st.mapCommitted;
	status.flushed = st.flushed;
	return status;
}

void VulkanRuntime::SetOpticalComposeMeasureSuspended(bool off) noexcept
{
	Microsoft::WRL::ComPtr<ID3D12Device> dev;
	{
		std::scoped_lock lock(gStatusMutex);
		dev = gStatusXvkDevice;
	}
	if (dev)
		xvk::SetOpticalComposeMeasureSuspended(dev.Get(), off);
}

void VulkanRuntime::SetDeltaWarpMeasureSuspended(bool off) noexcept
{
	Microsoft::WRL::ComPtr<ID3D12Device> dev;
	{
		std::scoped_lock lock(gStatusMutex);
		dev = gStatusXvkDevice;
	}
	if (dev)
		xvk::SetDeltaWarpMeasureSuspended(dev.Get(), off);
}

VulkanRuntime::SkipWaitsStatus VulkanRuntime::GetSkipWaitsStatus() noexcept
{
	Microsoft::WRL::ComPtr<ID3D12Device> dev;
	{
		std::scoped_lock lock(gStatusMutex);
		dev = gStatusXvkDevice;
	}
	if (!dev) return {};
	const auto st = xvk::GetSkipWaitsStats(dev.Get());
	return { st.active, st.lastAsked, st.lastSkipped };
}

VulkanRuntime::FastNetworksStatus VulkanRuntime::GetFastNetworksStatus() noexcept
{
	Microsoft::WRL::ComPtr<ID3D12Device> dev;
	{
		std::scoped_lock lock(gStatusMutex);
		dev = gStatusXvkDevice;
	}
	if (!dev) return { false, "no_device" };
	const auto st = xvk::GetFastNetworksStats(dev.Get());
	return { st.active, st.reason, st.others };
}

void VulkanRuntime::SetSkipWaitsMeasureSuspended(bool off) noexcept
{
	Microsoft::WRL::ComPtr<ID3D12Device> dev;
	{
		std::scoped_lock lock(gStatusMutex);
		dev = gStatusXvkDevice;
	}
	if (dev)
		xvk::SetSkipWaitsMeasureSuspended(dev.Get(), off);
}

void VulkanRuntime::SetFastNetworksMeasureSuspended(bool off) noexcept
{
	Microsoft::WRL::ComPtr<ID3D12Device> dev;
	{
		std::scoped_lock lock(gStatusMutex);
		dev = gStatusXvkDevice;
	}
	if (dev)
		xvk::SetFastNetworksMeasureSuspended(dev.Get(), off);
}

bool VulkanRuntime::AreFastNetworksReadyForMeasure() noexcept
{
	Microsoft::WRL::ComPtr<ID3D12Device> dev;
	{
		std::scoped_lock lock(gStatusMutex);
		dev = gStatusXvkDevice;
	}
	return dev && xvk::AreFastNetworksReadyForMeasure(dev.Get());
}

VulkanRuntime::ColumnSplatStatus VulkanRuntime::GetColumnSplatStatus()
{
	Microsoft::WRL::ComPtr<ID3D12Device> dev;
	{
		std::scoped_lock lock(gStatusMutex);
		dev = gStatusXvkDevice;
	}
	if (!dev) return {};
	const auto st = xvk::GetColumnSplatStats(dev.Get());
	return { st.active, st.usable, st.reason, st.gridW, st.gridH, st.splats, st.stock, st.undone, st.lastUndo };
}

void VulkanRuntime::SetColumnSplatMeasureSuspended(bool off) noexcept
{
	Microsoft::WRL::ComPtr<ID3D12Device> dev;
	{
		std::scoped_lock lock(gStatusMutex);
		dev = gStatusXvkDevice;
	}
	if (dev)
		xvk::SetColumnSplatMeasureSuspended(dev.Get(), off);
}

VulkanRuntime::SharpUiStatus VulkanRuntime::GetSharpUiStatus()
{
	Microsoft::WRL::ComPtr<ID3D12Device> dev;
	{
		std::scoped_lock lock(gStatusMutex);
		dev = gStatusXvkDevice;
	}
	if (!dev) return {};
	const auto st = xvk::GetSharpHudStats(dev.Get());
	const uint32_t wanted = WantedSharpUi(dev.Get());
	SharpUiStatus out{};
	out.evaluated = true;
	out.sharpUsable = st.sharpReady && (wanted & kWantsSharpMotion) != 0u;
	out.sharpActive = st.sharpActive;
	out.sharpStraight = st.sharpStraight;
	out.sharpReason = st.sharpReason;
	out.sharpFrames = st.sharpFrames;
	out.cleanerUiUsable = st.cleanerUiReady && (wanted & kWantsCleanerUi) != 0u;
	out.cleanerUiActive = st.cleanerUiActive;
	out.cleanerUiRuns = st.cleanerUiRuns;
	out.cleanerUiBy = st.cleanerUiBy;
	out.cleanerUiReason = st.cleanerUiReason;
	out.cleanerUiFrames = st.cleanerUiFrames;
	return out;
}

void VulkanRuntime::SetSharpMotionMeasureSuspended(bool off) noexcept
{
	Microsoft::WRL::ComPtr<ID3D12Device> dev;
	{
		std::scoped_lock lock(gStatusMutex);
		dev = gStatusXvkDevice;
	}
	if (dev) xvk::SetSharperMotionMeasureSuspended(dev.Get(), off);
}

void VulkanRuntime::SetCleanerUiMeasureSuspended(bool off) noexcept
{
	Microsoft::WRL::ComPtr<ID3D12Device> dev;
	{
		std::scoped_lock lock(gStatusMutex);
		dev = gStatusXvkDevice;
	}
	if (dev) xvk::SetCleanerUiMeasureSuspended(dev.Get(), off);
}

void VulkanRuntime::SetSharpUiForcedOffForMeasure(bool off) noexcept
{
	Microsoft::WRL::ComPtr<ID3D12Device> dev;
	{
		std::scoped_lock lock(gStatusMutex);
		dev = gStatusXvkDevice;
	}
	if (dev) xvk::SetSharpHudForcedOff(dev.Get(), off);
}

bool VulkanRuntime::HasStockWarpFallback() noexcept
{
	Microsoft::WRL::ComPtr<ID3D12Device> dev;
	{
		std::scoped_lock lock(gStatusMutex);
		dev = gStatusXvkDevice;
	}
	return dev && xvk::HasStockWarpFallback(dev.Get());
}
