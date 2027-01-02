// The decisions of the Vulkan runtime that need neither Vulkan nor Windows: when a batch of generated frames starts,
// which outputs an evaluation records, how a game's formats and camera map to what XeFG reads, and what each reason the
// runtime can't run means. Header only, tests/vulkan_runtime checks it on any machine.
//
// NewBatch, ExecuteRange, the motion vector scale and the projection are MFG-Unlocker's (xess/ngx_provider_policy.h and
// xess/standalone_policy.h, MIT, Copyright (c) 2026 Michael Robles, see NOTICE.md) so that a game gets the same frames
// from this dll as from MFGUnlocker.asi. The rest is this repository's.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include <string_view>
#include <utility>

namespace VulkanPolicy
{
	// Generated frames per real frame: 6x
	constexpr uint32_t MaxGenerated = 5;

	// DLSS-G asks for the generated frames of a real frame in turn, DLSSG.MultiFrameIndex 1..count, one evaluation each.
	// A batch starts at index 1. An index that doesn't follow the previous one, or a new count, starts one too, so a
	// skipped first request never reuses the last real frame's batch
	inline bool NewBatch(uint32_t index, uint32_t lastIndex, uint32_t count, uint32_t batchCount, uint64_t batches) noexcept
	{
		return index == 1 || index <= lastIndex || count != batchCount || batches == 0;
	}

	// The outputs an evaluation has XeFG record (xefgd_exec_params_t::firstFrameIndex and frameCount). XeFG's swap chain
	// spreads a batch over its presents and so does this: the batch's first evaluation records the pair's shared work
	// with output 0 and every output up to its own index (a skipped index 1 included), each later one only its own.
	// `through` is how many outputs are ready once this evaluation's are recorded. wholeBatch has the first evaluation
	// record them all (frameCount 0) and the later ones nothing
	struct OutputRange
	{
		bool record = false;
		uint32_t first = 0;
		uint32_t count = 0;
		uint32_t through = 0;

		bool operator==(const OutputRange&) const = default;
	};

	inline OutputRange ExecuteRange(bool newBatch, uint32_t index, uint32_t batchCount, bool wholeBatch) noexcept
	{
		if (!index || index > batchCount)
			return {};

		if (wholeBatch)
			return newBatch ? OutputRange{ true, 0, 0, batchCount } : OutputRange{};

		if (newBatch)
			return { true, 0, index, index };

		return { true, index - 1, 1, index };
	}

	// DLSSG.MultiFrameCount and DLSSG.MultiFrameIndex as the evaluation uses them: the count within 1..MaxGenerated, the
	// index within 1..count
	inline uint32_t ClampCount(uint32_t count) noexcept
	{
		return std::clamp<uint32_t>(count, 1u, MaxGenerated);
	}

	inline uint32_t ClampIndex(uint32_t index, uint32_t count) noexcept
	{
		return std::clamp<uint32_t>(index, 1u, count);
	}

	// NGX DLSS-G's DLSSG.MvecScaleX/Y is already a pixel scale of the motion vectors' extent (1.0 for pixel motion
	// vectors, the extent for normalized ones), unlike Streamline's. XeFG wants pixels of the copy it reads, which is the
	// depth's size, so only the resampling applies. An empty extent keeps the scale
	inline std::pair<float, float> MotionScale(float scaleX, float scaleY, uint32_t motionWidth, uint32_t motionHeight,
		uint32_t targetWidth, uint32_t targetHeight) noexcept
	{
		return { motionWidth ? scaleX * float(targetWidth) / float(motionWidth) : scaleX,
			motionHeight ? scaleY * float(targetHeight) / float(motionHeight) : scaleY };
	}

	// XeFG's camera from inputs without matrices: identity view and a left-handed perspective projection over the output
	// aspect (row major). DLSS-G gives near, far and the vertical field of view; without them it is 60 degrees, near 0.1
	// and far 10000. Near and far swap for inverted depth, an infinite plane is taken to its limit
	// Normalizes pre-swapped camera planes (near > far > 0) back to near < far.
	// When allowPromoteInverted is true and the caller reported depthInverted == false while passing near > far,
	// depthInverted is promoted to true to preserve the reversed-Z projection; manual overrides pass false.
	constexpr bool NormalizeCameraPlanes(float& cameraNear, float& cameraFar, bool& depthInverted,
		bool allowPromoteInverted = true) noexcept
	{
		if (cameraNear > 0.0f && cameraFar > 0.0f && cameraNear > cameraFar)
		{
			const float tmp = cameraNear;
			cameraNear = cameraFar;
			cameraFar = tmp;
			if (allowPromoteInverted && !depthInverted)
				depthInverted = true;
			return true;
		}
		return false;
	}

	// Hysteresis latch for inferred depth polarity (CameraViewToClip / camera planes vs DLSSG.DepthInverted).
	// Prevents menu/loading frames with zero/identity matrices from flipping XEFGD_INIT_FLAG_INVERTED_DEPTH
	// back and forth and causing repeated XeFG context recreations.
	class DepthPolarityLatch
	{
	public:
		static constexpr uint32_t kConfirmFrames = 8u;

		constexpr void Reset() noexcept
		{
			latched_ = false;
			latchedValue_ = false;
			mismatchStreak_ = 0u;
		}

		constexpr bool Resolve(bool reportedInverted, bool allowInference, bool hasInferred, bool inferredInverted,
			bool* newlyLatched = nullptr) noexcept
		{
			if (newlyLatched)
				*newlyLatched = false;

			if (!allowInference)
			{
				Reset();
				return reportedInverted;
			}

			if (!hasInferred)
			{
				// Menu/loading frame without a valid projection matrix: hold any latched polarity instead of
				// reverting to DLSSG.DepthInverted and triggering a context rebuild.
				return latched_ ? latchedValue_ : reportedInverted;
			}

			const bool current = latched_ ? latchedValue_ : reportedInverted;
			if (inferredInverted == current)
			{
				mismatchStreak_ = 0u;
				return current;
			}

			if (++mismatchStreak_ >= kConfirmFrames)
			{
				latched_ = true;
				latchedValue_ = inferredInverted;
				mismatchStreak_ = 0u;
				if (newlyLatched)
					*newlyLatched = true;
				return latchedValue_;
			}

			return current;
		}

		constexpr bool IsLatched() const noexcept { return latched_; }
		constexpr bool LatchedValue() const noexcept { return latchedValue_; }

	private:
		bool latched_ = false;
		bool latchedValue_ = false;
		uint32_t mismatchStreak_ = 0u;
	};

	inline void Projection(float aspect, float cameraNear, float cameraFar, float verticalFov, bool depthInverted,
		float out[16]) noexcept
	{
		const bool known = cameraNear > 0 && cameraFar > 0 && verticalFov > 0.0001f && verticalFov < 3.13f &&
			cameraNear != cameraFar;

		float nearPlane = known ? cameraNear : 0.1f;
		float farPlane = known ? cameraFar : 10000.0f;

		NormalizeCameraPlanes(nearPlane, farPlane, depthInverted);

		if (depthInverted)
			std::swap(nearPlane, farPlane);

		const float y = 1.0f / std::tan(0.5f * (known ? verticalFov : 1.0471976f));
		const float x = y / (aspect > 0 ? aspect : 1.0f);

		float depth = 0;
		float offset = 0;

		if (std::isinf(farPlane))
		{
			depth = 1.0f;
			offset = -nearPlane;
		}
		else if (std::isinf(nearPlane))
		{
			depth = 0.0f;
			offset = farPlane;
		}
		else
		{
			depth = farPlane / (farPlane - nearPlane);
			offset = -nearPlane * depth;
		}

		const float matrix[16] = { x, 0, 0, 0, 0, y, 0, 0, 0, 0, depth, 1, 0, 0, offset, 0 };
		std::memcpy(out, matrix, sizeof(matrix));
	}

	// VkFormat and DXGI_FORMAT values, so this header needs neither header. VulkanRuntime.cpp static_asserts that these are
	// the real enum values
	namespace Vk
	{
		constexpr uint32_t R8G8B8A8Unorm = 37;
		constexpr uint32_t R8G8B8A8Srgb = 43;
		constexpr uint32_t B8G8R8A8Unorm = 44;
		constexpr uint32_t B8G8R8A8Srgb = 50;
		constexpr uint32_t A2B10G10R10UnormPack32 = 64;
		constexpr uint32_t R16G16Sfloat = 83;
		constexpr uint32_t R16G16B16A16Sfloat = 97;
		constexpr uint32_t R32G32Sfloat = 103;
		constexpr uint32_t R32G32B32A32Sfloat = 109;
		constexpr uint32_t B10G11R11UfloatPack32 = 122;
	} // namespace Vk

	namespace Dxgi
	{
		constexpr uint32_t Unknown = 0;
		constexpr uint32_t R16G16B16A16Float = 10;
		constexpr uint32_t R32G32Float = 16;
		constexpr uint32_t R10G10B10A2Unorm = 24;
		constexpr uint32_t R11G11B10Float = 26;
		constexpr uint32_t R8G8B8A8Unorm = 28;
		constexpr uint32_t R16G16Float = 34;
		constexpr uint32_t R32Float = 41;
		constexpr uint32_t B8G8R8A8Unorm = 87;
	} // namespace Dxgi

	// The format XeFG reads and writes a game's color image as. XeFG's outputs are typed UAVs, so an sRGB back buffer is
	// seen as its UNORM twin (the bits are the same). Unknown for a format XeFG's swap chain doesn't take
	struct Color
	{
		uint32_t dxgi = Dxgi::Unknown;
		bool srgb = false;
	};

	inline Color ColorFormat(uint32_t vkFormat) noexcept
	{
		switch (vkFormat)
		{
		case Vk::R8G8B8A8Srgb:
			return { Dxgi::R8G8B8A8Unorm, true };
		case Vk::R8G8B8A8Unorm:
			return { Dxgi::R8G8B8A8Unorm, false };
		case Vk::B8G8R8A8Srgb:
			return { Dxgi::B8G8R8A8Unorm, true };
		case Vk::B8G8R8A8Unorm:
			return { Dxgi::B8G8R8A8Unorm, false };
		case Vk::A2B10G10R10UnormPack32:
			return { Dxgi::R10G10B10A2Unorm, false };
		case Vk::R16G16B16A16Sfloat:
			return { Dxgi::R16G16B16A16Float, false };
		case Vk::B10G11R11UfloatPack32:
			return { Dxgi::R11G11B10Float, false };
		default:
			return {};
		}
	}

	// The copy path only supports the color formats understood by XeFG. sRGB and
	// UNORM twins have the same texel layout; RGBA/BGRA and packed HDR do not.
	inline bool CopyCompatible(uint32_t source, uint32_t target) noexcept
	{
		const auto a = ColorFormat(source).dxgi;
		return a != Dxgi::Unknown && a == ColorFormat(target).dxgi;
	}

	// Resolves the VkFormat used for storage image views (UAVs) in Vulkan HUD compute passes.
	// On drivers without VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT on BGRA8_UNORM, aliases the mutable
	// BGRA8 image as RGBA8_UNORM (same 32-bit texel layout; zero extra copy pass).
	inline uint32_t ColorStorageViewFormat(uint32_t dxgiFormat, bool bgra8StorageSupported) noexcept
	{
		if (dxgiFormat == Dxgi::R10G10B10A2Unorm)
			return Vk::A2B10G10R10UnormPack32;
		if (dxgiFormat == Dxgi::B8G8R8A8Unorm)
			return bgra8StorageSupported ? Vk::B8G8R8A8Unorm : Vk::R8G8B8A8Unorm;
		return Vk::R8G8B8A8Unorm;
	}

	// One-time HDR10 (R10G10B10A2_UNORM) bootstrap reinit (1 -> maxFrames) before multi-frame (>1)
	// XeFG::Init, inspired by XeFG-HDRReinit 1.1.0 via public C++ API without binary-patching libxess_fg.dll.
	struct UpstreamParityFlags
	{
		bool disableHdrBootstrap{ false };
		bool disableModelPort{ false };
		bool noInputClamp{ false };
		bool disableResidencyPatch{ false };

		constexpr bool AnyDisabled() const noexcept
		{
			return disableHdrBootstrap || disableModelPort || noInputClamp || disableResidencyPatch;
		}
	};

	inline std::string FormatUpstreamParityLog(const UpstreamParityFlags& f)
	{
		std::string s = "upstream_parity ";
		s += "\"hdr_bootstrap\":"; s += (f.disableHdrBootstrap ? "false" : "true");
		s += ",\"model_port\":"; s += (f.disableModelPort ? "false" : "true");
		s += ",\"input_clamp\":"; s += (f.noInputClamp ? "false" : "true");
		s += ",\"residency_patch\":"; s += (f.disableResidencyPatch ? "false" : "true");
		return s;
	}

	inline bool NeedsHdrBootstrapReinit(uint32_t dxgiFormat, uint32_t maxFrames, bool alreadyBootstrapped,
	                                    bool disableHdrBootstrap = false) noexcept
	{
		return !disableHdrBootstrap && !alreadyBootstrapped && maxFrames > 1u && dxgiFormat == Dxgi::R10G10B10A2Unorm;
	}

	// Decides whether VulkanHost::PrepareDevice may enable opt-in VK_AMD_anti_lag on the game's VkDevice.
	// Requires: opt-in enabled, AMD GPU, extension offered, VkPhysicalDeviceAntiLagFeaturesAMD::antiLag == VK_TRUE,
	// single-GPU (not a multi-GPU VkDeviceGroupDeviceCreateInfo), and neither extension nor feature struct supplied by the game.
	inline bool CanEnableAmdAntiLag(bool optInEnabled, uint32_t vendorId, bool extOffered, bool featureSupported,
		uint32_t deviceGroupPhysicalCount, bool gameEnabledExt, bool gamePassedFeatureStruct) noexcept
	{
		return optInEnabled && vendorId == 0x1002u && extOffered && featureSupported &&
			deviceGroupPhysicalCount <= 1u && !gameEnabledExt && !gamePassedFeatureStruct;
	}

	// Decides whether VulkanHost should emit opt-in VK_AMD_anti_lag Present/Input markers.
	// OFF by default and automatically skipped if the game already enabled VK_AMD_anti_lag itself,
	// preventing dual-pacer stutter or hang conflicts.
	inline bool ShouldDispatchAmdAntiLag(
		bool optInEnabled, uint32_t vendorId, bool hasProc, bool gameAlreadyEnabled, bool abandoned) noexcept
	{
		return optInEnabled && vendorId == 0x1002u && hasProc && !gameAlreadyEnabled && !abandoned;
	}

	// Mesa's RADV takes whatever is submitted between two vkQueuePresentKHR for a frame, and does nothing at the PRESENT stage
	// (src/vulkan/runtime/vk_frame_pacer.h, src/amd/vulkan/radv_anti_lag.c, and the layer before Mesa 26.3 did the same). With generated
	// frames that is each of them, too, and the wait before the next input would go by times much shorter than the game's. So it rests then
	inline constexpr uint32_t kAntiLagDriverMesaRadv = 3u; // VK_DRIVER_ID_MESA_RADV
	inline bool AmdAntiLagRests(uint32_t driverId, uint32_t generatedCount) noexcept
	{
		return driverId == kAntiLagDriverMesaRadv && generatedCount > 0u;
	}

	// Gates VK_AMD_anti_lag Present/Input markers to registered swapchains owned by the Anti-Lag device
	// and strictly once to the real-frame present of an active MFG batch (skipping interpolated presents
	// and any extra presents arriving before the next batch begins).
	// Not every pause is told: OptiScaler turns DLSS-G off in Streamline when the game sends no new frame's data, as with a menu
	// open, and the network simply isn't called any more. The count of generated frames is the last batch's then. After as many
	// presents as another whole batch has, without a batch, nothing is generated, and each present is a real frame.
	inline bool IsRealFramePresentForAntiLag(
		bool swapchainMatchesDevice, uint32_t generatedCount, uint32_t presentsInBatchAfter) noexcept
	{
		if (!swapchainMatchesDevice)
			return false;
		if (generatedCount == 0u)
			return true;
		const uint32_t batch = generatedCount + 1u;
		return presentsInBatchAfter == batch || presentsInBatchAfter > 2u * batch;
	}

	// Combined depth/stencil image views cannot be sampled by our float sampler.
	// Callers must supply a single depth or color aspect (Vulkan bits 2 and 1).
	inline bool SampledAspect(uint32_t aspect) noexcept { return aspect == 1 || aspect == 2; }

	// The format of the motion vector copy: two 32-bit floats when the game's are, else two 16-bit ones
	inline uint32_t MotionFormat(uint32_t vkFormat) noexcept
	{
		return vkFormat == Vk::R32G32Sfloat || vkFormat == Vk::R32G32B32A32Sfloat ? Dxgi::R32G32Float : Dxgi::R16G16Float;
	}

	// Which of the three input copy shaders (VulkanInputCopy.h) copies the motion vectors: 1 rg16f, 2 rg32f. The depth
	// copy is 0, r32f
	inline uint32_t MotionCopyShader(uint32_t dxgiMotionFormat) noexcept
	{
		return dxgiMotionFormat == Dxgi::R32G32Float ? 2 : 1;
	}

	// ------------------------------------------------------------------------------------------ tensor cores

	namespace Detail
	{
		// ASCII, any case: the environment's words are never anything else
		inline bool SameWord(std::wstring_view value, std::wstring_view word) noexcept
		{
			if (value.size() != word.size())
				return false;

			for (size_t i = 0; i < value.size(); ++i)
			{
				wchar_t c = value[i];

				if (c >= L'A' && c <= L'Z')
					c = static_cast<wchar_t>(c - L'A' + L'a');

				if (c != word[i])
					return false;
			}

			return true;
		}

		// cmd's `set NAME=0 && ...` keeps the space before && in the value, so spaces and tabs around a word are dropped
		inline std::wstring_view TrimBlanks(std::wstring_view value) noexcept
		{
			while (!value.empty() && (value.front() == L' ' || value.front() == L'\t'))
				value.remove_prefix(1);
			while (!value.empty() && (value.back() == L' ' || value.back() == L'\t'))
				value.remove_suffix(1);
			return value;
		}
	} // namespace Detail

	// A switch of the environment turned off: 0, off or false in any case, blanks around it ignored. An empty value, or
	// any other word, is not
	inline bool IsOffWord(std::wstring_view value) noexcept
	{
		value = Detail::TrimBlanks(value);
		return Detail::SameWord(value, L"0") || Detail::SameWord(value, L"off") || Detail::SameWord(value, L"false");
	}

	// What VK_LOADER_LAYERS_DISABLE has to be for an instance without the layers that other programs put into each one (Vulkan loader 1.3.234 and later,
	// an older one doesn't look at it). What was turned off already stays so
	inline std::wstring WithoutImplicitLayers(std::wstring_view before)
	{
		constexpr std::wstring_view kImplicit = L"~implicit~";
		if (Detail::TrimBlanks(before).empty())
			return std::wstring(kImplicit);
		std::wstring all(before);
		if (all.find(kImplicit) == std::wstring::npos)
			all.append(L",").append(kImplicit);
		return all;
	}

	// A switch of the environment turned on: 1, on or true in any case, blanks around it ignored
	inline bool IsOnWord(std::wstring_view value) noexcept
	{
		value = Detail::TrimBlanks(value);
		return Detail::SameWord(value, L"1") || Detail::SameWord(value, L"on") || Detail::SameWord(value, L"true");
	}

	// XEFG_TENSOR_CORES_MASK, the layers the route may launch: a hexadecimal number (0x allowed) with a bit per layer of
	// the table, the lowest for the first. Empty, not hexadecimal or with a bit past the table is every layer (`all`), the
	// same reading MFG-Unlocker's XeFGTensorCoresMask has
	inline uint32_t ParseLayerMask(std::wstring_view value, uint32_t all) noexcept
	{
		while (!value.empty() && (value.front() == L' ' || value.front() == L'\t'))
			value.remove_prefix(1);

		while (!value.empty() && (value.back() == L' ' || value.back() == L'\t'))
			value.remove_suffix(1);

		if (value.size() > 2 && value[0] == L'0' && (value[1] == L'x' || value[1] == L'X'))
			value.remove_prefix(2);

		if (value.empty() || value.size() > 8)
			return all;

		uint64_t mask = 0;

		for (const wchar_t c : value)
		{
			uint32_t digit = 0;

			if (c >= L'0' && c <= L'9')
				digit = static_cast<uint32_t>(c - L'0');
			else if (c >= L'a' && c <= L'f')
				digit = static_cast<uint32_t>(c - L'a') + 10;
			else if (c >= L'A' && c <= L'F')
				digit = static_cast<uint32_t>(c - L'A') + 10;
			else
				return all;

			mask = mask * 16 + digit;
		}

		return mask <= all ? static_cast<uint32_t>(mask) : all;
	}

	// The tensor-core route replaces the int8 layers of the ported model, so it runs for the CUDA network path (and for
	// XMX (native), which the D3D12 route also treats as CUDA on a GPU without XeFG's own XMX network, as no Vulkan GPU
	// has it). Fallback (DP4a) runs XeFG's own model and XMX Port runs the layers as SPIR-V programs
	inline bool UseTensorCores(bool portModel, bool cudaPath, bool nativePath) noexcept
	{
		return portModel && (cudaPath || nativePath);
	}

	// The VK_KHR_cooperative_matrix route (AMD RDNA3/RDNA4 WMMA and Intel Arc/Battlemage XMX) replaces the int8 layers of
	// the ported MFG model when WMMA, XMX (native), or CUDA fallback is selected on a GPU where NVIDIA CUDA isn't active.
	// XMX Port intentionally stays on pure SPIR-V (no coopmat) so users have an in-menu escape hatch without env vars, and
	// Fallback (DP4a) keeps XeFG's stock model.
	inline bool UseCoopMatrix(bool portModel, bool /*xmxPortPath*/, bool xmxNativePath, bool cudaPath, bool wmmaPath = false) noexcept
	{
		return portModel && (xmxNativePath || cudaPath || wmmaPath);
	}

	// Increase placement alignment only for small suballocated Battlemage buffers.
	inline uint64_t SafeBufferAlignment(uint32_t vendorId, uint32_t deviceId, uint64_t size, uint64_t alignment) noexcept
	{
		if (vendorId != 0x8086 || size < 4096 || size > 65536 || alignment >= 4096)
			return alignment;
		switch (deviceId)
		{
		case 0xE202: case 0xE209: case 0xE20B: case 0xE20C: case 0xE20D:
		case 0xE210: case 0xE211: case 0xE212: case 0xE216:
		case 0xE220: case 0xE221: case 0xE222: case 0xE223:
			return 4096;
		default:
			return alignment;
		}
	}

	// Recommends coarse optical-flow pyramid budgeting at 4K+ (>= 3840x2160) to reclaim GPU headroom.
	inline bool ShouldUseCoarseFlow(uint32_t width, uint32_t height) noexcept
	{
		return static_cast<uint64_t>(width) * static_cast<uint64_t>(height) >= 3840ull * 2160ull;
	}

	// Identifies AMD RDNA 4 (gfx1200/gfx1201: RX 9070 XT / 9070 / 9060 XT, PCI DeviceID 0x7550..0x75FF), where 3rd-gen
	// Matrix Cores deliver 2048 INT8 ops/clock/CU (4x DP4a's 512 ops/clock/CU).
	// Whose card it is, by its driver (VkDriverId). What a layer or the driver says to games can be another: with D4R an RX 7900 GRE is an NVIDIA one
	// that has VK_NVX_binary_import too, and CUDA's kernels were tried on it (Valarck's v25). Its device id stays the made up one
	inline constexpr uint32_t DriverVendor(uint32_t driverId, uint32_t reported) noexcept
	{
		switch (driverId)
		{
		case 1u: // VK_DRIVER_ID_AMD_PROPRIETARY
		case 2u: // VK_DRIVER_ID_AMD_OPEN_SOURCE
		case 3u: // VK_DRIVER_ID_MESA_RADV
			return 0x1002u;
		case 5u: // VK_DRIVER_ID_INTEL_PROPRIETARY_WINDOWS
		case 6u: // VK_DRIVER_ID_INTEL_OPEN_SOURCE_MESA
			return 0x8086u;
		default:
			return reported;
		}
	}

	inline bool IsAmdRdna4Device(uint32_t vendorId, uint32_t deviceId, std::string_view deviceName = {}) noexcept
	{
		if (vendorId != 0x1002)
			return false;

		if (deviceId >= 0x7550 && deviceId <= 0x75FF)
			return true;

		return deviceName.find("RX 90") != std::string_view::npos ||
		       deviceName.find("RDNA 4") != std::string_view::npos ||
		       deviceName.find("gfx12") != std::string_view::npos;
	}

	// What a reason code of the cooperative-matrix route means, for the log and the menu
	inline std::string DescribeCoopMatrix(std::string_view reason)
	{
		struct Row
		{
			std::string_view code;
			std::string_view text;
		};

		static constexpr Row CoopMatrixRows[] = {
			{ "environment_off", "XEFG_COOP_MATRIX is off in the environment" },
			{ "no_port", "the ported MFG model couldn't be installed in libxess_fg.dll" },
			{ "already_attempted", "the cooperative-matrix route was already installed on this device" },
			{ "no_extensions", "the game's device has no VK_KHR_cooperative_matrix enabled" },
			{ "device_inputs", "the layer's device lacks what the cooperative-matrix route needs" },
			{ "instance_functions", "the Vulkan loader lacks vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR" },
			{ "device_functions", "the device lacks compute pipeline functions for cooperative matrices" },
			{ "no_int8_tile", "the GPU offers no subgroup SINT8 x SINT8 -> SINT32 cooperative matrix tile" },
			{ "no_s8_matrix_shape", "the GPU offers no subgroup SINT8 x SINT8 -> SINT32 cooperative matrix shape" },
			{ "emulated_coopmat_skipped", "the GPU reports emulated cooperative matrices (skipped to avoid VGPR spills)" },
			{ "no_subgroup_size_control", "the Vulkan device cannot enforce the required subgroup size (SIMD16) for Intel XMX cooperative matrices" },
			{ "intel_no_xmx_igpu", "this Intel integrated GPU has no XMX matrix engines (e.g. Meteor Lake / Arrow Lake-U/S); using DP4a instead" },
			{ "layout_create", "the cooperative-matrix descriptor or pipeline layout couldn't be created" },
			{ "shader_dir_missing", "the SPV_KHR_cooperative_matrix shaders aren't installed in xefg_mfg_programs\\vulkan\\coopmat" },
			{ "exception", "the cooperative-matrix route failed while installing" },
			{ "driver_fault", "the driver faulted while launching a cooperative-matrix shader, the route turned itself off" },
		};

		for (const auto& row : CoopMatrixRows)
		{
			if (row.code == reason)
				return std::string(row.text);
		}

		return std::string(reason);
	}

	// What a reason code of the tensor-core route means, for the log and the menu: why it isn't installed. The codes are
	// MFG-Unlocker's (xess/vulkan/xvk_tensor.cpp), except the two this dll gives itself. A code this doesn't know is
	// returned as it is
	inline std::string DescribeTensor(std::string_view reason)
	{
		struct Row
		{
			std::string_view code;
			std::string_view text;
		};

		static constexpr Row TensorRows[] = {
			{ "environment_off", "XEFG_TENSOR_CORES is off in the environment" },
			{ "no_port", "the ported MFG model couldn't be installed in libxess_fg.dll, and its int8 layers are what the route "
				"replaces" },
			{ "no_fatbin", "xefg_cuda_layers.fatbin isn't in xefg_mfg_programs, or can't be read" },
			{ "unvalidated_v0_combination", "the route was asked for a combination of options it hasn't been validated with" },
			{ "already_attempted", "the route was already installed on this device" },
			{ "no_extensions", "the game's device has no VK_NVX_binary_import and VK_NVX_image_view_handle: the driver doesn't "
				"offer them, or the device was created before this dll's hooks" },
			{ "device_inputs", "the layer's device lacks what the route needs" },
			{ "instance_functions", "the Vulkan loader lacks vkGetPhysicalDeviceProperties2" },
			{ "not_nvidia", "the GPU isn't an NVIDIA one" },
			{ "adapter_luid", "the driver gives no adapter LUID, so the CUDA device of the GPU can't be found" },
			{ "compute_capability_unknown", "the CUDA driver (nvcuda.dll) doesn't know this GPU, or can't tell it from another" },
			{ "architecture_unsupported", "the GPU isn't an RTX 20, 30, 40 or 50 series one (compute capability 7.5 RTX, 8.6, 8.9 "
				"or 12.0)" },
			{ "texturing_spec_old", "the driver's VK_NVX_binary_import or VK_NVX_image_view_handle is too old (versions 2 and 3 "
				"are needed)" },
			{ "device_functions", "the driver lacks the VK_NVX_binary_import functions" },
			{ "kernel_missing", "xefg_cuda_layers.fatbin lacks a kernel the route launches, it isn't the pinned build" },
			{ "module_bytes", "xefg_cuda_layers.fatbin is empty" },
			{ "module_create", "the driver couldn't import the kernels" },
			{ "module_create_fault", "the driver crashed importing the kernels" },
			{ "function_create", "the driver couldn't create a kernel function" },
			{ "function_create_fault", "the driver crashed creating a kernel function" },
			{ "exception", "the route failed while installing" },
			{ "driver_fault", "the driver crashed while launching a kernel, the route turned itself off" },
		};

		for (const auto& row : TensorRows)
		{
			if (row.code == reason)
				return std::string(row.text);
		}

		return std::string(reason);
	}

	// What a reason code of the runtime means, for the log and the menu. The codes are MFG-Unlocker's where they are its
	// own (a device that can't run XeMFG), the rest are this dll's. A code this doesn't know is returned as it is
	inline std::string Describe(std::string_view reason)
	{
		struct Row
		{
			std::string_view code;
			std::string_view text;
		};

		static constexpr Row Rows[] = {
			{ "not_initialized", "the game hasn't initialized NGX on a Vulkan device yet" },
			{ "pending", "the game's device is known, nothing was asked of it yet" },
			{ "hooks_off", "the Vulkan hooks are off (XEFG_VULKAN_HOOKS=0 or VulkanHooks=0 in OptiScaler.ini)" },
			{ "no_hooks", "this build has no Vulkan runtime, it was built without the Vulkan headers" },
			{ "hooks_failed", "the Vulkan hooks couldn't be installed (see the log)" },
			{ "no_loader", "vulkan-1.dll isn't loaded, the game isn't using Vulkan (yet)" },
			{ "device_not_prepared", "the game created its VkDevice before this dll's hooks were installed, or on a GPU the hooks "
				"refused (see the log); Vulkan features can only be added when the device is created" },
			{ "instance_api_version", "the game's Vulkan instance is older than 1.3 and the loader couldn't raise it" },
			{ "instance_unknown", "the game's VkInstance wasn't seen: it was created before this dll's hooks were installed" },
			{ "instance_functions", "the Vulkan loader lacks the functions the hooks need" },
			{ "device_api_version", "the GPU's driver doesn't offer Vulkan 1.3" },
			{ "subgroup_operations", "the GPU can't do subgroup arithmetic in compute shaders" },
			{ "device_features", "the GPU lacks timeline semaphores, synchronization2, maintenance4, shader integer dot product or "
				"extended storage image formats" },
			{ "push_descriptor", "the GPU lacks VK_KHR_push_descriptor" },
			{ "no_graphics_family", "the game's device has no graphics queue family" },
			{ "intel_adapter", "Intel GPUs aren't supported on Vulkan: XeFG's own network needs Intel's D3D12 driver path" },
			{ "device_functions", "the device lacks functions the runtime needs" },
			{ "feature_chain_unsupported", "a feature request needs editing behind an unknown pNext structure; the game keeps its original device request" },
			{ "prepare_exception", "the hooks failed while preparing the device" },
			{ "no_xefg", "no compatible libxess_fg.dll was found" },
			{ "no_vulkan_models", "the Vulkan models aren't installed or don't check out (xefg_mfg_programs\\vulkan)" },
			{ "xvk_device", "the D3D12-on-Vulkan layer couldn't be created on the game's device" },
			{ "copy_pipelines", "the input copy pipelines couldn't be created" },
		};

		for (const auto& row : Rows)
		{
			if (row.code == reason)
				return std::string(row.text);
		}

		// xefg_ carries what failed after it
		if (reason.starts_with("xefg_"))
			return "XeFG's internal entry points couldn't be used (" + std::string(reason.substr(5)) + ")";

		return std::string(reason);
	}

	// XEFG_VK_SWAPCHAIN_BUFFERS: target minimum swapchain image count for Multi-Frame Generation swapchains
	// (requested >= 6, e.g. Streamline's 6-buffer Vulkan swapchain). Raising 6 -> 8 allows 4x MFG (4 frames/batch)
	// to double-buffer cleanly (8 / 4 = 2) instead of hitting wrap-around phase stalls every alternating batch.
	// Empty or invalid falls back to defaultTarget (8); 0/off/false disables boosting; valid explicit values are 6..12.
	inline uint32_t ParseSwapchainBufferTarget(std::wstring_view value, uint32_t defaultTarget = 8u) noexcept
	{
		while (!value.empty() && (value.front() == L' ' || value.front() == L'\t'))
			value.remove_prefix(1);
		while (!value.empty() && (value.back() == L' ' || value.back() == L'\t'))
			value.remove_suffix(1);
		if (value.empty())
			return defaultTarget;
		if (IsOffWord(value))
			return 0u;
		uint32_t parsed = 0;
		for (const wchar_t c : value)
		{
			if (c < L'0' || c > L'9')
				return defaultTarget;
			parsed = parsed * 10u + static_cast<uint32_t>(c - L'0');
			if (parsed > 12u)
				return defaultTarget;
		}
		return (parsed >= 6u && parsed <= 12u) ? parsed : defaultTarget;
	}

	// Computes the safe boosted swapchain minImageCount within surface capabilities (capMax == 0 means unbounded).
	// Only boosts MFG-sized swapchains (requested >= 6) so non-FG or 2-3 buffer game swapchains stay untouched.
	inline uint32_t RecommendSwapchainImageCount(uint32_t requested, uint32_t capMin, uint32_t capMax,
		uint32_t targetMin = 8u) noexcept
	{
		if (targetMin < 6u || requested < 6u || requested >= targetMin)
			return requested;
		uint32_t desired = std::clamp<uint32_t>(targetMin, 6u, 12u);
		if (capMax > 0u && desired > capMax)
			desired = capMax;
		if (desired < capMin)
			desired = capMin;
		return desired > requested ? desired : requested;
	}

	// CPU-side Vulkan present pacer for recorded-mode Multi-Frame Generation (e.g. Streamline/OptiScaler on GPUs
	// without hardware flip metering and with V-Sync FIFO off).
	// Tracks real-frame batch cadence with a 5-sample median-filtered EMA (rejecting single-frame asset-streaming
	// hitches so they cannot inflate targetStepNs into a multi-frame stutter cascade), drains immediately after a
	// hitch, and bounds each present to its batch-relative slot deadline so timing debt never spills across batches.
	struct PresentPacer
	{
		static constexpr uint64_t MinBatchNs = 2'000'000ull;       // 2 ms (500 base FPS)
		static constexpr uint64_t MaxBatchNs = 250'000'000ull;     // 250 ms (4 base FPS)
		static constexpr uint64_t ActiveWindowNs = 250'000'000ull; // auto-disengage after 250 ms idle
		static constexpr uint64_t MaxWaitNs = 25'000'000ull;       // 25 ms hard safety cap per present
		static constexpr uint64_t TargetRatioNum = 92ull;          // 92% of nominal interval leaves scanout & jitter headroom
		static constexpr uint64_t TargetRatioDen = 100ull;
		static constexpr uint64_t HitchThresholdNum = 130ull;      // >30% over steady cadence = hitch spike, drain immediately
		static constexpr uint64_t HitchThresholdDen = 100ull;
		static constexpr uint32_t MedianWindow = 5u;

		uint64_t lastBatchNs = 0;
		uint64_t batchStartNs = 0;
		uint64_t batchPresentOriginNs = 0;
		uint64_t emaBatchNs = 0;
		uint64_t targetStepNs = 0;
		uint64_t lastPresentNs = 0;
		uint64_t activeUntilNs = 0;
		uint64_t recentDeltas[MedianWindow]{};
		uint32_t recentCount = 0;
		uint32_t recentWrite = 0;
		uint32_t generatedCount = 0;
		uint32_t presentsInBatch = 0;
		bool skipBatch = false;
		// Adaptive GPU-Bound Burst Release hysteresis (f5low-kit DriverPacing=2 / FlipBurst=1):
		// When sustained queue pressure lasts >= 2s, bypass CPU pacing completely until smooth headroom holds for >= 2s.
		static constexpr uint64_t BurstEngageNs = 2'000'000'000ull;
		static constexpr uint64_t BurstReleaseNs = 2'000'000'000ull;

		// Selective Source Cadence Alternation Smoothing for XeFG X3+ (RTX-Encore xefgSourcePacing):
		// Observes source intervals without limiting steady frames; only engages on persistent short/long
		// alternation (>= 4 consecutive sign flips > 15% swing) and caps adjustment to <= 4% above EMA.
		static constexpr uint32_t AltEngageStreak = 4u;
		static constexpr uint64_t AltSwingNum = 15ull;
		static constexpr uint64_t AltSwingDen = 100ull;
		static constexpr uint64_t AltMaxBudgetNum = 104ull;
		static constexpr uint64_t AltMaxBudgetDen = 100ull;
		static constexpr uint64_t SourceMaxWaitNum = 4ull;     // opt-in Vulkan MFG 3x+ source pacing cap: <= 4% of EMA
		static constexpr uint64_t SourceMaxWaitDen = 100ull;
		static constexpr uint64_t MaxSourceWaitNs = 2'500'000ull; // hard ceiling 2.5 ms per short frame

		// Auto VRR (Hz - 3) cap & Queue-Pressure Guard state
		uint32_t displayRefreshHz = 0;
		bool autoVrrEnabled = false;
		// Opt-in Vulkan-only MFG 3x+ source pacing (OFF by default; yields on V-Sync FIFO / hitches / steady cadence)
		bool sourcePacingEnabled = false;
		bool lastVsyncFifo = false;
		uint64_t lastSourceWaitNs = 0;
		uint64_t pendingSourceWaitNs = 0;
		uint32_t pressureStreak = 0;
		bool gpuBoundBurst = false;
		uint64_t burstEngageSinceNs = 0;
		uint64_t burstReleaseSinceNs = 0;
		uint64_t prevDeltaNs = 0;
		uint32_t slowShiftStreak = 0;
		uint32_t fastShiftStreak = 0;
		uint64_t fastShiftMaxNs = 0;
		int8_t lastSwingSign = 0;
		uint32_t altStreak = 0;
		bool alternationActive = false;

		void SetDisplayRefreshHz(uint32_t hz) noexcept
		{
			displayRefreshHz = hz;
		}

		void SetAutoVrrEnabled(bool enabled) noexcept
		{
			autoVrrEnabled = enabled;
		}

		void SetSourcePacingEnabled(bool enabled) noexcept
		{
			sourcePacingEnabled = enabled;
			if (!enabled)
				pendingSourceWaitNs = 0;
		}

		uint64_t PendingSourceWaitNs() const noexcept
		{
			return pendingSourceWaitNs;
		}

		uint64_t TakeSourceWaitNs() noexcept
		{
			const uint64_t waitNs = pendingSourceWaitNs;
			pendingSourceWaitNs = 0;
			return waitNs;
		}

		void Reset() noexcept
		{
			lastBatchNs = 0;
			batchStartNs = 0;
			batchPresentOriginNs = 0;
			emaBatchNs = 0;
			targetStepNs = 0;
			lastPresentNs = 0;
			activeUntilNs = 0;
			std::memset(recentDeltas, 0, sizeof(recentDeltas));
			recentCount = 0;
			recentWrite = 0;
			generatedCount = 0;
			presentsInBatch = 0;
			skipBatch = false;
			pressureStreak = 0;
			gpuBoundBurst = false;
			burstEngageSinceNs = 0;
			burstReleaseSinceNs = 0;
			prevDeltaNs = 0;
			slowShiftStreak = 0;
			fastShiftStreak = 0;
			fastShiftMaxNs = 0;
			lastSwingSign = 0;
			altStreak = 0;
			alternationActive = false;
			lastVsyncFifo = false;
			lastSourceWaitNs = 0;
			pendingSourceWaitNs = 0;
		}

		void OnPaused() noexcept
		{
			lastBatchNs = 0;
			batchStartNs = 0;
			batchPresentOriginNs = 0;
			targetStepNs = 0;
			activeUntilNs = 0;
			generatedCount = 0;
			presentsInBatch = 0;
			skipBatch = false;
			pressureStreak = 0;
			gpuBoundBurst = false;
			burstEngageSinceNs = 0;
			burstReleaseSinceNs = 0;
			prevDeltaNs = 0;
			slowShiftStreak = 0;
			fastShiftStreak = 0;
			fastShiftMaxNs = 0;
			lastSwingSign = 0;
			altStreak = 0;
			alternationActive = false;
			lastSourceWaitNs = 0;
			pendingSourceWaitNs = 0;
		}

		void OnBatchStart(uint64_t nowNs, uint32_t count) noexcept
		{
			count = ClampCount(count);
			const uint32_t prevTotal = generatedCount ? (generatedCount + 1u) : 0u;
			const uint32_t prevPresents = presentsInBatch;
			const bool prevIncomplete = lastBatchNs != 0 && targetStepNs != 0 && prevTotal != 0 && prevPresents < prevTotal;

			generatedCount = count;
			presentsInBatch = 0;
			batchStartNs = nowNs;
			batchPresentOriginNs = 0;
			activeUntilNs = nowNs + ActiveWindowNs;
			skipBatch = false;
			pendingSourceWaitNs = 0;
			const uint64_t prevSourceWait = lastSourceWaitNs;
			lastSourceWaitNs = 0;

			if (lastBatchNs != 0 && nowNs > lastBatchNs)
			{
				const uint64_t rawDelta = nowNs - lastBatchNs;
				const uint64_t delta = (prevSourceWait > 0 && rawDelta > prevSourceWait + MinBatchNs)
					? (rawDelta - prevSourceWait)
					: rawDelta;
				if (delta >= MinBatchNs && delta <= MaxBatchNs)
				{
					const bool aboveHitch = emaBatchNs != 0 &&
						delta * HitchThresholdDen > emaBatchNs * HitchThresholdNum;
					const bool belowFast = emaBatchNs != 0 &&
						delta * HitchThresholdNum < emaBatchNs * HitchThresholdDen;

					// Asymmetric regime-shift detection (f5low-fg ReadyInterval synergy):
					// - 1 slow frame > 1.3x EMA: treated as a transient hitch (drains without polluting median/EMA).
					// - 2 consecutive slow frames > 1.3x EMA: sustained FPS drop (e.g. 120 FPS menu -> 60 FPS play);
					//   immediately adopt min(prevDeltaNs, delta) so pacing never gets stuck permanently in isHitch.
					// - 3 consecutive fast frames < EMA / 1.3: sustained FPS rise; adopt max of the 3 so 1-2 frame
					//   post-stall catch-up bursts never shrink targetStepNs prematurely.
					bool sustainedSlowShift = false;
					bool sustainedFastShift = false;
					if (aboveHitch)
					{
						++slowShiftStreak;
						fastShiftStreak = 0;
						fastShiftMaxNs = 0;
						if (slowShiftStreak >= 2u && prevDeltaNs != 0)
							sustainedSlowShift = true;
					}
					else
					{
						slowShiftStreak = 0;
						if (belowFast)
						{
							++fastShiftStreak;
							fastShiftMaxNs = std::max(fastShiftMaxNs, delta);
							if (fastShiftStreak >= 3u)
								sustainedFastShift = true;
						}
						else
						{
							fastShiftStreak = 0;
							fastShiftMaxNs = 0;
						}
					}

					const bool isHitch = aboveHitch && !sustainedSlowShift;

					if (sustainedSlowShift)
					{
						const uint64_t shifted = std::min(prevDeltaNs, delta);
						emaBatchNs = shifted;
						for (uint32_t i = 0; i < MedianWindow; ++i)
							recentDeltas[i] = shifted;
						recentCount = MedianWindow;
						recentWrite = 0;
						slowShiftStreak = 0;
						pressureStreak = 0;
					}
					else if (sustainedFastShift)
					{
						const uint64_t shifted = fastShiftMaxNs;
						emaBatchNs = shifted;
						for (uint32_t i = 0; i < MedianWindow; ++i)
							recentDeltas[i] = shifted;
						recentCount = MedianWindow;
						recentWrite = 0;
						fastShiftStreak = 0;
						fastShiftMaxNs = 0;
					}
					else
					{
						// Post-Hitch Median Window Protection: never let a single hitch spike pollute recentDeltas
						// once steady cadence is established, so transient hitches cannot inflate medianDelta.
						if (!isHitch)
						{
							recentDeltas[recentWrite] = delta;
							recentWrite = (recentWrite + 1u) % MedianWindow;
							if (recentCount < MedianWindow)
								++recentCount;
						}

						// Small inline insertion sort (<= MedianWindow) avoids std::sort overhead on hot path.
						uint64_t sorted[MedianWindow]{};
						for (uint32_t i = 0; i < recentCount; ++i)
						{
							const uint64_t v = recentDeltas[i];
							uint32_t j = i;
							while (j > 0u && sorted[j - 1u] > v)
							{
								sorted[j] = sorted[j - 1u];
								--j;
							}
							sorted[j] = v;
						}
						// During bootstrap (first 2 samples), prefer the shorter observation so one slow startup
						// frame does not dominate the even-sized median.
						const uint64_t medianDelta = recentCount
							? sorted[recentCount < 3u ? 0u : (recentCount / 2u)]
							: delta;

						if (emaBatchNs == 0)
						{
							emaBatchNs = medianDelta;
						}
						else if (!isHitch)
						{
							if (medianDelta < emaBatchNs || medianDelta > emaBatchNs * 2ull || medianDelta * 2ull < emaBatchNs)
							{
								// Adapt quickly downward (higher FPS) or on large framerate shifts
								emaBatchNs = (emaBatchNs + medianDelta) / 2ull;
							}
							else
							{
								// Smooth 0.25 EMA on the median-filtered cadence
								emaBatchNs = (emaBatchNs * 3ull + medianDelta) / 4ull;
							}
						}
					}

					// Selective Source Cadence Alternation Smoothing (X3+ only: count >= 2).
					// Detects persistent short/long frame alternation and uses the pair-average (capped at +4%)
					// so generated frames keep even spacing; stays completely idle on steady frames or X2.
					uint64_t effectiveBatchNs = emaBatchNs;
					if (count >= 2u && !isHitch && prevDeltaNs != 0 && emaBatchNs != 0)
					{
						const uint64_t diff = (delta > prevDeltaNs) ? (delta - prevDeltaNs) : (prevDeltaNs - delta);
						const int8_t sign = (delta > prevDeltaNs) ? 1 : ((delta < prevDeltaNs) ? -1 : 0);
						if (sign != 0 && diff * AltSwingDen >= emaBatchNs * AltSwingNum && (lastSwingSign == 0 || sign == -lastSwingSign))
						{
							if (altStreak < 16u)
								++altStreak;
							lastSwingSign = sign;
						}
						else
						{
							altStreak = (altStreak > 0u) ? (altStreak - 1u) : 0u;
							if (altStreak == 0u)
								lastSwingSign = 0;
						}
						alternationActive = (altStreak >= AltEngageStreak);
						if (alternationActive)
						{
							const uint64_t pairAvgNs = (prevDeltaNs + delta) / 2ull;
							const uint64_t maxBudgetNs = (emaBatchNs * AltMaxBudgetNum) / AltMaxBudgetDen;
							if (pairAvgNs > effectiveBatchNs)
								effectiveBatchNs = std::min(pairAvgNs, maxBudgetNs);
						}
					}
					else
					{
						altStreak = 0;
						lastSwingSign = 0;
						alternationActive = false;
					}
					prevDeltaNs = delta;

					const uint64_t totalFrames = static_cast<uint64_t>(count) + 1ull;
					targetStepNs = (effectiveBatchNs * TargetRatioNum) / (totalFrames * TargetRatioDen);

					// Auto VRR (Hz - 3) floor: keep generated presents inside the display's VRR window
					if (autoVrrEnabled && displayRefreshHz >= 48u)
					{
						const uint64_t vrrMinStepNs = 1'000'000'000ull / static_cast<uint64_t>(displayRefreshHz - 3u);
						if (targetStepNs < vrrMinStepNs)
							targetStepNs = std::min(vrrMinStepNs, MaxWaitNs);
					}

					// Queue-Pressure Guard + Adaptive GPU-Bound Burst Release hysteresis (2s engage / 2s release):
					// At 4x-6x MFG (prevTotal = 4..6), the render thread routinely pipelines 1-2 frames ahead of the
					// present thread; only treat incomplete batches as queue pressure when <50% of presents completed.
					const bool prevSevereIncomplete = prevIncomplete && (prevPresents * 2u < prevTotal);
					const bool queuePressure = prevSevereIncomplete || (emaBatchNs != 0 && delta * 100ull > emaBatchNs * 135ull);
					if (queuePressure)
					{
						if (pressureStreak < 8u)
							++pressureStreak;
						burstReleaseSinceNs = 0;
						if (!gpuBoundBurst)
						{
							if (burstEngageSinceNs == 0)
								burstEngageSinceNs = nowNs;
							else if (nowNs >= burstEngageSinceNs + BurstEngageNs)
								gpuBoundBurst = true;
						}
					}
					else
					{
						if (pressureStreak > 0u)
							--pressureStreak;
						burstEngageSinceNs = 0;
						if (gpuBoundBurst)
						{
							if (burstReleaseSinceNs == 0)
								burstReleaseSinceNs = nowNs;
							else if (nowNs >= burstReleaseSinceNs + BurstReleaseNs)
							{
								gpuBoundBurst = false;
								burstReleaseSinceNs = 0;
							}
						}
					}

					// On a hitch spike, sustained queue pressure, or active GPU-bound burst release, drain without CPU sleep
					if (isHitch || pressureStreak >= 2u || gpuBoundBurst)
					{
						lastPresentNs = 0;
						skipBatch = true;
					}
					else if (prevSevereIncomplete)
					{
						lastPresentNs = 0;
					}

					// Opt-in Vulkan-only MFG 3x+ source pacing: pad ONLY the short half of a persistent
					// alternating pair within the <= 4% FPS-loss budget and 2.5 ms ceiling.
					if (sourcePacingEnabled && !lastVsyncFifo && count >= 2u && alternationActive &&
						!isHitch && pressureStreak < 2u && !gpuBoundBurst && emaBatchNs != 0 && delta < effectiveBatchNs)
					{
						const uint64_t deficitNs = effectiveBatchNs - delta;
						const uint64_t budgetNs = (emaBatchNs * SourceMaxWaitNum) / SourceMaxWaitDen;
						uint64_t srcWait = std::min(deficitNs, budgetNs);
						if (srcWait > MaxSourceWaitNs)
							srcWait = MaxSourceWaitNs;
						pendingSourceWaitNs = srcWait;
						lastSourceWaitNs = srcWait;
						batchStartNs = nowNs + srcWait;
						activeUntilNs = batchStartNs + ActiveWindowNs;
					}
				}
				else
				{
					// Long hitch or pause: reset cadence state until two valid batches arrive
					emaBatchNs = 0;
					targetStepNs = 0;
					lastPresentNs = 0;
					recentCount = 0;
					recentWrite = 0;
					prevDeltaNs = 0;
					slowShiftStreak = 0;
					fastShiftStreak = 0;
					fastShiftMaxNs = 0;
					lastSwingSign = 0;
					altStreak = 0;
					alternationActive = false;
				}
			}

			if (lastPresentNs > nowNs)
				lastPresentNs = nowNs;

			lastBatchNs = nowNs;
		}

		// Returns nanoseconds to wait before calling vkQueuePresentKHR and advances lastPresentNs to the target time.
		uint64_t ComputePresentWaitNs(uint64_t nowNs, bool vsyncFifo) noexcept
		{
			lastVsyncFifo = vsyncFifo;
			if (vsyncFifo)
			{
				lastPresentNs = nowNs;
				return 0;
			}

			if (skipBatch || generatedCount == 0 || targetStepNs == 0 || nowNs > activeUntilNs)
			{
				if (skipBatch && generatedCount > 0 && nowNs <= activeUntilNs)
					++presentsInBatch;
				lastPresentNs = nowNs;
				return 0;
			}

			// Guard against runaway pacing if a menu/overlay presents without new FG batches
			if (presentsInBatch >= generatedCount + 2u)
			{
				lastPresentNs = nowNs;
				return 0;
			}

			// Stale-present cancellation (NSS-OFG): if the batch has already exceeded a full real-frame interval,
			// drain remaining generated presents immediately so stale waits never add input latency.
			if (batchStartNs != 0 && emaBatchNs != 0 && nowNs > batchStartNs + emaBatchNs)
			{
				skipBatch = true;
				++presentsInBatch;
				lastPresentNs = nowNs;
				return 0;
			}

			const uint32_t slotIndex = presentsInBatch++;
			if (slotIndex == 0)
				batchPresentOriginNs = nowNs;

			if (lastPresentNs == 0 || nowNs <= lastPresentNs)
			{
				lastPresentNs = nowNs;
				return 0;
			}

			// Anchor slot deadlines to when the batch's first present actually starts (batchPresentOriginNs) rather than
			// render-thread batchStartNs, preventing 4x-6x bursts when GPU work delays G1 relative to OnBatchStart.
			// v17r13 (Magpie FramePresentationClock): allow mild phase catch-up up to 10%, but never compress the
			// next present interval below 90% of targetStepNs (prevents catch-up bursts after minor stalls).
			uint64_t desiredNs = lastPresentNs + targetStepNs;
			const uint64_t originNs = batchPresentOriginNs ? batchPresentOriginNs : batchStartNs;
			if (originNs != 0 && slotIndex > 0)
			{
				const uint64_t slotDeadlineNs = originNs + static_cast<uint64_t>(slotIndex) * targetStepNs;
				if (desiredNs > slotDeadlineNs)
					desiredNs = slotDeadlineNs;
			}
			const uint64_t minSpacingNs = (targetStepNs * 9ull) / 10ull;
			if (desiredNs < lastPresentNs + minSpacingNs)
				desiredNs = lastPresentNs + minSpacingNs;

			if (nowNs >= desiredNs)
			{
				// On time or late: present immediately, never accumulate timing debt
				lastPresentNs = nowNs;
				return 0;
			}

			uint64_t waitNs = desiredNs - nowNs;
			const uint64_t capNs = std::min(targetStepNs, MaxWaitNs);
			if (waitNs > capNs)
				waitNs = capNs;

			lastPresentNs = nowNs + waitNs;
			return waitNs;
		}
	};

	// D3D12->Vulkan WMMA context-init failure backoff policy.
	// Retries at most 3 times with a 10-second cooldown for identical context settings; retries immediately when
	// settings change (e.g. resolution/format/model switch).
	constexpr bool CanRetryFailedWmmaContext(uint32_t failCount, uint64_t elapsedMs, bool sameSettings) noexcept
	{
		if (!sameSettings)
			return true;
		return failCount < 3u && elapsedMs >= 10'000ull;
	}

	// ResetContext() clears failed-init backoff only when tearing down a previously working WMMA context.
	// Menu open/close cycles in games like Forza Horizon 6 call ResetContext() repeatedly even while WMMA is
	// already in failed/backoff state; preserving the backoff prevents repeated failed init storms.
	constexpr bool ShouldResetWmmaFailedState(bool hadLiveContext) noexcept
	{
		return hadLiveContext;
	}

	// Validates a standalone SPIR-V binary blob (magic 0x07230203, 4-byte word-aligned, >= 5 header words, <= 1 MiB).
	constexpr bool IsValidSpirvBlob(size_t byteSize, uint32_t firstWord) noexcept
	{
		return byteSize >= 20u && byteSize <= (1024u * 1024u) && (byteSize % 4u) == 0u && firstWord == 0x07230203u;
	}

	// Zero-overhead rolling VRAM drift diagnostic (reuses existing VRAM guard polls).
	// Skips 120 warmup real frames (startup outputs/HUD/PSOs), logs one baseline snapshot at the first
	// 240-real-frame window, and warns only on 3 consecutive rising windows exceeding budget-relative thresholds.
	struct VramDriftReport
	{
		bool ready = false;
		bool warn = false;
		uint32_t baselineMiB = 0;
		uint32_t currentMiB = 0;
		int32_t deltaMiB = 0;
		uint32_t windowIndex = 0;
		uint32_t risingStreak = 0;
	};

	struct VramDriftTracker
	{
		static constexpr uint32_t kWarmupFrames = 120u;
		static constexpr uint32_t kWindowFrames = 240u;
		static constexpr uint32_t kWarnConsecutiveWindows = 3u;
		static constexpr uint32_t kSlowLeakCheckInterval = 10u;
		static constexpr uint32_t kSlowMinRisingWindows = 3u;
		static constexpr int32_t kSlowStepMinMiB = 16;
		static constexpr uint32_t kWarnCooldownWindows = 10u;

		uint32_t warmupFrames = 0;
		uint32_t baselineMiB = 0;
		uint32_t prevWindowMiB = 0;
		uint32_t lastSlowCheckMiB = 0;
		uint32_t windowFrames = 0;
		uint32_t windowIndex = 0;
		uint32_t risingStreak = 0;
		uint32_t slowRisingWindows = 0;
		uint32_t slowRisingStreak = 0;
		uint32_t warnCooldown = 0;
		bool baselineLogged = false;

		void Reset() noexcept
		{
			warmupFrames = 0;
			baselineMiB = 0;
			prevWindowMiB = 0;
			lastSlowCheckMiB = 0;
			windowFrames = 0;
			windowIndex = 0;
			risingStreak = 0;
			slowRisingWindows = 0;
			slowRisingStreak = 0;
			warnCooldown = 0;
			baselineLogged = false;
		}

		VramDriftReport Sample(uint32_t usageMiB, uint32_t budgetMiB, uint32_t realFramesStep = 8u) noexcept
		{
			VramDriftReport out{};
			if (usageMiB == 0u)
				return out;
			const uint32_t step = (realFramesStep > 0u) ? realFramesStep : 1u;
			if (warmupFrames < kWarmupFrames)
			{
				warmupFrames += step;
				return out;
			}
			if (baselineMiB == 0u)
			{
				baselineMiB = usageMiB;
				prevWindowMiB = usageMiB;
				lastSlowCheckMiB = usageMiB;
				windowFrames = 0u;
				return out;
			}
			windowFrames += step;
			if (windowFrames < kWindowFrames)
				return out;

			windowFrames = 0u;
			++windowIndex;
			const int32_t windowDelta = static_cast<int32_t>(usageMiB) - static_cast<int32_t>(prevWindowMiB);
			const int32_t totalDelta = static_cast<int32_t>(usageMiB) - static_cast<int32_t>(baselineMiB);
			prevWindowMiB = usageMiB;

			const int32_t stepMinMiB = static_cast<int32_t>(std::max<uint32_t>(64u, budgetMiB / 128u));
			const int32_t totalMinMiB = static_cast<int32_t>(std::max<uint32_t>(256u, budgetMiB / 32u));
			if (windowDelta >= stepMinMiB)
				++risingStreak;
			else
				risingStreak = 0u;

			if (windowDelta >= kSlowStepMinMiB)
			{
				++slowRisingWindows;
				++slowRisingStreak;
			}
			else
			{
				slowRisingStreak = 0u;
			}

			if (warnCooldown > 0u)
				--warnCooldown;

			const bool isSlowBoundary = (windowIndex % kSlowLeakCheckInterval) == 0u;
			const int32_t slowDelta = static_cast<int32_t>(usageMiB) - static_cast<int32_t>(lastSlowCheckMiB);
			const uint32_t slowRising = slowRisingWindows;
			if (isSlowBoundary)
			{
				lastSlowCheckMiB = usageMiB;
				slowRisingWindows = 0u;
			}
			const bool fastLeak = risingStreak >= kWarnConsecutiveWindows && totalDelta >= totalMinMiB;
			// Require consecutive rising windows (slowRisingStreak > 0 and >= kSlowMinRisingWindows)
			// so a one-time scene load that later stabilizes never emits a false leak warning.
			const bool slowLeak = isSlowBoundary && totalDelta >= totalMinMiB && slowDelta >= stepMinMiB &&
			                      slowRising >= kSlowMinRisingWindows && slowRisingStreak >= kSlowMinRisingWindows;
			const uint32_t effectiveStreak = fastLeak ? risingStreak : slowRisingStreak;
			if ((fastLeak || slowLeak) && effectiveStreak > 0u && warnCooldown == 0u)
			{
				out.ready = true;
				out.warn = true;
				out.baselineMiB = baselineMiB;
				out.currentMiB = usageMiB;
				out.deltaMiB = totalDelta;
				out.windowIndex = windowIndex;
				out.risingStreak = effectiveStreak;
				baselineLogged = true;
				risingStreak = 0u;
				slowRisingStreak = 0u;
				warnCooldown = kWarnCooldownWindows;
				return out;
			}

			if (!baselineLogged)
			{
				baselineLogged = true;
				out.ready = true;
				out.warn = false;
				out.baselineMiB = baselineMiB;
				out.currentMiB = usageMiB;
				out.deltaMiB = totalDelta;
				out.windowIndex = windowIndex;
				out.risingStreak = risingStreak;
			}
			return out;
		}
	};

	// Adaptive CPU wait cap for the D3D12->Vulkan WMMA bridge: clamp(1.5 * realFrameEma, 8 ms, 50 ms).
	// Avoids WMMA<->DXIL flip-flopping at 30-50 native FPS while still bounding stalls below 50 ms.
	inline constexpr uint64_t kWmmaDefaultWaitTimeoutNs = 25'000'000ull;
	inline constexpr uint64_t kWmmaMinWaitTimeoutNs = 8'000'000ull;
	inline constexpr uint64_t kWmmaMaxWaitTimeoutNs = 50'000'000ull;
	inline constexpr uint32_t kVramClampReclaimFrames = 24u;

	constexpr uint64_t WmmaAdaptiveWaitTimeoutNs(uint64_t emaRealFrameUs) noexcept
	{
		if (emaRealFrameUs == 0u)
			return kWmmaDefaultWaitTimeoutNs;
		const uint64_t targetNs = emaRealFrameUs * 1500ull; // 1.5x real frame time in ns
		return std::clamp<uint64_t>(targetNs, kWmmaMinWaitTimeoutNs, kWmmaMaxWaitTimeoutNs);
	}

	constexpr bool ShouldReclaimClampedOutputs(bool vramClamped, uint32_t clampHoldFrames) noexcept
	{
		return vramClamped && clampHoldFrames >= kVramClampReclaimFrames;
	}

	// Shared Adaptive VRAM Guard state machine for both D3D12 (FrameGenerator) and Vulkan (VulkanRuntime).
	// Scales margins with GPU budget (8 GB vs 16 GB vs 24 GB), steps down gradually, and enforces hysteresis +
	// 10s dwell across the 1 <-> 2 generated-frame boundary (which triggers a ~112 ms XeFG pipeline rebuild).
	struct VramGuardState
	{
		enum class Transition : uint8_t { None, Engaged, Easing, Released };

		static constexpr uint64_t kMiB = 1024ull * 1024ull;
		static constexpr uint64_t kReleaseDwellMs = 3'000ull;
		static constexpr uint64_t kCrossOneToTwoDwellMs = 10'000ull;

		bool active = false;
		uint32_t stepDown = 0;
		uint32_t tightStreak = 0;
		bool releasePending = false;
		uint64_t releaseSinceMs = 0;

		void Reset() noexcept
		{
			active = false;
			stepDown = 0;
			tightStreak = 0;
			releasePending = false;
			releaseSinceMs = 0;
		}

		static constexpr uint32_t EffectiveForStep(uint32_t requestedCount, uint32_t step) noexcept
		{
			if (requestedCount <= 1u || step == 0u)
				return requestedCount;
			return requestedCount > step ? (requestedCount - step) : 1u;
		}

		uint32_t EffectiveCount(uint32_t requestedCount) const noexcept
		{
			return EffectiveForStep(requestedCount, active ? stepDown : 0u);
		}

		static constexpr uint64_t CriticalMarginBytes(uint64_t budgetBytes) noexcept
		{
			return std::clamp<uint64_t>((budgetBytes * 3ull) / 200ull, 100ull * kMiB, 384ull * kMiB);
		}

		static constexpr uint64_t SafetyMarginBytes(uint64_t budgetBytes) noexcept
		{
			return std::clamp<uint64_t>((budgetBytes * 3ull) / 100ull, 200ull * kMiB, 768ull * kMiB);
		}

		static constexpr uint64_t ReleaseMarginBytes(uint64_t budgetBytes) noexcept
		{
			return std::clamp<uint64_t>((budgetBytes * 6ull) / 100ull, 400ull * kMiB, 1536ull * kMiB);
		}

		// movedOff: Windows has moved some of the game's memory off the card. Direct3D's usage still counts that, and its budget promises more than there is
		// (found by LarpSandwich Native, residency.rs), so there may be less room than the two say. By itself it means little: Windows leaves some there
		// with gigabytes to spare
		Transition Update(uint64_t usageBytes, uint64_t budgetBytes, uint32_t requestedCount, uint64_t nowMs, bool movedOff = false) noexcept
		{
			if (budgetBytes == 0u)
				return Transition::None;

			const uint64_t criticalMargin = CriticalMarginBytes(budgetBytes);
			const uint64_t safetyMargin = SafetyMarginBytes(budgetBytes);
			const uint64_t releaseMargin = ReleaseMarginBytes(budgetBytes);

			const bool critical = budgetBytes > criticalMargin && usageBytes + criticalMargin >= budgetBytes;
			const bool comfortable = budgetBytes > releaseMargin && usageBytes + releaseMargin < budgetBytes;
			const bool tight = budgetBytes > safetyMargin && (usageBytes + safetyMargin >= budgetBytes || (movedOff && !comfortable));
			const uint32_t curEffective = EffectiveCount(requestedCount);

			if (critical || tight)
			{
				releasePending = false;
				const uint32_t nextStep = critical ? 4u : std::min<uint32_t>(stepDown + 1u, 4u);
				const uint32_t nextEffective = EffectiveForStep(requestedCount, nextStep);
				const bool crossesTwoToOne = !critical && curEffective >= 2u && nextEffective == 1u;
				if (crossesTwoToOne && ++tightStreak < 2u)
					return Transition::None;
				tightStreak = 0u;
				if (!active || nextStep != stepDown)
				{
					active = true;
					stepDown = nextStep;
					return Transition::Engaged;
				}
				return Transition::None;
			}
			if (active && comfortable)
			{
				tightStreak = 0u;
				const uint32_t nextStep = (stepDown > 1u) ? (stepDown - 1u) : 0u;
				const uint32_t nextEffective = EffectiveForStep(requestedCount, nextStep);
				const uint64_t requiredDwell = (curEffective == 1u && nextEffective >= 2u) ? kCrossOneToTwoDwellMs : kReleaseDwellMs;
				if (!releasePending)
				{
					releasePending = true;
					releaseSinceMs = nowMs;
				}
				else if (nowMs >= releaseSinceMs && (nowMs - releaseSinceMs) >= requiredDwell)
				{
					releasePending = false;
					if (stepDown > 1u)
					{
						--stepDown;
						return Transition::Easing;
					}
					active = false;
					stepDown = 0u;
					return Transition::Released;
				}
				return Transition::None;
			}
			tightStreak = 0u;
			releasePending = false;
			return Transition::None;
		}
	};

	// Windows promises a program less of the card while its window isn't in front: on a card of 8 GB 6.3 in place of 7.1 GB, with all of it free and nothing
	// moved off (measured by Tequila, limit.rs). A game that is looked at on one screen while something is clicked on the other would lose generated
	// frames for that. So what was promised in front goes on counting, unless Windows has moved something off the card, or promises so much less that
	// somebody else must need it
	struct FrontBudget
	{
		static constexpr uint64_t kLeastShare = 85u; // percent of what it was in front. The two that were measured are 87 and 90

		uint64_t inFront = 0u;

		uint64_t Of(uint64_t budgetBytes, bool front, bool movedOff) noexcept
		{
			if (front)
				inFront = budgetBytes;
			else if (movedOff || budgetBytes < inFront / 100u * kLeastShare)
				inFront = 0u; // until it is in front again
			return std::max(budgetBytes, inFront);
		}
	};

	// Matches known GPU Vulkan ICD DLL basenames (case-insensitive ASCII) so the internal D3D12->Vulkan WMMA bridge
	// only resolves direct ICD device procs when a probe confirms the VkDevice is not wrapped by a Vulkan layer.
	inline bool IsKnownVulkanIcdName(std::wstring_view path) noexcept
	{
		if (path.empty())
			return false;
		const size_t slash = path.find_last_of(L"\\/");
		const std::wstring_view leaf = (slash == std::wstring_view::npos) ? path : path.substr(slash + 1);
		auto eqAsciiNoCase = [](std::wstring_view a, std::wstring_view b) noexcept -> bool {
			if (a.size() != b.size())
				return false;
			for (size_t i = 0; i < a.size(); ++i)
			{
				wchar_t ca = a[i];
				wchar_t cb = b[i];
				if (ca >= L'A' && ca <= L'Z') ca = static_cast<wchar_t>(ca - L'A' + L'a');
				if (cb >= L'A' && cb <= L'Z') cb = static_cast<wchar_t>(cb - L'A' + L'a');
				if (ca != cb)
					return false;
			}
			return true;
		};
		return eqAsciiNoCase(leaf, L"nvoglv64.dll") ||
		       eqAsciiNoCase(leaf, L"amdvlk64.dll") ||
		       eqAsciiNoCase(leaf, L"igvk64.dll") ||
		       eqAsciiNoCase(leaf, L"xe_vk64.dll") ||
		       eqAsciiNoCase(leaf, L"igxelpicd64.dll") ||
		       eqAsciiNoCase(leaf, L"winevulkan.dll");
	}

	// Device procs safe to resolve directly from the verified GPU ICD on the private D3D12->Vulkan WMMA bridge
	// (bypassing third-party vulkan-1.dll Detours hooks such as OptiScaler's CommandBufferStateTracker).
	// Keep vkDestroyDevice on the loader path so any hook that tracked vkCreateDevice cleans up cleanly.
	inline bool ShouldBypassWmmaDeviceProc(std::string_view procName) noexcept
	{
		return !procName.empty() && procName != "vkDestroyDevice";
	}

	// Pure decision inputs for DirectIcdResolver::Init so handle-wrapping layer checks and module checks
	// can be unit-tested on Linux without a live Windows Vulkan ICD.
	struct DirectIcdInitProbe
	{
		bool allowBypass = false;
		const void* loaderProbeFn = nullptr;
		const void* probeModule = nullptr;
		std::wstring_view probeModulePath{};
		const void* icdGdpaFn = nullptr;
		const void* icdGdpaModule = nullptr;
		const void* icdProbeFn = nullptr;
	};

	inline bool ShouldEnableDirectIcdBypass(const DirectIcdInitProbe& probe) noexcept
	{
		if (!probe.allowBypass || !probe.loaderProbeFn || !probe.probeModule)
			return false;
		if (!IsKnownVulkanIcdName(probe.probeModulePath))
			return false;
		if (!probe.icdGdpaFn || probe.icdGdpaModule != probe.probeModule)
			return false;
		// Exact pointer identity on vkGetImageMemoryRequirements confirms no handle-wrapping Vulkan layer sits in between.
		return probe.icdProbeFn == probe.loaderProbeFn;
	}

	inline bool ShouldUseDirectIcdProc(
		std::string_view procName,
		const void* loaderFn,
		const void* loaderFnModule,
		const void* directFn,
		const void* directFnModule,
		const void* icdModule) noexcept
	{
		if (!icdModule || !ShouldBypassWmmaDeviceProc(procName))
			return false;
		if (loaderFn && loaderFnModule == icdModule)
			return false;
		return directFn != nullptr && directFnModule == icdModule;
	}

	// Converts two Vulkan GPU timestamps into milliseconds, handling counter wrap-around for validBits in [1, 64].
	// Returns -1.0f if inputs are invalid or the measured delta exceeds 1000 ms (e.g. counter discontinuity).
	inline float ComputeGpuTimestampMs(
		uint64_t startTicks,
		uint64_t endTicks,
		uint32_t timestampValidBits,
		float timestampPeriodNs) noexcept
	{
		if (timestampValidBits == 0u || timestampValidBits > 64u || !(timestampPeriodNs > 0.0f))
			return -1.0f;
		const uint64_t mask = (timestampValidBits == 64u) ? ~0ull : ((1ull << timestampValidBits) - 1ull);
		const uint64_t deltaTicks = (endTicks - startTicks) & mask;
		const double ms = static_cast<double>(deltaTicks) * static_cast<double>(timestampPeriodNs) * 1e-6;
		if (!(ms >= 0.0) || ms > 1000.0)
			return -1.0f;
		return static_cast<float>(ms);
	}

	// Native D3D12 wmma_gpu_bench (v17r38): one real frame's XeFG::Execute calls (one per generated frame on the
	// D3D12 route) are each bracketed by two timestamps and resolved into a readback ring slot. When the slot comes
	// round again (kSlots batches later) its spans are summed into one batch time. Returns -1.0f when the slot is
	// incomplete (pairs != genFrames), unresolved (zero / non-increasing pair), stale (same last end tick as the
	// previous read of this slot) or implausible (> 1000 ms). ticksPerSecond is the queue's GetTimestampFrequency().
	inline float SumNativeExecBenchSlotMs(
		const uint64_t* pairs, uint32_t recordedPairs, uint32_t genFrames, uint64_t lastConsumedEnd,
		uint64_t ticksPerSecond) noexcept
	{
		if (!pairs || recordedPairs == 0u || recordedPairs != genFrames || ticksPerSecond == 0u)
			return -1.0f;
		// Pairs run in submission order, so each pair must start after the previous one ended; a pair left over
		// from an older batch (resolve not yet landed) breaks that order and drops the whole slot.
		uint64_t ticks = 0;
		uint64_t prevEnd = 0;
		for (uint32_t i = 0; i < recordedPairs; ++i)
		{
			const uint64_t a = pairs[2u * i];
			const uint64_t b = pairs[2u * i + 1u];
			if (a == 0u || b <= a || a < prevEnd)
				return -1.0f;
			ticks += b - a;
			prevEnd = b;
		}
		if (pairs[2u * recordedPairs - 1u] == lastConsumedEnd)
			return -1.0f;
		const double ms = static_cast<double>(ticks) * 1000.0 / static_cast<double>(ticksPerSecond);
		if (!(ms >= 0.0) || ms > 1000.0)
			return -1.0f;
		return static_cast<float>(ms);
	}

	struct GpuBenchReport
	{
		bool ready = false;
		uint32_t batches = 0;
		uint32_t genFrames = 0;
		float batchAvgMs = 0.0f;
		float batchP50Ms = 0.0f;
		float batchP95Ms = 0.0f;
		float batchMinMs = 0.0f;
		float batchMaxMs = 0.0f;
		float perGenFrameAvgMs = 0.0f;
	};

	// Fixed-capacity rolling GPU timestamp aggregator for in-game WMMA benchmarking (zero heap allocations).
	// Emits an early report after kFirstReportBatches (60) so short test runs capture real numbers, then every kReportBatches (300).
	struct GpuBenchWindow
	{
		static constexpr uint32_t kFirstReportBatches = 60u;
		static constexpr uint32_t kReportBatches = 300u;

		std::array<float, kReportBatches> samples{};
		uint32_t count = 0;
		uint64_t totalGenFrames = 0;
		uint32_t lastGenFrames = 1;
		bool reportedFirst = false;

		void Reset() noexcept
		{
			count = 0;
			totalGenFrames = 0;
			lastGenFrames = 1;
			reportedFirst = false;
		}

		GpuBenchReport Sample(float batchMs, uint32_t genFrames) noexcept
		{
			GpuBenchReport rep{};
			if (!(batchMs >= 0.0f) || batchMs > 1000.0f || genFrames == 0u)
				return rep;

			if (count < kReportBatches)
				samples[count++] = batchMs;
			totalGenFrames += genFrames;
			lastGenFrames = genFrames;

			const uint32_t target = reportedFirst ? kReportBatches : kFirstReportBatches;
			if (count < target)
				return rep;

			std::array<float, kReportBatches> sorted{};
			double sum = 0.0;
			for (uint32_t i = 0; i < count; ++i)
			{
				sorted[i] = samples[i];
				sum += static_cast<double>(samples[i]);
			}
			std::sort(sorted.begin(), sorted.begin() + count);

			rep.ready = true;
			rep.batches = count;
			rep.genFrames = lastGenFrames;
			rep.batchAvgMs = static_cast<float>(sum / static_cast<double>(count));
			rep.batchMinMs = sorted[0];
			rep.batchMaxMs = sorted[count - 1u];
			rep.batchP50Ms = sorted[(count - 1u) / 2u];
			rep.batchP95Ms = sorted[((count - 1u) * 95u) / 100u];
			rep.perGenFrameAvgMs = (totalGenFrames > 0u)
				? static_cast<float>(sum / static_cast<double>(totalGenFrames))
				: rep.batchAvgMs;

			count = 0;
			totalGenFrames = 0;
			reportedFirst = true;
			return rep;
		}
	};

	// Per-layer GPU time of the cooperative-matrix layers (XEFG_COOP_MATRIX_LAYER_BENCH=1): sums each layer's timestamped
	// dispatches per batch and reports, every kReportBatches batches, each layer's mean ms per batch, launches per batch
	// and share of the timed total. Layers are 1-based ids into the 17-entry layer table; zero heap allocations.
	struct CoopLayerBenchWindow
	{
		static constexpr uint32_t kLayers = 17u;
		static constexpr uint32_t kReportBatches = 300u;

		struct Entry
		{
			uint8_t layer = 0;          // 1-based
			float msPerBatch = 0.0f;    // mean over the window's batches
			float launchesPerBatch = 0.0f;
			float sharePercent = 0.0f;  // of the timed total
			uint16_t outW = 0;          // last seen output UAV width
			uint16_t outH = 0;          // last seen output UAV height
			uint16_t outSlices = 0;     // last seen output UAV array slices
			uint16_t gridX = 0;         // last seen dispatch grid X
			uint16_t gridY = 0;         // last seen dispatch grid Y
			uint16_t gridZ = 0;         // last seen dispatch grid Z
		};

		struct Report
		{
			bool ready = false;
			uint32_t batches = 0;
			uint32_t genFrames = 0;
			float timedMsPerBatch = 0.0f;   // all timed layers together
			float droppedPerBatch = 0.0f;   // launches not timed: the batch's query range was full
			uint32_t entryCount = 0;        // layers seen in the window, sorted by msPerBatch, largest first
			std::array<Entry, kLayers> entries{};
		};

		std::array<double, kLayers> sumMs{};
		std::array<uint32_t, kLayers> launches{};
		std::array<uint16_t, kLayers> outW{};
		std::array<uint16_t, kLayers> outH{};
		std::array<uint16_t, kLayers> outSlices{};
		std::array<uint16_t, kLayers> gridX{};
		std::array<uint16_t, kLayers> gridY{};
		std::array<uint16_t, kLayers> gridZ{};
		uint64_t dropped = 0;
		uint32_t batches = 0;
		uint32_t lastGenFrames = 0;

		void Reset() noexcept
		{
			sumMs.fill(0.0);
			launches.fill(0u);
			outW.fill(0u);
			outH.fill(0u);
			outSlices.fill(0u);
			gridX.fill(0u);
			gridY.fill(0u);
			gridZ.fill(0u);
			dropped = 0;
			batches = 0;
			lastGenFrames = 0;
		}

		// One timed launch of layer (1-based); out-of-range layers and invalid times are ignored
		void AddLaunch(uint8_t layer, float ms,
			uint16_t w = 0u, uint16_t h = 0u, uint16_t slices = 0u,
			uint16_t gx = 0u, uint16_t gy = 0u, uint16_t gz = 0u) noexcept
		{
			if (layer == 0u || layer > kLayers || !(ms >= 0.0f) || ms > 1000.0f)
				return;
			const uint32_t idx = layer - 1u;
			sumMs[idx] += static_cast<double>(ms);
			++launches[idx];
			if (w && h)
			{
				outW[idx] = w;
				outH[idx] = h;
				outSlices[idx] = slices;
			}
			if (gx && gy)
			{
				gridX[idx] = gx;
				gridY[idx] = gy;
				gridZ[idx] = gz;
			}
		}

		// Closes a batch; reports once kReportBatches batches have been closed, then starts a new window
		Report EndBatch(uint32_t genFrames, uint32_t droppedLaunches) noexcept
		{
			Report rep{};
			++batches;
			dropped += droppedLaunches;
			if (genFrames)
				lastGenFrames = genFrames;
			if (batches < kReportBatches)
				return rep;

			double total = 0.0;
			for (const double s : sumMs)
				total += s;

			rep.ready = true;
			rep.batches = batches;
			rep.genFrames = lastGenFrames;
			rep.timedMsPerBatch = static_cast<float>(total / batches);
			rep.droppedPerBatch = static_cast<float>(static_cast<double>(dropped) / batches);
			for (uint32_t i = 0; i < kLayers; ++i)
			{
				if (launches[i] == 0u)
					continue;
				Entry& e = rep.entries[rep.entryCount++];
				e.layer = static_cast<uint8_t>(i + 1u);
				e.msPerBatch = static_cast<float>(sumMs[i] / batches);
				e.launchesPerBatch = static_cast<float>(static_cast<double>(launches[i]) / batches);
				e.sharePercent = total > 0.0 ? static_cast<float>(sumMs[i] * 100.0 / total) : 0.0f;
				e.outW = outW[i];
				e.outH = outH[i];
				e.outSlices = outSlices[i];
				e.gridX = gridX[i];
				e.gridY = gridY[i];
				e.gridZ = gridZ[i];
			}
			std::stable_sort(rep.entries.begin(), rep.entries.begin() + rep.entryCount,
				[](const Entry& a, const Entry& b) noexcept { return a.msPerBatch > b.msPerBatch; });

			Reset();
			return rep;
		}
	};

	// Opt-in per-pass GPU timing of everything XeFG::Execute records on the bridge OTHER than the cooperative-matrix
	// layers (XEFG_NON_WMMA_PASS_BENCH=1, or on together with CoopLayerBench): optical flow, splat, warp, copies, clears.
	// Passes are keyed by the first 16 hex digits of the program's SHA-256 (copies/clears use small fixed keys) and by kind.
	enum class PassKind : uint8_t
	{
		Dispatch = 0,      // a regular compute program
		WmmaFallback = 1,  // a cooperative-matrix layer that fell back to its stock program
		CopyBuffer = 2,
		CopyResource = 3,
		CopyTexture = 4,
		ClearUav = 5,
	};

	constexpr const char* PassKindName(PassKind kind) noexcept
	{
		switch (kind)
		{
		case PassKind::Dispatch: return "dispatch";
		case PassKind::WmmaFallback: return "wmma_fallback";
		case PassKind::CopyBuffer: return "copy_buffer";
		case PassKind::CopyResource: return "copy_resource";
		case PassKind::CopyTexture: return "copy_texture";
		case PassKind::ClearUav: return "clear_uav";
		}
		return "unknown";
	}

	struct PassBenchWindow
	{
		static constexpr uint32_t kMaxPrograms = 192u;
		static constexpr uint32_t kReportBatches = 300u;
		static constexpr uint32_t kReportTop = 24u;

		struct Entry
		{
			uint64_t key = 0;
			PassKind kind = PassKind::Dispatch;
			float msPerBatch = 0.0f;
			float launchesPerBatch = 0.0f;
			float sharePercent = 0.0f;  // of all timed non-WMMA passes
			uint16_t gridX = 0, gridY = 0, gridZ = 0; // the grid that took the most time
			uint16_t gridVariants = 0;  // distinct grids seen (pyramid levels show up as several)
		};

		struct Report
		{
			bool ready = false;
			uint32_t batches = 0;
			uint32_t genFrames = 0;
			float timedMsPerBatch = 0.0f;
			float droppedPerBatch = 0.0f;
			float otherMsPerBatch = 0.0f;     // passes outside the top entries
			uint32_t programs = 0;            // distinct keys in the window
			uint32_t overflowLaunches = 0;    // launches of keys past kMaxPrograms (counted in timedMsPerBatch only)
			uint32_t entryCount = 0;
			std::array<Entry, kReportTop> entries{};
		};

		struct Slot
		{
			uint64_t key = 0;
			PassKind kind = PassKind::Dispatch;
			double sumMs = 0.0;
			uint32_t launches = 0;
			static constexpr uint32_t kGrids = 4u;
			std::array<uint64_t, kGrids> grid{};   // packed x | y << 16 | z << 32
			std::array<double, kGrids> gridMs{};
			uint16_t gridVariants = 0;
		};

		std::array<Slot, kMaxPrograms> slots{};
		uint32_t used = 0;
		double totalMs = 0.0;
		double overflowMs = 0.0;
		uint32_t overflowLaunches = 0;
		uint64_t dropped = 0;
		uint32_t batches = 0;
		uint32_t lastGenFrames = 0;

		void Reset() noexcept
		{
			slots = {};
			used = 0;
			totalMs = 0.0;
			overflowMs = 0.0;
			overflowLaunches = 0;
			dropped = 0;
			batches = 0;
			lastGenFrames = 0;
		}

		void AddLaunch(uint64_t key, PassKind kind, float ms, uint32_t gx, uint32_t gy, uint32_t gz) noexcept
		{
			if (!(ms >= 0.0f) || ms > 1000.0f)
				return;
			totalMs += ms;
			Slot* slot = nullptr;
			for (uint32_t i = 0; i < used; ++i)
				if (slots[i].key == key && slots[i].kind == kind)
				{
					slot = &slots[i];
					break;
				}
			if (!slot)
			{
				if (used >= kMaxPrograms)
				{
					overflowMs += ms;
					++overflowLaunches;
					return;
				}
				slot = &slots[used++];
				slot->key = key;
				slot->kind = kind;
			}
			slot->sumMs += ms;
			++slot->launches;
			const auto clamp16 = [](uint32_t v) noexcept { return static_cast<uint64_t>(v > 0xFFFFu ? 0xFFFFu : v); };
			const uint64_t packed = clamp16(gx) | (clamp16(gy) << 16) | (clamp16(gz) << 32);
			for (uint32_t g = 0; g < Slot::kGrids; ++g)
			{
				if (g < slot->gridVariants && slot->grid[g] == packed)
				{
					slot->gridMs[g] += ms;
					return;
				}
			}
			if (slot->gridVariants < Slot::kGrids)
			{
				slot->grid[slot->gridVariants] = packed;
				slot->gridMs[slot->gridVariants] = ms;
			}
			if (slot->gridVariants < 0xFFFFu)
				++slot->gridVariants;
		}

		Report EndBatch(uint32_t genFrames, uint32_t droppedLaunches) noexcept
		{
			Report rep{};
			++batches;
			dropped += droppedLaunches;
			if (genFrames)
				lastGenFrames = genFrames;
			if (batches < kReportBatches)
				return rep;

			rep.ready = true;
			rep.batches = batches;
			rep.genFrames = lastGenFrames;
			rep.timedMsPerBatch = static_cast<float>(totalMs / batches);
			rep.droppedPerBatch = static_cast<float>(static_cast<double>(dropped) / batches);
			rep.programs = used;
			rep.overflowLaunches = overflowLaunches;

			std::array<uint32_t, kMaxPrograms> order{};
			for (uint32_t i = 0; i < used; ++i)
				order[i] = i;
			std::stable_sort(order.begin(), order.begin() + used,
				[this](uint32_t a, uint32_t b) noexcept { return slots[a].sumMs > slots[b].sumMs; });
			double topMs = 0.0;
			for (uint32_t r = 0; r < used && rep.entryCount < kReportTop; ++r)
			{
				const Slot& s = slots[order[r]];
				Entry& e = rep.entries[rep.entryCount++];
				e.key = s.key;
				e.kind = s.kind;
				e.msPerBatch = static_cast<float>(s.sumMs / batches);
				e.launchesPerBatch = static_cast<float>(static_cast<double>(s.launches) / batches);
				e.sharePercent = totalMs > 0.0 ? static_cast<float>(s.sumMs * 100.0 / totalMs) : 0.0f;
				uint32_t best = 0;
				const uint32_t kept = s.gridVariants < Slot::kGrids ? s.gridVariants : Slot::kGrids;
				for (uint32_t g = 1; g < kept; ++g)
					if (s.gridMs[g] > s.gridMs[best])
						best = g;
				e.gridX = static_cast<uint16_t>(s.grid[best] & 0xFFFFu);
				e.gridY = static_cast<uint16_t>((s.grid[best] >> 16) & 0xFFFFu);
				e.gridZ = static_cast<uint16_t>((s.grid[best] >> 32) & 0xFFFFu);
				e.gridVariants = s.gridVariants;
				topMs += s.sumMs;
			}
			rep.otherMsPerBatch = static_cast<float>((totalMs - topMs) / batches);
			Reset();
			return rep;
		}
	};

	// XEFG_NON_WMMA_PASS_BENCH: on/off words win; otherwise it follows the per-layer bench (CoopLayerBench / env).
	inline bool ResolveNonWmmaPassBench(std::wstring_view envValue, bool coopLayerBenchOn) noexcept
	{
		if (IsOnWord(envValue))
			return true;
		if (IsOffWord(envValue))
			return false;
		return coopLayerBenchOn;
	}

	// Live A/B selector for 16x16x16 WMMA weight LDS column stride:
	// 0 = Stride 4 (16B aligned, default), 1 = Stride 5 (padded A/B comparison).
	inline std::atomic<int32_t> gWmmaLdsStrideMode{ 0 };

	inline void SetWmmaLdsStrideMode(int32_t mode) noexcept
	{
		gWmmaLdsStrideMode.store((mode == 1) ? 1 : 0, std::memory_order_release);
	}

	inline int32_t GetWmmaLdsStrideMode() noexcept
	{
		return gWmmaLdsStrideMode.load(std::memory_order_acquire);
	}

	inline int32_t WmmaLdsStrideValue(int32_t mode) noexcept
	{
		return (mode == 1) ? 5 : 4;
	}

	enum class BatchStrideKind : int32_t
	{
		None = 0,
		Stride4 = 4,
		Stride5 = 5,
		Mixed = -1,
		Fallback = -2,
	};

	inline BatchStrideKind ClassifyBatchStride(uint32_t stride4Dispatches, uint32_t stride5Dispatches, uint32_t fallbackDispatches = 0u) noexcept
	{
		if (fallbackDispatches > 0u)
			return BatchStrideKind::Fallback;
		if (stride4Dispatches > 0u && stride5Dispatches > 0u)
			return BatchStrideKind::Mixed;
		if (stride5Dispatches > 0u)
			return BatchStrideKind::Stride5;
		if (stride4Dispatches > 0u)
			return BatchStrideKind::Stride4;
		return BatchStrideKind::None;
	}

	inline const char* BatchStrideTag(BatchStrideKind kind) noexcept
	{
		switch (kind)
		{
		case BatchStrideKind::Stride4:  return "4";
		case BatchStrideKind::Stride5:  return "5";
		case BatchStrideKind::Mixed:    return "mixed";
		case BatchStrideKind::Fallback: return "fallback";
		default:                        return "none";
		}
	}

	// Unified AMD GPU architecture classifier shared by D3D12 (wmma_route.cpp) and Vulkan (xvk_coopmat.cpp).
	// Pass hasWmma16x16x16Wave32 = true when Vulkan VK_KHR_cooperative_matrix already confirmed int8 16x16x16/32
	// Wave32 support: RDNA 2 has no hardware WMMA, so any unrecognized AMD GPU with that capability is at least RDNA 3.
	enum class AmdArch : uint8_t
	{
		Unknown = 0,
		Rdna2 = 2,
		Rdna3 = 3,
		Rdna4 = 4,
	};

	inline AmdArch ClassifyAmdArch(uint32_t vendorId, uint32_t deviceId, std::string_view name,
		bool hasWmma16x16x16Wave32 = false) noexcept
	{
		if (vendorId != 0x1002u)
			return AmdArch::Unknown;

		// Normalize device name to ASCII uppercase on the stack so both Windows ("gfx11") and RADV ("GFX1103_R1", "VANGOGH") match.
		char upBuf[128]{};
		size_t upLen = 0;
		for (char c : name)
		{
			if (upLen >= sizeof(upBuf))
				break;
			upBuf[upLen++] = (c >= 'a' && c <= 'z') ? static_cast<char>(c - ('a' - 'A')) : c;
		}
		const std::string_view up(upBuf, upLen);
		const bool isLegacyHd = (up.find("HD ") != std::string_view::npos);

		// RDNA 4 (gfx1200/gfx1201: Navi 48/44 — RX 9070 XT / 9070 / 9060 XT / R9700)
		if ((deviceId >= 0x7550u && deviceId <= 0x75FFu) ||
			up.find("RX 90") != std::string_view::npos ||
			up.find("9070") != std::string_view::npos ||
			up.find("9060") != std::string_view::npos ||
			up.find("R9700") != std::string_view::npos ||
			up.find("RDNA 4") != std::string_view::npos ||
			up.find("NAVI44") != std::string_view::npos ||
			up.find("NAVI48") != std::string_view::npos ||
			up.find("GFX12") != std::string_view::npos)
		{
			return AmdArch::Rdna4;
		}

		// RDNA 3 / 3.5 (gfx1100..gfx1103 discrete + Phoenix/Hawk/Strix/Krackan APUs)
		// Avoid bare 4-digit strings ("7900"/"7700") and exclude "HD " so legacy GCN 1 ("Radeon HD 7900/7700 Series") never misclassifies.
		if ((deviceId >= 0x7440u && deviceId <= 0x74FFu) ||
			deviceId == 0x73F0u ||
			deviceId == 0x15BFu || deviceId == 0x15C8u || deviceId == 0x150Eu ||
			deviceId == 0x1586u || deviceId == 0x1114u ||
			deviceId == 0x1900u || deviceId == 0x1901u || deviceId == 0x1902u || // Hawk Point 1 and 2 (780M to 740M), Krackan 2 (820M, 840M)
			(!isLegacyHd && (
				up.find("RX 7") != std::string_view::npos ||
				up.find("PRO W7") != std::string_view::npos ||
				up.find("780M") != std::string_view::npos ||
				up.find("760M") != std::string_view::npos ||
				up.find("740M") != std::string_view::npos ||
				up.find("890M") != std::string_view::npos ||
				up.find("880M") != std::string_view::npos ||
				up.find("860M") != std::string_view::npos ||
				up.find("840M") != std::string_view::npos ||
				up.find("820M") != std::string_view::npos ||
				up.find("8060") != std::string_view::npos ||
				up.find("8050") != std::string_view::npos ||
				up.find("8040") != std::string_view::npos ||
				up.find("RDNA 3") != std::string_view::npos ||
				up.find("NAVI31") != std::string_view::npos ||
				up.find("NAVI32") != std::string_view::npos ||
				up.find("NAVI33") != std::string_view::npos ||
				up.find("GFX11") != std::string_view::npos)))
		{
			return AmdArch::Rdna3;
		}

		// Hardware capability fallback: RDNA 2 lacks WMMA, so any AMD GPU exposing int8 16x16x16/32 Wave32 coopmat is >= RDNA 3.
		if (hasWmma16x16x16Wave32)
			return AmdArch::Rdna3;

		// RDNA 2 (gfx103x: Navi 21/22/23 0x73A0..0x73EF + 0x73FF [excluding Navi 33 0x73F0],
		// Navi 24 0x7420..0x743F, Van Gogh 0x163F, Sephiroth 0x1435, Rembrandt 0x1681/0x164D,
		// Raphael 0x164E, Granite Ridge 0x13C0, Mendocino/610M 0x1506)
		if ((deviceId >= 0x73A0u && deviceId <= 0x73EFu) || deviceId == 0x73FFu ||
			(deviceId >= 0x7420u && deviceId <= 0x743Fu) ||
			deviceId == 0x1681u || deviceId == 0x163Fu || deviceId == 0x1435u ||
			deviceId == 0x164Du || deviceId == 0x164Eu || deviceId == 0x13C0u ||
			deviceId == 0x1506u ||
			(!isLegacyHd && (
				up.find("RX 6") != std::string_view::npos ||
				up.find("PRO W6") != std::string_view::npos ||
				up.find("680M") != std::string_view::npos ||
				up.find("660M") != std::string_view::npos ||
				up.find("610M") != std::string_view::npos ||
				up.find("VAN GOGH") != std::string_view::npos ||
				up.find("VANGOGH") != std::string_view::npos ||
				up.find("SEPHIROTH") != std::string_view::npos ||
				up.find("CUSTOM GPU 0405") != std::string_view::npos ||
				up.find("CUSTOM GPU 0932") != std::string_view::npos ||
				up.find("NAVI21") != std::string_view::npos ||
				up.find("NAVI22") != std::string_view::npos ||
				up.find("NAVI23") != std::string_view::npos ||
				up.find("NAVI24") != std::string_view::npos ||
				up.find("RDNA 2") != std::string_view::npos ||
				up.find("GFX103") != std::string_view::npos)))
		{
			return AmdArch::Rdna2;
		}

		return AmdArch::Unknown;
	}

	// Idle-FG VRAM reclamation policy (inspired by Longshot's framegen_idle.h, extended to 360 frames ~6s at 60 FPS
	// so short menus/cutscenes never churn allocations). Any frame that recorded FG resets the counter to 0, preventing
	// premature release while GPU work is still queued.
	constexpr uint32_t kIdleReclaimFrames = 360u;

	inline uint32_t NextIdleOffFrames(uint32_t currentIdle, bool interpEnabled, bool recordedFg) noexcept
	{
		if (interpEnabled || recordedFg)
			return 0u;
		return (currentIdle < kIdleReclaimFrames) ? (currentIdle + 1u) : kIdleReclaimFrames;
	}

	inline bool ShouldReclaimIdleOutputs(uint32_t idleOffFrames, bool hasReclaimableResources) noexcept
	{
		return hasReclaimableResources && idleOffFrames >= kIdleReclaimFrames;
	}

	// When a generated frame is, between the two real ones
	inline float TimeOfOutput(uint32_t outIdx, uint32_t numInterpolatedFrames) noexcept
	{
		if (numInterpolatedFrames == 0u)
			return 0.5f;
		const uint32_t clampedIdx = (outIdx < numInterpolatedFrames) ? outIdx : (numInterpolatedFrames - 1u);
		return static_cast<float>(clampedIdx + 1u) / static_cast<float>(numInterpolatedFrames + 1u);
	}

	// AMD RDNA 2 (gfx10.3) has no hardware WMMA units; amdvlk64.dll's software-emulated VK_KHR_cooperative_matrix
	// causes severe ghosting and is slower than native packed4x8 DP4a SPIR-V. Blocked by default;
	// opt-in via XEFG_RDNA2_COOPMAT=1 (v17r64) for diagnostic testing with automatic DP4a parity guard.
	inline bool ParseRdna2CoopMatOptIn(std::wstring_view raw) noexcept
	{
		return IsOnWord(raw);
	}

	// Whether the driver unrolls no loop in this process, whatever a shader says: AMD's own, which compiles all of a game's device by the game's profile, for Red
	// Dead Redemption 2 on RDNA 4 (xgl, icd/settings/settings.cpp). Then the matrix kernels with the small loops written out are taken. exe: with or
	// without its folder. env: XEFG_COOP_MATRIX_UNROLLED, 0 or 1
	inline bool DriverKeepsLoops(uint32_t driverId, bool rdna4, std::wstring_view exe, std::wstring_view env = {}) noexcept
	{
		if (env == L"0" || env == L"1")
			return env == L"1";
		if (const size_t at = exe.find_last_of(L"\\/"); at != std::wstring_view::npos)
			exe.remove_prefix(at + 1u);
		constexpr std::wstring_view kGame = L"rdr2.exe";
		return (driverId == 1u || driverId == 2u) && rdna4 && exe.size() == kGame.size() && // VK_DRIVER_ID_AMD_PROPRIETARY, VK_DRIVER_ID_AMD_OPEN_SOURCE
			std::equal(exe.begin(), exe.end(), kGame.begin(), [](wchar_t a, wchar_t b) { return (a >= L'A' && a <= L'Z' ? static_cast<wchar_t>(a + 32) : a) == b; });
	}

	// Whether a game's device gets what ACO's kernels for the U-Net need (AcoVulkan.h). Empty: it does
	struct AcoOnVulkanInput
	{
		bool test = false;       // a device that is the CPU, with stand-ins for the kernels
		bool amdDriver = false;  // AMD's own for Windows: what it compiles is what its Direct3D 12 driver does
		bool matrixCard = false; // RDNA 3 and later
		bool extensions = false; // VK_KHR_pipeline_binary and VK_KHR_maintenance5, with their features
		bool address = false;    // bufferDeviceAddress
		bool wave32 = false;     // subgroupSizeControl
		bool gameOwns = false;   // the game asks for these in a way that nothing can be added to
	};
	// wanted: the option is on. Cards that it isn't for say so either way: the menu leaves it out there
	inline constexpr const char* AcoOnVulkan(const AcoOnVulkanInput& in, bool wanted) noexcept
	{
		if (!in.test && !in.amdDriver)
			return "driver";
		if (!in.test && !in.matrixCard)
			return "card";
		if (!wanted)
			return "option_off";
		if (in.gameOwns)
			return "game";
		if (!in.address)
			return "address";
		return in.test ? "" : !in.extensions ? "extension" : !in.wave32 ? "wave32" : "";
	}
	// For the menu, behind "off: ". The codes of AcoChain::Install, too
	inline std::string_view DescribeAcoOnVulkan(std::string_view code) noexcept
	{
		if (code == "option_off") return "it starts with the next start of the game";
		if (code == "driver") return "only with AMD's own driver for Windows";
		if (code == "card") return "only for RX 7000 and RX 9000";
		if (code == "extension" || code == "address" || code == "wave32" || code == "pipeline_binary" || code == "functions") return "this driver is too old for it on Vulkan";
		if (code == "game") return "the game asks the driver for something that it doesn't go with";
		if (code == "refused") return "the driver refused the device that it needs";
		return "the driver gave it no memory";
	}

	inline bool AllowVulkanCoopMatrix(uint32_t vendorId, uint32_t deviceId, std::string_view deviceName,
		bool rdna2OptIn = false) noexcept
	{
		if (ClassifyAmdArch(vendorId, deviceId, deviceName, false) == AmdArch::Rdna2)
			return rdna2OptIn;
		return true;
	}

	// Intel GPU architecture classifier for Vulkan XMX cooperative matrix routing and early no-XMX iGPU rejection.
	enum class IntelArch : uint8_t
	{
		Unknown = 0,
		NoXmxIgpu = 1,
		AlchemistDg2 = 2,
		XeLpgPlus = 3,
		BattlemageXe2 = 4,
		Xe3 = 5,
	};

	inline const char* IntelArchName(IntelArch arch) noexcept
	{
		switch (arch)
		{
		case IntelArch::NoXmxIgpu:     return "intel_no_xmx_igpu";
		case IntelArch::AlchemistDg2:  return "intel_dg2";
		case IntelArch::XeLpgPlus:     return "intel_xelpg_plus";
		case IntelArch::BattlemageXe2: return "intel_xe2";
		case IntelArch::Xe3:           return "intel_xe3";
		default:                       return "unknown";
		}
	}

	// Whether it has matrix units (XMX). One that isn't known by its number or name counts as without
	inline constexpr bool HasMatrixUnits(IntelArch arch) noexcept
	{
		return arch == IntelArch::AlchemistDg2 || arch == IntelArch::XeLpgPlus || arch == IntelArch::BattlemageXe2 || arch == IntelArch::Xe3;
	}

	inline IntelArch ClassifyIntelArch(uint32_t vendorId, uint32_t deviceId, std::string_view name = {}) noexcept
	{
		if (vendorId != 0x8086u)
			return IntelArch::Unknown;

		// Uppercase and strip trademark markers "(R)" / "(TM)" so real driver strings like
		// "Intel(R) Arc(TM) B580 Graphics" normalize to "INTEL ARC B580 GRAPHICS".
		char upBuf[128]{};
		size_t upLen = 0;
		for (size_t i = 0; i < name.size() && upLen < sizeof(upBuf); ++i)
		{
			if (i + 2 < name.size() && name[i] == '(' && (name[i + 1] == 'R' || name[i + 1] == 'r') && name[i + 2] == ')')
			{
				i += 2;
				continue;
			}
			if (i + 3 < name.size() && name[i] == '(' &&
			    (name[i + 1] == 'T' || name[i + 1] == 't') &&
			    (name[i + 2] == 'M' || name[i + 2] == 'm') && name[i + 3] == ')')
			{
				i += 3;
				continue;
			}
			const char c = name[i];
			upBuf[upLen++] = (c >= 'a' && c <= 'z') ? static_cast<char>(c - ('a' - 'A')) : c;
		}
		const std::string_view up(upBuf, upLen);

		// Meteor Lake + Arrow Lake-U/S iGPUs (Xe-LPG without XMX matrix engines)
		switch (deviceId)
		{
		case 0x7D40u: case 0x7D41u: case 0x7D45u: case 0x7D55u:
		case 0x7D60u: case 0x7D67u: case 0x7DD5u:
			return IntelArch::NoXmxIgpu;
		default:
			break;
		}
		if (up.find("METEOR LAKE") != std::string_view::npos)
			return IntelArch::NoXmxIgpu;

		// Arrow Lake-H iGPUs (Xe-LPG+ with XMX: Arc 140T / 130T)
		if (deviceId == 0x7D51u || deviceId == 0x7DD1u ||
		    up.find("ARC 140T") != std::string_view::npos ||
		    up.find("ARC 130T") != std::string_view::npos ||
		    up.find("ARROW LAKE-H") != std::string_view::npos ||
		    up.find("XE-LPG+") != std::string_view::npos)
		{
			return IntelArch::XeLpgPlus;
		}

		// Xe3 (Panther Lake / Celestial)
		if ((deviceId >= 0xB080u && deviceId <= 0xB0BFu) ||
		    up.find("PANTHER LAKE") != std::string_view::npos ||
		    up.find("XE3") != std::string_view::npos)
		{
			return IntelArch::Xe3;
		}

		// Xe2 (Battlemage discrete + Lunar Lake iGPU with XMX SIMD16)
		switch (deviceId)
		{
		case 0xE202u: case 0xE209u: case 0xE20Bu: case 0xE20Cu: case 0xE20Du:
		case 0xE210u: case 0xE211u: case 0xE212u: case 0xE216u:
		case 0xE220u: case 0xE221u: case 0xE222u: case 0xE223u:
		case 0x6420u: case 0x64A0u: case 0x64B0u:
			return IntelArch::BattlemageXe2;
		default:
			break;
		}
		if (up.find("BATTLEMAGE") != std::string_view::npos ||
		    up.find("LUNAR LAKE") != std::string_view::npos ||
		    up.find("ARC B") != std::string_view::npos ||
		    up.find("ARC 140V") != std::string_view::npos ||
		    up.find("ARC 130V") != std::string_view::npos ||
		    up.find("XE2") != std::string_view::npos)
		{
			return IntelArch::BattlemageXe2;
		}

		// Alchemist DG2 discrete (Arc A-series, native SIMD8 DPAS)
		if ((deviceId >= 0x5690u && deviceId <= 0x56C1u) ||
		    up.find("ALCHEMIST") != std::string_view::npos ||
		    up.find("DG2") != std::string_view::npos ||
		    up.find("ARC A") != std::string_view::npos)
		{
			return IntelArch::AlchemistDg2;
		}

		return IntelArch::Unknown;
	}

	inline AmdArch ClassifyAmdArch(uint32_t vendorId, uint32_t deviceId, std::wstring_view description,
		bool hasWmma16x16x16Wave32 = false) noexcept
	{
		char ascii[128]{};
		size_t n = 0;
		for (wchar_t ch : description)
		{
			if (n >= sizeof(ascii))
				break;
			ascii[n++] = (ch >= 0 && ch < 128) ? static_cast<char>(ch) : '?';
		}
		return ClassifyAmdArch(vendorId, deviceId, std::string_view(ascii, n), hasWmma16x16x16Wave32);
	}

	// Identifies AMD RDNA 3 / 3.5 integrated GPUs (Phoenix / Hawk Point / Strix Point / Strix Halo / Krackan Point)
	// while strictly excluding discrete RDNA 3 GPUs (Navi 31/32/33 PCI IDs 0x7440..0x74FF).
	inline bool IsRdna3Igpu(uint32_t vendorId, uint32_t deviceId, std::string_view name, bool isUma = false) noexcept
	{
		if (vendorId != 0x1002u)
			return false;
		if ((deviceId >= 0x7440u && deviceId <= 0x74FFu) || deviceId == 0x73F0u)
			return false;
		if (ClassifyAmdArch(vendorId, deviceId, name) != AmdArch::Rdna3)
			return false;
		if (isUma)
			return true;
		if (deviceId == 0x15BFu || deviceId == 0x15C8u || deviceId == 0x150Eu ||
		    deviceId == 0x1586u || deviceId == 0x1114u ||
		    deviceId == 0x1900u || deviceId == 0x1901u || deviceId == 0x1902u)
			return true;

		char upBuf[128]{};
		size_t upLen = 0;
		for (char c : name)
		{
			if (upLen >= sizeof(upBuf))
				break;
			upBuf[upLen++] = (c >= 'a' && c <= 'z') ? static_cast<char>(c - ('a' - 'A')) : c;
		}
		const std::string_view up(upBuf, upLen);
		if (up.find("RX 7") != std::string_view::npos ||
		    up.find("PRO W7") != std::string_view::npos ||
		    up.find("NAVI31") != std::string_view::npos ||
		    up.find("NAVI32") != std::string_view::npos ||
		    up.find("NAVI33") != std::string_view::npos)
			return false;

		return up.find("780M") != std::string_view::npos ||
		       up.find("760M") != std::string_view::npos ||
		       up.find("740M") != std::string_view::npos ||
		       up.find("890M") != std::string_view::npos ||
		       up.find("880M") != std::string_view::npos ||
		       up.find("860M") != std::string_view::npos ||
		       up.find("840M") != std::string_view::npos ||
		       up.find("820M") != std::string_view::npos ||
		       up.find("8060") != std::string_view::npos ||
		       up.find("8050") != std::string_view::npos ||
		       up.find("8040") != std::string_view::npos ||
		       up.find("PHOENIX") != std::string_view::npos ||
		       up.find("STRIX") != std::string_view::npos ||
		       up.find("KRACKAN") != std::string_view::npos ||
		       up.find("GFX1103") != std::string_view::npos ||
		       up.find("GFX1150") != std::string_view::npos ||
		       up.find("GFX1151") != std::string_view::npos ||
		       up.find("GFX1152") != std::string_view::npos ||
		       up.find("GFX1153") != std::string_view::npos;
	}

	inline bool IsRdna3Igpu(uint32_t vendorId, uint32_t deviceId, std::wstring_view description, bool isUma = false) noexcept
	{
		char ascii[128]{};
		size_t n = 0;
		for (wchar_t ch : description)
		{
			if (n >= sizeof(ascii))
				break;
			ascii[n++] = (ch >= 0 && ch < 128) ? static_cast<char>(ch) : '?';
		}
		return IsRdna3Igpu(vendorId, deviceId, std::string_view(ascii, n), isUma);
	}

	// Hardware acceleration classification for VK_KHR_shader_integer_dot_product (Vulkan 1.3 core):
	// Distinguishes genuine hardware DP4a (including RDNA 2 / Navi2 DotProductInput4x8BitPacked without shaderInt8)
	// from software-emulated shaderIntegerDotProduct support.
	struct DotProductCaps
	{
		bool featureSupported = false;
		bool signed8BitAccelerated = false;
		bool packed4x8SignedAccelerated = false;
	};

	enum class DotProductTier : uint8_t
	{
		Unsupported = 0,
		Emulated = 1,
		Signed8Only = 2,
		Packed4x8 = 3,
		Native8BitAndPacked = 4,
	};

	inline DotProductTier ClassifyDotProductTier(const DotProductCaps& caps) noexcept
	{
		if (!caps.featureSupported)
			return DotProductTier::Unsupported;
		if (caps.signed8BitAccelerated && caps.packed4x8SignedAccelerated)
			return DotProductTier::Native8BitAndPacked;
		if (caps.packed4x8SignedAccelerated)
			return DotProductTier::Packed4x8;
		if (caps.signed8BitAccelerated)
			return DotProductTier::Signed8Only;
		return DotProductTier::Emulated;
	}

	inline const char* DotProductTierName(DotProductTier tier) noexcept
	{
		switch (tier)
		{
		case DotProductTier::Unsupported:
			return "unsupported";
		case DotProductTier::Emulated:
			return "emulated";
		case DotProductTier::Signed8Only:
			return "signed8";
		case DotProductTier::Packed4x8:
			return "packed4x8";
		case DotProductTier::Native8BitAndPacked:
			return "native8+packed4x8";
		default:
			return "unknown";
		}
	}

	// Tri-state override for XEFG_D3D12_VULKAN_WMMA_GFX_QUEUE:
	//   unset / unrecognized -> Auto (RDNA 4 defaults to graphics queue family 0; other GPUs default to async compute)
	//   0 / off / false      -> ForceCompute (dedicated async compute queue family)
	//   1 / on / true        -> ForceGraphics (graphics + compute queue family)
	enum class WmmaQueuePreference : uint8_t
	{
		Auto = 0,
		ForceCompute = 1,
		ForceGraphics = 2,
	};

	inline WmmaQueuePreference ParseWmmaQueuePreference(std::wstring_view value) noexcept
	{
		if (IsOnWord(value))
			return WmmaQueuePreference::ForceGraphics;
		if (IsOffWord(value))
			return WmmaQueuePreference::ForceCompute;
		return WmmaQueuePreference::Auto;
	}

	// Resolves effective WMMA queue preference from env var + UI option (env var takes precedence when set).
	// uiMode: 0 = Auto, 1 = Async Compute (Family 1), 2 = Graphics (Family 0).
	inline WmmaQueuePreference ResolveWmmaQueuePreference(std::wstring_view envValue, int32_t uiMode) noexcept
	{
		const auto envPref = ParseWmmaQueuePreference(envValue);
		if (envPref != WmmaQueuePreference::Auto)
			return envPref;
		if (uiMode == 1)
			return WmmaQueuePreference::ForceCompute;
		if (uiMode == 2)
			return WmmaQueuePreference::ForceGraphics;
		return WmmaQueuePreference::Auto;
	}

	// Resolves whether per-layer cooperative-matrix timing is enabled (env var takes precedence over UI toggle).
	inline bool ResolveCoopLayerBench(std::wstring_view envValue, bool uiEnabled) noexcept
	{
		if (IsOnWord(envValue))
			return true;
		if (IsOffWord(envValue))
			return false;
		return uiEnabled;
	}

	inline bool ShouldPreferWmmaGraphicsQueue(
		WmmaQueuePreference pref, AmdArch amdArch, bool isRadvOrWine = false) noexcept
	{
		switch (pref)
		{
		case WmmaQueuePreference::ForceGraphics:
			return true;
		case WmmaQueuePreference::ForceCompute:
			return false;
		case WmmaQueuePreference::Auto:
		default:
			// Validated 2x2 A/B on Windows RX 9070 XT (RDNA 4 / gfx12): family 0 is ~0.10-0.11 ms faster per batch
			// in both CPU-bound and GPU-bound scenarios with zero FPS regression. Keep Linux/Proton (RADV) and
			// RDNA 3 / other GPUs on dedicated async compute until validated on RADV.
			return amdArch == AmdArch::Rdna4 && !isRadvOrWine;
		}
	}

	struct WmmaQueueFamilyChoice
	{
		uint32_t family = UINT32_MAX;
		bool hasGraphics = false;
		bool fellBackFromPreferred = false;
	};

	// Selects a Vulkan queue family supporting COMPUTE | TRANSFER (bits 0x2 | 0x4; GRAPHICS is bit 0x1).
	// If the preferred queue type (graphics vs dedicated async compute) is unavailable or lacks COMPUTE|TRANSFER,
	// falls back cleanly to the other eligible COMPUTE|TRANSFER family and sets fellBackFromPreferred = true.
	inline WmmaQueueFamilyChoice SelectWmmaQueueFamily(
		const uint32_t* queueFlags, uint32_t familyCount, bool preferGraphics, bool coopMatComputeSupported = true) noexcept
	{
		constexpr uint32_t kGraphicsBit = 0x1u;
		constexpr uint32_t kComputeBit = 0x2u;
		constexpr uint32_t kTransferBit = 0x4u;
		constexpr uint32_t kRequired = kComputeBit | kTransferBit;

		WmmaQueueFamilyChoice out{};
		if (!queueFlags || familyCount == 0u || !coopMatComputeSupported)
			return out;

		uint32_t firstGfx = UINT32_MAX;
		uint32_t firstAsyncCompute = UINT32_MAX;
		for (uint32_t i = 0; i < familyCount; ++i)
		{
			if ((queueFlags[i] & kRequired) != kRequired)
				continue;
			const bool hasGfx = (queueFlags[i] & kGraphicsBit) != 0u;
			if (hasGfx && firstGfx == UINT32_MAX)
				firstGfx = i;
			else if (!hasGfx && firstAsyncCompute == UINT32_MAX)
				firstAsyncCompute = i;
		}

		if (preferGraphics)
		{
			if (firstGfx != UINT32_MAX)
				return { firstGfx, true, false };
			if (firstAsyncCompute != UINT32_MAX)
				return { firstAsyncCompute, false, true };
			return out;
		}

		if (firstAsyncCompute != UINT32_MAX)
			return { firstAsyncCompute, false, false };
		if (firstGfx != UINT32_MAX)
			return { firstGfx, true, true };
		return out;
	}

	// Determines whether D3D12 path resolution needs to install the ported XMX MFG model
	// (MfgKernels::Install, which patches libxess_fg.dll process-wide).
	// Intel GPUs with native XMX (model 17) running XMX (native) or any GPU running Fallback (DP4a)
	// must NOT patch libxess_fg.dll, preserving stock Intel XMX shaders and avoiding MfgPort hook conflicts.
	// requestedPath values match Plugin::Path: 0=XmxPort, 1=Cuda, 2=Fallback, 3=XmxNative, 4=Wmma, 5=Dp4aPerformance.
	constexpr bool NeedsD3D12PortInstall(int32_t requestedPath, bool xmxReady) noexcept
	{
		if (requestedPath == 2 || requestedPath == 5) // Plugin::Path::Fallback or Dp4aPerformance (model 18)
			return false;
		if (requestedPath == 3 && xmxReady) // Plugin::Path::XmxNative on real Intel XMX GPU
			return false;
		return true;
	}

	// RDNA 3 (Gfx11Reg) register-only vs sAcc A/B mode:
	//   AllReg  (0, default): all 17 layers use radv_reg (current RDNA 3 baseline).
	//   SAcc4   (1): 4 layers that beat radv_reg on both 780M & 7900 XTX offline benches
	//                (a3c3caa1[5], 9481d452[6], 3ed03daf[8], cb391582[10]) use sAcc.
	//   SAcc7   (2): SAcc4 + 3 additional 7900 XTX sAcc winners (50f0c205[4], 748b0baf[9], 55e5d6b9[14]).
	//   AllSAcc (3): all 17 layers use standard sAcc (equivalent to XEFG_COOP_MATRIX_RADV_REG=0).
	//   Measured (4): each layer starts as in AllReg. Where a game runs DX12, its sAcc shader is compared with the other one, both are timed in turns,
	//                and the quicker one stays (KernelTrialPolicy.h).
	enum class Rdna3RegMode : uint8_t
	{
		AllReg = 0,
		SAcc4 = 1,
		SAcc7 = 2,
		AllSAcc = 3,
		Measured = 4,
	};
	inline constexpr int32_t kRdna3RegModes = 5;
	// What came of Measured, for the menu: how many layers it is settled for, and how many of those run the sAcc shader, 256 times that
	inline std::atomic<uint32_t> gRdna3Measured{ 0u };

	inline const char* Rdna3RegModeName(Rdna3RegMode mode) noexcept
	{
		switch (mode)
		{
		case Rdna3RegMode::SAcc4:   return "sacc4";
		case Rdna3RegMode::SAcc7:   return "sacc7";
		case Rdna3RegMode::AllSAcc: return "all_sacc";
		case Rdna3RegMode::Measured: return "measured";
		case Rdna3RegMode::AllReg:
		default:                    return "all_reg";
		}
	}

	inline Rdna3RegMode ResolveRdna3RegMode(std::wstring_view envMode, int32_t iniMode, bool allowRegOnly) noexcept
	{
		if (!allowRegOnly)
			return Rdna3RegMode::AllSAcc;

		auto eqi = [](std::wstring_view a, std::wstring_view b) noexcept {
			if (a.size() != b.size())
				return false;
			for (size_t i = 0; i < a.size(); ++i)
			{
				wchar_t ca = a[i];
				wchar_t cb = b[i];
				if (ca >= L'A' && ca <= L'Z') ca = static_cast<wchar_t>(ca - L'A' + L'a');
				if (cb >= L'A' && cb <= L'Z') cb = static_cast<wchar_t>(cb - L'A' + L'a');
				if (ca != cb)
					return false;
			}
			return true;
		};

		// Trim surrounding whitespace on envMode
		while (!envMode.empty() && (envMode.front() == L' ' || envMode.front() == L'\t'))
			envMode.remove_prefix(1);
		while (!envMode.empty() && (envMode.back() == L' ' || envMode.back() == L'\t'))
			envMode.remove_suffix(1);

		if (!envMode.empty())
		{
			if (eqi(envMode, L"all") || eqi(envMode, L"all_reg") || eqi(envMode, L"reg") || eqi(envMode, L"0"))
				return Rdna3RegMode::AllReg;
			if (eqi(envMode, L"sacc4") || eqi(envMode, L"4") || eqi(envMode, L"1"))
				return Rdna3RegMode::SAcc4;
			if (eqi(envMode, L"sacc7") || eqi(envMode, L"7") || eqi(envMode, L"2"))
				return Rdna3RegMode::SAcc7;
			if (eqi(envMode, L"sacc") || eqi(envMode, L"all_sacc") || eqi(envMode, L"off") || eqi(envMode, L"3"))
				return Rdna3RegMode::AllSAcc;
			if (eqi(envMode, L"measured"))
				return Rdna3RegMode::Measured;
		}

		switch (iniMode)
		{
		case 1:  return Rdna3RegMode::SAcc4;
		case 2:  return Rdna3RegMode::SAcc7;
		case 3:  return Rdna3RegMode::AllSAcc;
		case 4:  return Rdna3RegMode::Measured;
		default: return Rdna3RegMode::AllReg;
		}
	}

	// Per-kernel register-only (zero-sAcc) selector shared between xvk_coopmat.cpp and policy_test.cpp.
	constexpr bool CoopMatLayerWantsReg(
		bool useRegDir, bool isGfx11Reg, bool isGfx12Reg, size_t layerIdx, bool isFlow,
		Rdna3RegMode rdna3Mode = Rdna3RegMode::AllReg) noexcept
	{
		if (!useRegDir)
			return false;
		if (isGfx11Reg)
		{
			switch (rdna3Mode)
			{
			case Rdna3RegMode::AllReg:
			case Rdna3RegMode::Measured:
				return true;
			case Rdna3RegMode::AllSAcc:
				return false;
			case Rdna3RegMode::SAcc4:
				return !(layerIdx == 5u || layerIdx == 6u || layerIdx == 8u || layerIdx == 10u);
			case Rdna3RegMode::SAcc7:
				return !(layerIdx == 4u || layerIdx == 5u || layerIdx == 6u || layerIdx == 8u ||
				         layerIdx == 9u || layerIdx == 10u || layerIdx == 14u);
			default:
				return true;
			}
		}
		if (isGfx12Reg)
		{
			if (isFlow)
				return true;
			return layerIdx == 0u || layerIdx == 1u || layerIdx == 2u || layerIdx == 3u || layerIdx == 5u;
		}
		return false;
	}

	// Re-arm CrashLogFilter ahead of game handlers (e.g. RE Engine) whenever logging OR minidumps are active.
	// Minidump creation itself remains strictly gated by minidumpEnabled inside WriteCrashMiniDump().
	constexpr bool ShouldReinstallCrashFilter(bool loggingEnabled, bool minidumpEnabled) noexcept
	{
		return loggingEnabled || minidumpEnabled;
	}

	template <typename FnT>
	struct QueueHookLookupResult
	{
		FnT fn = nullptr;
		bool usedFallback = false;
	};

	// Resolves the original D3D12CommandQueue::ExecuteCommandLists pointer for `vtable`.
	// If a third-party overlay/ReShade cloned our hook pointer into a different vtable,
	// falls back to entries[0].original instead of returning null and silently dropping GPU work.
	template <typename EntryT, typename FnT = decltype(EntryT::original)>
	inline QueueHookLookupResult<FnT> ResolveQueueHookOriginal(
		const EntryT* entries, size_t count, const void* const* vtable) noexcept
	{
		if (!entries || count == 0u)
			return {};
		for (size_t i = 0; i < count; ++i)
		{
			if (entries[i].vtable == vtable)
				return { entries[i].original, false };
		}
		if (entries[0].original)
			return { entries[0].original, true };
		return {};
	}

	// 4-slot non-blocking Vulkan HUD readback ring (matches DX12 kReadbackSlots = 4):
	// Poll reads the oldest slot (the one about to be overwritten by the upcoming real frame)
	// once at least kVkHudReadbackSlots real frames have been recorded.
	constexpr uint32_t kVkHudReadbackSlots = 4u;

	constexpr bool CanPollVkHudReadback(uint64_t realFrameCount) noexcept
	{
		return realFrameCount >= kVkHudReadbackSlots;
	}

	constexpr uint32_t VkHudReadbackPollSlot(uint64_t currentRealFrameCount) noexcept
	{
		return static_cast<uint32_t>((currentRealFrameCount + 1u) % kVkHudReadbackSlots);
	}

	constexpr uint32_t VkHudReadbackWriteSlot(uint64_t nextRealFrameCount) noexcept
	{
		return static_cast<uint32_t>(nextRealFrameCount % kVkHudReadbackSlots);
	}

	// Optional WMMA / CoopMat GPU timestamp benchmark: OFF by default for 0% overhead when unused.
	// Enabled when XEFG_WMMA_GPU_BENCH=1, when the menu GPU Profiler toggle is on, or when
	// per-layer AI timing (XEFG_COOP_MATRIX_LAYER_BENCH / UI toggle) needs timestamp support.
	inline bool ShouldEnableWmmaGpuBench(
		std::wstring_view envGpuBench, bool uiWmmaGpuBench, bool uiGpuProfiler = false,
		std::wstring_view envLayerBench = {}, bool uiLayerBench = false) noexcept
	{
		if (ResolveCoopLayerBench(envLayerBench, uiLayerBench))
			return true;
		if (IsOffWord(envGpuBench))
			return false;
		if (IsOnWord(envGpuBench))
			return true;
		return uiWmmaGpuBench || uiGpuProfiler;
	}

	// Native Vulkan per-stage GPU profiler enablement: active when XEFG_GPU_PROFILER is on,
	// or when the menu GPU Profiler toggle is on and HUD timing display is active.
	constexpr bool ShouldEnableVkGpuProfiler(bool envOn, bool uiGpuProf, bool hudWanted) noexcept
	{
		return envOn || (uiGpuProf && hudWanted);
	}

	struct ProfRingPlan
	{
		uint32_t writeSlot = 0;
		uint32_t readSlot = 0;
		bool canRead = false;
	};

	// Computes the current write slot and the oldest delayed read slot for a non-blocking
	// timestamp query ring of size `ring` with read delay `delay` frames.
	constexpr ProfRingPlan ProfRingSlots(uint64_t seq, uint32_t ring = 8u, uint32_t delay = 4u) noexcept
	{
		if (ring == 0u)
			return {};
		const uint32_t effDelay = delay >= ring ? (ring > 1u ? ring - 1u : 0u) : delay;
		const uint32_t writeSlot = static_cast<uint32_t>(seq % ring);
		const bool canRead = effDelay > 0u && seq >= effDelay;
		const uint32_t readSlot = canRead ? static_cast<uint32_t>((seq - effDelay) % ring) : 0u;
		return { writeSlot, readSlot, canRead };
	}

	// Computes the timeline target epoch a deferred-destruction grave must wait for.
	// In recorded mode, an open recording will become epoch (submitted + 1) when ended.
	constexpr uint64_t DeferDestroyTargetEpoch(uint64_t submitted, bool recordingOpen, bool hasPendingInit = false) noexcept
	{
		return submitted + ((recordingOpen || hasPendingInit) ? 1ull : 0ull);
	}

	// Decides whether the host should advance a recorded-mode progress timeline semaphore to `finished`.
	// Returns true and updates `hostSignaled` only when `finished` strictly exceeds both `gpuCurrent` and `hostSignaled`.
	constexpr bool ShouldSignalMonotonicTimeline(uint64_t finished, uint64_t gpuCurrent, uint64_t& hostSignaled) noexcept
	{
		const uint64_t floorVal = gpuCurrent > hostSignaled ? gpuCurrent : hostSignaled;
		if (finished <= floorVal)
			return false;
		hostSignaled = finished;
		return true;
	}

	// Waiter barrier predicate used by ForgetWaits: true once the waiter is not inside vkWaitSemaphores
	// or has completed at least one wait cycle since `targetGen`.
	constexpr bool WaiterCycleCleared(bool waiterBusy, uint64_t currentGen, uint64_t targetGen) noexcept
	{
		return !waiterBusy || currentGen != targetGen;
	}

	// Selects Cooperative Matrix workgroup size (128 or 256 threads).
	// Workgroup size 256 requires tileH >= 16 and non-Flow layers; tileH < 16 or Flow MUST use 128.
	// RDNA 4: another shader for a layer whose usual one takes more than 16 KB of a group's memory, of which a WGP has 128 KB: with 25 KB only five groups
	// of four waves are there at a time, with 16 KB eight. The mod compares what both write, times them in the game and keeps the quicker one, as
	// Rdna3RegMode::Measured does. kernel: its place in xefg_cuda::kKernels
	enum class LeanKernel : uint8_t
	{
		None,
		Lean,      // LAYER_LEAN of xefg_coopmat_layers.comp, in gfx12_reg/lean
		Registers, // the one in gfx12_reg, which has the sums in registers
	};
	constexpr LeanKernel LeanKernelOf(uint32_t kernel) noexcept
	{
		return kernel == 2u || kernel == 3u ? LeanKernel::Lean : kernel == 9u ? LeanKernel::Registers : LeanKernel::None; // L_dcd8becf, L_efbe3788, L_748b0baf
	}
	// env: XEFG_COOP_MATRIX_LEAN. 0 leaves the usual ones
	constexpr bool WantsLeanKernels(bool registersOfRdna4, bool k16, bool tunes, std::wstring_view env) noexcept
	{
		return registersOfRdna4 && k16 && !tunes && env != L"0";
	}

	constexpr uint32_t SelectCoopMatWorkgroupSize(
		bool isFlow, uint32_t tileH, uint32_t subgroupSize,
		bool isRdna3, bool isRdna4, bool rdna3LegacyLlpc, uint32_t kernelId) noexcept
	{
		if (subgroupSize != 32u || isFlow || tileH < 16u)
			return 128u;
		if (isRdna3 && rdna3LegacyLlpc && (kernelId == 6u || kernelId == 7u || kernelId == 8u))
			return 128u;
		if (isRdna3 || isRdna4)
			return 256u;
		return 128u;
	}

	// Clamps bilateral grid interpolation endpoints independently from the unclamped floor cell so
	// edge pixels with floorCell == -1 clamp to (0, 0) instead of interpolating toward cell 1.
	constexpr std::pair<int, int> BilateralGridSpan(int floorCell, int cellCount) noexcept
	{
		const int maxCell = cellCount > 0 ? cellCount - 1 : 0;
		const int c0 = std::clamp(floorCell, 0, maxCell);
		const int c1 = std::clamp(floorCell + 1, 0, maxCell);
		return { c0, c1 };
	}

	// Intel native XMX (model 17) must not force OverrideModel(17): forcing the 2x model prevents
	// libxess_fg.dll's Init() from swapping to its native multi-frame XMX network when
	// maxInterpolatedFrames > 1, which causes DXGI_ERROR_DEVICE_HUNG on frame 1.
	constexpr bool ShouldOverrideXeFGModel(int32_t model, int32_t nativeXmxModel) noexcept
	{
		return model != nativeXmxModel;
	}

	// Switching between the D3D12->Vulkan WMMA bridge (shared textures + Vulkan XeFG context)
	// and native D3D12 execution (XMX Port / CUDA / Fallback) must recreate the XeFG context
	// via ResetContext() + deferred Context retirement instead of hot-swapping shared textures
	// in-place while the D3D12 queue or WMMA bridge may still reference them.
	constexpr bool ShouldUseWmmaBridgeForSettings(bool useWmma, bool bridgeWantsSharedTextures) noexcept
	{
		return useWmma && bridgeWantsSharedTextures;
	}

	// v17r52: unified WMMA model backend routing on D3D12:
	//   - RDNA 3 & RDNA 4 primary: D3D12 native WMMA (amd_driver_ext / sm610_linalg) — Cooperative Matrix cores: YES
	//   - RDNA 3 & RDNA 4 fallback: D3D12->Vulkan WMMA bridge (only when D3D12 native is unavailable/disabled/degraded) — Cooperative Matrix cores: YES
	//   - RDNA 2 & RDNA 3 iGPU (no Vulkan bridge): D3D12 DP4a / dot4 — Cooperative Matrix cores: NO
	//   - XMX Port (useWmmaModel == false): stock D3D12 DXIL model 16 (no WMMA / dot4 override)
	enum class WmmaD3D12Backend : uint8_t
	{
		None = 0,
		NativeWmma,
		VulkanBridge,
		Dot4,
	};

	constexpr WmmaD3D12Backend ResolveWmmaD3D12Backend(
		bool useWmmaModel,
		bool nativeWmmaActive,
		bool d3d12Dot4Override,
		bool bridgeAvailable) noexcept
	{
		if (!useWmmaModel)
			return WmmaD3D12Backend::None;
		if (nativeWmmaActive)
			return WmmaD3D12Backend::NativeWmma;
		if (bridgeAvailable)
			return WmmaD3D12Backend::VulkanBridge;
		if (d3d12Dot4Override)
			return WmmaD3D12Backend::Dot4;
		return WmmaD3D12Backend::None;
	}

	constexpr bool WmmaBackendUsesCoopMatrix(WmmaD3D12Backend backend) noexcept
	{
		return backend == WmmaD3D12Backend::NativeWmma || backend == WmmaD3D12Backend::VulkanBridge;
	}

	constexpr bool ShouldUseWmmaVulkanBridge(
		bool useWmmaModel,
		bool nativeWmmaActive,
		bool d3d12Dot4Override,
		bool bridgeAvailable) noexcept
	{
		return ResolveWmmaD3D12Backend(useWmmaModel, nativeWmmaActive, d3d12Dot4Override, bridgeAvailable) ==
		       WmmaD3D12Backend::VulkanBridge;
	}

	// Intel native XMX (models 15/17) runs cleanly up to maxInterpolatedFrames = 5 (6x) once
	// COMPUTE-queue calls are routed through IntelDirectBridge (verified on Arc A770 + AC Odyssey).
	// Default to defaultMaxFrames (5 = 6x) while still allowing 1..5 via XEFG_INTEL_NATIVE_MAX_FRAMES.
	constexpr uint32_t IntelNativeMaxInterpolatedFrames(
		int32_t model, int32_t nativeXmxModel, uint32_t defaultMaxFrames, uint32_t envOverride) noexcept
	{
		if (model != nativeXmxModel)
			return defaultMaxFrames;
		if (envOverride > 0u)
			return std::clamp(envOverride, 1u, defaultMaxFrames);
		return defaultMaxFrames;
	}

	// Separates Adaptive VRAM guard clamping from static context max-frame clamping so the UI
	// never reports a context/env cap (e.g. XEFG_INTEL_NATIVE_MAX_FRAMES=3) as a VRAM-limit warning.
	struct EffectiveFrameCountDecision
	{
		uint32_t effectiveCount = 0u;
		bool vramClamped = false;
		bool contextCapClamped = false;
	};

	constexpr EffectiveFrameCountDecision ResolveEffectiveFrameCount(
		uint32_t requestedCount, uint32_t vramEffectiveCount, uint32_t contextMaxFrames) noexcept
	{
		const uint32_t vramCount = vramEffectiveCount < requestedCount ? vramEffectiveCount : requestedCount;
		const uint32_t effective = vramCount < contextMaxFrames ? vramCount : contextMaxFrames;
		const bool vramClamped = vramCount < requestedCount;
		const bool contextCapClamped = !vramClamped && (effective < requestedCount);
		return { effective, vramClamped, contextCapClamped };
	}

	// libxess_fg.dll's XefgSettings::maxFrames override is only needed when requesting >3 interpolated frames.
	constexpr bool ShouldPatchMaxInterpolatedFrames(uint32_t maxFrames) noexcept
	{
		return maxFrames > 3u;
	}

	// Intel native XMX CM output shaders can hang when writing directly into Streamline's shared/cloned output UAV;
	// use our private ALLOW_UNORDERED_ACCESS texture + Copy by default unless XEFG_INTEL_NATIVE_DIRECT_OUTPUT=1.
	constexpr bool AllowDirectOutputForModel(int32_t model, int32_t nativeXmxModel, bool envForceDirect) noexcept
	{
		if (model == nativeXmxModel)
			return envForceDirect;
		return true;
	}

	// C1 (v17r117): MFG direct-write to game output texture at frameIndex == 1.
	// Decided once at frameIndex == 1 and held across the entire pair using Context::mfgDirectArray.
	// C1a ships opt-in (defaultEnabled = false, XEFG_MFG_DIRECT_OUTPUT=1 enables);
	// C1b flips defaultEnabled = true (XEFG_MFG_DIRECT_OUTPUT=0 disables).
	enum class MfgDirectEnvMode : uint8_t
	{
		Unset = 0,
		Off = 1,
		On = 2,
	};

	inline MfgDirectEnvMode ParseMfgDirectOutputEnv(std::string_view value) noexcept
	{
		if (value.empty())
			return MfgDirectEnvMode::Unset;
		if (value == "0" || value == "false" || value == "FALSE" || value == "False" ||
		    value == "off" || value == "OFF" || value == "Off")
			return MfgDirectEnvMode::Off;
		if (value == "1" || value == "true" || value == "TRUE" || value == "True" ||
		    value == "on" || value == "ON" || value == "On")
			return MfgDirectEnvMode::On;
		return MfgDirectEnvMode::Unset;
	}

	struct MfgDirectInput
	{
		uint32_t frameCount = 1u;
		uint32_t frameIndex = 1u;
		MfgDirectEnvMode envMode = MfgDirectEnvMode::Unset;
		bool defaultEnabled = false;
		bool allowDirectModel = true;
		bool useVulkanWmma = false;
		bool customInterpTime = false;
		bool useIntelDirectBridge = false;
		bool hasOutput = false;
		bool outputHasUav = false;
		bool outputSampleCount1 = false;
		bool outputLayoutUnknown = false;
		bool formatMatches = false;
		bool hudUavCompat = true;
		bool sizeMatchesSlot1 = false;
		bool aliasesOutputReal = false;
		bool aliasesOtherResource = false;
		bool strictSubrect = false;
	};

	struct MfgDirectDecision
	{
		bool use = false;
		const char* reason = "none";
	};

	constexpr MfgDirectDecision ShouldUseMfgDirectFirst(const MfgDirectInput& in) noexcept
	{
		if (in.frameCount <= 1u || in.frameIndex != 1u)
			return { false, "not_mfg_first" };
		const bool envEnabled = (in.envMode == MfgDirectEnvMode::On) ||
			(in.envMode == MfgDirectEnvMode::Unset && in.defaultEnabled);
		if (!envEnabled)
			return { false, "env_off" };
		if (!in.allowDirectModel)
			return { false, "model_disallowed" };
		if (in.useVulkanWmma)
			return { false, "vk_wmma" };
		if (in.customInterpTime)
			return { false, "custom_interp" };
		if (in.useIntelDirectBridge)
			return { false, "intel_bridge" };
		if (!in.hasOutput || !in.outputHasUav || !in.outputSampleCount1 || !in.outputLayoutUnknown)
			return { false, "no_uav" };
		if (!in.formatMatches || !in.hudUavCompat)
			return { false, "fmt_mismatch" };
		if (!in.sizeMatchesSlot1)
			return { false, "size_mismatch" };
		if (in.aliasesOutputReal)
			return { false, "alias_output_real" };
		if (in.aliasesOtherResource)
			return { false, "alias_resource" };
		if (in.strictSubrect)
			return { false, "strict_subrect" };
		return { true, "ok" };
	}

	// Of a pair with several generated frames the first may go straight into the game's picture. That is only decided once the others' textures are
	// there, so its own waits until then, and isn't made at all where it does: 15 MB at 1440p, 33 MB at 4K, twice that in half floats
	// (Valarck82/Delta-FG, v24). pairIsDirect: what was decided for this pair at its first frame. The Vulkan bridge writes to all of them
	constexpr bool FirstOutputWaits(uint32_t frameCount, uint32_t frameIndex, bool useVulkanWmma, bool pairIsDirect) noexcept
	{
		return frameCount > 1u && !useVulkanWmma && (frameIndex == 1u || pairIsDirect);
	}

	// C1b (FakeMichau / Delta-FG build 31 "Optimize MFG copies"):
	// Batch DLSSG.OutputReal copy into CaptureRealFrame's FlushCaptureCopies on frameIndex == 1
	// when no separate CaptureList is provided so backbuffer transitions to COPY_SOURCE once.
	constexpr bool ShouldBatchOutputRealWithCapture(bool hasOutputReal, bool outputRealAliasesBackbuffer,
		uint32_t frameIndex, bool interpEnabled, bool hasCaptureList, bool hasDepthAndMvecs) noexcept
	{
		return hasOutputReal && !outputRealAliasesBackbuffer &&
			frameIndex == 1u && interpEnabled && !hasCaptureList && hasDepthAndMvecs;
	}

	// C1b (Delta-FG build 31): detect mid-pair MFG sequence breaks on frameIndex > 1
	// (reset flag, multiplier change, or skipped/repeated/out-of-order frameIndex).
	constexpr bool ShouldInterruptMfgPair(uint32_t frameIndex, uint32_t effectiveCount,
		uint32_t publishedCount, uint32_t expectedNextIndex, bool resetFlag) noexcept
	{
		if (frameIndex <= 1u)
			return false;
		if (resetFlag)
			return true;
		if (publishedCount == 0u || publishedCount != effectiveCount)
			return true;
		if (expectedNextIndex != frameIndex)
			return true;
		return false;
	}

	// Intel native XMX (model 17, libxess_fg.dll) runs on a DIRECT command queue inside Intel's
	// own xefg_swapchain (as used by OptiScaler's native XeFG output), whereas Streamline sl.dlss_g
	// invokes NGX EvaluateFeature on an async COMPUTE command list (D3D12_COMMAND_LIST_TYPE_COMPUTE).
	// Routing Intel native XMX execution to a fence-synchronized DIRECT command queue avoids
	// DXGI_ERROR_DEVICE_HUNG on frame 1 (e.g. Intel Arc A770 + AC Odyssey).
	// Override via XEFG_INTEL_NATIVE_DIRECT_QUEUE=0 (disable) or =1 (force on any D3D12 compute call).
	constexpr bool ShouldUseIntelNativeDirectQueueBridge(
		int32_t model, int32_t nativeXmxModel, bool isComputeCmdList,
		bool needsPostHudComposite, bool needsSplitCompare,
		bool envDisabled, bool envForced) noexcept
	{
		if (envDisabled || !isComputeCmdList || needsPostHudComposite || needsSplitCompare)
			return false;
		if (envForced)
			return true;
		return model == nativeXmxModel;
	}

	// Intel DIRECT queue bridge watchdog: trips if scheduled jobs pile up without being consumed
	// by HookExecuteCommandLists (e.g. caller submits via an unhooked queue vtable), auto-disabling
	// the bridge with a warning log so FrameGenerator falls back cleanly to the caller command list.
	constexpr uint32_t kIntelDirectBridgeStartupLimit = 4u;
	constexpr uint32_t kIntelDirectBridgeRuntimeLimit = 8u;

	constexpr bool ShouldTripIntelDirectBridgeWatchdog(
		uint32_t pendingBeforePush, uint64_t totalExecuted) noexcept
	{
		const uint32_t limit = (totalExecuted == 0u)
			? kIntelDirectBridgeStartupLimit
			: kIntelDirectBridgeRuntimeLimit;
		return pendingBeforePush >= limit;
	}

	enum class Dot4OverrideMode : uint8_t
	{
		None = 0,
		Wave32 = 1,
		Wave32Split = 2,
		Wave64 = 3,
	};

	// Selects whether D3D12 games should route directly to D3D12 cs_6_6 dot4add_i8packed overrides
	// instead of initializing the D3D12->Vulkan WMMA bridge:
	// - RDNA 2: always true (no WMMA hardware).
	// - RDNA 3 iGPU (e.g. Radeon 780M/890M): true by default because D3D12->Vulkan bridge overhead
	//   and async-compute contention on low-CU unified-memory APUs match or lose to native D3D12
	//   Wave64 dot4 while adding frame-time jitter. Override with XEFG_RDNA3_IGPU_VK_WMMA=1.
	// - RDNA 3 dGPU and RDNA 4: false (prefer Vulkan hardware WMMA bridge).
	constexpr bool PreferD3D12Dot4OverVulkanBridge(
		AmdArch arch, bool isRdna3Igpu, bool forceRdna3IgpuVkWmma) noexcept
	{
		if (arch == AmdArch::Rdna2)
			return true;
		if (arch == AmdArch::Rdna3 && isRdna3Igpu && !forceRdna3IgpuVkWmma)
			return true;
		return false;
	}

	// Selects the D3D12 cs_6_6 shared-tile dot4add_i8packed shader override variant per AMD RDNA arch.
	// - RDNA 2: defaults to Wave32 accumulating dot4 (activation-first operand order, matching cyboman's
	//   dotswap fix without paying dot4_split overhead); supports XEFG_WMMA_DOT4_SPLIT=1 or WAVE64=1.
	// - RDNA 3: defaults to Wave64 for D3D12 XMX Port (when Vulkan WMMA bridge is not used), avoiding
	//   RDNA 3 Wave32 v_dot4 throughput penalty (~55% faster in RX 7800 XT benchmarks); disable via WAVE64=0.
	// - RDNA 4: opt-in via XEFG_WMMA_DOT4_WAVE64=1.
	constexpr Dot4OverrideMode SelectD3D12Dot4OverrideMode(
		AmdArch arch, bool rdna2EnvOff, bool dot4SplitEnvOn,
		bool wave64EnvOn, bool wave64EnvOff) noexcept
	{
		if (arch == AmdArch::Rdna2)
		{
			if (rdna2EnvOff)
				return Dot4OverrideMode::None;
			if (dot4SplitEnvOn)
				return Dot4OverrideMode::Wave32Split;
			if (wave64EnvOn && !wave64EnvOff)
				return Dot4OverrideMode::Wave64;
			return Dot4OverrideMode::Wave32;
		}
		if (arch == AmdArch::Rdna3)
		{
			if (wave64EnvOff)
				return Dot4OverrideMode::None;
			return Dot4OverrideMode::Wave64;
		}
		if (arch == AmdArch::Rdna4)
		{
			if (wave64EnvOn && !wave64EnvOff)
				return Dot4OverrideMode::Wave64;
			return Dot4OverrideMode::None;
		}
		return Dot4OverrideMode::None;
	}

	// v17r58i: Effective per-dispatch D3D12 route inside ExecuteDot4.
	// RDNA 2 defaults to stock (two independent RX 6700 / RDNA 2 A/B runs showed dot4 is 7.2-7.9% slower
	// than stock), while keeping dot4 PSOs + recording hooks installed so A/B route=dot4 and XEFG_RDNA2_DOT4=1
	// hot-swap cleanly. RDNA 3 and RDNA 4 are unchanged. Active A/B always takes precedence.
	enum class EffectiveD3D12ExecRoute : uint8_t
	{
		Stock  = 0,
		Dot4   = 1,
		Native = 2,
	};

	constexpr EffectiveD3D12ExecRoute ResolveEffectiveD3D12ExecRoute(
		AmdArch arch,
		bool nativeWmmaActive,
		bool rdna2Dot4EnvOn,
		bool abActive,
		uint8_t abRoute) noexcept
	{
		if (abActive)
		{
			if (abRoute == 0u)
				return EffectiveD3D12ExecRoute::Stock;
			if (abRoute == 1u)
				return EffectiveD3D12ExecRoute::Dot4;
			return nativeWmmaActive ? EffectiveD3D12ExecRoute::Native : EffectiveD3D12ExecRoute::Dot4;
		}
		if (arch == AmdArch::Rdna2)
			return rdna2Dot4EnvOn ? EffectiveD3D12ExecRoute::Dot4 : EffectiveD3D12ExecRoute::Stock;
		return nativeWmmaActive ? EffectiveD3D12ExecRoute::Native : EffectiveD3D12ExecRoute::Dot4;
	}

	// Flow LDS buffering A/B mode for K=16 cooperative-matrix Flow layers (default Double = off).
	// Single-buffering reduces Flow LDS (~15.4 KB -> ~12.1 / ~10.4 / ~7.5 KB) at the cost of 1 extra barrier/step.
	enum class FlowLdsMode : uint8_t
	{
		Double     = 0, // default: double window + double weight (~15.4 KB LDS, 1 barrier/step)
		SingleWin  = 1, // single window + double weight (~12.1 KB LDS)
		SingleWsm  = 2, // double window + single weight (~10.4 KB LDS)
		SingleBoth = 3, // single window + single weight (~7.5 KB LDS)
	};

	inline FlowLdsMode ParseFlowLdsMode(std::wstring_view envValue) noexcept
	{
		envValue = Detail::TrimBlanks(envValue);
		if (envValue.empty() || Detail::SameWord(envValue, L"0") ||
		    Detail::SameWord(envValue, L"off") || Detail::SameWord(envValue, L"double") ||
		    Detail::SameWord(envValue, L"default"))
			return FlowLdsMode::Double;
		if (Detail::SameWord(envValue, L"1") || Detail::SameWord(envValue, L"sw") ||
		    Detail::SameWord(envValue, L"single_win") || Detail::SameWord(envValue, L"win"))
			return FlowLdsMode::SingleWin;
		if (Detail::SameWord(envValue, L"2") || Detail::SameWord(envValue, L"swgt") ||
		    Detail::SameWord(envValue, L"single_wsm") || Detail::SameWord(envValue, L"wsm") ||
		    Detail::SameWord(envValue, L"weight"))
			return FlowLdsMode::SingleWsm;
		if (Detail::SameWord(envValue, L"3") || Detail::SameWord(envValue, L"ss") ||
		    Detail::SameWord(envValue, L"single_both") || Detail::SameWord(envValue, L"single") ||
		    Detail::SameWord(envValue, L"both"))
			return FlowLdsMode::SingleBoth;
		return FlowLdsMode::Double;
	}

	constexpr const char* FlowLdsModeName(FlowLdsMode mode) noexcept
	{
		switch (mode)
		{
		case FlowLdsMode::SingleWin:  return "single_win";
		case FlowLdsMode::SingleWsm:  return "single_wsm";
		case FlowLdsMode::SingleBoth: return "single_both";
		case FlowLdsMode::Double:
		default:                      return "double";
		}
	}

	constexpr const wchar_t* FlowLdsSubdir(FlowLdsMode mode) noexcept
	{
		switch (mode)
		{
		case FlowLdsMode::SingleWin:  return L"flow_sw";
		case FlowLdsMode::SingleWsm:  return L"flow_swgt";
		case FlowLdsMode::SingleBoth: return L"flow_ss";
		case FlowLdsMode::Double:
		default:                      return L"";
		}
	}

	inline std::atomic<uint8_t> gFlowLdsMode{ 0 };

	inline void SetFlowLdsMode(FlowLdsMode mode) noexcept
	{
		const uint8_t v = static_cast<uint8_t>(mode);
		gFlowLdsMode.store(v <= 3u ? v : 0u, std::memory_order_release);
	}

	inline FlowLdsMode GetFlowLdsMode() noexcept
	{
		const uint8_t v = gFlowLdsMode.load(std::memory_order_acquire);
		return v <= 3u ? static_cast<FlowLdsMode>(v) : FlowLdsMode::Double;
	}

	// Selects the effective Flow LDS buffering mode per Flow layer.
	// At default mode 0 (Auto/Double):
	// - RDNA 3 discrete GPU uses SingleBoth (~7.5 KB LDS) for short IN<=4 Flow layers (L_flow16_acc17,
	//   L_3453044; -7.6% on RX 7900 XTX) and Double (~15.4 KB) for deep IN=14 Flow layers.
	// - RDNA 4, RDNA 3 iGPU, and other GPUs keep Double across all Flow layers until measured.
	// Explicit A/B selections (SingleWin / SingleWsm / SingleBoth) apply uniformly to all Flow layers.
	constexpr FlowLdsMode ResolveEffectiveFlowLdsMode(
		FlowLdsMode requested, bool isRdna3Discrete, bool isShortIn4Flow) noexcept
	{
		if (requested != FlowLdsMode::Double)
			return requested;
		if (isRdna3Discrete && isShortIn4Flow)
			return FlowLdsMode::SingleBoth;
		return FlowLdsMode::Double;
	}

	// Session-only A/B toggle for 10x10 half-res LDS input cache on Family 1 UpSkip decoders
	// (3ed03daf IN=1 and cb391582 IN=2; default OFF).
	inline std::atomic<bool> gUpSkipCacheEnabled{ false };

	inline void SetUpSkipCacheEnabled(bool enabled) noexcept
	{
		gUpSkipCacheEnabled.store(enabled, std::memory_order_release);
	}

	inline bool GetUpSkipCacheEnabled() noexcept
	{
		return gUpSkipCacheEnabled.load(std::memory_order_acquire);
	}

	inline bool ParseUpSkipCacheEnv(std::wstring_view envValue) noexcept
	{
		envValue = Detail::TrimBlanks(envValue);
		return Detail::SameWord(envValue, L"1") ||
		       Detail::SameWord(envValue, L"true") ||
		       Detail::SameWord(envValue, L"on") ||
		       Detail::SameWord(envValue, L"yes");
	}

	// Two-phase non-blocking WMMA exit policy (v17r12):
	// Phase 1 (exitWaitFrames): keep old context intact without scheduling new WMMA batches or XeFG::Execute
	// while polling D3D12 sharedFence/PostCopyRing quiescence for at least kWmmaExitMinWaitFrames Evaluate
	// frames (bounded by mandatory kWmmaExitTimeoutMs in case the game abandons a pending command list).
	// Phase 2 (createDelayFrames): after ForgetResource() + ResetContext() teardown, skip the teardown frame
	// PLUS kWmmaExitCreateDelayFrames additional Evaluate frames before creating the new D3D12 XeFG context.
	constexpr uint32_t kWmmaExitMinWaitFrames = 2u;
	constexpr uint64_t kWmmaExitTimeoutMs = 2000ull;
	constexpr uint32_t kWmmaExitCreateDelayFrames = 2u;
	constexpr uint32_t kWmmaExitDiagTraceFrames = 10u;

	enum class WmmaExitWaitAction : uint8_t
	{
		Wait = 0,
		ProceedQuiescent = 1,
		ProceedTimeout = 2,
	};

	constexpr uint32_t WmmaExitWaitFrames(bool wasUsingWmmaBridge, bool wantsWmmaBridge, bool syncExit = false) noexcept
	{
		return (wasUsingWmmaBridge && !wantsWmmaBridge && !syncExit) ? kWmmaExitMinWaitFrames : 0u;
	}

	constexpr uint32_t WmmaExitCreateDelayFrames(bool wasUsingWmmaBridge, bool wantsWmmaBridge) noexcept
	{
		return (wasUsingWmmaBridge && !wantsWmmaBridge) ? kWmmaExitCreateDelayFrames : 0u;
	}

	constexpr uint32_t WmmaExitContextCreateDelayFrames(bool wasUsingWmmaBridge, bool wantsWmmaBridge) noexcept
	{
		return WmmaExitCreateDelayFrames(wasUsingWmmaBridge, wantsWmmaBridge);
	}

	constexpr WmmaExitWaitAction EvaluateWmmaExitWait(uint32_t waitedFrames, uint64_t elapsedMs, bool quiescent) noexcept
	{
		if (elapsedMs >= kWmmaExitTimeoutMs)
			return WmmaExitWaitAction::ProceedTimeout;
		if (quiescent && waitedFrames >= kWmmaExitMinWaitFrames)
			return WmmaExitWaitAction::ProceedQuiescent;
		return WmmaExitWaitAction::Wait;
	}

	// Both the Vulkan bridge timeline semaphore AND all D3D12 PostCopyRing private fences must drain
	// before destroying the Vulkan XeFG context synchronously in ResetContext(); otherwise defer destroy.
	constexpr bool CanDestroyWmmaContextOnReset(bool vkQueueDrained, bool postCopyRingsDrained) noexcept
	{
		return vkQueueDrained && postCopyRingsDrained;
	}

	// v17r13 (Darner Agility SDK finding): D3D12 dot4/Wave64 override shaders require Shader Model 6.6 (0x66).
	// Stock Windows 10 without a newer D3D12Core.dll stops at SM 6.5 (0x65); gating early avoids 17 PSO failures.
	constexpr uint32_t kMinD3D12Dot4ShaderModel = 0x66u;
	constexpr bool SupportsD3D12Dot4ShaderModel(uint32_t highestShaderModel) noexcept
	{
		return highestShaderModel >= kMinD3D12Dot4ShaderModel;
	}

	// D3D12 Root Signature hardware limit is 64 DWORDs (1 DWORD per 32-bit root constant,
	// 1 DWORD per descriptor table, 2 DWORDs per root descriptor). Empirically (DittoSR 0.6.9
	// on RTX 3070), 63 DWORDs can fail CreateRootSignature due to implicit driver/static-sampler
	// slots, so enforce a 62-DWORD safe ceiling via static_assert on custom D3D12 passes.
	constexpr uint32_t kMaxSpecD3D12RootSignatureDwords = 64u;
	constexpr uint32_t kMaxSafeD3D12RootSignatureDwords = 62u;

	constexpr uint32_t CalcD3D12RootSignatureDwords(
		uint32_t rootConstants32, uint32_t descriptorTables, uint32_t rootDescriptors = 0u) noexcept
	{
		return rootConstants32 + descriptorTables + rootDescriptors * 2u;
	}

	constexpr bool IsSafeD3D12RootSignatureBudget(
		uint32_t rootConstants32, uint32_t descriptorTables, uint32_t rootDescriptors = 0u) noexcept
	{
		return CalcD3D12RootSignatureDwords(rootConstants32, descriptorTables, rootDescriptors)
			<= kMaxSafeD3D12RootSignatureDwords;
	}

	// Native D3D12 hardware WMMA routing:
	// - RDNA 4: prefer SM 6.10 LinAlg (Wave64 default, requires game device SM 6.10 + Feature 77 TIER_1_0
	//           + Feature 78 native non-emulated 16x16x16 SINT8 MMA), cascade to AMD D3D12 driver extension
	//           (RDNA 4 layout, 256/256 self-test) when Agility SDK 1.621 upgrade is unavailable or PSO fails,
	//           then fall back to Vulkan WMMA bridge.
	// - RDNA 3: try AMD D3D12 driver extension (RDNA 3 layout, 256/256 self-test), else Vulkan WMMA bridge.
	constexpr uint32_t kMinD3D12LinAlgShaderModel = 0x6Au; // D3D_SHADER_MODEL_6_10
	constexpr bool SupportsD3D12LinAlgShaderModel(uint32_t highestShaderModel) noexcept
	{
		return highestShaderModel >= kMinD3D12LinAlgShaderModel;
	}

	enum class D3D12NativeWmmaBackend : uint8_t
	{
		None = 0,
		AmdDriverExt = 1,
		Sm610LinAlg = 2,
		// v17r81: SM 6.10 LinAlg 16x32x8 Wave32 (NVIDIA RTX), wmma\linalg_k32
		Sm610LinAlgK32 = 3,
	};

	struct D3D12NativeWmmaCandidates
	{
		D3D12NativeWmmaBackend order[2] = { D3D12NativeWmmaBackend::None, D3D12NativeWmmaBackend::None };
		uint32_t count = 0;
	};

	constexpr const char* D3D12NativeWmmaBackendName(D3D12NativeWmmaBackend backend) noexcept
	{
		switch (backend)
		{
		case D3D12NativeWmmaBackend::AmdDriverExt: return "amd_driver_ext";
		case D3D12NativeWmmaBackend::Sm610LinAlg:  return "sm610_linalg";
		case D3D12NativeWmmaBackend::Sm610LinAlgK32: return "sm610_linalg_k32";
		case D3D12NativeWmmaBackend::None:
		default:                                   return "none";
		}
	}

	constexpr uint32_t kLinearAlgebraTier10 = 0x10u; // D3D12_LINEAR_ALGEBRA_TIER_1_0
	constexpr uint32_t kLinearAlgebraOpSupported = 0x1u;
	constexpr uint32_t kLinearAlgebraOpEmulatedInputs = 0x2u;
	constexpr uint32_t kLinearAlgebraOpEmulatedOutputs = 0x4u;

	constexpr bool IsLinAlgOpEmulatedFlags(uint32_t supportFlags) noexcept
	{
		return (supportFlags & (kLinearAlgebraOpEmulatedInputs | kLinearAlgebraOpEmulatedOutputs)) != 0u;
	}

	constexpr bool IsNativeLinAlgWaveMmaFlags(uint32_t supportFlags) noexcept
	{
		return (supportFlags & kLinearAlgebraOpSupported) != 0u &&
		       !IsLinAlgOpEmulatedFlags(supportFlags);
	}

	enum class LinAlgSupportState : uint8_t
	{
		No = 0,
		Yes = 1,
		Unknown = 2,
	};

	constexpr const char* LinAlgSupportStateName(LinAlgSupportState state) noexcept
	{
		switch (state)
		{
		case LinAlgSupportState::Yes:     return "yes";
		case LinAlgSupportState::Unknown: return "unknown";
		case LinAlgSupportState::No:
		default:                          return "no";
		}
	}

	constexpr LinAlgSupportState ResolveLinAlgQueryState(bool supported, bool unlockMode) noexcept
	{
		if (supported)
			return LinAlgSupportState::Yes;
		return unlockMode ? LinAlgSupportState::Unknown : LinAlgSupportState::No;
	}

	struct LinAlgShapeCaps
	{
		uint32_t m = 0u;
		uint32_t k = 0u;
		uint32_t n = 0u;
		uint32_t waveSize = 32u;
		LinAlgSupportState multiply = LinAlgSupportState::No;
		LinAlgSupportState constructA = LinAlgSupportState::No;
		LinAlgSupportState constructB = LinAlgSupportState::No;
		LinAlgSupportState constructAcc = LinAlgSupportState::No;
		bool emulated = false;
		uint32_t multiplyFlags = 0u;
		int32_t multiplyHr = 0;
		int32_t constructAHr = 0;
		int32_t constructBHr = 0;
		int32_t constructAccHr = 0;

		constexpr bool AllConfirmed() const noexcept
		{
			return multiply == LinAlgSupportState::Yes &&
			       constructA == LinAlgSupportState::Yes &&
			       constructB == LinAlgSupportState::Yes &&
			       constructAcc == LinAlgSupportState::Yes;
		}

		constexpr bool AnyNo() const noexcept
		{
			return multiply == LinAlgSupportState::No ||
			       constructA == LinAlgSupportState::No ||
			       constructB == LinAlgSupportState::No ||
			       constructAcc == LinAlgSupportState::No;
		}

		constexpr bool Usable() const noexcept
		{
			return !AnyNo();
		}

		constexpr bool NativeConfirmed() const noexcept
		{
			return AllConfirmed() && !emulated;
		}
	};

	struct LinAlgCaps
	{
		uint32_t vendorId = 0u;
		uint32_t highestShaderModel = 0u;
		bool sm610 = false;
		uint32_t linalgTier = 0u;
		int32_t linalgTierHr = 0;
		bool wave32 = false;
		bool wave64 = false;
		bool amdUnlockEnv = false; // AMD_LINALG_UNLOCK=1
		bool unlockMode = false;   // vendorId == 0x1002u && amdUnlockEnv
		LinAlgShapeCaps shape16x16x16{};    // Wave32 16x16x16 (A:16x16, B:16x16, C:16x16)
		LinAlgShapeCaps shape16x32x8{};     // Wave32 16x32x8  (A:16x32, B:32x8,  C:16x8)
		LinAlgShapeCaps shape16x16x16W64{}; // Wave64 16x16x16 (A:16x16, B:16x16, C:16x16)

		constexpr bool IsUnlockMode() const noexcept
		{
			return vendorId == 0x1002u && amdUnlockEnv;
		}

		constexpr bool HasBasePrerequisites() const noexcept
		{
			return sm610 && (linalgTier >= kLinearAlgebraTier10) && wave32;
		}

		constexpr bool AnyWave32ShapeUsable() const noexcept
		{
			return HasBasePrerequisites() && (shape16x16x16.Usable() || shape16x32x8.Usable());
		}

		constexpr bool RequiresMandatorySelfTest() const noexcept
		{
			return IsUnlockMode() ||
			       (shape16x16x16.Usable() && !shape16x16x16.AllConfirmed()) ||
			       (shape16x16x16W64.Usable() && !shape16x16x16W64.AllConfirmed());
		}
	};

	// v17r81: whether the WMMA path may run on NVIDIA RTX through SM 6.10 LinAlg 16x32x8 (Wave32). The driver has to
	// report the shape natively (multiply and all three constructions, not emulated); the GPU self-test that Install()
	// runs afterwards is mandatory. XEFG_NVIDIA_LINALG=0 turns it off.
	struct NvidiaLinAlgDecision
	{
		bool use = false;
		const char* reason = "not_nvidia";
	};

	constexpr NvidiaLinAlgDecision EvaluateNvidiaLinAlgK32(const LinAlgCaps& caps, bool envOff) noexcept
	{
		if (caps.vendorId != 0x10DEu)
			return { false, "not_nvidia" };
		if (envOff)
			return { false, "environment_off" };
		if (!caps.sm610)
			return { false, "no_sm610" };
		if (caps.linalgTier < kLinearAlgebraTier10)
			return { false, "linalg_tier" };
		if (!caps.wave32)
			return { false, "no_wave32" };
		if (!caps.shape16x32x8.AllConfirmed())
			return { false, "shape_16x32x8_unsupported" };
		if (caps.shape16x32x8.emulated)
			return { false, "shape_16x32x8_emulated" };
		return { true, "ok" };
	}

	// v17r89: NVIDIA LinAlg K32 (16x32x8 Wave32) tuning profile selection.
	// Matches upstream WaveMatrix.h:57-60: Rtx30 is default across Ampere/Ada/Blackwell (including 5060 Ti/5070/5080,
	// where Rtx50 regresses 7-15% vs 4-5% for Rtx30); Rtx50 is auto-selected ONLY on GB202 (0x2B80-0x2BFF, RTX 5090/5090 D).
	enum class NvidiaLinAlgProfile : uint8_t
	{
		Rtx30 = 0,
		Rtx50 = 1,
	};

	enum class NvidiaLinAlgProfileOverride : uint8_t
	{
		Auto = 0,
		ForceRtx30 = 1,
		ForceRtx50 = 2,
	};

	struct NvidiaLinAlgProfileDecision
	{
		NvidiaLinAlgProfile profile = NvidiaLinAlgProfile::Rtx30;
		const char* reason = "default_rtx30";
	};

	constexpr const char* NvidiaLinAlgProfileName(NvidiaLinAlgProfile profile) noexcept
	{
		return (profile == NvidiaLinAlgProfile::Rtx50) ? "rtx50" : "rtx30";
	}

	constexpr const char* NvidiaLinAlgProfileDir(NvidiaLinAlgProfile profile) noexcept
	{
		return (profile == NvidiaLinAlgProfile::Rtx50) ? "linalg_k32_rtx50" : "linalg_k32";
	}

	constexpr bool IsNvidiaGb202DeviceId(uint32_t deviceId) noexcept
	{
		return deviceId >= 0x2B80u && deviceId <= 0x2BFFu;
	}

	constexpr NvidiaLinAlgProfileDecision SelectNvidiaLinAlgProfile(
		uint32_t deviceId, NvidiaLinAlgProfileOverride envOverride) noexcept
	{
		if (envOverride == NvidiaLinAlgProfileOverride::ForceRtx30)
			return { NvidiaLinAlgProfile::Rtx30, "env_rtx30" };
		if (envOverride == NvidiaLinAlgProfileOverride::ForceRtx50)
			return { NvidiaLinAlgProfile::Rtx50, "env_rtx50" };
		if (IsNvidiaGb202DeviceId(deviceId))
			return { NvidiaLinAlgProfile::Rtx50, "gb202_auto" };
		return { NvidiaLinAlgProfile::Rtx30, "default_rtx30" };
	}

	// v17r52: resolves whether native D3D12 WMMA is enabled for an AMD architecture and the UI tri-state:
	//   uiMode < 0 : Auto (INI key absent) -> RDNA 3 & RDNA 4 ON (primary under WMMA), Vulkan bridge fallback if unavailable
	//   uiMode == 0: UI unchecked (D3D12NativeWmma=false) -> Vulkan bridge fallback
	//   uiMode > 0 : UI checked (D3D12NativeWmma=true)
	// Env vars take precedence: XEFG_D3D12_NATIVE_WMMA=0 (or _RDNA3=0 on RDNA 3) wins over everything,
	// then XEFG_D3D12_NATIVE_WMMA=1 / _LINALG=1 / _AMD_EXT=1 force it on.
	constexpr bool ResolveD3D12NativeWmmaEnabled(
		AmdArch arch,
		int32_t uiMode,
		bool envOn,
		bool envOff,
		bool forceLinAlg,
		bool preferAmdExt) noexcept
	{
		if (envOff)
			return false;
		if (envOn || forceLinAlg || preferAmdExt)
			return true;
		if (uiMode == 0)
			return false;
		if (uiMode > 0)
			return true;
		return arch == AmdArch::Rdna4 || arch == AmdArch::Rdna3;
	}

	constexpr D3D12NativeWmmaCandidates OrderD3D12NativeWmmaBackends(
		AmdArch arch,
		bool amdExtEntryFound,
		bool hasAmdExtShaders,
		uint32_t highestShaderModel,
		bool waveSupported,
		bool hasLinAlgShaders,
		bool envOff,
		bool forceLinAlg,
		bool waveMmaS8Native = true,
		bool preferAmdExt = false,
		bool nativeOptIn = false,
		bool amdLinAlgUnlock = false) noexcept
	{
		D3D12NativeWmmaCandidates out{};
		if (envOff)
			return out;
		if (arch != AmdArch::Rdna3 && arch != AmdArch::Rdna4)
			return out;

		// v17r52: Both RDNA 4 (AmdDriverExt -> Sm610LinAlg) and RDNA 3 (AmdDriverExt via amd_ext_rdna3)
		// are ON by default as the primary WMMA backend, guarded by the 256/256 self-test and 17-PSO
		// pre-create with Vulkan bridge fallback. The caller turns it off via envOff (ResolveD3D12NativeWmmaEnabled).
		(void)preferAmdExt;
		(void)nativeOptIn;

		// AMD Adrenalin 26.20.12.04 exposes SM 6.10 on RX 7000 (RDNA 3) with tier 0 unless unlocked
		// by AmdLinAlgUnlock.asi (AMD_LINALG_UNLOCK=1); require RDNA 4, forceLinAlg, or RDNA 3 unlock mode.
		const bool canLinAlg =
			(arch == AmdArch::Rdna4 || forceLinAlg || (arch == AmdArch::Rdna3 && amdLinAlgUnlock)) &&
			SupportsD3D12LinAlgShaderModel(highestShaderModel) &&
			waveSupported && waveMmaS8Native && hasLinAlgShaders;
		const bool canAmdExt =
			!forceLinAlg && (arch == AmdArch::Rdna4 || arch == AmdArch::Rdna3) &&
			amdExtEntryFound && hasAmdExtShaders;

		if (arch == AmdArch::Rdna4)
		{
			// Prefer AmdDriverExt on RDNA 4 (no Agility SDK 1.621 needed, faster than LinAlg in NTE);
			// set XEFG_D3D12_NATIVE_WMMA_LINALG=1 (forceLinAlg) to test SM 6.10 LinAlg Wave64 directly.
			if (forceLinAlg)
			{
				if (canLinAlg) out.order[out.count++] = D3D12NativeWmmaBackend::Sm610LinAlg;
			}
			else
			{
				if (canAmdExt) out.order[out.count++] = D3D12NativeWmmaBackend::AmdDriverExt;
				if (canLinAlg) out.order[out.count++] = D3D12NativeWmmaBackend::Sm610LinAlg;
			}
			return out;
		}

		// RDNA 3: keep AmdDriverExt priority unless forceLinAlg requested; in AMD_LINALG_UNLOCK mode,
		// allow Sm610LinAlg as fallback (mandatory GPU self-test required).
		if (forceLinAlg)
		{
			if (canLinAlg) out.order[out.count++] = D3D12NativeWmmaBackend::Sm610LinAlg;
		}
		else
		{
			if (canAmdExt) out.order[out.count++] = D3D12NativeWmmaBackend::AmdDriverExt;
			if (amdLinAlgUnlock && canLinAlg) out.order[out.count++] = D3D12NativeWmmaBackend::Sm610LinAlg;
		}
		return out;
	}

	constexpr D3D12NativeWmmaBackend SelectD3D12NativeWmmaBackend(
		AmdArch arch,
		bool amdExtEntryFound,
		bool hasAmdExtShaders,
		uint32_t highestShaderModel,
		bool waveSupported,
		bool hasLinAlgShaders,
		bool envOff,
		bool forceLinAlg,
		bool waveMmaS8Native = true,
		bool preferAmdExt = false,
		bool nativeOptIn = false,
		bool amdLinAlgUnlock = false) noexcept
	{
		const auto candidates = OrderD3D12NativeWmmaBackends(
			arch, amdExtEntryFound, hasAmdExtShaders, highestShaderModel,
			waveSupported, hasLinAlgShaders, envOff, forceLinAlg, waveMmaS8Native, preferAmdExt, nativeOptIn, amdLinAlgUnlock);
		return candidates.count > 0 ? candidates.order[0] : D3D12NativeWmmaBackend::None;
	}

	// When native D3D12 WMMA degrades at runtime, RDNA 4 and discrete RDNA 3 should activate the
	// Vulkan WMMA bridge fallback; RDNA 3 iGPU (unless XEFG_RDNA3_IGPU_VK_WMMA=1) and RDNA 2 must
	// skip the Vulkan bridge and stay on D3D12 dot4 / DP4a.
	constexpr bool ShouldActivateVulkanBridgeOnNativeDegraded(
		AmdArch arch, bool isRdna3Igpu, bool forceRdna3IgpuVkWmma) noexcept
	{
		if (arch == AmdArch::Rdna2 || arch == AmdArch::Unknown)
			return false;
		if (arch == AmdArch::Rdna3 && isRdna3Igpu && !forceRdna3IgpuVkWmma)
			return false;
		return true;
	}

	// AMD driver ext root-signature override (u0, space2147420894) must only apply when the ported
	// WMMA route is actively enabled for this context; DP4a model 18 shares U-Net root signature
	// hashes with the ported layers and must keep its stock root signatures.
	constexpr bool ShouldOverrideRootSignature(
		bool nativeActive, bool backendAmdExt, bool routeEnabled, uint8_t layerIdx) noexcept
	{
		return nativeActive && backendAmdExt && routeEnabled && layerIdx != 0u;
	}

	struct WmmaDispatchGrid
	{
		uint32_t gx = 0u;
		uint32_t gy = 0u;
		uint32_t stockW = 0u;
		uint32_t stockH = 0u;
		bool ok = false;
	};

	// v17r58w: Compute replacement WMMA dispatch grid for a stock Dispatch(stockX, stockY, z).
	// When allowPartialTiles is true (AMD driver ext with StockBounds b1 root constants), uses
	// ceil(width / tileW) x ceil(height / tileH) and passes stockW/stockH so the shader clamps
	// output writes strictly to the stock grid bounds without ever falling back to stock+RS override.
	// When allowPartialTiles is false (3-param stock RS without b1), requires exact divisibility.
	constexpr WmmaDispatchGrid ComputeWmmaDispatchGrid(
		uint32_t stockX, uint32_t stockY,
		uint16_t intelW, uint16_t intelH,
		uint16_t tileW, uint16_t tileH,
		bool allowPartialTiles) noexcept
	{
		WmmaDispatchGrid out{};
		if (stockX == 0u || stockY == 0u || intelW == 0u || intelH == 0u || tileW == 0u || tileH == 0u)
			return out;
		const uint64_t width64 = static_cast<uint64_t>(stockX) * static_cast<uint64_t>(intelW);
		const uint64_t height64 = static_cast<uint64_t>(stockY) * static_cast<uint64_t>(intelH);
		if (width64 == 0u || height64 == 0u || width64 > 0xFFFFFFFFull || height64 > 0xFFFFFFFFull)
			return out;
		if (!allowPartialTiles && ((width64 % tileW) != 0u || (height64 % tileH) != 0u))
			return out;
		const uint64_t gx64 = (width64 + tileW - 1u) / tileW;
		const uint64_t gy64 = (height64 + tileH - 1u) / tileH;
		if (gx64 == 0u || gy64 == 0u || gx64 > 65535u || gy64 > 65535u)
			return out;
		out.gx = static_cast<uint32_t>(gx64);
		out.gy = static_cast<uint32_t>(gy64);
		out.stockW = static_cast<uint32_t>(width64);
		out.stockH = static_cast<uint32_t>(height64);
		out.ok = true;
		return out;
	}

	// v17r58x: Number of root parameters in the RTS0 part of a DXBC/DXIL container, or -1 when the blob has no
	// readable root signature. Container: "DXBC", hash[16], version, size, partCount, partOffsets[partCount];
	// each part: fourcc, size, data. RTS0 data: version, numParameters, ...
	inline int DxbcRootSignatureParamCount(const uint8_t* data, size_t size) noexcept
	{
		auto rd32 = [&](size_t off, uint32_t& v) noexcept -> bool {
			if (!data || off > size || size - off < 4u)
				return false;
			v = static_cast<uint32_t>(data[off]) | (static_cast<uint32_t>(data[off + 1]) << 8) |
				(static_cast<uint32_t>(data[off + 2]) << 16) | (static_cast<uint32_t>(data[off + 3]) << 24);
			return true;
		};
		if (!data || size < 32u || data[0] != 'D' || data[1] != 'X' || data[2] != 'B' || data[3] != 'C')
			return -1;
		uint32_t partCount = 0;
		if (!rd32(28u, partCount) || partCount > 64u)
			return -1;
		for (uint32_t i = 0; i < partCount; ++i)
		{
			uint32_t partOff = 0, fourcc = 0, partSize = 0, numParams = 0;
			if (!rd32(32u + 4u * i, partOff) || !rd32(partOff, fourcc) || !rd32(static_cast<size_t>(partOff) + 4u, partSize))
				return -1;
			if (fourcc != 0x30535452u) // 'R','T','S','0'
				continue;
			if (partSize < 8u || !rd32(static_cast<size_t>(partOff) + 12u, numParams))
				return -1;
			return numParams > 1024u ? -1 : static_cast<int>(numParams);
		}
		return -1;
	}

	// Init-time safety net: verify a context output resolution fits D3D12's 65535 group limit
	// for a WMMA layer tile before XeFG creates PSOs with the override root signature.
	constexpr bool WmmaLayerFitsGridLimit(
		uint32_t outputW, uint32_t outputH,
		uint16_t tileW, uint16_t tileH, uint16_t scaleDiv = 1u) noexcept
	{
		if (outputW == 0u || outputH == 0u || tileW == 0u || tileH == 0u || scaleDiv == 0u)
			return false;
		const uint64_t lw = (static_cast<uint64_t>(outputW) + scaleDiv - 1u) / scaleDiv;
		const uint64_t lh = (static_cast<uint64_t>(outputH) + scaleDiv - 1u) / scaleDiv;
		const uint64_t gx = (lw + tileW - 1u) / tileW;
		const uint64_t gy = (lh + tileH - 1u) / tileH;
		return gx > 0u && gy > 0u && gx <= 65535u && gy <= 65535u;
	}

	// Live frame-boundary A/B hotkey target (XEFG_AB_TOGGLE_KEY / XEFG_AB_TOGGLE_TARGET).
	enum class AbToggleTarget : uint8_t
	{
		Route = 0,
		UpSkipCache = 1,
		FlowLds = 2,
	};

	constexpr const char* AbToggleTargetName(AbToggleTarget target) noexcept
	{
		switch (target)
		{
		case AbToggleTarget::UpSkipCache: return "upskip_cache";
		case AbToggleTarget::FlowLds:     return "flow_lds";
		case AbToggleTarget::Route:
		default:                          return "route";
		}
	}

	inline AbToggleTarget ParseAbToggleTarget(std::wstring_view value) noexcept
	{
		value = Detail::TrimBlanks(value);
		if (Detail::SameWord(value, L"upskip") || Detail::SameWord(value, L"upskip_cache") || Detail::SameWord(value, L"1"))
			return AbToggleTarget::UpSkipCache;
		if (Detail::SameWord(value, L"flow") || Detail::SameWord(value, L"flow_lds") || Detail::SameWord(value, L"2"))
			return AbToggleTarget::FlowLds;
		return AbToggleTarget::Route;
	}

	// Parses Windows virtual-key names (F1..F24, Insert/Delete/Home/End/PageUp/PageDown/Pause/ScrollLock,
	// single A..Z or 0..9, decimal or 0x.. hex). Returns 0 when disabled or invalid.
	inline uint32_t ParseVirtualKeyCode(std::wstring_view value) noexcept
	{
		value = Detail::TrimBlanks(value);
		if (value.empty() || Detail::SameWord(value, L"0") || Detail::SameWord(value, L"off") || Detail::SameWord(value, L"none"))
			return 0u;
		if (Detail::SameWord(value, L"insert") || Detail::SameWord(value, L"ins"))       return 0x2Du;
		if (Detail::SameWord(value, L"delete") || Detail::SameWord(value, L"del"))       return 0x2Eu;
		if (Detail::SameWord(value, L"home"))                                            return 0x24u;
		if (Detail::SameWord(value, L"end"))                                             return 0x23u;
		if (Detail::SameWord(value, L"pageup") || Detail::SameWord(value, L"pgup"))      return 0x21u;
		if (Detail::SameWord(value, L"pagedown") || Detail::SameWord(value, L"pgdn"))    return 0x22u;
		if (Detail::SameWord(value, L"pause"))                                           return 0x13u;
		if (Detail::SameWord(value, L"scrolllock") || Detail::SameWord(value, L"scrlk")) return 0x91u;

		if (value.size() >= 2u && (value[0] == L'F' || value[0] == L'f'))
		{
			uint32_t num = 0u;
			bool ok = true;
			for (size_t i = 1u; i < value.size(); ++i)
			{
				if (value[i] < L'0' || value[i] > L'9') { ok = false; break; }
				num = num * 10u + static_cast<uint32_t>(value[i] - L'0');
			}
			if (ok && num >= 1u && num <= 24u)
				return 0x70u + (num - 1u);
		}

		if (value.size() == 1u)
		{
			const wchar_t c = value[0];
			if (c >= L'a' && c <= L'z') return static_cast<uint32_t>('A' + (c - L'a'));
			if (c >= L'A' && c <= L'Z') return static_cast<uint32_t>(c);
			if (c >= L'1' && c <= L'9') return static_cast<uint32_t>(c);
		}

		if (value.size() > 2u && value[0] == L'0' && (value[1] == L'x' || value[1] == L'X'))
		{
			uint32_t hex = 0u;
			for (size_t i = 2u; i < value.size(); ++i)
			{
				const wchar_t c = value[i];
				uint32_t d = 0u;
				if (c >= L'0' && c <= L'9')      d = static_cast<uint32_t>(c - L'0');
				else if (c >= L'a' && c <= L'f') d = 10u + static_cast<uint32_t>(c - L'a');
				else if (c >= L'A' && c <= L'F') d = 10u + static_cast<uint32_t>(c - L'A');
				else return 0u;
				hex = (hex << 4u) | d;
				if (hex > 0xFEu) return 0u;
			}
			return (hex >= 0x08u && hex <= 0xFEu) ? hex : 0u;
		}

		uint32_t dec = 0u;
		for (wchar_t c : value)
		{
			if (c < L'0' || c > L'9') return 0u;
			dec = dec * 10u + static_cast<uint32_t>(c - L'0');
			if (dec > 254u) return 0u;
		}
		return (dec >= 8u && dec <= 254u) ? dec : 0u;
	}

	// Tracks steady-state wmma_gpu_bench windows (full 300-batch windows only, skipping the initial
	// 60-batch warmup window) to detect >20% mid-context slowdowns (e.g. WDDM VRAM eviction).
	// Resets automatically when gen_frames changes (live 2x<->3x switch) or on context recreation.
	struct BenchRegressionMonitor
	{
		static constexpr uint32_t kMinFullWindowBatches = 300u;
		static constexpr double kSlowdownRatio = 1.20;
		static constexpr double kRearmRatio = 1.15;
		static constexpr uint32_t kMaxLogsPerBaseline = 2u;

		struct Decision
		{
			bool shouldLog = false;
			double bestAvgMs = 0.0;
			double ratio = 0.0;
		};

		uint32_t activeGenFrames = 0u;
		double bestAvgMs = 0.0;
		double lastLoggedAvgMs = 0.0;
		uint32_t logsEmitted = 0u;

		void Reset() noexcept
		{
			activeGenFrames = 0u;
			bestAvgMs = 0.0;
			lastLoggedAvgMs = 0.0;
			logsEmitted = 0u;
		}

		Decision Observe(uint32_t batches, uint32_t genFrames, double batchAvgMs) noexcept
		{
			if (batches < kMinFullWindowBatches || genFrames == 0u || !(batchAvgMs > 0.0))
				return {};

			if (activeGenFrames != genFrames)
			{
				activeGenFrames = genFrames;
				bestAvgMs = batchAvgMs;
				lastLoggedAvgMs = 0.0;
				logsEmitted = 0u;
				return {};
			}

			if (!(bestAvgMs > 0.0) || batchAvgMs < bestAvgMs)
			{
				bestAvgMs = batchAvgMs;
				return {};
			}

			if (logsEmitted < kMaxLogsPerBaseline && batchAvgMs > bestAvgMs * kSlowdownRatio)
			{
				if (logsEmitted == 0u || batchAvgMs > lastLoggedAvgMs * kRearmRatio)
				{
					++logsEmitted;
					lastLoggedAvgMs = batchAvgMs;
					return Decision{ true, bestAvgMs, batchAvgMs / bestAvgMs };
				}
			}

			return {};
		}
	};

	// GPU-vendor and graphics-API visibility policy for the ImGui settings overlay.
	// Hides unsupported vendor/API controls (e.g. AMD WMMA & Anti-Lag on NVIDIA/Intel,
	// Vulkan-only pacing on D3D12, D3D12-only DRED/WMMA-bridge on Vulkan) while keeping
	// all controls visible before GPU vendor detection completes (gpuVendorId == 0).
	struct UiFeatureVisibility
	{
		bool showVulkanPacing     = true; // Auto VRR, Vulkan MFG 3x+ source pacing, Pacing spinlock sleep
		bool showVulkanAmdAntiLag = true; // AMD Anti-Lag 2 (Vulkan)
		bool showD3D12Diagnostics = true; // Force DRED (DX12)
		bool showAmdWmmaD3D12     = true; // Hardware WMMA acceleration (D3D12), WMMA GPU queue, Per-layer AI timing
		bool showAmdWmmaTuning    = true; // WMMA GPU bench, Flow LDS buffering, UpSkip 10x10 LDS cache
		bool showAmdFlipMeter     = true; // AMD RDNA 4 Flip Meter (6x) registry section (D3D12 AMD only)
	};

	constexpr UiFeatureVisibility ComputeUiFeatureVisibility(
		uint32_t gpuVendorId, bool isD3D12, bool isVulkan, bool wmmaDisabled, bool isWineOrProton = false) noexcept
	{
		const bool knownVendor = (gpuVendorId != 0u);
		const bool isAmd = !knownVendor || (gpuVendorId == 0x1002u);
		const bool amdWmma = isAmd && !wmmaDisabled;
		UiFeatureVisibility v{};
		v.showVulkanPacing     = !isD3D12;
		v.showVulkanAmdAntiLag = !isD3D12 && isAmd;
		v.showD3D12Diagnostics = !isVulkan && !isWineOrProton;
		v.showAmdWmmaD3D12     = !isVulkan && amdWmma;
		v.showAmdWmmaTuning    = amdWmma;
		v.showAmdFlipMeter     = !isVulkan && !isWineOrProton && isAmd;
		return v;
	}

	// Color format class & HUDless compatibility policy (shared across DX12, Vulkan, and unit tests).
	enum class ColorFormatClass : uint8_t
	{
		Unknown = 0,
		Sdr8 = 1,   // R8G8B8A8 / B8G8R8A8 / B8G8R8X8
		Sdr10 = 2,  // R10G10B10A2 (non-HDR10)
		Fp16 = 3,   // R16G16B16A16_FLOAT
		Hdr10 = 4,  // R10G10B10A2 with HDR10/PQ
	};

	inline const char* ColorFormatClassName(ColorFormatClass cls) noexcept
	{
		switch (cls)
		{
		case ColorFormatClass::Sdr8:  return "sdr_8bit";
		case ColorFormatClass::Sdr10: return "sdr_10bit";
		case ColorFormatClass::Fp16:  return "fp16";
		case ColorFormatClass::Hdr10: return "hdr10";
		default:                      return "unknown";
		}
	}

	constexpr ColorFormatClass ClassifyDxgiColorFormat(uint32_t dxgiFormat, bool isHdr10 = false) noexcept
	{
		switch (dxgiFormat)
		{
		case 27u: // DXGI_FORMAT_R8G8B8A8_TYPELESS
		case 28u: // DXGI_FORMAT_R8G8B8A8_UNORM
		case 29u: // DXGI_FORMAT_R8G8B8A8_UNORM_SRGB
		case 87u: // DXGI_FORMAT_B8G8R8A8_UNORM
		case 88u: // DXGI_FORMAT_B8G8R8X8_UNORM
		case 90u: // DXGI_FORMAT_B8G8R8A8_TYPELESS
		case 91u: // DXGI_FORMAT_B8G8R8A8_UNORM_SRGB
		case 92u: // DXGI_FORMAT_B8G8R8X8_TYPELESS
		case 93u: // DXGI_FORMAT_B8G8R8X8_UNORM_SRGB
			return ColorFormatClass::Sdr8;
		case 23u: // DXGI_FORMAT_R10G10B10A2_TYPELESS
		case 24u: // DXGI_FORMAT_R10G10B10A2_UNORM
			return isHdr10 ? ColorFormatClass::Hdr10 : ColorFormatClass::Sdr10;
		case 10u: // DXGI_FORMAT_R16G16B16A16_FLOAT
			return ColorFormatClass::Fp16;
		default:
			return ColorFormatClass::Unknown;
		}
	}

	constexpr ColorFormatClass ClassifyVkColorFormat(uint32_t vkFormat, bool isHdr10 = false) noexcept
	{
		switch (vkFormat)
		{
		case 37u: // VK_FORMAT_R8G8B8A8_UNORM
		case 43u: // VK_FORMAT_R8G8B8A8_SRGB
		case 44u: // VK_FORMAT_B8G8R8A8_UNORM
		case 50u: // VK_FORMAT_B8G8R8A8_SRGB
		case 51u: // VK_FORMAT_A8B8G8R8_UNORM_PACK32
		case 57u: // VK_FORMAT_A8B8G8R8_SRGB_PACK32
			return ColorFormatClass::Sdr8;
		case 58u: // VK_FORMAT_A2R10G10B10_UNORM_PACK32
		case 64u: // VK_FORMAT_A2B10G10R10_UNORM_PACK32
			return isHdr10 ? ColorFormatClass::Hdr10 : ColorFormatClass::Sdr10;
		case 97u: // VK_FORMAT_R16G16B16A16_SFLOAT
			return ColorFormatClass::Fp16;
		default:
			return ColorFormatClass::Unknown;
		}
	}

	enum class HudlessMismatchReason : uint8_t
	{
		None = 0,
		FormatClass = 1,
		Size = 2,
		FormatClassAndSize = 3,
	};

	inline const char* HudlessMismatchReasonName(HudlessMismatchReason reason) noexcept
	{
		switch (reason)
		{
		case HudlessMismatchReason::FormatClass:        return "format_class";
		case HudlessMismatchReason::Size:               return "size";
		case HudlessMismatchReason::FormatClassAndSize: return "format_class|size";
		default:                                        return "none";
		}
	}

	constexpr HudlessMismatchReason CheckHudlessCompatibility(
		ColorFormatClass hudlessClass, uint32_t hudlessRawFormat, uint32_t hudlessWidth, uint32_t hudlessHeight,
		ColorFormatClass backbufferClass, uint32_t backbufferRawFormat, uint32_t backbufferSubrectWidth, uint32_t backbufferSubrectHeight) noexcept
	{
		const bool exactSameFormat = (hudlessRawFormat != 0u && hudlessRawFormat == backbufferRawFormat);
		const bool formatMismatch = !exactSameFormat &&
			((hudlessClass == ColorFormatClass::Unknown) ||
			 (backbufferClass == ColorFormatClass::Unknown) ||
			 (hudlessClass != backbufferClass));
		const bool sizeMismatch = (hudlessWidth == 0u || hudlessHeight == 0u ||
			backbufferSubrectWidth == 0u || backbufferSubrectHeight == 0u ||
			hudlessWidth != backbufferSubrectWidth || hudlessHeight != backbufferSubrectHeight);
		if (formatMismatch && sizeMismatch)
			return HudlessMismatchReason::FormatClassAndSize;
		if (formatMismatch)
			return HudlessMismatchReason::FormatClass;
		if (sizeMismatch)
			return HudlessMismatchReason::Size;
		return HudlessMismatchReason::None;
	}

	struct Subrect2D
	{
		uint32_t baseX{0};
		uint32_t baseY{0};
		uint32_t width{0};
		uint32_t height{0};

		constexpr bool operator==(const Subrect2D&) const = default;
	};

	constexpr Subrect2D ResolveOutputInterpolatedSubrect(
		uint32_t outBaseX, uint32_t outBaseY, uint32_t outWidth, uint32_t outHeight,
		bool hasOutBaseX, bool hasOutBaseY, bool hasOutWidth, bool hasOutHeight,
		const Subrect2D& backbufferSubrect,
		uint32_t outputResWidth, uint32_t outputResHeight) noexcept
	{
		Subrect2D r{
			hasOutBaseX ? outBaseX : backbufferSubrect.baseX,
			hasOutBaseY ? outBaseY : backbufferSubrect.baseY,
			(hasOutWidth && outWidth > 0u) ? outWidth : backbufferSubrect.width,
			(hasOutHeight && outHeight > 0u) ? outHeight : backbufferSubrect.height,
		};
		if (outputResWidth == 0u || outputResHeight == 0u)
			return r;
		if (r.width == 0u || r.height == 0u || r.baseX >= outputResWidth || r.baseY >= outputResHeight)
		{
			r.baseX = 0u;
			r.baseY = 0u;
			r.width = outputResWidth;
			r.height = outputResHeight;
			return r;
		}
		r.width = (std::min)(r.width, outputResWidth - r.baseX);
		r.height = (std::min)(r.height, outputResHeight - r.baseY);
		return r;
	}

	constexpr bool IsStrictSubrect(const Subrect2D& subrect, uint32_t resourceWidth, uint32_t resourceHeight) noexcept
	{
		return subrect.width > 0u && subrect.height > 0u &&
			(subrect.baseX != 0u || subrect.baseY != 0u ||
			 subrect.width != resourceWidth || subrect.height != resourceHeight);
	}

	// ---- v17r60: Linux/RADV coopmat instrumentation & opt-in tuning ----

	// Opt-in coopmat tuning (WG_SWIZZLE + resolution-based Flow tile_h + startup parity check).
	// Default OFF; XEFG_COOPMAT_TUNE env var overrides the ini key CoopMatTune.
	inline bool ResolveCoopMatTune(std::wstring_view envValue, bool uiEnabled) noexcept
	{
		if (IsOnWord(envValue))
			return true;
		if (IsOffWord(envValue))
			return false;
		return uiEnabled;
	}

	// Specialization constant WG_SWIZZLE (band width in workgroups; 0 = linear no-swizzle, 2..32 = vertical band width).
	// Default is 8 when tune is OFF (stock behavior), 4 when tune is ON unless overridden via XEFG_COOPMAT_SWIZZLE.
	inline uint32_t ParseCoopMatSwizzle(std::wstring_view envValue, bool tuneEnabled) noexcept
	{
		if (!tuneEnabled)
			return 8u;
		while (!envValue.empty() && (envValue.front() == L' ' || envValue.front() == L'\t'))
			envValue.remove_prefix(1);
		while (!envValue.empty() && (envValue.back() == L' ' || envValue.back() == L'\t'))
			envValue.remove_suffix(1);
		if (!envValue.empty())
		{
			if (IsOffWord(envValue))
				return 0u;
			uint32_t val = 0u;
			bool valid = true;
			for (wchar_t c : envValue)
			{
				if (c < L'0' || c > L'9')
				{
					valid = false;
					break;
				}
				val = val * 10u + static_cast<uint32_t>(c - L'0');
				if (val > 32u)
				{
					val = 32u;
					break;
				}
			}
			if (valid)
				return val == 1u ? 0u : val;
		}
		return 4u;
	}

	// Resolution-based tile_h selection for the 5 Flow kernels when opt-in tuning is enabled.
	// ~1080p (<= 2048): tile_h=4 for higher CU occupancy; ~1440p (<= 3072): tile_h=8; ~4K+ (> 3072): tile_h=16.
	constexpr uint32_t SelectFlowTileHForWidth(uint32_t outputWidth, bool tuneEnabled) noexcept
	{
		if (!tuneEnabled || outputWidth == 0u)
			return 8u;
		if (outputWidth <= 2048u)
			return 4u;
		if (outputWidth <= 3072u)
			return 8u;
		return 16u;
	}

	struct CoopMatLayerShape
	{
		uint8_t family;      // 0=Pool, 1=Decoder, 2=Flow
		uint8_t inBlocks;    // 16-ch input blocks (Flow: LAYER_IN steps of 16 ch)
		uint8_t outBlocks;   // 16-ch output blocks (Flow: gridZ * 2 blocks = gridZ * 32 ch)
		uint8_t pool2x2;     // 1 if conv runs at 2x output res before 2x2 max-pool
	};

	// Exact 17-layer table matching xefg_cuda::kLayers and tools/GenerateXeFgCoopMat.py
	inline constexpr std::array<CoopMatLayerShape, 17> kCoopMatLayerShapes = {{
		{0,  1,  1, 1}, // 1:  aa016078 / L_aa016078
		{0,  1,  2, 1}, // 2:  198d6bf8 / L_198d6bf8
		{0,  2,  4, 1}, // 3:  dcd8becf / L_dcd8becf
		{0,  4,  8, 1}, // 4:  efbe3788 / L_efbe3788
		{0,  8,  4, 0}, // 5:  50f0c205 / L_50f0c205
		{0,  4,  2, 0}, // 6:  a3c3caa1 / L_a3c3caa1
		{0,  1,  1, 0}, // 7:  9481d452 / L_9481d452
		{0,  2,  1, 0}, // 8:  06e97933 / L_06e97933
		{1,  1,  1, 0}, // 9:  3ed03daf / L_3ed03daf
		{1,  4,  4, 0}, // 10: 748b0baf / L_748b0baf
		{1,  2,  2, 0}, // 11: cb391582 / L_cb391582
		{2, 14, 14, 0}, // 12: fc1b8a04 / L_fc1b8a04 (zsplit=7 * 2x16 = 14 blocks = 224 ch)
		{2, 14, 14, 0}, // 13: 3459485  / L_3459485
		{2, 14, 14, 0}, // 14: 3452733  / L_3452733
		{2,  4,  4, 0}, // 15: 55e5d6b9 / L_flow16_acc17 (zsplit=2 * 2x16 = 4 blocks = 64 ch)
		{2,  4,  4, 0}, // 16: 34517926 / L_flow16_acc17
		{2,  4,  4, 0}, // 17: 3453044  / L_3453044
	}};

	// Total int8 multiply-add operations (2 ops per MAC, 3x3 = 9 taps) for one dispatch of a coopmat layer.
	constexpr uint64_t ComputeCoopMatLayerOps(uint8_t layer1Based, uint32_t outW, uint32_t outH) noexcept
	{
		if (layer1Based == 0u || layer1Based > kCoopMatLayerShapes.size() || outW == 0u || outH == 0u)
			return 0u;
		const auto& s = kCoopMatLayerShapes[layer1Based - 1u];
		const uint64_t pixels = static_cast<uint64_t>(outW) * static_cast<uint64_t>(outH) * (s.pool2x2 ? 4ULL : 1ULL);
		const uint64_t inCh = static_cast<uint64_t>(s.inBlocks) * 16ULL;
		const uint64_t outCh = static_cast<uint64_t>(s.outBlocks) * 16ULL;
		return pixels * 9ULL * inCh * outCh * 2ULL;
	}

	// Achieved throughput in TOPS (1 TOPS = 1e12 ops/s = 1e6 ops/us).
	constexpr double ComputeCoopMatTops(uint64_t totalOps, double elapsedUs) noexcept
	{
		if (totalOps == 0u || !(elapsedUs > 0.0))
			return 0.0;
		return static_cast<double>(totalOps) / (elapsedUs * 1e6);
	}

	// Always-on low-overhead sampled per-layer timing window (1 batch in 300, emitted every 10 s).
	struct CoopLayerUsWindow
	{
		static constexpr uint32_t kLayers = 17u;
		static constexpr uint32_t kSampleInterval = 300u;
		static constexpr uint64_t kReportIntervalMs = 10000u;

		struct Entry
		{
			uint8_t layer = 0;
			double usPerBatch = 0.0;
			double tops = 0.0;
		};

		struct Report
		{
			bool ready = false;
			uint32_t samples = 0;
			double totalUs = 0.0;
			double totalTops = 0.0;
			uint32_t entryCount = 0;
			std::array<Entry, kLayers> entries{};
		};

		std::array<double, kLayers> sumUs{};
		std::array<uint64_t, kLayers> sumOps{};
		std::array<uint32_t, kLayers> launches{};
		uint32_t samples = 0;
		uint64_t windowStartMs = 0;
		bool hasStartMs = false;

		static constexpr bool ShouldSample(uint64_t batchIndex) noexcept
		{
			return (batchIndex % kSampleInterval) == 0u;
		}

		void Reset(uint64_t nowMs = 0u) noexcept
		{
			sumUs.fill(0.0);
			sumOps.fill(0u);
			launches.fill(0u);
			samples = 0;
			windowStartMs = nowMs;
			hasStartMs = (nowMs != 0u);
		}

		void AddLaunch(uint8_t layer, double elapsedUs, uint32_t outW, uint32_t outH) noexcept
		{
			if (layer == 0u || layer > kLayers || !(elapsedUs >= 0.0) || elapsedUs > 1e6)
				return;
			const uint32_t idx = layer - 1u;
			sumUs[idx] += elapsedUs;
			sumOps[idx] += ComputeCoopMatLayerOps(layer, outW, outH);
			++launches[idx];
		}

		Report EndSampledBatch(uint64_t nowMs) noexcept
		{
			Report rep{};
			if (!hasStartMs)
			{
				windowStartMs = nowMs;
				hasStartMs = true;
			}
			++samples;
			if (nowMs < windowStartMs || (nowMs - windowStartMs) < kReportIntervalMs)
				return rep;

			double totalUs = 0.0;
			uint64_t totalOps = 0u;
			for (uint32_t i = 0; i < kLayers; ++i)
			{
				totalUs += sumUs[i];
				totalOps += sumOps[i];
			}

			rep.ready = true;
			rep.samples = samples;
			rep.totalUs = totalUs / static_cast<double>(samples);
			rep.totalTops = ComputeCoopMatTops(totalOps, totalUs);
			for (uint32_t i = 0; i < kLayers; ++i)
			{
				if (launches[i] == 0u)
					continue;
				Entry& e = rep.entries[rep.entryCount++];
				e.layer = static_cast<uint8_t>(i + 1u);
				e.usPerBatch = sumUs[i] / static_cast<double>(samples);
				e.tops = ComputeCoopMatTops(sumOps[i], sumUs[i]);
			}
			std::stable_sort(rep.entries.begin(), rep.entries.begin() + rep.entryCount,
				[](const Entry& a, const Entry& b) noexcept { return a.usPerBatch > b.usPerBatch; });

			Reset(nowMs);
			return rep;
		}
	};

	// v17r122b: Defer NVIDIA SM 6.10 LinAlg K32 shader load + mandatory selftest + 17-PSO precreate
	// during startup when CUDA is already active and neither env nor UI explicitly requests WMMA.
	// AMD RDNA 2/3/4 and Intel are never deferred.
	constexpr bool ShouldDeferNvidiaLinAlg(uint32_t vendorId, bool cudaOk, bool envForceWmma, int32_t uiMode) noexcept
	{
		if (vendorId != 0x10DEu)
			return false;
		if (!cudaOk)
			return false;
		if (envForceWmma)
			return false;
		if (uiMode > 0)
			return false;
		return true;
	}

	enum class NvidiaLinAlgDeferredState : uint8_t
	{
		NotStarted = 0,
		Ready = 1,
		Failed = 2,
	};

	struct NvidiaLinAlgEnsureOutcome
	{
		bool ready = false;
		bool ranNow = false;
		NvidiaLinAlgDeferredState state = NvidiaLinAlgDeferredState::NotStarted;
	};

	struct NvidiaLinAlgDeferredMachine
	{
		NvidiaLinAlgDeferredState state = NvidiaLinAlgDeferredState::NotStarted;
		uint32_t runCount = 0u;

		void Reset(NvidiaLinAlgDeferredState initial = NvidiaLinAlgDeferredState::NotStarted) noexcept
		{
			state = initial;
			runCount = (initial == NvidiaLinAlgDeferredState::NotStarted) ? 0u : 1u;
		}

		template <typename InitFn>
		NvidiaLinAlgEnsureOutcome Ensure(InitFn&& initFn) noexcept(noexcept(initFn()))
		{
			if (state == NvidiaLinAlgDeferredState::Ready)
				return { true, false, state };
			if (state == NvidiaLinAlgDeferredState::Failed)
				return { false, false, state };
			++runCount;
			const bool ok = static_cast<bool>(initFn());
			state = ok ? NvidiaLinAlgDeferredState::Ready : NvidiaLinAlgDeferredState::Failed;
			return { ok, true, state };
		}
	};

	// v17r126: XEFG_VK_PACING=force must never double-pace on top of hardware present metering.
	enum class PacingMode : uint8_t
	{
		Off = 0,
		Auto = 1,
		Force = 2,
	};

	constexpr bool ResolveCpuPacer(PacingMode env, bool hwPacing) noexcept
	{
		if (env == PacingMode::Off)
			return false;
		if (hwPacing)
			return false;
		return true;
	}

	// W1: Delta-FG rewritten warp shader (Rdna2Warp -DOPTICAL) replacing ONLY program 7423 on xvk/RADV.
	inline constexpr uint32_t kDeltaWarpProgramId = 7423u;
	inline constexpr char kDeltaWarpDxilSha256[] =
		"4d0dee8aaa33801a863bd9b531a6713e770d33d2168dbf9dcb7d06ef31301b26";
	inline constexpr uint32_t kDeltaWarpPushConstantBytes = 204u;
	inline constexpr uint32_t kDeltaWarpVendorAmd = 0x1002u;
	inline constexpr uint32_t kDeltaWarpDriverMesaRadv = 3u; // VK_DRIVER_ID_MESA_RADV
	inline constexpr uint32_t kDeltaWarpMinApiVersion = (1u << 22) | (3u << 12); // VK_API_VERSION_1_3
	// W1b: D3D12 HLSL DeltaWarp replacing Intel DXIL 4d0dee8a (42068 B).
	inline constexpr size_t kDeltaWarpDxilBytes = 42068u;
	inline constexpr uint64_t kDeltaWarpDxilFnv1a64 = 0x650b97d5a03a5927ULL;
	inline constexpr uint32_t kDeltaWarpD3d12MinShaderModel = 0x64u; // D3D_SHADER_MODEL_6_4
	// W16: All 8 depth-bearing warp variants (Model 18: 7423/7417/7444/7420, Model 16: 7472/7445/7440/7478).
	inline constexpr uint32_t kDeltaWarpVendorNvidia = 0x10DEu;
	inline constexpr const char* kDeltaWarpD3d12CrashLatchFile = "rewritten_warp_d3d12_crash_latch.txt";
	inline constexpr uint64_t kDeltaWarpD3d12CrashLatchClearExecutes = 600u;

	struct DeltaWarpVariantInfo
	{
		uint32_t program = 0u;
		const char* dxilSha256 = "";
		uint64_t dxilFnv1a64 = 0u;
		size_t dxilBytes = 0u;
		uint8_t model = 18u;
		bool packed = false;
		bool holeMinus = false;
		const char* spvFile = "";
		const char* dxilFile = "";
	};

	inline constexpr std::array<DeltaWarpVariantInfo, 8> kDeltaWarpVariants = {{
		{ 7423u, "4d0dee8aaa33801a863bd9b531a6713e770d33d2168dbf9dcb7d06ef31301b26", 0x650b97d5a03a5927ULL, 42068u, 18u, false, false, "DeltaWarp7423.spv", "DeltaWarp4d0dee8a.dxil" },
		{ 7417u, "4008095b006a59498f5b2837a27de6b0dad86c149d2092eb95e50602d57bdc9f", 0ULL,                  0u,     18u, false, true,  "DeltaWarp7417.spv", "DeltaWarp4008095b.dxil" },
		{ 7444u, "8c72d23e11db839d7b34941e2db85118003aeaa69f26b7b5cc201b14ad4ccd96", 0ULL,                  0u,     18u, true,  false, "DeltaWarp7444.spv", "DeltaWarp8c72d23e.dxil" },
		{ 7420u, "41fdd0aa080e72f044820d6a11579033443ba06a5263847de24ac163a4f08df6", 0ULL,                  0u,     18u, true,  true,  "DeltaWarp7420.spv", "DeltaWarp41fdd0aa.dxil" },
		{ 7472u, "e6800a53087cd6cae5818f27645dbbac203c61ca016b2d4e928204e4fd9dd877", 0ULL,                  49580u, 16u, false, false, "DeltaWarp7472.spv", "DeltaWarpe6800a53.dxil" },
		{ 7445u, "8cb7e938320fb1f189d62959e2d937eb24f9a7a1e0041d45d16b2243db6ea776", 0ULL,                  49580u, 16u, false, true,  "DeltaWarp7445.spv", "DeltaWarp8cb7e938.dxil" },
		{ 7440u, "8bde7db0638cb99e399b6d250b2c0ce5174d28085e25ee8bd4b534c85f96ec9b", 0ULL,                  49372u, 16u, true,  false, "DeltaWarp7440.spv", "DeltaWarp8bde7db0.dxil" },
		{ 7478u, "f5326c8b3443b6d62911e30012de1497e5d039f8310c0164fd56d1b456d0434a", 0ULL,                  49372u, 16u, true,  true,  "DeltaWarp7478.spv", "DeltaWarpf5326c8b.dxil" },
	}};

	struct DeltaWarpBindingPair
	{
		uint32_t deltaBinding;
		uint32_t forkBinding;
	};

	inline constexpr std::array<DeltaWarpBindingPair, 16> kDeltaWarpBindingMap = {{
		{ 0u, 0u },     // t0  optical flow SSBO
		{ 2u, 2u },     // t2  frame A sampled image
		{ 3u, 3u },     // t3  frame B sampled image
		{ 4u, 4u },     // t4  motion vector sampled image
		{ 5u, 5u },     // t5  depth sampled image
		{ 6u, 6u },     // t6  noise/threshold sampled image
		{ 8u, 8u },     // t8  projected MV SSBO
		{ 20u, 64u },   // u0  U-Net input storage image
		{ 21u, 65u },   // u1  optical flow warp A storage image
		{ 22u, 66u },   // u2  optical flow warp B storage image
		{ 23u, 67u },   // u3  MV warp A storage image
		{ 24u, 68u },   // u4  MV warp B storage image
		{ 30u, 192u },  // s0  sampler
		{ 41u, 130u },  // b2  weights UBO
		{ 42u, 131u },  // b3  scale UBO
		{ 43u, 132u },  // b4  bias UBO
	}};

	struct DeltaWarpGateInput
	{
		uint32_t vendorId = 0u;
		uint32_t driverId = 0u;
		uint32_t apiVersion = 0u;
		uint32_t maxPushConstantsSize = 0u;
		bool storageImageWriteWithoutFormat = false;
		uint32_t minSubgroupSize = 0u;
		uint32_t maxSubgroupSize = 0u;
		bool requiredSubgroupComputeStage = false;
		bool dotPreferred = false;
		bool iniEnabled = true;
		const char* envOverride = nullptr; // XEFG_DELTA_WARP
		// VulkanWarpAnyAmd: AMD's own drivers and GPUs nobody measured, off by default. The crash latch only covers these.
		bool allowUntested = false;
		bool crashLatched = false;
		bool dotAccelerated = false; // the device runs packed signed dot products in hardware
		// A driver that draws on the CPU, as the tests' one does. The lanes and the dot products are asked for because of the speed: none of
		// these shaders has a subgroup operation, and Vulkan 1.3 has the dot products everywhere
		bool softwareDevice = false;
	};

	struct DeltaWarpGateDecision
	{
		bool enabled = false;
		const char* reason = "unknown";
	};

	namespace detail
	{
		constexpr bool DeltaWarpEqualsAsciiIgnoreCase(std::string_view a, std::string_view b) noexcept
		{
			if (a.size() != b.size()) return false;
			for (size_t i = 0; i < a.size(); ++i)
			{
				char ca = a[i];
				char cb = b[i];
				if (ca >= 'A' && ca <= 'Z') ca = static_cast<char>(ca - 'A' + 'a');
				if (cb >= 'A' && cb <= 'Z') cb = static_cast<char>(cb - 'A' + 'a');
				if (ca != cb) return false;
			}
			return true;
		}

		constexpr int ParseDeltaWarpBoolEnv(const char* raw) noexcept
		{
			if (!raw || raw[0] == '\0') return -1;
			std::string_view sv(raw);
			while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t')) sv.remove_prefix(1);
			while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t')) sv.remove_suffix(1);
			if (sv.empty()) return -1;
			if (sv == "0" || DeltaWarpEqualsAsciiIgnoreCase(sv, "false") ||
				DeltaWarpEqualsAsciiIgnoreCase(sv, "off") || DeltaWarpEqualsAsciiIgnoreCase(sv, "no"))
				return 0;
			if (sv == "1" || DeltaWarpEqualsAsciiIgnoreCase(sv, "true") ||
				DeltaWarpEqualsAsciiIgnoreCase(sv, "on") || DeltaWarpEqualsAsciiIgnoreCase(sv, "yes"))
				return 1;
			return -1;
		}

		inline bool IsLowerHex64(std::string_view s) noexcept
		{
			if (s.size() != 64u) return false;
			for (char c : s)
			{
				const bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
				if (!ok) return false;
			}
			return true;
		}

		inline bool ExtractJsonStringField(std::string_view json, std::string_view key, std::string& out)
		{
			const std::string needle = "\"" + std::string(key) + "\"";
			size_t pos = json.find(needle);
			if (pos == std::string_view::npos) return false;
			pos = json.find(':', pos + needle.size());
			if (pos == std::string_view::npos) return false;
			++pos;
			while (pos < json.size() && (json[pos] == ' ' || json[pos] == '\t' || json[pos] == '\r' || json[pos] == '\n')) ++pos;
			if (pos >= json.size() || json[pos] != '"') return false;
			++pos;
			const size_t end = json.find('"', pos);
			if (end == std::string_view::npos) return false;
			out.assign(json.substr(pos, end - pos));
			return true;
		}

		inline bool ExtractJsonUintField(std::string_view json, std::string_view key, uint64_t& out) noexcept
		{
			const std::string needle = "\"" + std::string(key) + "\"";
			size_t pos = json.find(needle);
			if (pos == std::string_view::npos) return false;
			pos = json.find(':', pos + needle.size());
			if (pos == std::string_view::npos) return false;
			++pos;
			while (pos < json.size() && (json[pos] == ' ' || json[pos] == '\t' || json[pos] == '\r' || json[pos] == '\n')) ++pos;
			if (pos >= json.size() || json[pos] < '0' || json[pos] > '9') return false;
			uint64_t val = 0u;
			while (pos < json.size() && json[pos] >= '0' && json[pos] <= '9')
			{
				const uint64_t d = static_cast<uint64_t>(json[pos] - '0');
				if (val > (UINT64_MAX - d) / 10u) return false;
				val = val * 10u + d;
				++pos;
			}
			out = val;
			return true;
		}

		inline bool ExtractJsonBoolField(std::string_view json, std::string_view key, bool& out) noexcept
		{
			const std::string needle = "\"" + std::string(key) + "\"";
			size_t pos = json.find(needle);
			if (pos == std::string_view::npos) return false;
			pos = json.find(':', pos + needle.size());
			if (pos == std::string_view::npos) return false;
			++pos;
			while (pos < json.size() && (json[pos] == ' ' || json[pos] == '\t' || json[pos] == '\r' || json[pos] == '\n')) ++pos;
			if (json.substr(pos, 4u) == "true") { out = true; return true; }
			if (json.substr(pos, 5u) == "false") { out = false; return true; }
			return false;
		}
	} // namespace detail

	constexpr DeltaWarpGateDecision ResolveDeltaWarpGate(const DeltaWarpGateInput& in) noexcept
	{
		const int envVal = detail::ParseDeltaWarpBoolEnv(in.envOverride);
		if (envVal == 0)
			return { false, "env_off" };
		if (!in.iniEnabled && envVal != 1)
			return { false, "env_off" };
		const bool amd = in.vendorId == kDeltaWarpVendorAmd; // the only one it was measured on. Any other needs allowUntested (Delta-FG Build 70)
		if (!amd && !in.allowUntested)
			return { false, "not_amd" };
		const bool tested = amd && in.driverId == kDeltaWarpDriverMesaRadv && in.dotPreferred;
		if (in.driverId != kDeltaWarpDriverMesaRadv && !in.allowUntested)
			return { false, "not_radv" };
		if (!tested && in.allowUntested && in.crashLatched)
			return { false, "latched" };
		if (in.apiVersion < kDeltaWarpMinApiVersion)
			return { false, "api_below_1_3" };
		if (in.maxPushConstantsSize < kDeltaWarpPushConstantBytes)
			return { false, "push_constants_too_small" };
		if (!in.storageImageWriteWithoutFormat)
			return { false, "no_write_without_format" };
		if (in.softwareDevice && in.allowUntested)
			return { true, "ok_untested" };
		if (!(in.minSubgroupSize <= 32u && in.maxSubgroupSize >= 32u && in.requiredSubgroupComputeStage))
			return { false, "no_subgroup32" };
		if (!in.dotPreferred && !(in.allowUntested && in.dotAccelerated))
			return { false, "dot_not_preferred" };
		return { true, tested ? "ok" : "ok_untested" };
	}

	struct DeltaWarpD3d12GateInput
	{
		uint32_t vendorId = 0u;
		bool shaderModelQueryOk = false;
		uint32_t highestShaderModel = 0u; // D3D_SHADER_MODEL (0x64 = SM 6.4)
		bool waveQueryOk = false;
		uint32_t waveLaneCountMin = 0u;
		uint32_t waveLaneCountMax = 0u;
		bool isXvkDevice = false;
		bool isXmxPort = false;
		bool programLoaded = false;
		bool warpVerified = false; // manifest.json d3d12_warp_verified
		bool iniEnabled = false;   // RewrittenWarpD3D12
		bool softwareTest = false; // the workflow's, on Windows' software renderer (WarpTimes.h)
		const char* envOverride = nullptr; // XEFG_DELTA_WARP
	};

	constexpr DeltaWarpGateDecision ResolveDeltaWarpD3d12Gate(const DeltaWarpD3d12GateInput& in) noexcept
	{
		const int envVal = detail::ParseDeltaWarpBoolEnv(in.envOverride);
		if (envVal == 0)
			return { false, "env_off" };
		if (!in.iniEnabled && envVal != 1)
			return { false, "off_in_menu" };
		// Hardware and route gates are never bypassed by XEFG_DELTA_WARP=1.
		if (in.isXvkDevice)
			return { false, "vulkan_route" };
		if (in.isXmxPort)
			return { false, "xmx_port" };
		if (in.vendorId != kDeltaWarpVendorAmd && !in.softwareTest)
			return { false, "not_amd" };
		if (!in.shaderModelQueryOk || in.highestShaderModel < kDeltaWarpD3d12MinShaderModel)
			return { false, "sm" };
		if (in.softwareTest)
			return { in.programLoaded, in.programLoaded ? "software_test" : "no_program" };
		if (!in.waveQueryOk || !(in.waveLaneCountMin <= 32u && in.waveLaneCountMax >= 32u))
			return { false, "wave" };
		if (!in.programLoaded)
			return { false, "no_program" };
		if (!in.warpVerified)
			return { true, "on_unverified" };
		return { true, "ok" };
	}

	constexpr int FindDeltaWarpVariantIndexByProgram(uint32_t program) noexcept
	{
		for (size_t i = 0; i < kDeltaWarpVariants.size(); ++i)
			if (kDeltaWarpVariants[i].program == program)
				return static_cast<int>(i);
		return -1;
	}

	constexpr const DeltaWarpVariantInfo* FindDeltaWarpVariantByProgram(uint32_t program) noexcept
	{
		const int idx = FindDeltaWarpVariantIndexByProgram(program);
		return idx >= 0 ? &kDeltaWarpVariants[static_cast<size_t>(idx)] : nullptr;
	}

	constexpr int FindDeltaWarpVariantIndexBySha256(std::string_view sha256) noexcept
	{
		for (size_t i = 0; i < kDeltaWarpVariants.size(); ++i)
			if (detail::DeltaWarpEqualsAsciiIgnoreCase(sha256, kDeltaWarpVariants[i].dxilSha256))
				return static_cast<int>(i);
		return -1;
	}

	constexpr const DeltaWarpVariantInfo* FindDeltaWarpVariantBySha256(std::string_view sha256) noexcept
	{
		const int idx = FindDeltaWarpVariantIndexBySha256(sha256);
		return idx >= 0 ? &kDeltaWarpVariants[static_cast<size_t>(idx)] : nullptr;
	}

	constexpr bool IsDeltaWarpPrimary7423(uint32_t program) noexcept
	{
		return program == kDeltaWarpProgramId;
	}

	// W16 xvk gate for the 7 additional warp variants (controlled by RewrittenWarpAll / XEFG_DELTA_WARP_ALL).
	struct DeltaWarpAllGateInput
	{
		uint32_t vendorId = 0u;
		uint32_t driverId = 0u;
		uint32_t apiVersion = 0u;
		uint32_t maxPushConstantsSize = 0u;
		bool storageImageWriteWithoutFormat = false;
		uint32_t minSubgroupSize = 0u;
		uint32_t maxSubgroupSize = 0u;
		bool requiredSubgroupComputeStage = false;
		bool dotPreferred = false;
		bool dotAccelerated = false;
		bool allowUntested = false;
		bool crashLatched = false;
		bool softwareDevice = false;       // as above
		bool iniEnabled = false;           // RewrittenWarpAll (default false)
		const char* envOverride = nullptr; // XEFG_DELTA_WARP_ALL
	};

	constexpr DeltaWarpGateDecision ResolveDeltaWarpAllGate(const DeltaWarpAllGateInput& in) noexcept
	{
		const int envVal = detail::ParseDeltaWarpBoolEnv(in.envOverride);
		if (envVal == 0)
			return { false, "env_off" };
		if (!in.iniEnabled && envVal != 1)
			return { false, "off_in_menu" };
		const bool isAmd = (in.vendorId == kDeltaWarpVendorAmd);
		const bool isNvidia = (in.vendorId == kDeltaWarpVendorNvidia);
		if (!isAmd && !isNvidia && !in.allowUntested)
			return { false, "unsupported_vendor" };
		if (in.apiVersion < kDeltaWarpMinApiVersion)
			return { false, "api_below_1_3" };
		if (in.maxPushConstantsSize < kDeltaWarpPushConstantBytes)
			return { false, "push_constants_too_small" };
		if (!in.storageImageWriteWithoutFormat)
			return { false, "no_write_without_format" };
		if (!isNvidia) // Intel's waves vary in size as AMD's do
		{
			const bool tested = isAmd && (in.driverId == kDeltaWarpDriverMesaRadv) && in.dotPreferred;
			if (in.driverId != kDeltaWarpDriverMesaRadv && !in.allowUntested)
				return { false, "not_radv" };
			if (in.crashLatched)
				return { false, "latched" };
			if (in.softwareDevice && in.allowUntested)
				return { true, "ok_untested" };
			if (!(in.minSubgroupSize <= 32u && in.maxSubgroupSize >= 32u && in.requiredSubgroupComputeStage))
				return { false, "no_subgroup32" };
			if (!in.dotPreferred && !(in.allowUntested && in.dotAccelerated))
				return { false, "dot_not_preferred" };
			return { true, tested ? "ok" : "ok_untested" };
		}
		// NVIDIA: fixed wave 32, shader uses no wave ops; require HW int8 dot product and respect crash latch.
		if (in.crashLatched)
			return { false, "latched" };
		if (!in.dotAccelerated && !in.dotPreferred)
			return { false, "dot_not_accelerated" };
		return { true, "ok_untested" };
	}

	// Model 16 with 10 bits: the rewritten warp's picture is XeFG's bit for bit there (WARP, 7472 with inverted and 7445 with normal depth), so only the
	// time decides, and RewrittenWarpD3D12 is for them too. With 8 bits 0.4 % of the pixels are others: those stay with RewrittenWarpAll
	constexpr bool DeltaWarpGivesTheSameImage(const DeltaWarpVariantInfo& v) noexcept
	{
		return v.model == 16u && !v.packed;
	}

	// RewrittenWarpD3D12 with XEFG_DELTA_WARP over it, as ResolveDeltaWarpD3d12Gate reads the two
	constexpr bool DeltaWarpD3d12Asked(bool iniEnabled, const char* envOverride) noexcept
	{
		const int env = detail::ParseDeltaWarpBoolEnv(envOverride);
		return env >= 0 ? env == 1 : iniEnabled;
	}

	// W16 D3D12 gate for the 7 additional warp variants (AMD or NVIDIA; controlled by RewrittenWarpAll / XEFG_DELTA_WARP_ALL).
	struct DeltaWarpD3d12AllGateInput
	{
		uint32_t vendorId = 0u;
		bool shaderModelQueryOk = false;
		uint32_t highestShaderModel = 0u; // D3D_SHADER_MODEL (0x64 = SM 6.4)
		bool waveQueryOk = false;
		uint32_t waveLaneCountMin = 0u;
		uint32_t waveLaneCountMax = 0u;
		bool isXvkDevice = false;
		bool isXmxPort = false;
		bool crashLatched = false;
		bool programLoaded = false;
		bool iniEnabled = false;           // RewrittenWarpAll (default false)
		bool softwareTest = false;         // as above
		const char* envOverride = nullptr; // XEFG_DELTA_WARP_ALL
		bool sameImage = false;            // DeltaWarpGivesTheSameImage
		bool firstAsked = false;           // DeltaWarpD3d12Asked: enough for those
	};

	constexpr DeltaWarpGateDecision ResolveDeltaWarpD3d12AllGate(const DeltaWarpD3d12AllGateInput& in) noexcept
	{
		const int envVal = detail::ParseDeltaWarpBoolEnv(in.envOverride);
		if (!(in.sameImage && in.firstAsked))
		{
			if (envVal == 0)
				return { false, "env_off" };
			if (!in.iniEnabled && envVal != 1)
				return { false, "off_in_menu" };
		}
		if (in.isXvkDevice)
			return { false, "vulkan_route" };
		if (in.isXmxPort && !in.softwareTest && !in.sameImage) // that is what model 16 runs as on WARP
			return { false, "xmx_port" };
		const bool isAmd = (in.vendorId == kDeltaWarpVendorAmd);
		const bool isNvidia = (in.vendorId == kDeltaWarpVendorNvidia);
		if (!isAmd && !isNvidia && !in.softwareTest)
			return { false, "unsupported_vendor" };
		if (in.crashLatched)
			return { false, "latched" };
		if (!in.shaderModelQueryOk || in.highestShaderModel < kDeltaWarpD3d12MinShaderModel)
			return { false, "sm" };
		if (isAmd && (!in.waveQueryOk || !(in.waveLaneCountMin <= 32u && in.waveLaneCountMax >= 32u)))
			return { false, "wave" };
		if (!in.programLoaded)
			return { false, "no_program" };
		return { true, "ok" };
	}

	struct DeltaWarpVariantManifestEntry
	{
		uint32_t program = 0u;
		std::string dxilSha256;
		uint8_t model = 18u;
		bool packed = false;
		bool holeMinus = false;
		std::string spvFile;
		std::string spvSha256;
		size_t spvBytes = 0u;
		uint32_t pushConstantBytes = 0u;
		bool spvValid = false;
		std::string dxilFile;
		std::string dxilOverrideSha256;
		size_t dxilBytes = 0u;
		bool dxilValid = false;
	};

	// delta_fg's manifest.json, whoever reads it: nothing above that is one
	inline constexpr size_t kDeltaManifestMaxBytes = 256u * 1024u;

	struct DeltaWarpManifest
	{
		uint32_t program = 0u;
		std::string dxilSha256;
		std::string spvFile;
		std::string spvSha256;
		size_t bytes = 0u;
		uint32_t pushConstantBytes = 0u;
		bool valid = false;
		// W1b D3D12 fields
		std::string dxilFile;
		std::string dxilOverrideSha256;
		size_t dxilBytes = 0u;
		bool d3d12WarpVerified = false;
		bool dxilValid = false;
		// W16: per-variant entries indexed in kDeltaWarpVariants order (index 0 = 7423)
		std::array<DeltaWarpVariantManifestEntry, 8> variants{};
	};

	inline bool ParseDeltaWarpManifestJson(std::string_view json, DeltaWarpManifest& out)
	{
		out = {};
		uint64_t prog = 0u, bytes = 0u, pushBytes = 0u;
		if (!detail::ExtractJsonUintField(json, "program", prog)) return false;
		if (!detail::ExtractJsonStringField(json, "dxil_sha256", out.dxilSha256)) return false;
		if (!detail::ExtractJsonStringField(json, "spv_file", out.spvFile)) return false;
		if (!detail::ExtractJsonStringField(json, "spv_sha256", out.spvSha256)) return false;
		if (!detail::ExtractJsonUintField(json, "bytes", bytes)) return false;
		if (!detail::ExtractJsonUintField(json, "push_constant_bytes", pushBytes)) return false;
		if (prog != kDeltaWarpProgramId) return false;
		if (out.dxilSha256 != kDeltaWarpDxilSha256) return false;
		if (out.spvFile.empty() || out.spvFile.find('/') != std::string::npos ||
			out.spvFile.find('\\') != std::string::npos || out.spvFile.find("..") != std::string::npos)
			return false;
		if (!detail::IsLowerHex64(out.spvSha256)) return false;
		if (bytes < 20u || bytes > (2u * 1024u * 1024u) || (bytes % 4u) != 0u) return false;
		if (pushBytes != kDeltaWarpPushConstantBytes) return false;
		out.program = static_cast<uint32_t>(prog);
		out.bytes = static_cast<size_t>(bytes);
		out.pushConstantBytes = static_cast<uint32_t>(pushBytes);
		out.valid = true;

		// Optional W1b D3D12 fields
		std::string dxilFile, dxilOverrideSha;
		uint64_t dxilBytes = 0u;
		bool warpVerified = false;
		if (detail::ExtractJsonStringField(json, "dxil_file", dxilFile) &&
			detail::ExtractJsonStringField(json, "dxil_override_sha256", dxilOverrideSha) &&
			detail::ExtractJsonUintField(json, "dxil_bytes", dxilBytes) &&
			detail::ExtractJsonBoolField(json, "d3d12_warp_verified", warpVerified))
		{
			const bool safeFile = !dxilFile.empty() && dxilFile.find('/') == std::string::npos &&
				dxilFile.find('\\') == std::string::npos && dxilFile.find("..") == std::string::npos;
			if (safeFile && detail::IsLowerHex64(dxilOverrideSha) &&
				dxilBytes >= 32u && dxilBytes <= (2u * 1024u * 1024u))
			{
				out.dxilFile = std::move(dxilFile);
				out.dxilOverrideSha256 = std::move(dxilOverrideSha);
				out.dxilBytes = static_cast<size_t>(dxilBytes);
				out.d3d12WarpVerified = warpVerified;
				out.dxilValid = true;
			}
		}

		// Populate index 0 (7423) from validated top-level fields.
		{
			auto& v0 = out.variants[0];
			v0.program = out.program;
			v0.dxilSha256 = out.dxilSha256;
			v0.model = 18u;
			v0.packed = false;
			v0.holeMinus = false;
			v0.spvFile = out.spvFile;
			v0.spvSha256 = out.spvSha256;
			v0.spvBytes = out.bytes;
			v0.pushConstantBytes = out.pushConstantBytes;
			v0.spvValid = true;
			if (out.dxilValid)
			{
				v0.dxilFile = out.dxilFile;
				v0.dxilOverrideSha256 = out.dxilOverrideSha256;
				v0.dxilBytes = out.dxilBytes;
				v0.dxilValid = true;
			}
		}

		// Optional W16 warp_variants section (indices 1..7). Each variant is parsed independently.
		auto findSubObject = [](std::string_view hay, std::string_view key, std::string_view& objOut) -> bool {
			const std::string needle = "\"" + std::string(key) + "\"";
			size_t pos = hay.find(needle);
			if (pos == std::string_view::npos) return false;
			pos = hay.find(':', pos + needle.size());
			if (pos == std::string_view::npos) return false;
			++pos;
			while (pos < hay.size() && (hay[pos] == ' ' || hay[pos] == '\t' || hay[pos] == '\r' || hay[pos] == '\n')) ++pos;
			if (pos >= hay.size() || hay[pos] != '{') return false;
			int depth = 0;
			bool inStr = false;
			for (size_t i = pos; i < hay.size(); ++i)
			{
				const char ch = hay[i];
				if (ch == '"' && (i == 0 || hay[i - 1] != '\\')) inStr = !inStr;
				if (inStr) continue;
				if (ch == '{') ++depth;
				else if (ch == '}' && --depth == 0)
				{
					objOut = hay.substr(pos, i - pos + 1u);
					return true;
				}
			}
			return false;
		};
		auto isSafeBasename = [](const std::string& f) noexcept -> bool {
			return !f.empty() && f.find('/') == std::string::npos &&
			       f.find('\\') == std::string::npos && f.find("..") == std::string::npos;
		};

		std::string_view variantsObj;
		if (findSubObject(json, "warp_variants", variantsObj))
		{
			for (size_t i = 1; i < kDeltaWarpVariants.size(); ++i)
			{
				const auto& spec = kDeltaWarpVariants[i];
				const std::string key = std::to_string(spec.program);
				std::string_view entryObj;
				if (!findSubObject(variantsObj, key, entryObj))
					continue;
				uint64_t vProg = 0u, vModel = 0u, vBytes = 0u, vPush = 0u;
				bool vPacked = false, vHoleMinus = false;
				std::string vSha, vSpvFile, vSpvSha;
				if (!detail::ExtractJsonUintField(entryObj, "program", vProg) || vProg != spec.program) continue;
				if (!detail::ExtractJsonStringField(entryObj, "dxil_sha256", vSha) ||
				    !detail::DeltaWarpEqualsAsciiIgnoreCase(vSha, spec.dxilSha256)) continue;
				if (!detail::ExtractJsonUintField(entryObj, "model", vModel) || vModel != spec.model) continue;
				if (!detail::ExtractJsonBoolField(entryObj, "packed", vPacked) || vPacked != spec.packed) continue;
				if (!detail::ExtractJsonBoolField(entryObj, "hole_minus", vHoleMinus) || vHoleMinus != spec.holeMinus) continue;
				if (!detail::ExtractJsonStringField(entryObj, "spv_file", vSpvFile) || !isSafeBasename(vSpvFile)) continue;
				if (!detail::ExtractJsonStringField(entryObj, "spv_sha256", vSpvSha) || !detail::IsLowerHex64(vSpvSha)) continue;
				if (!detail::ExtractJsonUintField(entryObj, "bytes", vBytes) ||
				    vBytes < 20u || vBytes > (2u * 1024u * 1024u) || (vBytes % 4u) != 0u) continue;
				if (!detail::ExtractJsonUintField(entryObj, "push_constant_bytes", vPush) || vPush != kDeltaWarpPushConstantBytes) continue;

				auto& e = out.variants[i];
				e.program = static_cast<uint32_t>(vProg);
				e.dxilSha256 = std::move(vSha);
				e.model = static_cast<uint8_t>(vModel);
				e.packed = vPacked;
				e.holeMinus = vHoleMinus;
				e.spvFile = std::move(vSpvFile);
				e.spvSha256 = std::move(vSpvSha);
				e.spvBytes = static_cast<size_t>(vBytes);
				e.pushConstantBytes = static_cast<uint32_t>(vPush);
				e.spvValid = true;

				std::string vDxilFile, vDxilSha;
				uint64_t vDxilBytes = 0u;
				if (detail::ExtractJsonStringField(entryObj, "dxil_file", vDxilFile) &&
				    detail::ExtractJsonStringField(entryObj, "dxil_override_sha256", vDxilSha) &&
				    detail::ExtractJsonUintField(entryObj, "dxil_bytes", vDxilBytes) &&
				    isSafeBasename(vDxilFile) && detail::IsLowerHex64(vDxilSha) &&
				    vDxilBytes >= 32u && vDxilBytes <= (2u * 1024u * 1024u))
				{
					e.dxilFile = std::move(vDxilFile);
					e.dxilOverrideSha256 = std::move(vDxilSha);
					e.dxilBytes = static_cast<size_t>(vDxilBytes);
					e.dxilValid = true;
				}
			}
		}
		return true;
	}

	// Validates a signed DXBC/DXIL container for W1b (magic, non-zero digest, DXIL/PSV0/RTS0 parts,
	// RTS0 v1.1 7-param layout matching 4d0dee8a, and PSV0 numthreads 8x16x1).
	inline bool ValidateDeltaWarpDxilContainer(const uint8_t* data, size_t size, std::string* outReason = nullptr, uint8_t model = 18u)
	{
		auto fail = [&](const char* r) {
			if (outReason) *outReason = r;
			return false;
		};
		auto rd32 = [](const uint8_t* p, size_t off) noexcept -> uint32_t {
			return static_cast<uint32_t>(p[off]) |
			       (static_cast<uint32_t>(p[off + 1u]) << 8u) |
			       (static_cast<uint32_t>(p[off + 2u]) << 16u) |
			       (static_cast<uint32_t>(p[off + 3u]) << 24u);
		};
		if (!data || size < 32u) return fail("too_small");
		if (data[0] != 'D' || data[1] != 'X' || data[2] != 'B' || data[3] != 'C') return fail("bad_magic");
		bool nonzeroDigest = false;
		for (size_t i = 4u; i < 20u; ++i)
			if (data[i] != 0u) { nonzeroDigest = true; break; }
		if (!nonzeroDigest) return fail("unsigned_digest");
		const uint32_t totalSz = rd32(data, 24u);
		const uint32_t partCount = rd32(data, 28u);
		if (totalSz != size || partCount == 0u || partCount > 64u || 32u + size_t(partCount) * 4u > size)
			return fail("bad_header");

		const uint8_t* dxilPart = nullptr; size_t dxilSz = 0u;
		const uint8_t* psvPart = nullptr; size_t psvSz = 0u;
		const uint8_t* rtsPart = nullptr; size_t rtsSz = 0u;
		for (uint32_t i = 0u; i < partCount; ++i)
		{
			const uint32_t off = rd32(data, 32u + size_t(i) * 4u);
			if (size_t(off) + 8u > size) return fail("bad_part_offset");
			const uint32_t psz = rd32(data, size_t(off) + 4u);
			if (size_t(off) + 8u + size_t(psz) > size) return fail("part_truncated");
			const uint32_t tag = rd32(data, off);
			if (tag == 0x4C495844u) { dxilPart = data + off + 8u; dxilSz = psz; } // 'DXIL'
			else if (tag == 0x30565350u) { psvPart = data + off + 8u; psvSz = psz; } // 'PSV0'
			else if (tag == 0x30535452u) { rtsPart = data + off + 8u; rtsSz = psz; } // 'RTS0'
		}
		if (!dxilPart || dxilSz == 0u) return fail("missing_dxil");
		if (!psvPart || psvSz < 52u) return fail("missing_psv0");
		if (!rtsPart || rtsSz < 24u) return fail("missing_rts0");

		// PSV0 NumThreads (8, 16, 1) at offset 4 + 36
		const uint32_t infoSz = rd32(psvPart, 0u);
		if (infoSz < 48u || 4u + size_t(infoSz) > psvSz) return fail("bad_psv0");
		if (rd32(psvPart, 40u) != 8u || rd32(psvPart, 44u) != 16u || rd32(psvPart, 48u) != 1u)
			return fail("bad_numthreads");

		// RTS0 v1.1 (version=2, 7 params, 1 static sampler, flags=0)
		const uint32_t rsVer = rd32(rtsPart, 0u);
		const uint32_t numParams = rd32(rtsPart, 4u);
		const uint32_t paramsOff = rd32(rtsPart, 8u);
		const uint32_t numSamplers = rd32(rtsPart, 12u);
		const uint32_t samplersOff = rd32(rtsPart, 16u);
		const uint32_t rsFlags = rd32(rtsPart, 20u);
		if (rsVer != 2u || numParams != 7u || numSamplers != 1u || rsFlags != 0u)
			return fail("bad_rts0_header");
		if (size_t(paramsOff) + 7u * 12u > rtsSz || size_t(samplersOff) + 52u > rtsSz)
			return fail("bad_rts0_bounds");

		struct RangeSpec { uint32_t type, count, reg, space, flags; };
		auto checkTable = [&](uint32_t idx, const RangeSpec* expected, uint32_t expCount) -> bool {
			const uint32_t ptype = rd32(rtsPart, size_t(paramsOff) + size_t(idx) * 12u);
			const uint32_t poff = rd32(rtsPart, size_t(paramsOff) + size_t(idx) * 12u + 8u);
			if (ptype != 0u || size_t(poff) + 8u > rtsSz) return false;
			const uint32_t nr = rd32(rtsPart, poff);
			const uint32_t roff = rd32(rtsPart, size_t(poff) + 4u);
			if (nr != expCount || size_t(roff) + size_t(nr) * 24u > rtsSz) return false;
			for (uint32_t j = 0u; j < nr; ++j)
			{
				const size_t base = size_t(roff) + size_t(j) * 24u;
				if (rd32(rtsPart, base + 0u) != expected[j].type ||
				    rd32(rtsPart, base + 4u) != expected[j].count ||
				    rd32(rtsPart, base + 8u) != expected[j].reg ||
				    rd32(rtsPart, base + 12u) != expected[j].space ||
				    rd32(rtsPart, base + 16u) != expected[j].flags)
					return false;
			}
			return true;
		};
		static constexpr RangeSpec kP0M18[] = {
			{0u,1u,0u,0u,0u}, {0u,1u,8u,0u,0u},
			{1u,1u,0u,0u,0u}, {1u,1u,1u,0u,0u}, {1u,1u,2u,0u,0u}, {1u,1u,3u,0u,0u}, {1u,1u,4u,0u,0u}
		};
		static constexpr RangeSpec kP0M16[] = {
			{0u,1u,0u,0u,0u}, {0u,1u,8u,0u,0u}, {0u,1u,9u,0u,0u},
			{1u,1u,0u,0u,0u}, {1u,1u,1u,0u,0u}, {1u,1u,2u,0u,0u}, {1u,1u,3u,0u,0u}, {1u,1u,4u,0u,0u}
		};
		static constexpr RangeSpec kP1[] = { {0u,1u,2u,0u,0u} };
		static constexpr RangeSpec kP2[] = { {0u,1u,3u,0u,0u} };
		static constexpr RangeSpec kP3[] = { {0u,1u,4u,0u,0u} };
		static constexpr RangeSpec kP4M18[] = { {0u,1u,5u,0u,0u} };
		static constexpr RangeSpec kP4M16[] = { {0u,1u,6u,0u,0u} };
		static constexpr RangeSpec kP5M18[] = {
			{2u,1u,1u,0u,0u}, {2u,1u,2u,0u,0u}, {2u,1u,3u,0u,0u}, {2u,1u,4u,0u,0u},
			{0u,1u,6u,0u,0u}
		};
		static constexpr RangeSpec kP5M16[] = {
			{2u,1u,1u,0u,0u}, {2u,1u,2u,0u,0u}, {2u,1u,3u,0u,0u}, {2u,1u,4u,0u,0u},
			{0u,1u,7u,0u,0u}
		};
		if (model != 18u && model != 16u)
			return fail("bad_model");
		const bool tablesOk = (model == 16u)
			? (checkTable(0u, kP0M16, 8u) && checkTable(1u, kP1, 1u) && checkTable(2u, kP2, 1u) &&
			   checkTable(3u, kP3, 1u) && checkTable(4u, kP4M16, 1u) && checkTable(5u, kP5M16, 5u))
			: (checkTable(0u, kP0M18, 7u) && checkTable(1u, kP1, 1u) && checkTable(2u, kP2, 1u) &&
			   checkTable(3u, kP3, 1u) && checkTable(4u, kP4M18, 1u) && checkTable(5u, kP5M18, 5u));
		if (!tablesOk)
			return fail("bad_rts0_tables");

		// Param 6: RootConstants 51 words at b6 space 0
		const uint32_t p6Type = rd32(rtsPart, size_t(paramsOff) + 6u * 12u);
		const uint32_t p6Off = rd32(rtsPart, size_t(paramsOff) + 6u * 12u + 8u);
		if (p6Type != 1u || size_t(p6Off) + 12u > rtsSz) return fail("bad_rts0_consts");
		if (rd32(rtsPart, p6Off) != 6u || rd32(rtsPart, size_t(p6Off) + 4u) != 0u || rd32(rtsPart, size_t(p6Off) + 8u) != 51u)
			return fail("bad_rts0_consts");

		// Static sampler s0
		if (rd32(rtsPart, size_t(samplersOff) + 0u) != 0x15u || // MIN_MAG_MIP_LINEAR
		    rd32(rtsPart, size_t(samplersOff) + 4u) != 3u ||    // CLAMP
		    rd32(rtsPart, size_t(samplersOff) + 8u) != 3u ||    // CLAMP
		    rd32(rtsPart, size_t(samplersOff) + 12u) != 1u ||   // WRAP
		    rd32(rtsPart, size_t(samplersOff) + 20u) != 16u ||  // maxAniso
		    rd32(rtsPart, size_t(samplersOff) + 24u) != 4u ||   // LESS_EQUAL
		    rd32(rtsPart, size_t(samplersOff) + 28u) != 2u ||   // OPAQUE_WHITE
		    rd32(rtsPart, size_t(samplersOff) + 40u) != 0u ||   // s0
		    rd32(rtsPart, size_t(samplersOff) + 44u) != 0u)     // space 0
			return fail("bad_rts0_sampler");

		if (outReason) *outReason = "ok";
		return true;
	}

	inline constexpr const char* DeltaWarpUiLabel(bool active) noexcept
	{
		return active ? "Warp: rewritten (Delta-FG)" : "Warp: Intel";
	}

	// =========================================================================
	// W1c: OpticalCompose + MotionMap + Quad Composition (xvk, Vulkan native)
	// Derived from Delta-FG Build 49–61 (GPL-3.0); Spec r3 + W1c-B.
	// =========================================================================

	inline constexpr uint32_t kOpticalComposeProgramId = 7475u;
	inline constexpr const char* kOpticalComposeDxilSha256 =
		"efc1536e7b04f1ea3a4a5deacabad372464e198b0a1ff6e1891b02ef6332cd54";
	inline constexpr const char* kColumnSplat4004DxilSha256 =
		"aae5e2f67110fc0d7496517208027dd27c79d37088746958803af245cc49f1f7";
	inline constexpr const char* kColumnSplat4000DxilSha256 =
		"c0481f4f9956f35774f0ae529ef1e84ed7e1eef6eb0fb2e2c64891d649de9f2e";
	inline constexpr uint64_t kOpticalComposeDxilFnv = 0x1213971ea7ad8726ull;
	inline constexpr uint32_t kOpticalWindowMaxSteps = 128u;
	inline constexpr uint32_t kOpticalNeverMatchedLimit = 300u;
	inline constexpr uint32_t kOpticalCrashLatchClearCommits = 600u;
	inline constexpr uint32_t kSharpUiLatchIdleFrames = 120u; // evaluations: a driver that has hung takes no more of them
	inline constexpr uint32_t kOpticalMaxPushDescriptors = 18u;

	// When the crash latch of the Vulkan warp features is armed, and when enough frames ran to remove it. warpUntested: the
	// rewritten warp runs on a driver or GPU that only VulkanWarpAnyAmd lets through.
	constexpr bool WarpLatchWanted(bool opticalActive, bool warpUntested) noexcept { return opticalActive || warpUntested; }
	// XeFG's model 16 never runs that warp, so without one the evaluated frames count.
	constexpr bool WarpLatchDone(bool opticalActive, bool warpUntested, uint64_t commits, uint64_t warps, uint64_t frames) noexcept
	{
		if (opticalActive && warps > 0u)
			return commits >= kOpticalCrashLatchClearCommits;
		return (!opticalActive && !warpUntested) || frames >= kOpticalCrashLatchClearCommits;
	}
	inline constexpr uint32_t kOpticalVkFormatRgb10A2 = 64u; // VK_FORMAT_A2B10G10R10_UNORM_PACK32
	inline constexpr uint32_t kOpticalVkFormatRgba8 = 37u;     // VK_FORMAT_R8G8B8A8_UNORM
	inline constexpr uint32_t kOpticalVkFormatRgba8Srgb = 43u; // VK_FORMAT_R8G8B8A8_SRGB
	inline constexpr uint32_t kOpticalVkFormatBgra8 = 44u;     // VK_FORMAT_B8G8R8A8_UNORM
	inline constexpr uint32_t kOpticalVkFormatBgra8Srgb = 50u; // VK_FORMAT_B8G8R8A8_SRGB
	inline constexpr uint32_t kOpticalNavi22DeviceId = 0x73dfu;

	inline float OpticalUintBitsToFloat(uint32_t u) noexcept
	{
		float f = 0.0f;
		std::memcpy(&f, &u, sizeof(f));
		return f;
	}

	inline uint32_t OpticalFloatToUintBits(float f) noexcept
	{
		uint32_t u = 0u;
		std::memcpy(&u, &f, sizeof(u));
		return u;
	}

	struct OpticalResourceDesc
	{
		uint64_t handle = 0;      // unique VkImage/VkBuffer or Resource* identity
		uint64_t heap = 0;        // VkDeviceMemory / Heap* (0 if dedicated/external)
		uint64_t heapOffset = 0;
		uint64_t memorySize = 0;  // VkMemoryRequirements::size
		uint32_t width = 0;
		uint32_t height = 0;
		uint32_t vkFormat = 0;
		bool viewType2d = false;
		uint32_t baseMip = 0;
		uint32_t baseLayer = 0;
		bool defaultSwizzle = true;
		bool external = false;
		bool isBuffer = false;
	};

	inline bool OpticalResourceOverlaps(const OpticalResourceDesc& a, const OpticalResourceDesc& b) noexcept
	{
		if (a.handle != 0 && a.handle == b.handle)
			return true;
		if (a.heap != 0 && a.heap == b.heap && a.memorySize > 0 && b.memorySize > 0)
		{
			const uint64_t aEnd = a.heapOffset + a.memorySize;
			const uint64_t bEnd = b.heapOffset + b.memorySize;
			return a.heapOffset < bEnd && b.heapOffset < aEnd;
		}
		return false;
	}

	// XeFG has a warp and a composition of its own for outputs with 8 bits of alpha (packed): their colours are the same, but the fourth warp
	// goes in the alphas of the other three. read: a frame may be read as sRGB, nothing is written so.
	inline constexpr bool OpticalColorFormat(uint32_t vkFormat, bool packed, bool read = false) noexcept
	{
		if (!packed)
			return vkFormat == kOpticalVkFormatRgb10A2;
		return vkFormat == kOpticalVkFormatRgba8 || vkFormat == kOpticalVkFormatBgra8 ||
		       (read && (vkFormat == kOpticalVkFormatRgba8Srgb || vkFormat == kOpticalVkFormatBgra8Srgb));
	}

	// XeFG's warps and compositions that OpticalCompose goes in place of on Vulkan. Delta-FG has those of model 18 since Build 70.
	// packed: for 8-bit outputs, where XeFG keeps the fourth warped image in the alphas of the other three. normal: depth that isn't
	// reversed. full: motion vectors of the output's size, where a pixel's own vector is the one to take, whatever the jitter, and the
	// depth isn't read. model16: XeFG's multi-frame network, whose warps take the optical flow from two buffers and tell the network where
	// from. The composition is the same for all the warps of its output, and what goes in its place is for the context's model
	struct OpticalMode
	{
		uint32_t program = 0u;
		const char* dxilSha256 = "";
		bool composition = false;
		bool packed = false;
		bool normal = false;
		bool full = false;
		bool model16 = false;
		// The one that OpticalCompose began with, which also goes without the motion map
		constexpr bool Base() const noexcept { return !packed && !normal && !full && !model16; }
	};

	inline constexpr std::array<OpticalMode, 12> kOpticalModes = {{
		{ 7423u, "4d0dee8aaa33801a863bd9b531a6713e770d33d2168dbf9dcb7d06ef31301b26", false, false, false, false },
		{ 7417u, "4008095b006a59498f5b2837a27de6b0dad86c149d2092eb95e50602d57bdc9f", false, false, true,  false },
		{ 7430u, "64e48214fca0299e14d3c63facdb06f0f119984ba2135b7cfb5e7a96dda70e2c", false, false, false, true  },
		{ 7444u, "8c72d23e11db839d7b34941e2db85118003aeaa69f26b7b5cc201b14ad4ccd96", false, true,  false, false },
		{ 7420u, "41fdd0aa080e72f044820d6a11579033443ba06a5263847de24ac163a4f08df6", false, true,  true,  false },
		{ 7421u, "43c0c713f937666f0057f2e94c8907909cf00a3627101e1c8f5905e94df29e08", false, true,  false, true  },
		{ 7472u, "e6800a53087cd6cae5818f27645dbbac203c61ca016b2d4e928204e4fd9dd877", false, false, false, false, true },
		{ 7445u, "8cb7e938320fb1f189d62959e2d937eb24f9a7a1e0041d45d16b2243db6ea776", false, false, true,  false, true },
		{ 7440u, "8bde7db0638cb99e399b6d250b2c0ce5174d28085e25ee8bd4b534c85f96ec9b", false, true,  false, false, true },
		{ 7478u, "f5326c8b3443b6d62911e30012de1497e5d039f8310c0164fd56d1b456d0434a", false, true,  true,  false, true },
		{ 7475u, "efc1536e7b04f1ea3a4a5deacabad372464e198b0a1ff6e1891b02ef6332cd54", true,  false, false, false },
		{ 7468u, "cd506291d980f99decc55b3d1595b021b805cd499991ea6750b44e0fe6222249", true,  true,  false, false },
	}};

	constexpr const OpticalMode* FindOpticalMode(std::string_view dxilSha256) noexcept
	{
		for (const auto& m : kOpticalModes)
			if (detail::DeltaWarpEqualsAsciiIgnoreCase(dxilSha256, m.dxilSha256))
				return &m;
		return nullptr;
	}

	// XeFG makes the pipelines of every mode, and a context only uses the ones of its output and its depth: what the mod knows of the
	// context, so that it doesn't compile the others'. outputBits 0, depthInverted -1 and model 0: not known
	constexpr bool OpticalModeExpected(const OpticalMode& m, uint32_t outputBits, int32_t depthInverted, int32_t model = 0) noexcept
	{
		if (outputBits != 0u && m.packed != (outputBits == 8u))
			return false;
		if (!m.composition && model != 0 && m.model16 != (model == 16))
			return false;
		return m.composition || m.full || depthInverted < 0 || m.normal == (depthInverted == 0);
	}

	// Of a context's back buffer: 0 for the ones that OpticalCompose has nothing for
	constexpr uint32_t OpticalOutputBits(uint32_t dxgiFormat) noexcept
	{
		const auto format = ClassifyDxgiColorFormat(dxgiFormat);
		return format == ColorFormatClass::Sdr8 ? 8u : format == ColorFormatClass::Sdr10 || format == ColorFormatClass::Hdr10 ? 10u : 0u;
	}

	// How many images XeFG's warp leaves for its composition
	constexpr int OpticalWarpImages(bool packed) noexcept { return packed ? 3 : 4; }

	// A kernel that writes an image of 10 bits for one of any format: the same but for the format it declares. As Delta-FG does it
	// (DeltaOptical.inl, AnyFormat)
	inline std::vector<uint32_t> OpticalAnyFormat(const std::vector<uint32_t>& code)
	{
		constexpr uint32_t kCapability = 17u, kWriteWithoutFormat = 56u, kTypeImage = 25u, kRgb10A2 = 11u;
		if (code.size() < 5u)
			return code;
		std::vector<uint32_t> out(code.begin(), code.begin() + 5);
		out.push_back(2u << 16u | kCapability);
		out.push_back(kWriteWithoutFormat);
		for (size_t i = 5u; i < code.size();)
		{
			const uint32_t words = code[i] >> 16u;
			if (words == 0u || words > code.size() - i)
				return code;
			if (code[i] != (2u << 16u | kCapability) || code[i + 1u] != kWriteWithoutFormat)
			{
				out.insert(out.end(), code.begin() + static_cast<ptrdiff_t>(i), code.begin() + static_cast<ptrdiff_t>(i + words));
				if ((code[i] & 0xffffu) == kTypeImage && words > 8u && code[i + 8u] == kRgb10A2)
					out[out.size() - words + 8u] = 0u;
			}
			i += words;
		}
		return out;
	}

	inline constexpr bool OpticalOutputSizeAllowed(uint32_t w, uint32_t h) noexcept
	{
		return (w == 1920u && h == 1080u) ||
		       (w == 2560u && h == 1440u) ||
		       (w == 3440u && h == 1440u) ||
		       (w == 3840u && h == 2160u);
	}

	struct OpticalCheckResult
	{
		bool ok = false;
		const char* reason = "unknown";
	};

	struct OpticalWarpInputs
	{
		uint32_t x = 0, y = 0, z = 0;
		const uint32_t* w = nullptr; // 51 words
		uint32_t pushWords = 0;
		OpticalResourceDesc flow{};
		OpticalResourceDesc frameA{};
		OpticalResourceDesc frameB{};
		OpticalResourceDesc u0{};
		OpticalResourceDesc u[4]{}; // u1..u4
		bool allowAnyResolution = false; // for small synthetic harness tests
		// The rest of XeFG's warps (Delta-FG Build 70)
		bool packed = false;  // an output with 8 bits of alpha: u4 isn't written
		bool anySize = false; // any size of the output, an odd one too
		bool flowCopied = false; // the composition doesn't read the flow itself, so what becomes of it after the warp doesn't matter
	};

	inline OpticalCheckResult CheckOpticalWarp(const OpticalWarpInputs& in) noexcept
	{
		if (!in.w || in.pushWords < 51u)
			return {false, "push_size"};
		if (in.z != 1u)
			return {false, "group_z"};
		const uint32_t W = in.w[38];
		const uint32_t H = in.w[39];
		if (W == 0u || H == 0u || (!in.anySize && ((W & 1u) != 0u || (H & 1u) != 0u)))
			return {false, "odd_size"};
		if (!in.allowAnyResolution && !in.anySize && !OpticalOutputSizeAllowed(W, H))
			return {false, "unsupported_size"};
		if (in.w[28] != (W + 1u) / 2u || in.w[29] != (H + 1u) / 2u)
			return {false, "half_size"};
		if (in.w[30] < in.w[28] || in.w[31] < in.w[29])
			return {false, "aligned_size"};
		if (in.x < (in.w[28] + 7u) / 8u || in.y < (in.w[29] + 15u) / 16u)
			return {false, "group_xy"};
		if (in.w[36] == 0u || in.w[37] == 0u || in.w[36] > in.w[46] || in.w[46] > W || in.w[37] > H)
			return {false, "flow_dims"};

		const int images = in.packed ? 3 : 4;
		auto checkColorImg = [&](const OpticalResourceDesc& r, bool forbidExternal) -> bool {
			if (r.handle == 0 || r.isBuffer) return false;
			if (!OpticalColorFormat(r.vkFormat, in.packed, !forbidExternal)) return false;
			if (!r.viewType2d || r.baseMip != 0u || r.baseLayer != 0u || !r.defaultSwizzle) return false;
			if (r.width != W || r.height != H) return false;
			if (forbidExternal && r.external) return false;
			return true;
		};

		if (!checkColorImg(in.frameA, false) || !checkColorImg(in.frameB, false))
			return {false, "frame_format"};
		for (int i = 0; i < images; ++i)
		{
			if (!checkColorImg(in.u[i], true))
				return {false, "warp_uav_format"};
		}
		// u1..u4 pairwise distinct (and non-overlapping)
		for (int i = 0; i < images; ++i)
		{
			for (int j = i + 1; j < images; ++j)
			{
				if (OpticalResourceOverlaps(in.u[i], in.u[j]))
					return {false, "warp_uav_alias"};
			}
			if (OpticalResourceOverlaps(in.u[i], in.flow) ||
			    OpticalResourceOverlaps(in.u[i], in.frameA) ||
			    OpticalResourceOverlaps(in.u[i], in.frameB))
				return {false, "warp_uav_overlap_src"};
		}
		if (in.flow.handle == 0 || !in.flow.isBuffer)
			return {false, "flow_missing"};
		const uint64_t needFlowBytes =
			(static_cast<uint64_t>(in.w[37] - 1u) * static_cast<uint64_t>(in.w[46]) + static_cast<uint64_t>(in.w[36])) * 8ull;
		if (in.flow.memorySize < needFlowBytes)
			return {false, "flow_size"};
		if (in.u0.handle == 0 ||
		    OpticalResourceOverlaps(in.u0, in.flow) ||
		    OpticalResourceOverlaps(in.u0, in.frameA) ||
		    OpticalResourceOverlaps(in.u0, in.frameB))
			return {false, "u0_overlap_src"};

		return {true, "ok"};
	}

	struct OpticalMotionMapInputs
	{
		const uint32_t* w = nullptr; // 51 words
		uint32_t pushWords = 0;
		bool pipelinesReady = false;
		bool mapImagesReady = false;
		OpticalResourceDesc motion{};
		OpticalResourceDesc depth{};
		OpticalResourceDesc noise{};
		OpticalResourceDesc proj{};
		bool fullMotion = false; // XeFG's warp for motion vectors of the output's size: it has no depth, and w[22..23] (jitter) is 0
	};

	inline OpticalCheckResult CheckMotionMap(const OpticalMotionMapInputs& in) noexcept
	{
		if (!in.w || in.pushWords < 51u)
			return {false, "push_size"};
		if (!in.pipelinesReady)
			return {false, "no_map_pipeline"};
		if (!in.mapImagesReady)
			return {false, "no_map_images"};
		if (in.motion.handle == 0 || (in.depth.handle == 0 && !in.fullMotion) || in.noise.handle == 0 || in.proj.handle == 0)
			return {false, "missing_map_binding"};

		const uint32_t W = in.w[38];
		const uint32_t H = in.w[39];
		if (in.w[12] == 0u || in.w[13] == 0u || in.w[12] > W || in.w[13] > H)
			return {false, "mv_dims"};
		if (in.w[16] == 0u || in.w[17] == 0u)
			return {false, "depth_dims"};
		if (in.w[8] != W || in.w[9] != H)
			return {false, "output_dims"};
		// There a pixel's cell has to be itself, also where XeFG reads the game's vector for it (w[49]: it says so)
		if (in.fullMotion && (in.w[12] != W || in.w[13] != H || in.w[16] != W || in.w[17] != H ||
		    (in.w[49] == 0u && (!(std::fabs(OpticalUintBitsToFloat(in.w[18]) * float(W) - 1.0f) < 0.0001f) ||
		                        !(std::fabs(OpticalUintBitsToFloat(in.w[19]) * float(H) - 1.0f) < 0.0001f)))))
			return {false, "mv_full_dims"};

		const float jitX = OpticalUintBitsToFloat(in.w[22]);
		const float jitY = OpticalUintBitsToFloat(in.w[23]);
		const float invW = OpticalUintBitsToFloat(in.w[10]);
		const float invH = OpticalUintBitsToFloat(in.w[11]);
		const float t = OpticalUintBitsToFloat(in.w[50]);
		if (!(std::fabs(jitX) < 1.0f) || !(std::fabs(jitY) < 1.0f))
			return {false, "jitter"};
		if (!(invW > 0.0f && invW * float(W) < 1.0001f) || !(invH > 0.0f && invH * float(H) < 1.0001f))
			return {false, "inv_size"};
		if (!(t > 0.0f && t < 1.0f))
			return {false, "when_t"};

		// Full-texture frames (no subrect offset/crop)
		if (in.w[0] != 0u || in.w[1] != 0u || in.w[4] != 0u || in.w[5] != 0u ||
		    in.w[2] != W || in.w[3] != H || in.w[6] != W || in.w[7] != H)
			return {false, "subrect_frame"};
		const float invAW = OpticalUintBitsToFloat(in.w[42]);
		const float invAH = OpticalUintBitsToFloat(in.w[43]);
		const float invBW = OpticalUintBitsToFloat(in.w[44]);
		const float invBH = OpticalUintBitsToFloat(in.w[45]);
		if (!(std::fabs(invAW * float(W) - 1.0f) < 0.0001f) ||
		    !(std::fabs(invAH * float(H) - 1.0f) < 0.0001f) ||
		    !(std::fabs(invBW * float(W) - 1.0f) < 0.0001f) ||
		    !(std::fabs(invBH * float(H) - 1.0f) < 0.0001f))
			return {false, "frame_inv_size"};

		return {true, "ok"};
	}

	struct OpticalComposeInputs
	{
		uint32_t x = 0, y = 0, z = 0;
		const uint32_t* c = nullptr; // 18 words
		uint32_t pushWords = 0;
		uint32_t warpW = 0, warpH = 0;
		OpticalResourceDesc warpU[4]{};
		OpticalResourceDesc compT[4]{}; // t1..t4
		bool t0WrittenInWindow = false;
		OpticalResourceDesc outU0{};
		OpticalResourceDesc flow{};
		OpticalResourceDesc frameA{};
		OpticalResourceDesc frameB{};
		OpticalResourceDesc motion{};
		OpticalResourceDesc noise{};
		OpticalResourceDesc map0{};
		OpticalResourceDesc map1{};
		bool useMap = false;
		bool otherBindingsValid = true;
		bool packed = false; // as OpticalWarpInputs::packed: t4 isn't read
	};

	inline OpticalCheckResult CheckOpticalComposition(const OpticalComposeInputs& in) noexcept
	{
		if (!in.c || in.pushWords < 18u)
			return {false, "push_size"};
		if (in.c[8] != 0u || in.c[9] != 0u || in.c[12] != in.warpW || in.c[13] != in.warpH)
			return {false, "compose_rect"};
		if (in.z != 1u || in.x != (in.warpW + 7u) / 8u || in.y != (in.warpH + 7u) / 8u)
			return {false, "compose_groups"};
		for (int i = 0; i < (in.packed ? 3 : 4); ++i)
		{
			if (in.compT[i].handle == 0 || in.compT[i].handle != in.warpU[i].handle ||
			    in.compT[i].vkFormat != in.warpU[i].vkFormat ||
			    in.compT[i].baseMip != in.warpU[i].baseMip ||
			    in.compT[i].baseLayer != in.warpU[i].baseLayer ||
			    !in.compT[i].viewType2d || !in.compT[i].defaultSwizzle)
				return {false, "warp_image_mismatch"};
		}
		if (!in.t0WrittenInWindow)
			return {false, "t0_not_written"};
		if (in.outU0.handle == 0 || in.outU0.isBuffer ||
		    !OpticalColorFormat(in.outU0.vkFormat, in.packed) ||
		    in.outU0.width != in.warpW || in.outU0.height != in.warpH)
			return {false, "output_format"};
		if (OpticalResourceOverlaps(in.outU0, in.flow) ||
		    OpticalResourceOverlaps(in.outU0, in.frameA) ||
		    OpticalResourceOverlaps(in.outU0, in.frameB))
			return {false, "output_overlap_src"};
		if (in.useMap)
		{
			if (OpticalResourceOverlaps(in.outU0, in.motion) ||
			    OpticalResourceOverlaps(in.outU0, in.noise) ||
			    OpticalResourceOverlaps(in.outU0, in.map0) ||
			    OpticalResourceOverlaps(in.outU0, in.map1))
				return {false, "output_overlap_map"};
		}
		if (!in.otherBindingsValid)
			return {false, "missing_binding"};
		return {true, "ok"};
	}

	// anySize: with an odd one the quads write a row or a column more, which is outside of the image: nowhere (Delta-FG Build 70)
	// XeFG makes the interface itself, from what the game gives of it
	inline constexpr bool OpticalComposeOwnInterface(uint32_t word14) noexcept { return word14 >= 2u && word14 <= 5u; }

	inline constexpr bool OpticalComposeQuadAllowed(uint32_t word14, uint32_t word15, uint32_t w, uint32_t h, bool anySize = false) noexcept
	{
		return !OpticalComposeOwnInterface(word14) && word15 == 0u && (anySize || ((w & 1u) == 0u && (h & 1u) == 0u));
	}

	// Mode 4: XeFG adds the interface from the game's image without it, which is what "UI interpolation" off asks for. The composition by
	// quads can't, but Sharper motion has one that does (Delta-FG Build 75)
	inline constexpr bool OpticalComposeAddsInterface(uint32_t word14, uint32_t word15, uint32_t w, uint32_t h, bool anySize = false) noexcept
	{
		return word14 == 4u && word15 == 0u && (anySize || ((w & 1u) == 0u && (h & 1u) == 0u));
	}

	inline constexpr void OpticalMotionMapGroups(uint32_t mW, uint32_t mH, uint32_t& gx, uint32_t& gy) noexcept
	{
		gx = ((mW + 2u) + 15u) / 16u;
		gy = ((mH + 2u) + 15u) / 16u;
	}

	inline constexpr void OpticalComposeQuadGroups(uint32_t gx, uint32_t gy, uint32_t& qx, uint32_t& qy) noexcept
	{
		qx = (gx + 1u) / 2u;
		qy = (gy + 1u) / 2u;
	}

	// 32 words (128 B) for DeltaWarpMap / DeltaWarpMapHdr (Build 61 DeltaWarp.inl MapWarpNumbers)
	inline void PackMapWarpConstants(const uint32_t w[51], uint32_t out[32]) noexcept
	{
		// rect (0..3): b6[7] = w[28..31]
		out[0] = w[28]; out[1] = w[29]; out[2] = w[30]; out[3] = w[31];
		// inverse (4..7) = w[42..45]
		out[4] = w[42]; out[5] = w[43]; out[6] = w[44]; out[7] = w[45];
		// flowStep (8..11): last pixel of flow's frame, flow scale, t
		out[8] = OpticalFloatToUintBits(float(w[38] - 1u));
		out[9] = OpticalFloatToUintBits(float(w[39] - 1u));
		out[10] = w[47];
		out[11] = w[50];
		// flowLast (12..15): last flow cell, flow pitch, 0
		out[12] = w[36] - 1u;
		out[13] = w[37] - 1u;
		out[14] = w[46];
		out[15] = 0u;
		// size (16..19): b6[2] = w[8..11]
		out[16] = w[8]; out[17] = w[9]; out[18] = w[10]; out[19] = w[11];
		// cells (20..23): float(w[12]), float(w[13]), w[26], w[27]
		out[20] = OpticalFloatToUintBits(float(w[12]));
		out[21] = OpticalFloatToUintBits(float(w[13]));
		out[22] = w[26];
		out[23] = w[27];
		// motionScale (24..27): b6[5] = w[20..23]
		out[24] = w[20]; out[25] = w[21]; out[26] = w[22]; out[27] = w[23];
		// motionOrigin (28..31): w[32], w[33], w[12], w[13]
		out[28] = w[32]; out[29] = w[33]; out[30] = w[12]; out[31] = w[13];
	}

	// 40 words (160 B) for non-MAP DeltaCompose (Spec r3 §3–§4: word 20..27 = rectA, rectB)
	inline void PackOpticalComposeConstants(const uint32_t c[18], const uint32_t w[51], uint32_t out[40]) noexcept
	{
		for (uint32_t i = 0; i < 18u; ++i) out[i] = c[i];
		out[18] = 0u; out[19] = 0u;
		// rectA (20..23) = w[0..3], rectB (24..27) = w[4..7]
		for (uint32_t i = 0; i < 8u; ++i) out[20u + i] = w[i];
		// flowSize, inverseSize, flowParams (28..39) = b6[9..11] = w[36..47], as Delta-FG's OpticalDispatch copies them.
		// The shader reads frame A's inverse size from inverseSize.zw (w[42..43]) and frame B's from flowParams.xy (w[44..45]).
		for (uint32_t i = 0; i < 12u; ++i) out[28u + i] = w[36u + i];
	}

	// 48 words (192 B) for MAP compositions (DeltaComposeMap, DeltaComposeMapRounded, DeltaComposeQuads)
	// Spec r3 §3: word 24,25 = float(w[38]-1), float(w[39]-1); word 27 = t (w[50]) (GPU divides).
	inline void PackOpticalComposeMapConstants(const uint32_t c[18], const uint32_t w[51], uint32_t out[48]) noexcept
	{
		for (uint32_t i = 0; i < 18u; ++i) out[i] = c[i];
		out[18] = 0u; out[19] = 0u;
		uint32_t mapWarp[32]{};
		PackMapWarpConstants(w, mapWarp);
		// Copy words 4..31 (inverse, flowStep, flowLast, size, cells, motionScale, motionOrigin)
		for (uint32_t i = 0; i < 28u; ++i) out[20u + i] = mapWarp[4u + i];
	}

	// Sharper motion's and Cleaner UI's compositions and passes on Vulkan are Delta-FG's own, as it compiled them, and for XeFG's model 16 its
	// sources with that model's flow. Its constants are the ones above but for three divisions that it does on the CPU (DeltaMap.h,
	// CompositionNumbers): the step from one pixel to the next in cells of the flow, and what the older frame's way is of the newer one's
	inline void PackDeltaCompositionConstants(const uint32_t c[18], const uint32_t w[51], uint32_t out[48]) noexcept
	{
		PackOpticalComposeMapConstants(c, w, out);
		out[24] = OpticalFloatToUintBits(float(w[36] - 1u) / float(w[38] - 1u));
		out[25] = OpticalFloatToUintBits(float(w[37] - 1u) / float(w[39] - 1u));
		const float t = OpticalUintBitsToFloat(w[50]);
		out[27] = OpticalFloatToUintBits(t / (1.0f - t));
	}

	// With AMD's Windows driver Sharper motion's compositions leave columns of black pixels where something moves (Valarck, v22: Indiana Jones
	// on an RX 6600, and reported in DOOM: The Dark Ages). RADV makes the right thing of the same SPIR-V. forced: XEFG_SHARP_MOTION=1 or
	// SharpMotionOnAmd of the ini, to look. The compositions have another form there then (kStraightShaderNames), not seen in a game yet
	inline constexpr uint32_t kDriverAmdProprietary = 1u; // VK_DRIVER_ID_AMD_PROPRIETARY
	inline constexpr bool SharperMotionIsRight(uint32_t driverId, bool forced) noexcept { return forced || driverId != kDriverAmdProprietary; }

	// The projected motion vectors, for Sharper motion: a row's cells, one more where ColumnSplat wrote them, and how many rows
	inline constexpr void SetSharpSplat(const uint32_t w[51], bool columns, uint32_t out[48]) noexcept
	{
		out[18] = w[16] + (columns ? 1u : 0u);
		out[19] = w[17];
	}

	// The warp's 51 root constants as model 18's has them, whose the kernels take: model 16's has its last four in another order. With motion
	// vectors of the output's size XeFG's warp leaves the jitter out, and so do the kernels: what they take of w has none. Only Sharper motion's
	// compositions for them (DeltaSharpFull) want to know it, in a place of its own
	inline void OpticalWarpWords(const uint32_t w[51], bool full, uint32_t out[51], bool model16 = false) noexcept
	{
		std::memcpy(out, w, sizeof(uint32_t) * 51u);
		if (model16)
		{
			out[47] = w[50]; // the flow's scale
			out[48] = w[47]; // HDR
			out[49] = 0u;
			out[50] = w[49]; // the time
		}
		if (full) out[22] = out[23] = 0u;
	}

	// Model 16: the optical flow of its frame, one cell per cell, by DeltaFlowMap: two floats in each. XeFG's that was moved has two words in a
	// cell as well
	inline constexpr uint64_t FlowMapBytes(uint32_t flowW, uint32_t flowH) noexcept
	{
		return static_cast<uint64_t>(flowW) * static_cast<uint64_t>(flowH) * 8ull;
	}

	// Interpolating between two cells takes two of them, and the shaders' last column or row counts from the one before it
	inline constexpr bool FlowMapGridAllowed(uint32_t flowW, uint32_t flowH) noexcept
	{
		return flowW >= 2u && flowH >= 2u;
	}

	inline constexpr void FlowMapGroups(uint32_t flowW, uint32_t flowH, uint32_t& gx, uint32_t& gy) noexcept
	{
		gx = (flowW + 7u) / 8u;
		gy = (flowH + 7u) / 8u;
	}

	// DeltaFlowMap's constants: the cells, how many of them are in a row of XeFG's flow, and from that to cells at the time of the frame
	inline constexpr uint32_t kFlowMapWords = 6u;
	inline void PackFlowMapConstants(const uint32_t w[51], uint32_t out[kFlowMapWords]) noexcept
	{
		const float move = OpticalUintBitsToFloat(w[47]) * OpticalUintBitsToFloat(w[50]);
		out[0] = w[36];
		out[1] = w[37];
		out[2] = w[46];
		out[3] = 0u;
		out[4] = OpticalFloatToUintBits(float(w[36]) / float(w[38]) * move);
		out[5] = OpticalFloatToUintBits(float(w[37]) / float(w[39]) * move);
	}

	// What the passes that read the flow take when it's DeltaFlowMap's: by the frame's size and not by its last pixel, since model 16 has the
	// cells' middles where model 18 has their first pixels, and without padding in the rows
	inline void PackFlowMapReader(const uint32_t w[51], uint32_t flowStep[4], uint32_t flowLast[4]) noexcept
	{
		flowStep[0] = OpticalFloatToUintBits(float(w[38]));
		flowStep[1] = OpticalFloatToUintBits(float(w[39]));
		flowLast[2] = w[36];
	}

	inline constexpr void SetSharpJitter(const uint32_t w[51], uint32_t out[48]) noexcept
	{
		out[16] = w[22];
		out[17] = w[23];
	}

	inline constexpr uint64_t SharpSplatBytes(const uint32_t w[51], bool columns) noexcept
	{
		return (uint64_t(w[16]) + (columns ? 1u : 0u)) * w[17] * 8u;
	}

	// The pair's stamp, 1 to 255, and 256 more if what the pair before left can be read
	inline constexpr uint32_t DeltaHudStamp(uint32_t pair, bool remembered) noexcept
	{
		return pair % 255u + 1u + (remembered ? 256u : 0u);
	}

	// Cleaner UI's lists of tiles of 16 x 16 pixels (build80/DeltaHudLists.glsl): the compositions' without interface, by the mask and by the
	// layer, DeltaHudLayer's, and the compositions' with what the game draws in both pictures, next to interface or without any, and of the tiles
	// without interface that read from ones with it. The buffer has what an indirect dispatch takes for each, with the count after it, the tiles, and a stamp for every tile
	enum DeltaHudList : uint32_t { kHudListPlain, kHudListMask, kHudListLayer, kHudListTrial, kHudListDrawn, kHudListMarks, kHudListReads, kHudLists };
	inline constexpr uint32_t kHudListStart[4] = { 64u, 0u, 1u, 0u };

	inline constexpr uint32_t DeltaHudGroups(uint32_t n, uint32_t size) noexcept
	{
		return (n + size - 1u) / size;
	}

	inline constexpr uint64_t DeltaHudListAt(uint32_t list) noexcept
	{
		return uint64_t(list) * sizeof(kHudListStart);
	}

	// After them, what DeltaHudBare.comp counts about the game's picture without interface (OpticalD3d12Policy::HudBareWatch). And what only the
	// GPU reads: a word, nine for each tile, another one, and one for each square of 4 x 4 tiles, and then one more for each tile and six counts,
	// and of what the game draws in both pictures two for each tile, 65 for each, 16 for each and five (build80/DeltaHudLists.glsl)
	// drawn: with those of what the game draws in both, which only DeltaHudDrawn writes. It doesn't run on the pictures that are made here
	inline constexpr uint32_t kHudBareCounts = 13u;
	inline constexpr uint64_t DeltaHudBareBytes(uint32_t tilesX, uint32_t tilesY, bool drawn = true) noexcept
	{
		return (kHudBareCounts + 2u + uint64_t(tilesX) * tilesY * (drawn ? 93u : 10u) + uint64_t((tilesX + 3u) / 4u) * ((tilesY + 3u) / 4u) + (drawn ? 11u : 6u)) * 4u;
	}

	inline constexpr uint64_t DeltaHudCountsAt(uint32_t width, uint32_t height) noexcept
	{
		const uint64_t x = DeltaHudGroups(width, 16u), y = DeltaHudGroups(height, 16u);
		return kHudLists * sizeof(kHudListStart) + (x * y * (kHudLists + 1u) + x * 2u) * 4u;
	}

	inline constexpr uint64_t DeltaHudListsBytes(uint32_t width, uint32_t height, bool drawn = true) noexcept
	{
		return DeltaHudCountsAt(width, height) + DeltaHudBareBytes(DeltaHudGroups(width, 16u), DeltaHudGroups(height, 16u), drawn);
	}

	struct OpticalGateInputs
	{
		int envOverride = -1; // -1 unset, 0 off, 1 force unverified_gpu
		bool iniEnabled = true;
		bool warpActive = false;
		bool crashLatched = false;
		bool extendedFormatsEnabled = false;
		uint32_t maxPushDescriptors = 0;
		uint32_t maxPushConstantsSize = 0;
		bool programsValid = false;
		uint32_t deviceId = 0;
		bool gpuVerified = false;
		bool allowUntested = false; // VulkanWarpAnyAmd
	};

	struct OpticalGateDecision
	{
		bool enabled = false;
		const char* reason = "unknown";
		bool gpuVerified = false;
	};

	// W1c-B §6 exact order: env_off -> warp_off -> latched -> no_extended_formats ->
	// push_descriptors -> no_program -> unverified_gpu.
	// XEFG_OPTICAL_COMPOSE=1 and VulkanWarpAnyAmd ONLY bypass unverified_gpu (never warp_off or latched).
	inline OpticalGateDecision EvaluateOpticalComposeGate(const OpticalGateInputs& in) noexcept
	{
		if (in.envOverride == 0 || (in.envOverride < 0 && !in.iniEnabled))
			return {false, "env_off", in.gpuVerified};
		if (!in.warpActive)
			return {false, "warp_off", in.gpuVerified};
		if (in.crashLatched)
			return {false, "latched", in.gpuVerified};
		if (!in.extendedFormatsEnabled)
			return {false, "no_extended_formats", in.gpuVerified};
		if (in.maxPushDescriptors < kOpticalMaxPushDescriptors || in.maxPushConstantsSize < 204u)
			return {false, "push_descriptors", in.gpuVerified};
		if (!in.programsValid)
			return {false, "no_program", in.gpuVerified};
		if (in.deviceId != kOpticalNavi22DeviceId)
		{
			if (in.envOverride == 1)
				return {true, "forced_unverified_gpu", in.gpuVerified};
			if (in.allowUntested)
				return {true, "ok_untested", in.gpuVerified};
			return {false, "unverified_gpu", in.gpuVerified};
		}
		return {true, "ok", in.gpuVerified};
	}

	// W1c-B §5.4: track stale warp images (u1..u4) across Close/Begin by VkImage handle.
	class OpticalStaleTracker
	{
	public:
		void MarkStale(const uint64_t images[4])
		{
			for (int i = 0; i < 4; ++i)
			{
				if (images[i] == 0) continue;
				if (!IsStale(images[i]))
					stale_.push_back(images[i]);
			}
		}

		void ClearOnWrite(uint64_t image) noexcept
		{
			Erase(image);
		}

		void ClearOnDestroy(uint64_t image) noexcept
		{
			Erase(image);
		}

		bool IsStale(uint64_t image) const noexcept
		{
			if (image == 0) return false;
			for (uint64_t h : stale_)
				if (h == image) return true;
			return false;
		}

		void ClearAll() noexcept { stale_.clear(); }
		size_t Size() const noexcept { return stale_.size(); }

	private:
		void Erase(uint64_t image) noexcept
		{
			if (image == 0) return;
			for (size_t i = 0; i < stale_.size(); )
			{
				if (stale_[i] == image)
				{
					stale_[i] = stale_.back();
					stale_.pop_back();
				}
				else
				{
					++i;
				}
			}
		}

		std::vector<uint64_t> stale_;
	};

	struct OpticalShaderManifestEntry
	{
		std::string name;
		std::string spvFile;
		std::string spvSha256;
		uint32_t bytes = 0;
		uint32_t pushConstantBytes = 0;
		std::vector<uint32_t> bindings;
	};

	struct OpticalManifestInfo
	{
		bool gpuVerified = false;
		OpticalShaderManifestEntry shaders[8]{};
		OpticalShaderManifestEntry columnShaders[3]{};
		bool hasColumnShaders = false;
		OpticalShaderManifestEntry sharpHudShaders[33]{};
		bool hasSharpHudShaders = false;
		OpticalShaderManifestEntry modeShaders[5]{};
		bool hasModeShaders = false;
		OpticalShaderManifestEntry model16Shaders[21]{};
		bool hasModel16Shaders = false;
		OpticalShaderManifestEntry turnShaders[44]{};
		bool hasTurnShaders = false;
		OpticalShaderManifestEntry straightShaders[12]{};
		bool hasStraightShaders = false;
	};

	inline constexpr const char* kOpticalShaderNames[8] = {
		"DeltaWarpMotion",
		"DeltaMotionMap",
		"DeltaWarpMap",
		"DeltaWarpMapHdr",
		"DeltaCompose",
		"DeltaComposeMap",
		"DeltaComposeQuads",
		"DeltaComposeMapRounded",
	};

	inline constexpr const char* kColumnSplatShaderNames[3] = {
		"DeltaSplatInverted",
		"DeltaSplatStandard",
		"DeltaMotionMapColumns",
	};

	// Sharper motion's compositions by quads, Cleaner UI's and its passes. The ones with columns read the splat as ColumnSplat writes it
	enum SharpHudShader : uint32_t
	{
		kSharpQuads, kSharpColumns, kSharpQuadsHudless, kSharpColumnsHudless,
		kSharpQuadsList, kSharpColumnsList, kSharpQuadsHud, kSharpColumnsHud,
		kQuadsList, kQuadsHud, kQuadsLayer, kQuadsBare, kQuadsReads, kQuadsSway, kQuadsDrawn, kQuadsMarks, kQuadsMade, kQuadsReadsMade,
		kHudMask, kHudGrow, kHudNear, kHudLayer, kHudTiles,
		kHudBare, kHudDrawn, kSwayCoarse, kSwayFine, kSwaySpread, kHudTilesBare, // by the game's picture without interface, as five of the ones above
		kHudMadeRaw, kHudMade, kHudMadeOlder, kHudBareMade, // and by one that is made here, as the last of them
		kSharpHudShaders
	};

	inline constexpr const char* kSharpHudShaderNames[kSharpHudShaders] = {
		"DeltaSharpQuads", "DeltaSharpColumns", "DeltaSharpQuadsHudless", "DeltaSharpColumnsHudless",
		"DeltaSharpQuadsList", "DeltaSharpColumnsList", "DeltaSharpQuadsHud", "DeltaSharpColumnsHud",
		"DeltaQuadsList", "DeltaQuadsHud", "DeltaQuadsLayer", "DeltaQuadsBare", "DeltaQuadsReads", "DeltaQuadsSway", "DeltaQuadsDrawn", "DeltaQuadsMarks", "DeltaQuadsMade",
		"DeltaQuadsReadsMade",
		"DeltaHudMask", "DeltaHudGrow", "DeltaHudNear", "DeltaHudLayer", "DeltaHudTiles",
		"DeltaHudBare", "DeltaHudDrawn", "DeltaHudSwayCoarse", "DeltaHudSwayFine", "DeltaHudSwaySpread", "DeltaHudTilesBare",
		"DeltaHudMadeRaw", "DeltaHudMade", "DeltaHudMadeOlder", "DeltaHudBareMade",
	};

	// The motion map for depth that isn't reversed and for motion vectors of the output's size, and Sharper motion's compositions for the
	// latter. What their specialization constants say: the map's normal, full and columns, and the compositions' columns
	enum ModeShader : uint32_t { kModeMotionMap, kModeSharpFull, kModeSharpFullHudless, kModeSharpFullList, kModeSharpFullHud, kModeShaders };
	inline constexpr const char* kModeShaderNames[kModeShaders] = {
		"DeltaMotionMapOthers", "DeltaSharpFull", "DeltaSharpFullHudless", "DeltaSharpFullList", "DeltaSharpFullHud",
	};

	// For XeFG's model 16: its flow worked out once in a frame, the warp by the motion map, and the compositions that read that flow
	enum Model16Shader : uint32_t
	{
		kM16FlowMap, kM16Warp, kM16WarpHdr, kM16Compose, kM16Quads,
		kM16SharpQuads, kM16SharpQuadsHudless, kM16SharpQuadsList, kM16SharpQuadsHud,
		kM16QuadsList, kM16QuadsHud, kM16QuadsLayer, kM16HudTiles,
		kM16QuadsBare, kM16QuadsSway, kM16HudTilesBare, kM16QuadsMade, kM16QuadsDrawn, kM16QuadsMarks,
		kM16QuadsReads, kM16QuadsReadsMade,
		kModel16Shaders
	};
	inline constexpr const char* kModel16ShaderNames[kModel16Shaders] = {
		"DeltaFlowMap", "DeltaWarpMap16", "DeltaWarpMap16Hdr", "DeltaComposeMap16", "DeltaQuads16",
		"DeltaSharpQuads16", "DeltaSharpQuads16Hudless", "DeltaSharpQuads16List", "DeltaSharpQuads16Hud",
		"DeltaQuads16List", "DeltaQuads16Hud", "DeltaQuads16Layer", "DeltaHudTiles16",
		"DeltaQuads16Bare", "DeltaQuads16Sway", "DeltaHudTiles16Bare", "DeltaQuads16Made", "DeltaQuads16Drawn", "DeltaQuads16Marks",
		"DeltaQuads16Reads", "DeltaQuads16ReadsMade",
	};

	// The warps by the motion map and the compositions that read it, once more along the camera's turn (DeltaTurn.glsl). Each one goes in place of
	// the one with its name but for the Turn, with the same bindings and constants, while the option is on
	inline constexpr uint32_t kTurnShaders = 44u;
	inline constexpr const char* kTurnShaderNames[kTurnShaders] = {
		"DeltaWarpMapTurn", "DeltaWarpMapHdrTurn", "DeltaComposeMapTurn", "DeltaComposeQuadsTurn",
		"DeltaSharpQuadsTurn", "DeltaSharpColumnsTurn", "DeltaSharpQuadsHudlessTurn", "DeltaSharpColumnsHudlessTurn",
		"DeltaSharpQuadsListTurn", "DeltaSharpColumnsListTurn", "DeltaSharpQuadsHudTurn", "DeltaSharpColumnsHudTurn",
		"DeltaQuadsListTurn", "DeltaQuadsHudTurn", "DeltaQuadsLayerTurn", "DeltaQuadsBareTurn", "DeltaQuadsSwayTurn",
		"DeltaSharpFullTurn", "DeltaSharpFullHudlessTurn", "DeltaSharpFullListTurn", "DeltaSharpFullHudTurn",
		"DeltaWarpMap16Turn", "DeltaWarpMap16HdrTurn", "DeltaComposeMap16Turn", "DeltaQuads16Turn",
		"DeltaSharpQuads16Turn", "DeltaSharpQuads16HudlessTurn", "DeltaSharpQuads16ListTurn", "DeltaSharpQuads16HudTurn",
		"DeltaQuads16ListTurn", "DeltaQuads16HudTurn", "DeltaQuads16LayerTurn", "DeltaQuads16BareTurn", "DeltaQuads16SwayTurn",
		"DeltaQuadsMadeTurn", "DeltaQuads16MadeTurn",
		"DeltaQuadsDrawnTurn", "DeltaQuadsMarksTurn", "DeltaQuads16DrawnTurn", "DeltaQuads16MarksTurn",
		"DeltaQuadsReadsTurn", "DeltaQuadsReadsMadeTurn", "DeltaQuads16ReadsTurn", "DeltaQuads16ReadsMadeTurn",
	};

	// Whether turned is what goes in place of name
	inline constexpr bool TurnsFor(std::string_view turned, std::string_view name) noexcept
	{
		return turned.size() == name.size() + 4u && turned.substr(0u, name.size()) == name && turned.substr(name.size()) == "Turn";
	}

	// Sharper motion's compositions for AMD's Windows driver: the same sums in the form of FakeMichau's own pass, which is reported clean there. Each one
	// goes in place of the one with its name but for the Straight, and for the Columns too: its specialization constants say whether the splat has
	// columns and whether the frames go along the camera's turn
	inline constexpr uint32_t kStraightShaders = 12u;
	inline constexpr const char* kStraightShaderNames[kStraightShaders] = {
		"DeltaSharpQuadsStraight", "DeltaSharpQuadsHudlessStraight", "DeltaSharpQuadsListStraight", "DeltaSharpQuadsHudStraight",
		"DeltaSharpFullStraight", "DeltaSharpFullHudlessStraight", "DeltaSharpFullListStraight", "DeltaSharpFullHudStraight",
		"DeltaSharpQuads16Straight", "DeltaSharpQuads16HudlessStraight", "DeltaSharpQuads16ListStraight", "DeltaSharpQuads16HudStraight",
	};
	// The one for name, kStraightShaders: there is none
	inline constexpr uint32_t StraightFor(std::string_view name) noexcept
	{
		constexpr std::string_view kColumns = "DeltaSharpColumns", kQuads = "DeltaSharpQuads", kIs = "Straight";
		const bool columns = name.substr(0u, kColumns.size()) == kColumns;
		const std::string_view stem = columns ? kQuads : name.substr(0u, (std::min)(name.size(), kQuads.size())),
			rest = name.substr(columns ? kColumns.size() : stem.size());
		for (uint32_t k = 0u; k < kStraightShaders; ++k)
		{
			const std::string_view is = kStraightShaderNames[k];
			if (is.size() == stem.size() + rest.size() + kIs.size() && is.substr(0u, stem.size()) == stem && is.substr(stem.size(), rest.size()) == rest)
				return k;
		}
		return kStraightShaders;
	}

	// Which of model 16's goes in place of one of Sharper motion's or Cleaner UI's, kModel16Shaders: none, it's the same one or isn't used
	inline constexpr uint32_t Model16ShaderFor(uint32_t sharpHudShader) noexcept
	{
		switch (sharpHudShader)
		{
		case kSharpQuads: return kM16SharpQuads;
		case kSharpQuadsHudless: return kM16SharpQuadsHudless;
		case kSharpQuadsList: return kM16SharpQuadsList;
		case kSharpQuadsHud: return kM16SharpQuadsHud;
		case kQuadsList: return kM16QuadsList;
		case kQuadsHud: return kM16QuadsHud;
		case kQuadsLayer: return kM16QuadsLayer;
		case kHudTiles: return kM16HudTiles;
		case kQuadsBare: return kM16QuadsBare;
		case kQuadsSway: return kM16QuadsSway;
		case kHudTilesBare: return kM16HudTilesBare;
		case kQuadsMade: return kM16QuadsMade;
		case kQuadsDrawn: return kM16QuadsDrawn;
		case kQuadsMarks: return kM16QuadsMarks;
		case kQuadsReads: return kM16QuadsReads;
		case kQuadsReadsMade: return kM16QuadsReadsMade;
		default: return kModel16Shaders;
		}
	}

	// The ones by the game's picture without interface. Without them Cleaner UI finds the interface as it does in a game that gives none
	inline constexpr bool IsBareShader(uint32_t sharpHudShader) noexcept
	{
		return (sharpHudShader >= kQuadsBare && sharpHudShader <= kQuadsMarks) || (sharpHudShader >= kHudBare && sharpHudShader <= kHudTilesBare);
	}

	// The ones by a picture without interface that is made here, for a game that gives none, which also need kHudTilesBare. With them the ones by
	// copies of the interface have nothing to do. Without them it's by those
	inline constexpr bool IsMadeShader(uint32_t sharpHudShader) noexcept
	{
		return sharpHudShader == kQuadsMade || sharpHudShader == kQuadsReadsMade || (sharpHudShader >= kHudMadeRaw && sharpHudShader <= kHudBareMade);
	}
	inline constexpr bool InsteadOfMade(uint32_t sharpHudShader) noexcept
	{
		return sharpHudShader == kSharpQuadsHud || sharpHudShader == kSharpColumnsHud || sharpHudShader == kQuadsHud || sharpHudShader == kQuadsLayer ||
			sharpHudShader == kHudTiles;
	}

	// ColumnSplat only knows model 18's splat
	inline constexpr bool ReadsColumns(uint32_t sharpHudShader) noexcept
	{
		return sharpHudShader == kSharpColumns || sharpHudShader == kSharpColumnsHudless || sharpHudShader == kSharpColumnsList ||
			sharpHudShader == kSharpColumnsHud;
	}

	// Which of Sharper motion's a setting needs with motion vectors of the output's size
	inline constexpr bool NeedsModeShader(uint32_t shader, bool sharp, bool cleanerUi) noexcept
	{
		return shader != kModeMotionMap && sharp && (cleanerUi || shader <= kModeSharpFullHudless);
	}

	// Which of them a setting needs
	inline constexpr bool NeedsSharpHudShader(uint32_t shader, bool sharp, bool cleanerUi) noexcept
	{
		if (shader <= kSharpColumnsHudless)
			return sharp;
		if (shader <= kSharpColumnsHud)
			return sharp && cleanerUi;
		return cleanerUi;
	}

	inline bool ParseOpticalManifestJson(const std::string& json, OpticalManifestInfo& out)
	{
		out = OpticalManifestInfo{};
		auto findKeyPos = [&](const std::string& hay, size_t start, size_t end, const char* key) -> size_t {
			const std::string pat = std::string("\"") + key + "\"";
			size_t pos = hay.find(pat, start);
			if (pos == std::string::npos || pos >= end) return std::string::npos;
			pos = hay.find(':', pos + pat.size());
			if (pos == std::string::npos || pos >= end) return std::string::npos;
			++pos;
			while (pos < end && (hay[pos] == ' ' || hay[pos] == '\t' || hay[pos] == '\r' || hay[pos] == '\n')) ++pos;
			return pos < end ? pos : std::string::npos;
		};
		auto parseBoolAt = [&](size_t pos, bool& val) -> bool {
			if (pos == std::string::npos) return false;
			if (json.compare(pos, 4, "true") == 0) { val = true; return true; }
			if (json.compare(pos, 5, "false") == 0) { val = false; return true; }
			return false;
		};
		auto parseStrAt = [&](size_t pos, size_t end, std::string& val) -> bool {
			if (pos == std::string::npos || pos >= end || json[pos] != '"') return false;
			size_t close = json.find('"', pos + 1);
			if (close == std::string::npos || close >= end) return false;
			val = json.substr(pos + 1, close - pos - 1);
			return true;
		};
		auto parseUintAt = [&](size_t pos, size_t end, uint32_t& val) -> bool {
			if (pos == std::string::npos || pos >= end || json[pos] < '0' || json[pos] > '9') return false;
			uint64_t acc = 0;
			while (pos < end && json[pos] >= '0' && json[pos] <= '9')
			{
				acc = acc * 10u + uint64_t(json[pos] - '0');
				++pos;
			}
			val = static_cast<uint32_t>(acc);
			return true;
		};
		auto parseUintArrayAt = [&](size_t pos, size_t end, std::vector<uint32_t>& vals) -> bool {
			if (pos == std::string::npos || pos >= end || json[pos] != '[') return false;
			size_t close = json.find(']', pos + 1);
			if (close == std::string::npos || close >= end) return false;
			vals.clear();
			size_t cur = pos + 1;
			while (cur < close)
			{
				while (cur < close && (json[cur] < '0' || json[cur] > '9')) ++cur;
				if (cur >= close) break;
				uint32_t v = 0;
				while (cur < close && json[cur] >= '0' && json[cur] <= '9')
				{
					v = v * 10u + uint32_t(json[cur] - '0');
					++cur;
				}
				vals.push_back(v);
			}
			return !vals.empty();
		};
		auto findObjectEnd = [&](size_t openBrace) -> size_t {
			if (openBrace == std::string::npos || openBrace >= json.size() || json[openBrace] != '{')
				return std::string::npos;
			int depth = 0;
			bool inStr = false;
			for (size_t i = openBrace; i < json.size(); ++i)
			{
				char ch = json[i];
				if (ch == '"' && (i == 0 || json[i - 1] != '\\')) inStr = !inStr;
				if (inStr) continue;
				if (ch == '{') ++depth;
				else if (ch == '}')
				{
					if (--depth == 0) return i + 1;
				}
			}
			return std::string::npos;
		};

		const size_t gvPos = findKeyPos(json, 0, json.size(), "optical_gpu_verified");
		if (!parseBoolAt(gvPos, out.gpuVerified))
			return false;
		const size_t optPos = findKeyPos(json, 0, json.size(), "optical_shaders");
		const size_t optEnd = findObjectEnd(optPos);
		if (optEnd == std::string::npos)
			return false;

		for (int i = 0; i < 8; ++i)
		{
			const size_t sPos = findKeyPos(json, optPos, optEnd, kOpticalShaderNames[i]);
			const size_t sEnd = findObjectEnd(sPos);
			if (sEnd == std::string::npos)
				return false;
			auto& e = out.shaders[i];
			e.name = kOpticalShaderNames[i];
			if (!parseStrAt(findKeyPos(json, sPos, sEnd, "spv_file"), sEnd, e.spvFile)) return false;
			if (!parseStrAt(findKeyPos(json, sPos, sEnd, "spv_sha256"), sEnd, e.spvSha256)) return false;
			if (e.spvSha256.size() != 64u) return false;
			if (!parseUintAt(findKeyPos(json, sPos, sEnd, "bytes"), sEnd, e.bytes) || e.bytes == 0u) return false;
			if (!parseUintAt(findKeyPos(json, sPos, sEnd, "push_constant_bytes"), sEnd, e.pushConstantBytes) ||
			    e.pushConstantBytes == 0u)
				return false;
			if (!parseUintArrayAt(findKeyPos(json, sPos, sEnd, "bindings"), sEnd, e.bindings)) return false;
		}
		// Optional shaders: missing or invalid leaves its has... below false without breaking W1c.
		const auto optional = [&](const char* const* names, uint32_t count, OpticalShaderManifestEntry* entries) {
			for (uint32_t i = 0; i < count; ++i)
			{
				const size_t sPos = findKeyPos(json, optPos, optEnd, names[i]);
				const size_t sEnd = findObjectEnd(sPos);
				if (sEnd == std::string::npos) return false;
				auto& e = entries[i];
				e.name = names[i];
				if (!parseStrAt(findKeyPos(json, sPos, sEnd, "spv_file"), sEnd, e.spvFile) ||
				    !parseStrAt(findKeyPos(json, sPos, sEnd, "spv_sha256"), sEnd, e.spvSha256) ||
				    e.spvSha256.size() != 64u ||
				    !parseUintAt(findKeyPos(json, sPos, sEnd, "bytes"), sEnd, e.bytes) || e.bytes == 0u ||
				    !parseUintAt(findKeyPos(json, sPos, sEnd, "push_constant_bytes"), sEnd, e.pushConstantBytes) ||
				    e.pushConstantBytes == 0u ||
				    !parseUintArrayAt(findKeyPos(json, sPos, sEnd, "bindings"), sEnd, e.bindings))
					return false;
			}
			return true;
		};
		out.hasColumnShaders = optional(kColumnSplatShaderNames, 3u, out.columnShaders);
		out.hasSharpHudShaders = optional(kSharpHudShaderNames, kSharpHudShaders, out.sharpHudShaders);
		out.hasModeShaders = optional(kModeShaderNames, kModeShaders, out.modeShaders);
		out.hasModel16Shaders = optional(kModel16ShaderNames, kModel16Shaders, out.model16Shaders);
		out.hasTurnShaders = optional(kTurnShaderNames, kTurnShaders, out.turnShaders);
		out.hasStraightShaders = optional(kStraightShaderNames, kStraightShaders, out.straightShaders);
		return true;
	}

	inline constexpr const char* OpticalComposeUiLabel(bool opticalActive, bool warpActive) noexcept
	{
		if (opticalActive) return "Warp: rewritten, not stored (Delta-FG)";
		return DeltaWarpUiLabel(warpActive);
	}

	// A driver that refuses a compute pipeline is asked once more without its optimizer. Intel's Windows driver answered VK_ERROR_UNKNOWN
	// on Arc A-series GPUs for shaders that it then made that way: Longshot found it (gpu/vk/vk_draw.cpp, GPL-3.0-or-later). For the
	// pipelines nothing else can stand in for. Out of memory and a lost device stay what they are
	inline constexpr bool WorthWithoutOptimizer(int32_t result) noexcept
	{
		return result == -13 || result == -3; // VK_ERROR_UNKNOWN, VK_ERROR_INITIALIZATION_FAILED
	}

	inline constexpr uint32_t kPipelineWithoutOptimizer = 0x1u; // VK_PIPELINE_CREATE_DISABLE_OPTIMIZATION_BIT

	template <class Create, class Device, class Cache, class Info, class Pipeline>
	auto CreateComputePipeline(Create create, Device device, Cache cache, Info info, Pipeline* pipeline)
	{
		const auto result = create(device, cache, 1u, &info, nullptr, pipeline);
		if (!WorthWithoutOptimizer(static_cast<int32_t>(result)) || (info.flags & kPipelineWithoutOptimizer) != 0u)
			return result;
		info.flags |= kPipelineWithoutOptimizer;
		*pipeline = Pipeline{};
		const auto second = create(device, cache, 1u, &info, nullptr, pipeline);
		return static_cast<int32_t>(second) == 0 ? second : result;
	}

} // namespace VulkanPolicy
