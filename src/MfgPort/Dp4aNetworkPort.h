#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Trimmed upstream dlssg-to-xefg D3D12 NetworkPort for Model 18
// (coarse flow net, refinement flow net, fusion U-Net; INT8 DP4A DotProduct + SM 6.10 LinAlg DXIL).
// Upstream source: dlssg-to-xefg NetworkPort.cpp (2026-12-13 / #207).
//
// Ownership: wmma_route.cpp remains the sole owner of ID3D12GraphicsCommandList vtable hooks
// and forwards root-state and dispatch events here after ShareFlows and FlowUp retiming.

#include "Dp4aPerformancePolicy.h"
#include "DeepReusePolicy.h"
#include "KernelTrialPolicy.h"
#include "NetworkPortPolicy.h"
#include "../vulkan/VulkanDp4aPolicy.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#if defined(_WIN32) || defined(XEFG_LINUX_SYNTAX_CHECK)
#include <d3d12.h>

namespace xefg_dp4a_port
{

using LogFn = void (*)(const char* stage, const std::string& fields) noexcept;

struct RunConfig
{
	using VulkanVariantReaderFn = bool (*)(ID3D12Device* device, const char* variantName,
		std::vector<uint32_t>& outSpv, std::vector<uint8_t>& outRs, uint32_t& outLanes) noexcept;

	xefg_network_port::NetworkPortBackend backend = xefg_network_port::NetworkPortBackend::DotProduct;
	xefg_network_port::LinAlgShape linAlgShape = xefg_network_port::LinAlgShape::None;
	bool linAlgRtx50 = false;
	uint32_t dotWaveSize = 32u;
	int32_t model = 18; // or kPortedXmxModel
	bool vulkan = false;
	bool shaderInt16 = false; // the Vulkan device's feature
	const VulkanDp4aPolicy::VulkanDotTables* vulkanTables = nullptr;
	const VulkanDp4aPolicy::VulkanDotTables* vulkanUsualTables = nullptr; // with faster kernels in vulkanTables: the ones they have to give the bytes of
	uint32_t trialWait = 60u; // recordings after which the GPU has long run one and what it copied can be read
	// XEFG_FAST_NETWORKS_TEST, by the numbers of the faster sets of kernels (KernelContest): those that write something else, a bit for each, and how many
	// times what they were their times are taken for, so that it's known who wins
	uint32_t trialFails = 0u;
	std::array<double, xefg_dp4a_perf::KernelContest::kMost> takes{ 1.0, 1.0, 1.0, 1.0, 1.0 };
	bool timed = true;        // each part is timed against the way without the port, and stays where it takes less time
	bool software = false;    // Vulkan by the CPU
	double portTakes = 1.0;   // XEFG_NETWORK_TIMES_TEST: for the port's times
	VulkanVariantReaderFn readVulkanVariant = nullptr;
};

struct CmdListOrig
{
	void (STDMETHODCALLTYPE* bind)(ID3D12GraphicsCommandList*, ID3D12PipelineState*) = nullptr;
	void (STDMETHODCALLTYPE* setRootSig)(ID3D12GraphicsCommandList*, ID3D12RootSignature*) = nullptr;
	void (STDMETHODCALLTYPE* setRootTable)(ID3D12GraphicsCommandList*, UINT, D3D12_GPU_DESCRIPTOR_HANDLE) = nullptr;
	void (STDMETHODCALLTYPE* setConstant)(ID3D12GraphicsCommandList*, UINT, UINT, UINT) = nullptr;
	void (STDMETHODCALLTYPE* setConstants)(ID3D12GraphicsCommandList*, UINT, UINT, const void*, UINT) = nullptr;
	void (STDMETHODCALLTYPE* setRootCbv)(ID3D12GraphicsCommandList*, UINT, D3D12_GPU_VIRTUAL_ADDRESS) = nullptr;
	void (STDMETHODCALLTYPE* setRootSrv)(ID3D12GraphicsCommandList*, UINT, D3D12_GPU_VIRTUAL_ADDRESS) = nullptr;
	void (STDMETHODCALLTYPE* setRootUav)(ID3D12GraphicsCommandList*, UINT, D3D12_GPU_VIRTUAL_ADDRESS) = nullptr;
	void (STDMETHODCALLTYPE* dispatch)(ID3D12GraphicsCommandList*, UINT, UINT, UINT) = nullptr;
	void (STDMETHODCALLTYPE* resourceBarrier)(ID3D12GraphicsCommandList*, UINT, const D3D12_RESOURCE_BARRIER*) = nullptr;
	// To, its offset, from, its offset, bytes. What goes to a readback buffer can be read once the GPU is done. Only on Vulkan
	void (STDMETHODCALLTYPE* copyBuffer)(ID3D12GraphicsCommandList*, ID3D12Resource*, UINT64, ID3D12Resource*, UINT64, UINT64) = nullptr;
};

void SetLog(LogFn fn) noexcept;

// Checks SM 6.6 + WaveOps + wave 32/64 and XEFG_DOT_PORT / DLSSG_TO_XEFG_DOT / DLSSG_TO_XEFG_DOT_WAVE,
// returning None / Usable / Preferred and logging a one-line `dot_port` summary.
xefg_dp4a_perf::DotSupportDecision CheckDotProducts(ID3D12Device* device, uint32_t vendorId) noexcept;

// True on the worker thread while compiling a ported dot/linalg/repack/up kernel PSO so device hooks skip it.
bool IsCreatingKernel() noexcept;

// Called from HookCreateComputePipelineState for provider compute PSOs.
void OnPipeline(ID3D12PipelineState* pso, const void* blob, size_t size) noexcept;

struct PipelineStats
{
	uint64_t coarse{0};
	uint64_t refine{0};
	uint64_t unet{0};
};
void ResetPipelineStats() noexcept;
PipelineStats GetPipelineStats() noexcept;

// Called by wmma_route around XeFG::Execute when DP4A Performance NetworkPort (DotProduct or LinAlg) is active.
void Begin(ID3D12GraphicsCommandList* list, const CmdListOrig& orig, const RunConfig& cfg) noexcept;
void End() noexcept;

// Forwarded from wmma_route's single command-list vtable hook while Begin..End is active.
void OnResetOrClear() noexcept;
void OnSetPipelineState(ID3D12PipelineState* pso) noexcept;
void OnSetRootSignature(ID3D12RootSignature* rootSignature) noexcept;
void OnSetTable(UINT rootParamIndex, D3D12_GPU_DESCRIPTOR_HANDLE baseDescriptor) noexcept;
void OnSetConstant(UINT rootParamIndex, UINT srcData, UINT destOffset) noexcept;
void OnSetConstants(UINT rootParamIndex, UINT num32BitValues, const void* pSrcData, UINT destOffset) noexcept;
void OnSetCbv(UINT rootParamIndex, D3D12_GPU_VIRTUAL_ADDRESS bufferLocation) noexcept;
void OnSetSrv(UINT rootParamIndex, D3D12_GPU_VIRTUAL_ADDRESS bufferLocation) noexcept;
void OnSetUav(UINT rootParamIndex, D3D12_GPU_VIRTUAL_ADDRESS bufferLocation) noexcept;

// Returns true if the dispatch was consumed (buffered or replaced/replayed by the port).
// Returns false for non-ported shaders (FlowUp, PaddedSplat, etc.) or failed/disabled parts.
bool OnDispatch(ID3D12GraphicsCommandList* list, UINT x, UINT y, UINT z) noexcept;
// Behind a dispatch for which OnDispatch returned false, once it's in the list by whichever shader
void AfterDispatch() noexcept;

// False: the port runs wherever it can, as somebody chose it by hand, which NetworkPortBackend does on Direct3D 12. Otherwise each part is timed in the game against the way without the port
void SetTimed(bool timed) noexcept;
uint32_t TimesTest() noexcept; // XEFG_NETWORK_TIMES_TEST, for software renderers: with 1 the port's times count a quarter, with 2 four times

// Number of parts (0..3) actively ported on recent executions.
uint32_t PortedParts() noexcept;
// Those of them that the port runs, because the way without it isn't quicker
uint32_t RunningParts() noexcept;
// What the clock says of the port on this card, to go behind "on" in the menu. Empty: nothing yet
std::string GetPortSpeed() noexcept;

// The faster kernels on DX12: Delta-FG's in waves of 32 on RDNA 2 (Dp4aFastKernels.h), and the usual ones in waves of 64 there and on RDNA 3. dir is the
// delta_fg folder; an empty one keeps the folder that was given before. The switch works while the game runs.
void ConfigureFastNetworks(bool enabled, const std::filesystem::path& dir) noexcept;
// Direct3D 12 on RDNA 2: ACO's machine code is among the faster networks (the option AcoUNet)
void SetAcoKernels(bool on) noexcept;
std::string GetAcoStatus();
void SetFastNetworksMeasureSuspended(bool suspended) noexcept;

// The fusion U-Net at a part of its size, on DX12 with the dot product kernels and in AMD's and CUDA's chains for model 16: 0 whole, 1 three quarters, 2 half
// (xefg_network_port::ScaledUNetSize). Works while the game runs.
void SetUNetScale(int32_t scale) noexcept;
int32_t WantedUNetScale() noexcept; // 0 while M1 compares without
// From 3x on the side frames of a pair (xefg_network_port::IsSideFrame) at half the size, whatever SetUNetScale says, and in tensors of their own, so that no
// size changes from one frame to the next
void SetUNetSideHalf(bool on) noexcept;
// Which generated frames of a pair the Execute that begins makes: the first one's place from 1 on, and how many the pair has. NextUNet: a U-Net begins, one
// for each frame. WantedUNetScale is about that one. All on the thread that records
// first.place, first.count: these. The rest is for DeepReusePolicy.h
void BeginPairFrames(const xefg_deep_reuse::Frame& first) noexcept;
void NextUNet() noexcept;
// Right after BeginPairFrames where that one was only told the place: the rest of Frame, by which DeepReusePolicy.h decides
void DescribePair(uint64_t of, float turn, bool cut) noexcept;
bool IsSideUNet() noexcept;
// The U-Net's inner layers once in so many of the game's pictures, 1: always. The same routes as SetUNetScale, and as that it works while the game runs
void SetDeepReuse(int32_t every) noexcept;
// Asked once for the U-Net that NextUNet began, by the route that records it, unless it has to be whole
xefg_deep_reuse::Layers TakeDeepLayers(uint32_t width, uint32_t height) noexcept;
struct DeepReuseCounts
{
	uint64_t taken, made;
};
DeepReuseCounts GetDeepReuse() noexcept; // U-Nets that went without them since the setting is what it is, and those that made them for the next ones
// The coarse flow net but for its last layer once in so many of the game's pictures, 1: always. Where each frame of a pair has flows of its own it always runs
void SetCoarseReuse(int32_t every) noexcept;
DeepReuseCounts GetCoarseReuse() noexcept; // as GetDeepReuse
int32_t GetUNetModel() noexcept; // whose U-Net it has run last, 0: none yet
// M1: as if the setting was off for the moment
void SetUNetScaleMeasureSuspended(bool suspended) noexcept;
void SetModel16MeasureSuspended(bool suspended) noexcept;
struct UNetSizes
{
	uint32_t fullWidth, fullHeight, width, height; // XeFG's and what the last one ran at; all 0 before the first
};
UNetSizes GetUNetSizes() noexcept;
UNetSizes GetUNetSideSizes() noexcept; // the side frames'
void ReportUNetSizes(uint32_t fullWidth, uint32_t fullHeight, uint32_t width, uint32_t height) noexcept; // by whichever runs it
struct FastNetworksStatus
{
	bool usable = false; // every part has its faster kernels compiled, whether or not M1 is holding them back
	std::string reason = "off_in_menu";
};
FastNetworksStatus GetFastNetworksStatus() noexcept;

// On the software renderer, by XEFG_FAST_NETWORKS_TEST
bool IsTestingFastNetworks() noexcept;
// There, with XEFG_FAST_NETWORKS_TEST=4: those for RDNA 3, which are upstream's in waves of 64
bool AreFastNetworksWide() noexcept;
// The networks are recorded by this port on a card that is neither RDNA 2 nor RDNA 3
bool AreFastNetworksForOthers() noexcept;
bool HasFailedVulkanFastVariant() noexcept;
// Vulkan's faster kernels: in use once every one of them gave the bytes of the usual one, which is there then, too
enum class VulkanFastKernels : uint8_t { Compared, InUse, InUseWithFewerProducts };
VulkanFastKernels GetVulkanFastKernels() noexcept;
// What the clock says of them on this card, DX12's too, to go behind "on" in the menu. Empty: nothing yet
std::string GetFastNetworksSpeed() noexcept;

// Drops device-bound kernels/tensors/shaders and waits for the background compiler thread to go idle.
void Release(ID3D12Device* device) noexcept;

} // namespace xefg_dp4a_port
#endif
