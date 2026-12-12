#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Phase 1 D3D12 runtime for DP4A Performance (model 18, Port/dot4 only, NO WaveMatrix / matrix cores).
// Classifies XeFG model-18 compute PSOs and tracks/captures CoarseFlow, RefineFlow, and FusionUNet
// dispatches via wmma_route's existing shadow vtable without touching any matrix backend.

#include "Dp4aPerformancePolicy.h"

#if defined(_WIN32) || defined(XEFG_LINUX_SYNTAX_CHECK)
#include <d3d12.h>
#include "../XeFG.h"
#endif

#include <cstdint>
#include <string>

namespace xefg_dp4a_perf
{

using LogFn = void (*)(const char* stage, const std::string& fields) noexcept;

struct RuntimeStats
{
	bool active = false;
	bool matrixOff = true;
	bool shaderPackReady = false;
	uint32_t partsReadyMask = 0u;
	uint32_t partsSeenMask = 0u;
	uint32_t partsPortedMask = 0u;
	uint32_t knownPsoCount = 0u;
};

void SetLogFunction(LogFn fn) noexcept;
bool IsDisabledByEnv() noexcept;
bool IsShaderPackAvailable() noexcept;
RuntimeStats GetStats() noexcept;

#if defined(_WIN32) || defined(XEFG_LINUX_SYNTAX_CHECK)
void OnCreateComputePipelineState(ID3D12Device* device, const D3D12_COMPUTE_PIPELINE_STATE_DESC* desc, void* pso) noexcept;
void BeginRecording(ID3D12GraphicsCommandList* list, bool active) noexcept;
void EndRecording(xefgd_result_t result) noexcept;
void OnSetPipelineState(ID3D12GraphicsCommandList* list, ID3D12PipelineState* pso) noexcept;
void OnSetRootSignature(ID3D12GraphicsCommandList* list, ID3D12RootSignature* rs) noexcept;
void OnSetRootDescriptorTable(ID3D12GraphicsCommandList* list, UINT rootParamIndex, D3D12_GPU_DESCRIPTOR_HANDLE base) noexcept;
void OnSetRoot32BitConstant(ID3D12GraphicsCommandList* list, UINT rootParamIndex, UINT srcData, UINT destOffset) noexcept;
void OnSetRoot32BitConstants(ID3D12GraphicsCommandList* list, UINT rootParamIndex, UINT numValues, const void* pSrcData, UINT destOffset) noexcept;
void OnSetRootVirtualAddress(ID3D12GraphicsCommandList* list, UINT rootParamIndex, D3D12_GPU_VIRTUAL_ADDRESS addr) noexcept;
// Returns true if Dp4aPort consumed/handled the dispatch; false means execute XeFG's stock dispatch.
bool OnDispatch(ID3D12GraphicsCommandList* list, UINT x, UINT y, UINT z) noexcept;
void ReleaseDevice(ID3D12Device* device) noexcept;
#endif

} // namespace xefg_dp4a_perf
