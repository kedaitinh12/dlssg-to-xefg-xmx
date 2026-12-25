#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// What Intel's libxess.dll and libxess_dx11.dll are called with, from their documentation (XeSS SDK 2, xess.h, xess_d3d12.h and xess_d3d11.h). By
// itself here for the test, which has functions of its own.

#include "Upscaler.h"

#include <cstddef>

namespace xemfg_standalone
{
namespace xess
{
using Handle = struct XessContext*;
struct Size
{
	uint32_t x, y;
};
struct Version
{
	uint16_t major, minor, patch, reserved;
};

enum Quality : int32_t
{
	UltraPerformance = 100, Performance = 101, Balanced = 102, QualityMode = 103, UltraQuality = 104, UltraQualityPlus = 105, AntiAliasing = 106,
};
enum InitFlag : uint32_t
{
	InvertedDepth = 1u << 1, ExposureTexture = 1u << 2, LdrColor = 1u << 6, JitteredMotion = 1u << 7, AutoExposure = 1u << 8,
};

struct InitParams
{
	Size output;
	int32_t quality;
	uint32_t flags;
	uint32_t creationNodes, visibleNodes;
	ID3D12Heap* buffers;
	uint64_t bufferOffset;
	ID3D12Heap* textures;
	uint64_t textureOffset;
	void* pipelines;
};
static_assert(sizeof(InitParams) == 64u && offsetof(InitParams, buffers) == 24u);

struct ExecuteParams
{
	ID3D12Resource* color;
	ID3D12Resource* motion;
	ID3D12Resource* depth;
	ID3D12Resource* exposure;
	ID3D12Resource* responsive;
	ID3D12Resource* output;
	float jitterX, jitterY, exposureScale;
	uint32_t reset, width, height;
	Size colorAt, motionAt, depthAt, responsiveAt, reserved, outputAt;
	ID3D12DescriptorHeap* heap;
	uint32_t heapOffset;
};
static_assert(sizeof(ExecuteParams) == 136u && offsetof(ExecuteParams, jitterX) == 48u && offsetof(ExecuteParams, heap) == 120u);

struct InitParams11
{
	Size output;
	int32_t quality;
	uint32_t flags;
};
static_assert(sizeof(InitParams11) == 16u);

struct ExecuteParams11
{
	ID3D11Resource* color;
	ID3D11Resource* motion;
	ID3D11Resource* depth;
	ID3D11Resource* exposure;
	ID3D11Resource* responsive;
	ID3D11Resource* output;
	float jitterX, jitterY, exposureScale;
	uint32_t reset, width, height;
	Size colorAt, motionAt, depthAt, responsiveAt, reserved, outputAt;
};
static_assert(sizeof(ExecuteParams11) == 120u && offsetof(ExecuteParams11, jitterX) == 48u);

template <class Device, class Init, class Execute>
struct Api
{
	int32_t (*version)(Version*) = nullptr;
	int32_t (*create)(Device*, Handle*) = nullptr;
	int32_t (*init)(Handle, const Init*) = nullptr;
	Execute execute = nullptr;
	int32_t (*destroy)(Handle) = nullptr;
	int32_t (*motionScale)(Handle, float, float) = nullptr;
	int32_t (*inputSize)(Handle, const Size*, int32_t, Size*) = nullptr;
	int32_t (*inputSizes)(Handle, const Size*, int32_t, Size*, Size*, Size*) = nullptr; // the best, the least and the most. From XeSS 1.2 on
};
using Api12 = Api<ID3D12Device, InitParams, int32_t (*)(Handle, ID3D12GraphicsCommandList*, const ExecuteParams*)>;
using Api11 = Api<ID3D11Device, InitParams11, int32_t (*)(Handle, const ExecuteParams11*)>;
} // namespace xess

std::unique_ptr<SrBackend11> MakeXess11(ID3D11Device* device, const OptiUpscale& first, bool exposed, const xess::Api11& api, std::string& why);

} // namespace xemfg_standalone
