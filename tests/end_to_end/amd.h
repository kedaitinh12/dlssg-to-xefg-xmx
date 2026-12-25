#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// What amd.cpp, which stands in for AMD's dlls in ray_reconstruction.cpp, has been asked

#include "../../third_party/ffx_api/api/include/dx12/ffx_api_dx12.h"
#include "../../third_party/ffx_api/denoisers/include/ffx_denoiser.h"
#include "../../third_party/ffx_api/upscalers/include/ffx_upscale.h"

struct Seen
{
	uint32_t made = 0u, gone = 0u; // contexts
	uint32_t denoised = 0u, upscaled = 0u;
	ffxCreateContextDescDenoiser denoiser{};
	ffxDispatchDescDenoiser denoise{};
	uint64_t signalType[2]{};
	FfxApiDenoiserSignal light[2]{};
	float stability = -1.0f;
	ffxCreateContextDescUpscale upscaler{};
	ffxDispatchDescUpscale upscale{};
	const char* wrong = nullptr;
};
