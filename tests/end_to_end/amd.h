#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// What amd.cpp, which stands in for AMD's dlls in ray_reconstruction.cpp, has been asked

#include "../../third_party/ffx_api/api/include/dx12/ffx_api_dx12.h"
#include "../../third_party/ffx_api/denoisers/include/ffx_denoiser.h"
#include "../../third_party/ffx_api/upscalers/include/ffx_upscale.h"
#include "../../third_party/openrr/opennr_rr_api.h"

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
	ID3D12Resource* spoiled = nullptr; // for the test to set: 8x8 points that the denoiser gives in the place of its own, at 16,16 of the diffuse and 20,16 of the specular light
};
// And as Streamline's interposer
struct SeenStreamline
{
	static constexpr uint32_t kAnswer = 0x1234u;
	uint32_t told = 0u;
	const void *values = nullptr, *frame = nullptr, *viewport = nullptr;
};
// And as OpenRR's runtime
struct SeenOpenRr
{
	uint32_t made = 0u, gone = 0u, recorded = 0u, refused = 0u; // refused: an nvngx_dlssd.dll
	OnrRrCreateInfo create{};
	OnrRrFrame frame{};
	wchar_t network[260]{};
	int32_t mode = -1;
	uint32_t backend = ONR_RR_BACKEND_D3D12; // for the test to set
	const char* wrong = nullptr;
};
