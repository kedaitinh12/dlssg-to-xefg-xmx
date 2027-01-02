// XeFG's frame interpolation with its default network, model 18, or with its multi-frame one, model 16. libxess_fg.dll is a file here that two things are read from: the
// network's numbers (Weights.h) and XeFG's own shaders (StockShaders.h). The dll is never loaded. What its code would do, sizes,
// constants, bindings and the order of the passes, is done here instead, the same way: the network port (NetworkPort.h) knows XeFG's
// passes by their shaders and takes the place of most of them. The ones it can't run are XeFG's own.
#pragma once

#include "Platform.h"

#include <cstdint>
#include <filesystem>

// XeFG's results: 0 = success, > 0 a pair that is refused, < 0 an error
using xefgd_result_t = int32_t;
constexpr xefgd_result_t XEFGD_RESULT_SUCCESS = 0;

using xefgd_handle_t = struct xefgd_context_t*;

constexpr uint32_t XEFGD_INIT_FLAG_INVERTED_DEPTH = 1u << 0;
constexpr uint32_t XEFGD_INIT_FLAG_JITTERED_MV = 1u << 4;

// What of the UI is known. AUTO goes by the textures there are
constexpr uint32_t XEFGD_UI_MODE_AUTO = 0;
constexpr uint32_t XEFGD_UI_MODE_BACKBUFFER_HUDLESS = 4;

struct xefgd_2d_t
{
	uint32_t x;
	uint32_t y;
};

struct xefgd_init_params_t
{
	xefgd_2d_t outputResolution; // of the generated frames, normally the back buffer's
	uint32_t backBufferFormat;   // DXGI_FORMAT of the outputs: 8-bit RGBA or BGRA, or 10-bit RGBA
	uint32_t initFlags;          // XEFGD_INIT_FLAG_*
	uint32_t maxInterpolatedFrames;
	uint32_t uiMode;             // XEFGD_UI_MODE_*, only applied when xefgd_exec_params_t::uiCompositionEnabled is set
	bool multiFrame;             // model 16. Not with XEFGD_INIT_FLAG_JITTERED_MV, and only when WithoutMultiFrame has nothing to say
};

// One input texture, in D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE during Execute
struct xefgd_resource_t
{
	ID3D12Resource* pResource;
	xefgd_2d_t base; // top left of the valid region
	xefgd_2d_t size; // must be non zero
};

// One real frame
struct xefgd_frame_t
{
	xefgd_resource_t backBuffer;    // final color, with UI
	xefgd_resource_t depth;
	xefgd_resource_t motionVectors; // only next's are read
	xefgd_resource_t uiTexture;
	xefgd_resource_t hudlessColor;
	float viewMatrix[16];           // row major, all zero disables scene change detection
	float jitterOffset[2];
	float motionVectorScale[2];     // must be non zero
};

// Generated frame i is at t = (i + 1) / (numInterpolatedFrames + 1) between prev and next.
// A call writes frames [firstFrameIndex, firstFrameIndex + frameCount), frameCount 0 meaning all of them. The per pair work only
// runs in a call starting at 0, later calls reuse it and must pass the same frames
struct xefgd_exec_params_t
{
	xefgd_frame_t prev;
	xefgd_frame_t next;
	// numInterpolatedFrames textures in the init format, ALLOW_UNORDERED_ACCESS, in UNORDERED_ACCESS
	ID3D12Resource* const* ppOutputs;
	const xefgd_2d_t* pOutputBases;
	uint32_t numInterpolatedFrames;
	uint32_t uiCompositionEnabled;
	uint32_t firstFrameIndex;
	uint32_t frameCount;
};

namespace XeFG
{
	enum class LoadState
	{
		NotTried,
		Loaded,
		Failed,
	};

	struct LibraryInfo
	{
		std::filesystem::path path;
		uint16_t major = 0;
		uint16_t minor = 0;
		uint16_t patch = 0;
	};

	// Reads libxess_fg.dll: the one next to this library, else the one in <folder> when this library is in
	// <folder>/custom/<any name>/dlssg. Only tries once. Takes some tenths of a second
	bool Load();

	// Can be called from any thread, Library is only set once this says Loaded
	LoadState State();
	const LibraryInfo& Library();

	// Why model 16 can't run, empty where it can: its shaders for other GPUs than Intel's are in a folder xefg_mfg_programs next to this library
	std::string WithoutMultiFrame();

	// Creates the pipelines every context on device takes, which are kept until Release. For a thread that nobody waits for: the
	// first context creates what isn't there yet
	void Prepare(ID3D12Device* device, bool multiFrame);
	// Before device goes, when no context is left
	void Release(ID3D12Device* device);

	// XeFG draws debug lines into the generated frames, from the next Execute on
	void SetDebugLines(bool enable);

	xefgd_result_t CreateContext(ID3D12Device* device, const xefgd_init_params_t& params, xefgd_handle_t* context);
	// time in (0, 1) is the generated frame's position between prev and next, for a call with frameCount 1. 0: by its index
	xefgd_result_t Execute(xefgd_handle_t context, ID3D12GraphicsCommandList* cmdList, const xefgd_exec_params_t& params,
		float time = 0.0f);
	// The GPU has to be done with the context
	void Destroy(xefgd_handle_t context);
} // namespace XeFG
