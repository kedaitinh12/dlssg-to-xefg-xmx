#pragma once

#include "NGX.h"
#include "NetworkPort.h"
#include "SpeedTest.h"
#include "Timing.h"
#include "WaveMatrix.h"
#include "XeFG.h"

#include <memory>
#include <string>

using Microsoft::WRL::ComPtr;

// One DLSSG feature instance, driving one XeFG context
class FrameGenerator
{
public:
	// 6x
	static constexpr uint32_t MaxFrames = 5;

	explicit FrameGenerator(ID3D12Device* device) : device(device) {}

	// The layout the caller's depth, motion vectors and HUDless color are in, which it says in OptiScaler.DLSSG.InputLayout
	static VkImageLayout InputLayout(const NGXParameter& params);

	// Called once per generated frame, DLSSG.MultiFrameIndex 1 starts a new real frame
	NGXResult Evaluate(ID3D12GraphicsCommandList* cmdList, const NGXParameter& params);

	// The last evaluation's output is a generated frame, not the real one again
	bool Generated() const { return shown; }

	// Destroys generator once the GPU is done with what it recorded (DeferredDestroy)
	static void Retire(std::shared_ptr<FrameGenerator> generator);

private:
	// What the context was created for, it's recreated when any of it changes
	struct Settings
	{
		uint32_t width = 0;
		uint32_t height = 0;
		DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
		uint32_t initFlags = 0;
		uint32_t uiMode = XEFGD_UI_MODE_AUTO;
		WaveMatrix::Path waveMatrix = WaveMatrix::Path::None; // int8 wave matrices for the default network
		bool multiFrame = false; // model 16

		bool operator==(const Settings&) const = default;
	};

	// Copies of a real frame's inputs, XeFG reads them after the game moved on
	struct Frame
	{
		ComPtr<ID3D12Resource> backbuffer;
		ComPtr<ID3D12Resource> hudless;
		ComPtr<ID3D12Resource> depth;
		ComPtr<ID3D12Resource> mvecs;
		// The game's, distorted like its image, on their way to the two above (DistortInputs)
		ComPtr<ID3D12Resource> distortedDepth;
		ComPtr<ID3D12Resource> distortedMvecs;
		// The game's own 16-bit HDR colors where a shader can't read them from its images (CaptureColor)
		ComPtr<ID3D12Resource> exactBackbuffer;
		ComPtr<ID3D12Resource> exactHudless;
		// For Cleaner UI the middle of the game's HUDless color, a buffer of rows without gaps. centre.side 0: there is none
		ComPtr<ID3D12Resource> centreBare;
		NetworkPort::Centre centre;
		xefgd_frame_t data{};
		bool valid = false;
		bool resized = false;   // depth and mvecs are ones CaptureInputs wrote
		bool padSplat = false;  // XeFG's motion vector splat is recorded as the dll's padded one
		bool quarters = false;  // depth says which quarters of a cell its pixels cover (shaders/HalfInputs.hlsl)
	};

	struct Context
	{
		xefgd_handle_t handle = nullptr;
		ComPtr<ID3D12Resource> outputs[MaxFrames];
		xefgd_2d_t outputBases[MaxFrames]{};
		ComPtr<ID3D12Resource> converted; // a 16-bit HDR output on its way to one of the game's no shader can write

		// The previous and the current real frame, in turns
		Frame frames[2];
		uint32_t current = 0;
		uint32_t previous = 1;

		// The previous and the current real frame can be interpolated
		bool pairValid = false;
		// Why they can't. failure: not for a cut or a first frame, which is nothing wrong
		const char* noPair = "";
		bool failure = false;

		~Context();
	};

	enum class InterpolateResult
	{
		Interpolated,
		Skipped, // no usable pair, the real frame is shown instead
		Failed,
	};

	// A compute pass of the dll's, created at its first use
	struct Pass
	{
		// Descriptor sets handed out in turn: command lists recorded a few frames back still use theirs
		uint32_t sets;

		ComPtr<ID3D12RootSignature> rootSignature;
		ComPtr<ID3D12PipelineState> pipeline;
		ComPtr<ID3D12DescriptorHeap> heap;
		uint32_t next = 0;
		bool failed = false;
	};

	// 16-bit HDR, which XeFG doesn't take: it gets and gives HDR10 colors, converted at both ends
	bool Hdr16() const { return settings.format == DXGI_FORMAT_R16G16B16A16_FLOAT; }
	DXGI_FORMAT XeFGFormat() const { return Hdr16() ? DXGI_FORMAT_R10G10B10A2_UNORM : settings.format; }

	bool CreateContext();
	void CaptureRealFrame(ID3D12GraphicsCommandList* cmdList, const NGXParameter& params);
	HRESULT CreatePass(Pass& pass, D3D12_SHADER_BYTECODE shader, uint32_t views);
	void ConvertHdr(ID3D12GraphicsCommandList* cmdList, ID3D12Resource* target, D3D12_RESOURCE_STATES targetState,
		ID3D12Resource* source, D3D12_RESOURCE_STATES sourceState, xefgd_2d_t base, bool toPq);
	bool CaptureColor(ID3D12GraphicsCommandList* cmdList, ID3D12Resource* source, D3D12_RESOURCE_STATES sourceState,
		xefgd_2d_t base, ComPtr<ID3D12Resource>& copy, ComPtr<ID3D12Resource>& exact);
	bool WriteOutput(ID3D12GraphicsCommandList* cmdList, ID3D12Resource* output, ID3D12Resource* generated,
		ID3D12Resource* real, D3D12_RESOURCE_STATES realState);
	Pass& InputsPass(ID3D12Resource* depth);
	bool HalfUsable(ID3D12Resource* depth, ID3D12Resource* mvecs, const xefgd_frame_t& data);
	bool CaptureInputs(ID3D12GraphicsCommandList* cmdList, ID3D12Resource* depth, ID3D12Resource* mvecs, bool depthInverted,
		xefgd_2d_t size, Frame& frame);
	bool DistortInputs(ID3D12GraphicsCommandList* cmdList, ID3D12Resource* field, const NGXParameter& params,
		ID3D12Resource* depth, ID3D12Resource* mvecs, Frame& frame);
	void Repeats(std::string why, bool failure);
	void Report(uint32_t frameCount, const std::string& why) const;
	InterpolateResult Interpolate(ID3D12GraphicsCommandList* cmdList, D3D12_RESOURCE_DESC outputDesc,
		uint32_t frameIndex, uint32_t frameCount, float time);

	ComPtr<ID3D12Device> device;
	Settings settings;
	std::shared_ptr<Context> context;
	// Depth and motion vectors to half the output's size (shaders/HalfInputs.hlsl), once per real frame
	// The shader's variants: 1 GROUPED, 2 UINT, for a depth of integers that are the floats' bits
	Pass halfPasses[4]{ { 16 }, { 16 }, { 16 }, { 16 } };
	// Depth and motion vectors distorted like the image (shaders/Distort.hlsl), once per real frame. 1: UINT
	Pass distortPasses[2]{ { 16 }, { 16 } };
	// 16-bit HDR to HDR10 and back (shaders/HdrConvert.hlsl), up to 7 times per real frame
	Pass hdrPass{ 128 };
	GpuTimer timer;
	// Of the current set: what it runs with, fixed at its first evaluation, and what of the dll's ran in it (NetworkPort::Ran)
	SpeedTest::Tweaks tweaks;
	uint32_t ran = 0;
	uint32_t generated = 0; // frames
	std::string repeated;   // why some of its frames are the real one again, the first reason, empty where they aren't
	bool failure = false;   // and that isn't for a cut or a first frame
	uint32_t timed = 0; // command lists
	std::shared_ptr<GpuProgress> progress = std::make_shared<GpuProgress>();
	bool createFailed = false; // retried when the settings change
	std::string createError;   // the last one's
	bool shown = false; // see Generated
};
