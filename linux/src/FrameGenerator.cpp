#include "FrameGenerator.h"
#include "WaveMatrix.h"
#include "D3D12OnVk.h"
#include "Log.h"
#include "NetworkPort.h"
#include "NvCuda.h"
#include "Plugin.h"
#include "Util.h"
#include "shaders/Distort.h"
#include "shaders/HalfInputs.h"
#include "shaders/HdrConvert.h"

#include <cmath>
#include <mutex>
#include <string>
#include <utility>

// States of the DLSSG resources when EvaluateFeature is called (same as dlssg-to-fsr3 assumes)
constexpr auto BackbufferState = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
static D3D12_RESOURCE_STATES InputState = D3D12_RESOURCE_STATE_COPY_DEST; // depth, mvecs, hudless: by InputLayout in every evaluation
constexpr auto OutputState = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;

// What XeFG wants for its inputs, our copies always rest in this state
constexpr auto XeFGInputState = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;

VkImageLayout FrameGenerator::InputLayout(const NGXParameter& params)
{
	return VkImageLayout(params.GetOr<uint32_t>("OptiScaler.DLSSG.InputLayout", VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL));
}

// The state D3D12OnVk has for a layout
static D3D12_RESOURCE_STATES StateOf(VkImageLayout layout)
{
	switch (layout)
	{
	case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL: return D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
	case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL: return D3D12_RESOURCE_STATE_COPY_SOURCE;
	case VK_IMAGE_LAYOUT_GENERAL: return D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
	default: return D3D12_RESOURCE_STATE_COPY_DEST;
	}
}

FrameGenerator::Context::~Context()
{
	if (handle)
		XeFG::Destroy(handle);
}

static ComPtr<ID3D12Resource> CreateTexture(ID3D12Device* device, D3D12_RESOURCE_DESC desc,
	D3D12_RESOURCE_STATES state, const wchar_t* name)
{
	ComPtr<ID3D12Resource> texture;
	D3D12_HEAP_PROPERTIES heap{ D3D12_HEAP_TYPE_DEFAULT };

	// desc tends to come from a texture of the game's, whose alignment and layout describe how that one was placed:
	// a committed texture can be refused them
	desc.Alignment = 0;
	desc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;

	if (HRESULT hr = device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, nullptr,
		IID_PPV_ARGS(&texture));
		FAILED(hr))
	{
		Log::ErrorCounted("CreateCommittedResource error: {:X} ({}x{}, format: {}, flags: {:X}, mips: {}, array: {}, samples: {})",
			(uint32_t)hr, desc.Width, desc.Height, (uint32_t)desc.Format, (uint32_t)desc.Flags, desc.MipLevels,
			desc.DepthOrArraySize, desc.SampleDesc.Count);
		return nullptr;
	}

	texture->SetName(name);
	return texture;
}

// Depth copies become plain color textures where the format allows, anything can read those through SRVs
static void MakeReadableDepth(D3D12_RESOURCE_DESC& desc)
{
	switch (desc.Format)
	{
	case DXGI_FORMAT_R32_TYPELESS:
	case DXGI_FORMAT_D32_FLOAT:
	case DXGI_FORMAT_R16_TYPELESS:
	case DXGI_FORMAT_D16_UNORM:
		desc.Format = TypedFormat(desc.Format);
		desc.Flags &= ~D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
		break;
	// Streamline's copy of the game's depth (kBufferTypeDepth, as in Cyberpunk 2077): the floats' bits. XeFG would read them
	// through a view of integers
	case DXGI_FORMAT_R32_UINT:
		desc.Format = DXGI_FORMAT_R32_FLOAT;
		break;
	default:
		break;
	}
}

// The flags a copy keeps from its source. The rest say how the game made and shares its texture (tight alignment,
// cross adapter, video...), and can make a committed texture invalid
constexpr D3D12_RESOURCE_FLAGS CopyFlags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET |
	D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;

// A texture of desc in XeFGInputState: texture when it is one, else a fresh one
static bool Ensure(ID3D12Device* device, ComPtr<ID3D12Resource>& texture, const D3D12_RESOURCE_DESC& desc)
{
	if (texture)
	{
		auto current = texture->GetDesc();

		// The old one can still be in use by the GPU
		if (current.Width != desc.Width || current.Height != desc.Height || current.Format != desc.Format ||
			(current.Flags & CopyFlags) != desc.Flags)
		{
			DeferredDestroy::Add(std::make_shared<ComPtr<ID3D12Resource>>(std::move(texture)));
		}
	}

	if (!texture)
		texture = CreateTexture(device, desc, XeFGInputState, L"XeMFG input copy");

	return texture != nullptr;
}

// The format of a color's or motion vectors' copy. XeFG and Cleaner UI read the copies through views of their own format:
// - an sRGB one would give XeFG linear values, which it writes to its UNORM outputs as they are, darkening the generated
//   frames;
// - a view of a typeless one is invalid, for which Windows removes the device (887A0001).
static DXGI_FORMAT StoredFormat(DXGI_FORMAT format)
{
	switch (format)
	{
	case DXGI_FORMAT_B8G8R8X8_TYPELESS:
	case DXGI_FORMAT_B8G8R8X8_UNORM_SRGB:
		return DXGI_FORMAT_B8G8R8X8_UNORM;
	default:
		return TypedFormat(format);
	}
}

// Copies source into copy, (re)created when the source changes, the copy is left in XeFGInputState
static bool Capture(ID3D12Device* device, ID3D12GraphicsCommandList* cmdList, ID3D12Resource* source,
	D3D12_RESOURCE_STATES sourceState, ComPtr<ID3D12Resource>& copy, bool isDepth = false)
{
	if (!source)
	{
		copy.Reset();
		return false;
	}

	auto desc = source->GetDesc();
	desc.Flags &= CopyFlags;

	if (isDepth)
		MakeReadableDepth(desc);
	else
		desc.Format = StoredFormat(desc.Format);

	if (!Ensure(device, copy, desc))
		return false;

	Copy(cmdList, copy.Get(), XeFGInputState, source, sourceState);
	return true;
}

// The format a shader reads a depth buffer's depth through, UNKNOWN for what isn't one
static DXGI_FORMAT DepthViewFormat(DXGI_FORMAT format)
{
	switch (format)
	{
	case DXGI_FORMAT_R32_TYPELESS:
	case DXGI_FORMAT_D32_FLOAT:
	case DXGI_FORMAT_R32_FLOAT:
		return DXGI_FORMAT_R32_FLOAT;
	case DXGI_FORMAT_R32_UINT: // the floats' bits, see MakeReadableDepth
		return DXGI_FORMAT_R32_UINT;
	case DXGI_FORMAT_R16_TYPELESS:
	case DXGI_FORMAT_D16_UNORM:
	case DXGI_FORMAT_R16_UNORM:
		return DXGI_FORMAT_R16_UNORM;
	case DXGI_FORMAT_R24G8_TYPELESS:
	case DXGI_FORMAT_D24_UNORM_S8_UINT:
		return DXGI_FORMAT_R24_UNORM_X8_TYPELESS;
	case DXGI_FORMAT_R32G8X24_TYPELESS:
	case DXGI_FORMAT_D32_FLOAT_S8X24_UINT:
		return DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS;
	default:
		return DXGI_FORMAT_UNKNOWN;
	}
}

// The same for motion vectors: float formats with x and y in the first two channels
static DXGI_FORMAT VectorViewFormat(DXGI_FORMAT format)
{
	switch (TypedFormat(format))
	{
	case DXGI_FORMAT_R16G16_FLOAT:
	case DXGI_FORMAT_R32G32_FLOAT:
	case DXGI_FORMAT_R16G16B16A16_FLOAT:
	case DXGI_FORMAT_R32G32B32A32_FLOAT:
		return TypedFormat(format);
	default:
		return DXGI_FORMAT_UNKNOWN;
	}
}

// The same for distortion fields, which come in low precision formats too
static DXGI_FORMAT FieldViewFormat(DXGI_FORMAT format)
{
	switch (TypedFormat(format))
	{
	case DXGI_FORMAT_R16G16B16A16_UNORM:
	case DXGI_FORMAT_R16G16B16A16_SNORM:
	case DXGI_FORMAT_R16G16_UNORM:
	case DXGI_FORMAT_R16G16_SNORM:
	case DXGI_FORMAT_R10G10B10A2_UNORM:
	case DXGI_FORMAT_R8G8B8A8_UNORM:
	case DXGI_FORMAT_R8G8B8A8_SNORM:
	case DXGI_FORMAT_R8G8_UNORM:
	case DXGI_FORMAT_R8G8_SNORM:
		return TypedFormat(format);
	default:
		return VectorViewFormat(format);
	}
}

// Whether a shader can read a texture of the game's, in a format with a view: a plain 2D one
// ponytail: on Vulkan the game's images are taken to allow sampling, a Vulkan image can't be asked for its usage
static bool Readable(const D3D12_RESOURCE_DESC& desc)
{
	return desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && desc.SampleDesc.Count == 1 &&
		!(desc.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE);
}

// Whether CaptureInputs' and DistortInputs' passes can read this depth and these motion vectors
static bool InputsReadable(ID3D12Resource* depth, ID3D12Resource* mvecs)
{
	const auto depthDesc = depth->GetDesc(), vectorDesc = mvecs->GetDesc();

	return Readable(depthDesc) && Readable(vectorDesc) && DepthViewFormat(depthDesc.Format) != DXGI_FORMAT_UNKNOWN &&
		VectorViewFormat(vectorDesc.Format) != DXGI_FORMAT_UNKNOWN;
}

// Whether CaptureInputs can lower this depth and these motion vectors, their regions in data, to half the back buffer's
// size: ones it can read, each between the back buffer's size and 1.9 times smaller per axis. At 2 there is nothing left to
// lower, and just below it too little to pay for the pass.
bool FrameGenerator::HalfUsable(ID3D12Resource* depth, ID3D12Resource* mvecs, const xefgd_frame_t& data)
{
	const auto size = data.backBuffer.size;
	// Output / input is between 1.0 and 1.9
	const auto inRange = [](uint32_t input, uint32_t output)
		{
			return input <= output && uint64_t(output) * 10 <= uint64_t(input) * 19;
		};
	const auto lowerable = [&](xefgd_2d_t input) { return inRange(input.x, size.x) && inRange(input.y, size.y); };

	if (InputsPass(depth).failed || !lowerable(data.depth.size) || !lowerable(data.motionVectors.size) || size.x < 2 || size.y < 2)
		return false;

	const bool usable = InputsReadable(depth, mvecs);
	static bool logged = false;
	if (!usable && !std::exchange(logged, true))
	{
		const auto d = depth->GetDesc(), v = mvecs->GetDesc();
		Log::Info("Lower res MVs and depth: not here, a shader can't read depth {} (flags {:X}) or motion vectors {} (flags {:X})",
			(uint32_t)d.Format, (uint32_t)d.Flags, (uint32_t)v.Format, (uint32_t)v.Flags);
	}
	return usable;
}

// A view can't make floats of a texture of integers, the shader does then
FrameGenerator::Pass& FrameGenerator::InputsPass(ID3D12Resource* depth)
{
	const auto passes = halfPasses + (depth->GetDesc().Format == DXGI_FORMAT_R32_UINT ? 2 : 0);
	return passes[tweaks.choice.newPasses && !passes[1].failed];
}

// Creates pass from a shader with its root signature in it, for sets of so many views
HRESULT FrameGenerator::CreatePass(Pass& pass, D3D12_SHADER_BYTECODE shader, uint32_t views)
{
	D3D12_COMPUTE_PIPELINE_STATE_DESC pipelineDesc{};
	pipelineDesc.CS = shader;
	const D3D12_DESCRIPTOR_HEAP_DESC heapDesc{ D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, pass.sets * views,
		D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE };

	HRESULT hr = device->CreateRootSignature(0, shader.pShaderBytecode, shader.BytecodeLength,
		IID_PPV_ARGS(&pass.rootSignature));
	pipelineDesc.pRootSignature = pass.rootSignature.Get();

	if (SUCCEEDED(hr))
		hr = device->CreateDescriptorHeap(&heapDesc, IID_PPV_ARGS(&pass.heap));

	if (SUCCEEDED(hr))
		hr = device->CreateComputePipelineState(&pipelineDesc, IID_PPV_ARGS(&pass.pipeline));

	pass.failed = FAILED(hr);
	return hr;
}

// Writes source's colors into target, 16-bit HDR ones as HDR10 (toPq) or the other way around, for a target a shader can
// write and textures of the same size (shaders/HdrConvert.hlsl). base: the frame's top left in both. Both are back in their
// states afterwards
void FrameGenerator::ConvertHdr(ID3D12GraphicsCommandList* cmdList, ID3D12Resource* target,
	D3D12_RESOURCE_STATES targetState, ID3D12Resource* source, D3D12_RESOURCE_STATES sourceState, xefgd_2d_t base, bool toPq)
{
	// Not a shader's state alone: the game's back buffer is in that one already, and D3D12OnVk only learns from a
	// transition which layout an image of the game's is in
	constexpr auto ReadState = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_COPY_SOURCE;

	const auto targetDesc = target->GetDesc();
	const uint32_t increment = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
	const uint32_t first = (hdrPass.next++ % hdrPass.sets) * 2;
	auto cpu = hdrPass.heap->GetCPUDescriptorHandleForHeapStart();
	auto gpu = hdrPass.heap->GetGPUDescriptorHandleForHeapStart();
	cpu.ptr += size_t(first) * increment;
	gpu.ptr += uint64_t(first) * increment;

	D3D12_SHADER_RESOURCE_VIEW_DESC read{ TypedFormat(source->GetDesc().Format), D3D12_SRV_DIMENSION_TEXTURE2D,
		D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING };
	read.Texture2D.MipLevels = 1;
	device->CreateShaderResourceView(source, &read, cpu);
	cpu.ptr += increment;
	const D3D12_UNORDERED_ACCESS_VIEW_DESC written{ TypedFormat(targetDesc.Format), D3D12_UAV_DIMENSION_TEXTURE2D };
	device->CreateUnorderedAccessView(target, nullptr, &written, cpu);

	const uint32_t constants[5] = { (uint32_t)targetDesc.Width, targetDesc.Height, base.x, base.y, toPq };
	ID3D12DescriptorHeap* heaps[] = { hdrPass.heap.Get() };

	Barrier(cmdList, source, sourceState, ReadState);
	Barrier(cmdList, target, targetState, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	cmdList->SetDescriptorHeaps(1, heaps);
	cmdList->SetComputeRootSignature(hdrPass.rootSignature.Get());
	cmdList->SetPipelineState(hdrPass.pipeline.Get());
	cmdList->SetComputeRoot32BitConstants(0, (UINT)std::size(constants), constants, 0);
	cmdList->SetComputeRootDescriptorTable(1, gpu);
	cmdList->Dispatch((constants[0] + 7) / 8, (constants[1] + 7) / 8, 1);
	Barrier(cmdList, source, ReadState, sourceState);

	if (targetState != D3D12_RESOURCE_STATE_UNORDERED_ACCESS)
		Barrier(cmdList, target, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, targetState);
	else
	{
		D3D12_RESOURCE_BARRIER uav{ D3D12_RESOURCE_BARRIER_TYPE_UAV };
		uav.UAV.pResource = target;
		cmdList->ResourceBarrier(1, &uav);
	}
}

// Whether ConvertHdr can read a texture's colors as 16-bit HDR ones. What else a game with such a back buffer hands over
// isn't scRGB
static bool IsHdr16Color(const D3D12_RESOURCE_DESC& desc)
{
	switch (TypedFormat(desc.Format))
	{
	case DXGI_FORMAT_R16G16B16A16_FLOAT:
	case DXGI_FORMAT_R32G32B32A32_FLOAT:
	case DXGI_FORMAT_R11G11B10_FLOAT:
		return desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && desc.SampleDesc.Count == 1;
	default:
		return false;
	}
}

// Capture for the back buffer and the HUDless color: copy is what XeFG reads, 16-bit HDR colors become HDR10 ones in it.
// Those are read straight from the game's texture, or from exact, a copy of it as it is, where a shader can't read the game's.
// On Vulkan the HUDless image is taken to allow sampling, like depth and motion vectors (HalfUsable)
bool FrameGenerator::CaptureColor(ID3D12GraphicsCommandList* cmdList, ID3D12Resource* source,
	D3D12_RESOURCE_STATES sourceState, xefgd_2d_t base, ComPtr<ID3D12Resource>& copy, ComPtr<ID3D12Resource>& exact)
{
	if (!source || !Hdr16())
		return Capture(device.Get(), cmdList, source, sourceState, copy);

	const auto sourceDesc = source->GetDesc();
	if (!IsHdr16Color(sourceDesc))
		return false;

	if (sourceDesc.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE)
	{
		if (!Capture(device.Get(), cmdList, source, sourceState, exact))
			return false;

		source = exact.Get();
		sourceState = XeFGInputState;
	}

	const D3D12_RESOURCE_DESC desc{ D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, sourceDesc.Width, sourceDesc.Height, 1, 1,
		XeFGFormat(), { 1, 0 }, D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS };

	if (!Ensure(device.Get(), copy, desc))
		return false;

	ConvertHdr(cmdList, copy.Get(), XeFGInputState, source, sourceState, base, true);
	return true;
}

// The middle of the game's HUDless color for Cleaner UI, which XeFG doesn't get while it interpolates the UI. In a buffer: the port
// has no descriptors of its own. Only of whole frames in formats that have the back buffer's values
static void CaptureCentre(ID3D12Device* device, ID3D12GraphicsCommandList* cmdList, ID3D12Resource* hudless,
	const xefgd_resource_t& region, ID3D12Resource* backbuffer, const xefgd_resource_t& shown, ComPtr<ID3D12Resource>& copy, NetworkPort::Centre& centre)
{
	centre = {};
	const auto desc = hudless->GetDesc(), shownDesc = backbuffer->GetDesc();
	const DXGI_FORMAT format = TypedFormat(StoredFormat(desc.Format));
	const bool ten = format == DXGI_FORMAT_R10G10B10A2_UNORM, blue = format == DXGI_FORMAT_B8G8R8A8_UNORM || format == DXGI_FORMAT_B8G8R8X8_UNORM;

	if ((!ten && !blue && format != DXGI_FORMAT_R8G8B8A8_UNORM) || desc.SampleDesc.Count != 1 ||
		ten != (TypedFormat(StoredFormat(shownDesc.Format)) == DXGI_FORMAT_R10G10B10A2_UNORM) || shown.base.x || shown.base.y ||
		region.size.x != shown.size.x || region.size.y != shown.size.y || region.base.x + region.size.x > desc.Width ||
		region.base.y + region.size.y > desc.Height)
		return;

	const uint32_t side = NetworkPort::CentreSide(shown.size.x, shown.size.y);
	const D3D12_RESOURCE_DESC bufferDesc{ D3D12_RESOURCE_DIMENSION_BUFFER, 0, uint64_t(side) * side * 4, 1, 1, 1, DXGI_FORMAT_UNKNOWN,
		{ 1, 0 }, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_RESOURCE_FLAG_NONE };
	if (copy && copy->GetDesc().Width != bufferDesc.Width)
		DeferredDestroy::Add(std::make_shared<ComPtr<ID3D12Resource>>(std::move(copy)));

	const D3D12_HEAP_PROPERTIES heap{ D3D12_HEAP_TYPE_DEFAULT };
	if (!side || (!copy && FAILED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &bufferDesc, D3D12_RESOURCE_STATE_COMMON,
		nullptr, IID_PPV_ARGS(&copy)))))
		return;

	// On whole quads, and in the middle: XeFGCentre.hlsl looks for what is on both sides of it
	centre = { nullptr, nullptr, { (shown.size.x - side) / 2 & ~1u, (shown.size.y - side) / 2 & ~1u }, side, ten ? 2u : blue ? 1u : 0u };
	const uint32_t left = region.base.x + centre.from[0], top = region.base.y + centre.from[1];
	const D3D12_BOX box{ left, top, 0, left + side, top + side, 1 };
	D3D12_TEXTURE_COPY_LOCATION to{ copy.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT };
	to.PlacedFootprint = { 0, { format, side, side, 1, side * 4 } };
	const D3D12_TEXTURE_COPY_LOCATION from{ hudless, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX };

	// A buffer is in no state at the start of a command list, and becomes a copy's destination by being one
	Barrier(cmdList, hudless, InputState, D3D12_RESOURCE_STATE_COPY_SOURCE);
	cmdList->CopyTextureRegion(&to, 0, 0, 0, &from, &box);
	Barrier(cmdList, hudless, D3D12_RESOURCE_STATE_COPY_SOURCE, InputState);
	Barrier(cmdList, copy.Get(), D3D12_RESOURCE_STATE_COPY_DEST, XeFGInputState);
}

// A generated frame of XeFG's into the game's output, false when a texture it takes can't be created. real: the real frame,
// for a letterboxed game: XeFG writes nothing outside of the back buffer's region, there its texture has whatever it had
bool FrameGenerator::WriteOutput(ID3D12GraphicsCommandList* cmdList, ID3D12Resource* output, ID3D12Resource* generated,
	ID3D12Resource* real, D3D12_RESOURCE_STATES realState)
{
	auto desc = output->GetDesc();
	const auto realDesc = real->GetDesc();
	const auto& region = context->frames[context->current].data.backBuffer;
	// A real frame of another size can't be copied over, a game that has one gets the whole texture as ever
	const bool whole = (!region.base.x && !region.base.y && region.size.x >= desc.Width && region.size.y >= desc.Height) ||
		realDesc.Width != desc.Width || realDesc.Height != desc.Height;

	// XeFG's region, or all of it
	const auto write = [&](ID3D12Resource* source)
		{
			if (whole)
				return Copy(cmdList, output, OutputState, source, OutputState);

			Copy(cmdList, output, OutputState, real, realState);
			CopyRegion(cmdList, output, OutputState, source, OutputState, { region.base.x, region.base.y, 0,
				(std::min)(region.base.x + region.size.x, (uint32_t)desc.Width), (std::min)(region.base.y + region.size.y, desc.Height), 1 });
		};

	if (!Hdr16())
	{
		write(generated);
		return true;
	}

	if (whole && (desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS))
	{
		ConvertHdr(cmdList, output, OutputState, generated, OutputState, {}, false);
		return true;
	}

	desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
	if (!context->converted)
		context->converted = CreateTexture(device.Get(), desc, OutputState, L"XeMFG 16-bit output");

	if (!context->converted)
		return false;

	ConvertHdr(cmdList, context->converted.Get(), OutputState, generated, OutputState, {}, false);
	write(context->converted.Get());
	return true;
}

// Gives frame depth and motion vectors of a size, from half the depth's per axis to all of it, written by a pass that reads
// the game's own (shaders/HalfInputs.hlsl), and their regions in frame.data. For two reasons:
// - XeFG's motion vector splat is the costliest of its passes at the output's size, and it runs over the motion vectors'
//   pixels: half the back buffer's size, for inputs HalfUsable accepts;
// - XeFG turns down depth and motion vectors of different sizes.
//
// False when the pass or its textures can't be created: the caller copies them
bool FrameGenerator::CaptureInputs(ID3D12GraphicsCommandList* cmdList, ID3D12Resource* depth, ID3D12Resource* mvecs,
	bool depthInverted, xefgd_2d_t size, Frame& frame)
{
	auto& data = frame.data;
	auto& pass = InputsPass(depth);
	static constexpr D3D12_SHADER_BYTECODE Shaders[] = { { HalfInputs, sizeof(HalfInputs) },
		{ HalfInputsGrouped, sizeof(HalfInputsGrouped) }, { HalfInputsUint, sizeof(HalfInputsUint) },
		{ HalfInputsUintGrouped, sizeof(HalfInputsUintGrouped) } };
	const auto depthSize = data.depth.size, vectorSize = data.motionVectors.size;
	const DXGI_FORMAT depthFormat = DepthViewFormat(depth->GetDesc().Format);
	const DXGI_FORMAT vectorFormat = VectorViewFormat(mvecs->GetDesc().Format);

	if (!pass.pipeline)
	{
		if (HRESULT hr = CreatePass(pass, Shaders[&pass - halfPasses], 4); FAILED(hr))
		{
			// The other variant, if that was the grouped one
			if (&InputsPass(depth) != &pass)
			{
				NetworkPort::Lost(device.Get(), "new inputs pass");
				return CaptureInputs(cmdList, depth, mvecs, depthInverted, size, frame);
			}
			NetworkPort::Lost(device.Get(), "inputs pass");
			Log::Warn("Resized depth and motion vectors: the pass couldn't be created ({:X}), copying them", (uint32_t)hr);
			return false;
		}
	}

	D3D12_RESOURCE_DESC halfDesc{ D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, size.x, size.y, 1, 1, DXGI_FORMAT_R32_FLOAT, { 1, 0 },
		D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS };

	if (!Ensure(device.Get(), frame.depth, halfDesc))
		return false;

	// XeFG stores the vectors it splats as halves itself
	halfDesc.Format = DXGI_FORMAT_R16G16_FLOAT;

	if (!Ensure(device.Get(), frame.mvecs, halfDesc))
		return false;

	const uint32_t increment = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
	const uint32_t first = (pass.next++ % pass.sets) * 4;
	auto cpu = pass.heap->GetCPUDescriptorHandleForHeapStart();
	auto gpu = pass.heap->GetGPUDescriptorHandleForHeapStart();
	cpu.ptr += size_t(first) * increment;
	gpu.ptr += uint64_t(first) * increment;

	const auto view = [&](ID3D12Resource* resource, DXGI_FORMAT format, bool write)
		{
			if (write)
			{
				D3D12_UNORDERED_ACCESS_VIEW_DESC desc{ format, D3D12_UAV_DIMENSION_TEXTURE2D };
				device->CreateUnorderedAccessView(resource, nullptr, &desc, cpu);
			}
			else
			{
				D3D12_SHADER_RESOURCE_VIEW_DESC desc{ format, D3D12_SRV_DIMENSION_TEXTURE2D,
					D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING };
				desc.Texture2D.MipLevels = 1;
				device->CreateShaderResourceView(resource, &desc, cpu);
			}

			cpu.ptr += increment;
		};

	if ((&pass - halfPasses) & 1)
		ran |= NetworkPort::RanGroupedInputs;

	view(depth, depthFormat, false);
	view(mvecs, vectorFormat, false);
	view(frame.depth.Get(), DXGI_FORMAT_R32_FLOAT, true);
	view(frame.mvecs.Get(), DXGI_FORMAT_R16G16_FLOAT, true);

	const uint32_t constants[12] = { data.depth.base.x, data.depth.base.y, data.motionVectors.base.x,
		data.motionVectors.base.y, depthSize.x, depthSize.y, vectorSize.x, vectorSize.y, size.x, size.y, depthInverted,
		frame.quarters };
	ID3D12DescriptorHeap* heaps[] = { pass.heap.Get() };

	Barrier(cmdList, depth, InputState, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
	Barrier(cmdList, mvecs, InputState, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
	Barrier(cmdList, frame.depth.Get(), XeFGInputState, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	Barrier(cmdList, frame.mvecs.Get(), XeFGInputState, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	cmdList->SetDescriptorHeaps(1, heaps);
	cmdList->SetComputeRootSignature(pass.rootSignature.Get());
	cmdList->SetPipelineState(pass.pipeline.Get());
	cmdList->SetComputeRoot32BitConstants(0, (UINT)std::size(constants), constants, 0);
	cmdList->SetComputeRootDescriptorTable(1, gpu);
	cmdList->Dispatch((size.x + 7) / 8, (size.y + 7) / 8, 1);
	Barrier(cmdList, depth, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, InputState);
	Barrier(cmdList, mvecs, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, InputState);
	Barrier(cmdList, frame.depth.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, XeFGInputState);
	Barrier(cmdList, frame.mvecs.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, XeFGInputState);

	// The vectors are still in pixels of their source
	data.motionVectorScale[0] *= (float)size.x / (float)vectorSize.x;
	data.motionVectorScale[1] *= (float)size.y / (float)vectorSize.y;
	data.depth = { nullptr, {}, size };
	data.motionVectors = { nullptr, {}, size };
	return true;
}

static xefgd_resource_t Subrect(const NGXParameter& params, const char* name, ID3D12Resource* resource)
{
	auto key = [name](const char* field) { return std::format("DLSSG.{}Subrect{}", name, field); };

	xefgd_resource_t subrect{};
	subrect.base = { params.GetOr<uint32_t>(key("BaseX").c_str(), 0), params.GetOr<uint32_t>(key("BaseY").c_str(), 0) };
	subrect.size = { params.GetOr<uint32_t>(key("Width").c_str(), 0), params.GetOr<uint32_t>(key("Height").c_str(), 0) };

	if (subrect.size.x == 0 || subrect.size.y == 0)
	{
		auto desc = resource->GetDesc();
		subrect.base = {};
		subrect.size = { (uint32_t)desc.Width, desc.Height };
	}

	return subrect;
}

// Distorts depth and motion vectors like the game's image, by the field it gives (shaders/Distort.hlsl): into
// frame.distortedDepth and distortedMvecs, both of the depth's size and left in InputState like the game's own, and their
// regions in frame.data. XeFG has no input for such a field, the two don't fit the image otherwise.
//
// False when that can't be done: they are used undistorted
bool FrameGenerator::DistortInputs(ID3D12GraphicsCommandList* cmdList, ID3D12Resource* field, const NGXParameter& params,
	ID3D12Resource* depth, ID3D12Resource* mvecs, Frame& frame)
{
	auto& data = frame.data;
	const auto depthDesc = depth->GetDesc(), vectorDesc = mvecs->GetDesc(), fieldDesc = field->GetDesc();
	const DXGI_FORMAT fieldFormat = FieldViewFormat(fieldDesc.Format);
	const bool integers = depthDesc.Format == DXGI_FORMAT_R32_UINT;
	auto& pass = distortPasses[integers];

	static bool logged = false;
	if (!std::exchange(logged, true))
		Log::Info("The game gives a distortion field: {}x{}, format {}, for depth {}x{} and motion vectors {}x{}", fieldDesc.Width,
			fieldDesc.Height, (uint32_t)fieldDesc.Format, data.depth.size.x, data.depth.size.y, data.motionVectors.size.x,
			data.motionVectors.size.y);

	if (pass.failed)
		return false;

	if (!InputsReadable(depth, mvecs) || !Readable(fieldDesc) || fieldFormat == DXGI_FORMAT_UNKNOWN)
	{
		static bool warned = false;
		if (!std::exchange(warned, true))
			Log::Warn("Distortion field: a shader can't read it (format {}, flags {:X}), depth {} ({:X}) or motion vectors {} ({:X}), "
				"going without it", (uint32_t)fieldDesc.Format, (uint32_t)fieldDesc.Flags, (uint32_t)depthDesc.Format,
				(uint32_t)depthDesc.Flags, (uint32_t)vectorDesc.Format, (uint32_t)vectorDesc.Flags);
		return false;
	}

	if (!pass.pipeline)
	{
		const auto shader = integers ? D3D12_SHADER_BYTECODE{ DistortUint, sizeof(DistortUint) }
			: D3D12_SHADER_BYTECODE{ Distort, sizeof(Distort) };
		if (HRESULT hr = CreatePass(pass, shader, 5); FAILED(hr))
		{
			Log::Warn("Distortion field: the pass couldn't be created ({:X}), going without it", (uint32_t)hr);
			return false;
		}
	}

	const auto size = data.depth.size, vectorSize = data.motionVectors.size;
	D3D12_RESOURCE_DESC desc{ D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, size.x, size.y, 1, 1, DXGI_FORMAT_R32_FLOAT, { 1, 0 },
		D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS };

	if (!Ensure(device.Get(), frame.distortedDepth, desc))
		return false;

	desc.Format = DXGI_FORMAT_R16G16_FLOAT;

	if (!Ensure(device.Get(), frame.distortedMvecs, desc))
		return false;

	auto region = Subrect(params, "BidirectionalDistortionField", field);
	if (uint64_t(region.base.x) + region.size.x > fieldDesc.Width || uint64_t(region.base.y) + region.size.y > fieldDesc.Height)
		region = { nullptr, {}, { (uint32_t)fieldDesc.Width, fieldDesc.Height } };

	// Low precision formats come with a formula to convert them
	float scale = 1.0f, bias = 0.0f;
	if (params.GetOr<uint32_t>("DLSSG.BidirectionalDistortionFieldLowPrecision.IsLowPrecision", 0))
	{
		scale = params.GetOr("DLSSG.BidirectionalDistortionFieldLowPrecision.Scale", 1.0f);
		bias = params.GetOr("DLSSG.BidirectionalDistortionFieldLowPrecision.Bias", 0.0f);
	}

	const uint32_t increment = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
	const uint32_t first = (pass.next++ % pass.sets) * 5;
	auto cpu = pass.heap->GetCPUDescriptorHandleForHeapStart();
	auto gpu = pass.heap->GetGPUDescriptorHandleForHeapStart();
	cpu.ptr += size_t(first) * increment;
	gpu.ptr += uint64_t(first) * increment;

	const auto read = [&](ID3D12Resource* resource, DXGI_FORMAT format)
		{
			D3D12_SHADER_RESOURCE_VIEW_DESC view{ format, D3D12_SRV_DIMENSION_TEXTURE2D, D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING };
			view.Texture2D.MipLevels = 1;
			device->CreateShaderResourceView(resource, &view, cpu);
			cpu.ptr += increment;
		};
	const auto write = [&](ID3D12Resource* resource, DXGI_FORMAT format)
		{
			const D3D12_UNORDERED_ACCESS_VIEW_DESC view{ format, D3D12_UAV_DIMENSION_TEXTURE2D };
			device->CreateUnorderedAccessView(resource, nullptr, &view, cpu);
			cpu.ptr += increment;
		};

	read(depth, DepthViewFormat(depthDesc.Format));
	read(mvecs, VectorViewFormat(vectorDesc.Format));
	read(field, fieldFormat);
	write(frame.distortedDepth.Get(), DXGI_FORMAT_R32_FLOAT);
	write(frame.distortedMvecs.Get(), DXGI_FORMAT_R16G16_FLOAT);

	// The field is in the units of the motion vectors, the shader wants both in UVs
	const float toUv[2] = { data.motionVectorScale[0] / vectorSize.x, data.motionVectorScale[1] / vectorSize.y };
	const struct
	{
		xefgd_2d_t depthBase, depthSize, vectorBase, vectorSize, fieldBase, fieldSize;
		float fieldScale[2], fieldBias[2], vectorScale[2];
	} constants{ data.depth.base, size, data.motionVectors.base, vectorSize, region.base, region.size,
		{ scale * toUv[0], scale * toUv[1] }, { bias * toUv[0], bias * toUv[1] }, { toUv[0], toUv[1] } };
	static_assert(sizeof(constants) == 18 * 4);

	ID3D12DescriptorHeap* heaps[] = { pass.heap.Get() };
	ID3D12Resource* const sources[] = { depth, mvecs, field };
	ID3D12Resource* const targets[] = { frame.distortedDepth.Get(), frame.distortedMvecs.Get() };

	for (auto source : sources)
		Barrier(cmdList, source, InputState, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
	for (auto target : targets)
		Barrier(cmdList, target, XeFGInputState, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	cmdList->SetDescriptorHeaps(1, heaps);
	cmdList->SetComputeRootSignature(pass.rootSignature.Get());
	cmdList->SetPipelineState(pass.pipeline.Get());
	cmdList->SetComputeRoot32BitConstants(0, sizeof(constants) / 4, &constants, 0);
	cmdList->SetComputeRootDescriptorTable(1, gpu);
	cmdList->Dispatch((size.x + 7) / 8, (size.y + 7) / 8, 1);
	for (auto source : sources)
		Barrier(cmdList, source, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, InputState);
	for (auto target : targets)
		Barrier(cmdList, target, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, InputState);

	// The vectors are in pixels of the depth's size now
	data.motionVectorScale[0] = data.motionVectorScale[1] = 1.0f;
	data.depth = { nullptr, {}, size };
	data.motionVectors = { nullptr, {}, size };
	return true;
}

// XeFG's scene change detection uses the forward axis alone. All zero disables it
static void GetViewMatrix(const NGXParameter& params, float (&view)[16])
{
	view[2] = params.GetOr("DLSSG.CameraFwdX", 0.0f);
	view[6] = params.GetOr("DLSSG.CameraFwdY", 0.0f);
	view[10] = params.GetOr("DLSSG.CameraFwdZ", 0.0f);
}

// What the network port's kernels run on. Auto: int8 dot products where the device prefers them, the CUDA kernels on an NVIDIA GPU
// where they run and haven't failed, then cooperative matrices, which an NVIDIA GPU only runs when they're picked, last the dot
// products where they're known to beat XeFG's shaders
static WaveMatrix::Path PickWaveMatrix(ID3D12Device* device)
{
	using enum WaveMatrix::Path;
	using D3D12OnVk::DotProducts;
	using Plugin::WaveMatrices;

	const bool cooperative = D3D12OnVk::CooperativeMatrices(device), cuda = NvCuda::Supported(device);
	const bool nvidia = D3D12OnVk::VendorId(device) == D3D12OnVk::Nvidia;
	const auto dot = D3D12OnVk::IntegerDotProducts(device);
	const auto known = [](bool supported) { return supported ? Plugin::Support::Yes : Plugin::Support::No; };
	Plugin::cooperativeMatrices = known(cooperative);
	Plugin::dotProducts = known(dot != DotProducts::None);
	Plugin::cuda = known(cuda);

	switch (Plugin::options.waveMatrices)
	{
	case WaveMatrices::Auto:
		return dot == DotProducts::Preferred ? DotProduct : cuda && !NetworkPort::CudaFailed(device) ? Cuda
			: cooperative && !nvidia && !NetworkPort::MatricesFailed(device) ? CooperativeMatrix
			: dot == DotProducts::Fallback ? DotProduct : None;
	case WaveMatrices::Cuda:
		return cuda ? Cuda : None;
	case WaveMatrices::CooperativeMatrix:
		return cooperative ? CooperativeMatrix : None;
	case WaveMatrices::DotProduct:
		return dot != DotProducts::None ? DotProduct : None;
	default:
		return None;
	}
}

bool FrameGenerator::CreateContext()
{
	auto newContext = std::make_shared<Context>();

	if (Hdr16() && !hdrPass.pipeline)
	{
		if (HRESULT hr = CreatePass(hdrPass, { HdrConvert, sizeof(HdrConvert) }, 2); FAILED(hr))
		{
			createError = std::format("16-bit HDR: the pass that converts it for XeFG couldn't be created ({:X})", (uint32_t)hr);
			Log::Error("{}", createError);
			return false;
		}
	}

	xefgd_init_params_t initParams{};
	initParams.outputResolution = { settings.width, settings.height };
	initParams.backBufferFormat = XeFGFormat();
	initParams.initFlags = settings.initFlags;
	initParams.maxInterpolatedFrames = MaxFrames;
	initParams.uiMode = settings.uiMode;
	initParams.multiFrame = settings.multiFrame;

	Log::Info("Creating XeFG context: {}x{}, format: {}{}, flags: {:X}, ui mode: {}, model {}", settings.width, settings.height,
		(uint32_t)XeFGFormat(), Hdr16() ? " (HDR10, converted from and to 16-bit HDR)" : "", settings.initFlags, settings.uiMode,
		settings.multiFrame ? 16 : 18);

	if (auto result = XeFG::CreateContext(device.Get(), initParams, &newContext->handle); result != XEFGD_RESULT_SUCCESS)
	{
		createError = std::format("XeFG CreateContext error: {}", result);
		Log::Error("{}", createError);
		return false;
	}

	context = std::move(newContext);
	return true;
}

void FrameGenerator::CaptureRealFrame(ID3D12GraphicsCommandList* cmdList, const NGXParameter& params)
{
	static bool warnedCameraMotion = false;
	if (params.GetOr<uint32_t>("DLSSG.CameraMotionIncluded", 1) == 0 && !std::exchange(warnedCameraMotion, true))
		Log::Warn("DLSSG.CameraMotionIncluded is 0, the camera's motion is missing from the motion vectors");

	auto backbuffer = params.GetOr<ID3D12Resource*>("DLSSG.Backbuffer", nullptr);
	auto hudless = params.GetOr<ID3D12Resource*>("DLSSG.HUDLess", nullptr);
	Plugin::hudlessProvided = hudless != nullptr;

	// Model 16's shaders for other GPUs have no way to take the jitter out of motion vectors
	const bool jittered = params.GetOr<uint32_t>("DLSSG.MvecJittered", 0) != 0;
	const bool multiFrame = Plugin::options.multiFrame && XeFG::WithoutMultiFrame().empty() && !jittered;
	static bool warnedJittered = false;
	if (Plugin::options.multiFrame && jittered && !std::exchange(warnedJittered, true))
		Log::Warn("The game's motion vectors have the jitter in them, which model 16 can't take out: model 18 runs");
	// The motion map, the blend and the scaled flows of the port are made for model 18's stem and flow nets
	if (multiFrame)
	{
		tweaks.sharpBlend = tweaks.cleanUi = tweaks.motionMap = tweaks.shareFlows = tweaks.share = false;
		tweaks.ownFlows = true;
	}

	const bool cleanUi = Plugin::options.uiInterpolation && tweaks.cleanUi && tweaks.sharpBlend && Plugin::options.cleanUiStrength > 0;

	// XeFG doesn't get it while it interpolates the UI, only Cleaner UI some of it
	const auto bare = cleanUi ? hudless : nullptr;
	if (Plugin::options.uiInterpolation)
		hudless = nullptr;

	auto depth = params.GetOr<ID3D12Resource*>("DLSSG.Depth", nullptr);
	auto mvecs = params.GetOr<ID3D12Resource*>("DLSSG.MVecs", nullptr);
	auto output = params.GetOr<ID3D12Resource*>("DLSSG.OutputInterpolated", nullptr);

	const bool depthInverted = params.GetOr<uint32_t>("DLSSG.DepthInverted", 0) != 0;

	Settings wanted;
	auto outputDesc = output->GetDesc();
	wanted.width = (uint32_t)outputDesc.Width;
	wanted.height = outputDesc.Height;
	wanted.format = TypedFormat(outputDesc.Format);

	// XeFG tells the UI by comparing the two colors, in the same encoding
	if (hudless && wanted.format == DXGI_FORMAT_R16G16B16A16_FLOAT && !IsHdr16Color(hudless->GetDesc()))
	{
		static const bool logged = (Log::Warn("The HUDless color's format {} isn't 16-bit HDR like the back buffer's, it's "
			"left out", (uint32_t)hudless->GetDesc().Format), true);
		(void)logged;
		hudless = nullptr;
	}

	wanted.initFlags = (depthInverted ? XEFGD_INIT_FLAG_INVERTED_DEPTH : 0) |
		(jittered ? XEFGD_INIT_FLAG_JITTERED_MV : 0);
	wanted.multiFrame = multiFrame;
	wanted.uiMode = hudless ? XEFGD_UI_MODE_BACKBUFFER_HUDLESS : XEFGD_UI_MODE_AUTO;
	wanted.waveMatrix = PickWaveMatrix(device.Get());

	if (wanted != settings)
	{
		settings = wanted;
		createFailed = false;

		if (context)
			DeferredDestroy::Add(std::move(context));
	}

	if (!context && !createFailed)
		createFailed = !CreateContext();

	if (!context)
		return;

	XeFG::SetDebugLines(Plugin::options.debugLines);

	std::swap(context->previous, context->current);
	auto& frame = context->frames[context->current];
	auto& previous = context->frames[context->previous];

	auto& data = frame.data;
	data = {};
	data.backBuffer = Subrect(params, "Backbuffer", backbuffer);
	data.depth = Subrect(params, "Depth", depth);
	data.motionVectors = Subrect(params, "MVecs", mvecs);

	// Unlike Streamline's constant, the NGX parameter already converts to pixels
	data.motionVectorScale[0] = params.GetOr("DLSSG.MvecScaleX", 1.0f);
	data.motionVectorScale[1] = params.GetOr("DLSSG.MvecScaleY", 1.0f);

	if (data.motionVectorScale[0] == 0.0f || data.motionVectorScale[1] == 0.0f)
		data.motionVectorScale[0] = data.motionVectorScale[1] = 1.0f;

	bool captured = CaptureColor(cmdList, backbuffer, BackbufferState, data.backBuffer.base, frame.backbuffer,
		frame.exactBackbuffer);

	const auto sameSize = [&data]
		{
			return data.depth.size.x == data.motionVectors.size.x && data.depth.size.y == data.motionVectors.size.y;
		};

	if (!sameSize())
	{
		// One of them may be said to be larger than its texture
		const auto clamp = [](xefgd_resource_t& region, const D3D12_RESOURCE_DESC& desc)
			{
				if (region.base.x < desc.Width && region.base.y < desc.Height)
					region.size = { (std::min)(region.size.x, (uint32_t)desc.Width - region.base.x),
						(std::min)(region.size.y, desc.Height - region.base.y) };
			};
		clamp(data.depth, depth->GetDesc());
		clamp(data.motionVectors, mvecs->GetDesc());
	}

	// Ahead of everything that reads the two. From here on they are the distorted ones, in the same state
	const auto field = params.GetOr<ID3D12Resource*>("DLSSG.BidirectionalDistortionField", nullptr);
	const bool distorted = field && DistortInputs(cmdList, field, params, depth, mvecs, frame);
	if (distorted)
	{
		depth = frame.distortedDepth.Get();
		mvecs = frame.distortedMvecs.Get();
	}

	// The size the game's jitter offset is in pixels of
	const auto jitteredSize = data.depth.size;
	const auto outputSize = data.backBuffer.size;
	// From output-size depth, 2x2 pixels a block, and only for the padded splat with the motion map: without them the nearest
	// pixel alone would widen everything in front. Whether they run shows once this frame is captured, the last one tells
	frame.quarters = tweaks.sharpBlend && (tweaks.motionMap || cleanUi) &&
		NetworkPort::QuartersUsable() && data.depth.size.x + 1 >= outputSize.x && data.depth.size.y + 1 >= outputSize.y;
	frame.resized = tweaks.halfInputs && HalfUsable(depth, mvecs, data) &&
		CaptureInputs(cmdList, depth, mvecs, depthInverted, { (outputSize.x + 1) / 2, (outputSize.y + 1) / 2 }, frame);
	frame.quarters &= frame.resized;
	if (frame.resized)
		ran |= SpeedTest::RanLowered;

	// XeFG turns down a frame with depth and motion vectors of different sizes, like an upscaler's depth with motion vectors
	// of the output's size: both at the smaller one per axis, as far as the pass lowers the depth
	if (!frame.resized && !sameSize())
	{
		const auto d = data.depth.size, v = data.motionVectors.size;
		const xefgd_2d_t common{ (std::max)((std::min)(d.x, v.x), (d.x + 1) / 2), (std::max)((std::min)(d.y, v.y), (d.y + 1) / 2) };
		frame.resized = !InputsPass(depth).failed && InputsReadable(depth, mvecs) &&
			CaptureInputs(cmdList, depth, mvecs, depthInverted, common, frame);

		static bool logged = false;
		if (!std::exchange(logged, true))
			Log::Info("Depth {}x{} and motion vectors {}x{}: {}", d.x, d.y, v.x, v.y, frame.resized
				? std::format("both get {}x{}", common.x, common.y) : "they can't be given the same size, XeFG doesn't take them");
	}

	// XeFG splats at the motion vectors' size where they are smaller than the output, an upscaler's as much as lowered
	// ones, and its own splat loses edges there (shaders/XeFGSplatPadded.hlsl)
	frame.padSplat = data.motionVectors.size.x < outputSize.x && data.motionVectors.size.y < outputSize.y;

	if (distorted)
	{
		Barrier(cmdList, depth, InputState, XeFGInputState);
		Barrier(cmdList, mvecs, InputState, XeFGInputState);

		// The dll's own already, nothing to copy
		if (!frame.resized)
		{
			std::swap(frame.depth, frame.distortedDepth);
			std::swap(frame.mvecs, frame.distortedMvecs);
		}
	}
	else if (!frame.resized)
	{
		captured &= Capture(device.Get(), cmdList, depth, InputState, frame.depth, true);
		captured &= Capture(device.Get(), cmdList, mvecs, InputState, frame.mvecs);
	}

	if (hudless)
		data.hudlessColor = Subrect(params, "HUDLess", hudless);

	CaptureColor(cmdList, hudless, InputState, data.hudlessColor.base, frame.hudless, frame.exactHudless);

	frame.centre = {};
	if (bare && captured && !Hdr16())
		CaptureCentre(device.Get(), cmdList, bare, Subrect(params, "HUDLess", bare), backbuffer, data.backBuffer, frame.centreBare, frame.centre);

	if (!captured)
		data.backBuffer = data.depth = data.motionVectors = data.hudlessColor = {};

	// The outputs are full size, XeFG writes its region at the back buffer's offset to keep letterboxing aligned
	std::ranges::fill(context->outputBases, data.backBuffer.base);

	GetViewMatrix(params, data.viewMatrix);
	data.jitterOffset[0] = params.GetOr("DLSSG.JitterOffsetX", 0.0f);
	data.jitterOffset[1] = params.GetOr("DLSSG.JitterOffsetY", 0.0f);

	// XeFG adds the offset to a pixel's place in cells of the depth and motion vectors it is given, and lowered ones have
	// larger cells
	if (frame.resized && jitteredSize.x && jitteredSize.y)
	{
		data.jitterOffset[0] *= float(data.depth.size.x) / float(jitteredSize.x);
		data.jitterOffset[1] *= float(data.depth.size.y) / float(jitteredSize.y);
	}

	const bool cut = params.GetOr<uint32_t>("DLSSG.Reset", 0) != 0;
	const bool reset = !previous.valid || cut;

	// XeFG needs both frames to have hudless or neither
	context->pairValid = captured && !reset && (frame.hudless != nullptr) == (previous.hudless != nullptr);
	context->failure = !captured;
	context->noPair = !captured ? "a copy of the game's frame couldn't be made" : cut ? "the game asked for a new start (DLSSG.Reset)"
		: reset ? "there is no real frame before this one" : "the game's HUDless image just came or went";
	frame.valid = captured;
}

// A generated frame of the current set is the real one again
void FrameGenerator::Repeats(std::string why, bool failed)
{
	if (!repeated.empty())
		return;

	repeated = std::move(why);
	failure = failed;
}

// For the tab. why: what the last whole set says
void FrameGenerator::Report(uint32_t frameCount, const std::string& why) const
{
	Plugin::Report({ settings.width, settings.height, frameCount, settings.uiMode != XEFGD_UI_MODE_AUTO,
		settings.waveMatrix, settings.multiFrame ? 16u : 18u, context == nullptr && createFailed, Hdr16(), why });
}

FrameGenerator::InterpolateResult FrameGenerator::Interpolate(ID3D12GraphicsCommandList* cmdList, D3D12_RESOURCE_DESC outputDesc,
	uint32_t frameIndex, uint32_t frameCount, float time)
{
	if (!context || !context->pairValid)
	{
		Repeats(context ? context->noPair : createError, !context || context->failure);
		return InterpolateResult::Skipped;
	}

	outputDesc.Format = XeFGFormat();
	outputDesc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;

	for (uint32_t i = 0; i < frameCount; i++)
	{
		if (!context->outputs[i])
			context->outputs[i] = CreateTexture(device.Get(), outputDesc, OutputState, L"XeMFG output");

		if (!context->outputs[i])
		{
			Repeats("a texture for XeFG's frames couldn't be created", true);
			return InterpolateResult::Failed;
		}
	}

	auto fill = [this](const Frame& frame, xefgd_frame_t& out)
		{
			out = frame.data;
			out.backBuffer.pResource = frame.backbuffer.Get();
			out.depth.pResource = frame.depth.Get();
			out.motionVectors.pResource = frame.mvecs.Get();
			out.hudlessColor.pResource = frame.hudless.Get();
		};

	xefgd_exec_params_t params{};
	const auto &older = context->frames[context->previous], &newer = context->frames[context->current];
	fill(context->frames[context->previous], params.prev);
	fill(context->frames[context->current], params.next);

	// XeFG wants the same array for every frame of a pair
	static_assert(sizeof(ComPtr<ID3D12Resource>) == sizeof(ID3D12Resource*));
	params.ppOutputs = reinterpret_cast<ID3D12Resource* const*>(context->outputs);
	params.pOutputBases = context->outputBases;
	params.numInterpolatedFrames = frameCount;
	params.uiCompositionEnabled = settings.uiMode != XEFGD_UI_MODE_AUTO;

	// Frame 1 runs the per pair work and generates its frame, the rest only generate theirs
	params.firstFrameIndex = frameIndex - 1;
	params.frameCount = 1;

	// The network port records its own kernels for the parts of XeFG's network it has, and scales the flows of the
	// default network to a chosen time
	// XeFG's own times above 4X (fifths and sixths) are as much outside what its flow nets place well as a chosen one,
	// computed the way XeFG does. At 3X and 4X they run at 0.5 as well, unless shareFlows is off. Wherever the
	// nets run at 0.5 the generated frames of a pair share them
	constexpr uint32_t XeFGOwnFrames = 3;
	const bool ownTimes = time <= 0.0f && frameCount <= XeFGOwnFrames;
	const bool middle = !tweaks.ownFlows && (!ownTimes || (frameCount > 1 && tweaks.shareFlows));
	const float frameTime = time > 0.0f ? time : (float)frameIndex * (1.0f / (float)(frameCount + 1));
	const float flowTime = middle ? frameTime : 0.0f;
	const bool padSplat = tweaks.paddedSplat && context->frames[context->current].padSplat;

	// Both real frames' have to be alike
	NetworkPort::Centre centre;
	if (older.centre.side && older.centre.side == newer.centre.side && older.centre.format == newer.centre.format)
	{
		centre = newer.centre;
		centre.older = older.centreBare.Get();
		centre.newer = newer.centreBare.Get();
	}

	NetworkPort::Begin(cmdList, tweaks.kernels ? settings.waveMatrix : WaveMatrix::Path::None, flowTime,
		{ tweaks.share && frameCount > 1 ? context.get() : nullptr, frameIndex == 1 }, padSplat,
		tweaks.sharpBlend, tweaks.motionMap, newer.quarters, tweaks.ownFlows,
		{ tweaks.cleanUi && Plugin::options.uiInterpolation && Plugin::options.cleanUiStrength > 0, frameIndex == 1,
			uint32_t(Plugin::options.cleanUiStrength), Plugin::options.cleanUiOverlay, centre },
		tweaks.choice, settings.multiFrame ? 16 : 18);

	const auto result = XeFG::Execute(context->handle, cmdList, params, time);
	ran |= NetworkPort::End();
	Timing::Enter(cmdList, Timing::Rest);

	if (result == XEFGD_RESULT_SUCCESS)
		return InterpolateResult::Interpolated;

	if (result > 0)
	{
		// Warnings, like 3 where the back buffer's region isn't the real frame's before
		Log::Counted("debug", std::format("XeFG Execute warning: {}, frame {}/{}", result, frameIndex, frameCount));
		Repeats(std::format("XeFG refused the two real frames (warning {})", result), true);
		return InterpolateResult::Skipped;
	}

	Log::ErrorCounted("XeFG Execute error: {}, frame {}/{}", result, frameIndex, frameCount);
	Repeats(std::format("XeFG Execute error {}", result), true);
	context->pairValid = false;
	return InterpolateResult::Failed;
}

void FrameGenerator::Retire(std::shared_ptr<FrameGenerator> generator)
{
	if (generator)
	{
		SpeedTest::Gone(generator.get());
		auto done = generator->progress->Reached(false);
		const bool tracked = generator->progress->Tracks();
		DeferredDestroy::Add(std::move(generator), std::move(done), tracked);
	}
}

NGXResult FrameGenerator::Evaluate(ID3D12GraphicsCommandList* cmdList, const NGXParameter& params)
{
	InputState = StateOf(InputLayout(params));
	shown = false;

	auto backbuffer = params.GetOr<ID3D12Resource*>("DLSSG.Backbuffer", nullptr);
	auto output = params.GetOr<ID3D12Resource*>("DLSSG.OutputInterpolated", nullptr);
	auto outputReal = params.GetOr<ID3D12Resource*>("DLSSG.OutputReal", nullptr);

	// FrameInterpolation.InterpolationTime in (0, 1) places the generated frame instead of
	// MultiFrameIndex / (MultiFrameCount + 1), like DLSS Enabler. 0 or nothing is the default without a word
	float time = params.GetOr("FrameInterpolation.InterpolationTime", 0.0f);
	static bool loggedTime = false;
	static bool loggedOutside = false;

	if (time > 0.0f && time < 1.0f)
	{
		if (!std::exchange(loggedTime, true))
			Log::Info("FrameInterpolation.InterpolationTime override active (first value {})", time);
	}
	else
	{
		if (time != 0.0f && !std::exchange(loggedOutside, true))
		{
			Log::Warn("FrameInterpolation.InterpolationTime = {} is outside (0;1), using the default MultiFrameIndex / "
				"(MultiFrameCount + 1)", time);
		}

		time = 0.0f;
	}

	// The set's later evaluations go by what its first one decided, whichever way that ended
	const bool first = params.GetOr<uint32_t>("DLSSG.MultiFrameIndex", 1) <= 1;
	std::string lastRepeated;
	if (first)
	{
		lastRepeated = std::exchange(repeated, {});
		failure = false;
	}

	if (!backbuffer || !output)
	{
		Log::ErrorCounted("Missing backbuffer or output");
		Report(0, "the game gives no back buffer or no output");
		return NGX_FAIL_INVALID_PARAMETER;
	}

	if (first)
	{
		Timing::RealFrame();
		tweaks = SpeedTest::BeginSet(this, device.Get(), Timing::CurrentFrame());
		ran = generated = timed = 0;
	}

	// After everything recorded into cmdList, whichever way out: what this evaluation retires may go once the GPU got there
	struct Progressed
	{
		FrameGenerator& generator;
		ID3D12GraphicsCommandList* list;
		~Progressed()
		{
			DeferredDestroy::currentDone = nullptr;
			DeferredDestroy::currentTracked = false;
			generator.progress->Record(generator.device.Get(), list);
		}
	} progressed{ *this, cmdList };
	DeferredDestroy::currentDone = progress->Reached(true);
	DeferredDestroy::currentTracked = progress->Tracks();

	// After a test the variant that only it ran goes, unless that's what stands in for one that couldn't be created
	if (first && !SpeedTest::Running())
		for (size_t i = tweaks.choice.newPasses ? 0 : 1; i < std::size(halfPasses); i += 2)
			if (halfPasses[i].pipeline && !halfPasses[i ^ 1].failed)
				DeferredDestroy::Add(std::make_shared<Pass>(std::exchange(halfPasses[i], Pass{ halfPasses[i].sets })));

	// Everything recorded from here on, whichever way out
	struct Timed
	{
		GpuTimer& timer;
		ID3D12GraphicsCommandList* list;
		uint32_t slot;
		~Timed() { timer.End(list, slot); }
	} evaluation{ timer, cmdList, timer.Begin(device.Get(), cmdList, true, tweaks.split) };
	timed += evaluation.slot != GpuTimer::None;

	const bool interpolation = params.GetOr<uint32_t>("DLSSG.EnableInterp", 1) != 0;
	const bool inputs = params.GetOr<ID3D12Resource*>("DLSSG.Depth", nullptr) &&
		params.GetOr<ID3D12Resource*>("DLSSG.MVecs", nullptr);

	if (outputReal)
		Copy(cmdList, outputReal, OutputState, backbuffer, BackbufferState);

	// A real frame that isn't captured: the next one that is has no pair with the one from before it
	if (context && first && (!interpolation || !inputs))
		context->frames[context->current].valid = false;

	if (!interpolation)
	{
		if (context)
			context->pairValid = false;

		return NGX_SUCCESS;
	}

	if (!inputs)
	{
		Log::ErrorCounted("Missing depth or motion vectors");
		Report(0, "the game gives no depth or motion vectors");
		return NGX_FAIL_INVALID_PARAMETER;
	}

	// 1 based index of the generated frame and the number of generated frames between two real frames
	const uint32_t frameCount = std::clamp(params.GetOr<uint32_t>("DLSSG.MultiFrameCount", 1), 1u, MaxFrames);
	const uint32_t frameIndex = std::clamp(params.GetOr<uint32_t>("DLSSG.MultiFrameIndex", 1), 1u, frameCount);

	if (frameIndex == 1)
	{
		CaptureRealFrame(cmdList, params);
		Report(frameCount, lastRepeated);
		SpeedTest::Captured(this, { device.Get(), context.get(), settings.width, settings.height, frameCount, settings.waveMatrix, Hdr16(), settings.multiFrame });
	}

	const auto result = Interpolate(cmdList, output->GetDesc(), frameIndex, frameCount, time);
	shown = result == InterpolateResult::Interpolated;
	if (shown && !WriteOutput(cmdList, output, context->outputs[frameIndex - 1].Get(), backbuffer, BackbufferState))
	{
		Repeats("a texture for the game's 16-bit output couldn't be created", true);
		shown = false;
	}

	// Without a usable pair (first frame, reset) the real frame is shown again, that's not an error
	if (shown)
		generated++;
	else
		Copy(cmdList, output, OutputState, backbuffer, BackbufferState);

	if (frameIndex == frameCount)
	{
		Report(frameCount, repeated);
		SpeedTest::EndSet(this, generated == frameCount, failure ? repeated : "", ran, timed);
	}

	return result == InterpolateResult::Failed ? NGX_FAIL : NGX_SUCCESS;
}
