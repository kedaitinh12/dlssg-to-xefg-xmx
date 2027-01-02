// SPDX-License-Identifier: GPL-3.0-or-later
#include "Ssgi.h"
#include "../StackRoom.h"

#include "XemfgSsgiCompose.h"
#include "XemfgSsgiGather.h"
#include "XemfgSsgiKeep.h"
#include "XemfgSsgiMirror.h"
#include "XemfgSsgiPrepare.h"
#include "XemfgSsgiRelief.h"
#include "XemfgSsgiShrink.h"
#include "XemfgSsgiSmooth.h"
#include "XemfgSsgiTurn.h"

#include <Windows.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <utility>

using Microsoft::WRL::ComPtr;

namespace xemfg_ssgi
{
namespace
{
constexpr auto kRead = Ssgi::kState;
constexpr auto kWrite = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
constexpr auto kSome = DXGI_FORMAT_R16G16B16A16_FLOAT;
enum Program : uint32_t { kPrepare, kShrink, kGather, kKeep, kSmooth, kCompose, kMirror, kTurn, kRelief };
constexpr auto kExact = DXGI_FORMAT_R32G32B32A32_FLOAT;

D3D12_RESOURCE_BARRIER Turn(ID3D12Resource* r, D3D12_RESOURCE_STATES from, D3D12_RESOURCE_STATES to, UINT part = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES) noexcept
{
	D3D12_RESOURCE_BARRIER b{};
	b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
	b.Transition.pResource = r;
	b.Transition.Subresource = part;
	b.Transition.StateBefore = from;
	b.Transition.StateAfter = to;
	return b;
}

// What a shader reads and writes a texture as. A display's curve isn't undone: the numbers are taken as they are
DXGI_FORMAT ViewAs(DXGI_FORMAT f) noexcept
{
	switch (f)
	{
	case DXGI_FORMAT_R32G8X24_TYPELESS:
	case DXGI_FORMAT_D32_FLOAT_S8X24_UINT: return DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS;
	case DXGI_FORMAT_R24G8_TYPELESS:
	case DXGI_FORMAT_D24_UNORM_S8_UINT: return DXGI_FORMAT_R24_UNORM_X8_TYPELESS;
	case DXGI_FORMAT_R32_TYPELESS:
	case DXGI_FORMAT_D32_FLOAT: return DXGI_FORMAT_R32_FLOAT;
	case DXGI_FORMAT_R16_TYPELESS:
	case DXGI_FORMAT_D16_UNORM: return DXGI_FORMAT_R16_UNORM;
	case DXGI_FORMAT_R16G16_TYPELESS: return DXGI_FORMAT_R16G16_FLOAT;
	case DXGI_FORMAT_R32G32_TYPELESS: return DXGI_FORMAT_R32G32_FLOAT;
	case DXGI_FORMAT_R16G16B16A16_TYPELESS: return DXGI_FORMAT_R16G16B16A16_FLOAT;
	case DXGI_FORMAT_R32G32B32A32_TYPELESS: return DXGI_FORMAT_R32G32B32A32_FLOAT;
	case DXGI_FORMAT_R10G10B10A2_TYPELESS: return DXGI_FORMAT_R10G10B10A2_UNORM;
	case DXGI_FORMAT_R8G8B8A8_TYPELESS:
	case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB: return DXGI_FORMAT_R8G8B8A8_UNORM;
	case DXGI_FORMAT_B8G8R8A8_TYPELESS:
	case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB: return DXGI_FORMAT_B8G8R8A8_UNORM;
	default: return f;
	}
}

bool Usable(ID3D12Resource* r, uint32_t w, uint32_t h) noexcept
{
	if (!r)
		return false;
	const D3D12_RESOURCE_DESC d = r->GetDesc();
	return d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && d.DepthOrArraySize == 1u && d.SampleDesc.Count == 1u && d.Width >= w && d.Height >= h &&
		!(d.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE);
}
} // namespace

std::unique_ptr<Ssgi> Ssgi::Make(ID3D12Device* device, const Inputs& first, std::string& why, const std::vector<std::vector<uint32_t>>* spirv)
{
	auto s = std::make_unique<Ssgi>();
	return s->Open(device, first, why, spirv) ? std::move(s) : nullptr;
}

bool Ssgi::Fits(const Inputs& in) const noexcept
{
	if (!in.color || in.width < kLeast || in.height < kLeast)
		return false;
	const D3D12_RESOURCE_DESC d = in.color->GetDesc();
	return d.Width == made.Width && d.Height == made.Height && d.Format == made.Format && in.width <= made.Width && in.height <= made.Height;
}

bool Ssgi::Open(ID3D12Device* d, const Inputs& first, std::string& why, const std::vector<std::vector<uint32_t>>* spirv)
{
	if (first.width < kLeast || first.height < kLeast || !Usable(first.color, first.width, first.height))
	{
		why = "the picture isn't one that can be read";
		return false;
	}
	device = d;
	made = first.color->GetDesc();
	const DXGI_FORMAT picture = ViewAs(made.Format);
	D3D12_FEATURE_DATA_FORMAT_SUPPORT format{ picture, {}, {} };
	if (FAILED(device->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &format, sizeof(format))) || !(format.Support2 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE))
	{
		char text[64];
		std::snprintf(text, sizeof(text), "a picture in format %u can't be written", static_cast<unsigned>(made.Format));
		why = text;
		return false;
	}

	const HMODULE runtime = spirv ? LoadLibraryW(L"d3d12.dll") : GetModuleHandleW(L"d3d12.dll"); // a game on Vulkan hasn't loaded it
	const auto serialize = runtime ? reinterpret_cast<decltype(&D3D12SerializeRootSignature)>(GetProcAddress(runtime, "D3D12SerializeRootSignature")) : nullptr;
	const D3D12_DESCRIPTOR_RANGE ranges[2]{ { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, kSrvs, 0, 0, 0 }, { D3D12_DESCRIPTOR_RANGE_TYPE_UAV, kUavs, 0, 0, kSrvs } };
	D3D12_ROOT_PARAMETER params[2]{};
	params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
	params[0].Constants = { 0, 0, sizeof(Constants) / 4u };
	params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
	params[1].DescriptorTable = { 2u, ranges };
	D3D12_STATIC_SAMPLER_DESC samplers[2]{};
	for (UINT i = 0u; i < 2u; ++i)
	{
		samplers[i].Filter = i == 0u ? D3D12_FILTER_MIN_MAG_MIP_POINT : D3D12_FILTER_MIN_MAG_MIP_LINEAR;
		samplers[i].AddressU = samplers[i].AddressV = samplers[i].AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
		samplers[i].MaxLOD = D3D12_FLOAT32_MAX;
		samplers[i].ShaderRegister = i;
	}
	const D3D12_ROOT_SIGNATURE_DESC desc{ 2, params, 2, samplers, D3D12_ROOT_SIGNATURE_FLAG_NONE };
	ComPtr<ID3DBlob> blob, error;
	HRESULT hr = serialize ? serialize(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &error) : E_NOINTERFACE;
	if (SUCCEEDED(hr))
		hr = device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&root));
	D3D12_SHADER_BYTECODE code[] = { { g_XemfgSsgiPrepare, sizeof(g_XemfgSsgiPrepare) }, { g_XemfgSsgiShrink, sizeof(g_XemfgSsgiShrink) },
		{ g_XemfgSsgiGather, sizeof(g_XemfgSsgiGather) }, { g_XemfgSsgiKeep, sizeof(g_XemfgSsgiKeep) }, { g_XemfgSsgiSmooth, sizeof(g_XemfgSsgiSmooth) },
		{ g_XemfgSsgiCompose, sizeof(g_XemfgSsgiCompose) }, { g_XemfgSsgiMirror, sizeof(g_XemfgSsgiMirror) },
		{ g_XemfgSsgiTurn, sizeof(g_XemfgSsgiTurn) }, { g_XemfgSsgiRelief, sizeof(g_XemfgSsgiRelief) } };
	static_assert(std::size(code) == std::extent_v<decltype(programs)> && std::size(code) == std::size(kProgramNames));
	for (size_t i = 0; spirv && i < std::size(code); ++i)
	{
		code[i] = i < spirv->size() ? D3D12_SHADER_BYTECODE{ (*spirv)[i].data(), (*spirv)[i].size() * sizeof(uint32_t) } : D3D12_SHADER_BYTECODE{};
		if (code[i].BytecodeLength == 0u)
			hr = E_NOINTERFACE;
	}
	for (size_t i = 0; i < std::size(code) && SUCCEEDED(hr); ++i)
	{
		D3D12_COMPUTE_PIPELINE_STATE_DESC p{};
		p.pRootSignature = root.Get();
		p.CS = code[i];
		hr = stack_room::ComputePipeline(device, &p, IID_PPV_ARGS(&programs[i]));
	}
	D3D12_DESCRIPTOR_HEAP_DESC h{};
	h.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
	h.NumDescriptors = kTable * kPasses * kRing;
	h.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
	if (SUCCEEDED(hr))
		hr = device->CreateDescriptorHeap(&h, IID_PPV_ARGS(&heap));
	const auto texture = [&](const wchar_t* name, DXGI_FORMAT f, ComPtr<ID3D12Resource>& out, UINT16 levels = 1u, D3D12_RESOURCE_FLAGS more = D3D12_RESOURCE_FLAG_NONE) {
		if (SUCCEEDED(hr))
			hr = Texture(name, f, out, levels, more);
	};
	texture(L"Ssgi distance", DXGI_FORMAT_R32_FLOAT, distance, kLevels);
	texture(L"Ssgi light", kSome, light, kLevels);
	texture(L"Ssgi facing", DXGI_FORMAT_R10G10B10A2_UNORM, facing);
	texture(L"Ssgi found", kSome, found);
	texture(L"Ssgi smooth", kSome, smooth);
	// An upscaler may take it for one of the game's and turn it from a target, which it has to be able to be then
	texture(L"Ssgi lit", picture, lit, 1u, (format.Support1 & D3D12_FORMAT_SUPPORT1_RENDER_TARGET) ? D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET : D3D12_RESOURCE_FLAG_NONE);
	for (int i = 0; i < 2; ++i)
	{
		texture(L"Ssgi kept", kSome, kept[i]);
		texture(L"Ssgi keptFar", DXGI_FORMAT_R32_FLOAT, keptFar[i]);
		texture(L"Ssgi keptAge", DXGI_FORMAT_R16_FLOAT, keptAge[i]);
	}
	for (auto& one : spare)
		if (spirv && SUCCEEDED(hr))
			hr = Texture(L"Ssgi spare", kSome, one, 1u, D3D12_RESOURCE_FLAG_NONE, 8u, 8u);
	if (SUCCEEDED(hr))
		return true;
	char text[96];
	std::snprintf(text, sizeof(text), "what it needs couldn't be made (0x%08lx)", static_cast<unsigned long>(hr));
	why = text;
	return false;
}

HRESULT Ssgi::Texture(const wchar_t* name, DXGI_FORMAT f, ComPtr<ID3D12Resource>& out, UINT16 levels, D3D12_RESOURCE_FLAGS more, UINT w, UINT h) noexcept
{
	D3D12_RESOURCE_DESC t{};
	t.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
	t.Width = w != 0u ? w : made.Width;
	t.Height = h != 0u ? h : made.Height;
	t.DepthOrArraySize = 1;
	t.MipLevels = levels;
	t.Format = f;
	t.SampleDesc.Count = 1;
	t.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | more;
	D3D12_HEAP_PROPERTIES own{};
	own.Type = D3D12_HEAP_TYPE_DEFAULT;
	const HRESULT hr = device->CreateCommittedResource(&own, D3D12_HEAP_FLAG_NONE, &t, kRead, nullptr, IID_PPV_ARGS(&out));
	if (out)
		out->SetName(name); // for the debug layer
	return hr;
}

bool Ssgi::Relief(bool bounce) noexcept
{
	const auto there = [&](const wchar_t* name, DXGI_FORMAT f, ComPtr<ID3D12Resource>& out, UINT w = 0u, UINT h = 0u) {
		flat = flat || (!out && FAILED(Texture(name, f, out, 1u, D3D12_RESOURCE_FLAG_NONE, w, h)));
	};
	there(L"Ssgi tilted", kSome, tilted);
	there(L"Ssgi turned", kExact, turned, 4u, 1u);
	if (bounce)
	{
		there(L"Ssgi whence", kSome, whence);
		there(L"Ssgi whenceKept", kSome, whenceKept[0]);
		there(L"Ssgi whenceKept", kSome, whenceKept[1]);
		there(L"Ssgi whenceSmooth", kSome, whenceSmooth);
	}
	return !flat;
}

// turned, in kWrite, into the buffer that the processor reads. A slot's turn comes again when the graphics card is long through with it
void Ssgi::Tell(ID3D12GraphicsCommandList* list) noexcept
{
	constexpr UINT kRow = 512u; // a copy begins at a multiple of that
	if (!told)
	{
		D3D12_HEAP_PROPERTIES heap_{};
		heap_.Type = D3D12_HEAP_TYPE_READBACK;
		D3D12_RESOURCE_DESC b{};
		b.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
		b.Width = kRow * kRing;
		b.Height = 1u;
		b.DepthOrArraySize = b.MipLevels = 1u;
		b.SampleDesc.Count = 1u;
		b.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
		void* data = nullptr;
		if (FAILED(device->CreateCommittedResource(&heap_, D3D12_HEAP_FLAG_NONE, &b, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&told))) || FAILED(told->Map(0, nullptr, &data)))
			return;
		tells = static_cast<const uint8_t*>(data);
	}
	if (!tells)
		return;
	const uint32_t slot = turn % kRing;
	if (toldAt >> slot & 1u)
	{
		float is[4];
		std::memcpy(is, tells + static_cast<size_t>(slot) * kRow + 3u * sizeof(is), sizeof(is));
		agreed = { true, is[0], is[1], is[2] };
	}
	toldAt |= 1ull << slot;
	auto b = Turn(turned.Get(), kWrite, D3D12_RESOURCE_STATE_COPY_SOURCE);
	list->ResourceBarrier(1, &b);
	D3D12_TEXTURE_COPY_LOCATION from{}, to{};
	from.pResource = turned.Get();
	from.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
	to.pResource = told.Get();
	to.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
	to.PlacedFootprint.Offset = static_cast<UINT64>(slot) * kRow;
	to.PlacedFootprint.Footprint = { kExact, 4u, 1u, 1u, kRow };
	list->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
	b = Turn(turned.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, kWrite);
	list->ResourceBarrier(1, &b);
}

ID3D12Resource* Ssgi::Record(const Inputs& in, const Settings& settings) noexcept
{
	if (!Fits(in) || !Usable(in.color, in.width, in.height) || !Usable(in.depth, in.width, in.height) || !in.motion || in.motionWidth == 0u || in.motionHeight == 0u || !Usable(in.motion, in.motionWidth, in.motionHeight))
		return nullptr;
	const float resized[2] = { any ? static_cast<float>(width) / static_cast<float>(in.width) : 1.0f, any ? static_cast<float>(height) / static_cast<float>(in.height) : 1.0f };
	width = in.width;
	height = in.height;
	const bool bounce = settings.light > 0.0f || settings.shade > 0.0f || settings.show == 1u || settings.show == 2u;
	bool mirror = (settings.mirrors > 0.0f && settings.show == 0u) || settings.show == 3u;
	if (mirror && !mirrored && !dull)
		dull = FAILED(Texture(L"Ssgi mirrored", kSome, mirrored, 1u, D3D12_RESOURCE_FLAG_NONE));
	mirror = mirror && !dull;
	const bool own = settings.own && Usable(in.normals, in.width, in.height), rough = own && Usable(in.material, in.width, in.height);
	const bool relief = (own || settings.relief > 0.0f) && (bounce || mirror || settings.show == 4u) && Relief(bounce);
	any = any && bounce && (!relief || turnedTo); // or there is light of before, but not where it came from
	const uint32_t now = turn & 1u, before = now ^ 1u, quality = (std::min)(settings.quality, 2u);
	const bool half = quality == 0u; // one pixel of every four looks, each frame another one
	static constexpr uint32_t kSlices[] = { 1u, 2u, 3u }, kSteps[] = { 6u, 8u, 12u };
	Constants c{};
	c.size[0] = width;
	c.size[1] = height;
	const float fov = in.verticalFov > 0.1f && in.verticalFov < 3.0f ? in.verticalFov : 1.0471976f; // 60 degrees
	c.tangent[1] = std::tan(fov * 0.5f);
	c.tangent[0] = c.tangent[1] * static_cast<float>(width) / static_cast<float>(height);
	c.motionScale[0] = in.motionScaleX;
	c.motionScale[1] = in.motionScaleY;
	c.motionTo[0] = static_cast<float>(in.motionWidth) / static_cast<float>(width);
	c.motionTo[1] = static_cast<float>(in.motionHeight) / static_cast<float>(height);
	// In units of the near plane, 1 / z is even in the depth: from 1 at the near plane to nearPlane / farPlane
	const float last = in.nearPlane > 0.0f && in.farPlane > in.nearPlane && std::isfinite(in.farPlane) ? in.nearPlane / in.farPlane : 0.0f;
	c.depthTo[0] = in.inverted ? 1.0f - last : last - 1.0f;
	c.depthTo[1] = in.inverted ? last : 1.0f;
	c.flags = (in.inverted ? 1u : 0u) | (in.linear ? 2u : 0u) | (in.restart || !any ? 4u : 0u) | (half ? 8u : 0u) | (bounce ? 16u : 0u) | (mirror ? 32u : 0u) |
		(relief ? 64u : 0u) | (relief && own ? 128u : 0u) | (relief && rough ? 256u : 0u);
	c.frame = turn;
	c.radius = std::clamp(settings.radius, 0.02f, 1.0f);
	c.thickness = std::clamp(settings.thickness, 0.001f, 1.0f);
	c.light = std::clamp(settings.light, 0.0f, 4.0f);
	c.shade = std::clamp(settings.shade, 0.0f, 1.0f);
	c.slices = kSlices[quality];
	c.steps = kSteps[quality];
	c.most = 16.0f;
	c.show = settings.show;
	c.resized[0] = resized[0];
	c.resized[1] = resized[1];
	c.mirrors = std::clamp(settings.mirrors, 0.0f, 4.0f);
	c.blur = std::clamp(settings.blur, 0.0f, 1.0f);
	c.relief = std::clamp(settings.relief, 0.0f, 1.0f);
	c.fadeFrom = (std::max)(settings.fadeFrom, 0.0f);
	c.ceiling = std::clamp(settings.most, 0.0f, 100.0f);
	c.bright = settings.bright ? 1.0f : 0.0f;

	D3D12_RESOURCE_BARRIER theirs[5];
	UINT count = 0u;
	const std::pair<ID3D12Resource*, D3D12_RESOURCE_STATES> given[] = { { in.color, in.colorState }, { in.depth, in.depthState }, { in.motion, in.motionState },
		{ relief && own ? in.normals : nullptr, in.normalsState }, { relief && rough ? in.material : nullptr, in.materialState } };
	for (const auto& [resource, state] : given)
		if (resource && (state & kRead) != kRead)
			theirs[count++] = Turn(resource, state, kRead);
	if (count != 0u)
		in.list->ResourceBarrier(count, theirs);

	pass = 0u;
	ID3D12GraphicsCommandList* const list = in.list;
	const View z{ distance.Get(), DXGI_FORMAT_R32_FLOAT, 0u, kLevels }, l{ light.Get(), kSome, 0u, kLevels }, n{ facing.Get(), DXGI_FORMAT_R10G10B10A2_UNORM };
	D3D12_RESOURCE_BARRIER b[5]{ Turn(distance.Get(), kRead, kWrite), Turn(light.Get(), kRead, kWrite), Turn(facing.Get(), kRead, kWrite), {}, {} };
	list->ResourceBarrier(3, b);
	const View color{ in.color, ViewAs(made.Format) };
	Pass(list, kPrepare, c, { { in.depth, ViewAs(in.depth->GetDesc().Format) }, color }, { { distance.Get(), DXGI_FORMAT_R32_FLOAT }, n, { light.Get(), kSome } }, width, height);
	for (uint32_t i = 1u; i < kLevels; ++i)
	{
		b[0] = Turn(distance.Get(), kWrite, kRead, i - 1u);
		b[1] = Turn(light.Get(), kWrite, kRead, i - 1u);
		list->ResourceBarrier(2, b);
		c.reach = i;
		Pass(list, kShrink, c, { { distance.Get(), DXGI_FORMAT_R32_FLOAT, i - 1u }, { light.Get(), kSome, i - 1u } },
			{ { distance.Get(), DXGI_FORMAT_R32_FLOAT, i }, { light.Get(), kSome, i } }, (std::max)(width >> i, 1u), (std::max)(height >> i, 1u));
	}
	b[0] = Turn(distance.Get(), kWrite, kRead, kLevels - 1u);
	b[1] = Turn(light.Get(), kWrite, kRead, kLevels - 1u);
	b[2] = Turn(facing.Get(), kWrite, kRead);
	list->ResourceBarrier(3, b);
	const View far0{ distance.Get(), DXGI_FORMAT_R32_FLOAT }, nothing{ nullptr, DXGI_FORMAT_R8G8B8A8_UNORM };
	if (relief)
	{
		const View normals = own ? View{ in.normals, ViewAs(in.normals->GetDesc().Format) } : nothing, material = rough ? View{ in.material, ViewAs(in.material->GetDesc().Format) } : nothing;
		if (own)
		{
			b[0] = Turn(turned.Get(), kRead, kWrite);
			list->ResourceBarrier(1, b);
			Pass(list, kTurn, c, { far0, n, normals }, { { turned.Get(), kExact } }, 8u, 8u);
			Tell(list);
			b[0] = Turn(turned.Get(), kWrite, kRead);
			list->ResourceBarrier(1, b);
		}
		b[0] = Turn(tilted.Get(), kRead, kWrite);
		list->ResourceBarrier(1, b);
		Pass(list, kRelief, c, { far0, n, l, normals, material, { turned.Get(), kExact } }, { { tilted.Get(), kSome } }, width, height);
		b[0] = Turn(tilted.Get(), kWrite, kRead);
		list->ResourceBarrier(1, b);
	}
	const View slanted = relief ? View{ tilted.Get(), kSome } : nothing;
	// Beside what is found, kept and evened out: where it comes from
	const bool ways = relief && bounce;
	const auto way = [&](ID3D12Resource* r) { return ways ? View{ r, kSome } : nothing; };
	ID3D12Resource *from = kept[now].Get(), *wayFrom = whenceKept[now].Get();
	if (bounce)
	{
		b[0] = Turn(found.Get(), kRead, kWrite);
		b[1] = Turn(whence.Get(), kRead, kWrite);
		list->ResourceBarrier(ways ? 2u : 1u, b);
		Pass(list, kGather, c, { z, n, l }, { { found.Get(), kSome }, way(whence.Get()) }, half ? (width + 1u) / 2u : width, half ? (height + 1u) / 2u : height);

		b[0] = Turn(found.Get(), kWrite, kRead);
		b[1] = Turn(kept[now].Get(), kRead, kWrite);
		b[2] = Turn(keptFar[now].Get(), kRead, kWrite);
		b[3] = Turn(keptAge[now].Get(), kRead, kWrite);
		list->ResourceBarrier(4, b);
		if (ways)
		{
			b[0] = Turn(whence.Get(), kWrite, kRead);
			b[1] = Turn(whenceKept[now].Get(), kRead, kWrite);
			list->ResourceBarrier(2, b);
		}
		Pass(list, kKeep, c, { { found.Get(), kSome }, far0, { in.motion, ViewAs(in.motion->GetDesc().Format) }, { kept[before].Get(), kSome }, { keptFar[before].Get(), DXGI_FORMAT_R32_FLOAT },
			{ keptAge[before].Get(), DXGI_FORMAT_R16_FLOAT }, n, way(whence.Get()), way(whenceKept[before].Get()) },
			{ { kept[now].Get(), kSome }, { keptFar[now].Get(), DXGI_FORMAT_R32_FLOAT }, { keptAge[now].Get(), DXGI_FORMAT_R16_FLOAT }, way(whenceKept[now].Get()) }, width, height);
		b[0] = Turn(kept[now].Get(), kWrite, kRead);
		b[1] = Turn(keptFar[now].Get(), kWrite, kRead);
		b[2] = Turn(keptAge[now].Get(), kWrite, kRead);
		b[3] = Turn(whenceKept[now].Get(), kWrite, kRead);
		list->ResourceBarrier(ways ? 4u : 3u, b);

		// What is kept goes on as it is, or it would get more blurred with every frame
		from = kept[now].Get();
		ID3D12Resource *to = smooth.Get(), *wayTo = whenceSmooth.Get();
		for (uint32_t reach = 1u; reach <= 4u; reach *= 2u)
		{
			b[0] = Turn(to, kRead, kWrite);
			b[1] = Turn(wayTo, kRead, kWrite);
			list->ResourceBarrier(ways ? 2u : 1u, b);
			c.reach = reach;
			Pass(list, kSmooth, c, { { from, kSome }, far0, n, way(wayFrom) }, { { to, kSome }, way(wayTo) }, width, height);
			b[0] = Turn(to, kWrite, kRead);
			b[1] = Turn(wayTo, kWrite, kRead);
			list->ResourceBarrier(ways ? 2u : 1u, b);
			from = to;
			wayFrom = wayTo;
			to = to == smooth.Get() ? found.Get() : smooth.Get();
			wayTo = wayTo == whenceSmooth.Get() ? whence.Get() : whenceSmooth.Get();
		}
	}
	if (mirror)
	{
		static constexpr uint32_t kLooks[] = { 12u, 20u, 32u };
		b[0] = Turn(mirrored.Get(), kRead, kWrite);
		list->ResourceBarrier(1, b);
		c.steps = kLooks[quality];
		Pass(list, kMirror, c, { far0, n, l, color, slanted }, { { mirrored.Get(), kSome } }, width, height);
		b[0] = Turn(mirrored.Get(), kWrite, kRead);
		list->ResourceBarrier(1, b);
	}
	b[0] = Turn(lit.Get(), kRead, kWrite);
	list->ResourceBarrier(1, b);
	Pass(list, kCompose, c, { color, { from, kSome }, far0, mirror ? View{ mirrored.Get(), kSome } : nothing, n, slanted, way(wayFrom) }, { { lit.Get(), ViewAs(made.Format) } }, width, height);
	b[0] = Turn(lit.Get(), kWrite, kRead);
	list->ResourceBarrier(1, b);

	for (UINT i = 0u; i < count; ++i)
		std::swap(theirs[i].Transition.StateBefore, theirs[i].Transition.StateAfter);
	if (count != 0u)
		list->ResourceBarrier(count, theirs);
	++turn;
	any = bounce;
	turnedTo = ways;
	return lit.Get();
}

void Ssgi::Pass(ID3D12GraphicsCommandList* list, uint32_t which, const Constants& c, std::initializer_list<View> read, std::initializer_list<View> write, uint32_t w, uint32_t h) noexcept
{
	const UINT step = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV), first = (turn % kRing * kPasses + pass++) * kTable;
	D3D12_CPU_DESCRIPTOR_HANDLE cpu = heap->GetCPUDescriptorHandleForHeapStart();
	D3D12_GPU_DESCRIPTOR_HANDLE gpu = heap->GetGPUDescriptorHandleForHeapStart();
	cpu.ptr += static_cast<SIZE_T>(first) * step;
	gpu.ptr += static_cast<UINT64>(first) * step;
	for (UINT i = 0u; i < kSrvs; ++i, cpu.ptr += step)
	{
		View v = i < read.size() ? read.begin()[i] : View{ nullptr, DXGI_FORMAT_R8G8B8A8_UNORM };
		if (!v.resource && spare[0])
			v = { spare[0].Get(), kSome };
		D3D12_SHADER_RESOURCE_VIEW_DESC s{};
		s.Format = v.format;
		s.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
		s.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
		s.Texture2D.MostDetailedMip = v.level;
		s.Texture2D.MipLevels = v.levels;
		device->CreateShaderResourceView(v.resource, &s, cpu);
	}
	for (UINT i = 0u; i < kUavs; ++i, cpu.ptr += step)
	{
		View v = i < write.size() ? write.begin()[i] : View{ nullptr, DXGI_FORMAT_R8G8B8A8_UNORM };
		if (!v.resource && spare[1])
			v = { spare[1].Get(), kSome };
		D3D12_UNORDERED_ACCESS_VIEW_DESC s{};
		s.Format = v.format;
		s.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
		s.Texture2D.MipSlice = v.level;
		device->CreateUnorderedAccessView(v.resource, nullptr, &s, cpu);
	}
	ID3D12DescriptorHeap* heaps[] = { heap.Get() };
	list->SetDescriptorHeaps(1, heaps);
	list->SetComputeRootSignature(root.Get());
	list->SetPipelineState(programs[which].Get());
	list->SetComputeRoot32BitConstants(0, sizeof(c) / 4u, &c, 0);
	list->SetComputeRootDescriptorTable(1, gpu);
	list->Dispatch((w + 7u) / 8u, (h + 7u) / 8u, 1u);
}

} // namespace xemfg_ssgi
