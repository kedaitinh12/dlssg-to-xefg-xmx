// SPDX-License-Identifier: GPL-3.0-or-later
// After src/TunedMatch.inl, src/shaders/tuned/TunedTakeHudless.hlsl and TunedMatchHudless.hlsl of xefg-FakeMichau-tuned-by-Valarck, v15, commit
// 6956bfb, and what keeps the colors through a menu, commit 896d02c, GPL-3.0
#include "HudlessMatch.h"

#include "D3DCompilerLoader.h"
#include "HudGrain.h"
#include "HudShaderCache.h"
#include "Log.h"
#include "Plugin.h"
#include "StackRoom.h"
#include "Util.h"

#include <d3dcompiler.h>
#include <psapi.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <iterator>
#include <mutex>
#include <new>
#include <system_error>
#include <thread>
#include <utility>

namespace
{
	using Microsoft::WRL::ComPtr;

	constexpr char kHudlessColorsHlsl[] = R"(
// TakeCS: a few pixels, all over the frame, of the shown picture and of the game's one without interface, for the CPU to learn how the colors
// change from one to the other (HudlessColors.h, Sample).
// MatchCS: the picture without interface with that change as it was learnt (Map::Pack), and wherever the shown one is the same but for a bit,
// the shown one itself
cbuffer Constants : register(b0) { uint2 size; uint2 count; uint2 first; uint apart; };
Texture2D<float4> shown : register(t0);
Texture2D<float4> bare : register(t1);
ByteAddressBuffer map : register(t2);
RWTexture2D<unorm float4> matched : register(u0);
RWByteAddressBuffer taken : register(u1);

float Light(int2 at)
{
	return dot(saturate(bare.Load(int3(clamp(at, 0, int2(size) - 1), 0)).rgb), float3(0.25, 0.5, 0.25));
}

// How much the picture changes around a pixel
float Around(int2 at, float here)
{
	const float4 near4 = float4(Light(at - int2(1, 0)), Light(at + int2(1, 0)), Light(at - int2(0, 1)), Light(at + int2(0, 1)));
	const float least = min(min(near4.x, near4.y), min(near4.z, near4.w));
	const float most = max(max(near4.x, near4.y), max(near4.z, near4.w));
	return max(most, here) - min(least, here);
}

uint Packed(float3 color)
{
	const uint3 value = uint3(saturate(color) * 1023.0 + 0.5);
	return value.r | value.g << 10 | value.b << 20;
}

[numthreads(8, 8, 1)]
void TakeCS(uint3 id : SV_DispatchThreadID)
{
	if (any(id.xy >= count))
		return;
	const int2 at = int2(first + id.xy * apart);
	taken.Store3((id.y * count.x + id.x) * 12, uint3(Packed(bare.Load(int3(at, 0)).rgb), Packed(shown.Load(int3(at, 0)).rgb), asuint(Around(at, Light(at)))));
}

static const uint Steps = 64, Side = 17, Curves = 4, Cube = Curves + Steps * 3;

// Between SDR's primaries and HDR10's, near enough for the curves and the cube to do the rest (HudlessColors::Changes)
float3 Change(float3 color, uint change)
{
	if (change == 0)
		return color;
	const float power = change == 1 ? 2.2 : 4.0;
	const float3x3 to2020 = float3x3(0.627404, 0.329283, 0.043313, 0.069097, 0.919540, 0.011362, 0.016391, 0.088013, 0.895595);
	const float3x3 to709 = float3x3(1.660491, -0.587641, -0.072850, -0.124550, 1.132900, -0.008349, -0.018151, -0.100579, 1.118730);
	const float3 light = pow(abs(color), power);
	return pow(saturate(change == 1 ? mul(to2020, light) : mul(to709, light)), 1.0 / power);
}

float Curve(uint channel, float value)
{
	const float x = value * Steps;
	const uint k = min(uint(x), Steps - 1), ends = map.Load((Curves + channel * Steps + k) * 4);
	return lerp(float(ends & 0xFFFF), float(ends >> 16), x - k) / 65535.0;
}

float3 Left(uint at)
{
	const uint value = map.Load((Cube + at) * 4);
	return float3(value & 0x7FF, value >> 11 & 0x7FF, value >> 22) / float3(1023.0, 1023.0, 511.0) * 0.25 - 0.25;
}

// What the curves leave, between the four corners of the tetrahedron that the color is in
float3 Rest(float3 color)
{
	const float3 y = color * (Side - 1);
	const uint3 at = min(uint3(y), Side - 2), next = uint3(1, Side, Side * Side);
	const float3 f = y - at;
	const uint start = dot(at, next), end = start + 1 + Side + Side * Side;
	const float high = max(f.x, max(f.y, f.z)), low = min(f.x, min(f.y, f.z)), middle = f.x + f.y + f.z - high - low;
	const uint one = f.x >= f.y && f.x >= f.z ? next.x : f.y >= f.z ? next.y : next.z;
	const uint last = f.z <= f.x && f.z <= f.y ? next.z : f.y <= f.x ? next.y : next.x;
	return (1.0 - high) * Left(start) + (high - middle) * Left(start + one) + (middle - low) * Left(end - last) + low * Left(end);
}

[numthreads(8, 8, 1)]
void MatchCS(uint3 id : SV_DispatchThreadID)
{
	if (any(id.xy >= size))
		return;
	const float3 own = saturate(bare.Load(int3(id.xy, 0)).rgb), seen = shown.Load(int3(id.xy, 0)).rgb;
	const float3 changed = Change(own, map.Load(8)), curved = float3(Curve(0, changed.r), Curve(1, changed.g), Curve(2, changed.b));
	const float3 color = saturate(curved + Rest(curved)), off = abs(color - seen);
	const float most = max(off.r, max(off.g, off.b));
	const float2 slack = asfloat(map.Load2(0));
	bool same = most < slack.x;
	[branch] if (!same && most < slack.x + slack.y)
		same = most < slack.x + slack.y * Around(int2(id.xy), dot(own, float3(0.25, 0.5, 0.25)));
	matched[id.xy] = float4(same ? seen : color, 1.0);
}
)";

	enum Pass : uint32_t { kTake, kMatch };
	struct Source { const char* text; size_t length; const char* entry; };
	constexpr Source kPasses[] = {
		{ kHudlessColorsHlsl, sizeof(kHudlessColorsHlsl) - 1, "TakeCS" },
		{ kHudlessColorsHlsl, sizeof(kHudlessColorsHlsl) - 1, "MatchCS" },
	};

	constexpr D3D12_RESOURCE_STATES kInput = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;

	DXGI_FORMAT Typed(DXGI_FORMAT format) noexcept
	{
		return static_cast<DXGI_FORMAT>(OpticalD3d12Policy::HudPictureCopyFormat(static_cast<uint32_t>(format)));
	}

	void Transit(ID3D12GraphicsCommandList* list, ID3D12Resource* resource, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after) noexcept
	{
		D3D12_RESOURCE_BARRIER b{};
		b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
		b.Transition = { resource, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, before, after };
		list->ResourceBarrier(1u, &b);
	}

	ComPtr<ID3D12Resource> MakeBuffer(ID3D12Device* device, uint64_t bytes, D3D12_HEAP_TYPE type, D3D12_RESOURCE_STATES state,
		D3D12_RESOURCE_FLAGS flags = D3D12_RESOURCE_FLAG_NONE) noexcept
	{
		ComPtr<ID3D12Resource> buffer;
		D3D12_HEAP_PROPERTIES heap{};
		heap.Type = type;
		D3D12_RESOURCE_DESC desc{};
		desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
		desc.Width = bytes;
		desc.Height = desc.DepthOrArraySize = desc.MipLevels = 1u;
		desc.SampleDesc.Count = 1u;
		desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
		desc.Flags = flags;
		if (FAILED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, nullptr, IID_PPV_ARGS(&buffer))))
			return nullptr;
		return buffer;
	}

	// The GPU may still be using it
	template <class T>
	void LetGo(ComPtr<T>& object)
	{
		if (object)
			DeferredDestroy::Add(std::make_shared<ComPtr<T>>(std::move(object)));
		object.Reset();
	}

	std::mutex modsMutex;
	std::string mods; // ReShade's add-ons

	// The mods in the game that may change the frame after its picture without interface: ReShade's add-ons, which RenoDX is one of, and others for
	// the log alone
	void FindMods()
	{
		std::string addons, others;
		HMODULE modules[1024]{};
		DWORD bytes = 0u;
		if (EnumProcessModules(GetCurrentProcess(), modules, sizeof(modules), &bytes))
		{
			for (DWORD i = 0u; i < (std::min)(bytes / DWORD(sizeof(HMODULE)), DWORD(std::size(modules))); ++i)
			{
				wchar_t path[MAX_PATH]{};
				const DWORD length = GetModuleFileNameW(modules[i], path, MAX_PATH);
				if (length == 0u || length >= MAX_PATH)
					continue;
				std::string name, lower;
				for (const wchar_t c : std::filesystem::path(path).filename().wstring())
				{
					name += c < 128 ? static_cast<char>(c) : '?';
					lower += name.back() >= 'A' && name.back() <= 'Z' ? static_cast<char>(name.back() + 32) : name.back();
				}
				if (lower.ends_with(".addon64") || lower.ends_with(".addon"))
					addons += (addons.empty() ? "" : ", ") + name.substr(0u, name.rfind('.'));
				else if (lower.ends_with(".asi") || lower.starts_with("reshade"))
					others += (others.empty() ? "" : ", ") + name;
			}
		}
		const std::lock_guard lock(modsMutex);
		static std::string logged;
		if (const auto found = addons + "|" + others; found != logged)
		{
			logged = found;
			if (found.size() > 1u)
				Log::Info("Cleaner UI: mods in the game that may be why the picture without HUD isn't right, ReShade's add-ons: {}. Others: {}",
					addons.empty() ? "none" : addons, others.empty() ? "none" : others);
		}
		mods = std::move(addons);
	}
} // namespace

std::string HudlessMatch::Mods()
{
	const std::lock_guard lock(modsMutex);
	return mods;
}

void HudlessMatch::Reset(OpticalD3d12Policy::HudColorsLink* link) noexcept
{
	try
	{
		job_.reset();
		frames_.clear();
		LetGo(taken_);
		LetGo(back_);
		LetGo(words_);
		LetGo(otherWords_);
		for (auto& picture : pictures_)
			LetGo(picture);
		LetGo(heap_);
		for (auto& pipeline : pipelines_)
			LetGo(pipeline);
		LetGo(root_);
		device_.Reset();
	}
	catch (...)
	{
	}
	learning_ = matching_ = grown_ = unasked_ = hasOther_ = instead_ = false;
	width_ = height_ = 0u;
	frame_ = next_ = due_ = tryAt_ = 0u;
	failures_ = unseen_ = tries_ = worse_ = right_ = otherRight_ = 0u;
	if (link)
		link->Reset();
}

// again: it's still needed, and tried again by its own clock, in kAgain << later real frames. later: by default less and less often, but not if
// there was nothing to learn from, as in a menu or a loading screen, which takes little to find out, nor if the last map was right for long:
// that's what it may be now (v16)
void HudlessMatch::Stop(OpticalD3d12Policy::HudColorsLink& link, bool again, int32_t later)
{
	if (matching_ && frame_ - since_ >= kLong)
		failures_ = unseen_ = tries_ = 0u;
	learning_ = matching_ = grown_ = unasked_ = hasOther_ = instead_ = false;
	worse_ = right_ = otherRight_ = 0u;
	job_.reset();
	frames_.clear();
	LetGo(otherWords_);
	for (auto& picture : pictures_)
		LetGo(picture);
	if (again)
	{
		tryAt_ = frame_ + (uint64_t{ kAgain } << (later >= 0 ? static_cast<uint32_t>(later) : (std::min)(failures_, 3u)));
		if (later < 0 && std::has_single_bit(++failures_) && !link.Rough())
			FindMods();
	}
	link.Stopped(again);
}

void HudlessMatch::GiveUp(OpticalD3d12Policy::HudColorsLink& link, const char* what)
{
	Log::Warn("Cleaner UI: {} for the colors of the picture without HUD couldn't be created, so they aren't adapted", what);
	Stop(link, true);
	tryAt_ = UINT64_MAX;
}

bool HudlessMatch::EnsurePasses(ID3D12Device* device)
{
	if (heap_)
		return true;
	D3D12_DESCRIPTOR_RANGE ranges[2]{};
	ranges[0] = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 2u, 0u, 0u, 0u };
	ranges[1] = { D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1u, 0u, 0u, 2u };
	D3D12_ROOT_PARAMETER p[4]{};
	p[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
	p[0].Constants = { 0u, 0u, 7u };
	p[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
	p[1].DescriptorTable = { 2u, ranges };
	p[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
	p[2].Descriptor = { 2u, 0u };
	p[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
	p[3].Descriptor = { 1u, 0u };
	D3D12_ROOT_SIGNATURE_DESC rd{};
	rd.NumParameters = 4u;
	rd.pParameters = p;
	ComPtr<ID3DBlob> blob, error;
	if (FAILED(D3D12SerializeRootSignature(&rd, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &error)) ||
		FAILED(device->CreateRootSignature(0u, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(root_.ReleaseAndGetAddressOf()))))
		return false;
	for (uint32_t i = 0u; i < std::size(kPasses); ++i)
	{
		const auto& pass = kPasses[i];
		ComPtr<ID3DBlob> code;
		D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
		pd.pRootSignature = root_.Get();
		const auto hit = hud_shaders::FindPrecompiledHudShader(pass.text, pass.length, pass.entry, "cs_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL3);
		pd.CS = { hit.bytes, hit.size };
		if (!hit.bytes)
		{
			const auto compile = LoadSystemD3DCompile();
			if (!compile || FAILED(compile(pass.text, pass.length, "HudlessMatch.hlsl", nullptr, nullptr, pass.entry, "cs_5_0",
				D3DCOMPILE_OPTIMIZATION_LEVEL3, 0u, &code, &error)))
				return false;
			pd.CS = { code->GetBufferPointer(), code->GetBufferSize() };
		}
		if (FAILED(stack_room::ComputePipeline(device, &pd, IID_PPV_ARGS(pipelines_[i].ReleaseAndGetAddressOf()))))
			return false;
	}
	D3D12_DESCRIPTOR_HEAP_DESC hd{};
	hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
	hd.NumDescriptors = kSets * kViews;
	hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
	step_ = device->GetDescriptorHandleIncrementSize(hd.Type);
	return SUCCEEDED(device->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&heap_)));
}

bool HudlessMatch::Learn()
{
	auto started = std::make_shared<Job>();
	for (const auto& samples : frames_)
		started->samples.insert(started->samples.end(), samples.begin(), samples.end());
	try
	{
		PinThisModule();
		std::thread([started, mayHaveGrain = mayHaveGrain_] {
			SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
			try
			{
				started->map = HudlessColors::Learn(started->samples, mayHaveGrain);
			}
			catch (...)
			{
				started->map = {};
			}
			started->done.store(true, std::memory_order_release);
		}).detach();
	}
	catch (const std::system_error&)
	{
		return false;
	}
	job_ = std::move(started);
	worse_ = 0u;
	return true;
}

void HudlessMatch::Swap() noexcept
{
	std::swap(map_, other_);
	std::swap(words_, otherWords_);
	std::swap(right_, otherRight_);
}

// What the thread found. False: it's over, or put off
bool HudlessMatch::TakeLearnt(ID3D12Device* device, ID3D12GraphicsCommandList* list, OpticalD3d12Policy::HudColorsLink& link)
{
	const auto job = std::exchange(job_, nullptr);
	const auto& map = job->map;
	const bool tells = learning_ && (map.Known() ? ++told_ <= 20u : std::has_single_bit(++missed_)); // a menu may miss for minutes
	if (learning_ && (!map.Known() || map.Plain()))
	{
		if (tells)
			Log::Info("Cleaner UI: {}, {:.0f} % of the pixels ({} shades enough)", map.Known() ? "the colors of the picture without HUD are the frame's now" :
				"the picture without HUD isn't the frame with other colors", map.fits * 100.0f, map.varied ? "with" : "without");
		if (map.Known())
			link.TryAgain();
		const bool rough = link.Rough();
		Stop(link, !map.Known(), map.varied && !link.Another() ? -1 : 0);
		if (rough)
			tryAt_ = frame_ + kLong;
		return false;
	}
	if (learning_ && !map.over)
	{
		if (tells)
			Log::Info("Cleaner UI: the colors of the picture without HUD are learnt, but no HUD is seen over it. It's looked at again later");
		Stop(link, true, static_cast<int32_t>((std::min)(unseen_++ / 4u, 3u)));
		return false;
	}
	if (!map.Known())
		return true; // the one before stays
	constexpr uint64_t bytes = HudlessColors::Words * 4ull;
	auto upload = MakeBuffer(device, bytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
	auto words = MakeBuffer(device, bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
	const D3D12_RANGE nothing{};
	void* data = nullptr;
	if (!upload || !words || FAILED(upload->Map(0u, &nothing, &data)))
	{
		GiveUp(link, "a buffer");
		return false;
	}
	map.Pack(static_cast<uint32_t*>(data));
	upload->Unmap(0u, nullptr);
	Transit(list, words.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
	list->CopyBufferRegion(words.Get(), 0u, upload.Get(), 0u, bytes);
	Transit(list, words.Get(), D3D12_RESOURCE_STATE_COPY_DEST, kInput);
	LetGo(upload);
	// The one that was right for longer is kept: it's the scene's
	if (matching_ && instead_ && (!hasOther_ || right_ >= otherRight_))
	{
		Swap();
		hasOther_ = true;
	}
	LetGo(words_);
	words_ = std::move(words);
	map_ = map;
	right_ = 0u;
	if (tells)
		Log::Info("Cleaner UI: something changes the colors after the picture without HUD, by {:.1f} % in the mean. Learnt from {} pixels, {:.0f} % of them "
			"are as expected within {:.1f} %, and {:.0f} % of the detail around{}", map.moves * 100.0f, job->samples.size(), map.fits * 100.0f,
			map.slack * 100.0f, map.slackAround * 100.0f, map.grain ? ". There's a film grain over the frame" : "");
	if (learning_)
		since_ = frame_;
	learning_ = unasked_ = false;
	matching_ = true;
	link.TryAgain();
	return true;
}

void HudlessMatch::Dispatch(ID3D12Device* device, ID3D12GraphicsCommandList* list, uint32_t pass, ID3D12Resource* shown, ID3D12Resource* bare, ID3D12Resource* target,
	const uint32_t (&constants)[7], uint32_t x, uint32_t y)
{
	auto cpu = heap_->GetCPUDescriptorHandleForHeapStart();
	auto gpu = heap_->GetGPUDescriptorHandleForHeapStart();
	const uint32_t at = (sets_++ % kSets) * kViews;
	cpu.ptr += static_cast<SIZE_T>(at) * step_;
	gpu.ptr += static_cast<UINT64>(at) * step_;
	for (ID3D12Resource* picture : { shown, bare })
	{
		D3D12_SHADER_RESOURCE_VIEW_DESC read{};
		read.Format = Typed(picture->GetDesc().Format);
		read.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
		read.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
		read.Texture2D.MipLevels = 1u;
		device->CreateShaderResourceView(picture, &read, cpu);
		cpu.ptr += step_;
	}
	D3D12_UNORDERED_ACCESS_VIEW_DESC written{};
	written.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
	written.Format = pass == kMatch ? target->GetDesc().Format : DXGI_FORMAT_R8G8B8A8_UNORM; // the other one writes none
	device->CreateUnorderedAccessView(pass == kMatch ? target : nullptr, nullptr, &written, cpu);

	ID3D12DescriptorHeap* heaps[] = { heap_.Get() };
	list->SetDescriptorHeaps(1u, heaps);
	list->SetComputeRootSignature(root_.Get());
	list->SetPipelineState(pipelines_[pass].Get());
	list->SetComputeRoot32BitConstants(0u, 7u, constants, 0u);
	list->SetComputeRootDescriptorTable(1u, gpu);
	if (pass == kMatch)
		list->SetComputeRootShaderResourceView(2u, words_->GetGPUVirtualAddress());
	else
		list->SetComputeRootUnorderedAccessView(3u, target->GetGPUVirtualAddress());
	list->Dispatch(x, y, 1u);
}

Microsoft::WRL::ComPtr<ID3D12Resource> HudlessMatch::Record(ID3D12Device* device, ID3D12GraphicsCommandList* list, ID3D12Resource* shown, ID3D12Resource* bare,
	uint32_t width, uint32_t height, OpticalD3d12Policy::HudColorsLink& link, bool& recorded) noexcept
{
	using State = OpticalD3d12Policy::HudColorsLink::State;
	recorded = false;
	try
	{
		if (!device || !list || !shown || !bare || !width || !height)
			return nullptr;
		if (device_ && (device_.Get() != device || width_ != width || height_ != height))
			Reset(&link);
		// The option in the menu: one turned off takes back what was learnt with a grain, and one turned on may find what there was nothing to learn from
		const bool grain = Plugin::options.hudGrain.load(std::memory_order_relaxed);
		if (std::exchange(mayHaveGrain_, grain) != grain && (matching_ ? map_.grain : grain && link.Waits()))
			Reset(&link);
		const State told = link.Now();
		++frame_;
		if (matching_ && told == State::Refused)
		{
			Log::Info("Cleaner UI: the picture without HUD isn't right with the learnt colors either, so the game's own is used again");
			Stop(link, true);
		}
		if (learning_ && told == State::Own && !unasked_)
			Stop(link, false);
		// In use as it is, but not as good as it could be: a few times, since nothing is cleaned while the other one is looked at
		const bool rough = told == State::Own && link.Rough() && !link.Waits();
		if (!matching_ && !learning_ && frame_ >= tryAt_ && (told == State::Asked || link.Waits() || (rough && tries_ < kTries)))
		{
			learning_ = true;
			tries_ += rough ? 1u : 0u;
			unasked_ = told != State::Asked;
			next_ = frame_;
			due_ = 0u;
		}
		if (!Busy())
			return nullptr;

		device_ = device;
		width_ = width;
		height_ = height;
		if (!EnsurePasses(device))
		{
			heap_.Reset();
			GiveUp(link, "a shader");
			return nullptr;
		}
		if (!taken_ || !back_)
		{
			apart_ = 1u;
			while (uint64_t{ width / apart_ } * (height / apart_) > kPixels)
				++apart_;
			count_[0] = width / apart_;
			count_[1] = height / apart_;
			const uint64_t bytes = uint64_t{ count_[0] } * count_[1] * sizeof(HudlessColors::Sample);
			taken_ = MakeBuffer(device, bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
			back_ = MakeBuffer(device, bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
			if (!taken_ || !back_)
			{
				GiveUp(link, "a buffer");
				return nullptr;
			}
		}
		const size_t samples = size_t{ count_[0] } * count_[1];

		// What a frame gave, once the GPU is through with it
		if (due_ && frame_ >= due_)
		{
			due_ = 0u;
			const D3D12_RANGE read{ 0u, samples * sizeof(HudlessColors::Sample) }, nothing{};
			void* data = nullptr;
			if (SUCCEEDED(back_->Map(0u, &read, &data)))
			{
				const auto* of = static_cast<const HudlessColors::Sample*>(data);
				frames_.emplace_back(of, of + samples);
				back_->Unmap(0u, &nothing);
				if (frames_.size() > kKept)
					frames_.pop_front();
				if (matching_)
				{
					const bool right = Right(map_, frames_.back());
					worse_ = right ? 0u : worse_ + 1u;
					right_ += right ? 1u : 0u;
					if (worse_ != 0u && hasOther_ && Right(other_, frames_.back()))
					{
						Swap();
						worse_ = 0u;
					}
				}
			}
		}

		// Learnt from a few frames, then once from more, and again whenever the game shows colors that there weren't
		const bool rests = matching_ && link.Rests();
		const bool more = matching_ && ((!grown_ && worse_ == 0u && frames_.size() == kKept) || worse_ >= (rests ? kFirst : 2u));
		if (!job_ && (more || (learning_ && frames_.size() >= kFirst)))
		{
			grown_ = matching_;
			if (rests) // they're of other colors than the ones before
				while (frames_.size() > kFirst)
					frames_.pop_front();
			instead_ = worse_ > 1u;
			if (!Learn())
			{
				GiveUp(link, "a thread");
				return nullptr;
			}
		}
		if (job_ && job_->done.load(std::memory_order_acquire))
		{
			recorded = true;
			if (!TakeLearnt(device, list, link))
				return nullptr;
		}

		if (!due_ && frame_ >= next_ && !(learning_ && job_))
		{
			// Elsewhere each time, evenly
			const auto inside = [&](double by) { return static_cast<uint32_t>(std::fmod(static_cast<double>(frame_) * by, 1.0) * apart_); };
			const uint32_t constants[7] = { width, height, count_[0], count_[1], inside(0.7548776662), inside(0.5698402910), apart_ };
			Transit(list, taken_.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
			Dispatch(device, list, kTake, shown, bare, taken_.Get(), constants, (count_[0] + 7u) / 8u, (count_[1] + 7u) / 8u);
			Transit(list, taken_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
			list->CopyBufferRegion(back_.Get(), 0u, taken_.Get(), 0u, samples * sizeof(HudlessColors::Sample));
			Transit(list, taken_.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
			recorded = true;
			due_ = frame_ + kLatency;
			next_ = learning_ ? due_ : frame_ + (worse_ != 0u || rests ? kResting : kEvery);
		}
		if (!matching_)
			return nullptr;

		auto& picture = pictures_[made_++ % kPictures];
		const DXGI_FORMAT format = Typed(shown->GetDesc().Format); // the shown one's, for what is the same to be the very same
		if (!picture || picture->GetDesc().Format != format)
		{
			LetGo(picture);
			D3D12_HEAP_PROPERTIES heap{};
			heap.Type = D3D12_HEAP_TYPE_DEFAULT;
			D3D12_RESOURCE_DESC desc{};
			desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
			desc.Width = width;
			desc.Height = height;
			desc.DepthOrArraySize = desc.MipLevels = 1u;
			desc.Format = format;
			desc.SampleDesc.Count = 1u;
			desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
			D3D12_FEATURE_DATA_FORMAT_SUPPORT support{ format, D3D12_FORMAT_SUPPORT1_NONE, D3D12_FORMAT_SUPPORT2_NONE };
			if (FAILED(device->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &support, sizeof(support))) ||
				!(support.Support2 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE) ||
				FAILED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, kInput, nullptr, IID_PPV_ARGS(&picture))))
			{
				GiveUp(link, "an image");
				return nullptr;
			}
		}
		const uint32_t constants[7] = { width, height };
		Transit(list, picture.Get(), kInput, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
		Dispatch(device, list, kMatch, shown, bare, picture.Get(), constants, (width + 7u) / 8u, (height + 7u) / 8u);
		Transit(list, picture.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, kInput);
		if (map_.grain)
			HudTier::NoteHudGrain(GetTickCount64(), static_cast<int32_t>(map_.slack * 255.0f));
		recorded = true;
		return picture;
	}
	catch (...) // out of memory
	{
		learning_ = matching_ = unasked_ = false;
		tryAt_ = UINT64_MAX;
		link.Stopped(true);
		return nullptr;
	}
}
