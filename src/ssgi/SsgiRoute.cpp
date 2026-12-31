// SPDX-License-Identifier: GPL-3.0-or-later
#include "SsgiRoute.h"

#include "UnrealStatePolicy.h"

#include "../NGX.h"
#include "Ssgi.h"

#include <Windows.h>

#include <MinHook.h>

#include <cmath>
#include <cstdlib>
#include <cwchar>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

namespace xemfg_ssgi::route
{
namespace
{
using Create = NGXResult(__cdecl*)(ID3D12GraphicsCommandList*, uint32_t feature, NGXParameter*, NGXHandle**);
using Evaluate = NGXResult(__cdecl*)(ID3D12GraphicsCommandList*, const NGXHandle*, NGXParameter*, void*);
using Release = NGXResult(__cdecl*)(NGXHandle*);

constexpr uint32_t kSuperSampling = 1u;
constexpr uint32_t kHdr = 1u, kMotionLowRes = 2u, kInverted = 8u; // DLSS.Feature.Create.Flags
constexpr uint32_t kMade = 12u; // for one upscaler of the game's: each time takes a while and a lot of memory
constexpr uint64_t kInFlight = 32u; // calls until the graphics card can't be at something any more

struct Feature
{
	uint32_t flags = 0u, width = 0u, height = 0u, outWidth = 0u, outHeight = 0u;
	std::unique_ptr<Ssgi> lamp;
	uint64_t last = 0u; // the call that it gave light in last
	uint32_t made = 0u; // lamps
};

struct All
{
	std::mutex mutex; // the rest. Never held in a call to OptiScaler
	std::unordered_map<uint32_t, Feature> features; // by the handle's id
	std::vector<std::pair<std::unique_ptr<Ssgi>, uint64_t>> retired; // and the call from which on they aren't needed
	uint64_t calls = 0u;
	State state;
	LogFn log = nullptr;
	std::string said;

	void Retire(std::unique_ptr<Ssgi> lamp)
	{
		if (lamp)
			retired.emplace_back(std::move(lamp), calls + kInFlight);
	}
};
// Never taken down: the game's lists may still be on their way when it ends
All& The()
{
	static All* const all = new All;
	return *all;
}
std::atomic<Create> gCreate{ nullptr };
std::atomic<Evaluate> gEvaluate{ nullptr };
std::atomic<Release> gRelease{ nullptr };
std::atomic<float> gFov{ 0.0f };
thread_local bool tInside = false;

// With the mutex held
void Why(All& all, std::string why)
{
	all.state.why = std::move(why);
	if (all.state.why == all.said)
		return;
	all.said = all.state.why;
	if (all.log && !all.said.empty())
		all.log(true, "Light and reflections: " + all.said);
}

// The game's own program, empty where Windows doesn't say
std::wstring_view Program() noexcept
{
	static wchar_t path[1024]{};
	static const DWORD length = GetModuleFileNameW(nullptr, path, static_cast<DWORD>(std::size(path)));
	return length < std::size(path) ? std::wstring_view(path, length) : std::wstring_view();
}

ID3D12Resource* Resource(const NGXParameter& p, const char* name) noexcept
{
	ID3D12Resource* r = nullptr;
	if (p.Get(name, &r) == NGX_SUCCESS && r)
		return r;
	void* any = nullptr; // some games hand it over as this
	return p.Get(name, &any) == NGX_SUCCESS ? static_cast<ID3D12Resource*>(any) : nullptr;
}
float Number(const NGXParameter& p, const char* name, float otherwise) noexcept
{
	const float v = p.GetOr<float>(name, otherwise);
	return std::isfinite(v) ? v : otherwise;
}

void Turn(ID3D12GraphicsCommandList* list, ID3D12Resource* resource, D3D12_RESOURCE_STATES from, D3D12_RESOURCE_STATES to) noexcept
{
	if (from == to)
		return;
	D3D12_RESOURCE_BARRIER b{};
	b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
	b.Transition = { resource, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, from, to };
	list->ResourceBarrier(1, &b);
}

// The picture with the light, or null. state: what the game's is in. With the mutex held
ID3D12Resource* Light(All& all, ID3D12GraphicsCommandList* list, const NGXHandle& handle, const NGXParameter& p, const Choice& c, D3D12_RESOURCE_STATES& state)
{
	const uint64_t call = ++all.calls;
	static const bool keep = std::getenv("KEEP") != nullptr; // trial
	if (!keep)
		std::erase_if(all.retired, [call](const auto& r) { return call >= r.second; });
	const auto known = all.features.find(handle.Id);
	if (known == all.features.end())
		return nullptr;
	Feature& f = known->second;

	Inputs in;
	in.list = list;
	in.color = Resource(p, "Color");
	in.depth = Resource(p, "Depth");
	in.motion = Resource(p, "MotionVectors");
	if (!in.color || !in.depth || !in.motion)
	{
		Why(all, "the game doesn't hand over its picture, depth and motion vectors");
		return nullptr;
	}
	for (const char* const base : { "DLSS.Input.Color.Subrect.Base.X", "DLSS.Input.Color.Subrect.Base.Y", "DLSS.Input.Depth.Subrect.Base.X", "DLSS.Input.Depth.Subrect.Base.Y",
			 "DLSS.Input.MV.Subrect.Base.X", "DLSS.Input.MV.Subrect.Base.Y" })
		if (p.GetOr<uint32_t>(base, 0u) != 0u)
		{
			Why(all, "the game's picture doesn't begin at its texture's corner");
			return nullptr;
		}
	in.width = p.GetOr<uint32_t>("DLSS.Render.Subrect.Dimensions.Width", 0u);
	in.height = p.GetOr<uint32_t>("DLSS.Render.Subrect.Dimensions.Height", 0u);
	if (in.width == 0u || in.height == 0u)
	{
		in.width = f.width;
		in.height = f.height;
	}
	if (in.width < Ssgi::kLeast || in.height < Ssgi::kLeast)
		return nullptr;
	const bool low = (f.flags & kMotionLowRes) != 0u;
	in.motionWidth = low || f.outWidth == 0u ? in.width : f.outWidth;
	in.motionHeight = low || f.outHeight == 0u ? in.height : f.outHeight;
	in.motionScaleX = Number(p, "MV.Scale.X", 1.0f) * static_cast<float>(in.width) / static_cast<float>(in.motionWidth);
	in.motionScaleY = Number(p, "MV.Scale.Y", 1.0f) * static_cast<float>(in.height) / static_cast<float>(in.motionHeight);
	in.inverted = (f.flags & kInverted) != 0u;
	in.linear = (f.flags & kHdr) != 0u;
	in.restart = p.GetOr<int>("Reset", 0) != 0 || f.last == 0u || call - f.last > 16u; // calls for other pictures may be between them
	// OptiScaler has these from a game that calls FSR
	in.nearPlane = Number(p, "FSR.cameraNear", 0.0f);
	in.farPlane = Number(p, "FSR.cameraFar", 0.0f);
	if (in.nearPlane > in.farPlane)
		std::swap(in.nearPlane, in.farPlane);
	const float fov = Number(p, "FSR.cameraFovAngleVertical", 0.0f);
	in.verticalFov = fov > 0.0f ? fov : gFov.load(std::memory_order_relaxed);

	// Unreal's plugins leave the picture as a target and the motion vectors as something that is written, but for a few games, which OptiScaler
	// goes by as well. Asked for in the menu, it's so in any game
	const int as = states.load(std::memory_order_relaxed);
	const std::wstring_view program = as == 0 ? Program() : std::wstring_view();
	const bool unreal = as == 2 || (as == 0 && UnrealStatePolicy::IsUnrealExecutable(program));
	const auto stateOf = [&](ID3D12Resource* of, bool isMotion) {
		return unreal ? static_cast<D3D12_RESOURCE_STATES>(UnrealStatePolicy::InferInputState(program, static_cast<uint32_t>(of->GetDesc().Flags), isMotion)) :
			D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
	};
	in.colorState = stateOf(in.color, false);
	in.motionState = stateOf(in.motion, true);
	in.depthState = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
	all.state.unreal = unreal;

	if (f.lamp && !f.lamp->Fits(in))
		all.Retire(std::move(f.lamp));
	if (!f.lamp)
	{
		if (f.made >= kMade)
		{
			Why(all, "the game has its picture in ever new textures, or it can't be made for them");
			return nullptr;
		}
		++f.made;
		Microsoft::WRL::ComPtr<ID3D12Device> device;
		std::string why = "the command list has no device";
		if (SUCCEEDED(list->GetDevice(IID_PPV_ARGS(&device))))
			f.lamp = Ssgi::Make(device.Get(), in, why);
		if (!f.lamp)
		{
			f.made = kMade;
			Why(all, why);
			return nullptr;
		}
		if (all.log)
			all.log(false, "Light and reflections: " + std::to_string(in.width) + "x" + std::to_string(in.height) + (in.linear ? ", HDR" : "") +
				(unreal ? ", an Unreal game" : "") + (in.verticalFov > 0.0f ? "" : ", for a field of view of 60 degrees"));
	}
	ID3D12Resource* const lit = f.lamp->Record(in, c.AsSettings());
	if (!lit)
	{
		Why(all, "the game's depth or motion vectors aren't ones that can be read");
		return nullptr;
	}
	all.state.why.clear();
	all.said.clear();
	all.state.width = in.width;
	all.state.height = in.height;
	++all.state.pictures;
	f.last = call;
	state = in.colorState;
	return lit;
}

// With the mutex held
void Forget(All& all, uint32_t id)
{
	const auto it = all.features.find(id);
	if (it == all.features.end())
		return;
	all.Retire(std::move(it->second.lamp));
	all.features.erase(it);
}

NGXResult __cdecl OnCreate(ID3D12GraphicsCommandList* list, uint32_t feature, NGXParameter* p, NGXHandle** handle)
{
	Feature f;
	if (p && feature == kSuperSampling)
	{
		f.flags = p->GetOr<uint32_t>("DLSS.Feature.Create.Flags", 0u);
		f.width = p->GetOr<uint32_t>("Width", 0u);
		f.height = p->GetOr<uint32_t>("Height", 0u);
		f.outWidth = p->GetOr<uint32_t>("OutWidth", 0u);
		f.outHeight = p->GetOr<uint32_t>("OutHeight", 0u);
	}
	const NGXResult result = gCreate.load(std::memory_order_acquire)(list, feature, p, handle);
	if (result == NGX_SUCCESS && handle && *handle)
		try
		{
			All& all = The();
			const std::scoped_lock lock(all.mutex);
			Forget(all, (*handle)->Id);
			if (feature == kSuperSampling)
				all.features.emplace((*handle)->Id, std::move(f));
		}
		catch (...)
		{
		}
	return result;
}

NGXResult __cdecl OnRelease(NGXHandle* handle)
{
	const uint32_t id = handle ? handle->Id : 0u;
	const NGXResult result = gRelease.load(std::memory_order_acquire)(handle);
	if (handle && result == NGX_SUCCESS)
		try
		{
			All& all = The();
			const std::scoped_lock lock(all.mutex);
			Forget(all, id);
		}
		catch (...)
		{
		}
	return result;
}

NGXResult __cdecl OnEvaluate(ID3D12GraphicsCommandList* list, const NGXHandle* handle, NGXParameter* p, void* progress)
{
	const Evaluate next = gEvaluate.load(std::memory_order_acquire);
	const Choice c = Choice::Unpack(choice.load(std::memory_order_relaxed));
	if (!c.Any() || tInside || !list || !handle || !p)
		return next(list, handle, p, progress);
	ID3D12Resource *lit = nullptr, *const given = Resource(*p, "Color");
	D3D12_RESOURCE_STATES state = Ssgi::kState;
	try
	{
		All& all = The();
		const std::scoped_lock lock(all.mutex);
		lit = Light(all, list, *handle, *p, c, state);
	}
	catch (...)
	{
		lit = nullptr;
	}
	if (!lit)
		return next(list, handle, p, progress);
	// OptiScaler and the upscaler find it as they'd find the game's, and leave it so
	Turn(list, lit, Ssgi::kState, state);
	p->Set("Color", lit);
	tInside = true;
	const NGXResult result = next(list, handle, p, progress);
	tInside = false;
	p->Set("Color", given); // it's the game's own list of parameters
	Turn(list, lit, state, Ssgi::kState);
	return result;
}

template <class Fn>
bool Hook(HMODULE module, const char* name, Fn detour, std::atomic<Fn>& original) noexcept
{
	void* const target = reinterpret_cast<void*>(GetProcAddress(module, name));
	void* trampoline = nullptr;
	if (!target || MH_CreateHook(target, reinterpret_cast<void*>(detour), &trampoline) != MH_OK || !trampoline)
		return false;
	original.store(reinterpret_cast<Fn>(trampoline), std::memory_order_release); // before the first call can come through it
	return MH_EnableHook(target) == MH_OK;
}
} // namespace

bool Start(const void* inOptiScaler, LogFn log) noexcept
{
	static std::once_flag once;
	try
	{
		std::call_once(once, [&] {
			All& all = The();
			HMODULE module = nullptr;
			const MH_STATUS start = MH_Initialize();
			// Evaluations and releases first: a feature that is created from here on has them
			const bool ok = inOptiScaler && (start == MH_OK || start == MH_ERROR_ALREADY_INITIALIZED) &&
				GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN, static_cast<LPCWSTR>(inOptiScaler), &module) &&
				Hook<Evaluate>(module, "NVSDK_NGX_D3D12_EvaluateFeature", &OnEvaluate, gEvaluate) &&
				Hook<Release>(module, "NVSDK_NGX_D3D12_ReleaseFeature", &OnRelease, gRelease) && Hook<Create>(module, "NVSDK_NGX_D3D12_CreateFeature", &OnCreate, gCreate);
			const std::scoped_lock lock(all.mutex);
			all.log = log;
			all.state.followed = ok;
			if (!ok)
				Why(all, "OptiScaler's calls can't be followed");
			else if (log)
				log(false, "Light and reflections: OptiScaler's calls are followed");
		});
		All& all = The();
		const std::scoped_lock lock(all.mutex);
		return all.state.followed;
	}
	catch (...)
	{
		return false;
	}
}

void TellFov(float radians) noexcept
{
	if (radians > 0.1f && radians < 3.0f)
		gFov.store(radians, std::memory_order_relaxed);
}

State Read()
{
	All& all = The();
	const std::scoped_lock lock(all.mutex);
	return all.state;
}

} // namespace xemfg_ssgi::route
