// SPDX-License-Identifier: GPL-3.0-or-later
//
// What of NGX's inputs is what of the runtime's is after OpenRR's own plugin for OptiScaler (asi/src/rr_asi_main.cpp of OpenRR 0.2.3, Copyright (c) 2026
// OpenNR, GPL-3.0-or-later). The runtime puts its work onto the game's own command list. It isn't told when lists and allocators are reset, so it takes
// a recording for over by its age, as it does for each caller that doesn't.
#include "OpenRr.h"
#include "EvenLight.h"
#include "RrHost.h"
#include "RrSizes.h"
#include "StreamlineCamera.h"

#include "../Log.h"
#include "../StackRoom.h"
#include "../Util.h"
#include "../recording/Recording.h"

#include "../../third_party/openrr/opennr_rr_api.h"

#include <wrl/client.h>

#include <cstring>
#include <iterator>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>

using Microsoft::WRL::ComPtr;

namespace open_rr
{
namespace
{
constexpr uint64_t kStillInUse = 3000u; // ms, after which the graphics card isn't at anything that has been let go
constexpr uint64_t kPause = 250u;       // ms without a picture, after which the last one says nothing of the next

struct Feature;
struct Gone
{
	uint64_t at = 0u;
	std::shared_ptr<void> what;
};
// Never taken down: Direct3D may be gone by the time that a dll's own things are
// EvenLight.h's shaders for a device, made beside the game: AMD's compiler was seen to take more than a second with them
struct Light
{
	ComPtr<ID3D12Device> device;
	rr::EvenLight::Shaders shaders;
	std::string why;
	std::atomic<int> state{ 0 }; // 1: they are there, -1: they can't be made
};
struct All
{
	std::mutex mutex;
	std::shared_ptr<Light> light; // once it has been asked for
	Status status;
	std::wstring network; // the nvngx_dlssd.dll that the runtime takes
	std::vector<Gone> gone;
	std::vector<std::unique_ptr<Feature>> features;
};
All& all = *new All;

// ---- The runtime ----------------------------------------------------------------------------------------------------------------------------

struct Runtime
{
	OnrRrApi4 api{};
	decltype(&OnrRrSetFastMode) setMode = nullptr; // an older one has none

	const OnrRrApi& First() const noexcept { return api.v3.v2.v1; }
	// It stays loaded
	bool Load(std::string& why)
	{
		if (First().Create)
			return true;
		const auto path = rr::Find(L"OpenNrRrRuntime.dll");
		const HMODULE dll = path.empty() ? nullptr : LoadLibraryExW(path.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
		if (!dll)
			return why = path.empty() ? "OpenNrRrRuntime.dll isn't in the mod's folder rr" : "OpenNrRrRuntime.dll doesn't load", false;
		const auto get = reinterpret_cast<PFN_OnrRrGetApi>(reinterpret_cast<void*>(GetProcAddress(dll, "OnrRrGetApi")));
		OnrRrApi4 a{};
		const OnrRrApi& f = a.v3.v2.v1;
		if (!get || get(ONR_RR_ABI_VERSION_4, &a.v3.v2.v1) != ONR_RR_OK || !f.Check || !f.Create || !f.Destroy || !f.GetInfo || !f.GetLastError || !a.GetBackend || !a.Record)
			return why = "this OpenNrRrRuntime.dll is too old: this mod was written for OpenRR 0.2.3", false;
		setMode = reinterpret_cast<decltype(setMode)>(reinterpret_cast<void*>(GetProcAddress(dll, "OnrRrSetFastMode")));
		api = a;
		return true;
	}
	std::string Error() const
	{
		char text[512]{};
		First().GetLastError(text, sizeof(text));
		return text;
	}
};
Runtime runtime;

// Where games have it. The runtime only takes some versions, so the first one isn't always it
std::vector<std::filesystem::path> Networks()
{
	constexpr const wchar_t* kFile = L"nvngx_dlssd.dll";
	std::vector<std::filesystem::path> found;
	std::error_code error;
	const auto add = [&](const std::filesystem::path& p) {
		if (std::filesystem::is_regular_file(p, error) && std::find(found.begin(), found.end(), p) == found.end())
			found.push_back(p);
	};
	const auto folders = rr::PlayersFolders();
	for (const auto& folder : folders)
	{
		add(folder / L"opennr-rr" / kFile);
		add(folder / kFile);
		add(folder / L"streamline" / kFile);
	}
	wchar_t path[MAX_PATH]{};
	if (const HMODULE loaded = GetModuleHandleW(kFile); loaded && GetModuleFileNameW(loaded, path, MAX_PATH) - 1u < MAX_PATH - 1u)
		add(path);
	if (GetModuleFileNameW(nullptr, path, MAX_PATH) - 1u >= MAX_PATH - 1u)
		return found;
	const auto under = [&](const std::filesystem::path& root, int deep) {
		std::filesystem::recursive_directory_iterator i(root, std::filesystem::directory_options::skip_permission_denied, error), end;
		for (; !error && i != end; i.increment(error))
		{
			if (i.depth() >= deep)
				i.disable_recursion_pending();
			if (_wcsicmp(i->path().filename().c_str(), kFile) == 0)
				add(i->path());
		}
	};
	const auto game = std::filesystem::path(path).parent_path();
	under(game, 3);
	under(game.parent_path(), 3);
	// An Unreal Engine game's is in <game>\Plugins or Engine\Plugins, with <game>\Binaries\Win64 for the exe
	const auto project = game.parent_path().parent_path();
	under(project / L"Plugins", 9);
	under(project.parent_path() / L"Engine" / L"Plugins", 9);
	return found;
}

bool Ready(ID3D12Device* device, std::string& why)
{
	if (rr::EndedLast(rr::kTriedOpenRr))
		return why = rr::kEndedLast, false;
	if (!runtime.Load(why))
		return false;
	const LUID card = device->GetAdapterLuid();
	if (runtime.First().Check(&card, nullptr) != ONR_RR_OK)
		return why = "OpenRR doesn't take this graphics card: " + runtime.Error(), false;
	if (!all.network.empty())
		return true;
	why = "there is no nvngx_dlssd.dll in the game's folders: put one beside the mod";
	for (const auto& at : Networks())
	{
		if (runtime.First().Check(&card, at.c_str()) == ONR_RR_OK)
		{
			all.network = at.wstring();
			why.clear();
			Log::Info("OpenRR: the network of {}", Log::PathToUtf8(at));
			return true;
		}
		why = "OpenRR doesn't take the nvngx_dlssd.dll that was found: " + runtime.Error();
		Log::Info("OpenRR: not {}: {}", Log::PathToUtf8(at), runtime.Error());
	}
	return false;
}
bool Told(ID3D12Device* device)
{
	std::string why;
	if (Ready(device, why))
		return true;
	if (all.status.why != why)
		Log::Warn("OpenRR: {}", why);
	all.status.why = why;
	return false;
}

void MakeLight(const std::shared_ptr<Light> light) noexcept
{
	try
	{
		const uint64_t from = GetTickCount64();
		const bool made = light->shaders.Make(light->device.Get(), light->why);
		if (made)
			Log::Info("OpenRR: the shaders that even out the light took the driver {} ms", GetTickCount64() - from);
		light->state.store(made ? 1 : -1, std::memory_order_release);
	}
	catch (...)
	{
		light->state.store(-1, std::memory_order_release);
	}
}
// Begins with them if that hasn't been done for this device
const Light& LightOf(ID3D12Device* device)
{
	if (!all.light || all.light->device.Get() != device)
	{
		auto light = std::make_shared<Light>();
		light->device = device;
		PinThisModule(); // the thread is in it
		std::thread(MakeLight, light).detach();
		all.light = std::move(light);
	}
	return *all.light;
}

// Ends what has been let go long enough. Not under the mutex: it can wait for the runtime's own thread
void Tidy() noexcept
{
	std::vector<Gone> over;
	{
		const std::lock_guard lock(all.mutex);
		const uint64_t now = GetTickCount64();
		const auto from = std::partition(all.gone.begin(), all.gone.end(), [&](const Gone& g) { return now - g.at <= kStillInUse; });
		over.assign(std::make_move_iterator(from), std::make_move_iterator(all.gone.end()));
		all.gone.erase(from, all.gone.end());
	}
}
void CALLBACK TidyLater(PTP_CALLBACK_INSTANCE, void*, PTP_TIMER timer)
{
	try
	{
		Tidy();
	}
	catch (...)
	{
	}
	CloseThreadpoolTimer(timer);
}
// What the graphics card may still be at. Nothing may be asked of this any more by the time that it isn't, and it is much video memory
void LetGo(std::shared_ptr<void> what)
{
	all.gone.push_back({ GetTickCount64(), std::move(what) });
	PinThisModule();
	if (PTP_TIMER const timer = CreateThreadpoolTimer(&TidyLater, nullptr, nullptr))
	{
		ULARGE_INTEGER at;
		at.QuadPart = static_cast<ULONGLONG>(-static_cast<LONGLONG>((kStillInUse + 500u) * 10000u));
		FILETIME when{ at.LowPart, at.HighPart };
		SetThreadpoolTimer(timer, &when, 0u, 0u);
	}
}

// ---- One of the game's ray reconstructions --------------------------------------------------------------------------------------------------

struct Feature final : NGXHandle
{
	ComPtr<ID3D12Device> device;
	void* context = nullptr;
	rr::Size said, out; // what the game draws by its own word when it made this, and the output
	rr::Size most;      // that it has drawn. The runtime makes room for more by itself, from 0.2.3 on at least
	uint32_t flags = 0u;
	int hardwareDepth = -1, packedRoughness = -1; // -1: the game hasn't said
	int mode = -1;
	uint64_t pictures = 0u, last = 0u; // and when the last one was
	bool told = false; // the log what the game gives
	rr::CameraNews cameraNews;
	bool failed = false;
	std::unique_ptr<rr::EvenLight> even; // once it has been asked for
	rr::Room evenRoom;
	bool cantEven = false;

	~Feature()
	{
		if (context)
			runtime.First().Destroy(context);
	}
	NGXResult Evaluate(ID3D12GraphicsCommandList* list, const NGXParameter& p);
	void Even(ID3D12GraphicsCommandList* list, const NGXParameter& p, OnrRrFrame& f);
	void Look();
	NGXResult Not(std::string why)
	{
		if (!failed)
			Log::Error("OpenRR: {}", why);
		failed = true;
		all.status.why = std::move(why);
		return NGX_FAIL;
	}
};

NGXResult Feature::Evaluate(ID3D12GraphicsCommandList* list, const NGXParameter& p)
{
	const auto size = [&](const char* name, uint32_t whole) { const uint32_t v = p.GetOr<uint32_t>(name, 0u); return v ? v : whole; };
	OnrRrFrame f{};
	f.size = sizeof(f);
	const rr::Size drawn{ size("DLSS.Render.Subrect.Dimensions.Width", said.width), size("DLSS.Render.Subrect.Dimensions.Height", said.height) };
	rr::Size taken;
	if (!rr::Take(drawn, out, taken))
		return Not(rr::TooLarge(drawn, out));
	f.render_width = taken.width;
	f.render_height = taken.height;

	constexpr uint32_t kRead = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, kWrite = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
	const auto texture = [&](OnrRrTexture& to, const char* name, const char* corner, uint32_t w, uint32_t h, uint32_t state) {
		to = {};
		ID3D12Resource* const r = rr::Resource(p, name);
		if (!r)
			return;
		const std::string base = corner ? corner : name;
		to.x = p.GetOr<uint32_t>((base + ".Subrect.Base.X").c_str(), 0u);
		to.y = p.GetOr<uint32_t>((base + ".Subrect.Base.Y").c_str(), 0u);
		const D3D12_RESOURCE_DESC d = r->GetDesc();
		if (d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || d.SampleDesc.Count != 1u || uint64_t{ to.x } + w > d.Width || uint64_t{ to.y } + h > d.Height)
			to = {}; // none
		else
		{
			to.resource = r;
			to.state = state;
		}
	};
	struct { OnrRrTexture& to; const char *name, *corner; } const kInputs[] = {
		{ f.color, "Color", "DLSS.Input.Color" },
		{ f.depth, "Depth", "DLSS.Input.Depth" },
		{ f.motion, "MotionVectors", "DLSS.Input.MV" },
		{ f.normals, "GBuffer.Normals", "DLSS.Input.Normals" },
		{ f.roughness, "GBuffer.Roughness", "DLSS.Input.Roughness" },
		{ f.diffuse_albedo, "DLSS.Input.DiffuseAlbedo", nullptr },
		{ f.specular_albedo, "DLSS.Input.SpecularAlbedo", nullptr },
		{ f.specular_hit_distance, "DLSSD.SpecularHitDistance", nullptr },
		// What OpenRR's own plugin also gives unless told otherwise
		{ f.transparency_layer, "DLSSD.ColorBeforeParticles", "DLSS.TransparencyLayer" },
		{ f.disocclusion_mask, "DLSS.DisocclusionMask", nullptr },
		{ f.sss_guide, "DLSSD.ColorBeforeFog", "DLSS.Input.Color" },
	};
	for (const auto& i : kInputs)
		texture(i.to, i.name, i.corner, f.render_width, f.render_height, kRead);
	if (!f.transparency_layer.resource)
		texture(f.transparency_layer, "DLSS.TransparencyLayer", nullptr, f.render_width, f.render_height, kRead);
	if (!f.sss_guide.resource)
		texture(f.sss_guide, "DLSSD.ScreenSpaceSubsurfaceScatteringGuide", "DLSS.Input.Color", f.render_width, f.render_height, kRead);
	// Rain, sparks, textures that move: from -1, for what should be held longer, to 1. OpenRR's own plugin has it off as well unless told otherwise. A game
	// that has only the older mask, 0 to 1, means the same by it
	if (options.marked.load(std::memory_order_relaxed))
	{
		texture(f.responsivity_mask, "DLSSD.ResponsivityMask", nullptr, f.render_width, f.render_height, kRead);
		if (!f.responsivity_mask.resource)
			texture(f.responsivity_mask, "DLSS.Input.Bias.Current.Color.Mask", "DLSS.Input.Bias.Current.Color", f.render_width, f.render_height, kRead);
		if (f.responsivity_mask.resource && rr::IsWhole(static_cast<ID3D12Resource*>(f.responsivity_mask.resource)->GetDesc().Format))
			f.responsivity_mask = {};
	}
	texture(f.output, "Output", "DLSS.Output", out.width, out.height, kWrite);
	if (!f.color.resource || !f.depth.resource || !f.motion.resource || !f.output.resource)
		return Not("a texture is missing, or has another size than the game said");
	if (!(flags & 2u) && !(taken == out))
		if (const D3D12_RESOURCE_DESC d = static_cast<ID3D12Resource*>(f.motion.resource)->GetDesc(); d.Width >= out.width && d.Height >= out.height)
			return Not("the game's motion vectors have the output's size, and OpenRR takes them in the size that is drawn");
	if (taken.width > most.width || taken.height > most.height)
	{
		if (most == said)
			Log::Info("OpenRR: {}", rr::Larger(taken, said, taken));
		most = { (std::max)(most.width, taken.width), (std::max)(most.height, taken.height) };
	}
	f.disocclusion_mask_scale = 1.0f;

	f.jitter_x = rr::Finite(p.GetOr<float>("Jitter.Offset.X", 0.0f), 0.0f);
	f.jitter_y = rr::Finite(p.GetOr<float>("Jitter.Offset.Y", 0.0f), 0.0f);
	const auto scale = [&](const char* name) { const float v = rr::Finite(p.GetOr<float>(name, 1.0f), 1.0f); return v != 0.0f ? v : 1.0f; };
	f.mv_scale_x = scale("MV.Scale.X");
	f.mv_scale_y = scale("MV.Scale.Y");
	const rr::FoundCamera found = rr::CameraOfPicture(p, (flags & 8u) != 0u, f.render_width, f.render_height);
	if (const char* const news = cameraNews.Next(found))
		Log::Info("OpenRR: {}", news);
	for (size_t i = 0; i < 16u; ++i) // one that there isn't is all 0
	{
		f.world_to_view[i] = static_cast<float>(found.worldToView[i]);
		f.view_to_clip[i] = static_cast<float>(found.viewToClip[i]);
	}

	const uint64_t now = GetTickCount64();
	const bool anew = pictures == 0u || now - last > kPause || p.GetOr<uint32_t>("Reset", 0u) != 0u;
	last = now;
	int packed = p.GetOr<int>("DLSS.Roughness.Mode", packedRoughness);
	if (packed < 0)
		packed = f.roughness.resource ? 0 : 1;
	f.flags = (anew ? uint32_t{ ONR_RR_FRAME_RESET } : 0u) |
		(rr::HasHardwareDepth(static_cast<ID3D12Resource*>(f.depth.resource), p.GetOr<int>("DLSS.Use.HW.Depth", hardwareDepth)) ? uint32_t{ ONR_RR_FRAME_HW_DEPTH } : 0u) |
		(flags & 8u ? uint32_t{ ONR_RR_FRAME_DEPTH_INVERTED } : 0u) | (flags & 4u ? uint32_t{ ONR_RR_FRAME_MV_JITTERED } : 0u) |
		(packed == 1 ? uint32_t{ ONR_RR_FRAME_ROUGHNESS_PACKED } : 0u);
	if (const int skin = options.skin.load(std::memory_order_relaxed); skin != 0)
		f.flags |= skin == 1 ? uint32_t{ ONR_RR_FRAME_SSS_POSITIVE } : uint32_t{ ONR_RR_FRAME_SSS_CLAMP };

	if (const int wanted = std::clamp(options.mode.load(std::memory_order_relaxed), 0, 2); wanted != mode && runtime.setMode)
	{
		constexpr int32_t kModes[] = { 1, 2, 0 }; // New, Fast and Legacy, as the runtime counts them
		runtime.setMode(context, kModes[wanted]);
		mode = wanted;
	}
	// It can turn to Vulkan while it makes its kernels, and then needs the game's list cut in two, which isn't done here
	uint32_t backend = ONR_RR_BACKEND_D3D12;
	if (runtime.api.GetBackend(context, &backend) != ONR_RR_OK || backend != ONR_RR_BACKEND_D3D12)
	{
		OnrRrInfo info{};
		info.size = sizeof(info);
		(void)runtime.First().GetInfo(context, &info);
		info.backend_message[sizeof(info.backend_message) - 1] = 0;
		return Not(std::string("it doesn't run on the game's own Direct3D 12 here: ") + info.backend_message);
	}
	Even(list, p, f);
	void* job = nullptr;
	const int32_t r = runtime.api.Record(context, &f, list, ONR_RR_EDIT_OFF, nullptr, &job);
	if (r != ONR_RR_OK && r != ONR_RR_BUSY)
		return Not("a picture gave " + std::to_string(r) + ": " + runtime.Error());
	failed = false;
	if (r == ONR_RR_BUSY) // nothing was written: the game shows its last picture once more, which is no reason for it to give up on the feature
		return NGX_SUCCESS;
	Status& s = all.status;
	s.why.clear();
	s.width = f.render_width;
	s.height = f.render_height;
	s.outWidth = out.width;
	s.outHeight = out.height;
	if (pictures++ % 16u == 0u || !s.ready)
		Look();
	return NGX_SUCCESS;
}

// The picture with its light evened out in place of the game's (EvenLight.h)
void Feature::Even(ID3D12GraphicsCommandList* list, const NGXParameter& p, OnrRrFrame& f)
{
	if (!options.even.load(std::memory_order_relaxed) || !f.diffuse_albedo.resource || cantEven)
	{
		if (even)
			even->Forget();
		return;
	}
	const rr::Size drawn{ f.render_width, f.render_height };
	if (!even)
	{
		evenRoom.has = { (std::max)(said.width, drawn.width), (std::max)(said.height, drawn.height) };
		const Light& light = LightOf(device.Get());
		const int state = light.state.load(std::memory_order_acquire);
		if (state == 0)
			return; // the game's own picture until then
		std::string why = state < 0 ? light.why : "";
		auto made = std::make_unique<rr::EvenLight>();
		if (state < 0 || !made->Make(device.Get(), light.shaders, evenRoom.has.width, evenRoom.has.height, why))
		{
			cantEven = true;
			Log::Error("OpenRR: the light isn't evened out: {}", why);
			return;
		}
		even = std::move(made);
		Log::Info("OpenRR: the light is evened out before the network, {}x{}", evenRoom.has.width, evenRoom.has.height);
	}
	else if (!evenRoom.Takes(drawn))
	{
		const rr::Size is = evenRoom.Grow(drawn, out);
		auto old = std::make_shared<std::vector<ComPtr<ID3D12Resource>>>();
		std::string why;
		const bool grown = even->Grow(device.Get(), list, is.width, is.height, *old, why);
		LetGo(std::move(old));
		if (!grown)
		{
			cantEven = true;
			even.reset(); // all that it had has been let go
			Log::Error("OpenRR: the light isn't evened out any more: {}", why);
			return;
		}
	}
	const auto part = [](const OnrRrTexture& t) { return rr::EvenLight::Part{ static_cast<ID3D12Resource*>(t.resource), t.x, t.y }; };
	rr::EvenLight::Frame e;
	e.color = part(f.color);
	e.depth = part(f.depth);
	e.motion = part(f.motion);
	e.normals = part(f.normals);
	e.roughness = part(f.roughness);
	e.diffuse = part(f.diffuse_albedo);
	e.specular = part(f.specular_albedo);
	e.width = f.render_width;
	e.height = f.render_height;
	e.toPixels[0] = f.mv_scale_x;
	e.toPixels[1] = f.mv_scale_y;
	e.exposure = rr::Finite(p.GetOr<float>("DLSS.Pre.Exposure", 1.0f), 1.0f);
	e.anew = (f.flags & ONR_RR_FRAME_RESET) != 0u;
	e.hardwareDepth = (f.flags & ONR_RR_FRAME_HW_DEPTH) != 0u;
	e.inverted = (f.flags & ONR_RR_FRAME_DEPTH_INVERTED) != 0u;
	e.packedRoughness = (f.flags & ONR_RR_FRAME_ROUGHNESS_PACKED) != 0u;
	f.color.resource = even->Run(device.Get(), list, e);
	f.color.x = f.color.y = 0u;
	f.color.state = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
}

// What the runtime says of itself
void Feature::Look()
{
	OnrRrInfo info{};
	info.size = sizeof(info);
	if (runtime.First().GetInfo(context, &info) != ONR_RR_OK)
		return;
	info.message[sizeof(info.message) - 1] = 0;
	Status& s = all.status;
	const bool ready = info.state == ONR_RR_STATE_READY;
	if (ready && !s.ready)
		Log::Info("OpenRR: ready, {}x{} to {}x{}", s.width, s.height, out.width, out.height);
	else if (info.state == ONR_RR_STATE_FAILED && s.doing != info.message)
		Log::Error("OpenRR: {}", info.message);
	s.ready = ready;
	s.doing = info.message;
	s.ms = info.gpu_ms_average;
	s.done = info.frames;
}

// ---- NGX ------------------------------------------------------------------------------------------------------------------------------------

constexpr uint32_t kRayReconstruction = 13u;

NGXResult InitExt(unsigned long long, const wchar_t*, ID3D12Device* device, uint32_t, const void*)
{
	if (!device)
		return NGX_FAIL_INVALID_PARAMETER;
	try
	{
		const std::lock_guard lock(all.mutex);
		return Told(device) ? NGX_SUCCESS : NGX_FAIL_FEATURE_NOT_SUPPORTED;
	}
	catch (...)
	{
		return NGX_FAIL;
	}
}
NGXResult CreateHere(ID3D12GraphicsCommandList* list, uint32_t feature, NGXParameter* parameters, NGXHandle** handle)
{
	if (feature != kRayReconstruction)
		return NGX_FAIL_FEATURE_NOT_SUPPORTED;
	if (!list || !parameters || !handle)
		return NGX_FAIL_INVALID_PARAMETER;
	*handle = nullptr;
	try
	{
		const NGXParameter& p = *parameters;
		const std::lock_guard lock(all.mutex);
		auto made = std::make_unique<Feature>();
		const rr::Said said = rr::SizesOf(p);
		made->said = said.drawn;
		made->out = said.out;
		made->most = said.drawn;
		made->flags = p.GetOr<uint32_t>("DLSS.Feature.Create.Flags", 0u);
		made->hardwareDepth = p.GetOr<int>("DLSS.Use.HW.Depth", -1);
		made->packedRoughness = p.GetOr<int>("DLSS.Roughness.Mode", -1);
		if (!rr::CanBe(said) ||
			FAILED(list->GetDevice(IID_PPV_ARGS(&made->device))))
			return NGX_FAIL_INVALID_PARAMETER;
		if (!Told(made->device.Get()))
			return NGX_FAIL_FEATURE_NOT_SUPPORTED;
		rr::Trying trying(rr::kTriedOpenRr);
		if (options.even.load(std::memory_order_relaxed))
			(void)LightOf(made->device.Get());
		OnrRrCreateInfo info{};
		info.size = sizeof(info);
		info.mode = ONR_RR_MODE_FAST;
		info.d3d12_device = made->device.Get();
		info.max_render_width = said.drawn.width;
		info.max_render_height = said.drawn.height;
		info.output_width = said.out.width;
		info.output_height = said.out.height;
		info.dlssd_path = all.network.c_str();
		info.backend = ONR_RR_BACKEND_CHOICE_D3D12;
		if (const int32_t r = runtime.First().Create(&info, &made->context); r != ONR_RR_OK || !made->context)
		{
			made->context = nullptr;
			(void)made->Not("it can't be made (" + std::to_string(r) + "): " + runtime.Error());
			return NGX_FAIL;
		}
		made->Id = AllocateSharedNGXHandleId();
		Log::Info("OpenRR: {}x{} to {}x{}{}, flags 0x{:X}", said.drawn.width, said.drawn.height, said.out.width, said.out.height, said.turned ? rr::kTurned : "", made->flags);
		all.status = {};
		*handle = made.get();
		all.features.push_back(std::move(made));
		trying.made = true;
		return NGX_SUCCESS;
	}
	catch (...)
	{
		return NGX_FAIL;
	}
}
NGXResult CreateFeature(ID3D12GraphicsCommandList* list, uint32_t feature, NGXParameter* parameters, NGXHandle** handle)
{
	return stack_room::Do("ray reconstruction's start", [&] { return CreateHere(list, feature, parameters, handle); });
}
NGXResult EvaluateFeature(ID3D12GraphicsCommandList* list, const NGXHandle* handle, const NGXParameter* parameters, void*)
{
	if (!list || !parameters || !handle)
		return NGX_FAIL_INVALID_PARAMETER;
	try
	{
		const std::lock_guard lock(all.mutex);
		const auto it = std::find_if(all.features.begin(), all.features.end(), [&](const auto& f) { return f.get() == handle; });
		if (it == all.features.end())
			return NGX_FAIL_FEATURE_NOT_FOUND;
		Feature& f = **it;
		recording::EvaluateRayReconstruction(list, *parameters, { f.said.width, f.said.height, f.out.width, f.out.height, f.flags, f.hardwareDepth, f.packedRoughness });
		if (!std::exchange(f.told, true))
			Log::Info("OpenRR: the game gives {}", rr::Given(*parameters, f.flags, f.hardwareDepth, f.packedRoughness));
		const NGXResult r = f.Evaluate(list, *parameters);
		if (r == NGX_SUCCESS)
			rr::Trial().Ran(rr::kTriedOpenRr);
		return r;
	}
	catch (...)
	{
		return NGX_FAIL;
	}
}
NGXResult ReleaseFeature(NGXHandle* handle)
{
	try
	{
		const std::lock_guard lock(all.mutex);
		const auto it = std::find_if(all.features.begin(), all.features.end(), [&](const auto& f) { return f.get() == handle; });
		if (it == all.features.end())
			return NGX_SUCCESS;
		LetGo(std::shared_ptr<Feature>(std::move(*it)));
		all.features.erase(it);
		all.status = {};
		rr::Trial().End();
		return NGX_SUCCESS;
	}
	catch (...)
	{
		return NGX_FAIL;
	}
}
NGXResult Shutdown()
{
	std::vector<NGXHandle*> left;
	{
		const std::lock_guard lock(all.mutex);
		for (const auto& f : all.features)
			left.push_back(f.get());
	}
	for (NGXHandle* const handle : left)
		(void)ReleaseFeature(handle);
	return NGX_SUCCESS;
}
NGXResult Shutdown1(ID3D12Device*) { return Shutdown(); }
} // namespace

void TryAgain() noexcept { rr::Trial().Again(rr::kTriedOpenRr); }

Status GetStatus()
{
	const std::lock_guard lock(all.mutex);
	return all.status;
}

void* GetProc(void*, const char* name) noexcept
{
	struct { const char* name; void* is; } const kAll[] = {
		{ "NVSDK_NGX_D3D12_Init_Ext", reinterpret_cast<void*>(&InitExt) },
		{ "NVSDK_NGX_D3D12_CreateFeature", reinterpret_cast<void*>(&CreateFeature) },
		{ "NVSDK_NGX_D3D12_EvaluateFeature", reinterpret_cast<void*>(&EvaluateFeature) },
		{ "NVSDK_NGX_D3D12_ReleaseFeature", reinterpret_cast<void*>(&ReleaseFeature) },
		{ "NVSDK_NGX_D3D12_Shutdown", reinterpret_cast<void*>(&Shutdown) },
		{ "NVSDK_NGX_D3D12_Shutdown1", reinterpret_cast<void*>(&Shutdown1) },
	};
	for (const auto& f : kAll)
		if (name && std::strcmp(f.name, name) == 0)
			return f.is;
	return nullptr;
}
} // namespace open_rr
