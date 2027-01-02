// SPDX-License-Identifier: GPL-3.0-or-later
#include "OwnRr.h"
#include "KpuFilter.h"
#include "RrHost.h"
#include "RrMath.h"
#include "RrSizes.h"

#include "../Log.h"
#include "../StackRoom.h"
#include "../Util.h"
#include "../recording/Recording.h"

#include <wrl/client.h>

#include <cstring>
#include <iterator>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>

using Microsoft::WRL::ComPtr;

namespace own_rr
{
namespace
{
constexpr uint64_t kStillInUse = 3000u; // ms, after which the graphics card isn't at anything that has been let go
constexpr uint64_t kPause = 250u;       // ms without a picture, after which the last one says nothing of the next

// What all of a device's ray reconstructions share
struct Kit
{
	ComPtr<ID3D12Device> device;
	kpu::Programs programs;
	kpu::Weights weights;
	kpu::Pipelines pipelines;
	std::atomic<bool> broken{ false }; // the driver doesn't take the network's kernels
};
struct Feature;
struct Gone
{
	uint64_t at = 0u;
	std::shared_ptr<void> what;
};
// Never taken down: Direct3D may be gone by the time that a dll's own things are
struct All
{
	std::mutex mutex;
	Status status;
	std::shared_ptr<Kit> kit;
	std::vector<Gone> gone;
	std::vector<std::unique_ptr<Feature>> features;
};
All& all = *new All;

// The driver takes a while with the network's kernels, and the game goes on in the meantime
void MakeKernels(const std::shared_ptr<Kit> kit) noexcept
{
	try
	{
		for (uint32_t waves = 0; waves < kpu::kWaves; ++waves)
		{
			if (!(kit->pipelines.wanted.load(std::memory_order_acquire) >> waves & 1u))
				continue;
			const uint64_t from = GetTickCount64();
			std::string why;
			if (kit->pipelines.MakeKernels(kit->device.Get(), kit->programs, waves, why))
				Log::Info("Own ray reconstruction: the kernels in {} took the driver {} ms", kpu::WavesName(waves), GetTickCount64() - from);
			else
			{
				Log::Error("Own ray reconstruction: {}", why);
				if (waves == 0u)
					kit->broken = true;
			}
		}
	}
	catch (...)
	{
		kit->broken = true;
	}
}

bool Ready(ID3D12Device* device, std::string& why)
{
	if (all.kit && all.kit->device.Get() == device)
		return true;
	auto kit = std::make_shared<Kit>();
	kit->device = device;
	const auto folder = ThisModulePath().parent_path() / L"xefg_mfg_programs" / L"own_rr";
	kpu::Bytes file;
	if (!kit->programs.Load(folder, why) || (!kpu::ReadFile(folder / L"temporal.vkoidnw", file) && (why = "there is no temporal.vkoidnw", true)))
		return why += " in " + Log::PathToUtf8(folder), false;
	if (!kit->weights.Read(file, why))
		return false;
	const uint64_t from = GetTickCount64();
	if (!kit->pipelines.Make(device, kit->programs, why))
		return false;
	Log::Info("Own ray reconstruction: what goes before and after the network took the driver {} ms", GetTickCount64() - from);
	PinThisModule(); // the thread is in it
	std::thread(MakeKernels, kit).detach();
	all.kit = std::move(kit);
	return true;
}
bool Told(ID3D12Device* device)
{
	std::string why;
	if (Ready(device, why))
		return true;
	if (all.status.why != why)
		Log::Warn("Own ray reconstruction: {}", why);
	all.status.why = why;
	return false;
}

bool MatrixOf(const NGXParameter& p, const char* name, rr::Matrix& to) noexcept
{
	void* from = nullptr;
	if (p.Get(name, &from) != NGX_SUCCESS || !from)
		return false;
	to = rr::ToMatrix(static_cast<const float*>(from));
	return std::all_of(to.begin(), to.end(), [](double v) { return std::isfinite(v); }) && std::any_of(to.begin(), to.end(), [](double v) { return v != 0.0; });
}

// Ends what has been let go long enough
void CALLBACK TidyLater(PTP_CALLBACK_INSTANCE, void*, PTP_TIMER timer)
{
	try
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
	std::shared_ptr<Kit> kit;
	kpu::Filter filter;
	rr::Size said, out; // what the game draws by its own word when it made this, and the output
	rr::Room room;      // what the filter has room for
	bool lost = false;  // there was no video memory for more
	uint32_t flags = 0u;
	int hardwareDepth = -1, packedRoughness = -1; // -1: the game hasn't said
	uint64_t pictures = 0u, last = 0u;            // and when the last one was
	bool told = false;                            // the log what the game gives
	rr::Matrix view{};                            // of the picture before
	bool hasView = false, failed = false, ready = false, picked = false;
	float jitter[2]{};

	NGXResult Evaluate(ID3D12GraphicsCommandList* list, const NGXParameter& p);
	NGXResult Not(std::string why)
	{
		if (!failed)
			Log::Error("Own ray reconstruction: {}", why);
		failed = true;
		all.status.why = std::move(why);
		return NGX_FAIL;
	}
};

NGXResult Feature::Evaluate(ID3D12GraphicsCommandList* list, const NGXParameter& p)
{
	const auto size = [&](const char* name, uint32_t whole) { const uint32_t v = p.GetOr<uint32_t>(name, 0u); return v ? v : whole; };
	kpu::Filter::Game g;
	const rr::Size drawn{ size("DLSS.Render.Subrect.Dimensions.Width", said.width), size("DLSS.Render.Subrect.Dimensions.Height", said.height) };
	rr::Size taken;
	if (!rr::Take(drawn, out, taken))
		return Not(rr::TooLarge(drawn, out));
	g.width = taken.width;
	g.height = taken.height;

	const auto texture = [&](const char* name, const char* corner, uint32_t w, uint32_t h) {
		kpu::Filter::Part to;
		ID3D12Resource* const r = rr::Resource(p, name);
		if (!r)
			return to;
		const std::string base = std::string(corner ? corner : name) + ".Subrect.Base";
		to.x = p.GetOr<uint32_t>((base + ".X").c_str(), 0u);
		to.y = p.GetOr<uint32_t>((base + ".Y").c_str(), 0u);
		const D3D12_RESOURCE_DESC d = r->GetDesc();
		if (d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && d.SampleDesc.Count == 1u && uint64_t{ to.x } + w <= d.Width && uint64_t{ to.y } + h <= d.Height && to.x <= 0xFFFFu &&
			to.y <= 0xFFFFu)
		{
			to.of = r;
			to.as = rr::ReadAs(d.Format);
		}
		return to;
	};
	g.color = texture("Color", "DLSS.Input.Color", g.width, g.height);
	g.depth = texture("Depth", "DLSS.Input.Depth", g.width, g.height);
	g.normals = texture("GBuffer.Normals", "DLSS.Input.Normals", g.width, g.height);
	g.roughness = texture("GBuffer.Roughness", "DLSS.Input.Roughness", g.width, g.height);
	const auto either = [&](const char* name, const char* other) {
		const auto t = texture(name, nullptr, g.width, g.height);
		return t.of ? t : texture(other, name, g.width, g.height);
	};
	g.diffuse = either("DLSS.Input.DiffuseAlbedo", "GBuffer.DiffuseAlbedo");
	g.specular = either("DLSS.Input.SpecularAlbedo", "GBuffer.SpecularAlbedo");
	// In the size that is drawn, or in that of the output. A game that says the second and has no room for it means the first
	g.motionWidth = flags & 2u ? g.width : out.width;
	g.motionHeight = flags & 2u ? g.height : out.height;
	g.motion = texture("MotionVectors", "DLSS.Input.MV", g.motionWidth, g.motionHeight);
	if (!g.motion.of && !(flags & 2u))
		g.motion = texture("MotionVectors", "DLSS.Input.MV", g.motionWidth = g.width, g.motionHeight = g.height);
	kpu::Filter::Frame f;
	f.out = texture("Output", "DLSS.Output", out.width, out.height);
	if (!g.color.of || !g.depth.of || !g.motion.of || !f.out.of)
		return Not("a texture is missing, or has another size than the game said");
	if (!g.normals.of || !g.diffuse.of || !g.specular.of)
		return Not("the game doesn't give normals and albedos");
	if (!room.Takes(taken) && !lost)
	{
		const rr::Size had = room.has, is = room.Grow(taken, out);
		auto old = std::make_shared<std::vector<ComPtr<ID3D12Resource>>>();
		std::string why;
		lost = !filter.Grow(list, is.width, is.height, *old, why);
		LetGo(std::move(old));
		Log::Info("Own ray reconstruction: {}{}", rr::Larger(taken, had, is), lost ? ", but there is no video memory for it" : "");
	}
	if (lost)
		return Not("out of video memory for the larger pictures that the game draws now");

	const uint64_t now = GetTickCount64();
	f.width = g.width;
	f.height = g.height;
	f.reset = pictures == 0u || now - last > kPause || p.GetOr<uint32_t>("Reset", 0u) != 0u;
	last = now;
	const char* const jitters[2] = { "Jitter.Offset.X", "Jitter.Offset.Y" };
	const char* const scales[2] = { "MV.Scale.X", "MV.Scale.Y" };
	const uint32_t inside[2] = { g.width, g.height }, vectors[2] = { g.motionWidth, g.motionHeight };
	for (int i = 0; i < 2; ++i)
	{
		f.jitter[i] = rr::Finite(p.GetOr<float>(jitters[i], 0.0f), 0.0f);
		const float scale = rr::Finite(p.GetOr<float>(scales[i], 1.0f), 1.0f);
		g.motionScale[i] = (scale != 0.0f ? scale : 1.0f) * static_cast<float>(inside[i]) / static_cast<float>(vectors[i]);
		g.motionOffset[i] = (flags & 4u) && !f.reset ? f.jitter[i] - jitter[i] : 0.0f; // the vectors have the jitter in them
		jitter[i] = f.jitter[i];
	}
	g.exposure = rr::Finite(p.GetOr<float>("DLSS.Pre.Exposure", 1.0f), 1.0f);
	f.scale = g.exposure = g.exposure > 0.0f ? g.exposure : 1.0f;
	g.hardwareDepth = rr::HasHardwareDepth(g.depth.of, p.GetOr<int>("DLSS.Use.HW.Depth", hardwareDepth));
	g.inverted = (flags & 8u) != 0u;
	int packed = p.GetOr<int>("DLSS.Roughness.Mode", packedRoughness);
	if (packed < 0)
		packed = g.roughness.of ? 0 : 1;
	g.roughnessInNormals = packed == 1;
	if (g.roughnessInNormals)
		g.roughness = {};
	const auto unorm = [](DXGI_FORMAT format) {
		return format == DXGI_FORMAT_R8G8B8A8_UNORM || format == DXGI_FORMAT_B8G8R8A8_UNORM || format == DXGI_FORMAT_R10G10B10A2_UNORM || format == DXGI_FORMAT_R16G16B16A16_UNORM;
	};
	g.normalsUnorm = unorm(g.normals.as);

	rr::Matrix worldToView{}, viewToClip{}, viewToWorld{}, clipToView{};
	g.camera = MatrixOf(p, "ViewToClipMatrix", viewToClip) && rr::Invert(viewToClip, clipToView) && MatrixOf(p, "WorldToViewMatrix", worldToView) && rr::Invert(worldToView, viewToWorld);
	if (g.camera)
	{
		const rr::Matrix toPrevious = rr::Multiply(viewToWorld, hasView && !f.reset ? view : worldToView);
		g.side = rr::CameraOf(viewToClip, g.inverted).side;
		for (size_t i = 0; i < 16u; ++i)
			g.clipToView[i] = static_cast<float>(clipToView[i]);
		for (size_t i = 0; i < 4u; ++i)
			g.previousDepth[i] = static_cast<float>(toPrevious[i * 4u + 2u]);
	}
	view = worldToView;
	hasView = g.camera;

	const kpu::Pipelines& pipelines = kit->pipelines;
	const bool network = (pipelines.ready.load(std::memory_order_acquire) & 1u) != 0u;
	filter.Take(list, pipelines, g);
	if (network)
		filter.Run(list, pipelines, f);
	else
		filter.Plain(list, pipelines, f);
	++pictures;
	failed = false;

	Status& s = all.status;
	s.why = kit->broken ? "the driver doesn't take the network's kernels: the picture is only made larger" : "";
	s.width = f.width;
	s.height = f.height;
	s.outWidth = out.width;
	s.outHeight = out.height;
	s.megabytes = static_cast<uint32_t>(filter.Memory() >> 20);
	s.ms = filter.Milliseconds();
	s.ready = network;
	s.done += network;
	if (network && !std::exchange(ready, true))
		Log::Info("Own ray reconstruction: the network is at it, {} pictures after the start. The game gives {}", pictures, g.camera ? "its camera" : "no camera");
	if (filter.Chosen() >= 0 && !std::exchange(picked, true))
	{
		s.waves = kpu::WavesName(static_cast<uint32_t>(filter.Chosen()));
		Log::Info("Own ray reconstruction: {} are the fastest here ({:.2f} ms as the driver picks, {:.2f} of 32, {:.2f} of 64; 0: not tried)", s.waves, filter.Tried(0u), filter.Tried(1u),
			filter.Tried(2u));
	}
	return NGX_SUCCESS;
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
		made->flags = p.GetOr<uint32_t>("DLSS.Feature.Create.Flags", 0u);
		made->hardwareDepth = p.GetOr<int>("DLSS.Use.HW.Depth", -1);
		made->packedRoughness = p.GetOr<int>("DLSS.Roughness.Mode", -1);
		ComPtr<ID3D12Device> device;
		if (!rr::CanBe(said) ||
			FAILED(list->GetDevice(IID_PPV_ARGS(&device))))
			return NGX_FAIL_INVALID_PARAMETER;
		if (!Told(device.Get()))
			return NGX_FAIL_FEATURE_NOT_SUPPORTED;
		made->kit = all.kit;
		std::string why;
		if (!made->filter.Make(device.Get(), made->kit->weights, said.drawn.width, said.drawn.height, said.out.width, said.out.height, why))
		{
			(void)made->Not("it can't be made: " + why);
			return NGX_FAIL;
		}
		made->room.has = said.drawn;
		made->Id = AllocateSharedNGXHandleId();
		Log::Info("Own ray reconstruction: {}x{} to {}x{}{}, flags 0x{:X}, {} MB", said.drawn.width, said.drawn.height, said.out.width, said.out.height, said.turned ? rr::kTurned : "",
			made->flags, made->filter.Memory() >> 20);
		all.status = {};
		*handle = made.get();
		all.features.push_back(std::move(made));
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
			Log::Info("Own ray reconstruction: the game gives {}", rr::Given(*parameters, f.flags, f.hardwareDepth, f.packedRoughness));
		return f.Evaluate(list, *parameters);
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
		all.kit.reset(); // what is still in use holds it
	}
	for (NGXHandle* const handle : left)
		(void)ReleaseFeature(handle);
	return NGX_SUCCESS;
}
NGXResult Shutdown1(ID3D12Device*) { return Shutdown(); }
} // namespace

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
} // namespace own_rr
