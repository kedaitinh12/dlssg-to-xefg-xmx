// SPDX-License-Identifier: GPL-3.0-or-later
//
// OpenRR in a Vulkan game (src/rr/OpenRrVk.cpp), asked for as OptiScaler does, on a software renderer with Vulkan's validation, whose errors count. amd.cpp
// stands in for OpenRR's runtime and copies the picture: what is looked at is what it is given, what becomes of the game's device, and when it is told that
// the graphics card is done.
//
//   ray_reconstruction_vulkan <the mod's dll> [alone|early], with OpenNrRrRuntime.dll beside it, built from amd.cpp with END_TO_END_VULKAN
//   alone: the game has taken the only queue, as on this renderer, and the runtime gets none
//   early: OptiScaler starts the plugin after the game has made its device. The mod's early loader was there, and OptiScaler.ini says that OpenRR is on

#include "amd.h"
#include "host.h"
#include "vulkan.h"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace
{
constexpr uint32_t kW = 96u, kH = 54u, kOutW = 144u, kOutH = 81u;
int failures = 0;

void Expect(bool ok, const char* what)
{
	std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what);
	std::fflush(stdout);
	failures += !ok;
}

// Whether the mod's tab says this
bool MenuSays(const char* text)
{
	for (int i = 0; i < 2; ++i) // the first time opens what is folded up
	{
		gPlugin.shown.clear();
		gPlugin.beside = false;
		if (gPlugin.draw) gPlugin.draw(gPlugin.user);
	}
	bool is = false;
	for (const std::string& line : gPlugin.shown) is = is || line.find(text) != std::string::npos;
	if (!is)
		for (const std::string& line : gPlugin.shown)
			if (line.find("RR") != std::string::npos || line.find("Off: ") != std::string::npos) std::printf("  the menu: %s\n", line.c_str());
	return is;
}
bool LogSays(const std::filesystem::path& folder, const char* text)
{
	std::error_code error;
	for (const auto& entry : std::filesystem::directory_iterator(folder, error))
	{
		if (entry.path().extension() != ".log") continue;
		std::ifstream f(entry.path());
		for (std::string line; std::getline(f, line);)
			if (line.find(text) != std::string::npos) return std::printf("  the log: %s\n", line.c_str()), true;
	}
	return false;
}

using Start = NGXResult (*)(unsigned long long, const wchar_t*, void*, void*, void*, void*, void*, uint32_t, const void*);
using Create = NGXResult (*)(void*, void*, uint32_t, NGXParameter*, NGXHandle**);
using Evaluate = NGXResult (*)(void*, const NGXHandle*, const NGXParameter*, void*);
using Release = NGXResult (*)(NGXHandle*);

struct Functions
{
	Start start = nullptr;
	Create create = nullptr;
	Evaluate evaluate = nullptr;
	Release release = nullptr;
};

// shift: where the inputs' part of their textures begins, and the output's
NGXHandle* Scene(Vulkan& gpu, const Functions& ngx, const SeenOpenRr& seen, SeenOpenRrVk& vk, uint32_t shift, bool packedRoughness)
{
	std::printf("%s\n", shift ? "Parts of larger textures, roughness beside the normals" : "As most games have it");
	Parameters p;
	p.Set("Width", kW);
	p.Set("Height", kH);
	p.Set("OutWidth", kOutW);
	p.Set("OutHeight", kOutH);
	p.Set("DLSS.Feature.Create.Flags", 1 | 2 | 8 | 64);
	p.Set("DLSS.Use.HW.Depth", 1);
	p.Set("DLSS.Roughness.Mode", packedRoughness ? 1 : 0);
	NGXHandle* feature = nullptr;
	const uint32_t madeBefore = seen.made;
	gpu.Begin();
	const NGXResult made = ngx.create(gpu.Device(), gpu.List(), 13u, &p, &feature);
	gpu.Run();
	gpu.Wait();
	Expect(made == NGX_SUCCESS && feature && seen.made == madeBefore + 1u, "CreateFeature1");
	if (!feature) return nullptr;
	Expect(seen.create.max_render_width == kW && seen.create.max_render_height == kH && seen.create.output_width == kOutW && seen.create.output_height == kOutH, "the sizes that it is made for");
	Expect(!seen.create.d3d12_device && vk.given.size == sizeof(vk.given) && vk.given.api_version >= VK_API_VERSION_1_3 && vk.given.instance == gpu.Instance() &&
			vk.given.physical_device == gpu.Physical() && vk.given.device == gpu.Device() && vk.given.queue_family == 0u && vk.given.queue_index == 0u, "the game's own device is given");

	const uint32_t w = kW + shift, h = kH + shift;
	const uint32_t color = gpu.Texture(w, h, Kind::Picture, false), depth = gpu.Texture(w, h, Kind::Depth, false), motion = gpu.Texture(w, h, Kind::Motion, false),
		normals = gpu.Texture(w, h, Kind::Picture, false), diffuse = gpu.Texture(w, h, Kind::Picture, false), specular = gpu.Texture(w, h, Kind::Picture, false),
		output = gpu.Texture(kOutW + shift, kOutH + shift, Kind::Output, false);
	const uint32_t inputs[] = { color, depth, motion, normals, diffuse, specular };
	struct { const char *name, *corner; uint32_t texture; } const given[] = {
		{ "Color", "DLSS.Input.Color", color }, { "Depth", "DLSS.Input.Depth", depth }, { "MotionVectors", "DLSS.Input.MV", motion }, { "GBuffer.Normals", "DLSS.Input.Normals", normals },
		{ "DLSS.Input.DiffuseAlbedo", "DLSS.Input.DiffuseAlbedo", diffuse }, { "DLSS.Input.SpecularAlbedo", "DLSS.Input.SpecularAlbedo", specular }, { "Output", "DLSS.Output", output },
	};
	for (const auto& g : given)
	{
		gpu.Give(p, g.name, g.texture);
		p.Set((std::string(g.corner) + ".Subrect.Base.X").c_str(), shift);
		p.Set((std::string(g.corner) + ".Subrect.Base.Y").c_str(), shift);
	}
	p.Set("DLSS.Render.Subrect.Dimensions.Width", kW);
	p.Set("DLSS.Render.Subrect.Dimensions.Height", kH);
	p.Set("MV.Scale.X", -2.0f);
	p.Set("MV.Scale.Y", 3.0f);

	std::vector<uint32_t> picture(size_t(w) * h);
	const std::vector<uint32_t> nothing(size_t(w) * h), black(size_t(kOutW + shift) * (kOutH + shift));
	const auto fill = [&](uint32_t frame) {
		for (size_t i = 0u; i < picture.size(); ++i) picture[i] = static_cast<uint32_t>(i * 2654435761u + frame * 977u) | 3u << 30;
	};
	bool same = true, went = true, told = true, overInTime = true;
	constexpr uint32_t kPictures = 24u;
	const uint32_t recordedBefore = vk.recorded;
	gpu.Begin();
	for (const uint32_t t : inputs) gpu.Upload(t, nothing.data());
	gpu.Upload(output, black.data());
	gpu.Run();
	gpu.Wait();
	// Up to three pictures at once on the graphics card, each in a command buffer of its own, as games have it
	for (uint32_t i = 0u; i < kPictures;)
	{
		const uint32_t together = i % 4u + 1u > 3u ? 3u : i % 4u + 1u;
		for (uint32_t j = 0u; j < together && i < kPictures; ++j, ++i)
		{
			fill(i);
			gpu.Begin();
			gpu.Upload(color, picture.data());
			for (const uint32_t t : inputs) gpu.Turn(t, true);
			p.Set("Reset", i == 0u ? 1u : 0u);
			went = went && ngx.evaluate(gpu.List(), feature, &p, nullptr) == NGX_SUCCESS;
			for (const uint32_t t : inputs) gpu.Turn(t, false);
			gpu.Run();
		}
		gpu.Wait();
		const OnrRrFrame& f = vk.frame;
		const auto at = [shift](const OnrRrTexture& t, uint32_t layout) { return t.resource && t.state == layout && t.x == shift && t.y == shift; };
		const uint32_t wanted = ONR_RR_FRAME_HW_DEPTH | ONR_RR_FRAME_DEPTH_INVERTED | (packedRoughness ? ONR_RR_FRAME_ROUGHNESS_PACKED : 0);
		told = told && at(f.color, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) && at(f.depth, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) && at(f.motion, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) &&
			at(f.normals, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) && at(f.diffuse_albedo, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) &&
			at(f.specular_albedo, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) && at(f.output, VK_IMAGE_LAYOUT_GENERAL) && !f.roughness.resource &&
			f.render_width == kW && f.render_height == kH && f.mv_scale_x == -2.0f && f.mv_scale_y == 3.0f && (f.flags & ~uint32_t{ ONR_RR_FRAME_RESET }) == wanted;
		const std::vector<uint32_t> shown = gpu.Read(output);
		for (uint32_t y = 0u; y < kH; ++y)
			same = same && std::memcmp(&shown[size_t(y + shift) * (kOutW + shift) + shift], &picture[size_t(y + shift) * w + shift], kW * 4u) == 0;
		// What the graphics card is done with is told of a few pictures later
		overInTime = overInTime && vk.recorded - vk.over <= 8u;
	}
	Expect(went && vk.recorded == recordedBefore + kPictures, "every picture is recorded");
	Expect(told, "what the runtime is told of a picture");
	const auto image = [&](const OnrRrVkImage& is, uint32_t texture, VkFormat format, uint32_t width, uint32_t height, VkImageUsageFlags usage) {
		struct { uint64_t view, image; } handles{};
		std::memcpy(&handles, gpu.Given(texture), sizeof(handles));
		return is.image == handles.image && is.view == handles.view && is.format == static_cast<uint32_t>(format) && is.width == width && is.height == height && is.mip == 0u && is.layer == 0u && is.usage == usage;
	};
	Expect(image(vk.color, color, VK_FORMAT_A2B10G10R10_UNORM_PACK32, w, h, VK_IMAGE_USAGE_SAMPLED_BIT) && image(vk.depth, depth, VK_FORMAT_D32_SFLOAT, w, h, VK_IMAGE_USAGE_SAMPLED_BIT) &&
			image(vk.motion, motion, VK_FORMAT_R16G16_SFLOAT, w, h, VK_IMAGE_USAGE_SAMPLED_BIT) && image(vk.normals, normals, VK_FORMAT_A2B10G10R10_UNORM_PACK32, w, h, VK_IMAGE_USAGE_SAMPLED_BIT) &&
			image(vk.output, output, VK_FORMAT_A2B10G10R10_UNORM_PACK32, kOutW + shift, kOutH + shift, VK_IMAGE_USAGE_STORAGE_BIT), "the game's images and their views");
	Expect(same, "the picture comes out as the runtime makes it");
	Expect(overInTime && vk.over > 0u, "the runtime hears what the graphics card is done with");
	Expect(MenuSays("96x54 to 144x81: 2.50 ms"), "the menu says that it runs");

	// One without motion vectors: the game hears that it doesn't work
	p.Set("MotionVectors", static_cast<void*>(nullptr));
	gpu.Begin();
	const NGXResult without = ngx.evaluate(gpu.List(), feature, &p, nullptr);
	gpu.Run();
	gpu.Wait();
	Expect(without != NGX_SUCCESS && vk.recorded == recordedBefore + kPictures, "without motion vectors nothing is recorded");
	return feature;
}
} // namespace

int main(int argc, char** argv)
{
	if (argc < 2) return std::printf("ray_reconstruction_vulkan <the mod's dll> [alone|early]\n"), 2;
	const bool alone = argc > 2 && std::strcmp(argv[2], "alone") == 0, early = argc > 2 && std::strcmp(argv[2], "early") == 0;
	std::filesystem::path dll = std::filesystem::absolute(argv[1]);
	if (early)
	{
		// As the package has it
		const auto opti = dll.parent_path() / "early", mod = opti / "custom" / "XeMFG" / "dlssg";
		std::filesystem::create_directories(mod);
		for (const auto& name : { dll.filename(), std::filesystem::path("OpenNrRrRuntime.dll") })
			std::filesystem::copy_file(dll.parent_path() / name, mod / name, std::filesystem::copy_options::overwrite_existing);
		std::ofstream(opti / "OptiScaler.ini") << "[FrameGen]\nFGOutput=nofg\n\n[Plugin.XeMFG]\nOpenRr=true\n";
		dll = mod / dll.filename();
	}
	const auto folder = dll.parent_path();
	std::ofstream(folder / "nvngx_dlssd.dll") << "new";
	const HMODULE runtime = LoadLibraryExW((folder / "OpenNrRrRuntime.dll").c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
	if (!runtime) return std::printf("FAIL: there is no OpenNrRrRuntime.dll\n"), 3;
	auto& seen = *reinterpret_cast<SeenOpenRr* (*)()>(reinterpret_cast<void*>(GetProcAddress(runtime, "WhatOpenRrWasAsked")))();
	auto& vk = *reinterpret_cast<SeenOpenRrVk* (*)()>(reinterpret_cast<void*>(GetProcAddress(runtime, "WhatOpenRrWasAskedOnVulkan")))();
	vk.share = !alone;

	gPlugin.settings = { { "openrr", "true" }, { "vulkanhooks", "true" } };
	const OptiPluginApi api = MakeApi();
	const auto init = [&](HMODULE mod) {
		const auto f = reinterpret_cast<PFN_OptiPluginInit>(reinterpret_cast<void*>(GetProcAddress(mod, OPTI_PLUGIN_INIT_NAME)));
		return f && f(&api, &gPlugin);
	};
	Vulkan gpu(true);
	const HMODULE mod = gpu.Start(dll.string().c_str(), [&](HMODULE module) {
		if (!early) return init(module);
		const auto loader = reinterpret_cast<void (*)(const char*)>(reinterpret_cast<void*>(GetProcAddress(module, "XeFgEarlyBootstrap")));
		if (loader) loader("the test");
		return loader != nullptr;
	});
	if (!mod || (early && !init(mod))) return std::printf("FAIL: the mod doesn't start\n"), 3;

	Expect(vk.asked == 1u && !vk.wrong, "the runtime is asked when the game makes its device");
	if (vk.wrong) std::printf("  %s\n", vk.wrong);
	const bool has = gpu.Function("vkCmdSetLineStippleEXT") != nullptr;

	const OptiGetProcFn get = gPlugin.named["OpenRR (dlssg-to-xefg)"];
	if (!get) return std::printf("FAIL: the mod doesn't offer OpenRR\n"), 1;
	const Functions ngx{ reinterpret_cast<Start>(get(nullptr, "NVSDK_NGX_VULKAN_Init_Ext2")), reinterpret_cast<Create>(get(nullptr, "NVSDK_NGX_VULKAN_CreateFeature1")),
		reinterpret_cast<Evaluate>(get(nullptr, "NVSDK_NGX_VULKAN_EvaluateFeature")), reinterpret_cast<Release>(get(nullptr, "NVSDK_NGX_VULKAN_ReleaseFeature")) };
	if (!ngx.start || !ngx.create || !ngx.evaluate || !ngx.release) return std::printf("FAIL: a function of OpenRR's is missing\n"), 1;
	const auto start = [&](void* device) { return ngx.start(0u, L".", gpu.Instance(), gpu.Physical(), device, nullptr, nullptr, 0x15u, nullptr); };

	if (alone)
	{
		Expect(!has && vk.prepared == 0u && vk.finished == 0u, "the game's device is as the game wants it");
		Expect(MenuSays("has no queue left for OpenRR, the game takes all that can compute (1 of 1)"), "the menu says why, before the game asks for ray reconstruction");
		Expect(start(gpu.Device()) != NGX_SUCCESS, "OptiScaler hears that it can't be used");
		NGXHandle* feature = nullptr;
		Parameters p;
		p.Set("Width", kW);
		p.Set("Height", kH);
		p.Set("OutWidth", kOutW);
		p.Set("OutHeight", kOutH);
		gpu.Begin();
		Expect(ngx.create(gpu.Device(), gpu.List(), 13u, &p, &feature) != NGX_SUCCESS && !feature && seen.made == 0u, "nothing is made");
		gpu.Run();
		gpu.Wait();
		Expect(LogSays(folder, "OpenRR: not on the game's Vulkan device: the graphics card's driver has no queue left for OpenRR"), "the log says why");
	}
	else
	{
		Expect(has && vk.prepared == 1u && vk.finished == 1u && vk.failed == 0u, "the game's device has what the runtime asks for");
		Expect(start(gpu.Device()) == NGX_SUCCESS, "OptiScaler hears that it can be used");
		Expect(MenuSays("Waiting for a game with ray reconstruction"), "the menu waits for the game");
		NGXHandle* const first = Scene(gpu, ngx, seen, vk, 0u, false);
		if (first) Expect(ngx.release(first) == NGX_SUCCESS, "ReleaseFeature");
		// Ended some seconds later, by when all of it is told of
		for (int i = 0; i < 100 && seen.gone != seen.made; ++i) Sleep(100);
		Expect(seen.made == 1u && seen.gone == 1u && vk.over > 0u, "what the game let go is ended");
		// The game ends its device with one that it has let go, and one that it hasn't
		NGXHandle* const second = Scene(gpu, ngx, seen, vk, 9u, true);
		if (second) Expect(ngx.release(second) == NGX_SUCCESS, "ReleaseFeature");
		(void)Scene(gpu, ngx, seen, vk, 0u, false);
		Expect(LogSays(folder, "has what it needs, and queue 0 of family 0 for itself"), "the log says that the game's device is ready");
		Expect(LogSays(folder, "OpenRR: the game gives on Vulkan "), "the log says what the game gives");
		if (early) Expect(LogSays(folder, "OpenRR: on in OptiScaler.ini"), "the log says that OptiScaler.ini was read");
	}
	const uint64_t errors = gpu.Complaints();
	const void* const device = gpu.Device();
	const uint32_t left = gpu.End("VkEvent");
	Expect(left == 0u, "nothing of the mod's is left on the device that ends");
	if (!alone)
	{
		Expect(vk.ended == 1u && vk.device == device && vk.madeAtEnd == 3u && vk.goneAtEnd == 3u, "the runtime ends before the game's device does");
		Expect(start(const_cast<void*>(device)) != NGX_SUCCESS, "a device that the mod doesn't know isn't taken");
	}
	std::printf("validation errors: %llu\n%s\n", static_cast<unsigned long long>(errors), errors == 0u && failures == 0 ? "OK" : "FAIL");
	std::fflush(stdout);
	TerminateProcess(GetCurrentProcess(), errors == 0u && failures == 0 ? 0u : 1u);
	return 1;
}
