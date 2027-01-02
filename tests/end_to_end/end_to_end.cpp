// SPDX-License-Identifier: GPL-3.0-or-later
//
// This mod's dll with Intel's libxess_fg.dll, called as Streamline calls it, on a software renderer: Windows' for D3D12, Mesa's for Vulkan. The game
// is a made-up scene that is known at every moment, so what a generated frame should have been is known, too.
//
//   end_to_end <the mod's dll> [-vulkan] [-set Key=Value]... [-size 640x360] [-motion half|full] [-bits 10|8] [-depth inverted|normal] [-uint] [-typeless] [-upscaled] [-frames 1]
//              [-hudless] [-drawn over|beside [-d3d11]] [-alpha] [-colors] [-names] [-pan 12,4] [-slide 8,4] [-told] [-cuts] [-status text]... [-settle 120] [-screen frames most] [-before 10] [-save file] [-against file] [-atmost levels percent] [-same 2] [-better 4.5,12,30] [-resets 6] [-menu] [-parts]
//              [-debug] [-gbv] [-even 0.2] [-turn 0,-6] [-shadow] [-scope] [-icons] [-tinted] [-sight] [-border] [-addon] [-card] [-lists 23] [-time 6]
//              [-stack 192] [-menus 6] [-always] [-overlay] [-grain 6]
//
// It also tells how the frames blink: where a whole patch of a generated frame is lighter or darker than the scene is there, the display shows it light and
// dark in turn, as the game's own frames around it are right. A detail that is a pixel off isn't seen like that, and the patch's average leaves it out.
//
// -set       a setting by its name in OptiScaler.ini. The dll reads them once, so a run each
// -status    fails unless the mod's menu says this. It gets as many seconds for that as -settle says: the mod makes and learns things on the side
// -before    how many of the game's frames there are between the last cut and the part that is looked at: what is behind the interface is seen bit by bit
// -screen    once -status is met, another screen over the scene for so many frames, as a menu, with the game's picture without interface still the
//            scene's. Fails if the menu needs more than so many frames after it to say -status again
// -save      the frames, for another run's -against, which says how far they are apart, and with -atmost fails when it is more
// -drawn     over or beside: the game draws the scene and the interface over it into the shown picture, or the scene into a picture of its own first, and
//            hands over none without interface unless -hudless is there as well (src/hudless/FindHudless.h)
// -d3d11     with -drawn: it draws with Direct3D 11 into a swap chain's back buffer, which goes to Direct3D 12 as OptiScaler does it
// -same      with -against: fails unless this one of the generated frames between two of the game's is the other run's, bit for bit, and none of the rest is
// -better    fails unless they are nearer to the real ones than this: everywhere, near the interface, around the disc
// -resets    after the part that is looked at, so many of the game's frames that each tell of a cut. There's nothing between two scenes, so every picture
//            that the game gets back has to be its own newest frame, bit for bit: not one that was in it before
// -even      fails if a step from one frame to the next, of the real and the generated ones, changes the picture by more than this over or under an even
//            share, as a part of that (src/EvenSteps.h). With XEFG_STEPS=2 in the environment what the mod itself says of it in its log has to be there
//            and to be as near, and with it -before has to be long enough for eight pairs, 80 or more
// -uint      the depth is a texture of integers that are the bits of its floats. Direct3D
// -typeless  the game's textures have formats without a type, which no view can have. Direct3D
// -upscaled  the depth is of half the output's size whatever the motion vectors are, as with an upscaler and vectors of the output's size
// -menu      all that the menu says
// -alpha     how much of a pixel the interface covers is in the frame's alpha, as some engines leave it. Without, it's opaque
// -colors    something changes the colors of the frame after the picture without interface, as ReShade's effects do
// -names     and names over things of the scene, which go where it goes
// -pan       how far the scene goes with each frame of the game's, in pixels: two even numbers
// -disc      how far the disc goes, in place of -16,4. 0,0 is a car that the camera follows, with the road going by behind it: how far the scene that
//            it hides and lets go of is from the real one is told, too, up to 16 pixels more than the scene goes in a frame. It's -better's fifth
// -untold    the motion vectors have the scene's where the disc is, as in a game that writes none for it. The depth has it
// -silent    the motion vectors say that the scene stands still, as where a game leaves its camera's motion out without telling. The disc has its own
// -rim       so many pixels inside of the disc's edge the motion vectors have the scene's, as where a game's are of fewer pixels or a frame late
// -slide     how far the two panels go by themselves with each frame of the game's, in pixels: even numbers. After twelve frames they come back
// -told      the motion vectors and the depth have the panels, too, as if something had found out how they go
// -icons     as -scope, with something wide in the place of its lines
// -tinted    as -scope, with a red mark too that is brighter in the shown frame, as with a mod that changes the interface's colors
// -sight     as -scope, with a wide ring in the place of its lines that the scene shows through a bit, as a gun's sight
// -border    as -scope, with a soft dark rim around it, as in binoculars
// -record    presses the menu's "Record 8 frames" once the menu says what it should, and keeps in this folder what it gives the mod until that has its eight,
//            for recording_test.py. The name of the mod's own folder goes into a file beside it, with .txt behind its name
// -cuts      two cuts in the part that is looked at, where only the new scene's real frame is right, and a flash of light before. The camera isn't given
// -parts     how far each part of the interface and what is beside it are from the real picture, and from what else could be there
// -turn      degrees that the camera turns in a frame, down and to the right, in place of the scene going by in a straight line. The disc and the
//            interface stay as they are
// -lens      the picture is seen through a lens, 0.03 or so, and the depth and the motion vectors are from before it, as in Monster Hunter Wilds. The
//            field that leads from one to the other is given as well
// -shadow    a shadow that stands still on the screen while the ground goes through under it, as the one of a car that the camera follows. The motion
//            vectors are the ground's. How far the frames are from the real ones within 24 pixels of its edge is told, too, and is -better's fourth
// -scope     the lines of a scope, a ring and a cross through it, which the picture without interface has as well. How far the frames are from the
//            real ones within 12 pixels of them, but for the interface, is told, too: on the lines, beside them, and all of it, -better's sixth
// -addon     every root signature has 13 constants more behind its end, as with a ReShade add-on like RenoDX. Direct3D
// -card      on the machine's graphics card in place of WARP. Direct3D
// -engine    what the game says its engine is, as DXVK_NvRemix for RTX Remix. Vulkan
// -lists     the game has so many command lists and takes them in turn. Fails if the ones that the mod got didn't have more than eight vtables between them:
//            built with /DAGILITY=621 the Direct3D 12 in the folder D3D12 beside this program runs, whose lists have one each, but not with -debug
// -time      for so many seconds the same pictures over and over, how long the generated frames take the GPU, and all that the menu says. Nothing is
//            said about how they look then
// -stack     the mod is called from a thread of the game's whose stack has so many KB, as in games that have a small one for each of their jobs
// -menus     after the part that is looked at, so many of the game's frames of which it says that they aren't its own (DLSSG.NotRenderingGameFrames), as
//            in a menu. From the second on every picture that it gets back has to be its own newest frame, bit for bit, and a few frames after the last
//            one of them generated ones again. With -set PauseInMenus=0 none of them may be just that
// -always    the game says so of all of its frames, which the mod isn't to go by
// -overlay   the game's queue is one that an overlay has around the device's. Direct3D
// -grain     the game adds a film grain of so many steps of 255 after its picture without interface, another one in each frame (src/HudGrain.h). How far the
//            generated frames are from the real ones is told without it
// -debug     Direct3D's debug layer or Vulkan's validation listens, and fails for its errors. -gbv: with Direct3D's checks on the GPU as well

#include "clock.h"
#include "direct3d.h"
#include "host.h"
#include "scene.h"
#ifdef END_TO_END_VULKAN
#include "vulkan.h"
#endif

#include "../../src/EvenSteps.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef AGILITY
extern "C"
{
__declspec(dllexport) extern const UINT D3D12SDKVersion = AGILITY;
__declspec(dllexport) extern const char* D3D12SDKPath = ".\\D3D12\\";
}
#endif

namespace
{
struct Inputs
{
	uint32_t picture = 0u, hudless = 0u, motion = 0u, depth = 0u; // Gpu::Texture's
	uint32_t with = 0u, side = 0u; // for -drawn: what the picture is to be, and the scene's own one
};

// Whether the mod's menu has it now
bool MenuSays(const std::string& text)
{
	gPlugin.shown.clear();
	gPlugin.beside = false;
	if (gPlugin.draw) gPlugin.draw(gPlugin.user);
	return std::any_of(gPlugin.shown.begin(), gPlugin.shown.end(), [&](const std::string& line) { return line.find(text) != std::string::npos; });
}

// A thread of the game's with a stack of this many KB, and what is done on it one after the other. 0: there's none, and all is done where it's asked for
class SmallThread
{
public:
	explicit SmallThread(uint32_t kilobytes)
	{
		if (kilobytes) thread = CreateThread(nullptr, size_t(kilobytes) * 1024u, [](void* p) -> DWORD {
			auto& t = *static_cast<SmallThread*>(p);
			while (WaitForSingleObject(t.asked, INFINITE) == WAIT_OBJECT_0) { (*t.work)(); SetEvent(t.done); }
			return 0u;
		}, this, 0x00010000u /* STACK_SIZE_PARAM_IS_A_RESERVATION */, nullptr);
	}
	void operator()(const std::function<void()>& what)
	{
		if (!thread) return what();
		work = &what;
		SetEvent(asked);
		WaitForSingleObject(done, INFINITE);
	}

private:
	HANDLE asked = CreateEventW(nullptr, FALSE, FALSE, nullptr), done = CreateEventW(nullptr, FALSE, FALSE, nullptr), thread = nullptr;
	const std::function<void()>* work = nullptr;
};
} // namespace

int main(int argc, char** argv)
{
	setvbuf(stdout, nullptr, _IONBF, 0);
	std::string dll, save, against, engine, record;
	std::vector<std::string> statuses, presses;
	Scene scene;
	double green = 0.0;
	bool exact = false; // with -against: every frame is the other run's, bit for bit
	bool full = false, eight = false, normal = false, integers = false, typeless = false, upscaled = false, hudless = false, vulkan = false, listen = false, gpuBased = false, menu = false, parts = false, addon = false, card = false;
	uint32_t frames = 1u, settle = 120u, before = 10u, screen = 0u, mostAfter = 0u, same = 0u, lists = 0u, resets = 0u;
	double evenMost = -1.0;
	double seconds = 0.0, atMostLevels = -1.0, atMostPercent = 0.0, atLeast = -1.0, better[7] = { -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0 };
	bool own = false; // the disc goes its own way
	bool cuts = false; // to other scenes, of which the game tells neither by a reset nor by its camera
	bool eleven = false; // and with Direct3D 11
	std::string drawn; // the game draws its frames, in place of having them from the CPU
	bool gaps = false; // every third of the game's frames comes without its camera
	uint32_t given = 0u, stack = 0u, menus = 0u;
	bool always = false, overlay = false;
	double grain = 0.0;
	bool gone = false; // the game says that it doesn't show its own frames
	// As the standalone: there's no swap chain here. The version says that HudTierMode has the meaning of today's menu
	gPlugin.settings = { { "overlap", "0" }, { "xefghostmode", "1" }, { "hudtiermodeversion", "2" } };
	for (int i = 1; i < argc; ++i)
	{
		const std::string a = argv[i];
		const auto next = [&] { return i + 1 < argc ? argv[++i] : ""; };
		if (a == "-set")
		{
			const std::string s = next();
			const size_t at = s.find('=');
			if (at == std::string::npos) { std::printf("FAIL: -set %s\n", s.c_str()); return 2; }
			gPlugin.settings[Lower(s.substr(0, at))] = s.substr(at + 1);
		}
		else if (a == "-vulkan") vulkan = true;
		else if (a == "-size") { if (std::sscanf(next(), "%dx%d", &scene.W, &scene.H) != 2) return 2; }
		else if (a == "-motion") full = std::string(next()) == "full";
		else if (a == "-bits") eight = std::string(next()) == "8";
		else if (a == "-depth") normal = std::string(next()) == "normal";
		else if (a == "-uint") integers = true;
		else if (a == "-typeless") typeless = true;
		else if (a == "-upscaled") upscaled = true;
		else if (a == "-frames") frames = static_cast<uint32_t>(std::clamp(std::atoi(next()), 1, 3));
		else if (a == "-hudless") hudless = true;
		else if (a == "-d3d11") eleven = true;
		else if (a == "-drawn") drawn = next(); // over: the scene and then the interface into the picture. beside: the scene into one of its own first
		else if (a == "-alpha") scene.alpha = true;
		else if (a == "-colors") scene.colors = true;
		else if (a == "-names") scene.names = true;
		else if (a == "-shadow") scene.shadow = true;
		else if (a == "-scope") scene.scope = true;
		else if (a == "-icons") scene.scope = scene.icons = true;
		else if (a == "-tinted") scene.scope = scene.tinted = true;
		else if (a == "-sight") scene.scope = scene.sight = true;
		else if (a == "-border") scene.scope = scene.border = true;
		else if (a == "-lens") scene.lens = std::atof(next());
		else if (a == "-pan") { if (std::sscanf(next(), "%lf,%lf", &scene.pan[0], &scene.pan[1]) != 2) return 2; }
		else if (a == "-disc") { own = true; if (std::sscanf(next(), "%lf,%lf", &scene.disc[0], &scene.disc[1]) != 2) return 2; }
		else if (a == "-slide") { if (std::sscanf(next(), "%lf,%lf", &scene.slide[0], &scene.slide[1]) != 2) return 2; }
		else if (a == "-told") scene.told = true;
		else if (a == "-cuts") cuts = true;
		else if (a == "-gaps") gaps = true;
		else if (a == "-untold") scene.untold = true;
		else if (a == "-silent") scene.silent = true;
		else if (a == "-rim") scene.rim = std::atof(next());
		else if (a == "-settle") settle = static_cast<uint32_t>(std::atoi(next()));
		else if (a == "-before") before = static_cast<uint32_t>(std::atoi(next()));
		else if (a == "-screen") { screen = static_cast<uint32_t>(std::atoi(next())); mostAfter = static_cast<uint32_t>(std::atoi(next())); }
		else if (a == "-save") save = next();
		else if (a == "-against") against = next();
		else if (a == "-atmost") { atMostLevels = std::atof(next()); atMostPercent = std::atof(next()); }
		else if (a == "-atleast") atLeast = std::atof(next()); // hundredths of the pixels that differ by two levels or more from those of -against
		else if (a == "-exact") exact = true;
		else if (a == "-same") same = static_cast<uint32_t>(std::atoi(next()));
		else if (a == "-better") std::sscanf(next(), "%lf,%lf,%lf,%lf,%lf,%lf,%lf", &better[0], &better[1], &better[2], &better[3], &better[4], &better[5], &better[6]);
		else if (a == "-status") statuses.push_back(next());
		else if (a == "-record") record = next();
		else if (a == "-press") presses.push_back(next()); // a button or a box of the menu, before the game starts, so that what waits for a start counts
		else if (a == "-resets") resets = static_cast<uint32_t>(std::atoi(next()));
		else if (a == "-even") evenMost = std::atof(next());
		else if (a == "-menu") menu = true;
		else if (a == "-stack") stack = static_cast<uint32_t>(std::atoi(next()));
		else if (a == "-menus") menus = static_cast<uint32_t>(std::atoi(next()));
		else if (a == "-always") always = gone = true;
		else if (a == "-overlay") overlay = true;
		else if (a == "-grain") grain = std::atof(next());
		else if (a == "-green") green = std::atof(next()); // so many hundredths of the interface at least, and nearly nothing else, are colored green (InterfaceShown.hlsl)
		else if (a == "-parts") parts = true;
		else if (a == "-debug") listen = true;
		else if (a == "-gbv") gpuBased = true;
		else if (a == "-addon") addon = SetEnvironmentVariableA("XEFG_DISABLE_PSO_DISK_CACHE", "1") != 0; // the other runs' pipelines have shorter root signatures
		else if (a == "-card") card = true;
		else if (a == "-engine") engine = next(); // what the Vulkan game says its engine is, as RTX Remix does
		else if (a == "-lists") lists = static_cast<uint32_t>(std::atoi(next()));
		else if (a == "-time") seconds = std::atof(next()); // how long the generated frames take the GPU, in place of how they look
		else if (a == "-turn")
		{
			if (std::sscanf(next(), "%lf,%lf", &scene.turn[0], &scene.turn[1]) != 2) return 2;
			for (double& angle : scene.turn) angle *= 3.14159265358979323846 / 180.0;
		}
		else if (a[0] == '-') { std::printf("FAIL: %s?\n", a.c_str()); return 2; }
		else dll = a;
	}

	gPlugin.settings["vulkanhooks"] = vulkan ? "true" : "false";
	const OptiPluginApi api = MakeApi();
	std::unique_ptr<Gpu> made;
#ifdef END_TO_END_VULKAN
	if (vulkan) made = std::make_unique<Vulkan>(listen, engine);
#endif
	if (!vulkan) made = std::make_unique<Direct3D>(listen, gpuBased, addon, card, typeless, lists, overlay);
	if (!made) { std::printf("FAIL: built without Vulkan\n"); return 2; }
	Gpu& gpu = *made;
	const HMODULE mod = gpu.Start(dll.c_str(), [&](HMODULE module) {
		GameTime::For(module, vulkan);
		const auto init = reinterpret_cast<PFN_OptiPluginInit>(reinterpret_cast<void*>(GetProcAddress(module, OPTI_PLUGIN_INIT_NAME)));
		if (!GameTime::places || !init || !init(&api, &gPlugin)) return false;
		gPlugin.fixed = { "overlap", "xefghostmode", "vulkanhooks" };
		for (const std::string& button : presses)
		{
			gPlugin.press = button;
			for (int look = 0; look < 2 && gPlugin.draw; ++look) { gPlugin.shown.clear(); gPlugin.draw(gPlugin.user); }
			bool said = false;
			for (const std::string& line : gPlugin.shown)
				if (line.rfind(button.substr(0, button.find('#')) + ": ", 0) == 0 || line == "[x] " + button) { std::printf("  %s\n", line.c_str()); said = true; }
			if (!said) { std::printf("FAIL: no button \"%s\"\n", button.c_str()); return false; }
		}
		return true;
	});
	if (!mod) { std::printf("FAIL: OptiPluginInit, or the dll has no GetTickCount64\n"); return 3; }

	const uint32_t W = static_cast<uint32_t>(scene.W), H = static_cast<uint32_t>(scene.H), mW = full ? W : (W + 1u) / 2u, mH = full ? H : (H + 1u) / 2u;
	const uint32_t dW = upscaled ? (W + 1u) / 2u : mW, dH = upscaled ? (H + 1u) / 2u : mH;
	Parameters params;
	params.Set("Width", W);
	params.Set("Height", H);
	SmallThread there(stack);
	NGXResult begun = NGX_FAIL;
	there([&] { begun = gpu.Create(params); });
	if (begun != NGX_SUCCESS) { std::printf("FAIL: CreateFeature 0x%08x\n", begun); return 3; }

	Inputs in[3];
	for (Inputs& f : in)
	{
		f.picture = gpu.Texture(W, H, Kind::Picture, eight);
		f.hudless = gpu.Texture(W, H, Kind::Hudless, eight);
		if (!drawn.empty())
		{
			f.with = gpu.Texture(W, H, Kind::Hudless, eight);
			f.side = gpu.Texture(W, H, Kind::Hudless, eight);
		}
		f.motion = gpu.Texture(mW, mH, Kind::Motion, eight);
		f.depth = gpu.Texture(dW, dH, integers ? Kind::DepthBits : Kind::Depth, eight);
	}
	const uint32_t lW = (W + 3u) / 4u, lH = (H + 3u) / 4u, lens = scene.lens != 0.0 ? gpu.Texture(lW, lH, Kind::Motion, eight) : 0u;
	std::vector<uint32_t> outputs(frames);
	for (uint32_t& o : outputs) o = gpu.Texture(W, H, Kind::Output, eight);
	// Where the mod says that a frame is only the game's own again and isn't to be shown, as NVIDIA's header has it. Every run looks at it
	std::vector<uint32_t> skips(frames);
	for (uint32_t& s : skips) s = gpu.Word();

	const auto half = [](float f) { // -2048 .. 2048 in steps that a pixel's motion has
		uint32_t b;
		std::memcpy(&b, &f, 4u);
		const uint32_t e = (b >> 23) & 255u;
		return static_cast<uint16_t>(e < 113u ? (b >> 16) & 0x8000u : ((b >> 16) & 0x8000u) | ((e - 112u) << 10) | ((b >> 13) & 1023u));
	};
	// One of the game's frames at t, and the generated ones to the one before
	uint32_t ring = 0u, failures = 0u, kept_ = 0u;
	bool recording = false;
	const auto generate = [&](const Inputs& f, double t, bool restart, bool timed) {
		params.Reset();
		gpu.Give(params, "DLSSG.Backbuffer", f.picture);
		gpu.Give(params, "DLSSG.MVecs", f.motion);
		gpu.Give(params, "DLSSG.Depth", f.depth);
		if (hudless) gpu.Give(params, "DLSSG.HUDLess", f.hudless);
		if (scene.lens != 0.0) gpu.Give(params, "DLSSG.BidirectionalDistortionField", lens);
		params.Set("DLSSG.MvecScaleX", static_cast<float>(mW) / static_cast<float>(W));
		params.Set("DLSSG.MvecScaleY", static_cast<float>(mH) / static_cast<float>(H));
		params.Set("DLSSG.DepthInverted", normal ? 0u : 1u);
		params.Set("DLSSG.CameraMotionIncluded", 1u);
		params.Set("DLSSG.EnableInterp", 1u);
		params.Set("DLSSG.Reset", restart ? 1u : 0u);
		params.Set("DLSSG.NotRenderingGameFrames", gone ? 1u : 0u);
		params.Set("DLSSG.MultiFrameCount", frames);
		const bool lacks = gaps && ++given % 3u == 0u;
		params.Set("DLSSG.CameraNear", lacks ? 0.0f : 0.1f);
		params.Set("DLSSG.CameraFar", lacks ? 0.0f : 1000.0f);
		params.Set("DLSSG.CameraFOV", lacks ? 0.0f : static_cast<float>(Scene::kFov));
		params.Set("DLSSG.CameraAspectRatio", static_cast<float>(W) / static_cast<float>(H));
		const char* const axes[4] = { "Pos", "Up", "Right", "Fwd" };
		// In the game's world y goes up
		const Scene::Axes m = scene.Camera(t);
		const double vectors[4][3] = { { 0, 0, 0 }, { -m[1][0], m[1][1], -m[1][2] }, { m[0][0], -m[0][1], m[0][2] }, { m[2][0], -m[2][1], m[2][2] } };
		for (int a = 0; a < 4; ++a)
			for (int c = 0; c < 3; ++c)
				params.Set((std::string("DLSSG.Camera") + axes[a] + "XYZ"[c]).c_str(), cuts || lacks ? 0.0f : static_cast<float>(vectors[a][c]));
		for (uint32_t i = 1u; i <= frames; ++i)
		{
			params.Set("DLSSG.MultiFrameIndex", i);
			gpu.Give(params, "DLSSG.OutputInterpolated", outputs[i - 1u]);
			gpu.Begin();
			gpu.GiveWord(params, "DLSSG.OutputDisableInterpolation", skips[i - 1u]);
			if (timed) gpu.Stamp();
			NGXResult r = NGX_FAIL;
			there([&] { r = gpu.Evaluate(params); });
			if (timed) gpu.Stamp();
			gpu.TakeWord(skips[i - 1u]);
			if (r != NGX_SUCCESS && failures++ < 4u) std::printf("  EvaluateFeature 0x%08x\n", r);
			gpu.Run();
		}
	};
	bool menuOver = false; // another screen is over the scene
	const auto show = [&](double t, bool restart) {
		GameTime::Frame();
		const Inputs& f = in[ring++ % 3u];
		gpu.Begin();
		Scene seen = scene;
		seen.grain = grain;
		if (menuOver) seen.look = 1;
		const std::vector<uint32_t> whole = Picture(seen, t, eight, true);
		const std::vector<uint32_t> bare = hudless || !drawn.empty() ? Picture(scene, t, eight, false, /*shown=*/false) : std::vector<uint32_t>();
		if (!eleven) gpu.Upload(drawn.empty() ? f.picture : f.with, whole.data());
		if (!eleven && !bare.empty()) gpu.Upload(f.hudless, bare.data());
		if (!drawn.empty() && eleven) gpu.Draw11(f.picture, bare.data(), whole.data(), drawn == "beside");
		else if (!drawn.empty()) gpu.Draw(f.picture, f.hudless, f.with, f.side, drawn == "beside");
		std::vector<uint16_t> motion(size_t(mW) * mH * 2u);
		std::vector<float> depth(size_t(dW) * dH);
		for (uint32_t y = 0; y < mH; ++y)
			for (uint32_t x = 0; x < mW; ++x)
			{
				const size_t i = size_t(y) * mW + x;
				const double px = (x + 0.5) * W / mW, py = (y + 0.5) * H / mH;
				const bool own = scene.InDisc(px, py, t, scene.rim) && !scene.untold;
				double by[2];
				scene.Motion(px, py, by);
				if (scene.silent) by[0] = by[1] = 0.0;
				if (const int part = scene.told ? scene.Part(static_cast<int>(px), static_cast<int>(py), t) : 0; part == 1 || part == 2)
					for (int k = 0; k < 2; ++k) by[k] = (part == 1 ? 1.0 : -1.0) * scene.slide[k] * (Scene::Away(t) - Scene::Away(t - 1.0));
				else if (own)
					for (int k = 0; k < 2; ++k) by[k] = scene.disc[k];
				for (int k = 0; k < 2; ++k) motion[i * 2u + k] = half(static_cast<float>(-by[k]));
			}
		for (uint32_t y = 0; y < dH; ++y)
			for (uint32_t x = 0; x < dW; ++x)
			{
				const double px = (x + 0.5) * W / dW, py = (y + 0.5) * H / dH;
				const int part = scene.told ? scene.Part(static_cast<int>(px), static_cast<int>(py), t) : 0;
				depth[size_t(y) * dW + x] = part == 1 || part == 2 ? (normal ? 0.1f : 0.9f) : scene.InDisc(px, py, t) != normal ? 0.6f : 0.2f;
			}
		if (scene.lens != 0.0)
		{
			std::vector<uint16_t> field(size_t(lW) * lH * 2u);
			for (uint32_t y = 0; y < lH; ++y)
				for (uint32_t x = 0; x < lW; ++x)
				{
					double by[2];
					scene.Lens((x + 0.5) * W / lW, (y + 0.5) * H / lH, by);
					for (int k = 0; k < 2; ++k) field[(size_t(y) * lW + x) * 2u + k] = half(static_cast<float>(by[k]));
				}
			gpu.Upload(lens, field.data());
		}
		gpu.Upload(f.motion, motion.data());
		gpu.Upload(f.depth, depth.data());
		gpu.Run();
		if (recording && kept_ < 8u) // as recording.cpp reads it
		{
			const auto keep = [&](const char* what, const void* data, size_t bytes) {
				std::ofstream(record + "/" + std::to_string(kept_) + what, std::ios::binary).write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
			};
			const std::vector<uint32_t> with = Picture(seen, t, eight, true), without = Picture(scene, t, eight, false, /*shown=*/false);
			keep(".picture", with.data(), with.size() * 4u);
			keep(".hudless", without.data(), without.size() * 4u);
			keep(".motion", motion.data(), motion.size() * 2u);
			keep(".depth", depth.data(), depth.size() * 4u);
			std::ofstream(record + "/recording.txt", std::ios::app) << "frame " << (restart ? 1 : 0) << ' ' << (normal ? 0 : 1) << " 0 0.1 1000 1\n";
			++kept_;
		}

		generate(f, t, restart, false);
		gpu.Wait();
		if (!drawn.empty() && ring <= 3u && gpu.Read(f.picture) != Picture(seen, t, eight, true)) { std::printf("FAIL: what the game drew isn't its picture\n"); std::exit(3); }
	};

	// Until the menu says what it should, and it has seen something of the game
	constexpr double kRound = 16.0;
	ULONGLONG began = 0u; // after the first ones: a software renderer can take a minute to make its programs
	uint32_t shown = 0u;
	const auto settled = [&] { return std::all_of(statuses.begin(), statuses.end(), MenuSays); };
	for (; shown < 12u || (GetTickCount64() - began < settle * 1000u && !settled()); ++shown)
	{
		show(std::fmod(shown, kRound), shown % static_cast<uint32_t>(kRound) == 0u);
		if (shown < 12u) began = GetTickCount64();
	}

	bool late = false;
	if (screen > 0u)
	{
		const auto says = [&] { for (const std::string& line : gPlugin.shown) if (line.find("T4") != std::string::npos) std::printf("  menu: %s\n", line.c_str()); };
		uint32_t k = 0u, after = 0u;
		for (menuOver = true; k < screen; ++k) show(k, k == 0u);
		const bool other = !settled();
		std::printf("under another screen for %u frames:\n", screen);
		says();
		for (menuOver = false; after < 1000u && (after == 0u || !settled()); ++after, ++k) show(k, false);
		std::printf("and %u frames after it%s:\n", after, other ? "" : ", which it didn't see");
		says();
		late = !other || after > mostAfter;
		if (late) std::printf("FAIL: at most %u frames\n", mostAfter);
	}

	if (seconds > 0.0)
	{
		// The same three pictures over and over, with nothing to send to the card in between: one that waits for the program lowers its clock.
		// The first third doesn't count, it's for the clock and for what the mod still makes
		std::vector<double> took, first;
		const ULONGLONG start = GetTickCount64(), whole = static_cast<ULONGLONG>(seconds * 1000.0);
		uint32_t games = 0u;
		while (GetTickCount64() - start < whole)
		{
			const bool counts = (GetTickCount64() - start) * 3u >= whole;
			for (uint32_t i = 0; i < 3u; ++i, ++games) // as many as a game has on their way
			{
				GameTime::Frame();
				generate(in[ring++ % 3u], std::fmod(games, kRound), false, true);
			}
			const std::vector<double> at = gpu.Stamps();
			for (size_t i = 0; counts && i + 1u < at.size(); i += 2u) (i / 2u % frames == 0u ? first : took).push_back(at[i + 1u] - at[i]);
		}
		// The first one of each frame of the game's has the networks for the motion in it, which the others share
		const auto of = [](std::vector<double>& v, double share) { std::sort(v.begin(), v.end()); return v.empty() ? 0.0 : v[static_cast<size_t>(share * static_cast<double>(v.size() - 1u))]; };
		std::printf("time: %.3f ms for the first generated frame (nine of ten %.3f to %.3f)", of(first, 0.5), of(first, 0.05), of(first, 0.95));
		if (frames > 1u) std::printf(", %.3f ms for each further one", of(took, 0.5));
		std::printf(", %zu frames of the game's at %ux%u\n", first.size(), W, H);
		(void)MenuSays("");
		for (const std::string& line : gPlugin.shown) std::printf("  menu: %s\n", line.c_str());
		const bool ok = failures == 0u && !first.empty();
		gpu.Release();
		gpu.Wait();
		std::printf("%s\n", ok ? "OK" : "FAIL");
		std::fflush(stdout);
		TerminateProcess(GetCurrentProcess(), ok ? 0u : 1u); // the mod's threads may still be at it
	}

	if (!record.empty())
	{
		// The mod keeps the next eight of them, and so does this
		std::filesystem::create_directories(record);
		std::filesystem::remove(record + "/recording.txt");
		gPlugin.press = "Record 8 frames##Recording";
		if (!MenuSays("it begins with the next frame")) { std::printf("FAIL: the menu doesn't take the press\n"); ++failures; }
		recording = true;
		for (uint32_t k = 0u; k < 10u; ++k) show(k, k == 0u);
		recording = false;
		for (int i = 0; i < 600 && !MenuSays("recorded, ") && !MenuSays("nothing was recorded"); ++i) Sleep(100);
		std::string folder;
		for (const std::string& line : gPlugin.shown)
			if (const size_t at = line.find(" MB in "); line.rfind("recorded, ", 0) == 0 && at != std::string::npos) folder = line.substr(at + 7);
			else if (line.rfind("nothing was recorded", 0) == 0) std::printf("  %s\n", line.c_str());
		std::printf("recorded in \"%s\"\n", folder.c_str());
		std::ofstream(record + ".txt", std::ios::binary) << folder;
		if (folder.empty()) ++failures;
	}

	// The part that is looked at
	constexpr uint32_t kPairs = 8u;
	std::vector<uint32_t> all;
	// Everywhere, near the interface, around the disc, around the shadow, the scene beside the disc, around the scope, along the picture's edge
	double away[7]{}, count[7]{};
	std::vector<double> ofPlace(frames); // everywhere again, for the first, the second and so on of a pair
	double lines[2]{}, ofLines[2]{}; // on the scope's lines, beside them
	constexpr int kPatch = 8;     // pixels across
	double greens[2][2]{}; // of the interface and of the rest: not green, and green
	double blinks = 0.0, patches = 0.0, blinkMost = 0.0;
	uint32_t blinking = 0u;       // patches that are a hundredth of the whole range off
	double part[5][2][5]{};       // [a part of the interface][in it, beside it][the count, from the real picture, from the others below]
	// How far the frame is from the scene's other moments, by some of its pixels: the nearest one says which moment it shows
	constexpr int kMoments = 25;
	std::vector<std::array<double, kMoments>> moments(frames);
	// Two cuts in that part, and a flash of light before it, which is none
	const auto look = [&](uint32_t k) { return !cuts || k < before + 3u ? 0 : k < before + 6u ? 1 : 2; };
	const auto lit = [&](uint32_t k) { return cuts && k + 4u == before ? 1.6f : 1.0f; };
	// All of them first, and what they are like after that: that takes seconds for each on a slow machine, and more than three of them between two frames
	// are half a second of the game's time (GameTime), a pause after which the mod forgets the frames before
	std::vector<std::vector<uint32_t>> taken;
	std::vector<uint32_t> skipped; // what the mod said of each of them
	for (uint32_t k = 0; k <= before + kPairs; ++k)
	{
		scene.light = lit(k);
		scene.look = look(k);
		show(k, k == 0u);
		for (uint32_t i = 0; k > before && i < frames; ++i)
		{
			taken.push_back(gpu.Read(outputs[i]));
			skipped.push_back(gpu.ReadWord(skips[i]));
		}
	}
	// What the menu says is of now: what comes next can take a slow machine so long that the mod is idle after it
	(void)MenuSays("");
	std::vector<bool> said;
	for (const std::string& s : statuses) said.push_back(MenuSays(s));
	uint32_t old = 0u, skipsSaid = 0u, skipsWrong = 0u;
	for (uint32_t k = 1u; k <= resets; ++k)
	{
		const double t = before + kPairs + 2.0 * k;
		show(t, true);
		const auto now = Picture(scene, t, eight, true);
		for (uint32_t i = 0; i < frames; ++i)
		{
			const auto got = gpu.Read(outputs[i]);
			const uint32_t skip = gpu.ReadWord(skips[i]);
			skipsSaid += skip != 0u;
			skipsWrong += skip != 1u;
			size_t others = 0u;
			for (size_t p = 0; p < now.size(); ++p) others += got[p] != now[p];
			if (others == 0u) continue;
			if (old++ < 6u) std::printf("  cut %u, frame %u of %u: %.2f %% of the pixels aren't the game's newest frame's\n", k, i + 1u, frames, 100.0 * double(others) / double(now.size()));
		}
	}
	if (resets > 0u) std::printf("after %u cuts: %u of %u pictures aren't the game's newest frame\n", resets, old, resets * frames);
	// A frame is the game's newest one again exactly where the mod says so. One of a scene that stands still is it anyway
	for (uint32_t k = before; k <= before + kPairs; ++k)
	{
		scene.light = lit(k);
		scene.look = look(k);
		static std::vector<uint32_t> last;
		const auto now = Picture(scene, k, eight, true);
		for (uint32_t i = 0; k > before && i < frames; ++i)
		{
			const size_t at = size_t(k - before - 1u) * frames + i;
			const bool same = taken[at] == now;
			skipsSaid += skipped[at] != 0u;
			if (skipped[at] > 1u || (skipped[at] == 1u && !same) || (skipped[at] == 0u && same && now != last))
				if (skipsWrong++ < 6u) std::printf("  pair %u, frame %u of %u: %s the game's newest frame, and the mod says %u\n", k - before, i + 1u, frames, same ? "it is" : "it isn't", skipped[at]);
		}
		last = now;
	}
	std::printf("frames that aren't to be shown: %u, wrong: %u\n", skipsSaid, skipsWrong);
	uint32_t unlike = 0u; // pictures of the game's menu, and after it, that aren't what they should be
	if (menus > 0u)
	{
		constexpr uint32_t kBack = 5u;
		const std::string* const setting = Setting("PauseInMenus");
		const bool waits = !setting || *setting != "0";
		for (uint32_t k = 1u; k <= menus + kBack; ++k)
		{
			gone = k <= menus;
			const double t = before + kPairs + double(k);
			show(t, false);
			const auto now = Picture(scene, t, eight, true);
			// One frame alone that says so is no menu. The first one after it has none before it to go by, and the one after that is the first with a pair
			if (k == 1u || (k > menus && k <= menus + 2u)) continue;
			for (uint32_t i = 0; i < frames; ++i)
			{
				const auto got = gpu.Read(outputs[i]);
				size_t others = 0u;
				for (size_t p = 0; p < now.size(); ++p) others += got[p] != now[p];
				if ((others == 0u) == (gone && waits)) continue;
				if (unlike++ < 6u) std::printf("  %s %u, frame %u of %u: %.2f %% of the pixels aren't the game's newest frame's\n", gone ? "menu" : "after the menu", gone ? k : k - menus, i + 1u, frames, 100.0 * double(others) / double(now.size()));
			}
		}
		gone = always;
		std::printf("a menu for %u frames, where %s: %u of %u pictures aren't that\n", menus, waits ? "only the game's own are to be seen, and generated ones after it" : "the generated ones go on", unlike, (menus - 1u + kBack - 2u) * frames);
	}
	for (uint32_t k = before + 1u; k <= before + kPairs; ++k)
	{
		scene.light = lit(k);
		scene.look = look(k);
		const bool cut = look(k) != look(k - 1u);
		for (uint32_t i = 0; i < frames; ++i)
		{
			const double t = cut ? k : k - 1.0 + (i + 1.0) / (frames + 1.0); // there's nothing between two scenes
			const auto& got = taken[size_t(k - before - 1u) * frames + i];
			const auto real = Picture(scene, t, eight, true);
			std::vector<uint32_t> bare, next, bareNext;
			if (parts)
			{
				bare = Picture(scene, t, eight, false);
				next = Picture(scene, k, eight, true);
				bareNext = Picture(scene, k, eight, false);
			}
			all.insert(all.end(), got.begin(), got.end());
			for (int m = 0; m < kMoments; ++m)
				for (int y = 3; y < scene.H; y += 11)
					for (int x = 5; x < scene.W; x += 13)
					{
						float c[3], ignored[3];
						if (scene.Interface(x, y, t, ignored) > 0.0f || scene.Scope(x + 0.5, y + 0.5)) continue;
						scene.Seen(x + 0.5, y + 0.5, t + (m - kMoments / 2) / 8.0, c);
						scene.Shown(c);
						const uint32_t there = Pack(c, eight);
						for (int j = 0; j < 3; ++j) moments[i][m] += std::abs(Level(got[size_t(y) * W + x], j, eight) - Level(there, j, eight));
					}
			for (int y = 0; green > 0.0 && y < scene.H; ++y)
				for (int x = 0; x < scene.W; ++x)
				{
					const auto more = [&](uint32_t v) { return Level(v, 1, eight) - (Level(v, 0, eight) + Level(v, 2, eight)) * 0.5; };
					float ignored[3];
					const bool of = scene.Interface(x, y, t, ignored) > 0.0f, is = more(got[size_t(y) * W + x]) > more(real[size_t(y) * W + x]) + 150.0; // the scene has green of its own
					greens[of ? 0 : 1][is ? 1 : 0] += 1.0;
				}
			for (int y = 0; y + kPatch <= scene.H; y += kPatch)
				for (int x = 0; x + kPatch <= scene.W; x += kPatch)
				{
					double light = 0.0;
					bool of = false; // the interface
					for (int q = 0; q < kPatch * kPatch && !of; ++q)
					{
						const int px = x + q % kPatch, py = y + q / kPatch;
						const size_t p = size_t(py) * W + px;
						float ignored[3];
						of = scene.Interface(px, py, t, ignored) > 0.0f;
						static constexpr double kLuma[3] = { 0.2126, 0.7152, 0.0722 };
						for (int c = 0; c < 3; ++c) light += kLuma[c] * (Level(got[p], c, eight) - Level(real[p], c, eight)) / (kPatch * kPatch);
					}
					if (of) continue;
					patches += 1.0;
					blinks += std::abs(light);
					blinkMost = (std::max)(blinkMost, std::abs(light));
					blinking += std::abs(light) > 10.23;
				}
			for (int y = 0; y < scene.H; ++y)
				for (int x = 0; x < scene.W; ++x)
				{
					const size_t p = size_t(y) * W + x;
					double d = 0.0;
					for (int c = 0; c < 3; ++c) d += std::abs(Level(got[p], c, eight) - Level(real[p], c, eight)) / 3.0;
					bool nearUi = false;
					float ignored[3];
					for (int o = -16; o <= 16 && !nearUi; o += 4) nearUi = x + o >= 0 && x + o < scene.W && scene.Interface(x + o, y, t, ignored) > 0.0f;
					double seen[2];
					scene.Lens(x, y, seen);
					seen[0] += x;
					seen[1] += y;
					const bool around = scene.InDisc(seen[0], seen[1], t - 1.0) || scene.InDisc(seen[0], seen[1], t) || scene.InDisc(seen[0], seen[1], t + 1.0);
					away[0] += d; count[0] += 1.0;
					ofPlace[i] += d;
					if (nearUi) { away[1] += d; count[1] += 1.0; }
					if (around && !nearUi) { away[2] += d; count[2] += 1.0; }
					if (own && !nearUi && scene.BesideDisc(seen[0], seen[1], t)) { away[4] += d; count[4] += 1.0; }
					if (!nearUi && !around && (std::max)(std::abs((x + 0.5) * 2.0 / scene.W - 1.0), std::abs((y + 0.5) * 2.0 / scene.H - 1.0)) > 0.85) { away[6] += d; count[6] += 1.0; }
					if (scene.shadow && !nearUi && !around)
					{
						bool in = false, out = false;
						for (const auto& [ox, oy] : { std::pair{ 0, 0 }, { -24, 0 }, { 24, 0 }, { 0, -24 }, { 0, 24 } }) (scene.Shadow(x + ox, y + oy) < 1.0 ? in : out) = true;
						if (in && out) { away[3] += d; count[3] += 1.0; }
					}
					if (scene.scope && !nearUi)
					{
						const bool on = scene.Scope(x + 0.5, y + 0.5);
						bool by = on;
						for (int o = -12; o <= 12 && !by; o += 2) by = scene.Scope(x + 0.5 + o, y + 0.5) || scene.Scope(x + 0.5, y + 0.5 + o);
						if (by) { away[5] += d; count[5] += 1.0; lines[!on] += d; ofLines[!on] += 1.0; }
					}
					if (!parts) continue;
					int of = scene.Part(x, y, t);
					const bool beside = of == 0;
					for (int o = 1; o <= 16 && of == 0; ++o)
						for (const auto& [ox, oy] : { std::pair{ o, 0 }, { -o, 0 }, { 0, o }, { 0, -o } })
							if (of == 0) of = scene.Part(x + ox, y + oy, t);
					if (of == 0) continue;
					double from[3]{}; // the scene without the interface; the next real frame; the scene and what the interface adds to the next one
					for (int c = 0; c < 3; ++c)
					{
						const double v = Level(got[p], c, eight), n = Level(next[p], c, eight), b = Level(bare[p], c, eight);
						from[0] += std::abs(v - b) / 3.0;
						from[1] += std::abs(v - n) / 3.0;
						from[2] += std::abs(v - (b + n - Level(bareNext[p], c, eight))) / 3.0;
					}
					double* to = part[of][beside];
					to[0] += 1.0;
					to[1] += d;
					for (int i2 = 0; i2 < 3; ++i2) to[2 + i2] += from[i2];
				}
		}
	}
	for (int i = 0; i < 7; ++i) away[i] /= (std::max)(count[i], 1.0);
	bool ok = failures == 0u && !late && old == 0u && unlike == 0u && skipsWrong == 0u;
	if (unlike != 0u) std::printf("FAIL: the game's menu\n");
	if (old != 0u) std::printf("FAIL: old pictures after a cut\n");
	if (skipsWrong != 0u) std::printf("FAIL: the mod doesn't tell rightly which frames aren't to be shown\n");
	if (green > 0.0)
	{
		const double of = 100.0 * greens[0][1] / (std::max)(greens[0][0] + greens[0][1], 1.0), rest = 100.0 * greens[1][1] / (std::max)(greens[1][0] + greens[1][1], 1.0);
		std::printf("  green: %.1f %% of the interface, %.2f %% of everything else\n", of, rest);
		if (of < green || rest > 3.0) { std::printf("FAIL: at least %.0f %% of the interface, and at most 3 %% of the rest\n", green); ok = false; }
	}
	std::printf("from the real picture: %.2f of 1023 everywhere, %.2f near the interface, %.2f around the disc (%u game frames to settle)\n", away[0], away[1], away[2], shown);
	std::printf("along the picture's edge: %.2f\n", away[6]);
	if (frames > 1u)
	{
		std::printf("everywhere, one place between the game's frames after the other:");
		for (const double d : ofPlace) std::printf(" %.2f", d * frames / (std::max)(count[0], 1.0));
		std::printf("\n");
	}
	if (scene.shadow) std::printf("around the shadow: %.2f\n", away[3]);
	if (own) std::printf("the scene beside the disc: %.2f\n", away[4]);
	if (scene.scope) std::printf("around the scope: %.2f, on its lines %.2f, beside them %.2f\n", away[5], lines[0] / (std::max)(ofLines[0], 1.0), lines[1] / (std::max)(ofLines[1], 1.0));
	std::printf("light and dark in turn: %.2f of 1023 on average over patches of %dx%d pixels, %.1f at most, %.2f %% of them by more than a hundredth\n",
		blinks / (std::max)(patches, 1.0), kPatch, kPatch, blinkMost, 100.0 * blinking / (std::max)(patches, 1.0));

	if (!cuts && (frames > 1u || evenMost >= 0.0))
	{
		EvenSteps steps;
		const auto add = [&](std::vector<float>& to, const std::vector<uint32_t>& picture) {
			for (uint32_t i = 0; i < EvenSteps::kRows; ++i)
				for (uint32_t x = 0; x < W; x += 2u)
				{
					const uint32_t v = picture[size_t(EvenSteps::Row(i, H)) * W + x];
					to.push_back(static_cast<float>((0.2126 * Level(v, 0, eight) + 0.7152 * Level(v, 1, eight) + 0.0722 * Level(v, 2, eight)) / 1023.0));
				}
		};
		scene.light = lit(before + kPairs);
		scene.look = look(before + kPairs);
		for (uint32_t k = before + 1u; k <= before + kPairs; ++k)
		{
			std::vector<float> light;
			add(light, Picture(scene, k - 1.0, eight, true));
			for (uint32_t i = 0; i < frames; ++i) add(light, taken[size_t(k - before - 1u) * frames + i]);
			add(light, Picture(scene, k, eight, true));
			(void)steps.Add(light.data(), light.size() / (frames + 2u), frames);
		}
		std::printf("the picture's steps:");
		for (uint32_t s = 0; s <= frames && steps.Pairs(); ++s) std::printf(" %.1f", steps.Share(s));
		std::printf(" %% of the way, %.2f off at most, in %u pairs\n", steps.Worst(), steps.Pairs());
		if (evenMost >= 0.0 && (steps.Pairs() == 0u || steps.Worst() > evenMost))
		{
			std::printf("FAIL: more than %.2f, or nothing that moves\n", evenMost);
			ok = false;
		}
		char every[8]{};
		if (evenMost >= 0.0 && GetEnvironmentVariableA("XEFG_STEPS", every, sizeof(every)) > 0u)
		{
			std::string last;
			for (const auto& entry : std::filesystem::directory_iterator(std::filesystem::absolute(dll).parent_path()))
				if (entry.path().extension() == ".log")
				{
					std::ifstream f(entry.path());
					for (std::string line; std::getline(f, line);)
						if (const size_t at = line.find("picture_steps "); at != std::string::npos) last = line.substr(at);
				}
			const size_t of = last.find("\"multiplier\":" + std::to_string(frames + 1u) + ","), at = last.find("\"worst\":");
			std::printf("the mod's log: %s\n", last.empty() ? "nothing" : last.c_str());
			if (of == std::string::npos || at == std::string::npos || std::atof(last.c_str() + at + 8) > evenMost)
			{
				std::printf("FAIL: that isn't %ux, or more than %.2f\n", frames + 1u, evenMost);
				ok = false;
			}
		}
	}

	if (parts)
		for (int of = 1; of < (scene.names ? 5 : 4); ++of)
			for (int beside = 0; beside < 2; ++beside)
			{
				const double* v = part[of][beside];
				const double n = (std::max)(v[0], 1.0);
				std::printf("  %s %-17s: %6.2f from the real picture, %6.2f from the scene without it, %6.2f from the next real frame, %6.2f from the scene and what the next frame's adds\n",
					beside ? "beside" : "in    ", of == 1 ? "the panel" : of == 2 ? "the translucent one" : of == 3 ? "the cross" : "the names", v[1] / n, v[2] / n, v[3] / n, v[4] / n);
			}

	for (uint32_t i = 0; i < frames; ++i)
	{
		const int nearest = static_cast<int>(std::min_element(moments[i].begin(), moments[i].end()) - moments[i].begin()) - kMoments / 2;
		if (nearest == 0) continue;
		std::printf("FAIL: frame %u of %u shows the scene %+.3f of a game frame from its time\n", i + 1u, frames, nearest / 8.0);
		ok = false;
	}

	if (!save.empty())
	{
		std::FILE* f = nullptr;
		if (fopen_s(&f, save.c_str(), "wb") == 0 && f)
		{
			std::fwrite(all.data(), 4u, all.size(), f);
			std::fclose(f);
		}
	}
	if (!against.empty())
	{
		std::vector<uint32_t> other(all.size());
		std::FILE* f = nullptr;
		if (fopen_s(&f, against.c_str(), "rb") != 0 || !f || std::fread(other.data(), 4u, other.size(), f) != other.size())
		{
			std::printf("FAIL: %s isn't there or of another size\n", against.c_str());
			ok = false;
		}
		else
		{
			double most = 0.0;
			uint64_t different = 0u, two = 0u;
			const size_t pixels = all.size() / (size_t(kPairs) * frames);
			std::vector<uint64_t> bits(frames); // pixels of each place that aren't the same bits
			const double level = eight ? 1023.0 / 255.0 : 1.0;
			for (size_t p = 0; p < all.size(); ++p)
			{
				double d = 0.0;
				for (int c = 0; c < 3; ++c) d = (std::max)(d, std::abs(Level(all[p], c, eight) - Level(other[p], c, eight)) / level);
				most = (std::max)(most, d);
				different += d > 0.5;
				two += d > 1.5;
				bits[p / pixels % frames] += all[p] != other[p];
			}
			for (uint32_t i = 0; exact && i < frames; ++i)
				if (bits[i] != 0u)
				{
					std::printf("FAIL: %llu pixels of place %u have other bits\n", static_cast<unsigned long long>(bits[i]), i + 1u);
					ok = false;
				}
			for (uint32_t i = 0; same != 0u && i < frames; ++i)
			{
				std::printf("place %u: %.3f %% of the pixels have other bits\n", i + 1u, 100.0 * double(bits[i]) / (double(pixels) * kPairs));
				if ((bits[i] == 0u) == (i + 1u == same)) continue;
				std::printf("FAIL: only place %u is to be the same\n", same);
				ok = false;
			}
			const double percent = 100.0 * double(two) / double(all.size());
			std::printf("against %s: at most %.0f levels, %.3f %% of the pixels differ, %.4f %% by two or more\n", against.c_str(), most, 100.0 * double(different) / double(all.size()), percent);
			if (atMostLevels >= 0.0 && (most > atMostLevels || percent > atMostPercent)) ok = false;
			if (percent < atLeast) { std::printf("FAIL: fewer than %.2f %%\n", atLeast); ok = false; }
		}
		if (f) std::fclose(f);
	}
	for (int i = 0; i < 7; ++i)
		if (better[i] >= 0.0 && away[i] > better[i])
		{
			std::printf("FAIL: %.2f away %s, more than %.2f\n", away[i], i == 0 ? "everywhere" : i == 1 ? "near the interface" : i == 2 ? "around the disc" : i == 3 ? "around the shadow" : i == 4 ? "beside the disc" : i == 5 ? "around the scope" : "along the picture's edge", better[i]);
			ok = false;
		}

	for (size_t i = 0; i < statuses.size(); ++i)
	{
		std::printf("the menu %s \"%s\"\n", said[i] ? "says" : "doesn't say", statuses[i].c_str());
		ok = ok && said[i];
	}
	if (addon)
	{
		std::printf("root signatures made longer: %u, left as they were: %u\n", LongerRoots::made, LongerRoots::asTheyWere);
		ok = ok && LongerRoots::made != 0u;
	}
	const uint64_t complaints = gpu.Complaints();
	ok = ok && complaints == 0u;
	if (lists && !vulkan)
	{
		const size_t vtables = static_cast<const Direct3D&>(gpu).Vtables();
		std::printf("%u command lists in turn, %zu vtables%s\n", lists, vtables, vtables > 8u ? "" : ": FAIL, more than eight are wanted");
		ok = ok && vtables > 8u;
	}
	if (listen || gpuBased) std::printf("%s errors: %llu\n", vulkan ? "validation" : "debug layer", static_cast<unsigned long long>(complaints));
	if (!ok || menu)
		for (const std::string& line : gPlugin.shown) std::printf("  menu: %s\n", line.c_str());

	if (!vulkan) // how XeFG's waits lie between its kernels: what it would bring to put them together (src/MfgPort/Wmma/BarrierCount.h)
		for (const auto& entry : std::filesystem::directory_iterator(std::filesystem::absolute(dll).parent_path()))
			if (entry.path().extension() == ".log")
			{
				std::ifstream f(entry.path());
				std::string last;
				for (std::string line; std::getline(f, line);)
					if (const size_t at = line.find("d3d12_barriers "); at != std::string::npos) last = line.substr(at);
				if (!last.empty()) std::printf("the mod's log: %s\n", last.c_str());
				if (const auto on = gPlugin.settings.find("skipwaits"); on != gPlugin.settings.end() && on->second == "1" && exact && last.find("\"collected\":true") == std::string::npos)
				{
					std::printf("FAIL: the barriers weren't put together\n");
					ok = false;
				}
			}

	if (scene.Turns()) // the scene's camera is right, and the mod has looked (src/CameraFit.h)
	{
		std::string last;
		for (const auto& entry : std::filesystem::directory_iterator(std::filesystem::absolute(dll).parent_path()))
			if (entry.path().extension() == ".log")
			{
				std::ifstream f(entry.path());
				for (std::string line; std::getline(f, line);)
					if (const size_t at = line.find("The game's camera "); at != std::string::npos && line.find("camera_fit: of ", at) != std::string::npos) last = line.substr(at);
			}
		float seen = 0.0f, left = 0.0f;
		const size_t of = last.find("camera_fit: of ");
		const bool is = of != std::string::npos && std::sscanf(last.c_str() + of, "camera_fit: of %f pixels of motion its turn leaves %f", &seen, &left) == 2 && left < 0.1f * seen &&
			last.find("wrong way") == std::string::npos && last.find("isn't") == std::string::npos;
		std::printf("the mod's log: %s%s\n", last.empty() ? "nothing of the game's camera" : last.c_str(), is ? "" : ": FAIL, it turns as the picture does");
		ok = ok && is;
	}

	gpu.Release();
	gpu.Wait();
	// The same once more with XeFG's barriers put together (SkipWaits): not a bit of the picture may change. After two of the workflow's runs, which save what they made
	if (const std::string kept = std::filesystem::path(save).filename().string(); ok && !vulkan && (kept == "usual.bin" || kept == "four.bin"))
	{
		std::wstring line = std::wstring(GetCommandLineW()) + L" -set SkipWaits=1 -save nul -exact -against \"" + std::filesystem::path(save).wstring() + L"\"";
		STARTUPINFOW start{ sizeof(start) };
		PROCESS_INFORMATION child{};
		DWORD code = 1u;
		// This run was short, and the mod would take it for one that crashed: DP4A Performance then stays off. The workflow takes the notes of it away before each of its runs, too
		std::vector<std::filesystem::path> notes;
		std::error_code none;
		for (const auto& entry : std::filesystem::recursive_directory_iterator(std::filesystem::absolute(dll).parent_path(), none)) notes.push_back(entry.path());
		if (const wchar_t* const local = _wgetenv(L"LOCALAPPDATA"))
			for (const auto& entry : std::filesystem::directory_iterator(std::filesystem::path(local) / L"dlssg-to-xefg", none)) notes.push_back(entry.path());
		for (const auto& note : notes)
			if (note.filename().wstring().find(L"latch") != std::wstring::npos && std::filesystem::is_regular_file(note, none)) std::filesystem::remove(note, none);
		std::printf("once more, with fewer waits:\n");
		std::fflush(stdout);
		if (CreateProcessW(nullptr, line.data(), nullptr, nullptr, TRUE, 0u, nullptr, nullptr, &start, &child))
		{
			if (WaitForSingleObject(child.hProcess, 600000u) != WAIT_OBJECT_0) TerminateProcess(child.hProcess, 1u);
			GetExitCodeProcess(child.hProcess, &code);
			CloseHandle(child.hThread);
			CloseHandle(child.hProcess);
		}
		ok = code == 0u;
		std::printf("once more, with fewer waits: %s\n", ok ? "the same bits" : "FAIL");
	}
	std::printf("%s\n", ok ? "OK" : "FAIL");
	std::fflush(stdout);
	TerminateProcess(GetCurrentProcess(), ok ? 0u : 1u); // the mod's threads may still be at it
	return 1;
}
