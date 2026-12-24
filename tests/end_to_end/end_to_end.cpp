// SPDX-License-Identifier: GPL-3.0-or-later
//
// This mod's dll with Intel's libxess_fg.dll, called as Streamline calls it, on a software renderer: Windows' for D3D12, Mesa's for Vulkan. The game
// is a made-up scene that is known at every moment, so what a generated frame should have been is known, too.
//
//   end_to_end <the mod's dll> [-vulkan] [-set Key=Value]... [-size 640x360] [-motion half|full] [-bits 10|8] [-depth inverted|normal] [-frames 1]
//              [-hudless] [-status text]... [-settle 60] [-save file] [-against file] [-atmost levels percent] [-better 4.5,12,30] [-menu] [-parts]
//              [-debug] [-gbv]
//
// -set       a setting by its name in OptiScaler.ini. The dll reads them once, so a run each
// -status    fails unless the mod's menu says this. It gets as many seconds for that as -settle says: the mod makes and learns things on the side
// -save      the frames, for another run's -against, which says how far they are apart, and with -atmost fails when it is more
// -better    fails unless they are nearer to the real ones than this: everywhere, near the interface, around the disc
// -menu      all that the menu says
// -parts     how far each part of the interface and what is beside it are from the real picture, and from what else could be there
// -debug     Direct3D's debug layer or Vulkan's validation listens, and fails for its errors. -gbv: with Direct3D's checks on the GPU as well

#include "direct3d.h"
#ifdef END_TO_END_VULKAN
#include "vulkan.h"
#endif
#include "../../src/optiscaler_plugin.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

// ---- The settings and the menu, which OptiScaler has in a game ------------------------------------------------------------------------------

struct OptiPlugin
{
	std::map<std::string, std::string> settings;
	OptiDrawTabFn draw = nullptr;
	void* user = nullptr;
	std::vector<std::string> shown; // what the tab says, a line for each widget. What is beside another one is on its line
	bool beside = false;
};

namespace
{
OptiPlugin gPlugin;

std::string Lower(std::string s)
{
	for (char& c : s) c = c >= 'A' && c <= 'Z' ? static_cast<char>(c + 32) : c;
	return s;
}
const std::string* Setting(const char* key)
{
	const auto it = gPlugin.settings.find(Lower(key ? key : ""));
	return it == gPlugin.settings.end() ? nullptr : &it->second;
}
void Show(const char* text)
{
	if (gPlugin.beside && !gPlugin.shown.empty()) gPlugin.shown.back() += std::string(" | ") + (text ? text : "");
	else gPlugin.shown.push_back(text ? text : "");
	gPlugin.beside = false;
}

OptiPluginApi MakeApi()
{
	OptiPluginApi a{};
	a.size = sizeof(a);
	a.version = OPTI_PLUGIN_API_VERSION;
	a.RegisterTab = [](OptiPlugin* p, const char*, const char*, OptiDrawTabFn draw, void* user) { if (!p->draw) { p->draw = draw; p->user = user; } return true; };
	a.Section = [](const char* t) { Show(t); };
	a.Separator = [] {};
	a.SameLine = [] { gPlugin.beside = true; };
	a.Spacing = [] {};
	a.Disabled = [](bool) {};
	a.ItemTooltip = [](const char*) {};
	a.ItemDeactivatedAfterEdit = [] { return false; };
	a.Text = [](const char* t) { Show(t); };
	a.TextDisabled = [](const char* t) { Show(t); };
	a.TextColored = [](float, float, float, float, const char* t) { Show(t); };
	a.Button = [](const char* t) { return t && t[0] == '>' && std::strstr(t, "##grp_") != nullptr; }; // opens what is folded up
	a.Checkbox = [](const char* t, bool* v) { Show(((*v ? "[x] " : "[ ] ") + std::string(t)).c_str()); return false; };
	a.SliderFloat = [](const char*, float*, float, float, const char*) { return false; };
	a.SliderInt = [](const char*, int32_t*, int32_t, int32_t, const char*) { return false; };
	a.Combo = [](const char* t, int32_t* v, const char* const* items, int32_t n, const bool*) {
		Show((std::string(t) + ": " + (*v >= 0 && *v < n ? items[*v] : "?")).c_str());
		return false;
	};
	a.InputText = [](const char*, char*, size_t) { return false; };
	a.ColorEdit = [](const char*, float*, bool) { return false; };
	a.IsMenuOpen = [] { return true; };
	a.GetBool = [](OptiPlugin*, const char* key, bool fallback) { const auto* v = Setting(key); return v ? *v == "1" || *v == "true" : fallback; };
	a.GetInt = [](OptiPlugin*, const char* key, int32_t fallback) { const auto* v = Setting(key); return v ? static_cast<int32_t>(std::atoi(v->c_str())) : fallback; };
	a.GetFloat = [](OptiPlugin*, const char* key, float fallback) { const auto* v = Setting(key); return v ? static_cast<float>(std::atof(v->c_str())) : fallback; };
	a.GetString = [](OptiPlugin*, const char* key, char* out, size_t bytes, const char* fallback) {
		const auto* v = Setting(key);
		if (out && bytes) std::snprintf(out, bytes, "%s", v ? v->c_str() : fallback ? fallback : "");
		return v != nullptr;
	};
	a.SetBool = [](OptiPlugin*, const char* key, bool v) { gPlugin.settings[Lower(key)] = v ? "true" : "false"; };
	a.SetInt = [](OptiPlugin*, const char* key, int32_t v) { gPlugin.settings[Lower(key)] = std::to_string(v); };
	a.SetFloat = [](OptiPlugin*, const char* key, float v) { gPlugin.settings[Lower(key)] = std::to_string(v); };
	a.SetString = [](OptiPlugin*, const char* key, const char* v) { gPlugin.settings[Lower(key)] = v ? v : ""; };
	a.ResetValue = [](OptiPlugin*, const char* key) { gPlugin.settings.erase(Lower(key)); };
	a.SaveSettings = [](OptiPlugin*) { return true; };
	a.Log = [](OptiPlugin*, OptiLogLevel, const char*) {};
	return a;
}

// ---- The mod's clock --------------------------------------------------------------------------------------------------------------------------

// Half a second without a frame is a pause in the game to the mod, and a software renderer can need that long for one. So it gets the game's time:
// 300 ms for each frame, which gets it over the two seconds that it waits here and there, and a little of what really passes, for whoever waits.
class GameTime
{
public:
	// chrono: the clock of std::chrono as well
	static void For(HMODULE mod, bool chrono)
	{
		QueryPerformanceFrequency(&second);
		QueryPerformanceCounter(&began);
		time = began.QuadPart;
		start = time - static_cast<LONGLONG>(GetTickCount64()) * second.QuadPart / 1000;
		auto* image = reinterpret_cast<uint8_t*>(mod);
		const auto* headers = reinterpret_cast<const IMAGE_NT_HEADERS*>(image + reinterpret_cast<const IMAGE_DOS_HEADER*>(image)->e_lfanew);
		const auto& imports = headers->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_IMPORT];
		for (auto* from = reinterpret_cast<const IMAGE_IMPORT_DESCRIPTOR*>(image + imports.VirtualAddress); from->Name; ++from)
		{
			const auto* name = reinterpret_cast<const IMAGE_THUNK_DATA*>(image + from->OriginalFirstThunk);
			auto* place = reinterpret_cast<IMAGE_THUNK_DATA*>(image + from->FirstThunk);
			for (; from->OriginalFirstThunk && name->u1.AddressOfData; ++name, ++place)
			{
				if (IMAGE_SNAP_BY_ORDINAL(name->u1.Ordinal)) continue;
				const char* is = reinterpret_cast<const IMAGE_IMPORT_BY_NAME*>(image + name->u1.AddressOfData)->Name;
				const auto ours = std::strcmp(is, "GetTickCount64") == 0 ? reinterpret_cast<ULONGLONG>(&Ticks) :
					chrono && std::strcmp(is, "QueryPerformanceCounter") == 0 ? reinterpret_cast<ULONGLONG>(&Counter) : 0u;
				if (!ours) continue;
				DWORD before = 0u;
				VirtualProtect(place, sizeof(*place), PAGE_READWRITE, &before);
				place->u1.Function = ours;
				VirtualProtect(place, sizeof(*place), before, &before);
				++places;
			}
		}
	}
	static void Frame()
	{
		AcquireSRWLockExclusive(&lock);
		time = Now() + second.QuadPart * 3 / 10;
		QueryPerformanceCounter(&began);
		ReleaseSRWLockExclusive(&lock);
	}
	static inline int places = 0;

private:
	static LONGLONG Now()
	{
		LARGE_INTEGER real;
		QueryPerformanceCounter(&real);
		return time + (real.QuadPart - began.QuadPart) / 16;
	}
	static BOOL WINAPI Counter(LARGE_INTEGER* to)
	{
		AcquireSRWLockShared(&lock);
		to->QuadPart = Now();
		ReleaseSRWLockShared(&lock);
		return TRUE;
	}
	static ULONGLONG WINAPI Ticks()
	{
		LARGE_INTEGER now;
		Counter(&now);
		return static_cast<ULONGLONG>((now.QuadPart - start) / (second.QuadPart / 1000));
	}
	static inline SRWLOCK lock = SRWLOCK_INIT;
	static inline LARGE_INTEGER second{}, began{};
	static inline LONGLONG time = 0, start = 0;
};

// ---- DLSS-G's parameters, as the standalone's (GeneratorXeFg.cpp) ---------------------------------------------------------------------------

class Parameters final : public NGXParameter
{
public:
	void Set(const char* n, unsigned long long v) override { Number(n, static_cast<double>(v), v); }
	void Set(const char* n, float v) override { Number(n, v, static_cast<unsigned long long>(static_cast<long long>(v))); }
	void Set(const char* n, double v) override { Number(n, v, static_cast<unsigned long long>(static_cast<long long>(v))); }
	void Set(const char* n, unsigned int v) override { Number(n, v, v); }
	void Set(const char* n, int v) override { Number(n, v, static_cast<unsigned long long>(static_cast<long long>(v))); }
	void Set(const char* n, ID3D11Resource* v) override { values[n] = { 0.0, 0u, v, true }; }
	void Set(const char* n, ID3D12Resource* v) override { values[n] = { 0.0, 0u, v, true }; }
	void Set(const char* n, void* v) override { values[n] = { 0.0, 0u, v, true }; }
	NGXResult Get(const char* n, unsigned long long* v) const override { return Whole(n, v); }
	NGXResult Get(const char* n, float* v) const override { return Real(n, v); }
	NGXResult Get(const char* n, double* v) const override { return Real(n, v); }
	NGXResult Get(const char* n, unsigned int* v) const override { return Whole(n, v); }
	NGXResult Get(const char* n, int* v) const override { return Whole(n, v); }
	NGXResult Get(const char* n, ID3D11Resource** v) const override { return Object(n, v); }
	NGXResult Get(const char* n, ID3D12Resource** v) const override { return Object(n, v); }
	NGXResult Get(const char* n, void** v) const override { return Object(n, v); }
	void Reset() override { values.clear(); }

private:
	struct Value
	{
		double real = 0.0;
		unsigned long long whole = 0u;
		void* object = nullptr;
		bool isObject = false;
	};
	void Number(const char* n, double real, unsigned long long whole) { values[n] = { real, whole, nullptr, false }; }
	const Value* Find(const char* n) const { const auto it = values.find(n); return it == values.end() ? nullptr : &it->second; }
	template <class T> NGXResult Whole(const char* n, T* v) const
	{
		const Value* x = Find(n);
		if (!x || x->isObject) return NGX_FAIL_INVALID_PARAMETER;
		*v = static_cast<T>(x->whole);
		return NGX_SUCCESS;
	}
	template <class T> NGXResult Real(const char* n, T* v) const
	{
		const Value* x = Find(n);
		if (!x || x->isObject) return NGX_FAIL_INVALID_PARAMETER;
		*v = static_cast<T>(x->real);
		return NGX_SUCCESS;
	}
	template <class T> NGXResult Object(const char* n, T** v) const
	{
		const Value* x = Find(n);
		if (!x || !x->isObject) return NGX_FAIL_INVALID_PARAMETER;
		*v = static_cast<T*>(x->object);
		return NGX_SUCCESS;
	}
	std::unordered_map<std::string, Value> values;
};

// ---- The scene: everything moves by a whole number of pixels a frame, a disc its own way, under an interface that stands still --------------

struct Scene
{
	int W = 640, H = 360;
	double pan[2] = { 12.0, 4.0 }, disc[2] = { -16.0, 4.0 };

	double Radius() const { return H / 6.0; }
	bool InDisc(double x, double y, double t) const
	{
		const double cx = W * 0.82 + disc[0] * t, cy = H * 0.42 + disc[1] * t;
		return (x - cx) * (x - cx) + (y - cy) * (y - cy) < Radius() * Radius();
	}
	void Color(double x, double y, double t, float* rgb) const
	{
		const bool own = InDisc(x, y, t);
		const double u = x - (own ? disc[0] : pan[0]) * t, v = y - (own ? disc[1] : pan[1]) * t;
		const double base = own ? 0.5 : 0.42;
		rgb[0] = static_cast<float>(base + 0.17 * std::sin(u * 0.31 + 0.9 * std::sin(v * 0.11)) + 0.14 * std::sin(u * 0.047 + v * 0.13));
		rgb[1] = static_cast<float>(base + 0.16 * std::sin(u * 0.23 + v * 0.17) + 0.14 * std::cos(u * 0.061 - v * 0.09) + (own ? 0.12 : 0.0));
		rgb[2] = static_cast<float>(base + 0.16 * std::cos(u * 0.19 - v * 0.27) + 0.14 * std::sin(u * 0.071 + v * 0.053) - (own ? 0.12 : 0.0));
	}
	// A panel with lines 1, a translucent one 2, a cross 3, nothing 0
	int Part(int x, int y) const
	{
		if (x >= 24 && x < 24 + W / 5 && y >= 24 && y < 64) return 1;
		if (x >= W - 24 - W / 5 && x < W - 24 && y >= H - 72 && y < H - 24) return 2;
		return (x == W / 2 && std::abs(y - H / 2) < 12) || (y == H / 2 && std::abs(x - W / 2) < 12) ? 3 : 0;
	}
	// How much of the interface there is, and its colour
	float Interface(int x, int y, float* rgb) const
	{
		switch (Part(x, y))
		{
		case 1: rgb[0] = rgb[1] = rgb[2] = y / 3 % 2 && x / 5 % 3 ? 0.95f : 0.05f; return 1.0f;
		case 2: rgb[0] = 0.1f; rgb[1] = 0.15f; rgb[2] = 0.2f; return 0.6f;
		case 3: rgb[0] = rgb[1] = rgb[2] = 1.0f; return 0.9f;
		default: return 0.0f;
		}
	}
};

uint32_t Pack(const float* rgb, bool eight)
{
	uint32_t v = eight ? 0xFF000000u : 0xC0000000u;
	const float most = eight ? 255.0f : 1023.0f;
	for (int i = 0; i < 3; ++i)
		v |= static_cast<uint32_t>(std::lround(std::clamp(rgb[i], 0.0f, 1.0f) * most)) << (i * (eight ? 8 : 10));
	return v;
}
// In levels of 1023, whatever the format is
double Level(uint32_t v, int i, bool eight) { return eight ? ((v >> (i * 8)) & 255u) * (1023.0 / 255.0) : double((v >> (i * 10)) & 1023u); }

std::vector<uint32_t> Picture(const Scene& s, double t, bool eight, bool withInterface)
{
	std::vector<uint32_t> out(size_t(s.W) * s.H);
	for (int y = 0; y < s.H; ++y)
		for (int x = 0; x < s.W; ++x)
		{
			float c[3], ui[3];
			s.Color(x + 0.5, y + 0.5, t, c);
			const float a = withInterface ? s.Interface(x, y, ui) : 0.0f;
			if (a > 0.0f)
				for (int i = 0; i < 3; ++i) c[i] += (ui[i] - c[i]) * a;
			out[size_t(y) * s.W + x] = Pack(c, eight);
		}
	return out;
}

struct Inputs
{
	uint32_t picture = 0u, hudless = 0u, motion = 0u, depth = 0u; // Gpu::Texture's
};

// Whether the mod's menu has it now
bool MenuSays(const std::string& text)
{
	gPlugin.shown.clear();
	gPlugin.beside = false;
	if (gPlugin.draw) gPlugin.draw(gPlugin.user);
	return std::any_of(gPlugin.shown.begin(), gPlugin.shown.end(), [&](const std::string& line) { return line.find(text) != std::string::npos; });
}
} // namespace

int main(int argc, char** argv)
{
	setvbuf(stdout, nullptr, _IONBF, 0);
	std::string dll, save, against;
	std::vector<std::string> statuses;
	Scene scene;
	bool full = false, eight = false, normal = false, hudless = false, vulkan = false, listen = false, gpuBased = false, menu = false, parts = false;
	uint32_t frames = 1u, settle = 60u;
	double atMostLevels = -1.0, atMostPercent = 0.0, better[3] = { -1.0, -1.0, -1.0 };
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
		else if (a == "-frames") frames = static_cast<uint32_t>(std::clamp(std::atoi(next()), 1, 3));
		else if (a == "-hudless") hudless = true;
		else if (a == "-settle") settle = static_cast<uint32_t>(std::atoi(next()));
		else if (a == "-save") save = next();
		else if (a == "-against") against = next();
		else if (a == "-atmost") { atMostLevels = std::atof(next()); atMostPercent = std::atof(next()); }
		else if (a == "-better") std::sscanf(next(), "%lf,%lf,%lf", &better[0], &better[1], &better[2]);
		else if (a == "-status") statuses.push_back(next());
		else if (a == "-menu") menu = true;
		else if (a == "-parts") parts = true;
		else if (a == "-debug") listen = true;
		else if (a == "-gbv") gpuBased = true;
		else if (a[0] == '-') { std::printf("FAIL: %s?\n", a.c_str()); return 2; }
		else dll = a;
	}

	gPlugin.settings["vulkanhooks"] = vulkan ? "true" : "false";
	const OptiPluginApi api = MakeApi();
	std::unique_ptr<Gpu> made;
#ifdef END_TO_END_VULKAN
	if (vulkan) made = std::make_unique<Vulkan>(listen);
#endif
	if (!vulkan) made = std::make_unique<Direct3D>(listen, gpuBased);
	if (!made) { std::printf("FAIL: built without Vulkan\n"); return 2; }
	Gpu& gpu = *made;
	const HMODULE mod = gpu.Start(dll.c_str(), [&](HMODULE module) {
		GameTime::For(module, vulkan);
		const auto init = reinterpret_cast<PFN_OptiPluginInit>(reinterpret_cast<void*>(GetProcAddress(module, OPTI_PLUGIN_INIT_NAME)));
		return GameTime::places && init && init(&api, &gPlugin);
	});
	if (!mod) { std::printf("FAIL: OptiPluginInit, or the dll has no GetTickCount64\n"); return 3; }

	const uint32_t W = static_cast<uint32_t>(scene.W), H = static_cast<uint32_t>(scene.H), mW = full ? W : (W + 1u) / 2u, mH = full ? H : (H + 1u) / 2u;
	Parameters params;
	params.Set("Width", W);
	params.Set("Height", H);
	if (const NGXResult r = gpu.Create(params); r != NGX_SUCCESS) { std::printf("FAIL: CreateFeature 0x%08x\n", r); return 3; }

	Inputs in[3];
	for (Inputs& f : in)
	{
		f.picture = gpu.Texture(W, H, Kind::Picture, eight);
		f.hudless = gpu.Texture(W, H, Kind::Hudless, eight);
		f.motion = gpu.Texture(mW, mH, Kind::Motion, eight);
		f.depth = gpu.Texture(mW, mH, Kind::Depth, eight);
	}
	std::vector<uint32_t> outputs(frames);
	for (uint32_t& o : outputs) o = gpu.Texture(W, H, Kind::Output, eight);

	const auto half = [](float f) { // -2048 .. 2048 in steps that a pixel's motion has
		uint32_t b;
		std::memcpy(&b, &f, 4u);
		const uint32_t e = (b >> 23) & 255u;
		return static_cast<uint16_t>(e < 113u ? (b >> 16) & 0x8000u : ((b >> 16) & 0x8000u) | ((e - 112u) << 10) | ((b >> 13) & 1023u));
	};
	// One of the game's frames at t, and the generated ones to the one before
	uint32_t ring = 0u, failures = 0u;
	const auto show = [&](double t, bool restart) {
		GameTime::Frame();
		const Inputs& f = in[ring++ % 3u];
		gpu.Begin();
		gpu.Upload(f.picture, Picture(scene, t, eight, true).data());
		if (hudless) gpu.Upload(f.hudless, Picture(scene, t, eight, false).data());
		std::vector<uint16_t> motion(size_t(mW) * mH * 2u);
		std::vector<float> depth(size_t(mW) * mH);
		for (uint32_t y = 0; y < mH; ++y)
			for (uint32_t x = 0; x < mW; ++x)
			{
				const size_t i = size_t(y) * mW + x;
				const bool own = scene.InDisc((x + 0.5) * W / mW, (y + 0.5) * H / mH, t);
				for (int k = 0; k < 2; ++k) motion[i * 2u + k] = half(static_cast<float>(-(own ? scene.disc : scene.pan)[k]));
				depth[i] = own != normal ? 0.6f : 0.2f;
			}
		gpu.Upload(f.motion, motion.data());
		gpu.Upload(f.depth, depth.data());
		gpu.Run();

		params.Reset();
		gpu.Give(params, "DLSSG.Backbuffer", f.picture);
		gpu.Give(params, "DLSSG.MVecs", f.motion);
		gpu.Give(params, "DLSSG.Depth", f.depth);
		if (hudless) gpu.Give(params, "DLSSG.HUDLess", f.hudless);
		params.Set("DLSSG.MvecScaleX", static_cast<float>(mW) / static_cast<float>(W));
		params.Set("DLSSG.MvecScaleY", static_cast<float>(mH) / static_cast<float>(H));
		params.Set("DLSSG.DepthInverted", normal ? 0u : 1u);
		params.Set("DLSSG.CameraMotionIncluded", 1u);
		params.Set("DLSSG.EnableInterp", 1u);
		params.Set("DLSSG.Reset", restart ? 1u : 0u);
		params.Set("DLSSG.MultiFrameCount", frames);
		params.Set("DLSSG.CameraNear", 0.1f);
		params.Set("DLSSG.CameraFar", 1000.0f);
		params.Set("DLSSG.CameraFOV", 1.0f);
		params.Set("DLSSG.CameraAspectRatio", static_cast<float>(W) / static_cast<float>(H));
		const char* const axes[4] = { "Pos", "Up", "Right", "Fwd" };
		const float vectors[4][3] = { { 0, 0, 0 }, { 0, 1, 0 }, { 1, 0, 0 }, { 0, 0, 1 } };
		for (int a = 0; a < 4; ++a)
			for (int c = 0; c < 3; ++c)
				params.Set((std::string("DLSSG.Camera") + axes[a] + "XYZ"[c]).c_str(), vectors[a][c]);
		for (uint32_t i = 1u; i <= frames; ++i)
		{
			params.Set("DLSSG.MultiFrameIndex", i);
			gpu.Give(params, "DLSSG.OutputInterpolated", outputs[i - 1u]);
			gpu.Begin();
			const NGXResult r = gpu.Evaluate(params);
			if (r != NGX_SUCCESS && failures++ < 4u) std::printf("  EvaluateFeature 0x%08x\n", r);
			gpu.Run();
		}
		gpu.Wait();
	};

	// Until the menu says what it should, and it has seen something of the game
	constexpr double kRound = 16.0;
	const ULONGLONG began = GetTickCount64();
	uint32_t shown = 0u;
	const auto settled = [&] { return std::all_of(statuses.begin(), statuses.end(), MenuSays); };
	for (; shown < 12u || (GetTickCount64() - began < settle * 1000u && !settled()); ++shown)
		show(std::fmod(shown, kRound), shown % static_cast<uint32_t>(kRound) == 0u);

	// The part that is looked at
	constexpr uint32_t kBefore = 10u, kPairs = 8u;
	std::vector<uint32_t> all;
	double away[3]{}, count[3]{}; // everywhere, near the interface, around the disc
	double part[4][2][5]{};       // [a part of the interface][in it, beside it][the count, from the real picture, from the others below]
	// How far the frame is from the scene's other moments, by some of its pixels: the nearest one says which moment it shows
	constexpr int kMoments = 25;
	std::vector<std::array<double, kMoments>> moments(frames);
	for (uint32_t k = 0; k <= kBefore + kPairs; ++k)
	{
		show(k, k == 0u);
		if (k <= kBefore) continue;
		for (uint32_t i = 0; i < frames; ++i)
		{
			const double t = k - 1.0 + (i + 1.0) / (frames + 1.0);
			const auto got = gpu.Read(outputs[i]);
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
						if (scene.Interface(x, y, ignored) > 0.0f) continue;
						scene.Color(x + 0.5, y + 0.5, t + (m - kMoments / 2) / 8.0, c);
						const uint32_t there = Pack(c, eight);
						for (int j = 0; j < 3; ++j) moments[i][m] += std::abs(Level(got[size_t(y) * W + x], j, eight) - Level(there, j, eight));
					}
			for (int y = 0; y < scene.H; ++y)
				for (int x = 0; x < scene.W; ++x)
				{
					const size_t p = size_t(y) * W + x;
					double d = 0.0;
					for (int c = 0; c < 3; ++c) d += std::abs(Level(got[p], c, eight) - Level(real[p], c, eight)) / 3.0;
					bool nearUi = false;
					float ignored[3];
					for (int o = -16; o <= 16 && !nearUi; o += 4) nearUi = x + o >= 0 && x + o < scene.W && scene.Interface(x + o, y, ignored) > 0.0f;
					const bool around = scene.InDisc(x, y, t - 1.0) || scene.InDisc(x, y, t) || scene.InDisc(x, y, t + 1.0);
					away[0] += d; count[0] += 1.0;
					if (nearUi) { away[1] += d; count[1] += 1.0; }
					if (around && !nearUi) { away[2] += d; count[2] += 1.0; }
					if (!parts) continue;
					int of = scene.Part(x, y);
					const bool beside = of == 0;
					for (int o = 1; o <= 16 && of == 0; ++o)
						for (const auto& [ox, oy] : { std::pair{ o, 0 }, { -o, 0 }, { 0, o }, { 0, -o } })
							if (of == 0) of = scene.Part(x + ox, y + oy);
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
	for (int i = 0; i < 3; ++i) away[i] /= (std::max)(count[i], 1.0);
	bool ok = failures == 0u;
	std::printf("from the real picture: %.2f of 1023 everywhere, %.2f near the interface, %.2f around the disc (%u game frames to settle)\n", away[0], away[1], away[2], shown);

	if (parts)
		for (int of = 1; of < 4; ++of)
			for (int beside = 0; beside < 2; ++beside)
			{
				const double* v = part[of][beside];
				const double n = (std::max)(v[0], 1.0);
				std::printf("  %s %-17s: %6.2f from the real picture, %6.2f from the scene without it, %6.2f from the next real frame, %6.2f from the scene and what the next frame's adds\n",
					beside ? "beside" : "in    ", of == 1 ? "the panel" : of == 2 ? "the translucent one" : "the cross", v[1] / n, v[2] / n, v[3] / n, v[4] / n);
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
			const double level = eight ? 1023.0 / 255.0 : 1.0;
			for (size_t p = 0; p < all.size(); ++p)
			{
				double d = 0.0;
				for (int c = 0; c < 3; ++c) d = (std::max)(d, std::abs(Level(all[p], c, eight) - Level(other[p], c, eight)) / level);
				most = (std::max)(most, d);
				different += d > 0.5;
				two += d > 1.5;
			}
			const double percent = 100.0 * double(two) / double(all.size());
			std::printf("against %s: at most %.0f levels, %.3f %% of the pixels differ, %.4f %% by two or more\n", against.c_str(), most, 100.0 * double(different) / double(all.size()), percent);
			if (atMostLevels >= 0.0 && (most > atMostLevels || percent > atMostPercent)) ok = false;
		}
		if (f) std::fclose(f);
	}
	for (int i = 0; i < 3; ++i)
		if (better[i] >= 0.0 && away[i] > better[i])
		{
			std::printf("FAIL: %.2f away %s, more than %.2f\n", away[i], i == 0 ? "everywhere" : i == 1 ? "near the interface" : "around the disc", better[i]);
			ok = false;
		}

	(void)MenuSays("");
	for (const std::string& s : statuses)
	{
		const bool there = MenuSays(s);
		std::printf("the menu %s \"%s\"\n", there ? "says" : "doesn't say", s.c_str());
		ok = ok && there;
	}
	const uint64_t complaints = gpu.Complaints();
	ok = ok && complaints == 0u;
	if (listen || gpuBased) std::printf("%s errors: %llu\n", vulkan ? "validation" : "debug layer", static_cast<unsigned long long>(complaints));
	if (!ok || menu)
		for (const std::string& line : gPlugin.shown) std::printf("  menu: %s\n", line.c_str());

	gpu.Release();
	gpu.Wait();
	std::printf("%s\n", ok ? "OK" : "FAIL");
	std::fflush(stdout);
	TerminateProcess(GetCurrentProcess(), ok ? 0u : 1u); // the mod's threads may still be at it
	return 1;
}
