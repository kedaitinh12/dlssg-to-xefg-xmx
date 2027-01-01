// SPDX-License-Identifier: GPL-3.0-or-later
//
// This mod's dll on what a game really gave frame generation, as tools/ReadRecording.py wrote it out of a recording. The recording has every frame of the
// game's, and the mod gets every second one: what it generates between two of them is compared with the one that the game had there.
//
//   recording <the mod's dll> <folder> [-set Key=Value]... [-rounds 3] [-status text]... [-atmost everywhere,where it parts] [-save file] [-card] [-debug]
//
// -rounds  how often the frames are gone through, as the mod makes and learns things on the side. Only the last round is compared
// -status  a round more, up to 20, until the mod's menu says this, and fails if it never does
// -atmost  fails if the frames are farther from the game's own than this, in levels of 1023
// -save    the generated frames one after the other, 32 bits for a pixel
// -card    on the machine's graphics card in place of WARP
// -record  presses the menu's "Record 8 frames" before the last round, and waits until that is written. The folder's name goes into this file
// -report  presses the menu's "Make a report to send" behind the last round, and waits until that is written. Where it is goes into this file (report_test.py)
//
// Not every frame can be told: where the game's frames came unevenly the one between wasn't in the middle, and a generated one always is.

#include "clock.h"
#include "direct3d.h"
#include "host.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace
{
struct Frame
{
	int reset = 0, inverted = 0, hdr = 0;
	float nearest = 0.1f, farthest = 1000.0f, fov = 0.0f, camera[12]{}; // where it is, up, to the right, ahead
	double share = 0.5; // where the one before it that isn't given was between the two
	std::vector<uint32_t> picture, hudless, truth;
	std::vector<uint8_t> motion, depth;
};
struct Recording
{
	uint32_t W = 0u, H = 0u, mW = 0u, mH = 0u, dW = 0u, dH = 0u;
	int bits = 10, hudless = 0, between = 0;
	std::vector<Frame> frames;
};

template <class T> bool Fill(const std::string& path, std::vector<T>& to, size_t count)
{
	std::ifstream f(path, std::ios::binary);
	to.resize(count);
	return f && f.read(reinterpret_cast<char*>(to.data()), static_cast<std::streamsize>(count * sizeof(T)));
}

bool Open(const std::string& folder, Recording& r)
{
	std::ifstream f(folder + "/recording.txt");
	std::string line;
	size_t count = 0u;
	while (std::getline(f, line))
	{
		std::istringstream s(line);
		std::string word;
		s >> word;
		if (word == "size") s >> r.W >> r.H;
		else if (word == "bits") s >> r.bits;
		else if (word == "motion") s >> r.mW >> r.mH;
		else if (word == "depth") s >> r.dW >> r.dH;
		else if (word == "hudless") s >> r.hudless;
		else if (word == "between") s >> r.between;
		else if (word == "frames") s >> count;
		else if (word == "frame")
		{
			Frame n;
			s >> n.reset >> n.inverted >> n.hdr >> n.nearest >> n.farthest >> n.fov;
			for (float& v : n.camera) s >> v;
			s >> n.share;
			r.frames.push_back(std::move(n));
		}
		if (s.fail()) { std::printf("FAIL: %s\n", line.c_str()); return false; }
	}
	if (!r.W || !r.mW || !r.dW || r.frames.size() != count || count < 2u) { std::printf("FAIL: %s/recording.txt\n", folder.c_str()); return false; }
	const size_t all = size_t(r.W) * r.H;
	for (size_t i = 0; i < count; ++i)
	{
		Frame& n = r.frames[i];
		const std::string at = folder + "/" + std::to_string(i);
		if (!Fill(at + ".picture", n.picture, all) || (r.hudless && !Fill(at + ".hudless", n.hudless, all)) || !Fill(at + ".motion", n.motion, size_t(r.mW) * r.mH * 4u) ||
			!Fill(at + ".depth", n.depth, size_t(r.dW) * r.dH * 4u) || (r.between == 1 && i > 0u && !Fill(at + ".truth", n.truth, all)))
		{
			std::printf("FAIL: frame %zu isn't whole\n", i);
			return false;
		}
	}
	return true;
}

double Level(uint32_t v, int i, bool eight) { return eight ? ((v >> (i * 8)) & 255u) * (1023.0 / 255.0) : double((v >> (i * 10)) & 1023u); }

float Half(const uint8_t* p)
{
	uint16_t v;
	std::memcpy(&v, p, 2u);
	const float m = static_cast<float>(v & 1023u);
	const int e = (v >> 10) & 31;
	const float is = e == 0 ? std::ldexp(m, -24) : e == 31 ? 0.0f : std::ldexp(m + 1024.0f, e - 25);
	return v & 0x8000u ? -is : is;
}

// Where things part: the motion of what is a few pixels away is another one
std::vector<uint8_t> Parting(const Recording& r, const Frame& f)
{
	const double sx = double(r.W) / r.mW, sy = double(r.H) / r.mH;
	const auto at = [&](int x, int y, int c) { return Half(f.motion.data() + (size_t(std::clamp(y, 0, int(r.mH) - 1)) * r.mW + std::clamp(x, 0, int(r.mW) - 1)) * 4u + c * 2u); };
	const int nx = (std::max)(1, static_cast<int>(std::lround(8.0 / sx))), ny = (std::max)(1, static_cast<int>(std::lround(8.0 / sy)));
	std::vector<uint8_t> coarse(size_t(r.mW) * r.mH), out(size_t(r.W) * r.H);
	for (int y = 0; y < int(r.mH); ++y)
		for (int x = 0; x < int(r.mW); ++x)
			for (const auto& [ox, oy] : { std::pair{ -nx, 0 }, { nx, 0 }, { 0, -ny }, { 0, ny } })
				if (std::hypot((at(x + ox, y + oy, 0) - at(x, y, 0)) * sx, (at(x + ox, y + oy, 1) - at(x, y, 1)) * sy) > 2.0)
					coarse[size_t(y) * r.mW + x] = 1u;
	for (uint32_t y = 0; y < r.H; ++y)
		for (uint32_t x = 0; x < r.W; ++x)
			out[size_t(y) * r.W + x] = coarse[size_t(y * r.mH / r.H) * r.mW + x * r.mW / r.W];
	return out;
}

struct Away
{
	double all = 0.0, squares = 0.0, parting = 0.0, count = 0.0, countParting = 0.0;
	void Add(double levels, double square, bool parts)
	{
		all += levels;
		squares += square;
		count += 1.0;
		if (parts) { parting += levels; countParting += 1.0; }
	}
	void Add(const Away& o) { all += o.all; squares += o.squares; parting += o.parting; count += o.count; countParting += o.countParting; }
	double Everywhere() const { return all / (std::max)(count, 1.0); }
	double Parts() const { return parting / (std::max)(countParting, 1.0); }
	double Decibels() const { return squares > 0.0 ? 10.0 * std::log10(1023.0 * 1023.0 * count / squares) : 99.0; }
};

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
	std::string dll, folder, save, record, report;
	std::vector<std::string> statuses;
	double most[2] = { -1.0, -1.0 };
	int rounds = 3;
	bool card = false, listen = false;
	gPlugin.settings = { { "overlap", "0" }, { "xefghostmode", "1" }, { "hudtiermodeversion", "2" }, { "vulkanhooks", "false" } };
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
		else if (a == "-rounds") rounds = std::clamp(std::atoi(next()), 1, 100);
		else if (a == "-status") statuses.push_back(next());
		else if (a == "-atmost") { if (std::sscanf(next(), "%lf,%lf", &most[0], &most[1]) != 2) return 2; }
		else if (a == "-save") save = next();
		else if (a == "-card") card = true;
		else if (a == "-record") record = next();
		else if (a == "-report") report = next();
		else if (a == "-debug") listen = true;
		else if (a[0] == '-') { std::printf("FAIL: %s?\n", a.c_str()); return 2; }
		else (dll.empty() ? dll : folder) = a;
	}
	Recording r;
	if (!Open(folder, r)) return 2;
	const bool eight = r.bits == 8;
	std::printf("%zu frames of %ux%u, motion vectors %ux%u, depth %ux%u%s\n", r.frames.size(), r.W, r.H, r.mW, r.mH, r.dW, r.dH, r.hudless ? ", with a picture without the interface" : "");

	const OptiPluginApi api = MakeApi();
	Direct3D gpu(listen, false, false, card);
	const HMODULE mod = gpu.Start(dll.c_str(), [&](HMODULE module) {
		if (!card) GameTime::For(module, false);
		const auto init = reinterpret_cast<PFN_OptiPluginInit>(reinterpret_cast<void*>(GetProcAddress(module, OPTI_PLUGIN_INIT_NAME)));
		return (card || GameTime::places) && init && init(&api, &gPlugin);
	});
	if (!mod) { std::printf("FAIL: OptiPluginInit, or the dll has no GetTickCount64\n"); return 3; }
	Parameters params;
	params.Set("Width", r.W);
	params.Set("Height", r.H);
	if (const NGXResult made = gpu.Create(params); made != NGX_SUCCESS) { std::printf("FAIL: CreateFeature 0x%08x\n", made); return 3; }
	struct Inputs { uint32_t picture, hudless, motion, depth; } in[3];
	for (Inputs& f : in)
		f = { gpu.Texture(r.W, r.H, Kind::Picture, eight), gpu.Texture(r.W, r.H, Kind::Hudless, eight), gpu.Texture(r.mW, r.mH, Kind::Motion, eight), gpu.Texture(r.dW, r.dH, Kind::Depth, eight) };
	const uint32_t output = gpu.Texture(r.W, r.H, Kind::Output, eight);

	uint32_t ring = 0u, failures = 0u;
	const auto show = [&](const Frame& f) {
		if (!card) GameTime::Frame();
		const Inputs& to = in[ring++ % 3u];
		gpu.Begin();
		gpu.Upload(to.picture, f.picture.data());
		if (r.hudless) gpu.Upload(to.hudless, f.hudless.data());
		gpu.Upload(to.motion, f.motion.data());
		gpu.Upload(to.depth, f.depth.data());
		gpu.Run();
		params.Reset();
		gpu.Give(params, "DLSSG.Backbuffer", to.picture);
		gpu.Give(params, "DLSSG.MVecs", to.motion);
		gpu.Give(params, "DLSSG.Depth", to.depth);
		if (r.hudless) gpu.Give(params, "DLSSG.HUDLess", to.hudless);
		params.Set("DLSSG.MvecScaleX", 1.0f); // they are in the texture's pixels
		params.Set("DLSSG.MvecScaleY", 1.0f);
		params.Set("DLSSG.DepthInverted", static_cast<unsigned int>(f.inverted));
		params.Set("DLSSG.ColorBuffersHDR", static_cast<unsigned int>(f.hdr));
		params.Set("DLSSG.CameraMotionIncluded", 1u);
		params.Set("DLSSG.EnableInterp", 1u);
		params.Set("DLSSG.Reset", static_cast<unsigned int>(f.reset));
		params.Set("DLSSG.MultiFrameCount", 1u);
		params.Set("DLSSG.MultiFrameIndex", 1u);
		params.Set("DLSSG.CameraNear", f.nearest);
		params.Set("DLSSG.CameraFar", f.farthest);
		params.Set("DLSSG.CameraFOV", f.fov);
		params.Set("DLSSG.CameraAspectRatio", static_cast<float>(r.W) / static_cast<float>(r.H));
		const char* const axes[4] = { "Pos", "Up", "Right", "Fwd" };
		for (int v = 0; v < 12; ++v) params.Set((std::string("DLSSG.Camera") + axes[v / 3] + "XYZ"[v % 3]).c_str(), f.camera[v]);
		gpu.Give(params, "DLSSG.OutputInterpolated", output);
		gpu.Begin();
		if (const NGXResult is = gpu.Evaluate(params); is != NGX_SUCCESS && failures++ < 4u) std::printf("  EvaluateFeature 0x%08x\n", is);
		gpu.Run();
		gpu.Wait();
	};

	const auto settled = [&] { return std::all_of(statuses.begin(), statuses.end(), MenuSays); };
	int round = 1;
	for (; round < rounds || (round < rounds + 20 && !settled()); ++round)
		for (const Frame& f : r.frames) show(f);
	bool ok = true;
	if (!record.empty())
	{
		gPlugin.press = "Record 8 frames##Recording";
		if (!MenuSays("it begins with the next frame")) { std::printf("FAIL: the menu doesn't take the press\n"); ok = false; }
	}
	std::vector<std::vector<uint32_t>> made(r.frames.size());
	for (size_t i = 0; i < r.frames.size(); ++i)
	{
		show(r.frames[i]);
		if (i > 0u && !r.frames[i].reset) made[i] = gpu.Read(output);
	}
	ok = ok && failures == 0u;
	if (!record.empty())
	{
		for (int i = 0; i < 600 && !MenuSays("recorded, ") && !MenuSays("nothing was recorded"); ++i) Sleep(100);
		std::string in;
		for (const std::string& line : gPlugin.shown)
			if (const size_t at = line.find(" MB in "); line.rfind("recorded, ", 0) == 0 && at != std::string::npos) in = line.substr(at + 7);
			else if (line.rfind("nothing was recorded", 0) == 0) std::printf("  %s\n", line.c_str());
		std::printf("recorded in \"%s\"\n", in.c_str());
		std::ofstream(record, std::ios::binary) << in;
		ok = ok && !in.empty();
	}
	if (!report.empty())
	{
		gPlugin.press = "Make a report to send##Report";
		MenuSays("");
		for (int i = 0; i < 600 && !MenuSays("the report is written, ") && !MenuSays("no report: "); ++i) Sleep(100);
		std::string file;
		for (const std::string& line : gPlugin.shown) // it's the last on its line
			if (const size_t written = line.find("the report is written, "); written != std::string::npos) file = line.substr(line.find(": ", written) + 2);
			else if (const size_t none = line.find("no report: "); none != std::string::npos) std::printf("  %s\n", line.c_str() + none);
		std::printf("the report is \"%s\"\n", file.c_str());
		std::ofstream(report, std::ios::binary) << file;
		ok = ok && !file.empty() && gPlugin.press.empty();
	}
	for (const std::string& s : statuses)
	{
		const bool says = MenuSays(s);
		std::printf("the menu %s \"%s\"\n", says ? "says" : "doesn't say", s.c_str());
		ok = ok && says;
	}

	// The mod's frame, and what else could be there: the two frames around it laid over each other
	Away total, blended;
	uint32_t compared = 0u, uneven = 0u;
	for (size_t i = 1; i < r.frames.size(); ++i)
	{
		const Frame& f = r.frames[i];
		if (made[i].empty() || f.truth.empty()) continue;
		if (std::abs(f.share - 0.5) > 0.1) { ++uneven; continue; }
		const auto parts = Parting(r, f);
		Away here, there;
		for (size_t p = 0; p < made[i].size(); ++p)
		{
			double off[2]{}, square[2]{};
			for (int c = 0; c < 3; ++c)
			{
				const double real = Level(f.truth[p], c, eight), d = std::abs(Level(made[i][p], c, eight) - real);
				const double b = std::abs((Level(r.frames[i - 1u].picture[p], c, eight) + Level(f.picture[p], c, eight)) / 2.0 - real);
				off[0] += d / 3.0;
				square[0] += d * d / 3.0;
				off[1] += b / 3.0;
				square[1] += b * b / 3.0;
			}
			here.Add(off[0], square[0], parts[p] != 0u);
			there.Add(off[1], square[1], parts[p] != 0u);
		}
		std::printf("  frame %2zu: %6.2f of 1023 everywhere, %6.2f where things part, %5.2f dB. A blend %6.2f, %6.2f, %5.2f dB\n", i, here.Everywhere(), here.Parts(), here.Decibels(), there.Everywhere(),
			there.Parts(), there.Decibels());
		total.Add(here);
		blended.Add(there);
		++compared;
	}
	std::printf("from the game's own frames: %.2f of 1023 everywhere, %.2f where things part, %.2f dB over %u frames. A blend: %.2f, %.2f, %.2f dB\n", total.Everywhere(), total.Parts(), total.Decibels(), compared,
		blended.Everywhere(), blended.Parts(), blended.Decibels());
	if (uneven) std::printf("%u more weren't in the middle between their neighbours\n", uneven);
	if (r.between == 1 && !compared) { std::printf("FAIL: no frame could be compared\n"); ok = false; }
	if (most[0] >= 0.0 && (total.Everywhere() > most[0] || total.Parts() > most[1])) { std::printf("FAIL: more than %.2f or %.2f\n", most[0], most[1]); ok = false; }
	if (!save.empty())
	{
		std::ofstream f(save, std::ios::binary);
		for (const auto& m : made) f.write(reinterpret_cast<const char*>(m.data()), static_cast<std::streamsize>(m.size() * 4u));
		if (!f) { std::printf("FAIL: %s\n", save.c_str()); ok = false; }
	}
	const uint64_t complaints = gpu.Complaints();
	if (listen) std::printf("debug layer errors: %llu\n", static_cast<unsigned long long>(complaints));
	ok = ok && complaints == 0u;
	if (!ok)
		for (const std::string& line : gPlugin.shown) std::printf("  menu: %s\n", line.c_str());
	gpu.Release();
	gpu.Wait();
	std::printf("%s\n", ok ? "OK" : "FAIL");
	std::fflush(stdout);
	TerminateProcess(GetCurrentProcess(), ok ? 0u : 1u); // the mod's threads may still be at it
	return 1;
}
