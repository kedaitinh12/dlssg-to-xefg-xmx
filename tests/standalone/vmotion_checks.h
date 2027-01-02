// SPDX-License-Identifier: GPL-3.0-or-later
//
// V Motion by itself (src/standalone/VMotion.h): on the scenes of frayxel_checks.h, whose motion is known at every point, beside what Optical F5Low finds there. And the
// frames that Frayxel makes from its vectors. Included by standalone_test.cpp, after frayxel_checks.h.

#include "../../src/standalone/PictureMotion.h"

namespace vmotion_checks
{
using namespace frayxel_checks;
using xemfg_standalone::PictureMotion;
using Encoding = OpticalFlowDx12::Encoding;

inline Encoding Of(DXGI_FORMAT f) { return f == DXGI_FORMAT_R10G10B10A2_UNORM ? Encoding::Pq : f == DXGI_FORMAT_R16G16B16A16_FLOAT ? Encoding::ScRgb : Encoding::Srgb; }
inline bool Show(Bench& bench, PictureMotion& motion, ID3D12Resource* picture, DXGI_FORMAT f)
{
	return motion.Dispatch(bench.list.Get(), picture, f, nullptr, DXGI_FORMAT_UNKNOWN, true, Of(f)) && bench.Run();
}

// The motion to the picture before, by one of the two, after a few pictures of the same scene
struct Found
{
	Off all, hidden; // hidden: what the older picture doesn't show
	double sign = 0.0; // how many per cent of the interface move
};
inline Found Find(Bench& bench, bool v, const Scene& scene, DXGI_FORMAT f, std::string& why)
{
	Found found;
	PictureMotion motion;
	const UINT w = static_cast<UINT>(scene.w), h = static_cast<UINT>(scene.h);
	if (!motion.Init(bench.device.Get(), why) || !motion.Use(v) || motion.IsVMotion() != v)
		return found;
	for (int i = 3; i >= 0; --i)
	{
		const auto picture = Upload(bench, Draw(scene.w, scene.h, [&](double x, double y, double* rgb) { scene.Color(x, y, 1.0 - i, rgb); }), w, h, f);
		if (!picture || !Show(bench, motion, picture.Get(), f))
		{
			why = motion.Error() + " at picture " + std::to_string(3 - i);
			return found;
		}
	}
	UINT pitch = 0u;
	const std::vector<BYTE> flow = motion.FlowValid() ? Download(bench, motion.Flow(), kRead, pitch) : std::vector<BYTE>{};
	if (flow.empty() || motion.Flow()->GetDesc().Format != DXGI_FORMAT_R16G16B16A16_FLOAT || motion.Flow()->GetDesc().Width != (w + 1u) / 2u)
	{
		why = "there is no motion";
		return found;
	}
	int moved = 0, all = 0;
	for (int y = 0; y < scene.h / 2; ++y)
		for (int x = 0; x < scene.w / 2; ++x)
		{
			const double px = x * 2 + 1.0, py = y * 2 + 1.0;
			double bx = 0.0, by = 0.0;
			scene.Before(px, py, 1.0, bx, by); // at 0. The pictures are one step apart, and the move goes on evenly but for a turn
			uint16_t t[4];
			std::memcpy(t, &flow[static_cast<size_t>(y) * pitch + x * 8u], 8u);
			const double fx = FromHalf(t[0]), fy = FromHalf(t[1]);
			if (scene.Interface(px, py))
			{
				++all;
				moved += std::hypot(fx, fy) > 1.0;
				continue;
			}
			const bool inside = bx >= 0.0 && by >= 0.0 && bx < scene.w && by < scene.h;
			const bool there = inside && !scene.Interface(bx, by) && scene.Disc(bx, by, 0.0) == scene.Disc(px, py, 1.0);
			(there ? found.all : found.hidden).Add(fx - (bx - px), fy - (by - py));
		}
	found.sign = all ? moved * 100.0 / all : 0.0;
	return found;
}

// A hand on the mouse turns the view one way and then the other: what the pair before did is no help then, and a vector that only comes part of the way is off by the same
// everywhere. What is measured is the middle one of all the errors along the way, in pixels. The pair before went as far, the other way
inline double Back(Bench& bench, double way, std::string& why)
{
	const Scene scene{ 640, 360, Move{ { way, 0.0 }, 0.0, { way, 0.0 }, 0.0 } };
	PictureMotion motion;
	if (!motion.Init(bench.device.Get(), why) || !motion.Use(true) || !motion.IsVMotion())
		return 100.0;
	for (const double t : { 2.0, 1.0, 0.0, 1.0 })
	{
		const auto picture = Upload(bench, Draw(scene.w, scene.h, [&](double x, double y, double* rgb) { scene.Color(x, y, t, rgb); }), 640u, 360u, DXGI_FORMAT_R8G8B8A8_UNORM);
		if (!picture || !Show(bench, motion, picture.Get(), DXGI_FORMAT_R8G8B8A8_UNORM))
		{
			why = motion.Error();
			return 100.0;
		}
	}
	UINT pitch = 0u;
	const std::vector<BYTE> flow = motion.FlowValid() ? Download(bench, motion.Flow(), kRead, pitch) : std::vector<BYTE>{};
	std::vector<double> off;
	for (int y = 4; y < 176 && !flow.empty(); ++y)
		for (int x = 12; x < 308; ++x)
		{
			const double px = x * 2 + 1.0, py = y * 2 + 1.0;
			double bx = 0.0, by = 0.0;
			scene.Before(px, py, 1.0, bx, by);
			if (scene.Interface(px, py) || scene.Interface(bx, by))
				continue;
			uint16_t t = 0u;
			std::memcpy(&t, &flow[static_cast<size_t>(y) * pitch + x * 8u], 2u);
			off.push_back(FromHalf(t) - (bx - px));
		}
	if (off.empty())
		return 100.0;
	std::nth_element(off.begin(), off.begin() + static_cast<ptrdiff_t>(off.size() / 2u), off.end());
	return std::fabs(off[off.size() / 2u]);
}

inline void Motion(Bench& bench)
{
	Off ours, theirs, oursHidden, theirsHidden;
	double oursSign = 0.0, theirsSign = 0.0;
	int scenes = 0;
	constexpr DXGI_FORMAT k8 = DXGI_FORMAT_R8G8B8A8_UNORM;
	for (const auto& [name, w, h, move, f] : { std::tuple{ "a slow view", 1280, 720, Move{ { 5.0, -2.0 }, 0.0, { -10.0, 4.0 }, 90.0 }, k8 },
			 std::tuple{ "a quick view", 1280, 720, Move{ { 46.0, 11.0 }, 0.0, { -10.0, 4.0 }, 90.0 }, k8 }, std::tuple{ "the view turns", 1280, 720, Move{ { 0.0, 0.0 }, 3.0, { 20.0, 0.0 }, 90.0 }, k8 },
			 std::tuple{ "a quick disc and a view that stands", 1280, 720, Move{ { 0.0, 0.0 }, 0.0, { 60.0, -30.0 }, 120.0 }, k8 },
			 std::tuple{ "HDR10, an odd size", 1283, 717, Move{ { 31.0, 7.0 }, 0.0, { -14.0, 4.0 }, 90.0 }, DXGI_FORMAT_R10G10B10A2_UNORM },
			 std::tuple{ "half floats", 1280, 720, Move{ { 31.0, 7.0 }, 0.0, { -14.0, 4.0 }, 90.0 }, DXGI_FORMAT_R16G16B16A16_FLOAT } })
	{
		const Scene scene{ w, h, move };
		std::string why, other;
		const Found v = Find(bench, true, scene, f, why), f5 = Find(bench, false, scene, f, other);
		char text[240];
		std::snprintf(text, sizeof(text), "%.1f %% off by more than a pixel, Optical F5Low %.1f. What was hidden: %.1f and %.1f. Of the interface %.1f and %.1f %% move%s", v.all.Wrong(), f5.all.Wrong(),
			v.hidden.Wrong(), f5.hidden.Wrong(), v.sign, f5.sign, (why.empty() ? other : why).c_str());
		Check((std::string("V Motion: ") + name).c_str(), v.all.all > 1000 && v.all.Wrong() < 12.0 && v.all.Wrong() < f5.all.Wrong() + 2.0, text);
		for (const auto& [from, to] : { std::pair{ &v.all, &ours }, std::pair{ &f5.all, &theirs }, std::pair{ &v.hidden, &oursHidden }, std::pair{ &f5.hidden, &theirsHidden } })
			to->sum += from->sum, to->all += from->all, to->wrong += from->wrong;
		oursSign += v.sign, theirsSign += f5.sign, ++scenes;
	}
	char text[240];
	std::snprintf(text, sizeof(text), "%.1f %% off by more than a pixel, Optical F5Low %.1f. What was hidden: %.1f and %.1f. Of the interface %.1f and %.1f %% move", ours.Wrong(), theirs.Wrong(),
		oursHidden.Wrong(), theirsHidden.Wrong(), oursSign / scenes, theirsSign / scenes);
	Check("V Motion is nearer to the scenes' motion", ours.Wrong() < theirs.Wrong() && oursHidden.Wrong() < theirsHidden.Wrong(), text);

	double worst = 0.0;
	std::string ways;
	for (const double way : { 0.7, 1.3, 2.6, 6.0, 15.0 })
	{
		const double off = Back(bench, way, ways);
		worst = (std::max)(worst, off);
		std::snprintf(text, sizeof(text), " %.3f at %.1f", off, way);
		ways += text;
	}
	Check("V Motion: a view that turns back", worst < 0.06, "the middle one is off by" + ways + " pixels");
}

// Frayxel's frame between two pictures, from its own vectors and from V Motion's, with the pictures before them
inline Image Frame(Bench& bench, bool v, const Scene& scene, DXGI_FORMAT f, bool cut = false)
{
	const UINT w = static_cast<UINT>(scene.w), h = static_cast<UINT>(scene.h);
	PictureMotion motion;
	std::string error;
	const auto generator = xemfg_standalone::MakeFrayxelGenerator(bench.device.Get(), true, true, true, true, true);
	const auto frame = bench.Make(D3D12_HEAP_TYPE_DEFAULT, w, h, f, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	if (!motion.Init(bench.device.Get(), error) || !motion.Use(v) || !frame || !generator->Create(bench.list.Get(), w, h, error))
		return {};
	motion.Want(false, true);
	xemfg_standalone::GeneratorInputs in{};
	in.width = w, in.height = h, in.pq = f == DXGI_FORMAT_R10G10B10A2_UNORM, in.restart = true;
	for (int i = 3; i >= 0; --i)
	{
		const auto picture = Upload(bench, Draw(scene.w, scene.h, [&](double x, double y, double* rgb) {
			scene.Color(x + (cut && i == 0 ? 3000.0 : 0.0), y, 1.0 - i, rgb);
			for (int c = 0; cut && c < 3; ++c)
				rgb[c] = i == 0 ? 0.5 + 0.5 * rgb[c] : 0.25 * rgb[c];
		}), w, h, f);
		if (!picture || (v && !motion.Dispatch(bench.list.Get(), picture.Get(), f, nullptr, DXGI_FORMAT_UNKNOWN, true, Of(f))))
			return {};
		in.picture = picture.Get();
		in.found = v && !in.restart ? motion.Pairs() : nullptr;
		if ((v && !in.restart && !in.found) || !generator->Make(bench.list.Get(), in, frame.Get(), 1u, 1u, cut ? 0.25f : 0.5f) || !bench.Run())
			return {};
		in.restart = false;
	}
	UINT pitch = 0u;
	const std::vector<BYTE> bytes = Download(bench, frame.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, pitch);
	Image image(bytes.empty() ? 0u : static_cast<size_t>(w) * h * 3u);
	for (UINT y = 0u; y < h && !bytes.empty(); ++y)
		for (UINT x = 0u; x < w; ++x)
			Get(f, &bytes[static_cast<size_t>(y) * pitch + x * Bytes(f)], &image[(static_cast<size_t>(y) * w + x) * 3u]);
	return image;
}
inline void Frames(Bench& bench)
{
	// Its own search hardly errs on such scenes, so there is nothing to win here. On drawn scenes with edges, holes and things that look alike it is (docs/STANDALONE.md)
	for (const auto& [name, move, f] : { std::tuple{ "", Move{ { 19.0, 6.0 }, 0.0, { -24.0, 9.0 }, 60.0 }, DXGI_FORMAT_R8G8B8A8_UNORM }, std::tuple{ ", quick", Move{ { 52.0, -4.0 }, 0.0, { -24.0, 9.0 }, 60.0 }, DXGI_FORMAT_R8G8B8A8_UNORM },
			 std::tuple{ ", turning", Move{ { 9.0, 5.0 }, 2.0, { -24.0, 9.0 }, 60.0 }, DXGI_FORMAT_R8G8B8A8_UNORM }, std::tuple{ ", HDR10", Move{ { 38.0, -4.0 }, 0.0, { -24.0, 9.0 }, 60.0 }, DXGI_FORMAT_R10G10B10A2_UNORM } })
	{
		const Scene scene{ 960, 540, move };
		const Image right = Draw(scene.w, scene.h, [&](double x, double y, double* rgb) { scene.Color(x, y, 0.5, rgb); });
		const double on = Apart(Frame(bench, true, scene, f), right), off = Apart(Frame(bench, false, scene, f), right);
		char text[120];
		std::snprintf(text, sizeof(text), "off by %.3f of 255, %.3f with Frayxel's own search", on, off);
		Check((std::string("V Motion: Frayxel's frames") + name).c_str(), on < 1.25 * off, text);
	}

	const Scene scene{ 640, 360, {} };
	const Image cut = Frame(bench, true, scene, DXGI_FORMAT_R8G8B8A8_UNORM, true);
	const Image before = Draw(640, 360, [&](double x, double y, double* rgb) { scene.Color(x, y, 0.0, rgb); for (int c = 0; c < 3; ++c) rgb[c] *= 0.25; });
	Check("V Motion: a cut has the nearer picture instead of a blend", Apart(cut, before) < 0.5, std::to_string(Apart(cut, before)));
}

// What the host does between: a picture that is only kept, a pause, another size, the other search. And how long one takes
inline void Turns(Bench& bench)
{
	const Scene scene{ 640, 360, {} }, tiny{ 64, 66, { { 3.0, 1.0 }, 0.0, { 0.0, 0.0 }, 5.0 } };
	constexpr DXGI_FORMAT f = DXGI_FORMAT_R8G8B8A8_UNORM;
	const auto at = [&](const Scene& s, double t) {
		return Upload(bench, Draw(s.w, s.h, [&](double x, double y, double* rgb) { s.Color(x, y, t, rgb); }), static_cast<UINT>(s.w), static_cast<UINT>(s.h), f);
	};
	const auto one = at(scene, 0.0), two = at(scene, 1.0), three = at(tiny, 0.0), four = at(tiny, 1.0);
	PictureMotion motion;
	std::string why, wrong;
	if (!one || !two || !three || !four || !motion.Init(bench.device.Get(), why) || !motion.Use(true))
	{
		Check("V Motion: what the host does between", false, why);
		return;
	}
	const auto step = [&](const char* what, ID3D12Resource* picture, bool valid) {
		if (!Show(bench, motion, picture, f) || motion.FlowValid() != valid || (motion.Pairs() != nullptr) != (valid && motion.IsVMotion()))
			wrong += std::string(wrong.empty() ? "" : ", ") + what;
	};
	motion.Want(true, true);
	step("the first picture", one.Get(), false);
	step("the second", two.Get(), true);
	motion.KeepOnly(true);
	step("one that is only kept", one.Get(), false);
	motion.KeepOnly(false);
	step("the one after it", two.Get(), true);
	motion.Reset();
	step("after a pause", one.Get(), false);
	step("and then", two.Get(), true);
	step("another size", three.Get(), false);
	step("its second", four.Get(), true);
	motion.Use(false);
	step("Optical F5Low's first", one.Get(), false);
	step("its second", two.Get(), true);
	motion.Use(true);
	step("V Motion again", one.Get(), false);
	step("and its second", two.Get(), true);
	Check("V Motion: what the host does between", wrong.empty(), wrong.empty() ? "" : "wrong: " + wrong);

	const Scene large{ 1280, 720, { { 14.0, -5.0 }, 0.0 } };
	const auto older = at(large, 0.0), newer = at(large, 1.0);
	ComPtr<ID3D12QueryHeap> clock;
	const D3D12_QUERY_HEAP_DESC q{ D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 2u, 0u };
	const auto times = bench.Make(D3D12_HEAP_TYPE_READBACK, 0, 0, DXGI_FORMAT_UNKNOWN, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, 16u);
	UINT64 ticks = 0u;
	if (!older || !newer || !times || FAILED(bench.device->CreateQueryHeap(&q, IID_PPV_ARGS(&clock))) || FAILED(bench.queue->GetTimestampFrequency(&ticks)))
		return;
	for (const auto& [name, v, flow, pairs] : { std::tuple{ "Optical F5Low", false, true, false }, std::tuple{ "V Motion, for XeFG", true, true, false }, std::tuple{ "V Motion, for Frayxel", true, false, true } })
	{
		motion.Use(v);
		motion.Want(flow, pairs);
		motion.Reset();
		std::vector<double> took;
		for (int i = 0; i < 12; ++i)
		{
			bench.list->EndQuery(clock.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0u);
			if (!motion.Dispatch(bench.list.Get(), i % 2 ? newer.Get() : older.Get(), f, nullptr, DXGI_FORMAT_UNKNOWN, true, Encoding::Srgb))
				return;
			bench.list->EndQuery(clock.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1u);
			bench.list->ResolveQueryData(clock.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0u, 2u, times.Get(), 0u);
			const UINT64* t = nullptr;
			if (!bench.Run() || FAILED(times->Map(0, nullptr, reinterpret_cast<void**>(const_cast<UINT64**>(&t)))))
				return;
			if (i > 2)
				took.push_back(static_cast<double>(t[1] - t[0]) * 1000.0 / static_cast<double>(ticks));
			times->Unmap(0, nullptr);
		}
		std::sort(took.begin(), took.end());
		std::printf("V Motion: 1280 x 720 on WARP, %-22s %.1f ms\n", name, took[took.size() / 2u]);
	}
}

inline void Run()
{
	Bench bench;
	if (!bench.Open())
	{
		Check("V Motion: the bench opens", false);
		return;
	}
	Motion(bench);
	Frames(bench);
	Turns(bench);
	upscale_checks::Messages(bench);
}
} // namespace vmotion_checks
