// SPDX-License-Identifier: GPL-3.0-or-later
//
// Frayxel by itself (src/standalone/Frayxel.h and GeneratorFrayxel.cpp): pictures of a scene that is known at every point and time, the frames
// between them against that scene, and the motion that is found against the true one, beside what the host's optical flow finds. Included by
// standalone_test.cpp, after upscale_checks.h.

#include "../../src/standalone/Dx12.h"
#include "../../src/standalone/Frayxel.h"
#include "../../src/standalone/Generator.h"
#include "../../src/standalone/PacerPolicy.h"
#include "../../third_party/optical_f5low/OpticalFlow_Dx12.h"
#include "XemfgFrayxelEdge.h"
#include "XemfgFrayxelEdgeHdr.h"
#include "XemfgSceneMotion.h"

namespace frayxel_checks
{
using upscale_checks::Bench;
constexpr auto kRead = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
constexpr int kSign[4] = { 40, 30, 150, 56 }; // the interface: it stands still

// From one picture to the next: the view goes along and turns, and a disc goes its own way in front of it
struct Move
{
	double pan[2] = { 12.0, -6.0 }, turn = 0.0; // pixels, degrees
	double disc[2] = { -24.0, 9.0 }, radius = 60.0;
};

inline double Cell(int x, int y, uint32_t seed)
{
	uint32_t h = static_cast<uint32_t>(x) * 374761393u + static_cast<uint32_t>(y) * 668265263u + seed * 2246822519u;
	h = (h ^ (h >> 13)) * 1274126177u;
	return ((h ^ (h >> 16)) & 0xFFFFu) / 65535.0;
}
inline double Noise(double x, double y, uint32_t seed)
{
	const double fx = std::floor(x), fy = std::floor(y), u = x - fx, v = y - fy, a = u * u * (3.0 - 2.0 * u), b = v * v * (3.0 - 2.0 * v);
	const int i = static_cast<int>(fx), j = static_cast<int>(fy);
	return (Cell(i, j, seed) * (1.0 - a) + Cell(i + 1, j, seed) * a) * (1.0 - b) + (Cell(i, j + 1, seed) * (1.0 - a) + Cell(i + 1, j + 1, seed) * a) * b;
}
inline double Texture(double x, double y, uint32_t seed) // as large as leaves, stones and walls
{
	return 0.5 * Noise(x / 37.0, y / 37.0, seed) + 0.3 * Noise(x / 13.0, y / 13.0, seed + 1u) + 0.2 * Noise(x / 5.0, y / 5.0, seed + 2u);
}

struct Scene
{
	int w, h;
	Move move;

	bool Interface(double x, double y) const { return x >= kSign[0] && x < kSign[2] && y >= kSign[1] && y < kSign[3]; }
	bool Disc(double x, double y, double t) const { return std::hypot(x - w * 0.55 - move.disc[0] * t, y - h * 0.5 - move.disc[1] * t) < move.radius; }
	// Where what is here at t was at 0
	void Before(double x, double y, double t, double& bx, double& by) const
	{
		bx = x;
		by = y;
		if (Interface(x, y))
			return;
		if (Disc(x, y, t))
		{
			bx -= move.disc[0] * t;
			by -= move.disc[1] * t;
			return;
		}
		const double a = -move.turn * t * 3.14159265358979 / 180.0, px = x - w * 0.5 - move.pan[0] * t, py = y - h * 0.5 - move.pan[1] * t;
		bx = std::cos(a) * px - std::sin(a) * py + w * 0.5;
		by = std::sin(a) * px + std::cos(a) * py + h * 0.5;
	}
	void Color(double x, double y, double t, double* rgb) const
	{
		double bx = 0.0, by = 0.0;
		Before(x, y, t, bx, by);
		if (Interface(x, y))
		{
			rgb[0] = rgb[1] = rgb[2] = static_cast<int>(x) / 4 % 2 ? 0.95 : 0.1;
			return;
		}
		const bool disc = Disc(x, y, t);
		const double v = Texture(bx + 500.0, by + 500.0, disc ? 7u : 1u);
		rgb[0] = disc ? 0.3 + 0.6 * v : 0.05 + 0.75 * v;
		rgb[1] = disc ? 0.2 + 0.5 * v : 0.05 + 0.8 * v;
		rgb[2] = disc ? 0.1 + 0.4 * v : 0.1 + 0.6 * v;
	}
};

inline uint16_t ToHalf(double value)
{
	const float v = static_cast<float>(value);
	uint32_t b;
	std::memcpy(&b, &v, 4u);
	const uint32_t e = (b >> 23) & 255u;
	return static_cast<uint16_t>(e < 113u ? 0u : ((b >> 16) & 0x8000u) | ((e - 112u) << 10) | ((b >> 13) & 1023u));
}
inline double FromHalf(uint16_t h)
{
	const int e = (h >> 10) & 31, m = h & 1023;
	const double v = e == 0 ? std::ldexp(m, -24) : std::ldexp(m + 1024, e - 25);
	return (h & 0x8000) ? -v : v;
}

// A picture's bytes. Half floats are light, of which 1 is 80 nits: twice the scene's values, squared
inline void Put(DXGI_FORMAT f, BYTE* p, const double* rgb)
{
	if (f == DXGI_FORMAT_R8G8B8A8_UNORM)
	{
		for (int c = 0; c < 3; ++c)
			p[c] = static_cast<BYTE>(std::lround(rgb[c] * 255.0));
		p[3] = 255;
	}
	else if (f == DXGI_FORMAT_R10G10B10A2_UNORM)
	{
		const auto v = [&](int c) { return static_cast<uint32_t>(std::lround(rgb[c] * 1023.0)); };
		const uint32_t all = v(0) | (v(1) << 10) | (v(2) << 20) | (3u << 30);
		std::memcpy(p, &all, 4u);
	}
	else
	{
		uint16_t v[4] = { 0, 0, 0, ToHalf(1.0) };
		for (int c = 0; c < 3; ++c)
			v[c] = ToHalf(4.0 * rgb[c] * rgb[c]);
		std::memcpy(p, v, 8u);
	}
}
inline void Get(DXGI_FORMAT f, const BYTE* p, double* rgb)
{
	if (f == DXGI_FORMAT_R8G8B8A8_UNORM)
		for (int c = 0; c < 3; ++c)
			rgb[c] = p[c] / 255.0;
	else if (f == DXGI_FORMAT_R10G10B10A2_UNORM)
	{
		uint32_t all;
		std::memcpy(&all, p, 4u);
		for (int c = 0; c < 3; ++c)
			rgb[c] = ((all >> (10 * c)) & 1023u) / 1023.0;
	}
	else
	{
		uint16_t v[4];
		std::memcpy(v, p, 8u);
		for (int c = 0; c < 3; ++c)
			rgb[c] = std::sqrt((std::max)(FromHalf(v[c]), 0.0) / 4.0);
	}
}
inline UINT Bytes(DXGI_FORMAT f) { return f == DXGI_FORMAT_R16G16B16A16_FLOAT ? 8u : 4u; }

using Image = std::vector<double>; // three for a pixel
template <class At>
Image Draw(int w, int h, const At& at)
{
	Image image(static_cast<size_t>(w) * h * 3u);
	for (int y = 0; y < h; ++y)
		for (int x = 0; x < w; ++x)
			at(x + 0.5, y + 0.5, &image[(static_cast<size_t>(y) * w + x) * 3u]);
	return image;
}

inline D3D12_TEXTURE_COPY_LOCATION Place(ID3D12Resource* buffer, DXGI_FORMAT f, UINT w, UINT h, UINT pitch)
{
	D3D12_TEXTURE_COPY_LOCATION at{};
	at.pResource = buffer;
	at.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
	at.PlacedFootprint.Footprint = { f, w, h, 1u, pitch };
	return at;
}
// The image as a texture that a compute shader can read
inline ComPtr<ID3D12Resource> Upload(Bench& bench, const Image& image, UINT w, UINT h, DXGI_FORMAT f)
{
	const UINT pitch = (w * Bytes(f) + 255u) & ~255u;
	const auto texture = bench.Make(D3D12_HEAP_TYPE_DEFAULT, w, h, f, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
	const auto up = bench.Make(D3D12_HEAP_TYPE_UPLOAD, 0, 0, DXGI_FORMAT_UNKNOWN, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, UINT64{ pitch } * h);
	BYTE* bytes = nullptr;
	if (!texture || !up || FAILED(up->Map(0, nullptr, reinterpret_cast<void**>(&bytes))))
		return nullptr;
	for (UINT y = 0u; y < h; ++y)
		for (UINT x = 0u; x < w; ++x)
			Put(f, bytes + static_cast<size_t>(y) * pitch + x * Bytes(f), &image[(static_cast<size_t>(y) * w + x) * 3u]);
	up->Unmap(0, nullptr);
	D3D12_TEXTURE_COPY_LOCATION to{};
	to.pResource = texture.Get();
	const D3D12_TEXTURE_COPY_LOCATION from = Place(up.Get(), f, w, h, pitch);
	bench.list->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
	const auto b = xemfg_standalone::Transition(texture.Get(), D3D12_RESOURCE_STATE_COPY_DEST, kRead);
	bench.list->ResourceBarrier(1, &b);
	return bench.Run() ? texture : nullptr;
}
// What a texture holds, once everything in the list has run. is: its state, and it stays in it
inline std::vector<BYTE> Download(Bench& bench, ID3D12Resource* texture, D3D12_RESOURCE_STATES is, UINT& pitch)
{
	const D3D12_RESOURCE_DESC d = texture->GetDesc();
	pitch = (static_cast<UINT>(d.Width) * Bytes(d.Format) + 255u) & ~255u;
	const auto back = bench.Make(D3D12_HEAP_TYPE_READBACK, 0, 0, DXGI_FORMAT_UNKNOWN, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, UINT64{ pitch } * d.Height);
	auto b = xemfg_standalone::Transition(texture, is, D3D12_RESOURCE_STATE_COPY_SOURCE);
	bench.list->ResourceBarrier(1, &b);
	D3D12_TEXTURE_COPY_LOCATION from{};
	from.pResource = texture;
	const D3D12_TEXTURE_COPY_LOCATION to = Place(back.Get(), d.Format, static_cast<UINT>(d.Width), d.Height, pitch);
	bench.list->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
	std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
	bench.list->ResourceBarrier(1, &b);
	BYTE* bytes = nullptr;
	if (!bench.Run() || FAILED(back->Map(0, nullptr, reinterpret_cast<void**>(&bytes))))
		return {};
	const std::vector<BYTE> all(bytes, bytes + static_cast<size_t>(pitch) * d.Height);
	back->Unmap(0, nullptr);
	return all;
}
inline double Apart(const Image& a, const Image& b) // on average, in levels of 255
{
	double sum = 0.0;
	for (size_t i = 0u; i < a.size(); ++i)
		sum += std::fabs(a[i] - b[i]);
	return a.size() == b.size() && !a.empty() ? sum * 255.0 / static_cast<double>(a.size()) : 1000.0;
}
// The same of the interface, which stands still over what goes by, and of what is up to 8 pixels beside it
inline double ApartAtSign(const Image& a, const Image& b, int w)
{
	double sum = 0.0;
	int all = 0;
	for (int y = kSign[1] - 8; y < kSign[3] + 8; ++y)
		for (int x = kSign[0] - 8; x < kSign[2] + 8; ++x)
			for (int c = 0; c < 3; ++c, ++all)
			{
				const size_t i = (static_cast<size_t>(y) * w + x) * 3u + c;
				sum += std::fabs(a[i] - b[i]);
			}
	return sum * 255.0 / all;
}
inline Image Mixed(const Image& a, const Image& b, double share)
{
	Image c(a.size());
	for (size_t i = 0u; i < a.size(); ++i)
		c[i] = a[i] * (1.0 - share) + b[i] * share;
	return c;
}

// The frames between two pictures. restart: the generator is told that the second one is new. earlier: the pictures before the first one
inline std::vector<Image> Frames(Bench& bench, const Image& first, const Image& second, UINT w, UINT h, DXGI_FORMAT f, uint32_t count, bool restart = false, bool rails = true,
	bool parts = true, bool sharp = true, bool still = true, const std::vector<Image>& earlier = {}, bool rank = true, ID3D12Resource* games = nullptr)
{
	std::vector<Image> made;
	const auto generator = xemfg_standalone::MakeFrayxelGenerator(bench.device.Get(), rails, parts, sharp, still, rank);
	const auto older = Upload(bench, first, w, h, f), newer = Upload(bench, second, w, h, f);
	const auto frame = bench.Make(D3D12_HEAP_TYPE_DEFAULT, w, h, f, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	std::string error;
	if (!older || !newer || !frame || !generator->Create(bench.list.Get(), w, h, error))
		return made;
	xemfg_standalone::GeneratorInputs in{};
	in.width = w;
	in.height = h;
	in.pq = f == DXGI_FORMAT_R10G10B10A2_UNORM;
	in.restart = true;
	for (size_t i = 0u; i <= earlier.size(); ++i)
	{
		const auto before = i < earlier.size() ? Upload(bench, earlier[i], w, h, f) : older;
		in.picture = before.Get();
		if (!before || !generator->Make(bench.list.Get(), in, frame.Get(), 1u, count, 0.0f) || !bench.Run())
			return made;
		in.restart = false;
	}
	in.picture = newer.Get();
	in.restart = restart;
	in.motion = games;
	in.games = games != nullptr;
	for (uint32_t i = 1u; i <= count; ++i)
	{
		if (!generator->Make(bench.list.Get(), in, frame.Get(), i, count, 0.0f))
			return made;
		UINT pitch = 0u;
		const std::vector<BYTE> bytes = Download(bench, frame.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, pitch);
		if (bytes.empty())
			return made;
		Image& image = made.emplace_back(static_cast<size_t>(w) * h * 3u);
		for (UINT y = 0u; y < h; ++y)
			for (UINT x = 0u; x < w; ++x)
				Get(f, &bytes[static_cast<size_t>(y) * pitch + x * Bytes(f)], &image[(static_cast<size_t>(y) * w + x) * 3u]);
	}
	return made;
}

inline void Between(Bench& bench, const char* name, int w, int h, DXGI_FORMAT f, uint32_t count, const Move& move = {})
{
	const Scene scene{ w, h, move };
	const auto at = [&](double t) { return Draw(w, h, [&](double x, double y, double* rgb) { scene.Color(x, y, t, rgb); }); };
	const Image a = at(0.0), b = at(1.0);
	const std::vector<Image> made = Frames(bench, a, b, static_cast<UINT>(w), static_cast<UINT>(h), f, count);
	bool good = made.size() == count;
	std::string detail = made.size() == count ? "" : std::to_string(made.size()) + " frames";
	for (uint32_t i = 0u; i < made.size(); ++i)
	{
		const double share = (i + 1.0) / (count + 1.0);
		const Image right = at(share);
		const double off = Apart(made[i], right), blend = Apart(Mixed(a, b, share), right);
		good &= off * 4.0 < blend;
		char text[120];
		std::snprintf(text, sizeof(text), "%sat %.2f %.2f, a blend %.2f, at the interface %.2f", i ? "; " : "", share, off, blend, ApartAtSign(made[i], right, w));
		detail += text;
	}
	Check(name, good, detail);
}

// How far the motion that is found is off, in pixels, where the older picture has what the newer one shows
struct Off
{
	double sum = 0.0;
	int all = 0, wrong = 0; // by more than a pixel
	void Add(double x, double y)
	{
		const double by = std::hypot(x, y);
		sum += (std::min)(by, 100.0);
		++all;
		wrong += by > 1.0;
	}
	double Mean() const { return all ? sum / all : 1000.0; }
	double Wrong() const { return all ? wrong * 100.0 / all : 100.0; }
};
inline void Motion(Bench& bench, const char* name, const Move& move, Off& ours, Off& flows)
{
	constexpr int w = 1280, h = 720;
	const Scene scene{ w, h, move };
	const auto at = [&](double t) { return Upload(bench, Draw(w, h, [&](double x, double y, double* rgb) { scene.Color(x, y, t, rgb); }), w, h, DXGI_FORMAT_R8G8B8A8_UNORM); };
	const auto older = at(0.0), newer = at(1.0);
	xemfg_standalone::Frayxel frayxel;
	OpticalFlowDx12 flow;
	std::string error;
	if (!older || !newer || !frayxel.Prepare(bench.device.Get(), w, h, DXGI_FORMAT_R8G8B8A8_UNORM, false, error) || !flow.Init(bench.device.Get()))
	{
		Check(name, false, error + flow.Error());
		return;
	}
	frayxel.Search(bench.list.Get(), older.Get(), newer.Get());
	UINT pitch = 0u, flowPitch = 0u;
	const std::vector<BYTE> found = Download(bench, frayxel.Vectors(), kRead, pitch);
	bool ran = flow.Dispatch(bench.list.Get(), older.Get(), DXGI_FORMAT_R8G8B8A8_UNORM) && bench.Run();
	ran = ran && flow.Dispatch(bench.list.Get(), newer.Get(), DXGI_FORMAT_R8G8B8A8_UNORM) && flow.FlowValid();
	const std::vector<BYTE> flowed = ran ? Download(bench, flow.Flow(), kRead, flowPitch) : std::vector<BYTE>{};
	if (found.empty() || flowed.empty() || flow.Flow()->GetDesc().Format != DXGI_FORMAT_R16G16B16A16_FLOAT)
	{
		Check(name, false, "nothing was found");
		return;
	}
	Off one, other;
	for (int y = 0; y < h / 4; ++y)
		for (int x = 0; x < w / 4; ++x)
		{
			const double px = x * 4 + 2.0, py = y * 4 + 2.0;
			double bx = 0.0, by = 0.0;
			scene.Before(px, py, 1.0, bx, by);
			if (bx < 0.0 || by < 0.0 || bx >= w || by >= h || scene.Interface(bx, by) != scene.Interface(px, py) || scene.Disc(bx, by, 0.0) != scene.Disc(px, py, 1.0))
				continue; // not in the older picture
			uint16_t v[4], f[4];
			std::memcpy(v, &found[static_cast<size_t>(y) * pitch + x * 8u], 8u);
			std::memcpy(f, &flowed[static_cast<size_t>(y * 2 + 1) * flowPitch + (x * 2 + 1) * 8u], 8u);
			one.Add(FromHalf(v[2]) - (bx - px), FromHalf(v[3]) - (by - py));
			other.Add(FromHalf(f[0]) - (bx - px), FromHalf(f[1]) - (by - py));
		}
	char text[160];
	std::snprintf(text, sizeof(text), "Frayxel off by %.2f pixels, %.1f %% by more than one; the optical flow %.2f and %.1f %%", one.Mean(), one.Wrong(), other.Mean(), other.Wrong());
	std::printf("%-58s %s\n", name, text);
	for (const auto& [from, to] : { std::pair{ &one, &ours }, std::pair{ &other, &flows } })
	{
		to->sum += from->sum;
		to->all += from->all;
		to->wrong += from->wrong;
	}
}

// To look at, where XEMFG_DUMP names a folder
inline void Dump(const std::string& name, const Image& image, int w, int h)
{
	char to[260]{};
	if (!GetEnvironmentVariableA("XEMFG_DUMP", to, sizeof(to)))
		return;
	std::ofstream file(std::string(to) + "\\" + name + ".ppm", std::ios::binary);
	file << "P6\n" << w << " " << h << "\n255\n";
	for (double v : image)
		file.put(static_cast<char>(static_cast<BYTE>(std::lround(std::clamp(v, 0.0, 1.0) * 255.0))));
}

// A texture of four bytes a texel, in the state that the host leaves the motion in
template <class At>
ComPtr<ID3D12Resource> Plain(Bench& bench, UINT w, UINT h, DXGI_FORMAT f, D3D12_RESOURCE_STATES is, const At& at)
{
	const UINT pitch = (w * 4u + 255u) & ~255u;
	const auto texture = bench.Make(D3D12_HEAP_TYPE_DEFAULT, w, h, f, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
	const auto up = bench.Make(D3D12_HEAP_TYPE_UPLOAD, 0, 0, DXGI_FORMAT_UNKNOWN, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, UINT64{ pitch } * h);
	BYTE* bytes = nullptr;
	if (!texture || !up || FAILED(up->Map(0, nullptr, reinterpret_cast<void**>(&bytes))))
		return nullptr;
	for (UINT y = 0u; y < h; ++y)
		for (UINT x = 0u; x < w; ++x)
		{
			const uint32_t v = at(x, y);
			std::memcpy(bytes + static_cast<size_t>(y) * pitch + x * 4u, &v, 4u);
		}
	up->Unmap(0, nullptr);
	D3D12_TEXTURE_COPY_LOCATION to{};
	to.pResource = texture.Get();
	const D3D12_TEXTURE_COPY_LOCATION from = Place(up.Get(), f, w, h, pitch);
	bench.list->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
	if (is != D3D12_RESOURCE_STATE_COPY_DEST)
	{
		const auto b = xemfg_standalone::Transition(texture.Get(), D3D12_RESOURCE_STATE_COPY_DEST, is);
		bench.list->ResourceBarrier(1, &b);
	}
	return bench.Run() ? texture : nullptr;
}

// TwoMotions: what a game can say about the disc, and what can have happened to the pictures
enum class Told { Right, Nothing, Wrong }; // Nothing: neither the depth nor the vectors know of it, as of a shadow. Wrong: it is in the depth, and stands still
enum class Seen { Plain, Darker, Dimmed, Blurred }; // by a quarter, and by a twelfth
struct Given
{
	Scene scene;
	Told told;
	Seen seen;
	// Of the game's, at half the size: from the later picture to the earlier one, in pixels
	void Vector(double x, double y, double& vx, double& vy) const
	{
		const bool disc = scene.Disc(x, y, 1.0);
		Scene other = scene;
		if (told == Told::Nothing)
			other.move.radius = 0.0;
		// The game's know nothing of the interface
		const double to = scene.Interface(x, y) ? kSign[3] + 1.0 - y : 0.0;
		other.Before(x, y + to, 1.0, vx, vy);
		vx -= x;
		vy -= y + to;
		if (disc && told == Told::Wrong)
			vx = vy = 0.0;
	}
	float Far(double x, double y) const { return told != Told::Nothing && scene.Disc(x, y, 1.0) ? 0.3f : 0.8f; }
	Image At(double t) const
	{
		return Draw(scene.w, scene.h, [&](double x, double y, double* rgb) {
			constexpr int kSteps = 9;
			double sum[3]{};
			const int steps = seen == Seen::Blurred ? kSteps : 1;
			for (int i = 0; i < steps; ++i) // the shutter is open for half of the time
			{
				double one[3];
				scene.Color(x, y, t + (steps > 1 ? 0.5 * ((i + 0.5) / steps - 0.5) : 0.0), one);
				for (int c = 0; c < 3; ++c)
					sum[c] += one[c] / steps;
			}
			for (int c = 0; c < 3; ++c)
				rgb[c] = sum[c] * (1.0 - (seen == Seen::Darker ? 0.25 : seen == Seen::Dimmed ? 0.08 : 0.0) * t);
		});
	}
	ComPtr<ID3D12Resource> Vectors(Bench& bench, D3D12_RESOURCE_STATES is) const
	{
		return Plain(bench, scene.w / 2u, scene.h / 2u, DXGI_FORMAT_R16G16_FLOAT, is, [&](UINT x, UINT y) {
			double vx = 0.0, vy = 0.0;
			Vector(x * 2 + 1.0, y * 2 + 1.0, vx, vy);
			return static_cast<uint32_t>(ToHalf(vx)) | (static_cast<uint32_t>(ToHalf(vy)) << 16);
		});
	}
	ComPtr<ID3D12Resource> Depth(Bench& bench) const
	{
		return Plain(bench, scene.w / 2u, scene.h / 2u, DXGI_FORMAT_R32_FLOAT, kRead, [&](UINT x, UINT y) {
			const float z = Far(x * 2 + 1.0, y * 2 + 1.0);
			uint32_t v;
			std::memcpy(&v, &z, 4u);
			return v;
		});
	}
};

// src/standalone/shaders/SceneMotion.hlsl as the host runs it for a game with vectors and depth. flow: null without TwoMotions
inline std::vector<BYTE> SceneMotion(Bench& bench, uint32_t flags, UINT w, UINT h, OpticalFlowDx12& flow, ID3D12Resource* depth, ID3D12Resource* vectors, UINT& pitch)
{
	using Microsoft::WRL::ComPtr;
	ComPtr<ID3D12RootSignature> root;
	ComPtr<ID3D12PipelineState> pso;
	ComPtr<ID3D12DescriptorHeap> heap;
	const D3D12_DESCRIPTOR_HEAP_DESC hd{ D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 7u, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0u };
	D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
	const auto motion = bench.Make(D3D12_HEAP_TYPE_DEFAULT, w, h, DXGI_FORMAT_R16G16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
		near_ = bench.Make(D3D12_HEAP_TYPE_DEFAULT, w, h, DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	if (!motion || !near_ || FAILED(xemfg_standalone::MakeRootSignature(bench.device.Get(), 24u, 5u, 2u, root)) || FAILED(bench.device->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&heap))))
		return {};
	pd.pRootSignature = root.Get();
	pd.CS = { g_XemfgSceneMotion, sizeof(g_XemfgSceneMotion) };
	if (FAILED(bench.device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&pso))))
		return {};
	struct
	{
		uint32_t size[2], sceneSize[2];
		float toPicture[2];
		uint32_t flags, unused;
		float clipToPrevClip[16];
	} const c{ { w, h }, { w, h }, { 1.0f, 1.0f }, flags, 0u, {} };
	static_assert(sizeof(c) == 96u);
	const UINT step = bench.device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
	D3D12_CPU_DESCRIPTOR_HANDLE cpu = heap->GetCPUDescriptorHandleForHeapStart();
	for (const auto& [r, f] : { std::pair{ flow.Flow(), DXGI_FORMAT_R16G16B16A16_FLOAT }, std::pair{ depth, DXGI_FORMAT_R32_FLOAT }, std::pair{ vectors, DXGI_FORMAT_R16G16_FLOAT },
			 std::pair{ flow.LumaOfLastFrame(), DXGI_FORMAT_R32_FLOAT }, std::pair{ flow.LumaOfFrameBefore(), DXGI_FORMAT_R32_FLOAT } })
	{
		D3D12_SHADER_RESOURCE_VIEW_DESC v{};
		v.Format = f;
		v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
		v.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
		v.Texture2D.MipLevels = 1;
		bench.device->CreateShaderResourceView(r, &v, cpu);
		cpu.ptr += step;
	}
	for (ID3D12Resource* const r : { motion.Get(), near_.Get() })
	{
		bench.device->CreateUnorderedAccessView(r, nullptr, nullptr, cpu);
		cpu.ptr += step;
	}
	ID3D12DescriptorHeap* const heaps[] = { heap.Get() };
	bench.list->SetDescriptorHeaps(1, heaps);
	bench.list->SetComputeRootSignature(root.Get());
	bench.list->SetPipelineState(pso.Get());
	bench.list->SetComputeRoot32BitConstants(0, sizeof(c) / 4u, &c, 0);
	bench.list->SetComputeRootDescriptorTable(1, heap->GetGPUDescriptorHandleForHeapStart());
	bench.list->Dispatch((w + 7u) / 8u, (h + 7u) / 8u, 1u);
	return Download(bench, motion.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, pitch);
}

// The game's vectors beside what is found in the pictures (TwoMotions): the host's optical flow in place of a vector that the pictures speak against, and a
// game's vector in place of one of Frayxel's that fits them no better
inline void TwoMotions(Bench& bench)
{
	constexpr int w = 1280, h = 720;
	struct Case
	{
		const char* name;
		Move move;
		Told told;
		Seen seen = Seen::Plain;
	};
	const Move usual{ { 14.0, -5.0 }, 0.0, { -18.0, 8.0 }, 90.0 }, quick{ { 46.0, 11.0 }, 0.0, { -10.0, 4.0 }, 90.0 }, turning{ { 0.0, 0.0 }, 3.0, { 20.0, 0.0 }, 90.0 };
	for (const Case& one : { Case{ "a game that is right", usual, Told::Right }, Case{ "and a quick view", quick, Told::Right }, Case{ "and a view that turns", turning, Told::Right },
			 Case{ "something that the game says nothing of", usual, Told::Nothing }, Case{ "the same, a quick view", quick, Told::Nothing },
			 Case{ "something that is said to stand still", usual, Told::Wrong }, Case{ "the picture gets darker, the game is right", usual, Told::Right, Seen::Darker },
			 Case{ "and says nothing of something", usual, Told::Nothing, Seen::Darker }, Case{ "a little darker, the game is right", usual, Told::Right, Seen::Dimmed },
			 Case{ "a little darker, and says nothing of something", usual, Told::Nothing, Seen::Dimmed }, Case{ "motion blur, the game is right", quick, Told::Right, Seen::Blurred },
			 Case{ "and says nothing of something", usual, Told::Nothing, Seen::Blurred } })
	{
		const Given given{ { w, h, one.move }, one.told, one.seen };
		const Image a = given.At(0.0), b = given.At(1.0), right = given.At(0.5);
		const auto older = Upload(bench, a, w, h, DXGI_FORMAT_R8G8B8A8_UNORM), newer = Upload(bench, b, w, h, DXGI_FORMAT_R8G8B8A8_UNORM);
		const auto vectors = given.Vectors(bench, kRead), depth = given.Depth(bench), ahead = given.Vectors(bench, D3D12_RESOURCE_STATE_COPY_DEST);
		OpticalFlowDx12 flow;
		if (!older || !newer || !vectors || !depth || !ahead || !flow.Init(bench.device.Get()) ||
			!flow.Dispatch(bench.list.Get(), older.Get(), DXGI_FORMAT_R8G8B8A8_UNORM, depth.Get(), DXGI_FORMAT_R32_FLOAT, false, OpticalFlowDx12::Encoding::Srgb) || !bench.Run() ||
			!flow.Dispatch(bench.list.Get(), newer.Get(), DXGI_FORMAT_R8G8B8A8_UNORM, depth.Get(), DXGI_FORMAT_R32_FLOAT, false, OpticalFlowDx12::Encoding::Srgb) || !bench.Run())
		{
			Check((std::string("two motions: ") + one.name).c_str(), false, flow.Error());
			continue;
		}
		// The host's: by the game's vectors, by the flow, by both. 2: what is there in both pictures, 1: what the disc laid bare
		Off off[3][2];
		for (int which = 0; which < 3; ++which)
		{
			UINT pitch = 0u;
			const std::vector<BYTE> found = SceneMotion(bench, 2u | (which != 1 ? 4u : 0u) | (which != 0 ? 1u : 0u), w / 2, h / 2, flow, depth.Get(), vectors.Get(), pitch);
			for (int y = 0; y < h / 2 && !found.empty(); ++y)
				for (int x = 0; x < w / 2; ++x)
				{
					const double px = x * 2 + 1.0, py = y * 2 + 1.0;
					double bx = 0.0, by = 0.0;
					given.scene.Before(px, py, 1.0, bx, by);
					if (bx < 0.0 || by < 0.0 || bx >= w || by >= h || given.scene.Interface(px, py) || given.scene.Interface(bx, by))
						continue;
					uint16_t v[2];
					std::memcpy(v, &found[static_cast<size_t>(y) * pitch + x * 4u], 4u);
					off[which][given.scene.Disc(bx, by, 0.0) != given.scene.Disc(px, py, 1.0)].Add(FromHalf(v[0]) - (bx - px), FromHalf(v[1]) - (by - py));
				}
		}
		const Off &game = off[0][0], &flows = off[1][0], &both = off[2][0];
		char text[260];
		std::snprintf(text, sizeof(text), "off by %.3f pixels with both, %.3f by the game's alone, %.3f by the flow's; what was laid bare %.2f, %.2f and %.2f", both.Mean(), game.Mean(), flows.Mean(),
			off[2][1].Mean(), off[0][1].Mean(), off[1][1].Mean());
		const bool knows = one.told == Told::Right;
		Check((std::string("two motions, the host's: ") + one.name).c_str(), game.all > 0 && (knows ? both.Mean() <= game.Mean() + 0.05 : both.Mean() <= 0.5 * game.Mean()), text);

		// Frayxel's frame in the middle
		const auto with = Frames(bench, a, b, w, h, DXGI_FORMAT_R8G8B8A8_UNORM, 1u, false, true, true, true, true, {}, true, ahead.Get()), without = Frames(bench, a, b, w, h, DXGI_FORMAT_R8G8B8A8_UNORM, 1u);
		const double on = with.size() == 1u ? Apart(with[0], right) : 1000.0, before = without.size() == 1u ? Apart(without[0], right) : 1000.0;
		std::snprintf(text, sizeof(text), "the frame is off by %.3f of 255 with the game's, %.3f without", on, before);
		Dump(std::string("two_") + one.name + "_with", with.empty() ? a : with[0], w, h), Dump(std::string("two_") + one.name + "_without", without.empty() ? a : without[0], w, h);
		Check((std::string("two motions, Frayxel's: ") + one.name).c_str(), on <= before * (knows ? 1.0 : 1.02) + 0.002, text);
	}
}

// Whether two frames are different ones at all
inline double Mean(const std::vector<BYTE>& bytes)
{
	double sum = 0.0;
	for (size_t i = 0u; i < bytes.size(); ++i)
		sum += bytes[i] * static_cast<double>(i % 251u);
	return sum;
}

// The first and the last of count frames in one pass against one after the other: whether they are the same, and how long each way takes
inline void Together(Bench& bench, const char* name, int w, int h, DXGI_FORMAT f, uint32_t count)
{
	const Scene scene{ w, h, { { 14.0, -5.0 }, 1.0 } };
	const auto at = [&](double t) { return Upload(bench, Draw(w, h, [&](double x, double y, double* rgb) { scene.Color(x, y, t, rgb); }), static_cast<UINT>(w), static_cast<UINT>(h), f); };
	const auto older = at(0.0), newer = at(1.0);
	ComPtr<ID3D12Resource> frames[4];
	for (auto& frame : frames)
		frame = bench.Make(D3D12_HEAP_TYPE_DEFAULT, static_cast<UINT>(w), static_cast<UINT>(h), f, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	xemfg_standalone::Frayxel frayxel;
	std::string error;
	constexpr UINT kTurns = 16u; // one way, the other, the other, the one
	ComPtr<ID3D12QueryHeap> clock;
	const D3D12_QUERY_HEAP_DESC q{ D3D12_QUERY_HEAP_TYPE_TIMESTAMP, kTurns * 2u, 0u };
	const auto times = bench.Make(D3D12_HEAP_TYPE_READBACK, 0, 0, DXGI_FORMAT_UNKNOWN, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, kTurns * 2u * sizeof(UINT64));
	UINT64 ticks = 0u;
	if (!older || !newer || !frames[3] || !times || !frayxel.Prepare(bench.device.Get(), static_cast<UINT>(w), static_cast<UINT>(h), f, f == DXGI_FORMAT_R10G10B10A2_UNORM, error) ||
		FAILED(bench.device->CreateQueryHeap(&q, IID_PPV_ARGS(&clock))) || FAILED(bench.queue->GetTimestampFrequency(&ticks)))
		return Check(name, false, error);
	frayxel.Search(bench.list.Get(), older.Get(), newer.Get());
	bench.Run();
	D3D12_RESOURCE_BARRIER done{};
	done.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
	const float share = xemfg_standalone::EvenShare(1u, count);
	const auto together = [](UINT turn) { return turn % 4u == 1u || turn % 4u == 2u; };
	for (UINT turn = 0u; turn < kTurns; ++turn)
	{
		bench.list->EndQuery(clock.Get(), D3D12_QUERY_TYPE_TIMESTAMP, turn * 2u);
		if (together(turn))
			frayxel.Both(bench.list.Get(), older.Get(), newer.Get(), frames[2].Get(), frames[3].Get(), share);
		else
		{
			frayxel.Frame(bench.list.Get(), older.Get(), newer.Get(), frames[0].Get(), share);
			bench.list->ResourceBarrier(1, &done);
			frayxel.Frame(bench.list.Get(), older.Get(), newer.Get(), frames[1].Get(), xemfg_standalone::EvenShare(count, count));
		}
		bench.list->ResourceBarrier(1, &done);
		bench.list->EndQuery(clock.Get(), D3D12_QUERY_TYPE_TIMESTAMP, turn * 2u + 1u);
	}
	bench.list->ResolveQueryData(clock.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0u, kTurns * 2u, times.Get(), 0u);
	const UINT64* t = nullptr;
	if (!bench.Run() || FAILED(times->Map(0, nullptr, reinterpret_cast<void**>(const_cast<UINT64**>(&t)))))
		return Check(name, false, "it didn't run");
	std::vector<double> took[2];
	for (UINT turn = 2u; turn < kTurns - 2u; ++turn)
		took[together(turn)].push_back(static_cast<double>(t[turn * 2u + 1u] - t[turn * 2u]) * 1000.0 / static_cast<double>(ticks));
	times->Unmap(0, nullptr);
	for (auto& v : took)
		std::sort(v.begin(), v.end());
	int most = 0;
	size_t differ = 0u;
	std::vector<BYTE> bytes[4];
	UINT pitch = 0u;
	for (int i = 0; i < 4; ++i)
		bytes[i] = Download(bench, frames[i].Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, pitch);
	for (int i = 0; i < 2; ++i)
		for (UINT y = 0u; y < static_cast<UINT>(h) && !bytes[i].empty() && !bytes[i + 2].empty(); ++y)
			for (UINT x = 0u; x < static_cast<UINT>(w); ++x)
			{
				double one[3], other[3];
				Get(f, &bytes[i][static_cast<size_t>(y) * pitch + x * Bytes(f)], one);
				Get(f, &bytes[i + 2][static_cast<size_t>(y) * pitch + x * Bytes(f)], other);
				double off = 0.0;
				for (int c = 0; c < 3; ++c)
					off = (std::max)(off, std::fabs(one[c] - other[c]) * 255.0);
				most = (std::max)(most, static_cast<int>(std::ceil(off - 0.01)));
				differ += off > 0.01;
			}
	char text[200];
	std::snprintf(text, sizeof(text), "%zu places differ, by %d of 255 at most. One after the other %.2f ms, together %.2f ms", differ, most, took[0][took[0].size() / 2u], took[1][took[1].size() / 2u]);
	Check(name, !bytes[3].empty() && differ == 0u && Mean(bytes[2]) != Mean(bytes[3]), text);
}

// Letters, thin and thick, a bar and an outline: what games draw over a scene. At a place on the screen: how much of it is there, and its color
inline double Ink(double x, double y, double* rgb)
{
	const auto box = [&](double l, double t, double r, double b) { return std::clamp((std::min)({ x - l, r - x, y - t, b - y }) + 0.5, 0.0, 1.0); };
	double ink = 0.0;
	rgb[0] = 0.92, rgb[1] = 0.9, rgb[2] = 0.86;
	for (int row = 0; row < 3; ++row) // strokes of 2, 3 and 4 pixels
		for (int i = 0; i < 9; ++i)
		{
			const double wide = 2.0 + row, l = 60.0 + i * 15.0, t = 50.0 + row * 26.0, which = Cell(i, row, 3u);
			ink = (std::max)(ink, box(l, t, l + wide, t + 16.0));
			ink = (std::max)(ink, which < 0.7 ? box(l, t, l + 10.0, t + wide) : 0.0);
			ink = (std::max)(ink, which > 0.3 ? box(l, t + 7.0, l + 9.0, t + 7.0 + wide) : 0.0);
			ink = (std::max)(ink, which > 0.6 || which < 0.2 ? box(l + 10.0 - wide, t, l + 10.0, t + 16.0) : 0.0);
		}
	if (const double bar = box(420.0, 300.0, 580.0, 312.0); bar > ink)
	{
		ink = bar;
		rgb[0] = 0.8, rgb[1] = 0.15, rgb[2] = 0.1;
	}
	if (const double ring = std::clamp(1.8 - std::fabs(std::hypot(x - 330.0, y - 180.0) - 14.0), 0.0, 1.0); ring > ink) // to aim by
	{
		ink = ring;
		rgb[0] = 0.1, rgb[1] = 0.95, rgb[2] = 0.3;
	}
	return ink;
}
// Of Ink() and what is up to 12 pixels beside it, and of all the rest
inline std::pair<double, double> ApartAtInk(const Image& a, const Image& b, int w, int h)
{
	double sum[2]{};
	size_t all[2]{};
	const auto beside = [](int x, int y) { return (x >= 48 && x < 210 && y >= 38 && y < 132) || (x >= 408 && x < 592 && y >= 288 && y < 324) || std::hypot(x - 330.0, y - 180.0) < 28.0; };
	for (int y = 0; y < h; ++y)
		for (int x = 0; x < w; ++x)
			for (int c = 0; c < 3; ++c)
			{
				const size_t i = (static_cast<size_t>(y) * w + x) * 3u + c;
				sum[beside(x, y)] += std::fabs(a[i] - b[i]);
				++all[beside(x, y)];
			}
	return { sum[1] * 255.0 / all[1], sum[0] * 255.0 / all[0] };
}

// How long the search and a frame take, as Frayxel has them and with each of what this mod adds. In turns, there and back
inline void Costs(Bench& bench)
{
	constexpr UINT w = 1280u, h = 720u, kSides = 6u, kTurns = 6u;
	using Extras = xemfg_standalone::Frayxel::Extras;
	const Extras sides[kSides] = { { true, false, false, false, false }, { true, false, false, false, true }, { true, true, false, false, false }, { true, false, true, false, false }, { true, false, false, true, false }, {} };
	const Scene scene{ static_cast<int>(w), static_cast<int>(h), { { 14.0, -5.0 }, 0.0 } };
	const auto at = [&](double t) { return Upload(bench, Draw(w, h, [&](double x, double y, double* rgb) { scene.Color(x, y, t, rgb); }), w, h, DXGI_FORMAT_R8G8B8A8_UNORM); };
	const auto older = at(0.0), newer = at(1.0);
	const auto frame = bench.Make(D3D12_HEAP_TYPE_DEFAULT, w, h, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	ComPtr<ID3D12QueryHeap> clock;
	const D3D12_QUERY_HEAP_DESC q{ D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 3u, 0u };
	const auto times = bench.Make(D3D12_HEAP_TYPE_READBACK, 0, 0, DXGI_FORMAT_UNKNOWN, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, 24u);
	UINT64 ticks = 0u;
	if (!older || !newer || !frame || !times || FAILED(bench.device->CreateQueryHeap(&q, IID_PPV_ARGS(&clock))) || FAILED(bench.queue->GetTimestampFrequency(&ticks)))
		return;
	xemfg_standalone::Frayxel all[kSides];
	std::vector<double> took[kSides][2];
	std::string error;
	for (UINT i = 0u; i < kSides; ++i)
	{
		all[i].Use(sides[i]);
		if (!all[i].Prepare(bench.device.Get(), w, h, DXGI_FORMAT_R8G8B8A8_UNORM, false, error))
			return;
	}
	for (UINT turn = 0u; turn < kTurns * kSides; ++turn)
	{
		const UINT round = turn / kSides, side = round % 2u ? kSides - 1u - turn % kSides : turn % kSides;
		bench.list->EndQuery(clock.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0u);
		all[side].Search(bench.list.Get(), older.Get(), newer.Get());
		bench.list->EndQuery(clock.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1u);
		all[side].Frame(bench.list.Get(), older.Get(), newer.Get(), frame.Get(), 0.5f);
		D3D12_RESOURCE_BARRIER done{};
		done.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
		bench.list->ResourceBarrier(1, &done);
		bench.list->EndQuery(clock.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 2u);
		bench.list->ResolveQueryData(clock.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0u, 3u, times.Get(), 0u);
		const UINT64* t = nullptr;
		if (!bench.Run() || FAILED(times->Map(0, nullptr, reinterpret_cast<void**>(const_cast<UINT64**>(&t)))))
			return;
		if (round)
			for (int k = 0; k < 2; ++k)
				took[side][k].push_back(static_cast<double>(t[k + 1] - t[k]) * 1000.0 / static_cast<double>(ticks));
		times->Unmap(0, nullptr);
	}
	const char* const names[kSides] = { "as it was", "motion from nine", "parts of a pixel", "sharp", "still", "all of them" };
	for (UINT i = 0u; i < kSides; ++i)
	{
		for (auto& v : took[i])
			std::sort(v.begin(), v.end());
		std::printf("Frayxel: 1280 x 720 on WARP, %-20s the search %.1f ms, a frame %.1f ms\n", names[i], took[i][0][took[i][0].size() / 2u], took[i][1][took[i][1].size() / 2u]);
	}
}

// What this mod adds to Frayxel, with and without
inline void Extras(Bench& bench)
{
	constexpr int w = 640, h = 360;
	// Something fine: leaves, gravel, cloth
	for (const auto& [name, pan, turn] : { std::tuple{ "slow", std::pair{ 3.4, -1.3 }, 0.0 }, std::tuple{ "quick", std::pair{ 17.6, 6.7 }, 0.0 }, std::tuple{ "turning", std::pair{ 5.3, 2.2 }, 1.5 } })
	{
		Move move;
		move.pan[0] = pan.first, move.pan[1] = pan.second, move.turn = turn;
		const Scene scene{ w, h, move };
		const auto at = [&](double t) {
			return Draw(w, h, [&](double x, double y, double* rgb) {
				double bx = 0.0, by = 0.0;
				scene.Before(x, y, t, bx, by);
				const double fine = 0.6 * Noise(bx / 2.7 + 90.0, by / 2.7 + 90.0, 11u) + 0.4 * Noise(bx / 11.0 + 90.0, by / 11.0 + 90.0, 12u);
				rgb[0] = 0.1 + 0.6 * fine, rgb[1] = 0.12 + 0.7 * fine, rgb[2] = 0.08 + 0.5 * fine;
			});
		};
		const Image a = at(0.0), b = at(1.0), right = at(0.5);
		double off[4]{};
		for (int i = 0; i < 4; ++i)
		{
			const auto made = Frames(bench, a, b, w, h, DXGI_FORMAT_R8G8B8A8_UNORM, 1u, false, true, (i & 1) != 0, (i & 2) != 0);
			off[i] = made.size() == 1u ? Apart(made[0], right) : 1000.0;
		}
		char text[200];
		std::snprintf(text, sizeof(text), "off by %.3f of 255 with both, %.3f without. Only parts of a pixel %.3f, only a sharp read %.3f", off[3], off[0], off[1], off[2]);
		Check((std::string("Frayxel: something fine that goes by, ") + name).c_str(), off[3] < 0.96 * off[0], text);
	}
	// An interface in the picture, over a scene that goes by and has a disc that goes its own way
	for (const auto& [name, pan, f] : { std::tuple{ "slow", std::pair{ 5.0, -3.0 }, DXGI_FORMAT_R8G8B8A8_UNORM }, std::tuple{ "quick", std::pair{ 19.0, 6.0 }, DXGI_FORMAT_R8G8B8A8_UNORM },
			 std::tuple{ "standing", std::pair{ 0.0, 0.0 }, DXGI_FORMAT_R8G8B8A8_UNORM }, std::tuple{ "quick, HDR10", std::pair{ 19.0, 6.0 }, DXGI_FORMAT_R10G10B10A2_UNORM },
			 std::tuple{ "quick, half floats", std::pair{ 19.0, 6.0 }, DXGI_FORMAT_R16G16B16A16_FLOAT } })
	{
		Move move;
		move.pan[0] = pan.first, move.pan[1] = pan.second;
		const Scene scene{ w, h, move };
		const auto at = [&](double t, bool ink) {
			return Draw(w, h, [&](double x, double y, double* rgb) {
				double bx = 0.0, by = 0.0;
				scene.Before(x, y, t, bx, by);
				const bool disc = scene.Disc(x, y, t);
				const double v = Texture(bx + 500.0, by + 500.0, disc ? 7u : 1u);
				rgb[0] = disc ? 0.3 + 0.6 * v : 0.05 + 0.7 * v, rgb[1] = disc ? 0.2 + 0.5 * v : 0.05 + 0.75 * v, rgb[2] = disc ? 0.1 + 0.4 * v : 0.1 + 0.6 * v;
				double color[3];
				if (const double share = ink ? Ink(x, y, color) : 0.0; share > 0.0)
					for (int c = 0; c < 3; ++c)
						rgb[c] += (color[c] - rgb[c]) * share;
			});
		};
		const Image a = at(0.0, true), b = at(1.0, true), right = at(0.5, true);
		const std::vector<Image> earlier{ at(-3.0, true), at(-2.0, true), at(-1.0, true) };
		const auto with = Frames(bench, a, b, w, h, f, 1u, false, true, true, true, true, earlier), without = Frames(bench, a, b, w, h, f, 1u, false, true, true, true, false, earlier);
		const auto bare = Frames(bench, at(0.0, false), at(1.0, false), w, h, f, 1u);
		if (with.size() != 1u || without.size() != 1u || bare.size() != 1u)
		{
			Check((std::string("Frayxel: an interface, the view ") + name).c_str(), false);
			continue;
		}
		const auto on = ApartAtInk(with[0], right, w, h), off = ApartAtInk(without[0], right, w, h), none = ApartAtInk(bare[0], at(0.5, false), w, h);
		Dump(std::string(name) + "_with", with[0], w, h), Dump(std::string(name) + "_before", without[0], w, h), Dump(std::string(name) + "_right", right, w, h);
		char text[200];
		std::snprintf(text, sizeof(text), "at it off by %.2f of 255, %.2f as before; elsewhere %.3f and %.3f. The scene alone: %.2f and %.3f", on.first, off.first, on.second, off.second, none.first, none.second);
		Check((std::string("Frayxel: an interface, the view ") + name).c_str(), on.first <= 0.8 * off.first && on.second <= off.second * 1.02 + 0.005, text);
	}
}

// The motion picked from nine, smoothed, and the composition that goes with it
inline void Ranked(Bench& bench)
{
	constexpr int w = 960, h = 540;
	double sum[2]{};
	for (const auto& [name, pan, turn, f] : { std::tuple{ "", std::pair{ 19.0, 6.0 }, 0.0, DXGI_FORMAT_R8G8B8A8_UNORM }, std::tuple{ ", quick", std::pair{ 38.0, -4.0 }, 0.0, DXGI_FORMAT_R8G8B8A8_UNORM },
			 std::tuple{ ", turning", std::pair{ 9.0, 5.0 }, 2.0, DXGI_FORMAT_R8G8B8A8_UNORM }, std::tuple{ ", quick, HDR10", std::pair{ 38.0, -4.0 }, 0.0, DXGI_FORMAT_R10G10B10A2_UNORM },
			 std::tuple{ ", quick, half floats", std::pair{ 38.0, -4.0 }, 0.0, DXGI_FORMAT_R16G16B16A16_FLOAT } })
	{
		Move move;
		move.pan[0] = pan.first, move.pan[1] = pan.second, move.turn = turn;
		const Scene scene{ w, h, move };
		const auto at = [&](double t) { return Draw(w, h, [&](double x, double y, double* rgb) { scene.Color(x, y, t, rgb); }); };
		const Image a = at(0.0), b = at(1.0), right = at(0.5);
		const auto with = Frames(bench, a, b, w, h, f, 1u), without = Frames(bench, a, b, w, h, f, 1u, false, true, true, true, true, {}, false);
		const bool made = with.size() == 1u && without.size() == 1u;
		const double on = made ? Apart(with[0], right) : 1000.0, off = made ? Apart(without[0], right) : 0.0;
		sum[0] += off, sum[1] += on;
		char text[120];
		std::snprintf(text, sizeof(text), "off by %.3f of 255, %.3f without it", on, off);
		Check((std::string("Frayxel: the motion is picked from nine") + name).c_str(), on < 1.05 * off, text);
	}
	char text[120];
	std::snprintf(text, sizeof(text), "%.1f %% less", 100.0 * (1.0 - sum[1] / sum[0]));
	Check("Frayxel: all of them together are nearer to the scene", sum[1] < sum[0], text);
}

// A place a rounding away from the picture's edge: whether it's outside doesn't hang on the card's last bit, and what stands still isn't mended
inline void Edges(Bench& bench)
{
	D3D12_DESCRIPTOR_RANGE range{ D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1u, 2u, 0u, 0u };
	D3D12_ROOT_PARAMETER params[2]{};
	params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
	params[0].Constants = { 0u, 0u, 4u };
	params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
	params[1].DescriptorTable = { 1u, &range };
	const D3D12_ROOT_SIGNATURE_DESC desc{ 2u, params, 0u, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE };
	const D3D12_DESCRIPTOR_HEAP_DESC h{ D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 1u, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0u };
	ComPtr<ID3DBlob> blob, error;
	ComPtr<ID3D12RootSignature> root;
	ComPtr<ID3D12DescriptorHeap> heap;
	const auto told = bench.Make(D3D12_HEAP_TYPE_DEFAULT, 8u, 4u, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	bool ready = told && SUCCEEDED(D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &error)) &&
		SUCCEEDED(bench.device->CreateRootSignature(0u, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&root))) && SUCCEEDED(bench.device->CreateDescriptorHeap(&h, IID_PPV_ARGS(&heap)));
	if (ready)
		bench.device->CreateUnorderedAccessView(told.Get(), nullptr, nullptr, heap->GetCPUDescriptorHandleForHeapStart());
	for (const bool hdr : { false, true })
	{
		D3D12_COMPUTE_PIPELINE_STATE_DESC p{};
		p.pRootSignature = root.Get();
		p.CS = hdr ? D3D12_SHADER_BYTECODE{ g_XemfgFrayxelEdgeHdr, sizeof(g_XemfgFrayxelEdgeHdr) } : D3D12_SHADER_BYTECODE{ g_XemfgFrayxelEdge, sizeof(g_XemfgFrayxelEdge) };
		ComPtr<ID3D12PipelineState> state;
		ready = ready && SUCCEEDED(bench.device->CreateComputePipelineState(&p, IID_PPV_ARGS(&state)));
		std::string wrong = ready ? "" : "it can't be asked";
		if (ready)
		{
			const UINT constants[4] = { 800u, 448u, 0u, 0u };
			bench.list->SetDescriptorHeaps(1u, heap.GetAddressOf());
			bench.list->SetComputeRootSignature(root.Get());
			bench.list->SetPipelineState(state.Get());
			bench.list->SetComputeRoot32BitConstants(0u, 4u, constants, 0u);
			bench.list->SetComputeRootDescriptorTable(1u, heap->GetGPUDescriptorHandleForHeapStart());
			bench.list->Dispatch(1u, 1u, 1u);
			UINT pitch = 0u;
			const std::vector<BYTE> bytes = Download(bench, told.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, pitch);
			for (UINT y = 0u; y < 4u && !bytes.empty(); ++y)
				for (UINT x = 0u; x < 8u; ++x)
				{
					const bool right[4] = { x < 2u, x >= 6u, x >= 4u, x >= 4u }; // outside, far enough inside, and two that differ enough to be mended
					for (UINT c = 0u; c < 4u; ++c)
						if ((bytes[static_cast<size_t>(y) * pitch + x * 4u + c] != 0u) != right[c])
							wrong += " " + std::to_string(x) + "," + std::to_string(y) + "," + std::to_string(c);
				}
			if (bytes.empty())
				wrong = "it didn't run";
		}
		Check(hdr ? "Frayxel: at the picture's edge, HDR" : "Frayxel: at the picture's edge", wrong.empty(), wrong);
	}
}

inline void Run()
{
	Bench bench;
	if (!bench.Open())
	{
		Check("Frayxel: the bench opens", false);
		return;
	}
	Between(bench, "Frayxel's frames are nearer to the scene than a blend", 640, 360, DXGI_FORMAT_R8G8B8A8_UNORM, 1u);
	Between(bench, "Frayxel: three frames, an odd size, the view turns", 641, 363, DXGI_FORMAT_R8G8B8A8_UNORM, 3u, { { 7.0, 3.0 }, 2.0 });
	Between(bench, "Frayxel: HDR10", 640, 360, DXGI_FORMAT_R10G10B10A2_UNORM, 2u);
	Between(bench, "Frayxel: half floats", 640, 360, DXGI_FORMAT_R16G16B16A16_FLOAT, 2u);

	Together(bench, "Frayxel: a quarter and three quarters in one pass", 1280, 720, DXGI_FORMAT_R8G8B8A8_UNORM, 3u);
	Together(bench, "Frayxel: one and two thirds in one pass", 1280, 720, DXGI_FORMAT_R8G8B8A8_UNORM, 2u);
	Together(bench, "Frayxel: the same in HDR10, an odd size", 1281, 721, DXGI_FORMAT_R10G10B10A2_UNORM, 5u);
	const Scene scene{ 640, 360, {} };
	const Image dark = Draw(640, 360, [&](double x, double y, double* rgb) { scene.Color(x, y, 0.0, rgb); for (int c = 0; c < 3; ++c) rgb[c] *= 0.25; });
	const Image bright = Draw(640, 360, [&](double x, double y, double* rgb) { scene.Color(x + 3000.0, y, 0.0, rgb); for (int c = 0; c < 3; ++c) rgb[c] = 0.5 + 0.5 * rgb[c]; });
	const std::vector<Image> cut = Frames(bench, dark, bright, 640u, 360u, DXGI_FORMAT_R8G8B8A8_UNORM, 2u), fresh = Frames(bench, dark, bright, 640u, 360u, DXGI_FORMAT_R8G8B8A8_UNORM, 1u, true);
	const double first = cut.size() == 2u ? Apart(cut[0], dark) : 1000.0, last = cut.size() == 2u ? Apart(cut[1], bright) : 1000.0;
	Check("Frayxel: a cut has the nearer picture instead of a blend", first < 0.5 && last < 0.5, std::to_string(first) + " and " + std::to_string(last));
	Check("Frayxel: nothing of a picture that doesn't belong to it", fresh.size() == 1u && Apart(fresh[0], bright) < 0.5);
	Check("Frayxel: a small picture", Frames(bench, Draw(64, 64, [&](double x, double y, double* rgb) { scene.Color(x + 200.0, y + 100.0, 0.0, rgb); }),
		Draw(64, 64, [&](double x, double y, double* rgb) { scene.Color(x + 200.0, y + 100.0, 0.2, rgb); }), 64u, 64u, DXGI_FORMAT_R8G8B8A8_UNORM, 1u).size() == 1u);

	// A railing that goes by at nearly the distance of its rails. Not two of them are alike, so where each went can be told
	{
		const auto railing = [](double gone, bool across) {
			return Draw(640, 360, [=](double x, double y, double* rgb) {
				const double along = across ? y : x, beside = across ? x : y, u = along + 0.012 * beside - gone, k = std::round(u / 8.0);
				const double alpha = std::clamp(1.46 - std::fabs(u - 8.0 * k - 0.88 * std::sin(1.78 * k)), 0.0, 1.0);
				rgb[0] = rgb[1] = rgb[2] = (38.0 + alpha * (117.0 + 50.0 * std::cos(2.3 * k) + 15.0 * std::sin(0.03 * beside))) / 255.0;
			});
		};
		for (const bool across : { false, true })
		{
			const Image a = railing(-3.75, across), b = railing(3.75, across), right = railing(0.0, across);
			const std::vector<Image> with = Frames(bench, a, b, 640u, 360u, DXGI_FORMAT_R8G8B8A8_UNORM, 1u), without = Frames(bench, a, b, 640u, 360u, DXGI_FORMAT_R8G8B8A8_UNORM, 1u, false, false);
			const double on = with.size() == 1u ? Apart(with[0], right) : 1000.0, off = without.size() == 1u ? Apart(without[0], right) : 1000.0;
			Check(across ? "Frayxel: a railing that goes by, up and down" : "Frayxel: a railing that goes by", on < 9.0 && on < 0.7 * off, "off by " + std::to_string(on) + " of 255, " + std::to_string(off) + " without the second look");
		}
		// And nothing changes where there is none
		const Scene usual{ 640, 360, {} };
		const auto at = [&](double t) { return Draw(640, 360, [&](double x, double y, double* rgb) { usual.Color(x, y, t, rgb); }); };
		const std::vector<Image> with = Frames(bench, at(0.0), at(1.0), 640u, 360u, DXGI_FORMAT_R8G8B8A8_UNORM, 1u), without = Frames(bench, at(0.0), at(1.0), 640u, 360u, DXGI_FORMAT_R8G8B8A8_UNORM, 1u, false, false);
		Check("Frayxel: a scene without a railing stays the same", with.size() == 1u && without.size() == 1u && Apart(with[0], without[0]) < 0.05,
			with.size() == 1u && without.size() == 1u ? "off by " + std::to_string(Apart(with[0], without[0])) + " of 255" : "");
	}

	Edges(bench);
	Extras(bench);
	Ranked(bench);
	TwoMotions(bench);
	Costs(bench);

	Off ours, flows;
	Motion(bench, "motion, a slow view", { { 5.0, -2.0 }, 0.0, { -10.0, 4.0 }, 90.0 }, ours, flows);
	Motion(bench, "motion, a quick view", { { 46.0, 11.0 }, 0.0, { -10.0, 4.0 }, 90.0 }, ours, flows);
	Motion(bench, "motion, a very quick view", { { 120.0, -20.0 }, 0.0, { 0.0, 0.0 }, 90.0 }, ours, flows);
	Motion(bench, "motion, the view turns", { { 0.0, 0.0 }, 3.0, { 20.0, 0.0 }, 90.0 }, ours, flows);
	Motion(bench, "motion, a quick disc and a view that stands", { { 0.0, 0.0 }, 0.0, { 60.0, -30.0 }, 120.0 }, ours, flows);
	Motion(bench, "motion, a small quick disc", { { 3.0, 0.0 }, 0.0, { 60.0, -30.0 }, 30.0 }, ours, flows);
	char text[160];
	std::snprintf(text, sizeof(text), "Frayxel off by %.2f pixels, %.1f %% by more than one; the optical flow %.2f and %.1f %%", ours.Mean(), ours.Wrong(), flows.Mean(), flows.Wrong());
	Check("Frayxel finds the motion", ours.Wrong() < 25.0, text);
	upscale_checks::Messages(bench);
}
} // namespace frayxel_checks
