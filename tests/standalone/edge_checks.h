// SPDX-License-Identifier: GPL-3.0-or-later
//
// The edges of the frames by themselves (src/standalone/Edges.h): two pictures of a scene that is known at every point, and a frame between them
// that is right but for a wrong color where only one of the two pictures has the scene. Included by standalone_test.cpp, after
// upscale_checks.h.

#include "../../src/standalone/Edges.h"

namespace edge_checks
{
using upscale_checks::Bench;
constexpr int kWidth = 320, kHeight = 180, kDoor[4] = { 0, 60, 24, 120 }, kSign[4] = { 8, 130, 48, 160 }; // the interface: it stands still. The motion knows of the door alone
constexpr double kPan[2] = { 12.0, -6.0 };                                // from one picture to the next. A third of it is a whole number of pixels, too

struct Way
{
	bool cut = false;   // the older picture isn't kept
	bool rim = false;   // the motion is an optical flow's, which has nothing to compare at the edge and says that nothing moves there
	bool still = false; // and the pass isn't told that
};
struct Found
{
	bool ran = false;
	int lost = 0, mended = 0, worse = 0, touched = 0, door = 0; // places with the wrong color, those that are right now and those with another wrong one; right ones that are
	                                                              // changed; those under the interface
	std::string Say() const { return std::to_string(mended) + " of " + std::to_string(lost) + " are right now, " + std::to_string(worse) + " differently wrong, " + std::to_string(touched) + " others changed, " + std::to_string(door) + " of the interface"; }
};

inline bool In(const int* r, int x, int y) { return x >= r[0] && x < r[2] && y >= r[1] && y < r[3]; }
inline bool Interface(int x, int y) { return In(kDoor, x, y) || In(kSign, x, y); }
inline BYTE Color(int x, int y, double t)
{
	if (Interface(x, y))
		return static_cast<BYTE>(x / 3 % 2 ? 250 : 5);
	return static_cast<BYTE>(std::lround(255.0 * upscale_checks::Scene(x + 0.5 - kPan[0] * t + 40.0, y + 0.5 - kPan[1] * t + 20.0)));
}

inline Found Mended(Bench& bench, double share, const Way& way = {})
{
	Found found;
	constexpr auto kRead = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
	constexpr UINT w = kWidth, h = kHeight, mw = w / 2u, mh = h / 2u, pitch = (w * 4u + 255u) & ~255u;
	constexpr BYTE kWrong[4] = { 255, 0, 255, 255 };
	const auto texture = [&](UINT tw, UINT th, DXGI_FORMAT f, D3D12_RESOURCE_FLAGS flags) { return bench.Make(D3D12_HEAP_TYPE_DEFAULT, tw, th, f, flags, D3D12_RESOURCE_STATE_COPY_DEST); };
	const auto older = texture(w, h, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE), newer = texture(w, h, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE),
		frame = texture(w, h, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS), motion = texture(mw, mh, DXGI_FORMAT_R16G16_FLOAT, D3D12_RESOURCE_FLAG_NONE);
	const auto up = bench.Make(D3D12_HEAP_TYPE_UPLOAD, 0, 0, DXGI_FORMAT_UNKNOWN, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, UINT64{ 4u } * pitch * h);
	const auto back = bench.Make(D3D12_HEAP_TYPE_READBACK, 0, 0, DXGI_FORMAT_UNKNOWN, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, UINT64{ pitch } * h);
	BYTE* bytes = nullptr;
	if (!older || !newer || !frame || !motion || !up || !back || FAILED(up->Map(0, nullptr, reinterpret_cast<void**>(&bytes))))
		return found;
	// Whether only one of the two pictures has what the frame shows here
	const auto lost = [&](int x, int y) {
		const auto in = [&](double by) { const double px = x + 0.5 + by * kPan[0], py = y + 0.5 + by * kPan[1]; return px >= 0.0 && px <= w && py >= 0.0 && py <= h; };
		return !Interface(x, y) && in(1.0 - share) != in(-share);
	};
	const auto half = [](float v) { // of a number that isn't 0 and not small
		uint32_t b;
		std::memcpy(&b, &v, 4u);
		return static_cast<uint16_t>(v == 0.0f ? 0u : ((b >> 16) & 0x8000u) | ((((b >> 23) & 255u) - 112u) << 10) | ((b >> 13) & 1023u));
	};
	for (int y = 0; y < kHeight; ++y)
		for (int x = 0; x < kWidth; ++x)
			for (size_t i = 0; i < 3u; ++i)
			{
				BYTE* const p = bytes + (i * h + static_cast<size_t>(y)) * pitch + static_cast<size_t>(x) * 4u;
				p[0] = p[1] = p[2] = Color(x, y, i == 0u ? 0.0 : i == 1u ? 1.0 : share);
				p[3] = 255;
				if (i == 2u && lost(x, y))
					std::memcpy(p, kWrong, 4u);
			}
	for (int y = 0; y < static_cast<int>(mh); ++y)
		for (int x = 0; x < static_cast<int>(mw); ++x)
		{
			const bool rim = way.rim && (x < 7 || y < 5 || x >= static_cast<int>(mw) - 7 || y >= static_cast<int>(mh) - 5), stands = rim || In(kDoor, x * 2, y * 2);
			uint16_t* const m = reinterpret_cast<uint16_t*>(bytes + (3u * h + static_cast<size_t>(y)) * pitch) + static_cast<size_t>(x) * 2u;
			m[0] = stands ? uint16_t{ 0 } : half(static_cast<float>(-kPan[0]));
			m[1] = stands ? uint16_t{ 0 } : half(static_cast<float>(-kPan[1]));
		}
	const std::vector<BYTE> was(bytes, bytes + size_t{ 4u } * pitch * h);
	up->Unmap(0, nullptr);

	const auto place = [&](ID3D12Resource* buffer, UINT64 offset, DXGI_FORMAT f, UINT tw, UINT th) {
		D3D12_TEXTURE_COPY_LOCATION at{};
		at.pResource = buffer;
		at.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
		at.PlacedFootprint.Offset = offset;
		at.PlacedFootprint.Footprint = { f, tw, th, 1u, pitch };
		return at;
	};
	ID3D12Resource* const all[4] = { older.Get(), newer.Get(), frame.Get(), motion.Get() };
	for (UINT i = 0u; i < 4u; ++i)
	{
		D3D12_TEXTURE_COPY_LOCATION to{};
		to.pResource = all[i];
		const D3D12_TEXTURE_COPY_LOCATION from = i == 3u ? place(up.Get(), UINT64{ i } * h * pitch, DXGI_FORMAT_R16G16_FLOAT, mw, mh) : place(up.Get(), UINT64{ i } * h * pitch, DXGI_FORMAT_R8G8B8A8_UNORM, w, h);
		bench.list->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
	}
	D3D12_RESOURCE_BARRIER b[3] = { xemfg_standalone::Transition(older.Get(), D3D12_RESOURCE_STATE_COPY_DEST, kRead), xemfg_standalone::Transition(newer.Get(), D3D12_RESOURCE_STATE_COPY_DEST, kRead),
		xemfg_standalone::Transition(frame.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS) };
	bench.list->ResourceBarrier(3, b);
	xemfg_standalone::Edges edges;
	if (!edges.Prepare(bench.device.Get(), w, h, mw, mh, DXGI_FORMAT_R8G8B8A8_UNORM))
		return found;
	edges.Keep(bench.list.Get(), older.Get());
	if (way.cut)
		edges.Forget();
	edges.Mend(bench.list.Get(), 9u, newer.Get(), motion.Get(), frame.Get(), static_cast<float>(share), way.rim && !way.still);
	b[0] = xemfg_standalone::Transition(frame.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
	bench.list->ResourceBarrier(1, b);
	D3D12_TEXTURE_COPY_LOCATION from{};
	from.pResource = frame.Get();
	const D3D12_TEXTURE_COPY_LOCATION to = place(back.Get(), 0u, DXGI_FORMAT_R8G8B8A8_UNORM, w, h);
	bench.list->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
	if (!bench.Run() || FAILED(back->Map(0, nullptr, reinterpret_cast<void**>(&bytes))))
		return found;
	for (int y = 0; y < kHeight; ++y)
		for (int x = 0; x < kWidth; ++x)
		{
			const size_t at = static_cast<size_t>(y) * pitch + static_cast<size_t>(x) * 4u;
			const bool changed = std::memcmp(bytes + at, was.data() + size_t{ 2u } * h * pitch + at, 4u) != 0;
			if (lost(x, y))
			{
				++found.lost;
				bool right = true;
				for (size_t c = 0u; c < 3u; ++c)
					right &= std::abs(bytes[at + c] - Color(x, y, share)) <= 2;
				found.mended += right;
				found.worse += changed && !right;
			}
			else if (Interface(x, y))
				found.door += changed;
			else
				found.touched += changed;
		}
	back->Unmap(0, nullptr);
	found.ran = true;
	return found;
}

inline void Run()
{
	Bench bench;
	if (!bench.Open())
	{
		Check("the frames' edges: the bench opens", false);
		return;
	}
	const Found middle = Mended(bench, 0.5), third = Mended(bench, 1.0 / 3.0), rim = Mended(bench, 0.5, { false, true }), untold = Mended(bench, 0.5, { false, true, true }),
		cut = Mended(bench, 0.5, { true });
	// Some stay: where a flat place looks as if it stood still, and where the place that they would come from is under the interface
	const auto good = [](const Found& f, int percent) { return f.ran && f.lost > 1000 && f.mended * 100 >= f.lost * percent && f.worse == 0 && f.touched == 0 && f.door == 0; };
	Check("the frames' edges come from the picture that has them", good(middle, 75) && good(third, 75), middle.Say() + "; at a third " + third.Say());
	Check("the frames' edges: the motion is taken further in with an optical flow", good(rim, 75) && untold.ran && untold.mended < rim.mended / 2, rim.Say() + "; without that " + untold.Say());
	Check("the frames' edges stay after a cut", cut.ran && cut.mended < cut.lost / 20 && cut.touched == 0 && cut.door == 0, cut.Say());
	upscale_checks::Messages(bench);
}
} // namespace edge_checks
