// SPDX-License-Identifier: GPL-3.0-or-later
//
// The passes around super resolution by themselves (src/standalone/front/UpscalerSteady.cpp): a scene that is known at every point takes the place of
// the upscaler's picture, with dots that blink or a trail in it, and what comes out is compared with the scene. Included by standalone_test.cpp,
// after upscale_checks.h.

namespace steady_checks
{
using upscale_checks::Bench;
constexpr auto kRead = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
constexpr auto kWrite = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
constexpr int kOut[2] = { 384, 216 }, kDrawn[2] = { 192, 108 }; // twice as many each way
using Image = std::vector<double>;                              // gray, 0 to 1

struct Scene
{
	double pan = 0.0;               // of the output's pixels a picture, to the right
	double disc = 0.0, radius = 0.0; // the disc's way, and 0: there is none

	bool Disc(double x, double y, double t) const { return radius > 0.0 && std::hypot(x - 90.0 - disc * t, y - 108.0) < radius; }
	double At(double x, double y, double t) const { return Disc(x, y, t) ? 0.95 : 0.6 * upscale_checks::Scene(x - pan * t, y); }
};
// One picture, over what lies within each pixel
inline Image Draw(const Scene& scene, const int* size, double t, double jitterX = 0.0, double jitterY = 0.0) // which moves the picture, in its pixels
{
	Image image(static_cast<size_t>(size[0]) * size[1]);
	const double ratio = static_cast<double>(kOut[0]) / size[0];
	for (int y = 0; y < size[1]; ++y)
		for (int x = 0; x < size[0]; ++x)
			for (int s = 0; s < 16; ++s)
				image[static_cast<size_t>(y) * size[0] + x] += scene.At((x + (s % 4 + 0.5) * 0.25 - jitterX) * ratio, (y + (s / 4 + 0.5) * 0.25 - jitterY) * ratio, t) / 16.0;
	return image;
}
inline double Apart(const Image& a, const Image& b) // on average, in levels of 255
{
	double sum = 0.0;
	for (size_t i = 0u; i < a.size(); ++i)
		sum += std::fabs(a[i] - b[i]);
	return sum * 255.0 / static_cast<double>(a.size());
}

class Rig
{
public:
	explicit Rig(Bench& b) : bench(b)
	{
		const auto texture = [&](const int* s, DXGI_FORMAT f, D3D12_RESOURCE_FLAGS flags) {
			return bench.Make(D3D12_HEAP_TYPE_DEFAULT, static_cast<UINT>(s[0]), static_cast<UINT>(s[1]), f, flags, D3D12_RESOURCE_STATE_COPY_DEST);
		};
		all[0] = texture(kDrawn, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE);
		all[1] = texture(kDrawn, DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_NONE);
		all[2] = texture(kDrawn, DXGI_FORMAT_R32G32_FLOAT, D3D12_RESOURCE_FLAG_NONE);
		all[3] = texture(kOut, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
		up = bench.Make(D3D12_HEAP_TYPE_UPLOAD, 0, 0, DXGI_FORMAT_UNKNOWN, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, 4u * kPart);
		back = bench.Make(D3D12_HEAP_TYPE_READBACK, 0, 0, DXGI_FORMAT_UNKNOWN, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, 2u * kPart);
	}

	// What comes out for the scene at t, when the upscaler made `upscaled` of it. vectors: those that the upscaler would get. Empty: it failed
	Image Run(const Scene& scene, int t, const Image& upscaled, bool trails, double share, std::vector<float>* vectors = nullptr)
	{
		const Image drawn = Draw(scene, kDrawn, t, 0.35, -0.25);
		BYTE* bytes = nullptr;
		if (!up || !back || FAILED(up->Map(0, nullptr, reinterpret_cast<void**>(&bytes))))
			return {};
		const auto gray = [](BYTE* p, double v) { p[0] = p[1] = p[2] = static_cast<BYTE>(std::lround(std::clamp(v, 0.0, 1.0) * 255.0)); p[3] = 255; };
		for (int y = 0; y < kDrawn[1]; ++y)
			for (int x = 0; x < kDrawn[0]; ++x)
			{
				const bool disc = scene.Disc(x * 2.0 + 1.0, y * 2.0 + 1.0, t);
				const size_t at = static_cast<size_t>(y) * kPitch;
				gray(bytes + at + x * 4u, drawn[static_cast<size_t>(y) * kDrawn[0] + x]);
				reinterpret_cast<float*>(bytes + kPart + at)[x] = disc ? 0.5f : 0.9f;
				float* const m = reinterpret_cast<float*>(bytes + 2u * kPart + at) + x * 2;
				m[0] = static_cast<float>(-(disc ? scene.disc : scene.pan) / 2.0);
				m[1] = 0.0f;
			}
		for (int y = 0; y < kOut[1]; ++y)
			for (int x = 0; x < kOut[0]; ++x)
				gray(bytes + 3u * kPart + static_cast<size_t>(y) * kPitch + x * 4u, upscaled[static_cast<size_t>(y) * kOut[0] + x]);
		up->Unmap(0, nullptr);
		constexpr DXGI_FORMAT kFormats[4] = { DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32G32_FLOAT, DXGI_FORMAT_R8G8B8A8_UNORM };
		D3D12_RESOURCE_BARRIER b[4]{};
		for (UINT i = 0u; i < 4u; ++i)
		{
			D3D12_TEXTURE_COPY_LOCATION to{};
			to.pResource = all[i].Get();
			const D3D12_TEXTURE_COPY_LOCATION from = Place(up.Get(), i * kPart, kFormats[i], i == 3u ? kOut : kDrawn);
			bench.list->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
			b[i] = xemfg_standalone::Transition(all[i].Get(), D3D12_RESOURCE_STATE_COPY_DEST, i == 3u ? kWrite : kRead);
		}
		bench.list->ResourceBarrier(4, b);

		OptiUpscale u{};
		u.size = sizeof(u);
		u.commandList = bench.list.Get();
		u.color = { all[0].Get(), static_cast<uint32_t>(kRead), static_cast<uint32_t>(kDrawn[0]), static_cast<uint32_t>(kDrawn[1]) };
		u.depth = { all[1].Get(), static_cast<uint32_t>(kRead), u.color.width, u.color.height };
		u.motion = { all[2].Get(), static_cast<uint32_t>(kRead), u.color.width, u.color.height };
		u.output = { all[3].Get(), static_cast<uint32_t>(kWrite), static_cast<uint32_t>(kOut[0]), static_cast<uint32_t>(kOut[1]) };
		u.renderWidth = u.color.width;
		u.renderHeight = u.color.height;
		u.motionScaleX = u.motionScaleY = 1.0f;
		u.jitterX = 0.35f;
		u.jitterY = -0.25f;
		u.cameraNear = 0.1f;
		u.cameraFar = 1000.0f;
		std::string why;
		if (!around && !(around = xemfg_standalone::MakeSteadier(bench.device.Get(), u, why)))
		{
			std::printf("%s\n", why.c_str());
			return {};
		}
		OptiUpscale given = u;
		if (trails)
			around->Before(given);
		around->Behind(u, trails, static_cast<float>(share));
		around->Next();

		auto* const changed = static_cast<ID3D12Resource*>(given.motion.resource);
		D3D12_RESOURCE_BARRIER c[2] = { xemfg_standalone::Transition(all[3].Get(), kWrite, D3D12_RESOURCE_STATE_COPY_SOURCE), xemfg_standalone::Transition(changed, kRead, D3D12_RESOURCE_STATE_COPY_SOURCE) };
		bench.list->ResourceBarrier(2, c);
		for (UINT i = 0u; i < 2u; ++i)
		{
			D3D12_TEXTURE_COPY_LOCATION from{};
			from.pResource = i == 0u ? all[3].Get() : changed;
			const D3D12_TEXTURE_COPY_LOCATION to = Place(back.Get(), i * kPart, i == 0u ? DXGI_FORMAT_R8G8B8A8_UNORM : DXGI_FORMAT_R32G32_FLOAT, i == 0u ? kOut : kDrawn);
			bench.list->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
			std::swap(c[i].Transition.StateBefore, c[i].Transition.StateAfter);
		}
		bench.list->ResourceBarrier(2, c);
		for (auto& s : b)
			std::swap(s.Transition.StateBefore, s.Transition.StateAfter);
		bench.list->ResourceBarrier(4, b);
		if (!bench.Run() || FAILED(back->Map(0, nullptr, reinterpret_cast<void**>(&bytes))))
			return {};
		Image image(upscaled.size());
		for (int y = 0; y < kOut[1]; ++y)
			for (int x = 0; x < kOut[0]; ++x)
				image[static_cast<size_t>(y) * kOut[0] + x] = bytes[static_cast<size_t>(y) * kPitch + x * 4u + 1u] / 255.0;
		if (vectors)
		{
			vectors->clear();
			for (int y = 0; y < kDrawn[1]; ++y)
				for (int x = 0; x < kDrawn[0]; ++x)
					vectors->push_back(reinterpret_cast<const float*>(bytes + kPart + static_cast<size_t>(y) * kPitch)[x * 2]);
		}
		back->Unmap(0, nullptr);
		return image;
	}

private:
	static constexpr UINT kPitch = 1536u;
	static constexpr UINT64 kPart = UINT64{ kPitch } * 216u;
	static D3D12_TEXTURE_COPY_LOCATION Place(ID3D12Resource* buffer, UINT64 offset, DXGI_FORMAT f, const int* size)
	{
		D3D12_TEXTURE_COPY_LOCATION at{};
		at.pResource = buffer;
		at.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
		at.PlacedFootprint.Offset = offset;
		at.PlacedFootprint.Footprint = { f, static_cast<UINT>(size[0]), static_cast<UINT>(size[1]), 1u, kPitch };
		return at;
	}
	Bench& bench;
	ComPtr<ID3D12Resource> all[4], up, back; // color, depth, motion, output
	std::unique_ptr<xemfg_standalone::SrSteadier> around;
};

inline uint32_t Dice(int a, int b, int c)
{
	uint32_t h = static_cast<uint32_t>(a) * 374761393u + static_cast<uint32_t>(b) * 668265263u + static_cast<uint32_t>(c) * 2246822519u;
	h = (h ^ (h >> 13)) * 1274126177u;
	return h ^ (h >> 16);
}

// How much the picture changes from one to the next although nothing moves, and how far it is from the scene, both before and after
inline void Dots(Bench& bench, const char* name, bool pattern, double pan, double calmer, double nearer)
{
	Rig rig(bench);
	const Scene scene{ pan };
	double blinks[2]{}, off[2]{};
	Image last[2], right;
	for (int t = 0; t < 12; ++t)
	{
		right = Draw(scene, kOut, t);
		Image now[2] = { right, {} };
		for (int y = 0; y < kOut[1]; ++y)
			for (int x = 0; x < kOut[0]; ++x)
			{
				const int px = x / 2, py = y / 2; // the game's pixel
				if (pattern) // every other pixel lighter, and the other way round in some places from one picture to the next
					now[0][static_cast<size_t>(y) * kOut[0] + x] += ((px + py) & 1) == static_cast<int>(Dice(px / 8, py / 8, t) & 1u) ? 0.05 : -0.05;
				else if (Dice(px, py, t) % 50u == 0u)
					now[0][static_cast<size_t>(y) * kOut[0] + x] += 0.3;
			}
		now[1] = rig.Run(scene, t, now[0], false, 1.0);
		if (now[1].empty())
		{
			Check(name, false);
			return;
		}
		if (t >= 8)
			for (int i = 0; i < 2; ++i)
			{
				blinks[i] += (pan == 0.0 ? Apart(now[i], last[i]) : 0.0) / 4.0;
				off[i] += Apart(now[i], right) / 4.0;
			}
		last[0] = now[0];
		last[1] = now[1];
	}
	char text[160];
	std::snprintf(text, sizeof(text), "from picture to picture %.2f, before %.2f; off by %.2f, before %.2f", blinks[1], blinks[0], off[1], off[0]);
	Check(name, blinks[1] <= calmer * blinks[0] && off[1] <= nearer * off[0], text);
}

inline void Run()
{
	Bench bench;
	if (!bench.Open())
	{
		Check("the passes around super resolution: the bench opens", false);
		return;
	}
	Dots(bench, "a pattern of every other pixel is evened out", true, 0.0, 0.3, 0.5);
	Dots(bench, "dots blink less", false, 0.0, 0.5, 0.8);
	Dots(bench, "dots in a view that moves", false, 3.0, 1.0, 0.95);

	// A clean picture: what it costs
	{
		Rig rig(bench);
		const Scene scene{ 3.0 };
		Image right, made;
		for (int t = 0; t < 12; ++t)
		{
			right = Draw(scene, kOut, t);
			made = rig.Run(scene, t, right, true, 1.0);
			if (made.empty())
				break;
		}
		const double off = made.empty() ? 1000.0 : Apart(made, right);
		Check("a picture without dots stays nearly as it is", off < 2.5, std::to_string(off) + " of 255 levels");
		Rig plain(bench);
		made = plain.Run(scene, 0, right, false, 0.0);
		Check("with both off nothing changes", !made.empty() && Apart(made, right) < 0.26, made.empty() ? "" : std::to_string(Apart(made, right)));
	}

	// A disc that goes 24 pixels a picture, and what the upscaler leaves of it behind it
	{
		Rig rig(bench);
		const Scene scene{ 0.0, 24.0, 30.0 };
		Image made, given, right;
		std::vector<float> vectors;
		constexpr int kLast = 4;
		for (int t = 0; t <= kLast; ++t)
		{
			right = Draw(scene, kOut, t);
			given = right;
			for (int y = 0; y < kOut[1]; ++y)
				for (int x = 0; x < kOut[0]; ++x)
					for (int ago = 2; ago >= 1; --ago)
						if (!scene.Disc(x + 0.5, y + 0.5, t) && scene.Disc(x + 0.5, y + 0.5, t - ago))
							given[static_cast<size_t>(y) * kOut[0] + x] += (0.95 - right[static_cast<size_t>(y) * kOut[0] + x]) * (ago == 1 ? 0.4 : 0.2);
			made = rig.Run(scene, t, given, true, 0.0, &vectors);
			if (made.empty())
				break;
		}
		double before = 0.0, after = 0.0, others = 0.0;
		int trail = 0, uncovered = 0, found = 0, wrong = 0;
		for (int y = 0; !made.empty() && y < kOut[1]; ++y)
			for (int x = 0; x < kOut[0]; ++x)
			{
				const size_t i = static_cast<size_t>(y) * kOut[0] + x;
				if (std::fabs(given[i] - right[i]) > 0.02)
				{
					++trail;
					before += std::fabs(given[i] - right[i]) * 255.0;
					after += std::fabs(made[i] - right[i]) * 255.0;
				}
				else
					others += std::fabs(made[i] - given[i]) * 255.0;
			}
		for (int y = 0; !made.empty() && y < kDrawn[1]; ++y)
			for (int x = 0; x < kDrawn[0]; ++x)
			{
				const bool was = scene.Disc(x * 2.0 + 1.0, y * 2.0 + 1.0, kLast - 1), is = scene.Disc(x * 2.0 + 1.0, y * 2.0 + 1.0, kLast);
				const bool off = vectors[static_cast<size_t>(y) * kDrawn[0] + x] > kDrawn[0];
				uncovered += was && !is;
				found += was && !is && off;
				wrong += off && !(was && !is);
			}
		char text[200];
		std::snprintf(text, sizeof(text), "off by %.1f there, before %.1f; %.2f elsewhere", after / (std::max)(trail, 1), before / (std::max)(trail, 1), others / (kOut[0] * kOut[1]));
		Check("less of a trail behind what moves fast", trail > 1000 && after < 0.4 * before && others / (kOut[0] * kOut[1]) < 0.3, text);
		std::snprintf(text, sizeof(text), "%d of %d places that were just uncovered, and %d others", found, uncovered, wrong);
		Check("what is uncovered has a motion vector off the screen", uncovered > 300 && found * 10 > uncovered * 8 && wrong < 10, text);
	}
	upscale_checks::Messages(bench);
}
} // namespace steady_checks
