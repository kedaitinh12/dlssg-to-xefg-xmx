// SPDX-License-Identifier: GPL-3.0-or-later
//
// The pass before super resolution that replaces numbers which are none (src/standalone/front/UpscalerClean.cpp), by itself with all kinds of numbers,
// and before DittoSR. Included by standalone_test.cpp, after steady_checks.h.

namespace clean_checks
{
using upscale_checks::Bench;
constexpr auto kRead = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
constexpr auto kWrite = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
constexpr auto kFrom = D3D12_RESOURCE_STATE_COPY_SOURCE, kTo = D3D12_RESOURCE_STATE_COPY_DEST;
constexpr UINT kW = 201u, kH = 117u; // not a multiple of the groups' 8

inline D3D12_TEXTURE_COPY_LOCATION Place(ID3D12Resource* buffer, UINT64 offset, DXGI_FORMAT f, UINT w, UINT h, UINT pitch)
{
	D3D12_TEXTURE_COPY_LOCATION at{};
	at.pResource = buffer;
	at.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
	at.PlacedFootprint.Offset = offset;
	at.PlacedFootprint.Footprint = { f, w, h, 1u, pitch };
	return at;
}
inline D3D12_TEXTURE_COPY_LOCATION Whole(ID3D12Resource* texture)
{
	D3D12_TEXTURE_COPY_LOCATION at{};
	at.pResource = texture;
	return at;
}
inline float Half(uint16_t h)
{
	const int e = h >> 10 & 31, m = h & 1023;
	const float v = e == 31 ? (m ? NAN : INFINITY) : e == 0 ? std::ldexp(static_cast<float>(m), -24) : std::ldexp(static_cast<float>(m + 1024), e - 25);
	return h & 0x8000 ? -v : v;
}
constexpr uint16_t kNan = 0x7E00, kInf = 0x7C00;

// The game's picture and motion vectors as the bytes of their textures, a line of theirs after the other
struct Given
{
	std::vector<BYTE> color, motion;
};

class Rig
{
public:
	Rig(Bench& b, DXGI_FORMAT colors, UINT bytes) : bench(b), format(colors), size(bytes), pitch((kW * bytes + 255u) & ~255u)
	{
		color = bench.Make(D3D12_HEAP_TYPE_DEFAULT, kW, kH, format, D3D12_RESOURCE_FLAG_NONE, kTo);
		motion = bench.Make(D3D12_HEAP_TYPE_DEFAULT, kW, kH, DXGI_FORMAT_R16G16_FLOAT, D3D12_RESOURCE_FLAG_NONE, kTo);
		depth = bench.Make(D3D12_HEAP_TYPE_DEFAULT, kW, kH, DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_NONE, kRead);
		up = bench.Make(D3D12_HEAP_TYPE_UPLOAD, 0, 0, DXGI_FORMAT_UNKNOWN, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, UINT64{ 2u } * pitch * kH);
		back = bench.Make(D3D12_HEAP_TYPE_READBACK, 0, 0, DXGI_FORMAT_UNKNOWN, D3D12_RESOURCE_FLAG_NONE, kTo, UINT64{ 2u } * pitch * kH);
	}

	// What an upscaler would get. Nothing: it failed
	Given Run(const Given& given)
	{
		BYTE* bytes = nullptr;
		if (!color || !motion || !depth || !up || !back || FAILED(up->Map(0, nullptr, reinterpret_cast<void**>(&bytes))))
			return {};
		for (UINT y = 0u; y < kH; ++y)
		{
			std::memcpy(bytes + size_t{ y } * pitch, given.color.data() + size_t{ y } * kW * size, size_t{ kW } * size);
			std::memcpy(bytes + size_t{ kH + y } * pitch, given.motion.data() + size_t{ y } * kW * 4u, size_t{ kW } * 4u);
		}
		up->Unmap(0, nullptr);
		ID3D12Resource* const all[2] = { color.Get(), motion.Get() };
		const DXGI_FORMAT formats[2] = { format, DXGI_FORMAT_R16G16_FLOAT };
		D3D12_RESOURCE_BARRIER b[2]{};
		for (UINT i = 0u; i < 2u; ++i)
		{
			const D3D12_TEXTURE_COPY_LOCATION to = Whole(all[i]), from = Place(up.Get(), UINT64{ i } * kH * pitch, formats[i], kW, kH, pitch);
			bench.list->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
			b[i] = xemfg_standalone::Transition(all[i], kTo, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
		}
		bench.list->ResourceBarrier(2, b);

		OptiUpscale u{};
		u.size = sizeof(u);
		u.commandList = bench.list.Get();
		u.color = { color.Get(), static_cast<uint32_t>(D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE), kW, kH };
		u.motion = { motion.Get(), static_cast<uint32_t>(D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE), kW, kH };
		u.depth = { depth.Get(), static_cast<uint32_t>(kRead), kW, kH };
		u.renderWidth = kW;
		u.renderHeight = kH;
		std::string why;
		if (!cleaner && !(cleaner = xemfg_standalone::MakeCleaner(bench.device.Get(), u, why)))
		{
			std::printf("%s\n", why.c_str());
			return {};
		}
		const auto now = cleaner->Before(u);
		found.pixels += now.pixels;
		found.vectors += now.vectors;
		replaced = u.color.resource != color.Get();
		const auto out = [&](const OptiFgTexture& t, UINT i) {
			auto* const r = static_cast<ID3D12Resource*>(t.resource);
			D3D12_RESOURCE_BARRIER c = xemfg_standalone::Transition(r, static_cast<D3D12_RESOURCE_STATES>(t.state), kFrom);
			bench.list->ResourceBarrier(1, &c);
			const D3D12_TEXTURE_COPY_LOCATION to = Place(back.Get(), UINT64{ i } * kH * pitch, formats[i], kW, kH, pitch), from = Whole(r);
			bench.list->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
			std::swap(c.Transition.StateBefore, c.Transition.StateAfter);
			bench.list->ResourceBarrier(1, &c);
		};
		out(u.color, 0u);
		out(u.motion, 1u);
		for (auto& t : b)
			std::swap(t.Transition.StateBefore, t.Transition.StateAfter);
		bench.list->ResourceBarrier(2, b);
		if (!bench.Run() || FAILED(back->Map(0, nullptr, reinterpret_cast<void**>(&bytes))))
			return {};
		Given made{ std::vector<BYTE>(given.color.size()), std::vector<BYTE>(given.motion.size()) };
		for (UINT y = 0u; y < kH; ++y)
		{
			std::memcpy(made.color.data() + size_t{ y } * kW * size, bytes + size_t{ y } * pitch, size_t{ kW } * size);
			std::memcpy(made.motion.data() + size_t{ y } * kW * 4u, bytes + size_t{ kH + y } * pitch, size_t{ kW } * 4u);
		}
		back->Unmap(0, nullptr);
		return made;
	}
	xemfg_standalone::SrCleaner::Found found;
	bool replaced = false; // the picture that the upscaler gets isn't the game's

private:
	Bench& bench;
	DXGI_FORMAT format;
	UINT size, pitch;
	ComPtr<ID3D12Resource> color, motion, depth, up, back;
	std::unique_ptr<xemfg_standalone::SrCleaner> cleaner;
};

// Every number that there is, but none that is none
inline Given Numbers(DXGI_FORMAT format, UINT bytes, uint32_t seed)
{
	std::mt19937 rng(seed);
	Given g{ std::vector<BYTE>(size_t{ kW } * kH * bytes), std::vector<BYTE>(size_t{ kW } * kH * 4u) };
	const auto half = [&] {
		uint16_t h = static_cast<uint16_t>(rng());
		return static_cast<uint16_t>((h & kInf) == kInf ? h & ~0x4000 : h);
	};
	for (size_t i = 0u; i < g.motion.size(); i += 2u)
	{
		const uint16_t h = half();
		std::memcpy(g.motion.data() + i, &h, 2u);
	}
	for (size_t i = 0u; i < g.color.size(); i += format == DXGI_FORMAT_R16G16B16A16_FLOAT ? 2u : 4u)
		if (format == DXGI_FORMAT_R16G16B16A16_FLOAT)
		{
			const uint16_t h = half();
			std::memcpy(g.color.data() + i, &h, 2u);
		}
		else
		{
			uint32_t v = static_cast<uint32_t>(rng());
			if (format == DXGI_FORMAT_R11G11B10_FLOAT)
				for (const uint32_t exponent : { 31u << 6u, 31u << 17u, 31u << 27u })
					v = (v & exponent) == exponent ? v & ~(exponent & (exponent << 4u)) : v;
			std::memcpy(g.color.data() + i, &v, 4u);
		}
	return g;
}

// Flat but for a slope and one spark, with every kind of broken number in it
inline void Holes(Bench& bench)
{
	Rig rig(bench, DXGI_FORMAT_R16G16B16A16_FLOAT, 8u);
	Given g{ std::vector<BYTE>(size_t{ kW } * kH * 8u), std::vector<BYTE>(size_t{ kW } * kH * 4u) };
	const auto at = [](std::vector<BYTE>& v, UINT channels, UINT x, UINT y) { return reinterpret_cast<uint16_t*>(v.data()) + (size_t{ y } * kW + x) * channels; };
	const auto level = [](UINT x) { return static_cast<uint16_t>(0x3800u + x); }; // 0.5, and a little more with every pixel
	for (UINT y = 0u; y < kH; ++y)
		for (UINT x = 0u; x < kW; ++x)
		{
			uint16_t* const c = at(g.color, 4u, x, y);
			c[0] = c[1] = c[2] = level(x);
			c[3] = 0x3C00;
			uint16_t* const m = at(g.motion, 2u, x, y);
			m[0] = level(y);
			m[1] = 0xB800; // -0.5
		}
	std::vector<std::array<UINT, 2>> holes{ { 20u, 20u }, { 0u, 0u }, { kW - 1u, kH - 1u }, { 60u, 30u }, { 90u, 50u } };
	for (UINT y = 0u; y < 5u; ++y)
		for (UINT x = 0u; x < 5u; ++x)
			holes.push_back({ 120u + x, 70u + y });
	const std::array<uint16_t, 4> kinds{ kNan, kInf, 0xFC00, 0xFE01 };
	for (size_t i = 0u; i < holes.size(); ++i)
	{
		uint16_t* const c = at(g.color, 4u, holes[i][0], holes[i][1]);
		c[i % 3u] = kinds[i % 4u]; // one channel is enough
		if (i % 2u)
			c[0] = c[1] = c[2] = kinds[i % 4u];
	}
	// A sun: finite and bright at its rim, infinite within. And a wide place of no numbers, on the slope
	const auto off = [](UINT x, UINT y, double cx, double cy) { return std::hypot(x - cx, y - cy); };
	const auto sun = [&](UINT x, UINT y) { return off(x, y, 168.0, 80.0) < 15.0; };
	const auto hot = [&](UINT x, UINT y) { return off(x, y, 168.0, 80.0) < 12.0; };
	const auto wide = [&](UINT x, UINT y) { return off(x, y, 45.0, 88.0) < 14.0; };
	size_t large = 0u;
	for (UINT y = 0u; y < kH; ++y)
		for (UINT x = 0u; x < kW; ++x)
			if (sun(x, y) || wide(x, y))
			{
				uint16_t* const c = at(g.color, 4u, x, y);
				c[0] = c[1] = c[2] = wide(x, y) ? kNan : hot(x, y) ? kInf : 0x7000;
				large += wide(x, y) || hot(x, y);
			}
	at(g.color, 4u, 91u, 50u)[0] = at(g.color, 4u, 91u, 50u)[1] = at(g.color, 4u, 91u, 50u)[2] = 0x7000; // a spark of 8192 beside one of them
	at(g.color, 4u, 150u, 20u)[3] = kNan;                                                               // only how opaque it is
	at(g.motion, 2u, 33u, 44u)[1] = kNan;
	at(g.motion, 2u, 34u, 44u)[0] = kInf;
	const Given made = rig.Run(g);
	if (made.color.empty())
	{
		Check("broken pixels: the pass runs", false);
		return;
	}
	int others = 0, wrong = 0, dark = 0;
	float worst = 0.0f;
	for (UINT y = 0u; y < kH; ++y)
		for (UINT x = 0u; x < kW; ++x)
		{
			const size_t i = size_t{ y } * kW + x;
			const bool hole = std::find(holes.begin(), holes.end(), std::array<UINT, 2>{ x, y }) != holes.end();
			const uint16_t* const c = reinterpret_cast<const uint16_t*>(made.color.data()) + i * 4u;
			if (hot(x, y))
				dark += !(Half(c[0]) >= 8192.0f && Half(c[2]) < 65504.0f);
			else if (wide(x, y))
				dark += !(std::fabs(Half(c[1]) - Half(level(x))) < 0.02f);
			else if (hole)
				for (int k = 0; k < 3; ++k)
				{
					const float off = std::fabs(Half(c[k]) - Half(level(x)));
					worst = (std::max)(worst, off);
					wrong += !(off < 0.003f) || c[3] != 0x3C00; // 4 pixels of the slope
				}
			else if (x == 150u && y == 20u)
				wrong += std::memcmp(c, g.color.data() + i * 8u, 6u) != 0 || c[3] != 0x3C00;
			else
				others += std::memcmp(c, g.color.data() + i * 8u, 8u) != 0;
			const uint16_t* const m = reinterpret_cast<const uint16_t*>(made.motion.data()) + i * 2u;
			if (y == 44u && (x == 33u || x == 34u))
				wrong += m[0] != 0u || m[1] != 0u;
			else
				others += std::memcmp(m, g.motion.data() + i * 4u, 4u) != 0;
		}
	char text[160];
	std::snprintf(text, sizeof(text), "%zu of them, %d wrong, %.4f off at the worst; %d other pixels changed", holes.size(), wrong, worst, others);
	Check("broken pixels get what is around them", wrong == 0 && others == 0, text);
	std::snprintf(text, sizeof(text), "%d of %zu pixels are wrong", dark, large);
	Check("a sun stays bright, and a wide place has no hole", dark == 0, text);
	for (int i = 1; i < 32 + 3; ++i)
		rig.Run(g);
	std::snprintf(text, sizeof(text), "%u pixels and %u vectors in 18 pictures", rig.found.pixels, rig.found.vectors);
	Check("and are counted", rig.found.pixels == 18u * (holes.size() + 1u + large) && rig.found.vectors == 18u * 2u, text);
}

// Bright, still, as games with HDR have it before the tone curve. Broken pixels in the first pictures, and what is left of them in the last one
inline std::vector<float> Ditto(Bench& bench, bool broken, bool clean)
{
	constexpr UINT w = 192u, h = 108u, ow = 384u, oh = 216u, pitch = w * 16u, out = ow * 16u;
	constexpr DXGI_FORMAT f = DXGI_FORMAT_R32G32B32A32_FLOAT;
	const auto color = bench.Make(D3D12_HEAP_TYPE_DEFAULT, w, h, f, D3D12_RESOURCE_FLAG_NONE, kTo), motion = bench.Make(D3D12_HEAP_TYPE_DEFAULT, w, h, DXGI_FORMAT_R16G16_FLOAT, D3D12_RESOURCE_FLAG_NONE, kRead),
		depth = bench.Make(D3D12_HEAP_TYPE_DEFAULT, w, h, DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_NONE, kRead),
		output = bench.Make(D3D12_HEAP_TYPE_DEFAULT, ow, oh, f, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, kWrite);
	const auto up = bench.Make(D3D12_HEAP_TYPE_UPLOAD, 0, 0, DXGI_FORMAT_UNKNOWN, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, UINT64{ pitch } * h);
	const auto back = bench.Make(D3D12_HEAP_TYPE_READBACK, 0, 0, DXGI_FORMAT_UNKNOWN, D3D12_RESOURCE_FLAG_NONE, kTo, UINT64{ out } * oh);
	xemfg_standalone::SrExtras extras;
	extras.clean = clean;
	xemfg_standalone::Upscaler upscaler;
	upscaler.Open(bench.device.Get(), L"", xemfg_standalone::Sr::Ditto, 0u, 0u, extras);
	std::vector<float> made;
	for (int n = 0; n < 6; ++n)
	{
		float* p = nullptr;
		if (!color || !motion || !depth || !output || !up || !back || FAILED(up->Map(0, nullptr, reinterpret_cast<void**>(&p))))
			return {};
		for (UINT y = 0u; y < h; ++y)
			for (UINT x = 0u; x < w; ++x, p += 4)
			{
				p[0] = p[1] = p[2] = 4.0f + 0.01f * static_cast<float>(x);
				p[3] = 1.0f;
				if (broken && n >= 3 && x % 48u == 20u && y % 36u == 20u)
					p[0] = p[1] = p[2] = n == 4 ? INFINITY : NAN;
			}
		up->Unmap(0, nullptr);
		const D3D12_TEXTURE_COPY_LOCATION to = Whole(color.Get()), from = Place(up.Get(), 0u, f, w, h, pitch);
		bench.list->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
		D3D12_RESOURCE_BARRIER b[2] = { xemfg_standalone::Transition(color.Get(), kTo, kRead), xemfg_standalone::Transition(output.Get(), kWrite, kFrom) };
		bench.list->ResourceBarrier(1, b);
		OptiUpscale u{};
		u.size = sizeof(u);
		u.flags = OptiUpscale_AutoExposure | OptiUpscale_Hdr | (n == 0 ? OptiUpscale_Reset : 0u);
		u.commandList = bench.list.Get();
		u.color = { color.Get(), static_cast<uint32_t>(kRead), w, h };
		u.depth = { depth.Get(), static_cast<uint32_t>(kRead), w, h };
		u.motion = { motion.Get(), static_cast<uint32_t>(kRead), w, h };
		u.output = { output.Get(), static_cast<uint32_t>(kWrite), ow, oh };
		u.renderWidth = w;
		u.renderHeight = h;
		u.motionScaleX = u.motionScaleY = u.preExposure = u.cameraVerticalFov = 1.0f;
		u.cameraNear = 0.1f;
		u.cameraFar = 1000.0f;
		u.frameTimeMs = 16.7f;
		OptiUpscaleInfo info{};
		info.size = sizeof(info);
		if (xemfg_standalone::Upscaler::Upscale(&upscaler, &u, &info) != OptiUpscaleResult_Evaluated)
		{
			std::printf("the upscaler says: %s\n", info.why);
			return {};
		}
		std::swap(b[0].Transition.StateBefore, b[0].Transition.StateAfter);
		bench.list->ResourceBarrier(2, b);
		if (n == 5)
		{
			const D3D12_TEXTURE_COPY_LOCATION there = Place(back.Get(), 0u, f, ow, oh, out), here = Whole(output.Get());
			bench.list->CopyTextureRegion(&there, 0, 0, 0, &here, nullptr);
		}
		std::swap(b[1].Transition.StateBefore, b[1].Transition.StateAfter);
		bench.list->ResourceBarrier(1, b + 1);
		if (!bench.Run())
			return {};
	}
	const float* p = nullptr;
	if (FAILED(back->Map(0, nullptr, reinterpret_cast<void**>(const_cast<float**>(&p)))))
		return {};
	for (size_t i = 0u; i < size_t{ ow } * oh; ++i)
		made.push_back(p[i * 4u + 1u]);
	back->Unmap(0, nullptr);
	return made;
}

inline void Run()
{
	Bench bench;
	if (!bench.Open())
	{
		Check("broken pixels: the bench opens", false);
		return;
	}
	for (const auto& [name, format, bytes] : { std::tuple{ "RGBA16F", DXGI_FORMAT_R16G16B16A16_FLOAT, 8u }, std::tuple{ "R11G11B10F", DXGI_FORMAT_R11G11B10_FLOAT, 4u } })
	{
		Rig rig(bench, format, bytes);
		const Given given = Numbers(format, bytes, 7u), made = rig.Run(given);
		size_t other = 0u;
		for (size_t i = 0u; i < made.color.size(); ++i)
			other += made.color[i] != given.color[i];
		for (size_t i = 0u; i < made.motion.size(); ++i)
			other += made.motion[i] != given.motion[i];
		Check((std::string("a picture without broken pixels stays the same byte for byte, ") + name).c_str(), !made.color.empty() && rig.replaced && other == 0u, std::to_string(other) + " bytes differ");
	}
	{
		Rig rig(bench, DXGI_FORMAT_R8G8B8A8_UNORM, 4u);
		const Given given = Numbers(DXGI_FORMAT_R8G8B8A8_UNORM, 4u, 8u), made = rig.Run(given);
		Check("a picture that can't have any isn't copied", !made.color.empty() && !rig.replaced && made.color == given.color && made.motion == given.motion);
	}
	Holes(bench);
	{
		const std::vector<float> right = Ditto(bench, false, true), left = Ditto(bench, true, true), as = Ditto(bench, true, false), plain = Ditto(bench, false, false);
		const auto off = [&](const std::vector<float>& v) {
			int n = 0;
			for (size_t i = 0u; i < v.size(); ++i)
				n += !(std::fabs(v[i] - right[i]) < 0.2f);
			return n;
		};
		const bool ran = !right.empty() && left.size() == right.size() && as.size() == right.size();
		Check("nothing is left of them behind an upscaler", ran && off(left) == 0, ran ? std::to_string(off(left)) + " pixels are off, without the pass " + std::to_string(off(as)) : "");
		Check("an upscaler makes the same with the pass where there are none", ran && plain == right);
	}
	upscale_checks::Messages(bench);
}
} // namespace clean_checks
