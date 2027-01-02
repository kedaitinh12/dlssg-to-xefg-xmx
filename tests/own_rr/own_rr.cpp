// SPDX-License-Identifier: GPL-3.0-or-later
//
// The mod's own ray reconstruction (src/rr/KpuFilter.h), alone.
//
//   own_rr.exe                 how long it takes on this computer's graphics card, for the usual output sizes. Writes own_rr_speed.txt, too
//   own_rr.exe -size 1920 1080 for this one
//   own_rr.exe -warp -check f weights.vkoidnw
//                              whether it gives what tests/own_rr/reference.py wrote to f: the network's features, all of them the same, and the pictures of a
//                              short sequence, from the filter's own inputs and from what a game has. And whether a filter that made room for larger
//                              pictures on the way gives what one gives that had it from the start
//   own_rr.exe -play f weights.vkoidnw out.bin [-against other.bin [-atmost 0.01]]
//                              what it makes of a game's frames, which the mod recorded and tools/ReadRecording.py export wrote to f. out.bin: the width, the
//                              height and the count of the pictures, then three floats for each pixel. -against: how far they are from those of another version
//
// How long it takes doesn't depend on the weights, so those of the first two are made up. The shaders are beside it, in own_rr.
#include "../../src/rr/KpuFilter.h"
#include "../../src/rr/RrMath.h"

#include <dxgi1_6.h>
#include <d3d12sdklayers.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>
#include <random>
#include <string>
#include <vector>
#pragma comment(lib, "d3d12.lib")
#pragma comment(lib, "dxgi.lib")

using Microsoft::WRL::ComPtr;

namespace
{
FILE* gReport = nullptr;

void Say(const char* format, ...)
{
	va_list a;
	va_start(a, format);
	std::vprintf(format, a);
	va_end(a);
	std::fflush(stdout);
	if (!gReport)
		return;
	va_start(a, format);
	std::vfprintf(gReport, format, a);
	va_end(a);
	std::fflush(gReport);
}

void Check(HRESULT hr, const char* what)
{
	if (SUCCEEDED(hr))
		return;
	Say("%s failed: 0x%08lx\n", what, static_cast<unsigned long>(hr));
	std::exit(2);
}

kpu::Weights MadeUp()
{
	kpu::Weights w;
	std::mt19937 any(1);
	for (uint32_t i = 0; i < kpu::kConvs; ++i)
	{
		const kpu::Conv& c = kpu::kConv3x3[i];
		w.places[2 * i] = static_cast<uint32_t>(w.data.size());
		const size_t bytes = static_cast<size_t>(c.outputs) * c.inputs * c.taps;
		for (size_t j = 0; j < bytes; ++j)
			w.data.push_back(static_cast<uint8_t>(any() >> 24));
		w.places[2 * i + 1] = static_cast<uint32_t>(w.data.size());
		for (uint32_t j = 0; j < c.outputs / 32 * 96; ++j)
		{
			const float v = j / 32 % 3 == 0 ? 1e-4f : j / 32 % 3 == 1 ? 40.0f : 0.0f; // the scale, what is added, and the sums' start
			const auto* p = reinterpret_cast<const uint8_t*>(&v);
			w.data.insert(w.data.end(), p, p + 4);
		}
	}
	std::fill(std::begin(w.residuals), std::end(w.residuals), 0.5f);
	w.embed.assign(28 * 64 + 64 * 32 + 64 + 32, 0.01f);
	w.accumulate = 0.9f;
	w.threshold = 0.1f;
	return w;
}

struct Device
{
	ComPtr<ID3D12Device> device;
	ComPtr<ID3D12CommandQueue> queue;
	ComPtr<ID3D12CommandAllocator> allocator;
	ComPtr<ID3D12GraphicsCommandList> list;
	ComPtr<ID3D12Fence> fence;
	HANDLE event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
	uint64_t value = 0;

	ComPtr<ID3D12Resource> Buffer(uint64_t bytes, D3D12_HEAP_TYPE heap, D3D12_RESOURCE_STATES state)
	{
		D3D12_HEAP_PROPERTIES h{ heap };
		D3D12_RESOURCE_DESC d{ D3D12_RESOURCE_DIMENSION_BUFFER, 0, bytes, 1, 1, 1, DXGI_FORMAT_UNKNOWN, { 1, 0 }, D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
			heap == D3D12_HEAP_TYPE_DEFAULT ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE };
		ComPtr<ID3D12Resource> r;
		Check(device->CreateCommittedResource(&h, D3D12_HEAP_FLAG_NONE, &d, state, nullptr, IID_PPV_ARGS(&r)), "CreateCommittedResource");
		return r;
	}

	void Open()
	{
		Check(allocator->Reset(), "Reset");
		Check(list->Reset(allocator.Get(), nullptr), "Reset");
	}

	void Run()
	{
		Check(list->Close(), "Close");
		ID3D12CommandList* lists[]{ list.Get() };
		queue->ExecuteCommandLists(1, lists);
		Check(queue->Signal(fence.Get(), ++value), "Signal");
		Check(fence->SetEventOnCompletion(value, event), "SetEventOnCompletion");
		WaitForSingleObject(event, INFINITE);
		Check(device->GetDeviceRemovedReason(), "The device");
	}
};

// The network with what it needs to run by itself
struct Net
{
	Device& d;
	const kpu::Weights& w;
	const kpu::Network n;
	ComPtr<ID3D12Resource> weights, scratch;

	Net(Device& device, const kpu::Weights& of, uint32_t width, uint32_t height) : d(device), w(of), n(of, width, height)
	{
		weights = d.Buffer(w.data.size(), D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
		scratch = d.Buffer(n.Memory(), D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
		Put(weights.Get(), 0, w.data.data(), w.data.size());
	}

	void Put(ID3D12Resource* to, uint64_t at, const void* data, uint64_t bytes)
	{
		const auto upload = d.Buffer(bytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
		void* mapped = nullptr;
		const D3D12_RANGE none{};
		Check(upload->Map(0, &none, &mapped), "Map");
		std::memcpy(mapped, data, bytes);
		d.Open();
		d.list->CopyBufferRegion(to, at, upload.Get(), 0, bytes);
		d.Run();
	}

	// [4][height][width][32] codes, which the shaders keep ^ 0x80. What is around them isn't written here: the network has to do that itself
	void Embed(const uint8_t* codes)
	{
		const kpu::Network::Tensor& t = n.tensors[n.embed];
		std::vector<uint8_t> all(t.bytes, 0x33);
		for (uint32_t b = 0; b < t.blocks; ++b)
			for (uint32_t y = 0; y < t.height; ++y)
				for (uint32_t x = 0; x < t.width * 32; ++x)
					all[((static_cast<size_t>(b) * (t.height + 2) + y + 1) * (t.width + 2) + 1) * 32 + x] = *codes++ ^ 0x80;
		Put(scratch.Get(), t.at, all.data(), all.size());
	}
};

void Record(Device& d, const kpu::Pipelines& pipelines, uint32_t waves, const Net& n, ID3D12QueryHeap* times, uint32_t stamp = 0)
{
	if (!times)
		return n.n.Record(d.list.Get(), pipelines, waves, n.scratch.Get(), n.weights.Get());
	d.list->EndQuery(times, D3D12_QUERY_TYPE_TIMESTAMP, stamp++);
	n.n.Record(d.list.Get(), pipelines, waves, n.scratch.Get(), n.weights.Get(), [&] { d.list->EndQuery(times, D3D12_QUERY_TYPE_TIMESTAMP, stamp++); });
}

struct Speed { double total = 0.0; std::vector<double> passes; };

double Middle(std::vector<double>& v)
{
	std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
	return v[v.size() / 2];
}

// The times of a network by a set of pipelines. A graphics card that waits between short lists doesn't raise its clocks, so there are as many
// networks in a list as take a tenth of a second, and none is counted in the first second
struct Meter
{
	Device& d;
	const kpu::Pipelines& pipelines;
	const uint32_t waves;
	const Net& n;
	uint32_t stamps, chain = 1;
	double toMs = 0.0;
	ComPtr<ID3D12QueryHeap> times;
	ComPtr<ID3D12Resource> back;
	std::vector<std::vector<double>> all;
	static constexpr uint32_t kMostInList = 16;

	Meter(Device& device, const kpu::Pipelines& with, uint32_t kind, const Net& network)
		: d(device), pipelines(with), waves(kind), n(network), stamps(static_cast<uint32_t>(network.n.steps.size()) + 1), all(stamps)
	{
		const D3D12_QUERY_HEAP_DESC desc{ D3D12_QUERY_HEAP_TYPE_TIMESTAMP, stamps * kMostInList };
		Check(d.device->CreateQueryHeap(&desc, IID_PPV_ARGS(&times)), "CreateQueryHeap");
		back = d.Buffer(stamps * kMostInList * 8ull, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
		uint64_t frequency = 1;
		Check(d.queue->GetTimestampFrequency(&frequency), "GetTimestampFrequency");
		toMs = 1e3 / static_cast<double>(frequency);
		List(false);
	}

	double List(bool counts)
	{
		d.Open();
		for (uint32_t i = 0; i < chain; ++i)
			Record(d, pipelines, waves, n, times.Get(), i * stamps);
		d.list->ResolveQueryData(times.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, stamps * chain, back.Get(), 0);
		d.Run();
		const uint64_t* t = nullptr;
		Check(back->Map(0, nullptr, reinterpret_cast<void**>(const_cast<uint64_t**>(&t))), "Map");
		const auto ms = [&](uint32_t from, uint32_t to) { return static_cast<double>(t[to] - t[from]) * toMs; };
		const double whole = ms(0, stamps * chain - 1);
		for (uint32_t i = 0; counts && i < chain; ++i)
		{
			for (uint32_t p = 0; p + 1 < stamps; ++p)
				all[p].push_back(ms(i * stamps + p, i * stamps + p + 1));
			all.back().push_back(ms(i * stamps, i * stamps + stamps - 1));
		}
		chain = std::clamp(static_cast<uint32_t>(100.0 / std::max(whole / chain, 0.1)), 1u, kMostInList);
		back->Unmap(0, nullptr);
		return whole;
	}

	void Measure(uint32_t runs, double warm)
	{
		for (double spent = 0.0; spent < warm;)
			spent += std::max(List(false), 0.1);
		for (uint32_t i = 0; i < runs; i += chain)
			List(true);
	}

	Speed Result()
	{
		Speed s;
		for (auto& v : all)
			s.passes.push_back(Middle(v));
		s.total = s.passes.back();
		s.passes.pop_back();
		return s;
	}
};

// ---- Against the reference ------------------------------------------------------------------------------------------------------------------

struct Numbers
{
	std::ifstream in;
	explicit Numbers(const char* path) : in(path, std::ios::binary) {}
	template <class T>
	std::vector<T> Read(size_t count)
	{
		std::vector<T> v(count);
		in.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(count * sizeof(T)));
		if (!in)
		{
			Say("a file is cut off, or isn't there\n");
			std::exit(2);
		}
		return v;
	}
};
struct Wanted : Numbers
{
	uint32_t head[9]{};
	explicit Wanted(const char* path) : Numbers(path)
	{
		in.read(reinterpret_cast<char*>(head), sizeof(head));
		if (!in || head[0] != 0x3252524Bu)
		{
			Say("%s isn't what reference.py writes\n", path);
			std::exit(2);
		}
	}
};

int CheckFeatures(Device& d, const kpu::Pipelines& pipelines, const kpu::Weights& w, Wanted& wanted)
{
	Net n(d, w, wanted.head[1], wanted.head[2]);
	const auto embed = wanted.Read<uint8_t>(size_t{ wanted.head[1] } * wanted.head[2] * 128);
	std::vector<uint8_t> features[5];
	for (uint32_t level = 0; level < 5; ++level)
		features[level] = wanted.Read<uint8_t>(n.n.tensors[n.n.features[level]].bytes);
	int failed = 0;
	for (uint32_t waves = 0; waves < kpu::kWaves; ++waves)
	{
		if (!(pipelines.ready >> waves & 1u))
		{
			Say("%s: skipped, the device has none\n", kpu::WavesName(waves));
			continue;
		}
		n.Embed(embed.data());
		d.Open();
		Record(d, pipelines, waves, n, nullptr);
		d.Run();
		for (uint32_t level = 0; level < 5; ++level)
		{
			const kpu::Network::Tensor& t = n.n.tensors[n.n.features[level]];
			const auto back = d.Buffer(t.bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
			d.Open();
			d.list->CopyBufferRegion(back.Get(), 0, n.scratch.Get(), t.at, t.bytes);
			d.Run();
			const uint8_t* got = nullptr;
			Check(back->Map(0, nullptr, reinterpret_cast<void**>(const_cast<uint8_t**>(&got))), "Map");
			size_t off = 0, first = 0;
			for (size_t i = 0; i < t.bytes; ++i)
				if (got[i] != features[level][i] && !off++)
					first = i;
			Say("%s, level %u: %zu of %llu features differ%s\n", kpu::WavesName(waves), level, off, static_cast<unsigned long long>(t.bytes),
				off ? (", the first one at " + std::to_string(first)).c_str() : "");
			failed += off != 0;
		}
	}
	return failed;
}

struct Picture
{
	ComPtr<ID3D12Resource> texture;
	uint32_t width = 0, height = 0, bytes = 0; // of a pixel
	D3D12_PLACED_SUBRESOURCE_FOOTPRINT foot{};
	uint64_t whole = 0;
};
Picture Make(Device& d, uint32_t width, uint32_t height, DXGI_FORMAT format, uint32_t bytes, D3D12_RESOURCE_STATES state)
{
	Picture p{ nullptr, width, height, bytes };
	const D3D12_HEAP_PROPERTIES h{ D3D12_HEAP_TYPE_DEFAULT };
	D3D12_RESOURCE_DESC t{ D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, width, height, 1, 1, format, { 1, 0 }, D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS };
	Check(d.device->CreateCommittedResource(&h, D3D12_HEAP_FLAG_NONE, &t, state, nullptr, IID_PPV_ARGS(&p.texture)), "CreateCommittedResource");
	d.device->GetCopyableFootprints(&t, 0, 1, 0, &p.foot, nullptr, nullptr, &p.whole);
	return p;
}
// The data goes from corner x, y on, and something else is around it
Picture Upload(Device& d, uint32_t width, uint32_t height, uint32_t channels, const std::vector<float>& data, uint32_t x = 0, uint32_t y = 0)
{
	const uint32_t bytes = channels * 4;
	Picture p = Make(d, width + 2 * x, height + 2 * y, channels == 1 ? DXGI_FORMAT_R32_FLOAT : channels == 2 ? DXGI_FORMAT_R32G32_FLOAT : DXGI_FORMAT_R32G32B32A32_FLOAT, bytes, D3D12_RESOURCE_STATE_COPY_DEST);
	const auto upload = d.Buffer(p.whole, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
	uint8_t* to = nullptr;
	const D3D12_RANGE none{};
	Check(upload->Map(0, &none, reinterpret_cast<void**>(&to)), "Map");
	std::fill(reinterpret_cast<float*>(to), reinterpret_cast<float*>(to + p.whole), 77.0f);
	for (uint32_t row = 0; row < height; ++row)
		std::memcpy(to + (y + row) * p.foot.Footprint.RowPitch + size_t{ x } * bytes, &data[size_t{ row } * width * channels], size_t{ width } * bytes);
	d.Open();
	D3D12_TEXTURE_COPY_LOCATION a{ p.texture.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX }, b{ upload.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT };
	b.PlacedFootprint = p.foot;
	d.list->CopyTextureRegion(&a, 0, 0, 0, &b, nullptr);
	D3D12_RESOURCE_BARRIER r{};
	r.Transition = { p.texture.Get(), 0, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE };
	d.list->ResourceBarrier(1, &r);
	d.Run();
	return p;
}
float Real(uint16_t h)
{
	const int e = h >> 10 & 31, m = h & 1023;
	const float v = e == 31 ? m ? std::nanf("") : HUGE_VALF : e ? std::ldexp(static_cast<float>(1024 + m), e - 25) : std::ldexp(static_cast<float>(m), -24);
	return h & 0x8000 ? -v : v;
}
// A number that a half holds exactly
uint16_t Half(float v)
{
	uint32_t u = 0;
	std::memcpy(&u, &v, 4);
	const uint32_t sign = u >> 16 & 0x8000u;
	v = std::abs(v);
	return static_cast<uint16_t>(sign | (v < 6.103515625e-05f ? static_cast<uint32_t>(v * 16777216.0f) : ((u & 0x7FFFFFFFu) >> 13) - (112u << 10)));
}
// Four halves for each pixel, into a texture that can be read by a shader
void Put(Device& d, const Picture& p, const std::vector<float>& data)
{
	const auto upload = d.Buffer(p.whole, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
	uint8_t* to = nullptr;
	const D3D12_RANGE none{};
	Check(upload->Map(0, &none, reinterpret_cast<void**>(&to)), "Map");
	for (uint32_t y = 0; y < p.height; ++y)
		for (uint32_t x = 0; x < p.width * 4; ++x)
			reinterpret_cast<uint16_t*>(to + size_t{ y } * p.foot.Footprint.RowPitch)[x] = Half(data[size_t{ y } * p.width * 4 + x]);
	d.Open();
	D3D12_RESOURCE_BARRIER r{};
	r.Transition = { p.texture.Get(), 0, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST };
	d.list->ResourceBarrier(1, &r);
	D3D12_TEXTURE_COPY_LOCATION a{ p.texture.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX }, b{ upload.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT };
	b.PlacedFootprint = p.foot;
	d.list->CopyTextureRegion(&a, 0, 0, 0, &b, nullptr);
	std::swap(r.Transition.StateBefore, r.Transition.StateAfter);
	d.list->ResourceBarrier(1, &r);
	d.Run();
}
// Of floats, or of four halves for each pixel
std::vector<float> Download(Device& d, const Picture& p, D3D12_RESOURCE_STATES state = D3D12_RESOURCE_STATE_UNORDERED_ACCESS)
{
	const auto back = d.Buffer(p.whole, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
	d.Open();
	D3D12_RESOURCE_BARRIER r{};
	r.Transition = { p.texture.Get(), 0, state, D3D12_RESOURCE_STATE_COPY_SOURCE };
	d.list->ResourceBarrier(1, &r);
	D3D12_TEXTURE_COPY_LOCATION a{ back.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT }, b{ p.texture.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX };
	a.PlacedFootprint = p.foot;
	d.list->CopyTextureRegion(&a, 0, 0, 0, &b, nullptr);
	std::swap(r.Transition.StateBefore, r.Transition.StateAfter);
	d.list->ResourceBarrier(1, &r);
	d.Run();
	const uint8_t* from = nullptr;
	Check(back->Map(0, nullptr, reinterpret_cast<void**>(const_cast<uint8_t**>(&from))), "Map");
	if (p.bytes == 8)
	{
		std::vector<float> v;
		for (uint32_t row = 0; row < p.height; ++row)
			for (uint32_t x = 0; x < p.width * 4; ++x)
				v.push_back(Real(reinterpret_cast<const uint16_t*>(from + size_t{ row } * p.foot.Footprint.RowPitch)[x]));
		return v;
	}
	std::vector<float> v(size_t{ p.width } * p.height * p.bytes / 4);
	for (uint32_t row = 0; row < p.height; ++row)
		std::memcpy(&v[size_t{ row } * p.width * p.bytes / 4], from + row * p.foot.Footprint.RowPitch, size_t{ p.width } * p.bytes);
	return v;
}
// n numbers of each pixel, and more of them behind
std::vector<float> Wide(const std::vector<float>& v, uint32_t from, uint32_t to, const std::vector<float>* fourth = nullptr)
{
	std::vector<float> out(v.size() / from * to, 1.0f);
	for (size_t i = 0; i < v.size() / from; ++i)
	{
		for (uint32_t c = 0; c < (std::min)(from, to); ++c)
			out[i * to + c] = v[i * from + c];
		if (fourth)
			out[i * to + 3] = (*fourth)[i];
	}
	return out;
}

using Matrix = std::array<float, 16>; // v' = v * M
Matrix operator*(const Matrix& a, const Matrix& b)
{
	Matrix m{};
	for (int r = 0; r < 4; ++r)
		for (int c = 0; c < 4; ++c)
			for (int k = 0; k < 4; ++k)
				m[r * 4 + c] += a[r * 4 + k] * b[k * 4 + c];
	return m;
}
// Of one that only turns and moves
Matrix Back(const Matrix& m)
{
	Matrix b{};
	for (int r = 0; r < 3; ++r)
		for (int c = 0; c < 3; ++c)
		{
			b[r * 4 + c] = m[c * 4 + r];
			b[12 + r] -= m[12 + c] * m[r * 4 + c];
		}
	b[15] = 1.0f;
	return b;
}

} // namespace

// What is between the filter's steps. Its textures are at rest between two pictures: they can be read by a shader
namespace kpu
{
struct Inside
{
	static Picture Of(Filter& f, Filter::Texture t)
	{
		Picture p;
		p.texture = f.texture[t];
		const D3D12_RESOURCE_DESC d = p.texture->GetDesc();
		p.width = static_cast<uint32_t>(d.Width);
		p.height = d.Height;
		p.bytes = d.Format == DXGI_FORMAT_R32_FLOAT ? 4 : 8;
		f.device->GetCopyableFootprints(&d, 0, 1, 0, &p.foot, nullptr, nullptr, &p.whole);
		return p;
	}
	static Picture Exposure(Filter& f) { return Of(f, Filter::Exposure); }
	static Picture Guide(Filter& f) { return Of(f, Filter::Guide); }
	static Picture Warped(Filter& f) { return Of(f, Filter::Warped); }
	static Picture WarpedHidden(Filter& f) { return Of(f, Filter::WarpedHidden); }
	static Picture History(Filter& f) { return Of(f, Filter::History); }
	static Picture Hidden(Filter& f) { return Of(f, Filter::Hidden); }
};
} // namespace kpu

namespace
{
// The most that n of a texture's numbers are off, as shares of what they should be and of `beside` more
double Off(const std::vector<float>& is, uint32_t wide, uint32_t channels, const std::vector<float>& want, uint32_t width, uint32_t height, uint32_t n, double beside)
{
	double most = 0.0;
	for (uint32_t y = 0; y < height; ++y)
		for (uint32_t x = 0; x < width; ++x)
			for (uint32_t c = 0; c < n; ++c)
			{
				const double a = is[(size_t{ y } * wide + x) * channels + c], b = want[(size_t{ y } * width + x) * n + c], off = std::abs(a - b) / (std::abs(b) + beside);
				most = std::max(most, std::isfinite(off) ? off : 1e9);
			}
	return most;
}

// The pictures of the sequence, in one of two ways: from the filter's own inputs, and from what a game has
int CheckSequence(Device& d, const kpu::Pipelines& pipelines, const kpu::Weights& w, Wanted& wanted)
{
	const uint32_t inW = wanted.head[3], inH = wanted.head[4], outW = wanted.head[5], outH = wanted.head[6], frames = wanted.head[7];
	const size_t in = size_t{ inW } * inH, out = size_t{ outW } * outH;
	constexpr float kExposure = 2.5f;
	int failed = 0;
	std::string why;
	kpu::Filter filters[2];
	for (auto& f : filters) // the second one could draw more than it does
		if (!f.Make(d.device.Get(), w, inW + (&f == filters ? 0 : 24), inH + (&f == filters ? 0 : 10), outW, outH, why))
		{
			Say("the filter can't be made: %s\n", why.c_str());
			return 1;
		}
	Matrix viewBefore{};
	float jitterBefore[2]{};
	for (uint32_t i = 0; i < frames; ++i)
	{
		const auto jitter = wanted.Read<float>(2);
		Matrix view, clip;
		const auto matrices = wanted.Read<float>(32);
		std::copy_n(matrices.begin(), 16, view.begin());
		std::copy_n(matrices.begin() + 16, 16, clip.begin());
		const auto color = wanted.Read<float>(in * 3), diffuse = wanted.Read<float>(in * 3), specular = wanted.Read<float>(in * 3), normal = wanted.Read<float>(in * 3), roughness = wanted.Read<float>(in),
				   depth = wanted.Read<float>(in), motion = wanted.Read<float>(in * 3), want = wanted.Read<float>(out * 3), clean = wanted.Read<float>(out * 3);
		const auto history = wanted.Read<float>(out * 3), hidden = wanted.Read<float>(out * 4), exposure = wanted.Read<float>(1), guide = wanted.Read<float>(in * 4), warped = wanted.Read<float>(out * 3),
				   warpedHidden = wanted.Read<float>(out * 4), hiddenAfter = wanted.Read<float>(out * 4);
		for (uint32_t way = 0; way < 2; ++way)
		{
			kpu::Filter& filter = filters[way];
			const uint32_t corner = way ? 6u : 0u;
			const Picture result = Make(d, outW + 2 * corner, outH + 2 * corner, DXGI_FORMAT_R32G32B32A32_FLOAT, 16, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
			kpu::Filter::Frame f;
			f.width = inW;
			f.height = inH;
			f.jitter[0] = jitter[0];
			f.jitter[1] = jitter[1];
			f.reset = i == 0;
			f.out = { result.texture.Get(), DXGI_FORMAT_R32G32B32A32_FLOAT, corner, corner };
			f.waves = static_cast<int>(i % kpu::kWaves);
			std::vector<Picture> all;
			kpu::Filter::Taken taken;
			kpu::Filter::Game g;
			const auto part = [&](kpu::Filter::Part& to, uint32_t channels, const std::vector<float>& data) {
				const uint32_t x = static_cast<uint32_t>(all.size()) * 3 + 2, y = 11 - static_cast<uint32_t>(all.size());
				all.push_back(Upload(d, inW, inH, channels, data, x, y));
				to = { all.back().texture.Get(), all.back().texture->GetDesc().Format, x, y };
			};
			const auto own = [&](ID3D12Resource*& to, uint32_t channels, const std::vector<float>& data) {
				all.push_back(Upload(d, inW, inH, channels, data));
				to = all.back().texture.Get();
			};
			if (way == 0)
			{
				own(taken.color, 4, Wide(color, 3, 4, &roughness)); // the fourth of the picture is to stay as it is
				own(taken.diffuse, 4, Wide(diffuse, 3, 4));
				own(taken.specular, 4, Wide(specular, 3, 4));
				own(taken.normal, 4, Wide(normal, 3, 4, &roughness));
				own(taken.depth, 1, depth);
				own(taken.motion, 4, Wide(motion, 3, 4));
				f.taken = &taken;
				if (i) // the picture before is the reference's
				{
					Put(d, kpu::Inside::History(filter), Wide(history, 3, 4));
					Put(d, kpu::Inside::Hidden(filter), hidden);
				}
			}
			else
			{
				// A picture that is multiplied by an exposure, 1 / distance as depth, vectors that are shares of the picture and have the jitter in them, normals
				// from 0 to 1 that aren't of length 1, and matrices
				std::vector<float> lit = Wide(color, 3, 4, &roughness), hardware(in), shares(in * 2), facing = Wide(normal, 3, 4, &roughness);
				for (size_t p = 0; p < in; ++p)
				{
					for (int c = 0; c < 3; ++c)
					{
						lit[p * 4 + c] *= kExposure;
						facing[p * 4 + c] = facing[p * 4 + c] * 0.4f + 0.5f;
					}
					hardware[p] = std::isfinite(depth[p]) ? clip[14] / depth[p] : 0.0f;
					for (int c = 0; c < 2; ++c)
						shares[p * 2 + c] = (motion[p * 3 + c] - (i ? jitter[c] - jitterBefore[c] : 0.0f)) / static_cast<float>(c ? inH : inW);
				}
				lit[(size_t{ inW } * 9 + 9) * 4 + 1] = std::nanf(""); // one that would spread. Where it is, and near to it, isn't compared
				part(g.color, 4, lit);
				part(g.depth, 1, hardware);
				part(g.motion, 2, shares);
				part(g.normals, 4, facing);
				part(g.diffuse, 4, Wide(diffuse, 3, 4));
				part(g.specular, 4, Wide(specular, 3, 4));
				g.width = g.motionWidth = inW;
				g.height = g.motionHeight = inH;
				g.motionScale[0] = static_cast<float>(inW);
				g.motionScale[1] = static_cast<float>(inH);
				for (int c = 0; c < 2; ++c)
					g.motionOffset[c] = i ? jitter[c] - jitterBefore[c] : 0.0f;
				g.exposure = f.scale = kExposure;
				g.roughnessInNormals = g.normalsUnorm = g.camera = true;
				// The usual matrix without a far plane, turned round by hand
				g.clipToView[0] = 1.0f / clip[0];
				g.clipToView[5] = 1.0f / clip[5];
				g.clipToView[11] = 1.0f / clip[14];
				g.clipToView[14] = 1.0f;
				const Matrix to = Back(view) * (i ? viewBefore : view);
				for (int c = 0; c < 4; ++c)
					g.previousDepth[c] = to[c * 4 + 2];
			}
			d.Open();
			if (way)
				filter.Take(d.list.Get(), pipelines, g);
			filter.Run(d.list.Get(), pipelines, f);
			d.Run();
			const std::vector<float> got = Download(d, result);
			double sum = 0.0, most = 0.0, from = 0.0, theirs = 0.0;
			size_t counted = 0, alpha = 0, outside = 0;
			std::vector<double> offs;
			for (uint32_t y = 0; y < outH + 2 * corner; ++y)
				for (uint32_t x = 0; x < outW + 2 * corner; ++x)
				{
					const float* is = &got[(size_t{ y } * (outW + 2 * corner) + x) * 4];
					if (x < corner || y < corner || x >= outW + corner || y >= outH + corner)
					{
						outside += is[0] != 0.0f || is[3] != 0.0f;
						continue;
					}
					const uint32_t px = x - corner, py = y - corner;
					if (way && px < 40 && py < 40)
						continue;
					const size_t at = size_t{ py } * outW + px;
					for (int c = 0; c < 3; ++c)
					{
						const double v = is[c] / f.scale, off = std::abs(v - want[at * 3 + c]) / (want[at * 3 + c] + 0.05);
						offs.push_back(std::isfinite(off) ? off : 1e9);
						most = std::max(most, offs.back());
						sum += off * off;
						const double ours = std::min(v, 4.0) - std::min(clean[at * 3 + c], 4.0f), reference = std::min(want[at * 3 + c], 4.0f) - std::min(clean[at * 3 + c], 4.0f);
						from += ours * ours;
						theirs += reference * reference;
						++counted;
					}
					const uint32_t qx = std::min(static_cast<uint32_t>((px + 0.5f) * inW / outW), inW - 1), qy = std::min(static_cast<uint32_t>((py + 0.5f) * inH / outH), inH - 1);
					alpha += std::abs(is[3] - roughness[size_t{ qy } * inW + qx]) > 1e-3f;
				}
			std::nth_element(offs.begin(), offs.begin() + offs.size() * 99 / 100, offs.end());
			const double rms = std::sqrt(sum / static_cast<double>(counted)), of99 = offs[offs.size() * 99 / 100];
			from = std::sqrt(from / static_cast<double>(counted));
			theirs = std::sqrt(theirs / static_cast<double>(counted));
			// The reference rounds some of the same sums in 64 bits, so that a code now and then is another one by 1. In a network of whole numbers that goes on
			// to others: 0.002 % of the inputs' codes are enough for 0.0035 (0.013 for 99 %) in the reference itself
			const bool good = rms < (way ? 0.01 : 0.005) && of99 < (way ? 0.035 : 0.018) && std::abs(from - theirs) < 0.002 && !alpha && !outside;
			failed += !good;
			Say("%s, picture %u: off by %.5f, 99%% by at most %.5f, one by %.4f; %.4f from the clean one, the reference %.4f; %zu of the fourth numbers wrong, %zu written outside  %s\n",
				way ? "as a game has it" : "its own inputs", i, rms, of99, most, from, theirs, alpha, outside, good ? "passed" : "FAILED");
			if (way)
				continue;
			const auto look = [&](const Picture& p) { return Download(d, p, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE); };
			const double exposed = Off(look(kpu::Inside::Exposure(filter)), 1, 1, exposure, 1, 1, 1, 0.0), guided = Off(look(kpu::Inside::Guide(filter)), inW, 4, guide, inW, inH, 4, 0.1),
						 before = Off(look(kpu::Inside::Warped(filter)), outW, 4, warped, outW, outH, 3, 0.05), memory = Off(look(kpu::Inside::WarpedHidden(filter)), outW, 4, warpedHidden, outW, outH, 4, 0.05);
			const std::vector<float> kept = look(kpu::Inside::Hidden(filter));
			double keeps = 0.0;
			for (size_t p = 0; p < kept.size(); ++p)
				keeps += (kept[p] - hiddenAfter[p]) * (kept[p] - hiddenAfter[p]);
			keeps = std::sqrt(keeps / static_cast<double>(kept.size()));
			const bool same = exposed < 1e-5 && guided < 0.003 && before < 0.003 && memory < 0.003 && keeps < 0.02;
			failed += !same;
			Say("  the exposure is off by %.6f, motion, slope and what is new by %.5f, the picture before by %.5f, the network's memory by %.5f, after it by %.5f  %s\n", exposed, guided, before, memory, keeps,
				same ? "passed" : "FAILED");
		}
		viewBefore = view;
		jitterBefore[0] = jitter[0];
		jitterBefore[1] = jitter[1];
	}

	// Another size from one picture to the next, a new start, and the picture before the kernels are there: only that nothing is broken
	{
		const uint32_t less[2] = { inW * 3 / 4, inH * 3 / 4 };
		const Picture result = Make(d, outW, outH, DXGI_FORMAT_R32G32B32A32_FLOAT, 16, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
		std::vector<float> flat(size_t{ less[0] } * less[1] * 4, 0.5f), distant(size_t{ less[0] } * less[1], 3.0f), still(flat.size(), 0.0f);
		const Picture c = Upload(d, less[0], less[1], 4, flat), z = Upload(d, less[0], less[1], 1, distant), m = Upload(d, less[0], less[1], 4, still);
		const kpu::Filter::Taken t{ c.texture.Get(), c.texture.Get(), c.texture.Get(), c.texture.Get(), z.texture.Get(), m.texture.Get() };
		for (uint32_t i = 0; i < 4; ++i)
		{
			kpu::Filter::Frame f;
			f.width = less[0];
			f.height = less[1];
			f.reset = i == 2;
			f.out = { result.texture.Get(), DXGI_FORMAT_R32G32B32A32_FLOAT };
			f.taken = &t;
			d.Open();
			if (i == 3)
				filters[0].Plain(d.list.Get(), pipelines, f);
			else
				filters[0].Run(d.list.Get(), pipelines, f);
			d.Run();
			const auto got = Download(d, result);
			double off = 0.0;
			for (size_t p = 0; p < got.size(); ++p)
				if (p % 4 != 3)
					off = std::max(off, std::isfinite(got[p]) ? std::abs(got[p] - 0.5) : 1e9);
			const bool good = off < (i < 2 ? 100.0 : 0.001); // from the start, and without the network, one light stays as it is
			failed += !good;
			Say("%s: off by at most %.4f  %s\n", i == 0 ? "in another size" : i == 1 ? "and once more" : i == 2 ? "from the start" : "without the network", off, good ? "passed" : "FAILED");
		}
	}
	return failed;
}

// A game that draws larger pictures than it said, and smaller ones again: the filter that made room for them on the way gives to the bit what one gives that
// had it from the start, with what both know of the pictures before. One that forgets them where the first grows shows that this is seen here
int CheckGrowing(Device& d, const kpu::Pipelines& pipelines, const kpu::Weights& w)
{
	constexpr uint32_t outW = 96, outH = 54;
	constexpr struct { uint32_t width, height; } sizes[] = { { 48, 27 }, { 60, 34 }, { 40, 22 }, { 80, 45 }, { 48, 27 } };
	struct One { const char* name; uint32_t width, height; kpu::Filter filter; Picture out; };
	One all[3] = { { "grows", 48, 27 }, { "has room", outW, outH }, { "forgets", outW, outH } };
	std::string why;
	for (One& one : all)
	{
		if (!one.filter.Make(d.device.Get(), w, one.width, one.height, outW, outH, why))
		{
			Say("a filter for pictures of other sizes: %s\n", why.c_str());
			return 1;
		}
		one.out = Make(d, outW, outH, DXGI_FORMAT_R32G32B32A32_FLOAT, 16, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	}
	int failed = 0;
	std::mt19937 random(5);
	std::uniform_real_distribution<float> dice(0.0f, 2.0f);
	for (uint32_t i = 0; i < std::size(sizes); ++i)
	{
		const auto [width, height] = sizes[i];
		const size_t n = size_t{ width } * height;
		std::vector<float> noisy(n * 4, 1.0f), distant(n), moved(n * 2, 0.25f), facing(n * 4), paint(n * 4, 0.5f), gloss(n * 4, 0.04f);
		for (size_t p = 0; p < n; ++p)
		{
			for (size_t c = 0; c < 3; ++c)
				noisy[p * 4 + c] = dice(random);
			distant[p] = p % width * 3 < width ? 0.05f : 0.01f; // something near in front of a wall
			facing[p * 4 + 2] = 1.0f;
			facing[p * 4 + 3] = 0.8f;
		}
		const Picture color = Upload(d, width, height, 4, noisy), depth = Upload(d, width, height, 1, distant), motion = Upload(d, width, height, 2, moved);
		const Picture normals = Upload(d, width, height, 4, facing), diffuse = Upload(d, width, height, 4, paint), specular = Upload(d, width, height, 4, gloss);
		const auto part = [](const Picture& p) { return kpu::Filter::Part{ p.texture.Get(), p.texture->GetDesc().Format }; };
		kpu::Filter::Game g;
		g.color = part(color);
		g.depth = part(depth);
		g.motion = part(motion);
		g.normals = part(normals);
		g.diffuse = part(diffuse);
		g.specular = part(specular);
		g.width = g.motionWidth = width;
		g.height = g.motionHeight = height;
		g.roughnessInNormals = true;
		std::vector<float> made[3];
		for (uint32_t k = 0; k < 3; ++k)
		{
			if (k == 2 && i > 1)
				break;
			One& one = all[k];
			kpu::Filter::Frame f;
			f.width = width;
			f.height = height;
			f.jitter[0] = i % 2 ? 0.25f : -0.25f;
			f.reset = i == 0 || k == 2;
			f.out = { one.out.texture.Get(), DXGI_FORMAT_R32G32B32A32_FLOAT };
			std::vector<ComPtr<ID3D12Resource>> old;
			d.Open();
			if (width > one.width || height > one.height)
			{
				one.width = std::max(one.width, width);
				one.height = std::max(one.height, height);
				if (!one.filter.Grow(d.list.Get(), one.width, one.height, old, why))
				{
					Say("larger pictures: %s\n", why.c_str());
					return failed + 1;
				}
			}
			one.filter.Take(d.list.Get(), pipelines, g);
			one.filter.Run(d.list.Get(), pipelines, f);
			d.Run();
			made[k] = Download(d, one.out);
		}
		const auto others = [&](uint32_t k) {
			size_t count = 0;
			for (size_t p = 0; p < made[1].size(); ++p)
				count += std::memcmp(&made[k][p], &made[1][p], 4) != 0;
			return count;
		};
		const bool any = std::any_of(made[1].begin(), made[1].end(), [](float v) { return std::isfinite(v) && v > 0.0f && v != 1.0f; });
		const size_t off = others(0);
		const bool good = any && !off && (i != 1 || others(2));
		failed += !good;
		Say("picture %u of %u x %u, after smaller and larger ones: %zu numbers are others%s  %s\n", i, width, height, off,
			!any ? ", but there is no picture" : i == 1 && !others(2) ? ", but so they are without what was before" : "", good ? "passed" : "FAILED");
	}
	kpu::Filter same;
	const bool good = same.Make(d.device.Get(), w, all[0].width, all[0].height, outW, outH, why) && same.Memory() == all[0].filter.Memory();
	Say("it has as much video memory then as one that was made for %u x %u  %s\n", all[0].width, all[0].height, good ? "passed" : "FAILED");
	return failed + !good;
}

// What a game gave, as src/rr/OwnRr.cpp hands it to the filter
int Play(Device& d, const kpu::Pipelines& pipelines, const kpu::Weights& w, const char* from, const char* to, const char* against, double atMost)
{
	Numbers file(from);
	const auto head = file.Read<uint32_t>(8);
	const uint32_t inW = head[1], inH = head[2], motionW = head[3], motionH = head[4], outW = head[5], outH = head[6], frames = head[7];
	if (head[0] != 0x31505252u || !inW || !inH || outW < inW || outH < inH)
	{
		Say("%s isn't one of ReadRecording.py's\n", from);
		return 1;
	}
	std::string why;
	kpu::Filter filter;
	if (!filter.Make(d.device.Get(), w, inW, inH, outW, outH, why))
	{
		Say("the filter can't be made: %s\n", why.c_str());
		return 1;
	}
	std::vector<float> other;
	if (against)
	{
		Numbers theirs(against);
		const auto size = theirs.Read<uint32_t>(3);
		if (size[0] != outW || size[1] != outH || size[2] != frames)
		{
			Say("%s has other pictures\n", against);
			return 1;
		}
		other = theirs.Read<float>(size_t{ outW } * outH * 3 * frames);
	}
	std::ofstream made(to, std::ios::binary);
	for (const uint32_t v : { outW, outH, frames })
		made.write(reinterpret_cast<const char*>(&v), 4);
	Say("%u pictures of %u x %u, to %u x %u\n", frames, inW, inH, outW, outH);
	rr::Matrix viewBefore{};
	float jitterBefore[2]{};
	double worst = 0.0;
	const Picture result = Make(d, outW, outH, DXGI_FORMAT_R32G32B32A32_FLOAT, 16, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	for (uint32_t i = 0; i < frames; ++i)
	{
		const auto said = file.Read<uint32_t>(2);
		const auto numbers = file.Read<float>(5), matrices = file.Read<float>(32);
		std::vector<Picture> all;
		all.reserve(8);
		const auto next = [&](uint32_t width, uint32_t height, uint32_t channels) {
			all.push_back(Upload(d, width, height, channels, file.Read<float>(size_t{ width } * height * channels)));
			return kpu::Filter::Part{ all.back().texture.Get(), all.back().texture->GetDesc().Format };
		};
		kpu::Filter::Game g;
		g.color = next(inW, inH, 4);
		g.depth = next(inW, inH, 1);
		g.motion = next(motionW, motionH, 2);
		g.normals = next(inW, inH, 4);
		g.roughness = next(inW, inH, 1);
		g.diffuse = next(inW, inH, 4);
		g.specular = next(inW, inH, 4);
		g.width = inW;
		g.height = inH;
		g.motionWidth = motionW;
		g.motionHeight = motionH;
		g.inverted = said[1] & 1u;
		g.hardwareDepth = said[1] & 2u;
		g.roughnessInNormals = said[1] & 4u;
		if (g.roughnessInNormals)
			g.roughness = {};
		g.normalsUnorm = said[1] & 8u;
		kpu::Filter::Frame f;
		f.width = inW;
		f.height = inH;
		f.reset = said[0] || i == 0u;
		f.out = { result.texture.Get(), DXGI_FORMAT_R32G32B32A32_FLOAT };
		f.scale = g.exposure = numbers[4];
		for (int c = 0; c < 2; ++c)
		{
			f.jitter[c] = numbers[c];
			g.motionScale[c] = numbers[2 + c];
			g.motionOffset[c] = (said[1] & 32u) && !f.reset ? numbers[c] - jitterBefore[c] : 0.0f;
			jitterBefore[c] = numbers[c];
		}
		const rr::Matrix view = rr::ToMatrix(matrices.data()), clip = rr::ToMatrix(matrices.data() + 16);
		rr::Matrix clipToView{}, viewToWorld{};
		g.camera = (said[1] & 16u) && rr::Invert(clip, clipToView) && rr::Invert(view, viewToWorld);
		if (g.camera)
		{
			const rr::Matrix toPrevious = rr::Multiply(viewToWorld, f.reset ? view : viewBefore);
			g.side = rr::CameraOf(clip, g.inverted).side;
			for (size_t c = 0; c < 16u; ++c)
				g.clipToView[c] = static_cast<float>(clipToView[c]);
			for (size_t c = 0; c < 4u; ++c)
				g.previousDepth[c] = static_cast<float>(toPrevious[c * 4u + 2u]);
		}
		viewBefore = view;
		d.Open();
		filter.Take(d.list.Get(), pipelines, g);
		filter.Run(d.list.Get(), pipelines, f);
		d.Run();
		const std::vector<float> got = Download(d, result);
		std::vector<float> rgb(size_t{ outW } * outH * 3);
		double off = 0.0, most = 0.0, light = 0.0;
		size_t broken = 0;
		for (size_t p = 0; p < rgb.size(); ++p)
		{
			const float v = rgb[p] = got[p / 3 * 4 + p % 3] / f.scale;
			broken += !std::isfinite(v);
			light += std::isfinite(v) ? v : 0.0;
			if (!against)
				continue;
			const double is = other[i * rgb.size() + p], away = std::abs(v - is) / (std::abs(is) + 0.05);
			off += away * away;
			most = std::max(most, std::isfinite(away) ? away : 1e9);
		}
		made.write(reinterpret_cast<const char*>(rgb.data()), static_cast<std::streamsize>(rgb.size() * 4));
		Say("picture %u: its mean is %.4f, %zu numbers are none", i, light / static_cast<double>(rgb.size()), broken);
		if (against)
		{
			const double rms = std::sqrt(off / static_cast<double>(rgb.size()));
			worst = std::max(worst, std::isfinite(rms) ? rms : 1e9);
			Say(", off by %.5f from the other's, one by %.4f", rms, most);
		}
		Say("\n");
	}
	if (atMost >= 0.0)
		Say("off by at most %.5f, %.5f is allowed  %s\n", worst, atMost, worst <= atMost ? "passed" : "FAILED");
	return made && (atMost < 0.0 || worst <= atMost) ? 0 : 1;
}

std::string Narrow(const wchar_t* s)
{
	char out[256]{};
	WideCharToMultiByte(CP_UTF8, 0, s, -1, out, sizeof(out) - 1, nullptr, nullptr);
	return out;
}
} // namespace

int main(int argc, char** argv)
{
	// Started with a double click, its window would go with it
	std::atexit([] {
		DWORD ids[2]{};
		if (GetConsoleProcessList(ids, 2) != 1)
			return;
		std::printf("\nown_rr_speed.txt has this, too. Press Enter to close.\n");
		std::getchar();
	});
	bool warp = false, debug = false;
	const char *check = nullptr, *weights = nullptr, *play = nullptr, *played = nullptr, *against = nullptr;
	double atMost = -1.0;
	uint32_t runs = 60;
	std::vector<std::pair<uint32_t, uint32_t>> sizes;
	for (int i = 1; i < argc; ++i)
	{
		const std::string a = argv[i];
		if (a == "-warp") warp = true;
		else if (a == "-debug") debug = true;
		else if (a == "-check" && i + 2 < argc) { check = argv[++i]; weights = argv[++i]; }
		else if (a == "-play" && i + 3 < argc) { play = argv[++i]; weights = argv[++i]; played = argv[++i]; }
		else if (a == "-against" && i + 1 < argc) against = argv[++i];
		else if (a == "-atmost" && i + 1 < argc) atMost = std::atof(argv[++i]);
		else if (a == "-runs" && i + 1 < argc) runs = std::max(1, std::atoi(argv[++i]));
		else if (a == "-size" && i + 2 < argc) { const uint32_t x = std::atoi(argv[++i]); sizes.emplace_back(x, std::atoi(argv[++i])); }
		else
		{
			std::printf("own_rr.exe [-warp] [-size width height]... [-runs n] [-check file weights.vkoidnw [-debug]] [-play file weights.vkoidnw out [-against other [-atmost share]]]\n");
			return 2;
		}
	}
	if (sizes.empty())
		sizes = { { 1280, 720 }, { 1920, 1080 }, { 2560, 1440 } };
	if (!check && !play)
		fopen_s(&gReport, "own_rr_speed.txt", "w");

	if (debug)
	{
		ComPtr<ID3D12Debug> layer;
		Check(D3D12GetDebugInterface(IID_PPV_ARGS(&layer)), "The debug layer");
		layer->EnableDebugLayer();
	}
	ComPtr<IDXGIFactory6> factory;
	Check(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory)), "CreateDXGIFactory2");
	ComPtr<IDXGIAdapter1> adapter;
	if (warp)
		Check(factory->EnumWarpAdapter(IID_PPV_ARGS(&adapter)), "EnumWarpAdapter");
	else
		Check(factory->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&adapter)), "EnumAdapterByGpuPreference");
	DXGI_ADAPTER_DESC1 about{};
	adapter->GetDesc1(&about);
	LARGE_INTEGER driver{};
	adapter->CheckInterfaceSupport(__uuidof(IDXGIDevice), &driver);
	Say("%s, driver %u.%u.%u.%u\n", Narrow(about.Description).c_str(), HIWORD(driver.HighPart), LOWORD(driver.HighPart), HIWORD(driver.LowPart), LOWORD(driver.LowPart));

	Device d;
	Check(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&d.device)), "D3D12CreateDevice");
	const D3D12_COMMAND_QUEUE_DESC queue{ D3D12_COMMAND_LIST_TYPE_COMPUTE };
	Check(d.device->CreateCommandQueue(&queue, IID_PPV_ARGS(&d.queue)), "CreateCommandQueue");
	Check(d.device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE, IID_PPV_ARGS(&d.allocator)), "CreateCommandAllocator");
	Check(d.device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, d.allocator.Get(), nullptr, IID_PPV_ARGS(&d.list)), "CreateCommandList");
	d.list->Close();
	Check(d.device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&d.fence)), "CreateFence");
	std::string why;
	kpu::Programs programs;
	kpu::Pipelines pipelines;
	wchar_t self[MAX_PATH]{};
	GetModuleFileNameW(nullptr, self, MAX_PATH);
	if (!programs.Load(std::filesystem::path(self).parent_path() / L"own_rr", why) || !pipelines.Make(d.device.Get(), programs, why))
	{
		Say("%s\n", why.c_str());
		return 2;
	}
	// All kinds of waves that the device has, also where the mod wouldn't try them
	for (uint32_t i = 0; i < kpu::kWaves; ++i)
		if (kpu::Pipelines::Takes(d.device.Get(), i) && !pipelines.MakeKernels(d.device.Get(), programs, i, why))
		{
			Say("%s\n", why.c_str());
			return 2;
		}
	if (check || play)
	{
		kpu::Weights w;
		kpu::Bytes file;
		if (!kpu::ReadFile(weights, file) || !w.Read(file, why))
		{
			Say("%s: %s\n", weights, why.c_str());
			return 2;
		}
		if (play)
			return Play(d, pipelines, w, play, played, against, atMost);
		Wanted wanted(check);
		int failed = CheckFeatures(d, pipelines, w, wanted);
		failed += CheckSequence(d, pipelines, w, wanted);
		failed += CheckGrowing(d, pipelines, w);
		if (debug)
		{
			ComPtr<ID3D12InfoQueue> said;
			Check(d.device.As(&said), "ID3D12InfoQueue");
			uint32_t errors = 0;
			for (uint64_t i = 0; i < said->GetNumStoredMessages(); ++i)
			{
				size_t bytes = 0;
				said->GetMessage(i, nullptr, &bytes);
				std::vector<uint8_t> room(bytes);
				auto* const what = reinterpret_cast<D3D12_MESSAGE*>(room.data());
				if (SUCCEEDED(said->GetMessage(i, what, &bytes)) && what->Severity <= D3D12_MESSAGE_SEVERITY_ERROR && errors++ < 10)
					Say("%s\n", what->pDescription);
			}
			Say("Direct3D is used as it has to be: %u errors  %s\n", errors, errors ? "FAILED" : "passed");
			failed += errors != 0;
		}
		Say(failed ? "== %d failed\n" : "== all passed\n", failed);
		return failed != 0;
	}

	const kpu::Weights w = MadeUp();
	for (const auto& [width, height] : sizes)
	{
		// As the filter does: the output's size up to a multiple of 32, and half of that
		Net n(d, w, std::max((width + 31) / 32 * 32, 64u) / 2, (height + 31) / 32 * 32 / 2);
		{
			std::mt19937 random(2);
			std::vector<uint8_t> any(size_t{ n.n.tensors[n.n.embed].width } * n.n.tensors[n.n.embed].height * 128);
			for (uint8_t& v : any)
				v = static_cast<uint8_t>(random() >> 26);
			n.Embed(any.data());
		}
		double work = 0.0;
		for (const kpu::Network::Step& p : n.n.steps)
			work += p.work;
		Say("\n%u x %u, %.0f MB, %.0f billion multiplications\n", width, height, n.n.Memory() / 1048576.0, work / 1000.0);
		std::vector<std::pair<uint32_t, std::unique_ptr<Meter>>> meters;
		for (uint32_t i = 0; i < 3; ++i)
			if (pipelines.ready >> i & 1u)
				meters.emplace_back(i, std::make_unique<Meter>(d, pipelines, i, n));
		// One after the other, and back again: what the card's heat does to one it does to all
		for (auto& m : meters)
			m.second->Measure(runs, warp ? 0.0 : 1000.0);
		for (size_t i = meters.size(); i-- > 0;)
			meters[i].second->Measure(runs, warp ? 0.0 : 300.0);
		Speed best;
		for (auto& [i, m] : meters)
		{
			const Speed s = m->Result();
			Say("  %-26s %7.3f ms\n", kpu::WavesName(i), s.total);
			if (i == 0 || s.total < best.total)
				best = s;
		}
		std::vector<size_t> order(n.n.steps.size());
		for (size_t i = 0; i < order.size(); ++i)
			order[i] = i;
		std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return best.passes[a] > best.passes[b]; });
		Say("  the slowest of the fastest:\n");
		for (size_t i = 0; i < 8; ++i)
			Say("    %-10s %7.3f ms, %6.0f billion multiplications a second\n", n.n.steps[order[i]].name.c_str(), best.passes[order[i]],
				best.passes[order[i]] > 0.0 ? n.n.steps[order[i]].work / best.passes[order[i]] : 0.0);

		// With all that is around the network, as the mod runs it, from two thirds of the size
		kpu::Filter filter;
		const uint32_t w2 = (width * 2 + 2) / 3, h2 = (height * 2 + 2) / 3;
		if (!filter.Make(d.device.Get(), w, w2, h2, width, height, why))
		{
			Say("  the whole filter: %s\n", why.c_str());
			continue;
		}
		const Picture out = Make(d, width, height, DXGI_FORMAT_R16G16B16A16_FLOAT, 8, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
		const Picture in = Make(d, w2, h2, DXGI_FORMAT_R16G16B16A16_FLOAT, 8, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
		const Picture depth = Make(d, w2, h2, DXGI_FORMAT_R32_FLOAT, 4, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
		for (uint32_t i = 0; i < runs * 2 + 32; ++i)
		{
			kpu::Filter::Game g;
			const kpu::Filter::Part p{ in.texture.Get(), DXGI_FORMAT_R16G16B16A16_FLOAT };
			g.color = g.motion = g.normals = g.diffuse = g.specular = p;
			g.depth = { depth.texture.Get(), DXGI_FORMAT_R32_FLOAT };
			g.width = g.motionWidth = w2;
			g.height = g.motionHeight = h2;
			g.roughnessInNormals = true;
			kpu::Filter::Frame f;
			f.width = w2;
			f.height = h2;
			f.out = { out.texture.Get(), DXGI_FORMAT_R16G16B16A16_FLOAT };
			d.Open();
			filter.Take(d.list.Get(), pipelines, g);
			filter.Run(d.list.Get(), pipelines, f);
			d.Run();
		}
		Say("  the whole filter, from %u x %u: %.3f ms, %.0f MB, %s\n", w2, h2, filter.Milliseconds(), filter.Memory() / 1048576.0,
			filter.Chosen() < 0 ? "not enough pictures to pick the waves" : (std::string("it picks ") + kpu::WavesName(filter.Chosen())).c_str());
	}
	if (gReport)
		std::fclose(gReport);
	return 0;
}
