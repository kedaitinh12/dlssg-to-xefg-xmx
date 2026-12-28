// The integer network of the mod's own ray reconstruction (src/rr/KpuNet.hlsl), alone.
//
//   own_rr.exe                 how long it takes on this computer's graphics card, for the usual output sizes. Writes own_rr_speed.txt, too
//   own_rr.exe -size 1920 1080 for this one
//   own_rr.exe -warp -check f  whether it gives the features that tests/own_rr/reference.py wrote to f, all of them the same
//
// How long it takes doesn't depend on the weights, so those of the first two are made up.
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#include <algorithm>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <vector>
#include "own_rr_shaders.h"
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

enum Kernel { kConv, kMlp96Pool, kMlp128Pool, kMlp96, kMlp128, kLast, kHead, kAdd, kKernels };
struct Blob { const void* data; size_t size; };
#define B(name) Blob{ name, sizeof(name) }
// By how the driver picks, in waves of 32 and of 64
const Blob kBlobs[3][kKernels] = {
	{ B(g_conv), B(g_mlp96pool), B(g_mlp128pool), B(g_mlp96), B(g_mlp128), B(g_last), B(g_head), B(g_add) },
	{ B(g_conv_32), B(g_mlp96pool_32), B(g_mlp128pool_32), B(g_mlp96_32), B(g_mlp128_32), B(g_last_32), B(g_head_32), B(g_add_32) },
	{ B(g_conv_64), B(g_mlp96pool_64), B(g_mlp128pool_64), B(g_mlp96_64), B(g_mlp128_64), B(g_last_64), B(g_head_64), B(g_add_64) },
};
#undef B

// The convolutions in the order of reference.py's CONVS
struct Conv { const char* name; uint32_t outputs, inputs, taps; };
const Conv kConvs[] = {
	{ "enc0.spat", 96, 128, 9 }, { "enc0.expd", 192, 96, 1 }, { "enc0.proj", 96, 192, 1 }, { "enc1.spat", 96, 96, 9 }, { "enc1.expd", 192, 96, 1 }, { "enc1.proj", 96, 192, 1 },
	{ "enc2.spat", 128, 96, 9 }, { "enc2.expd", 256, 128, 1 }, { "enc2.proj", 128, 256, 1 }, { "enc3.spat", 128, 128, 9 }, { "enc3.expd", 256, 128, 1 }, { "enc3.proj", 128, 256, 1 },
	{ "enc4a.spat", 192, 128, 9 }, { "enc4b.spat", 128, 192, 9 }, { "enc4b.fe", 64, 128, 1 },
	{ "dec3.spat", 96, 128, 9 }, { "dec3.expd", 192, 96, 1 }, { "dec3.proj", 96, 192, 1 }, { "dec3.fe", 64, 96, 1 },
	{ "dec2.spat", 96, 96, 9 }, { "dec2.expd", 192, 96, 1 }, { "dec2.proj", 96, 192, 1 }, { "dec2.fe", 64, 96, 1 },
	{ "dec1.spat", 128, 96, 9 }, { "dec1.expd", 256, 128, 1 }, { "dec1.proj", 128, 256, 1 }, { "dec1.fe", 64, 128, 1 },
	{ "dec0.spat", 128, 128, 9 }, { "dec0.expd", 256, 128, 1 }, { "dec0.fe", 128, 256, 1 },
};
constexpr uint32_t kConvCount = static_cast<uint32_t>(std::size(kConvs));
const char* const kResiduals[] = { "enc0", "enc1", "enc2", "enc3", "dec3", "dec2", "dec1" };

struct Weights
{
	std::vector<uint8_t> data;
	std::vector<uint32_t> places; // of each convolution's weights, and of its table
	std::vector<float> residuals;
};

uint32_t ConvIndex(const std::string& name)
{
	for (uint32_t i = 0; i < kConvCount; ++i)
		if (name == kConvs[i].name)
			return i;
	std::abort();
}

Weights MadeUp()
{
	Weights w;
	std::mt19937 any(1);
	for (const Conv& c : kConvs)
	{
		w.places.push_back(static_cast<uint32_t>(w.data.size()));
		const size_t bytes = static_cast<size_t>(c.outputs) * c.inputs * c.taps;
		for (size_t i = 0; i < bytes; ++i)
			w.data.push_back(static_cast<uint8_t>(any() >> 24));
		w.places.push_back(static_cast<uint32_t>(w.data.size()));
		for (uint32_t i = 0; i < c.outputs / 32 * 96; ++i)
		{
			const uint32_t kind = i / 32 % 3;
			const float scale = 1e-4f, bias = 40.0f;
			const uint32_t v = kind == 0 ? *reinterpret_cast<const uint32_t*>(&scale) : kind == 1 ? *reinterpret_cast<const uint32_t*>(&bias) : 0u;
			const auto* p = reinterpret_cast<const uint8_t*>(&v);
			w.data.insert(w.data.end(), p, p + 4);
		}
	}
	w.residuals.assign(std::size(kResiduals), 0.5f);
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
	uint32_t leastLanes = 0, mostLanes = 0;
	bool dots = false;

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

struct Tensor { uint32_t width = 0, height = 0, blocks = 0; ComPtr<ID3D12Resource> buffer; uint64_t bytes = 0; };
struct Constants { uint32_t width, height, inBlocks, outBlocks, firstTable, second, secondTable; float residual; };
struct Pass
{
	std::string name;
	Kernel kernel;
	Constants constants;
	ID3D12Resource *source, *other, *result;
	uint64_t weights;
	uint32_t groups[3];
	double work; // multiplications, in millions
};

struct Network
{
	Device& d;
	const Weights& w;
	ComPtr<ID3D12Resource> weights;
	std::vector<Tensor> tensors;
	std::vector<Pass> passes;
	Tensor embed, features[5];
	uint64_t memory = 0;

	Tensor Make(uint32_t width, uint32_t height, uint32_t channels, bool plain = false, uint32_t bytesPerPixel = 32)
	{
		Tensor t{ width, height, channels / 32 };
		t.bytes = plain ? static_cast<uint64_t>(width) * height * bytesPerPixel : static_cast<uint64_t>(width + 2) * (height + 2) * t.blocks * 32;
		t.buffer = d.Buffer(t.bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
		memory += t.bytes;
		tensors.push_back(t);
		return t;
	}

	void Add(const std::string& name, Kernel kernel, const Tensor& from, const Tensor* other, const Tensor& to, uint32_t width, uint32_t height, uint32_t z,
		const char* first = nullptr, const char* second = nullptr, float residual = 0.0f)
	{
		Pass p{ name, kernel, { width, height, from.blocks, to.blocks, 0, 0, 0, residual }, from.buffer.Get(), other ? other->buffer.Get() : nullptr, to.buffer.Get(), 0,
			{ (width + 7) / 8, (height + 7) / 8, z }, 0.0 };
		const auto count = [&](uint32_t i) { return static_cast<double>(kConvs[i].outputs) * kConvs[i].inputs * kConvs[i].taps * width * height * 1e-6; };
		if (first)
		{
			const uint32_t i = ConvIndex(first);
			p.weights = w.places[i * 2];
			p.constants.firstTable = w.places[i * 2 + 1] - w.places[i * 2];
			p.work += count(i);
			if (second)
			{
				const uint32_t j = ConvIndex(second);
				p.constants.second = w.places[j * 2] - w.places[i * 2];
				p.constants.secondTable = w.places[j * 2 + 1] - w.places[i * 2];
				p.work += count(j);
			}
		}
		passes.push_back(p);
	}

	float Residual(const std::string& block) const
	{
		for (size_t i = 0; i < std::size(kResiduals); ++i)
			if (block == kResiduals[i])
				return w.residuals[i];
		std::abort();
	}

	Tensor Conv3(const std::string& block, const Tensor& from)
	{
		const std::string name = block + ".spat";
		const uint32_t outputs = kConvs[ConvIndex(name)].outputs;
		Tensor to = Make(from.width, from.height, outputs);
		Add(name, kConv, from, nullptr, to, from.width, from.height, outputs / 32, name.c_str());
		return to;
	}

	Tensor Mlp(const std::string& block, const Tensor& from, bool pool)
	{
		const uint32_t channels = from.blocks * 32;
		Tensor to = pool ? Make(from.width / 2, from.height / 2, channels) : Make(from.width, from.height, channels);
		Add(block + ".mlp", channels == 96 ? pool ? kMlp96Pool : kMlp96 : pool ? kMlp128Pool : kMlp128, from, nullptr, to, from.width, from.height, 1,
			(block + ".expd").c_str(), (block + ".proj").c_str(), Residual(block));
		return to;
	}

	void Head(const std::string& block, const Tensor& from, uint32_t level)
	{
		features[level] = Make(from.width * 2, from.height * 2, 32, true, 16);
		Add(block + ".fe", kHead, from, nullptr, features[level], from.width, from.height, 1, (block + ".fe").c_str());
	}

	// width, height: the network's input, at half the output's size
	Network(Device& device, const Weights& of, uint32_t width, uint32_t height) : d(device), w(of)
	{
		weights = d.Buffer(w.data.size(), D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
		embed = Make(width, height, 128);
		Tensor skips[4], up = embed;
		for (uint32_t i = 0; i < 4; ++i)
		{
			const std::string block = "enc" + std::to_string(i);
			skips[i] = up;
			up = Mlp(block, Conv3(block, up), true);
		}
		up = Conv3("enc4b", Conv3("enc4a", up));
		Head("enc4b", up, 4);
		for (uint32_t level = 4; level-- > 0;)
		{
			const std::string block = "dec" + std::to_string(level);
			const Tensor& skip = skips[level];
			Tensor sum = Make(skip.width, skip.height, skip.blocks * 32);
			Add(block + ".add", kAdd, up, &skip, sum, skip.width, skip.height, skip.blocks);
			const Tensor spat = Conv3(block, sum);
			if (level)
			{
				up = Mlp(block, spat, false);
				Head(block, up, level);
				continue;
			}
			features[0] = Make(spat.width * 2, spat.height * 2, 32, true, 32);
			Add("dec0.last", kLast, spat, nullptr, features[0], spat.width, spat.height, 1, "dec0.expd", "dec0.fe");
		}
	}
};

struct Pipelines
{
	ComPtr<ID3D12RootSignature> root;
	ComPtr<ID3D12PipelineState> states[kKernels];

	Pipelines(Device& d, uint32_t waves)
	{
		D3D12_ROOT_PARAMETER p[5]{};
		p[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
		p[0].Constants = { 0, 0, sizeof(Constants) / 4 };
		for (uint32_t i = 0; i < 3; ++i)
		{
			p[i + 1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
			p[i + 1].Descriptor = { i, 0 };
		}
		p[4].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
		const D3D12_ROOT_SIGNATURE_DESC desc{ 5, p };
		ComPtr<ID3DBlob> blob, error;
		Check(D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &error), "D3D12SerializeRootSignature");
		Check(d.device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&root)), "CreateRootSignature");
		for (uint32_t i = 0; i < kKernels; ++i)
		{
			D3D12_COMPUTE_PIPELINE_STATE_DESC c{ root.Get(), { kBlobs[waves][i].data, kBlobs[waves][i].size } };
			Check(d.device->CreateComputePipelineState(&c, IID_PPV_ARGS(&states[i])), "CreateComputePipelineState");
		}
	}
};

void Record(Device& d, const Pipelines& pipelines, const Network& n, ID3D12QueryHeap* times, uint32_t stamp = 0)
{
	d.list->SetComputeRootSignature(pipelines.root.Get());
	if (times)
		d.list->EndQuery(times, D3D12_QUERY_TYPE_TIMESTAMP, stamp++);
	for (const Pass& p : n.passes)
	{
		d.list->SetPipelineState(pipelines.states[p.kernel].Get());
		d.list->SetComputeRoot32BitConstants(0, sizeof(Constants) / 4, &p.constants, 0);
		d.list->SetComputeRootShaderResourceView(1, p.source->GetGPUVirtualAddress());
		d.list->SetComputeRootShaderResourceView(2, (p.other ? p.other : p.source)->GetGPUVirtualAddress());
		d.list->SetComputeRootShaderResourceView(3, n.weights->GetGPUVirtualAddress() + p.weights);
		d.list->SetComputeRootUnorderedAccessView(4, p.result->GetGPUVirtualAddress());
		d.list->Dispatch(p.groups[0], p.groups[1], p.groups[2]);
		D3D12_RESOURCE_BARRIER b{ D3D12_RESOURCE_BARRIER_TYPE_TRANSITION };
		b.Transition = { p.result, 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE };
		d.list->ResourceBarrier(1, &b);
		if (times)
			d.list->EndQuery(times, D3D12_QUERY_TYPE_TIMESTAMP, stamp++);
	}
	// To be written again by the next one in the list
	std::vector<D3D12_RESOURCE_BARRIER> back;
	for (const Pass& p : n.passes)
	{
		back.push_back({ D3D12_RESOURCE_BARRIER_TYPE_TRANSITION });
		back.back().Transition = { p.result, 0, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS };
	}
	d.list->ResourceBarrier(static_cast<UINT>(back.size()), back.data());
}

// Everything to 0x80, which is what is around the images, and the embedding and the weights
void Fill(Device& d, Network& n, const uint8_t* embed)
{
	uint64_t most = n.w.data.size();
	for (const Tensor& t : n.tensors)
		most = std::max(most, t.bytes);
	const auto upload = d.Buffer(most, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
	uint8_t* mapped = nullptr;
	const D3D12_RANGE none{};
	Check(upload->Map(0, &none, reinterpret_cast<void**>(&mapped)), "Map");
	std::memset(mapped, 0x80, most);
	d.Open();
	for (const Tensor& t : n.tensors)
		d.list->CopyBufferRegion(t.buffer.Get(), 0, upload.Get(), 0, t.bytes);
	d.Run();
	std::memcpy(mapped, n.w.data.data(), n.w.data.size());
	d.Open();
	d.list->CopyBufferRegion(n.weights.Get(), 0, upload.Get(), 0, n.w.data.size());
	d.Run();
	std::vector<uint8_t> any;
	if (!embed)
	{
		std::mt19937 random(2);
		any.assign(n.embed.bytes, 0x80);
		for (uint32_t b = 0; b < n.embed.blocks; ++b)
			for (uint32_t y = 0; y < n.embed.height; ++y)
				for (uint32_t x = 0; x < n.embed.width * 32; ++x)
					any[((static_cast<size_t>(b) * (n.embed.height + 2) + y + 1) * (n.embed.width + 2) + 1) * 32 + x] = static_cast<uint8_t>((random() >> 26) ^ 0x80);
		embed = any.data();
	}
	std::memcpy(mapped, embed, n.embed.bytes);
	d.Open();
	d.list->CopyBufferRegion(n.embed.buffer.Get(), 0, upload.Get(), 0, n.embed.bytes);
	d.Run();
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
	const Pipelines pipelines;
	const Network& n;
	uint32_t stamps, chain = 1;
	double toMs = 0.0;
	ComPtr<ID3D12QueryHeap> times;
	ComPtr<ID3D12Resource> back;
	std::vector<std::vector<double>> all;
	static constexpr uint32_t kMostInList = 16;

	Meter(Device& device, uint32_t waves, const Network& network) : d(device), pipelines(device, waves), n(network), stamps(static_cast<uint32_t>(network.passes.size()) + 1), all(stamps)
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
			Record(d, pipelines, n, times.Get(), i * stamps);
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

int CheckFeatures(Device& d, const char* path)
{
	std::ifstream in(path, std::ios::binary);
	uint32_t head[8]{};
	in.read(reinterpret_cast<char*>(head), sizeof(head));
	if (!in || head[0] != 0x5552504Bu || head[6] != kConvCount * 2 || head[7] != std::size(kResiduals))
	{
		Say("%s isn't what reference.py writes\n", path);
		return 2;
	}
	Weights w;
	w.places.resize(head[6]);
	w.residuals.resize(head[7]);
	w.data.resize(head[3]);
	std::vector<uint8_t> embed(head[4]), wanted(head[5]);
	in.read(reinterpret_cast<char*>(w.places.data()), w.places.size() * 4);
	in.read(reinterpret_cast<char*>(w.residuals.data()), w.residuals.size() * 4);
	in.read(reinterpret_cast<char*>(w.data.data()), w.data.size());
	in.read(reinterpret_cast<char*>(embed.data()), embed.size());
	in.read(reinterpret_cast<char*>(wanted.data()), wanted.size());
	Network n(d, w, head[1], head[2]);
	if (!in || embed.size() != n.embed.bytes)
	{
		Say("%s is cut off or of another size\n", path);
		return 2;
	}
	int failed = 0;
	for (uint32_t waves = 0; waves < 3; ++waves)
	{
		if (waves && (d.leastLanes > waves * 32 || d.mostLanes < waves * 32))
		{
			Say("waves of %u: skipped, the device has %u to %u\n", waves * 32, d.leastLanes, d.mostLanes);
			continue;
		}
		Fill(d, n, embed.data());
		const Pipelines pipelines(d, waves);
		d.Open();
		Record(d, pipelines, n, nullptr);
		d.Run();
		size_t at = 0;
		for (uint32_t level = 0; level < 5; ++level)
		{
			const Tensor& t = n.features[level];
			const auto back = d.Buffer(t.bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
			d.Open();
			d.list->CopyBufferRegion(back.Get(), 0, t.buffer.Get(), 0, t.bytes);
			d.Run();
			const uint8_t* got = nullptr;
			Check(back->Map(0, nullptr, reinterpret_cast<void**>(const_cast<uint8_t**>(&got))), "Map");
			size_t off = 0, first = 0;
			for (size_t i = 0; i < t.bytes; ++i)
				if (got[i] != wanted[at + i] && !off++)
					first = i;
			Say("%s, level %u: %zu of %llu features differ%s\n", waves == 0 ? "waves as the driver picks" : waves == 1 ? "waves of 32" : "waves of 64", level, off,
				static_cast<unsigned long long>(t.bytes), off ? (", the first one at " + std::to_string(first)).c_str() : "");
			failed += off != 0;
			at += t.bytes;
		}
	}
	Say(failed ? "FAILED\n" : "all the same\n");
	return failed != 0;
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
	bool warp = false;
	const char* check = nullptr;
	uint32_t runs = 60;
	std::vector<std::pair<uint32_t, uint32_t>> sizes;
	for (int i = 1; i < argc; ++i)
	{
		const std::string a = argv[i];
		if (a == "-warp") warp = true;
		else if (a == "-check" && i + 1 < argc) check = argv[++i];
		else if (a == "-runs" && i + 1 < argc) runs = std::max(1, std::atoi(argv[++i]));
		else if (a == "-size" && i + 2 < argc) { const uint32_t x = std::atoi(argv[++i]); sizes.emplace_back(x, std::atoi(argv[++i])); }
		else
		{
			std::printf("own_rr.exe [-warp] [-size width height]... [-runs n] [-check file]\n");
			return 2;
		}
	}
	if (sizes.empty())
		sizes = { { 1280, 720 }, { 1920, 1080 }, { 2560, 1440 } };
	if (!check)
		fopen_s(&gReport, "own_rr_speed.txt", "w");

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
	D3D12_FEATURE_DATA_SHADER_MODEL model{ D3D_SHADER_MODEL_6_6 };
	const bool six = SUCCEEDED(d.device->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &model, sizeof(model))) && model.HighestShaderModel >= D3D_SHADER_MODEL_6_6;
	if (!six)
	{
		Say("This needs Shader Model 6.6: a newer driver, or a newer card.\n");
		return 2;
	}
	D3D12_FEATURE_DATA_D3D12_OPTIONS1 waves{};
	if (SUCCEEDED(d.device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, &waves, sizeof(waves))))
		d.leastLanes = waves.WaveLaneCountMin, d.mostLanes = waves.WaveLaneCountMax;
	Say("waves of %u to %u\n", d.leastLanes, d.mostLanes);
	if (check)
		return CheckFeatures(d, check);

	const Weights w = MadeUp();
	for (const auto& [width, height] : sizes)
	{
		// As the filter does: the output's size up to a multiple of 32, and half of that
		Network n(d, w, std::max((width + 31) / 32 * 32, 64u) / 2, (height + 31) / 32 * 32 / 2);
		Fill(d, n, nullptr);
		double work = 0.0;
		for (const Pass& p : n.passes)
			work += p.work;
		Say("\n%u x %u, %.0f MB, %.0f billion multiplications\n", width, height, n.memory / 1048576.0, work / 1000.0);
		std::vector<std::pair<uint32_t, std::unique_ptr<Meter>>> meters;
		for (uint32_t i = 0; i < 3; ++i)
			if (!i || (d.leastLanes <= i * 32 && d.mostLanes >= i * 32))
				meters.emplace_back(i, std::make_unique<Meter>(d, i, n));
		// One after the other, and back again: what the card's heat does to one it does to all
		for (auto& m : meters)
			m.second->Measure(runs, warp ? 0.0 : 1000.0);
		for (size_t i = meters.size(); i-- > 0;)
			meters[i].second->Measure(runs, warp ? 0.0 : 300.0);
		Speed best;
		for (auto& [i, m] : meters)
		{
			const Speed s = m->Result();
			Say("  %-26s %7.3f ms\n", i == 0 ? "waves as the driver picks" : i == 1 ? "waves of 32" : "waves of 64", s.total);
			if (i == 0 || s.total < best.total)
				best = s;
		}
		std::vector<size_t> order(n.passes.size());
		for (size_t i = 0; i < order.size(); ++i)
			order[i] = i;
		std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return best.passes[a] > best.passes[b]; });
		Say("  the slowest of the fastest:\n");
		for (size_t i = 0; i < 8; ++i)
			Say("    %-10s %7.3f ms, %6.0f billion multiplications a second\n", n.passes[order[i]].name.c_str(), best.passes[order[i]],
				best.passes[order[i]] > 0.0 ? n.passes[order[i]].work / best.passes[order[i]] : 0.0);
	}
	if (gReport)
		std::fclose(gReport);
	return 0;
}
