// SPDX-License-Identifier: GPL-3.0-or-later
//
// How the network is laid out, what the constants are and in which order things go is after vk_oidn (src/viewport_denoiser.cpp and
// tools/pack_kpunet_weights.py, Copyright 2026 NVIDIA Corporation, portions Copyright 2026 Intel Corporation, Apache-2.0).
#include "KpuFilter.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>

using Microsoft::WRL::ComPtr;

namespace kpu
{
const Conv kConv3x3[kConvs] = {
	{ "enc0.spat", 96, 128, 9 }, { "enc0.expd", 192, 96, 1 }, { "enc0.proj", 96, 192, 1 }, { "enc1.spat", 96, 96, 9 }, { "enc1.expd", 192, 96, 1 }, { "enc1.proj", 96, 192, 1 },
	{ "enc2.spat", 128, 96, 9 }, { "enc2.expd", 256, 128, 1 }, { "enc2.proj", 128, 256, 1 }, { "enc3.spat", 128, 128, 9 }, { "enc3.expd", 256, 128, 1 }, { "enc3.proj", 128, 256, 1 },
	{ "enc4a.spat", 192, 128, 9 }, { "enc4b.spat", 128, 192, 9 }, { "enc4b.fe", 64, 128, 1 },
	{ "dec3.spat", 96, 128, 9 }, { "dec3.expd", 192, 96, 1 }, { "dec3.proj", 96, 192, 1 }, { "dec3.fe", 64, 96, 1 },
	{ "dec2.spat", 96, 96, 9 }, { "dec2.expd", 192, 96, 1 }, { "dec2.proj", 96, 192, 1 }, { "dec2.fe", 64, 96, 1 },
	{ "dec1.spat", 128, 96, 9 }, { "dec1.expd", 256, 128, 1 }, { "dec1.proj", 128, 256, 1 }, { "dec1.fe", 64, 128, 1 },
	{ "dec0.spat", 128, 128, 9 }, { "dec0.expd", 256, 128, 1 }, { "dec0.fe", 128, 256, 1 },
};
const char* const kResidualOf[kResiduals] = { "enc0", "enc1", "enc2", "enc3", "dec3", "dec2", "dec1" };

namespace
{
constexpr uint32_t kInputs = 26u, kBetween = 64u, kCodes = 32u; // of the embedding
constexpr uint32_t kFrameConstants = 40u;                       // KpuFrame.hlsl's b0, in 32 bits. The largest is that of the game's inputs
constexpr auto kRead = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
constexpr auto kWrite = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;

const char* const kKernelFile[kKernels] = { "conv", "mlp96pool", "mlp128pool", "mlp96", "mlp128", "last", "head", "add" };
const char* const kStageFile[kStages] = { "bins", "expose", "guide", "embed", "color", "shrink", "coarsest", "blend", "output", "take", "plain" };

uint32_t ConvIndex(const std::string& name)
{
	for (uint32_t i = 0; i < kConvs; ++i)
		if (name == kConv3x3[i].name)
			return i;
	return 0u;
}

float FromHalf(uint16_t h) noexcept
{
	const int e = h >> 10 & 31, m = h & 1023;
	const float v = e ? std::ldexp(static_cast<float>(1024 + m), e - 25) : std::ldexp(static_cast<float>(m), -24);
	return h & 0x8000 ? -v : v;
}

// The tensors of a .vkoidnw
struct Packed
{
	const Bytes& file;
	uint32_t count = 0u;
	uint64_t base = 0u;

	struct Entry
	{
		char name[32];
		uint32_t type, dims[4], offset, bytes, unused;
	};
	static_assert(sizeof(Entry) == 64u);

	explicit Packed(const Bytes& f) : file(f)
	{
		if (file.size() < 64u || std::memcmp(file.data(), "VKOIDNK1", 8u) != 0)
			return;
		std::memcpy(&count, file.data() + 16u, 4u);
		std::memcpy(&base, file.data() + 40u, 8u);
		if (64u + uint64_t{ count } * sizeof(Entry) > file.size())
			count = 0u;
	}
	// Its first byte, where it has as many as wanted
	const uint8_t* Get(const std::string& name, uint32_t type, uint64_t bytes) const
	{
		for (uint32_t i = 0; i < count; ++i)
		{
			Entry e;
			std::memcpy(&e, file.data() + 64u + i * sizeof(Entry), sizeof(e));
			if (std::strncmp(e.name, name.c_str(), sizeof(e.name)) == 0)
				return e.type == type && e.bytes == bytes && base + e.offset + bytes <= file.size() ? file.data() + base + e.offset : nullptr;
		}
		return nullptr;
	}
};
float FloatAt(const uint8_t* p, size_t i) noexcept
{
	float v;
	std::memcpy(&v, p + i * 4u, 4u);
	return v;
}
float HalfAt(const uint8_t* p, size_t i) noexcept
{
	uint16_t v;
	std::memcpy(&v, p + i * 2u, 2u);
	return FromHalf(v);
}
template <class T>
void Append(Bytes& to, T v)
{
	uint8_t b[sizeof(T)];
	std::memcpy(b, &v, sizeof(T));
	to.insert(to.end(), b, b + sizeof(T));
}
} // namespace

bool ReadFile(const std::filesystem::path& path, Bytes& to)
{
	std::ifstream in(path, std::ios::binary | std::ios::ate);
	if (!in)
		return false;
	to.resize(static_cast<size_t>(in.tellg()));
	in.seekg(0);
	in.read(reinterpret_cast<char*>(to.data()), static_cast<std::streamsize>(to.size()));
	return in.good() && !to.empty();
}

bool Weights::Read(const Bytes& packed, std::string& why)
{
	const Packed file(packed);
	if (!file.count)
		return why = "the weights aren't a file of vk_oidn's", false;
	*this = {};
	const auto none = [&](const std::string& name) { return why = "the weights have no " + name + ", or another one", false; };
	for (uint32_t c = 0; c < kConvs; ++c)
	{
		const Conv& conv = kConv3x3[c];
		const std::string name = std::string(conv.name) + "_conv.";
		// The file has 16 outputs side by side, and as many of those as there are outputs. The rest of 32 or 64 is 0 here
		uint32_t blocks = conv.outputs / 16u;
		const uint32_t inBlocks = conv.inputs / 32u;
		const auto find = [&] { return file.Get(name + "weight", 0u, uint64_t{ inBlocks } * conv.taps * blocks * 512u); };
		const uint8_t* w = find();
		while (!w && --blocks)
			w = find();
		const uint8_t* const scales = w ? file.Get(name + "scale", 2u, uint64_t{ blocks } * 2u * 256u * 4u) : nullptr;
		if (!w || !scales)
			return none(name + "weight");
		places[2u * c] = static_cast<uint32_t>(data.size());
		std::vector<int32_t> sums(conv.outputs);
		data.resize(data.size() + size_t{ conv.outputs } * conv.inputs * conv.taps);
		uint8_t* to = data.data() + places[2u * c];
		for (uint32_t n = 0; n < conv.outputs / 32u; ++n)
			for (uint32_t k = 0; k < inBlocks; ++k)
				for (uint32_t t = 0; t < conv.taps; ++t)
					for (uint32_t o = 0; o < 32u; ++o)
						for (uint32_t i = 0; i < 32u; ++i)
						{
							const uint32_t block = n * 2u + o / 16u;
							const uint8_t v = block < blocks ? w[(((size_t{ k } * conv.taps + t) * blocks + block) * 32u + i) * 16u + o % 16u] : uint8_t{ 0u };
							sums[n * 32u + o] += static_cast<int8_t>(v);
							*to++ = v;
						}
		places[2u * c + 1u] = static_cast<uint32_t>(data.size());
		for (uint32_t n = 0; n < conv.outputs / 32u; ++n)
		{
			for (uint32_t kind = 0; kind < 2u; ++kind) // scales, and what is added
				for (uint32_t o = 0; o < 32u; ++o)
				{
					const uint32_t block = n * 2u + o / 16u;
					Append(data, block < blocks ? FloatAt(scales, (size_t{ block } * 2u + kind) * 256u + o % 16u) : 0.0f);
				}
			for (uint32_t o = 0; o < 32u; ++o)
				Append(data, 128 * sums[n * 32u + o]);
		}
	}
	for (uint32_t i = 0; i < kResiduals; ++i)
	{
		const std::string name = std::string(kResidualOf[i]) + ".proj_conv.residual_scale";
		const uint8_t* const v = file.Get(name, 2u, 4u);
		if (!v)
			return none(name);
		residuals[i] = FloatAt(v, 0u);
	}
	// [inputs / 16][outputs / 16][16 inputs][16 outputs], and what is added [outputs / 16][16 rows, all the same][16]
	const uint8_t* const a = file.Get("embed.conv_a.weight", 1u, 2u * 4u * 256u * 2u);
	const uint8_t* const b = file.Get("embed.conv_b.weight", 1u, 4u * 2u * 256u * 2u);
	const uint8_t* const addedA = file.Get("embed.conv_a.bias", 2u, 4u * 256u * 4u);
	const uint8_t* const addedB = file.Get("embed.conv_b.bias", 2u, 2u * 256u * 4u);
	if (!a || !b || !addedA || !addedB)
		return none("embedding");
	// In blocks of 4 outputs x 4 inputs
	for (uint32_t m = 0; m < kBetween; m += 4u)
		for (uint32_t k = 0; k < kInputs; k += 4u)
			for (uint32_t o = m; o < m + 4u; ++o)
				for (uint32_t i = k; i < k + 4u; ++i)
					embed.push_back(i < kInputs ? HalfAt(a, ((i / 16u * 4u + o / 16u) * 16u + i % 16u) * 16u + o % 16u) : 0.0f);
	for (uint32_t m = 0; m < kBetween; m += 4u)
		for (uint32_t n = 0; n < kCodes; n += 4u)
			for (uint32_t o = n; o < n + 4u; ++o)
				for (uint32_t i = m; i < m + 4u; ++i)
					embed.push_back(HalfAt(b, ((i / 16u * 2u + o / 16u) * 16u + i % 16u) * 16u + o % 16u));
	for (uint32_t o = 0; o < kBetween; ++o)
		embed.push_back(FloatAt(addedA, o / 16u * 256u + o % 16u));
	for (uint32_t o = 0; o < kCodes; ++o)
		embed.push_back(FloatAt(addedB, o / 16u * 256u + o % 16u));
	const uint8_t* const most = file.Get("accum_scale", 2u, 4u);
	const uint8_t* const differs = file.Get("disocclusion_threshold", 2u, 4u);
	if (!most || !differs)
		return none("numbers for the picture before");
	accumulate = FloatAt(most, 0u);
	threshold = FloatAt(differs, 0u);
	return true;
}

bool Programs::Load(const std::filesystem::path& folder, std::string& why)
{
	const auto load = [&](const std::string& name, Bytes& to) {
		return ReadFile(folder / (name + ".dxil"), to) || (why = "there is no " + name + ".dxil", false);
	};
	for (uint32_t w = 0; w < kWaves; ++w)
		for (uint32_t k = 0; k < kKernels; ++k)
			if (!load(kKernelFile[k] + std::string(w == 0u ? "" : w == 1u ? "_32" : "_64"), kernel[w][k]))
				return false;
	for (uint32_t s = 0; s < kStages; ++s)
		if (!load(kStageFile[s], stage[s]))
			return false;
	return load("around", around);
}

// ---- Pipelines ------------------------------------------------------------------------------------------------------------------------------

bool Pipelines::Takes(ID3D12Device* device, uint32_t waves)
{
	D3D12_FEATURE_DATA_SHADER_MODEL model{ D3D_SHADER_MODEL_6_6 };
	HRESULT hr = device->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &model, sizeof(model));
	if (FAILED(hr)) // one that doesn't know of it
	{
		model.HighestShaderModel = D3D_SHADER_MODEL_6_4;
		hr = device->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &model, sizeof(model));
	}
	if (waves == 0u)
		return SUCCEEDED(hr) && model.HighestShaderModel >= D3D_SHADER_MODEL_6_4;
	D3D12_FEATURE_DATA_D3D12_OPTIONS1 lanes{};
	return SUCCEEDED(hr) && model.HighestShaderModel >= D3D_SHADER_MODEL_6_6 &&
		SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, &lanes, sizeof(lanes))) && lanes.WaveOps &&
		lanes.WaveLaneCountMin <= waves * 32u && lanes.WaveLaneCountMax >= waves * 32u;
}

namespace
{
bool Root(ID3D12Device* device, const D3D12_ROOT_PARAMETER* p, uint32_t count, ComPtr<ID3D12RootSignature>& to)
{
	const D3D12_ROOT_SIGNATURE_DESC desc{ count, p };
	ComPtr<ID3DBlob> blob, error;
	return SUCCEEDED(D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &error)) &&
		SUCCEEDED(device->CreateRootSignature(0u, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&to)));
}
bool State(ID3D12Device* device, ID3D12RootSignature* root, const Bytes& code, ComPtr<ID3D12PipelineState>& to)
{
	const D3D12_COMPUTE_PIPELINE_STATE_DESC c{ root, { code.data(), code.size() } };
	return SUCCEEDED(device->CreateComputePipelineState(&c, IID_PPV_ARGS(&to)));
}
} // namespace

bool Pipelines::Make(ID3D12Device* device, const Programs& programs, std::string& why)
{
	if (!Takes(device, 0u))
		return why = "it needs Shader Model 6.4: a newer driver, or a newer card", false;
	D3D12_ROOT_PARAMETER p[5]{};
	p[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
	p[0].Constants = { 0u, 0u, sizeof(Network::Constants) / 4u };
	p[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
	for (uint32_t i = 0; i < 3u; ++i)
	{
		p[2u + i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
		p[2u + i].Descriptor = { i, 0u };
	}
	const D3D12_DESCRIPTOR_RANGE ranges[2] = {
		{ D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 9u, 0u, 0u, 0u },
		{ D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 6u, 0u, 0u, 9u },
	};
	D3D12_ROOT_PARAMETER q[5]{};
	q[0].ParameterType = q[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
	q[0].Constants = { 0u, 0u, kFrameConstants };
	q[1].Constants = { 1u, 0u, 6u };
	q[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
	q[2].Descriptor = { 2u, 0u };
	q[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
	q[3].Descriptor = { 8u, 0u };
	q[4].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
	q[4].DescriptorTable = { 2u, ranges };
	if (!Root(device, p, 5u, net) || !Root(device, q, 5u, frame))
		return why = "a root signature can't be made", false;
	if (!State(device, net.Get(), programs.around, around))
		return why = "the driver doesn't take around.dxil", false;
	for (uint32_t s = 0; s < kStages; ++s)
		if (!State(device, frame.Get(), programs.stage[s], stage[s]))
			return why = std::string("the driver doesn't take ") + kStageFile[s] + ".dxil", false;
	uint32_t kinds = 1u;
	for (uint32_t w = 1u; w < kWaves; ++w)
		if (Takes(device, w))
			kinds |= 1u << w;
	// With one width of waves only there is nothing to pick
	D3D12_FEATURE_DATA_D3D12_OPTIONS1 lanes{};
	if (SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, &lanes, sizeof(lanes))) && lanes.WaveLaneCountMin == lanes.WaveLaneCountMax)
		kinds = 1u;
	wanted.store(kinds, std::memory_order_release);
	return true;
}

bool Pipelines::MakeKernels(ID3D12Device* device, const Programs& programs, uint32_t waves, std::string& why)
{
	for (uint32_t k = 0; k < kKernels; ++k)
		if (!State(device, net.Get(), programs.kernel[waves][k], kernel[waves][k]))
		{
			wanted.fetch_and(~(1u << waves), std::memory_order_acq_rel);
			return why = std::string("the driver doesn't take ") + kKernelFile[k] + ".dxil, " + WavesName(waves), false;
		}
	ready.fetch_or(1u << waves, std::memory_order_acq_rel);
	return true;
}

// ---- The network ----------------------------------------------------------------------------------------------------------------------------

Network::Network(const Weights& w, uint32_t width, uint32_t height)
{
	const auto make = [&](uint32_t wide, uint32_t high, uint32_t channels, uint32_t bytesPerPixel = 0u) {
		Tensor t{ wide, high, channels / 32u };
		t.bytes = bytesPerPixel ? uint64_t{ wide } * high * bytesPerPixel : (uint64_t{ wide } + 2u) * (high + 2u) * t.blocks * 32u;
		t.first = t.last = static_cast<uint32_t>(steps.size()); // the step that is added next
		tensors.push_back(t);
		return static_cast<uint32_t>(tensors.size() - 1u);
	};
	const auto add = [&](const std::string& name, Kernel kernel, uint32_t from, uint32_t other, uint32_t to, uint32_t wide, uint32_t high, uint32_t z, const std::string& first = {},
						 const std::string& second = {}, float residual = 0.0f) {
		Step s{ name, kernel, { wide, high, tensors[from].blocks, tensors[to].blocks, 0u, 0u, 0u, residual }, from, other, to, 0u, { (wide + 7u) / 8u, (high + 7u) / 8u, z }, 0.0 };
		const auto count = [&](uint32_t i) { return static_cast<double>(kConv3x3[i].outputs) * kConv3x3[i].inputs * kConv3x3[i].taps * wide * high * 1e-6; };
		if (!first.empty())
		{
			const uint32_t i = ConvIndex(first);
			s.weights = w.places[i * 2u];
			s.constants.firstTable = w.places[i * 2u + 1u] - w.places[i * 2u];
			s.work += count(i);
			if (!second.empty())
			{
				const uint32_t j = ConvIndex(second);
				s.constants.second = w.places[j * 2u] - w.places[i * 2u];
				s.constants.secondTable = w.places[j * 2u + 1u] - w.places[i * 2u];
				s.work += count(j);
			}
		}
		const uint32_t now = static_cast<uint32_t>(steps.size());
		tensors[from].last = now;
		tensors[other].last = now;
		steps.push_back(std::move(s));
	};
	const auto conv = [&](const std::string& block, uint32_t from) {
		const std::string name = block + ".spat";
		const uint32_t outputs = kConv3x3[ConvIndex(name)].outputs, wide = tensors[from].width, high = tensors[from].height, to = make(wide, high, outputs);
		add(name, kConv, from, from, to, wide, high, outputs / 32u, name);
		around.resize(tensors.size());
		around[from] = true;
		return to;
	};
	const auto mlp = [&](const std::string& block, uint32_t from, bool pool) {
		const uint32_t channels = tensors[from].blocks * 32u, wide = tensors[from].width, high = tensors[from].height;
		const uint32_t to = pool ? make(wide / 2u, high / 2u, channels) : make(wide, high, channels);
		float residual = 0.0f;
		for (uint32_t i = 0; i < kResiduals; ++i)
			if (block == kResidualOf[i])
				residual = w.residuals[i];
		add(block + ".mlp", channels == 96u ? pool ? kMlp96Pool : kMlp96 : pool ? kMlp128Pool : kMlp128, from, from, to, wide, high, 1u, block + ".expd", block + ".proj", residual);
		return to;
	};
	const auto head = [&](const std::string& block, uint32_t from, uint32_t level) {
		const uint32_t wide = tensors[from].width, high = tensors[from].height;
		features[level] = make(wide * 2u, high * 2u, 32u, 16u);
		add(block + ".fe", kHead, from, from, features[level], wide, high, 1u, block + ".fe");
	};

	embed = make(width, height, 128u);
	uint32_t skips[4]{}, up = embed;
	for (uint32_t i = 0; i < 4u; ++i)
	{
		const std::string block = "enc" + std::to_string(i);
		skips[i] = up;
		up = mlp(block, conv(block, up), true);
	}
	up = conv("enc4b", conv("enc4a", up));
	head("enc4b", up, 4u);
	for (uint32_t level = 4u; level-- > 0u;)
	{
		const std::string block = "dec" + std::to_string(level);
		const uint32_t skip = skips[level], wide = tensors[skip].width, high = tensors[skip].height;
		const uint32_t sum = make(wide, high, tensors[skip].blocks * 32u);
		add(block + ".add", kAdd, up, skip, sum, wide, high, tensors[skip].blocks);
		const uint32_t spat = conv(block, sum);
		if (level)
		{
			up = mlp(block, spat, false);
			head(block, up, level);
			continue;
		}
		features[0] = make(wide * 2u, high * 2u, 32u, 32u);
		add("dec0.last", kLast, spat, spat, features[0], wide, high, 1u, "dec0.expd", "dec0.fe");
	}
	around.resize(tensors.size());
	for (const uint32_t f : features)
		tensors[f].last = static_cast<uint32_t>(steps.size()); // read when the network is done

	// Each in the first gap between those that are needed at the same time
	for (size_t i = 0; i < tensors.size(); ++i)
	{
		Tensor& t = tensors[i];
		for (bool moved = true; moved;)
		{
			moved = false;
			for (size_t j = 0; j < i; ++j)
			{
				const Tensor& u = tensors[j];
				if (u.first <= t.last && t.first <= u.last && u.at < t.at + t.bytes && t.at < u.at + u.bytes)
				{
					t.at = (u.at + u.bytes + 255u) & ~uint64_t{ 255u };
					moved = true;
				}
			}
		}
		memory = (std::max)(memory, t.at + t.bytes);
	}
	memory = (memory + 255u) & ~uint64_t{ 255u };
}

void Network::Record(ID3D12GraphicsCommandList* list, const Pipelines& pipelines, uint32_t waves, ID3D12Resource* scratch, ID3D12Resource* weights,
	const std::function<void()>& after) const
{
	const D3D12_GPU_VIRTUAL_ADDRESS base = scratch->GetGPUVirtualAddress(), from = weights->GetGPUVirtualAddress();
	D3D12_RESOURCE_BARRIER written{};
	written.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
	written.UAV.pResource = scratch;
	const auto run = [&](ID3D12PipelineState* pipeline, const Constants& c, uint32_t source, uint32_t other, uint32_t result, uint64_t at, const uint32_t (&groups)[3]) {
		list->SetPipelineState(pipeline);
		list->SetComputeRoot32BitConstants(0u, sizeof(c) / 4u, &c, 0u);
		list->SetComputeRootShaderResourceView(1u, from + at);
		list->SetComputeRootUnorderedAccessView(2u, base + tensors[result].at);
		list->SetComputeRootUnorderedAccessView(3u, base + tensors[source].at);
		list->SetComputeRootUnorderedAccessView(4u, base + tensors[other].at);
		list->Dispatch(groups[0], groups[1], groups[2]);
	};
	const auto edge = [&](uint32_t t) {
		if (!around[t])
			return;
		const Tensor& of = tensors[t];
		run(pipelines.around.Get(), { of.width, of.height, of.blocks, of.blocks }, t, t, t, 0u, { (2u * (of.width + of.height + 4u) + 63u) / 64u, of.blocks, 1u });
	};
	list->SetComputeRootSignature(pipelines.net.Get());
	edge(embed);
	list->ResourceBarrier(1u, &written);
	for (const Step& s : steps)
	{
		run(pipelines.kernel[waves][s.kernel].Get(), s.constants, s.source, s.other, s.result, s.weights, s.groups);
		edge(s.result); // beside what the kernel writes
		list->ResourceBarrier(1u, &written);
		if (after)
			after();
	}
}

// ---- The whole filter -----------------------------------------------------------------------------------------------------------------------

namespace
{
ComPtr<ID3D12Resource> Buffer(ID3D12Device* device, uint64_t bytes, D3D12_HEAP_TYPE heap, D3D12_RESOURCE_STATES state, bool writable = false)
{
	const D3D12_HEAP_PROPERTIES h{ heap };
	const D3D12_RESOURCE_DESC d{ D3D12_RESOURCE_DIMENSION_BUFFER, 0u, bytes, 1u, 1u, 1u, DXGI_FORMAT_UNKNOWN, { 1u, 0u }, D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
		writable ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE };
	ComPtr<ID3D12Resource> r;
	return SUCCEEDED(device->CreateCommittedResource(&h, D3D12_HEAP_FLAG_NONE, &d, state, nullptr, IID_PPV_ARGS(&r))) ? r : nullptr;
}
uint64_t Allocated(ID3D12Device* device, ID3D12Resource* r)
{
	const D3D12_RESOURCE_DESC d = r->GetDesc();
	return device->GetResourceAllocationInfo(0u, 1u, &d).SizeInBytes;
}
// The game's output may be written once more, or read as it is
void Written(ID3D12GraphicsCommandList* list, ID3D12Resource* out)
{
	D3D12_RESOURCE_BARRIER b{};
	b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
	b.UAV.pResource = out;
	list->ResourceBarrier(1u, &b);
}
// The transfer function that the network sees light through (Open Image Denoise's core/color.h), for what is bright
double Transfer(double y) noexcept { return 1.92653254e-01 * std::log(y + 6.26026094e-03) + 9.98620152e-01; }
} // namespace

// width, height: the most that is drawn
bool Filter::Put(uint32_t i, uint32_t width, uint32_t height)
{
	D3D12_RESOURCE_DESC d{};
	d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
	d.DepthOrArraySize = d.MipLevels = 1u;
	d.SampleDesc.Count = 1u;
	d.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
	d.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
	d.Width = width;
	d.Height = height;
	if (i == TakenDiffuse || i == TakenSpecular)
		d.Format = DXGI_FORMAT_R10G10B10A2_UNORM;
	else if (i == TakenDepth || i == DepthA || i == DepthB || i == Bins || i == Exposure)
		d.Format = DXGI_FORMAT_R32_FLOAT;
	if (i == Bins)
	{
		d.Width = (width + 15u) / 16u;
		d.Height = (height + 15u) / 16u;
	}
	else if (i == Exposure)
		d.Width = d.Height = 1u;
	else if (i >= Warped && i <= Hidden)
	{
		d.Width = outWidth;
		d.Height = outHeight;
	}
	else if (i >= Level0)
	{
		const uint32_t level = i >= Filtered1 ? i - Filtered1 + 1u : i - Level0;
		d.Width = paddedWidth >> level;
		d.Height = paddedHeight >> level;
	}
	const D3D12_HEAP_PROPERTIES hp{ D3D12_HEAP_TYPE_DEFAULT };
	state[i] = kRead;
	if (FAILED(device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, kRead, nullptr, IID_PPV_ARGS(&texture[i]))))
		return false;
	texture[i]->SetName(L"dlssg-to-xefg own ray reconstruction");
	memory += Allocated(device.Get(), texture[i].Get());
	return true;
}

bool Filter::Grow(ID3D12GraphicsCommandList* list, uint32_t width, uint32_t height, std::vector<ComPtr<ID3D12Resource>>& old, std::string& why)
{
	const Texture depth = pictures & 1u ? DepthB : DepthA; // that Run reads next
	To(list, { depth }, D3D12_RESOURCE_STATE_COPY_SOURCE);
	const ComPtr<ID3D12Resource> from = texture[depth];
	for (uint32_t i = 0; i < kTextures; ++i)
	{
		if (!Drawn(i))
			continue;
		memory -= Allocated(device.Get(), texture[i].Get());
		old.push_back(std::move(texture[i]));
		if (!Put(i, width, height))
			return why = "out of video memory", false;
	}
	To(list, { depth }, D3D12_RESOURCE_STATE_COPY_DEST);
	const D3D12_TEXTURE_COPY_LOCATION source{ from.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX }, target{ texture[depth].Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX };
	list->CopyTextureRegion(&target, 0u, 0u, 0u, &source, nullptr);
	To(list, { depth }, kRead);
	return true;
}

bool Filter::Make(ID3D12Device* on, const Weights& w, uint32_t width, uint32_t height, uint32_t wide, uint32_t high, std::string& why)
{
	device = on;
	outWidth = wide;
	outHeight = high;
	paddedWidth = (std::max)((wide + 31u) / 32u * 32u, 64u);
	paddedHeight = (high + 31u) / 32u * 32u;
	accumulate = w.accumulate;
	threshold = w.threshold;
	network = std::make_unique<Network>(w, paddedWidth / 2u, paddedHeight / 2u);

	for (uint32_t i = 0; i < kTextures; ++i)
		if (!Put(i, width, height))
			return why = "out of video memory", false;
	dataBytes = (w.data.size() + 255u) & ~size_t{ 255u };
	const uint64_t embedBytes = (w.embed.size() * sizeof(float) + 255u) & ~uint64_t{ 255u };
	scratch = Buffer(device.Get(), network->Memory(), D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, true);
	// All that the shaders read again and again is in video memory: without Resizable BAR an upload heap is on the other side of the PCIe bus
	weights = Buffer(device.Get(), dataBytes + embedBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
	upload = Buffer(device.Get(), dataBytes + embedBytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
	counted = Buffer(device.Get(), kSlots * 2u * sizeof(uint64_t), D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
	const D3D12_QUERY_HEAP_DESC qd{ D3D12_QUERY_HEAP_TYPE_TIMESTAMP, kSlots * 2u, 0u };
	const D3D12_DESCRIPTOR_HEAP_DESC hd{ D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, kSlots * kPasses * (kReads + kWrites), D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0u };
	if (!scratch || !weights || !upload || !counted || FAILED(device->CreateQueryHeap(&qd, IID_PPV_ARGS(&times))) || FAILED(device->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&heap))))
		return why = "out of video memory", false;
	descriptor = device->GetDescriptorHandleIncrementSize(hd.Type);
	scratch->SetName(L"dlssg-to-xefg own ray reconstruction, network");
	memory += Allocated(device.Get(), scratch.Get()) + Allocated(device.Get(), weights.Get());
	const D3D12_RANGE none{};
	void* mapped = nullptr;
	if (FAILED(upload->Map(0u, &none, &mapped)))
		return why = "out of memory", false;
	std::memcpy(mapped, w.data.data(), w.data.size());
	std::memcpy(static_cast<uint8_t*>(mapped) + dataBytes, w.embed.data(), w.embed.size() * sizeof(float));
	upload->Unmap(0u, nullptr);
	if (FAILED(counted->Map(0u, nullptr, reinterpret_cast<void**>(const_cast<uint64_t**>(&ticks)))))
		return why = "out of memory", false;
	const D3D12_COMMAND_QUEUE_DESC cq{ D3D12_COMMAND_LIST_TYPE_DIRECT };
	ComPtr<ID3D12CommandQueue> queue; // only to ask it how fast its clock is
	if (SUCCEEDED(device->CreateCommandQueue(&cq, IID_PPV_ARGS(&queue))))
		(void)queue->GetTimestampFrequency(&frequency);
	return true;
}

void Filter::To(ID3D12GraphicsCommandList* list, std::initializer_list<Texture> which, D3D12_RESOURCE_STATES to)
{
	D3D12_RESOURCE_BARRIER b[kTextures]{};
	uint32_t n = 0u;
	for (const Texture t : which)
		if (state[t] != to)
		{
			b[n++].Transition = { texture[t].Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, state[t], to };
			state[t] = to;
		}
	if (n)
		list->ResourceBarrier(n, b);
}

void Filter::Rest(ID3D12GraphicsCommandList* list)
{
	D3D12_RESOURCE_BARRIER b[kTextures]{};
	uint32_t n = 0u;
	for (uint32_t t = 0; t < kTextures; ++t)
		if (state[t] != kRead)
		{
			b[n++].Transition = { texture[t].Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, state[t], kRead };
			state[t] = kRead;
		}
	if (n)
		list->ResourceBarrier(n, b);
}

void Filter::Begin(ID3D12GraphicsCommandList* list, const Pipelines& pipelines, const void* constants, uint32_t bytes) const
{
	ID3D12DescriptorHeap* const heaps[] = { heap.Get() };
	list->SetDescriptorHeaps(1u, heaps);
	list->SetComputeRootSignature(pipelines.frame.Get());
	list->SetComputeRoot32BitConstants(0u, bytes / 4u, constants, 0u);
	list->SetComputeRootUnorderedAccessView(3u, scratch->GetGPUVirtualAddress());
}

void Filter::Go(ID3D12GraphicsCommandList* list, const Pipelines& pipelines, Stage stage, std::initializer_list<View> reads, std::initializer_list<View> writes, uint32_t width,
	uint32_t height, uint64_t codes, const Pass& pass)
{
	const uint64_t at = uint64_t{ table++ % (kSlots * kPasses) } * (kReads + kWrites) * descriptor;
	D3D12_CPU_DESCRIPTOR_HANDLE cpu = heap->GetCPUDescriptorHandleForHeapStart();
	cpu.ptr += static_cast<SIZE_T>(at);
	for (uint32_t i = 0; i < kReads + kWrites; ++i, cpu.ptr += descriptor)
	{
		const auto& from = i < kReads ? reads : writes;
		const uint32_t j = i < kReads ? i : i - kReads;
		View v = j < from.size() ? from.begin()[j] : View{};
		if (v.as == DXGI_FORMAT_UNKNOWN)
			v.as = v.of ? v.of->GetDesc().Format : DXGI_FORMAT_R16G16B16A16_FLOAT;
		if (i < kReads)
		{
			D3D12_SHADER_RESOURCE_VIEW_DESC s{ v.as, D3D12_SRV_DIMENSION_TEXTURE2D, D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING };
			s.Texture2D.MipLevels = 1u;
			device->CreateShaderResourceView(v.of, &s, cpu); // of none: all 0
			continue;
		}
		const D3D12_UNORDERED_ACCESS_VIEW_DESC u{ v.as, D3D12_UAV_DIMENSION_TEXTURE2D };
		device->CreateUnorderedAccessView(v.of, nullptr, &u, cpu);
	}
	D3D12_GPU_DESCRIPTOR_HANDLE gpu = heap->GetGPUDescriptorHandleForHeapStart();
	gpu.ptr += at;
	list->SetPipelineState(pipelines.stage[stage].Get());
	list->SetComputeRoot32BitConstants(1u, sizeof(pass) / 4u, &pass, 0u);
	if (codes)
		list->SetComputeRootUnorderedAccessView(3u, codes);
	list->SetComputeRootDescriptorTable(4u, gpu);
	list->Dispatch(stage == kExpose ? 1u : (width + 7u) / 8u, stage == kExpose ? 1u : (height + 7u) / 8u, 1u);
}

Filter::Shared Filter::Start(const Frame& f) const
{
	Shared c{};
	const uint32_t in[2] = { f.width, f.height }, out[2] = { outWidth, outHeight }, corner[2] = { f.out.x, f.out.y };
	const bool first = f.reset || !started;
	c.padded[0] = static_cast<int32_t>(paddedWidth);
	c.padded[1] = static_cast<int32_t>(paddedHeight);
	for (int i = 0; i < 2; ++i)
	{
		c.inSize[i] = static_cast<int32_t>(in[i]);
		c.outSize[i] = static_cast<int32_t>(out[i]);
		c.wasSize[i] = static_cast<int32_t>(first ? in[i] : before[i]);
		c.inverse[i] = static_cast<float>(in[i]) / static_cast<float>(out[i]);
		c.upscale[i] = 1.0f / c.inverse[i];
		c.jitter[i] = std::isfinite(f.jitter[i]) ? std::clamp(f.jitter[i], -0.5f, 0.5f) : 0.0f;
		c.jitterDelta[i] = (first ? 0.0f : jitterBefore[i]) - c.jitter[i];
		c.bins[i] = static_cast<int32_t>((in[i] + 15u) / 16u);
		c.outBase[i] = static_cast<int32_t>(corner[i]);
	}
	c.motionScale = first ? 0.0f : 1.0f;
	c.threshold = first ? 0.0f : threshold;
	c.accumulate = first ? 0.0f : accumulate;
	c.normScale = static_cast<float>(1.0 / static_cast<double>(static_cast<float>(Transfer(65504.0))));
	c.exposed = !first && exposed ? 1u : 0u;
	c.outScale = f.scale;
	return c;
}

void Filter::Take(ID3D12GraphicsCommandList* list, const Pipelines& pipelines, const Game& g)
{
	struct // KpuFrame.hlsl's cbuffer Game
	{
		float clipToView[16], previousDepth[4];
		int32_t inSize[2], motionSize[2];
		float motionScale[2], motionOffset[2], exposure, side;
		uint32_t flags, base[7];
	} c{};
	static_assert(sizeof(c) == 38u * 4u);
	std::copy(std::begin(g.clipToView), std::end(g.clipToView), c.clipToView);
	std::copy(std::begin(g.previousDepth), std::end(g.previousDepth), c.previousDepth);
	c.inSize[0] = static_cast<int32_t>(g.width);
	c.inSize[1] = static_cast<int32_t>(g.height);
	c.motionSize[0] = static_cast<int32_t>(g.motionWidth);
	c.motionSize[1] = static_cast<int32_t>(g.motionHeight);
	for (int i = 0; i < 2; ++i)
	{
		c.motionScale[i] = g.motionScale[i];
		c.motionOffset[i] = g.motionOffset[i];
	}
	c.exposure = g.exposure > 0.0f && std::isfinite(g.exposure) ? g.exposure : 1.0f;
	c.side = g.side;
	c.flags = (g.hardwareDepth ? 1u : 0u) | (g.inverted ? 2u : 0u) | (g.camera ? 4u : 0u) | (g.normalsUnorm ? 8u : 0u) | (g.roughnessInNormals ? 16u : 0u) | (g.roughness.of ? 32u : 0u);
	const Part* const parts[7] = { &g.color, &g.depth, &g.motion, &g.normals, &g.roughness, &g.diffuse, &g.specular };
	for (uint32_t i = 0; i < 7u; ++i)
		c.base[i] = (parts[i]->x & 0xFFFFu) | parts[i]->y << 16;
	Begin(list, pipelines, &c, sizeof(c));
	To(list, { TakenColor, TakenDiffuse, TakenSpecular, TakenNormal, TakenDepth, TakenMotion }, kWrite);
	const auto view = [](const Part& p) { return View{ p.of, p.as }; };
	Go(list, pipelines, kTake, { view(g.color), view(g.depth), view(g.motion), view(g.normals), view(g.roughness), view(g.diffuse), view(g.specular) },
		{ Own(TakenColor), Own(TakenDiffuse), Own(TakenSpecular), Own(TakenNormal), Own(TakenDepth), Own(TakenMotion) }, g.width, g.height);
	Rest(list);
}

void Filter::Plain(ID3D12GraphicsCommandList* list, const Pipelines& pipelines, const Frame& f)
{
	const Shared c = Start(f);
	Begin(list, pipelines, &c, sizeof(c));
	Go(list, pipelines, kPlain, { f.taken ? View{ f.taken->color } : Own(TakenColor) }, { { f.out.of, f.out.as } }, outWidth, outHeight);
	Written(list, f.out.of);
	started = false;
}

uint32_t Filter::Pick(const Pipelines& pipelines, int asked) const
{
	const uint32_t ready = pipelines.ready.load(std::memory_order_acquire);
	if (asked >= 0 && ready >> asked & 1u)
		return static_cast<uint32_t>(asked);
	if (chosen >= 0 && ready >> chosen & 1u)
		return static_cast<uint32_t>(chosen);
	uint32_t kinds[kWaves]{}, n = 0u;
	for (uint32_t w = 0; w < kWaves; ++w)
		if (ready >> w & 1u)
			kinds[n++] = w;
	return n ? kinds[pictures % n] : 0u;
}

// How long a picture took that the graphics card is done with, and what that says of the waves
void Filter::Look(uint32_t slot, const Pipelines& pipelines)
{
	if (pictures < kSlots || !ticks || !frequency)
		return;
	const uint64_t from = ticks[slot * 2u], to = ticks[slot * 2u + 1u];
	if (to <= from)
		return;
	const float now = static_cast<float>(static_cast<double>(to - from) * 1e3 / static_cast<double>(frequency));
	ms = ms > 0.0f ? ms + (now - ms) * 0.1f : now;
	if (chosen >= 0)
		return;
	constexpr size_t kEnough = 15u;
	const uint32_t wanted = pipelines.wanted.load(std::memory_order_acquire);
	if (used[slot] >= 0 && took[used[slot]].size() < kEnough)
		took[used[slot]].push_back(to - from);
	int best = -1;
	uint64_t least = 0u;
	for (uint32_t w = 0; w < kWaves; ++w)
	{
		if (!(wanted >> w & 1u))
			continue;
		if (took[w].size() < kEnough)
			return;
		std::vector<uint64_t> v = took[w];
		std::nth_element(v.begin(), v.begin() + kEnough / 2u, v.end());
		tried[w] = static_cast<float>(static_cast<double>(v[kEnough / 2u]) * 1e3 / static_cast<double>(frequency));
		if (best < 0 || v[kEnough / 2u] < least)
		{
			best = static_cast<int>(w);
			least = v[kEnough / 2u];
		}
	}
	chosen = best;
	ms = 0.0f;
}

void Filter::Run(ID3D12GraphicsCommandList* list, const Pipelines& pipelines, const Frame& f)
{
	const uint32_t slot = static_cast<uint32_t>(pictures % kSlots);
	Look(slot, pipelines);
	const uint32_t waves = Pick(pipelines, f.waves);
	used[slot] = f.waves < 0 ? static_cast<int>(waves) : -1;
	if (pictures == 0u)
	{
		list->CopyBufferRegion(weights.Get(), 0u, upload.Get(), 0u, upload->GetDesc().Width);
		D3D12_RESOURCE_BARRIER b{};
		b.Transition = { weights.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COPY_DEST, kRead | D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER };
		list->ResourceBarrier(1u, &b);
	}
	else if (pictures == kSlots)
		upload.Reset();
	list->EndQuery(times.Get(), D3D12_QUERY_TYPE_TIMESTAMP, slot * 2u);

	const Taken own{ texture[TakenColor].Get(), texture[TakenDiffuse].Get(), texture[TakenSpecular].Get(), texture[TakenNormal].Get(), texture[TakenDepth].Get(), texture[TakenMotion].Get() };
	const Taken& t = f.taken ? *f.taken : own;
	const Shared c = Start(f);
	const Texture depthBefore = pictures & 1u ? DepthB : DepthA, depthNow = pictures & 1u ? DepthA : DepthB;
	const D3D12_GPU_VIRTUAL_ADDRESS base = scratch->GetGPUVirtualAddress();
	const auto features = [&](uint32_t level) { return base + network->tensors[network->features[level]].at; };

	Begin(list, pipelines, &c, sizeof(c));
	list->SetComputeRootConstantBufferView(2u, weights->GetGPUVirtualAddress() + dataBytes);
	To(list, { Bins, Guide, depthNow }, kWrite);
	Go(list, pipelines, kBins, { { t.color } }, { Own(Bins) }, static_cast<uint32_t>(c.bins[0]), static_cast<uint32_t>(c.bins[1]));
	Go(list, pipelines, kGuide, { { t.depth }, { t.motion }, Own(depthBefore) }, { Own(Guide), Own(depthNow) }, f.width, f.height);
	To(list, { Bins }, kRead);
	To(list, { Exposure }, kWrite);
	Go(list, pipelines, kExpose, { Own(Bins) }, { Own(Exposure) }, 1u, 1u);
	To(list, { Exposure, Guide, History, Hidden }, kRead);
	To(list, { Warped, WarpedHidden }, kWrite);
	Go(list, pipelines, kEmbed, { { t.color }, { t.diffuse }, { t.specular }, { t.normal }, { t.motion }, Own(Guide), Own(History), Own(Hidden), Own(Exposure) },
		{ Own(Warped), Own(WarpedHidden) }, paddedWidth / 2u, paddedHeight / 2u, base + network->tensors[network->embed].at);

	network->Record(list, pipelines, waves, scratch.Get(), weights.Get());

	Begin(list, pipelines, &c, sizeof(c));
	const auto level = [](Texture first, uint32_t i) { return static_cast<Texture>(first + i); };
	const auto pass = [&](uint32_t to, uint32_t from, uint32_t offset) {
		return Pass{ { static_cast<int32_t>(paddedWidth >> to), static_cast<int32_t>(paddedHeight >> to) }, { static_cast<int32_t>(paddedWidth >> from), static_cast<int32_t>(paddedHeight >> from) },
			offset, to == 0u ? 32u : 16u };
	};
	To(list, { Warped, WarpedHidden }, kRead);
	To(list, { Level0, Hidden }, kWrite);
	Go(list, pipelines, kColor, { { t.color }, Own(Warped), Own(WarpedHidden) }, { Own(Level0), Own(Hidden) }, paddedWidth, paddedHeight, features(0u), pass(0u, 0u, 16u));
	for (uint32_t i = 1u; i <= 4u; ++i)
	{
		To(list, { level(Level0, i - 1u) }, kRead);
		To(list, { level(Level0, i) }, kWrite);
		Go(list, pipelines, kShrink, { Own(level(Level0, i - 1u)) }, { Own(level(Level0, i)) }, paddedWidth >> i, paddedHeight >> i, 0u, pass(i, i - 1u, 0u));
	}
	To(list, { Level4 }, kRead);
	To(list, { Filtered4 }, kWrite);
	Go(list, pipelines, kCoarsest, { Own(Level4) }, { Own(Filtered4) }, paddedWidth >> 4, paddedHeight >> 4, features(4u), pass(4u, 4u, 0u));
	for (uint32_t i = 3u; i >= 1u; --i)
	{
		To(list, { level(Filtered1, i) }, kRead);
		To(list, { level(Filtered1, i - 1u) }, kWrite);
		Go(list, pipelines, kBlend, { Own(level(Level0, i)), Own(level(Filtered1, i)) }, { Own(level(Filtered1, i - 1u)) }, paddedWidth >> i, paddedHeight >> i, features(i), pass(i, i + 1u, 0u));
	}
	To(list, { Filtered1 }, kRead);
	To(list, { History }, kWrite);
	Go(list, pipelines, kOutput, { Own(Level0), Own(Filtered1), { t.color } }, { Own(History), { f.out.of, f.out.as } }, outWidth, outHeight, features(0u), pass(0u, 1u, 0u));
	Rest(list);
	Written(list, f.out.of);

	list->EndQuery(times.Get(), D3D12_QUERY_TYPE_TIMESTAMP, slot * 2u + 1u);
	list->ResolveQueryData(times.Get(), D3D12_QUERY_TYPE_TIMESTAMP, slot * 2u, 2u, counted.Get(), slot * 2u * sizeof(uint64_t));
	started = exposed = true;
	before[0] = f.width;
	before[1] = f.height;
	jitterBefore[0] = c.jitter[0];
	jitterBefore[1] = c.jitter[1];
	++pictures;
}
} // namespace kpu
