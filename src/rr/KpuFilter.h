#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// The temporal viewport filter of Open Image Denoise 3.0 on Direct3D 12: one noisy picture and what goes with it in, a clean one in the output's size
// out. Its shaders are KpuNet.hlsl and KpuFrame.hlsl, after vk_oidn's port (Apache-2.0); how they are put together here is this mod's own. It needs no
// matrix cores, only 4 x 8-bit dot products (Shader Model 6.4). Nothing in here knows of NGX or of the mod, so that tests/own_rr has all of it.

#include <Windows.h>
#include <d3d12.h>
#include <wrl/client.h>

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <initializer_list>
#include <memory>
#include <string>
#include <vector>

namespace kpu
{
using Bytes = std::vector<uint8_t>;

enum Kernel : uint32_t { kConv, kMlp96Pool, kMlp128Pool, kMlp96, kMlp128, kLast, kHead, kAdd, kKernels };
enum Stage : uint32_t { kBins, kExpose, kGuide, kEmbed, kColor, kShrink, kCoarsest, kBlend, kOutput, kTake, kPlain, kStages };
// The network's kernels are there three times: in waves as the driver picks them, of 32 and of 64. All give the same, but not as fast
inline constexpr uint32_t kWaves = 3u;
inline const char* WavesName(uint32_t waves) noexcept { return waves == 0u ? "waves as the driver picks" : waves == 1u ? "waves of 32" : "waves of 64"; }

// The convolutions in the order that KpuNet.hlsl's weights are in
struct Conv
{
	const char* name;
	uint32_t outputs, inputs, taps;
};
inline constexpr uint32_t kConvs = 30u, kResiduals = 7u;
extern const Conv kConv3x3[kConvs];
extern const char* const kResidualOf[kResiduals];

struct Weights
{
	Bytes data;
	uint32_t places[2u * kConvs]{}; // of each convolution's weights, and of its scales
	float residuals[kResiduals]{};
	std::vector<float> embed;       // KpuFrame.hlsl's cbuffer Weights
	float accumulate = 0.0f, threshold = 0.0f;

	bool Read(const Bytes& packed, std::string& why); // a file of vk_oidn's, .vkoidnw
};

struct Programs
{
	Bytes kernel[kWaves][kKernels], around, stage[kStages];
	bool Load(const std::filesystem::path& folder, std::string& why); // what tools/BuildOwnRr.ps1 made
};
bool ReadFile(const std::filesystem::path& path, Bytes& to);

// For all pictures on a device. The network's kernels take the driver a while, so another thread may be at them
struct Pipelines
{
	Microsoft::WRL::ComPtr<ID3D12RootSignature> net, frame;
	Microsoft::WRL::ComPtr<ID3D12PipelineState> kernel[kWaves][kKernels], around, stage[kStages];
	std::atomic<uint32_t> ready{ 0u }, wanted{ 1u }; // a bit for each kind of waves: what is made, and what is going to be

	bool Make(ID3D12Device* device, const Programs& programs, std::string& why); // all but the kernels
	static bool Takes(ID3D12Device* device, uint32_t waves);
	bool MakeKernels(ID3D12Device* device, const Programs& programs, uint32_t waves, std::string& why);
};

// The integer network alone. All that goes from kernel to kernel lies in one buffer, and what isn't needed any more makes room
class Network
{
public:
	struct Tensor
	{
		uint32_t width = 0u, height = 0u, blocks = 0u;
		uint64_t bytes = 0u, at = 0u;
		uint32_t first = 0u, last = 0u; // the steps between which it is needed
	};
	struct Constants
	{
		uint32_t width, height, inBlocks, outBlocks, firstTable, second, secondTable;
		float residual;
	};
	struct Step
	{
		std::string name;
		Kernel kernel;
		Constants constants;
		uint32_t source, other, result; // tensors
		uint64_t weights;
		uint32_t groups[3];
		double work; // multiplications, in millions
	};

	// width, height: half of the output's, up to a multiple of 16
	Network(const Weights& weights, uint32_t width, uint32_t height);
	uint64_t Memory() const noexcept { return memory; }
	// The embedding is in the scratch buffer already. after: is called behind each step
	void Record(ID3D12GraphicsCommandList* list, const Pipelines& pipelines, uint32_t waves, ID3D12Resource* scratch, ID3D12Resource* weights,
		const std::function<void()>& after = {}) const;

	std::vector<Tensor> tensors;
	std::vector<Step> steps;
	uint32_t embed = 0u, features[5]{};

private:
	uint64_t memory = 0u;
	std::vector<bool> around; // the tensors whose neighbours outside the picture are read
};

class Filter
{
public:
	struct Part
	{
		ID3D12Resource* of = nullptr;
		DXGI_FORMAT as = DXGI_FORMAT_UNKNOWN;
		uint32_t x = 0u, y = 0u; // where its part begins
	};
	// What a game gives. All of it can be read by a compute shader
	struct Game
	{
		Part color, depth, motion, normals, roughness, diffuse, specular;
		uint32_t width = 0u, height = 0u, motionWidth = 0u, motionHeight = 0u;
		float motionScale[2]{ 1.0f, 1.0f }, motionOffset[2]{}; // to pixels of the picture, from where it is to where it was
		float exposure = 1.0f;                                 // that the picture was multiplied by
		bool hardwareDepth = true, inverted = true, roughnessInNormals = false, normalsUnorm = false;
		bool camera = false; // clipToView (v' = v * M) and what gives the depth that the camera before saw
		float clipToView[16]{}, previousDepth[4]{};
		float side = 1.0f;
	};
	// The same as the filter reads it: textures of its own, or a test's
	struct Taken
	{
		ID3D12Resource *color = nullptr, *diffuse = nullptr, *specular = nullptr, *normal = nullptr, *depth = nullptr, *motion = nullptr;
	};
	struct Frame
	{
		uint32_t width = 0u, height = 0u;
		float jitter[2]{};      // how far the picture is moved, in its pixels
		bool reset = false;
		float scale = 1.0f;     // of the output
		Part out;               // written by a compute shader
		int waves = -1;         // -1: the fastest ones
		const Taken* taken = nullptr; // nullptr: what Take made
	};

	bool Make(ID3D12Device* device, const Weights& weights, uint32_t width, uint32_t height, uint32_t outWidth, uint32_t outHeight, std::string& why);
	// For pictures that are larger than width and height were. What is known of the one before goes on. old: what the graphics card may still be at
	bool Grow(ID3D12GraphicsCommandList* list, uint32_t width, uint32_t height, std::vector<Microsoft::WRL::ComPtr<ID3D12Resource>>& old, std::string& why);
	uint64_t Memory() const noexcept { return memory; } // bytes

	void Take(ID3D12GraphicsCommandList* list, const Pipelines& pipelines, const Game& game);
	void Run(ID3D12GraphicsCommandList* list, const Pipelines& pipelines, const Frame& frame);
	// Without the network, whose kernels the driver isn't ready with
	void Plain(ID3D12GraphicsCommandList* list, const Pipelines& pipelines, const Frame& frame);

	float Milliseconds() const noexcept { return ms; }  // on the graphics card, from the first shader to the last one
	int Chosen() const noexcept { return chosen; }      // the waves that were the fastest, -1: it isn't known yet
	float Tried(uint32_t waves) const noexcept { return tried[waves]; }

private:
	friend struct Inside; // tests/own_rr looks at what is between
	enum Texture : uint32_t { TakenColor, TakenDiffuse, TakenSpecular, TakenNormal, TakenDepth, TakenMotion, Bins, Exposure, Guide, DepthA, DepthB, Warped,
		WarpedHidden, History, Hidden, Level0, Level1, Level2, Level3, Level4, Filtered1, Filtered2, Filtered3, Filtered4, kTextures };
	struct View
	{
		ID3D12Resource* of = nullptr;
		DXGI_FORMAT as = DXGI_FORMAT_UNKNOWN;
	};
	struct Shared // KpuFrame.hlsl's cbuffer Frame
	{
		int32_t inSize[2], outSize[2], padded[2], wasSize[2];
		float inverse[2], upscale[2], jitter[2], jitterDelta[2];
		float motionScale, threshold, accumulate, normScale;
		int32_t bins[2];
		uint32_t exposed;
		float outScale;
		int32_t outBase[2];
	};
	struct Pass
	{
		int32_t size[2], sizeFrom[2];
		uint32_t features, stride;
	};
	static constexpr uint32_t kSlots = 16u; // pictures until the graphics card can't be at one any more
	static constexpr uint32_t kReads = 9u, kWrites = 6u, kPasses = 16u;

	// Those that are as large as what is drawn; the others go by the output
	static bool Drawn(uint32_t t) noexcept { return t < Warped && t != Exposure; }
	bool Put(uint32_t t, uint32_t width, uint32_t height);
	View Own(Texture t) const noexcept { return { texture[t].Get(), DXGI_FORMAT_UNKNOWN }; }
	Shared Start(const Frame& frame) const;
	void Begin(ID3D12GraphicsCommandList* list, const Pipelines& pipelines, const void* constants, uint32_t bytes) const;
	void Go(ID3D12GraphicsCommandList* list, const Pipelines& pipelines, Stage stage, std::initializer_list<View> reads, std::initializer_list<View> writes, uint32_t width,
		uint32_t height, uint64_t codes = 0u, const Pass& pass = {});
	void To(ID3D12GraphicsCommandList* list, std::initializer_list<Texture> which, D3D12_RESOURCE_STATES state);
	void Rest(ID3D12GraphicsCommandList* list); // all of them can be read
	uint32_t Pick(const Pipelines& pipelines, int asked) const;
	void Look(uint32_t slot, const Pipelines& pipelines);

	Microsoft::WRL::ComPtr<ID3D12Device> device;
	Microsoft::WRL::ComPtr<ID3D12DescriptorHeap> heap;
	Microsoft::WRL::ComPtr<ID3D12Resource> texture[kTextures], scratch, weights, upload, counted; // behind the weights is the embedding, from dataBytes on
	Microsoft::WRL::ComPtr<ID3D12QueryHeap> times;
	D3D12_RESOURCE_STATES state[kTextures]{};
	std::unique_ptr<Network> network;
	uint32_t descriptor = 0u, table = 0u, outWidth = 0u, outHeight = 0u, paddedWidth = 0u, paddedHeight = 0u;
	uint64_t memory = 0u, dataBytes = 0u;
	float accumulate = 0.0f, threshold = 0.0f;

	uint64_t pictures = 0u;
	bool started = false; // there is a picture before
	bool exposed = false;
	uint32_t before[2]{};
	float jitterBefore[2]{};

	uint64_t frequency = 0u;
	int used[kSlots]{};
	const uint64_t* ticks = nullptr;
	std::vector<uint64_t> took[kWaves];
	float tried[kWaves]{};
	float ms = 0.0f;
	int chosen = -1;
};
} // namespace kpu
