#include "XeFG.h"
#include "D3D12OnVk.h"
#include "Log.h"
#include "NetworkPort.h"
#include "StockShaders.h"
#include "Util.h"
#include "WaveMatrix.h"
#include "Weights.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstring>
#include <format>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <strings.h>
#include <thread>
#include <vector>

using Microsoft::WRL::ComPtr;

namespace
{
	// XeFG's answers, those above 0 refuse a pair and nothing is broken
	constexpr xefgd_result_t SizesDiffer = 3;
	constexpr xefgd_result_t InvalidArgument = -4;
	constexpr xefgd_result_t MissingUiInputs = -12;
	constexpr xefgd_result_t Failed = -1000;

	constexpr uint32_t MaxFrames = 5; // of a pair

	constexpr D3D12_RESOURCE_STATES ReadState = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE; // the game's inputs too
	constexpr D3D12_RESOURCE_STATES WrittenState = D3D12_RESOURCE_STATE_UNORDERED_ACCESS; // the outputs too

	// A network and the shaders that run it. Set once by Load, model 16 only where its shaders are
	struct Network
	{
		Weights::Model model = Weights::Model::Default;
		Weights::Network numbers;
		StockShaders::Shaders shaders;
	};
	Network defaultNetwork;
	std::unique_ptr<Network> multiFrameNetwork;
	std::string noMultiFrame = "no libxess_fg.dll"; // why it isn't there
	XeFG::LibraryInfo library;
	std::atomic<XeFG::LoadState> state = XeFG::LoadState::NotTried;

	std::atomic_bool debugLines = false;

	// ---- Sizes

	struct Size
	{
		uint32_t x = 0;
		uint32_t y = 0;

		bool operator==(const Size&) const = default;
		uint32_t Count() const { return x * y; }
		Size operator*(uint32_t by) const { return { x * by, y * by }; }
		Size operator/(uint32_t by) const { return { x / by, y / by }; }
	};

	Size SizeOf(const xefgd_2d_t& size) { return { size.x, size.y }; }
	uint32_t DivideUp(uint32_t value, uint32_t by) { return (value + by - 1) / by; }
	uint32_t RoundUp(uint32_t value, uint32_t to) { return DivideUp(value, to) * to; }
	Size DivideUp(Size size, uint32_t by) { return { DivideUp(size.x, by), DivideUp(size.y, by) }; }
	Size DivideUp(Size size, Size by) { return { DivideUp(size.x, by.x), DivideUp(size.y, by.y) }; }
	Size RoundUp(Size size, uint32_t to) { return DivideUp(size, to) * to; }

	// What the input of model 16's U-Net is as large as, and with it all before its first layer up. What is behind the image is 0
	Size Padded(Size half) { return { RoundUp(half.x, 256), RoundUp(half.y, 32) }; }

	// The flow nets' grids for an image. A cell of the 1/16 one is 16x16 pixels, and so on
	struct Grids
	{
		Size sixteenth, quarter, eighth, thirtySecond, sixtyFourth;
		Size padding;       // pixels from the 1/16 grid's corner to the image's, which is in its middle
		Size coarsePadding; // the same for the 1/16 grid in the 1/32 one, in cells of 1/16
		// Cells to a row of the buffers
		uint32_t rowThirtySecond, rowSixteenth, rowEighth, rowQuarter;

		explicit Grids(Size image)
		{
			sixteenth = DivideUp(image, 16);
			quarter = sixteenth * 4;
			eighth = sixteenth * 2;
			thirtySecond = RoundUp(sixteenth, 4) / 2;
			sixtyFourth = thirtySecond / 2;
			padding = { (sixteenth.x * 16 - image.x) / 2, (sixteenth.y * 16 - image.y) / 2 };
			coarsePadding = { (thirtySecond.x * 2 - sixteenth.x) / 2, (thirtySecond.y * 2 - sixteenth.y) / 2 };
			rowThirtySecond = RoundUp(thirtySecond.x, 16);
			rowSixteenth = RoundUp(sixteenth.x, 8);
			rowEighth = RoundUp(eighth.x, 16);
			rowQuarter = RoundUp(quarter.x, 8);
		}
	};

	// A pass's root constants, one after the other
	struct Words
	{
		std::vector<uint32_t> words;

		Words& operator<<(uint32_t value) { words.push_back(value); return *this; }
		Words& operator<<(int32_t value) { return *this << uint32_t(value); }
		Words& operator<<(float value) { return *this << std::bit_cast<uint32_t>(value); }
		Words& operator<<(Size size) { return *this << size.x << size.y; }
		Words& operator<<(const xefgd_2d_t& at) { return *this << at.x << at.y; }
		Words& operator<<(const float (&pair)[2]) { return *this << pair[0] << pair[1]; }
		// a / b for each axis
		Words& Ratio(Size a, Size b) { return *this << float(a.x) / float(b.x) << float(a.y) / float(b.y); }
	};

	// ---- XeFG's shaders

	using StockShaders::Id;

	constexpr Id Features{ 7296, 0x8b8d4e8a62c9a4c5 }, CoarseHead{ 6972, 0x230a9c2c11eaaf3e }, CoarseUp1{ 3916, 0xcaeef87fbb7e0959 },
		CoarseUp2{ 3832, 0x651fedbd5c1b1bdb }, Warp{ 3216, 0x282eb50221c695eb }, RefineHead{ 5860, 0x70ecb216a19116ad },
		FlowUp{ 3892, 0x0b7ec63a601e6fc4 };

	// The flow nets' convolutions. XeFG has a set for AMD's GPUs and one for all others, with the same results.
	// The third of each net is for the layers whose sums are divided by 2^15, the fourth for 2^14
	struct FlowSet
	{
		Id coarse[4], refine[4];
	};
	constexpr FlowSet AmdFlow{
		{ { 6468, 0x021b07c6f988f1b3 }, { 11764, 0xd4442f2667a7866c }, { 12068, 0x1f938761d8d596fb }, { 12068, 0xff2addc12427364c } },
		{ { 16432, 0x060fddff6d47a1b9 }, { 20336, 0x84c9f8bc7a65a6e8 }, { 20832, 0x8fa295ed29c0e8fe }, { 20832, 0x4716f16ed792e49f } } };
	constexpr FlowSet OtherFlow{
		{ { 7004, 0xba22b3367bf2b905 }, { 13592, 0x2c92381e99dfe77d }, { 13704, 0x11e9e499a6cc469e }, { 13704, 0xf751af3965a7e809 } },
		{ { 18264, 0x39a241b9b28c52e6 }, { 23508, 0xce3d0c05362738f7 }, { 23912, 0xadd67a1f7bdd508a }, { 23912, 0xacdcb7bf292678d8 } } };

	constexpr Id Splats[2] = { { 4000, 0xde5e3e4d72bb12dc }, { 4004, 0x93ba36c35641a467 } }; // the second for inverted depth
	constexpr Id Blends[2] = { { 6032, 0xd18d9634b80ffd65 }, { 6108, 0x1213971ea7ad8726 } }; // for 10-bit outputs
	// [10-bit outputs][jittered vectors][vectors as large as the image, smaller ones, smaller ones with inverted depth]
	constexpr Id Stems[2][2][3] = {
		{ { { 38704, 0x3a472f124f694e8a }, { 41888, 0x34de9edabd9d6241 }, { 41888, 0x0e500914f10bb805 } },
			{ { 39528, 0xd13f0494ac2f102e }, { 42312, 0x46379e1588b68a1b }, { 42312, 0x84dfa7689437ebc8 } } },
		{ { { 38888, 0x237a19e6b6f21bfc }, { 42068, 0xeb22e9f2b50412ad }, { 42068, 0x650b97d5a03a5927 } },
			{ { 39712, 0x7bb536579e57cbf5 }, { 42492, 0x4ec234063b4d0ce8 }, { 42492, 0xfdf4f4f4df41139c } } },
	};

	// Model 16 is for Intel's XMX, and only its layers that model 18 has alike have shaders for other GPUs in the dll. The rest are
	// MFG-Unlocker's port of XeFG's to DP4a (MIT), from the folder xefg_mfg_programs next to this library
	namespace Port
	{
		constexpr Id CoarseIn{ 9204, 0x5e189d8a81460728 }, CoarseDown{ 15788, 0x7f4199616a67be6d }, Coarse13{ 15948, 0x81e9a5303a944296 },
			Coarse12{ 15948, 0xf50bdd3c5aa3bb06 }, CoarseHead{ 7332, 0x497868e3a255bc4a }, CoarseUp1{ 5272, 0x3248ccebf1f3348a },
			CoarseUp2{ 5520, 0x7822168b9f9a7ae2 }, Warp{ 4824, 0xb378f114847dc0ab }, RefineIn{ 20372, 0x5cf8f2083ee5c33e },
			Refine13{ 26164, 0xee61bd0be41f0940 }, RefineHead{ 6848, 0xe534f9caaeda6089 }, FlowUp{ 5284, 0x1968fd9d24ef4d3d };
		// [10-bit outputs][inverted depth]. They have no way to take the jitter out of vectors: model 18 runs where a game has such
		constexpr Id Stems[2][2] = { { { 49372, 0x7feec29f5ac7f6cf }, { 49372, 0xc14dea3f45b1db1a } },
			{ { 49580, 0xf1e5db71833d2fe0 }, { 49580, 0x9bdd1bb4d7a4af1e } } };
	}
	// Model 16's own in the dll: the depth on a quarter of the image's size, and what the flows uncover, which its stem gets too
	constexpr Id LowerDepth{ 2552, 0x3506cd9d4c16f5db }, Uncovered{ 3852, 0x53091b0d695b930e };

	constexpr uint32_t UNetLayers = 12;
	constexpr uint32_t UNetScales = 5; // half the output's size, then half of that, and so on

	struct UNetLayer
	{
		Id shader;
		uint32_t inputScale, outputScale;
		int32_t skip; // on the way up the output of this layer is added to the input, StemSkip: the stem's
		Size pixels;  // to a group: of the input on the way down, else of the output
	};

	constexpr uint32_t UNetFirstUp = 5;
	constexpr int32_t NoSkip = -2, StemSkip = -1;
	constexpr UNetLayer UNet[UNetLayers] = {
		{ { 47728, 0xe1baf9b34c7b55d1 }, 0, 1, NoSkip, { 32, 32 } },
		{ { 53304, 0xc186d009be4ccbd1 }, 1, 2, NoSkip, { 8, 32 } },
		{ { 54196, 0x10c80c9b41dc5a1f }, 2, 3, NoSkip, { 8, 16 } },
		{ { 54224, 0x4aad591e03412844 }, 3, 4, NoSkip, { 16, 8 } },
		{ { 56256, 0x48ee9d2890e51bd3 }, 4, 4, NoSkip, { 16, 16 } },
		{ { 57376, 0x7f5d33a6c12587b0 }, 4, 3, 2, { 8, 16 } },
		{ { 56280, 0xa363875501e17d22 }, 3, 3, NoSkip, { 16, 8 } },
		{ { 57372, 0x82deeaebb53c1497 }, 3, 2, 1, { 32, 8 } },
		{ { 35316, 0xcab87d4c156b9173 }, 2, 2, NoSkip, { 8, 8 } },
		{ { 35852, 0x1f9af5ebb3b64e33 }, 2, 1, 0, { 16, 32 } },
		{ { 28764, 0xb162cac2c4a02dad }, 1, 1, NoSkip, { 8, 8 } },
		{ { 35852, 0x1f9af5ebb3b64e33 }, 1, 0, StemSkip, { 16, 32 } },
	};

	// A context's variants
	struct Variant
	{
		bool tenBit = false, inverted = false, jittered = false;
	};

	const Id& StemFor(const Variant& v, bool small) { return Stems[v.tenBit][v.jittered][small ? 1 + v.inverted : 0]; }

	// All that a model can run, out of the dll
	std::vector<Id> StockShadersOf(Weights::Model model)
	{
		const bool multiFrame = model == Weights::Model::MultiFrame;
		std::vector<Id> all{ Features };
		const auto add = [&all](const auto& ids) { all.insert(all.end(), std::begin(ids), std::end(ids)); };
		if (multiFrame)
			add(std::array{ LowerDepth, Uncovered, OtherFlow.coarse[2], OtherFlow.refine[1], OtherFlow.refine[3] });
		else
		{
			add(std::array{ CoarseHead, CoarseUp1, CoarseUp2, Warp, RefineHead, FlowUp });
			for (const auto& set : { AmdFlow, OtherFlow })
				add(set.coarse), add(set.refine);
			for (const auto& bits : Stems)
				for (const auto& jitter : bits)
					add(jitter);
		}
		add(Splats), add(Blends);
		for (const auto& layer : UNet)
			all.push_back(layer.shader);
		return all;
	}

	// And out of xefg_mfg_programs
	std::vector<Id> PortShaders()
	{
		std::vector<Id> all{ Port::CoarseIn, Port::CoarseDown, Port::Coarse13, Port::Coarse12, Port::CoarseHead, Port::CoarseUp1, Port::CoarseUp2,
			Port::Warp, Port::RefineIn, Port::Refine13, Port::RefineHead, Port::FlowUp };
		for (const auto& bits : Port::Stems)
			all.insert(all.end(), std::begin(bits), std::end(bits));
		return all;
	}

	bool IsAmd(ID3D12Device* device) { return D3D12OnVk::VendorId(device) == D3D12OnVk::Amd; }

	// What a context with this variant can run
	std::vector<Id> ShadersFor(ID3D12Device* device, Weights::Model model, const Variant& variant)
	{
		std::vector<Id> ids{ Features, Splats[variant.inverted], Blends[variant.tenBit] };
		if (model == Weights::Model::MultiFrame)
		{
			const auto stock = StockShadersOf(model), port = PortShaders();
			const auto wanted = [&](const Id& id)
				{
					const auto in = [&id](const auto& all) { return std::ranges::find(all, id) != std::end(all); };
					return !in(Splats) && !in(Blends) && !in(Port::Stems[0]) && !in(Port::Stems[1]);
				};
			std::ranges::copy_if(stock, std::back_inserter(ids), wanted);
			std::ranges::copy_if(port, std::back_inserter(ids), wanted);
			ids.push_back(Port::Stems[variant.tenBit][variant.inverted]);
		}
		else
		{
			const auto& flow = IsAmd(device) ? AmdFlow : OtherFlow;
			for (const Id& id : { CoarseHead, CoarseUp1, CoarseUp2, Warp, RefineHead, FlowUp, StemFor(variant, false), StemFor(variant, true) })
				ids.push_back(id);
			ids.insert(ids.end(), std::begin(flow.coarse), std::end(flow.coarse));
			ids.insert(ids.end(), std::begin(flow.refine), std::end(flow.refine));
		}
		for (const auto& layer : UNet)
			ids.push_back(layer.shader);
		std::ranges::sort(ids);
		const auto [first, last] = std::ranges::unique(ids);
		ids.erase(first, last);
		return ids;
	}

	// ---- Pipelines

	// A register of a pass's shader, like t3
	struct Register
	{
		char kind; // t, u or b
		UINT number;
		auto operator<=>(const Register&) const = default;
	};

	struct Pipeline
	{
		ComPtr<ID3D12RootSignature> rootSignature;
		ComPtr<ID3D12PipelineState> state;
		UINT constantsAt = 0, constants = 0; // the root constants' parameter, and how many
		// The descriptor tables by parameter, with the registers of their descriptors
		std::vector<std::pair<UINT, std::vector<Register>>> tables;
	};

	// The pipelines of a device. They stay while it's there: they take the longest of a context's creation
	struct Pipelines
	{
		std::mutex mutex;
		std::map<Id, Pipeline> made;
	};
	std::mutex pipelinesLock;
	std::map<ID3D12Device*, std::shared_ptr<Pipelines>> pipelines;

	std::shared_ptr<Pipelines> PipelinesOf(ID3D12Device* device)
	{
		std::scoped_lock guard(pipelinesLock);
		auto& of = pipelines[device];
		if (!of)
			of = std::make_shared<Pipelines>();
		return of;
	}

	bool Check(HRESULT hr, const char* what)
	{
		if (SUCCEEDED(hr))
			return true;
		Log::Error("XeFG: {} failed: {:08X}", what, uint32_t(hr));
		return false;
	}

	std::optional<Pipeline> CreatePipeline(ID3D12Device* device, const StockShaders::Shaders& shaders, const Id& id)
	{
		const auto& shader = shaders.at(id);
		const auto what = std::format("creating the pipeline of its shader {}", id.size);
		Pipeline made;
		ComPtr<ID3D12VersionedRootSignatureDeserializer> deserializer;
		const D3D12_VERSIONED_ROOT_SIGNATURE_DESC* desc = nullptr;
		if (!Check(D3D12CreateVersionedRootSignatureDeserializer(shader.data(), shader.size(), IID_PPV_ARGS(&deserializer)), what.c_str()) ||
			!Check(deserializer->GetRootSignatureDescAtVersion(D3D_ROOT_SIGNATURE_VERSION_1_1, &desc), what.c_str()) ||
			!Check(device->CreateRootSignature(0, shader.data(), shader.size(), IID_PPV_ARGS(&made.rootSignature)), what.c_str()))
			return std::nullopt;

		for (UINT i = 0; i < desc->Desc_1_1.NumParameters; i++)
		{
			const auto& parameter = desc->Desc_1_1.pParameters[i];
			if (parameter.ParameterType == D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS)
			{
				made.constantsAt = i;
				made.constants = parameter.Constants.Num32BitValues;
			}
			else if (parameter.ParameterType == D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE)
			{
				auto& [at, registers] = made.tables.emplace_back(i, std::vector<Register>());
				for (UINT k = 0; k < parameter.DescriptorTable.NumDescriptorRanges; k++)
				{
					const auto& range = parameter.DescriptorTable.pDescriptorRanges[k];
					const UINT offset = range.OffsetInDescriptorsFromTableStart == D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND
						? UINT(registers.size()) : range.OffsetInDescriptorsFromTableStart;
					if (registers.size() < offset + range.NumDescriptors)
						registers.resize(offset + range.NumDescriptors);
					const char kind = range.RangeType == D3D12_DESCRIPTOR_RANGE_TYPE_SRV ? 't' : range.RangeType == D3D12_DESCRIPTOR_RANGE_TYPE_UAV
						? 'u' : 'b';
					for (UINT n = 0; n < range.NumDescriptors; n++)
						registers[offset + n] = { kind, range.BaseShaderRegister + n };
				}
			}
			else
			{
				Log::Error("XeFG: its shader {} takes root descriptors", id.size);
				return std::nullopt;
			}
		}

		const D3D12_COMPUTE_PIPELINE_STATE_DESC pipeline{ made.rootSignature.Get(), { shader.data(), shader.size() } };
		if (!Check(device->CreateComputePipelineState(&pipeline, IID_PPV_ARGS(&made.state)), what.c_str()))
			return std::nullopt;
		return made;
	}

	bool CreatePipelines(ID3D12Device* device, Pipelines& of, const StockShaders::Shaders& shaders, const std::vector<Id>& ids)
	{
		std::scoped_lock guard(of.mutex);
		std::vector<Id> missing;
		std::ranges::copy_if(ids, std::back_inserter(missing), [&](const Id& id) { return !of.made.contains(id); });
		if (missing.empty())
			return true;

		// The network port learns them
		const WaveMatrix::Scope scope;
		std::vector<std::optional<Pipeline>> made(missing.size());
		std::atomic_size_t next = 0;
		const auto work = [&]
			{
				for (size_t i; (i = next++) < missing.size();)
					made[i] = CreatePipeline(device, shaders, missing[i]);
			};
		{
			// The game has the other cores
			const size_t helpers = std::min<size_t>({ missing.size() - 1, std::thread::hardware_concurrency() / 4, 3 });
			std::vector<std::jthread> threads;
			try
			{
				for (size_t i = 0; i < helpers; i++)
					threads.emplace_back(work);
			}
			catch (const std::system_error&)
			{
				// With as many as there are
			}
			work();
		}

		bool all = true;
		for (size_t i = 0; i < missing.size(); i++)
			if (made[i])
				of.made.emplace(missing[i], std::move(*made[i]));
			else
				all = false;
		return all;
	}

	// ---- The context

	constexpr auto Narrow = DXGI_FORMAT_R32G32_UINT, Wide = DXGI_FORMAT_R32G32B32A32_UINT; // of tensors with 8 and 16 channels a slice

	// Descriptors are read as a pass is recorded, so they only have to last for the evaluation
	constexpr uint32_t Evaluations = 4;
	constexpr uint32_t DescriptorsPerEvaluation = 512;

	// A texture or a part of a buffer, and what a shader reads or writes it as
	struct View
	{
		enum Kind { Texture, Array, Raw, Structured, Constants };

		ID3D12Resource* resource = nullptr;
		Kind kind = Texture;
		DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
		uint32_t first = 0;  // element, of buffers
		uint32_t count = 0;  // elements, or an array's slices
		uint32_t stride = 0; // of structured ones and constants, bytes
	};

	struct Binding
	{
		Register at;
		View view;
	};

	// What passes write and later ones read: written in WrittenState, between frames too
	struct Tensor
	{
		ComPtr<ID3D12Resource> resource;
		View view;

		operator View() const { return view; }
	};

	// A layer's numbers as its shader reads them
	struct LayerViews
	{
		View weights, biases, scales;
	};

	struct Context
	{
		ComPtr<ID3D12Device> device;
		std::shared_ptr<Pipelines> pipelines;
		xefgd_init_params_t params{};
		const Network* network = nullptr;
		Variant variant;
		const FlowSet* flowShaders = nullptr;

		ComPtr<ID3D12DescriptorHeap> heap;
		ComPtr<ID3D12DescriptorHeap> clearHeap; // a clear also wants a descriptor that shaders can't see
		UINT descriptorSize = 0;
		uint32_t evaluation = 0;

		ComPtr<ID3D12Resource> numbers; // the network's, one buffer for all
		LayerViews layers[Weights::LayerCount];
		View zeros; // 256 bytes the stem takes, XeFG has nothing in them either
		ComPtr<ID3D12Resource> dither; // a texture

		std::vector<ComPtr<ID3D12Heap>> heaps; // the tensors'

		bool MultiFrame() const { return network->model == Weights::Model::MultiFrame; }
		uint32_t FlowLayers() const { return Weights::FlowLayers(network->model); }

		Tensor coarseFeatures, fineFeatures, lowDepth; // the third is model 16's
		Tensor coarse[Weights::MostFlowLayers], coarseHead, coarseUp1, coarseUp2;
		Tensor warp;
		Tensor refine[Weights::MostFlowLayers], refineHead;
		Tensor flow;
		Tensor splat;
		Tensor uncovered; // model 16's
		Tensor stem, warped[4];
		Tensor unet[UNetLayers];
		std::vector<Tensor*> perFrame; // all but the features
		Size unetSizes[UNetScales]; // of the layers' outputs from the first one up on, and for model 18 of all
		Size unetPadded[UNetScales]; // of the layers' inputs before that
		DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;

		// What a layer of the U-Net writes, or reads
		Size UNetSize(uint32_t layer, bool written) const
		{
			return (layer < UNetFirstUp ? unetPadded : unetSizes)[written ? UNet[layer].outputScale : UNet[layer].inputScale];
		}

		// The real frames the features are from, for the pair's later frames
		struct Pair
		{
			ID3D12Resource* previous = nullptr;
			ID3D12Resource* next = nullptr;
			Size previousBase, nextBase, size;

			bool operator==(const Pair&) const = default;
		} features;
	};

	Context* From(xefgd_handle_t handle) { return reinterpret_cast<Context*>(handle); }

	struct Planned
	{
		Tensor* tensor;
		D3D12_RESOURCE_DESC desc;
	};

	// Tensors in a heap, one behind the other, in XeFG's order: how a tensor lies to the others can change a pass's time by a quarter
	bool Place(Context& context, D3D12_HEAP_FLAGS flags, const std::vector<Planned>& tensors)
	{
		std::vector<UINT64> offsets;
		D3D12_HEAP_DESC heapDesc{};
		for (const auto& planned : tensors)
		{
			const auto info = context.device->GetResourceAllocationInfo(0, 1, &planned.desc);
			if (info.SizeInBytes == UINT64_MAX)
			{
				Log::Error("XeFG: a tensor of {}x{} is more than the GPU can have", planned.desc.Width, planned.desc.Height);
				return false;
			}

			heapDesc.Alignment = (std::max)(heapDesc.Alignment, info.Alignment);
			offsets.push_back((heapDesc.SizeInBytes + info.Alignment - 1) / info.Alignment * info.Alignment);
			heapDesc.SizeInBytes = offsets.back() + info.SizeInBytes;
		}

		heapDesc.Properties.Type = D3D12_HEAP_TYPE_DEFAULT;
		heapDesc.Flags = flags;
		ComPtr<ID3D12Heap> heap;
		if (!Check(context.device->CreateHeap(&heapDesc, IID_PPV_ARGS(&heap)), "creating a heap for tensors"))
			return false;
		context.heaps.push_back(heap);

		for (size_t i = 0; i < tensors.size(); i++)
		{
			auto& [tensor, desc] = tensors[i];
			// Buffers are always created in COMMON and go to the state they are used in by themselves
			const auto initial = desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER ? D3D12_RESOURCE_STATE_COMMON : WrittenState;
			if (!Check(context.device->CreatePlacedResource(heap.Get(), offsets[i], &desc, initial, nullptr, IID_PPV_ARGS(&tensor->resource)),
					"creating a tensor"))
				return false;
			tensor->view.resource = tensor->resource.Get();
		}

		return true;
	}

	Planned Buffer(Tensor& tensor, uint32_t bytes)
	{
		D3D12_RESOURCE_DESC desc{};
		desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
		desc.Width = bytes;
		desc.Height = desc.DepthOrArraySize = desc.MipLevels = 1;
		desc.SampleDesc.Count = 1;
		desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
		desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
		tensor.view.kind = View::Raw;
		tensor.view.count = bytes / 4;
		return { &tensor, desc };
	}

	// slices 0: not an array
	Planned Texture(Tensor& tensor, Size size, uint32_t slices, DXGI_FORMAT format)
	{
		D3D12_RESOURCE_DESC desc{};
		desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
		desc.Width = size.x;
		desc.Height = size.y;
		desc.DepthOrArraySize = UINT16((std::max)(slices, 1u));
		desc.MipLevels = 1;
		desc.Format = format;
		desc.SampleDesc.Count = 1;
		desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
		tensor.view.kind = slices ? View::Array : View::Texture;
		tensor.view.count = slices;
		tensor.view.format = format;
		return { &tensor, desc };
	}

	bool CreateTensors(Context& context)
	{
		constexpr uint32_t EmptyRow = 1;
		const Size output = SizeOf(context.params.outputResolution);
		const Size eighth = DivideUp(output, 8), fine = DivideUp(output, 16) * 8;
		const Size coarse = RoundUp(eighth, 4) / 2, coarsest = coarse / 2;
		const auto withRow = [](uint32_t x, uint32_t y) { return Size{ x, y + EmptyRow }; };

		context.unetSizes[0] = DivideUp(output, 2);
		context.unetPadded[0] = context.MultiFrame() ? Padded(context.unetSizes[0]) : context.unetSizes[0];
		for (uint32_t i = 1; i < UNetScales; i++)
			for (Size* const sizes : { context.unetSizes, context.unetPadded })
				sizes[i] = DivideUp(sizes[i - 1], 2);

		// As large as XeFG has them: it can run the flow nets on other scales too, so the flow side's are larger than what is used
		std::vector<Planned> textures{ Texture(context.coarseFeatures, eighth, 0, DXGI_FORMAT_R8G8_SINT),
			Texture(context.fineFeatures, fine, 0, DXGI_FORMAT_R8G8_SINT) };
		if (context.MultiFrame())
			textures.push_back(Texture(context.lowDepth, fine, 0, DXGI_FORMAT_R32_FLOAT));

		for (uint32_t i = 0; i < context.FlowLayers(); i++)
			textures.push_back(Texture(context.coarse[i], i == 0 ? withRow(RoundUp(coarse.x, 8), coarse.y)
				: withRow(RoundUp(coarsest.x, i == 1 ? 8 : 16), coarsest.y), i == 0 ? 16 : 28, Narrow));
		for (uint32_t i = 0; i < context.FlowLayers(); i++)
			textures.push_back(Texture(context.refine[i], i == 0 ? withRow(RoundUp(fine.x / 2, 8), fine.y / 2)
				: withRow(RoundUp(fine.x / 4, i == 1 ? 8 : 16), fine.y / 4), i == 0 ? 2 : 4, Wide));

		textures.push_back(Texture(context.stem, context.unetPadded[0], 1, Wide));
		for (auto& warped : context.warped)
			textures.push_back(Texture(warped, output, 0, context.format));
		for (uint32_t i = 0; i < UNetLayers; i++)
			textures.push_back(Texture(context.unet[i], context.UNetSize(i, true), context.network->numbers.layers[Weights::UNet0 + i].outputs / 16, Wide));

		// A flow with its confidence, and the motion between the two real frames beside it only in model 18
		const uint32_t flowBytes = context.MultiFrame() ? 4 : 8;
		std::vector<Planned> buffers{ Buffer(context.coarseHead, RoundUp(coarse.x, 16) * coarse.y * flowBytes),
			Buffer(context.coarseUp1, RoundUp(eighth.x, 8) * eighth.y * flowBytes * 2),
			Buffer(context.coarseUp2, RoundUp(fine.x, 8) * (fine.y + EmptyRow) * flowBytes * 2),
			Buffer(context.warp, RoundUp(fine.x, 8) * (fine.y + EmptyRow) * 4),
			Buffer(context.refineHead, RoundUp(fine.x / 2, 16) * (fine.y / 2) * 4),
			Buffer(context.flow, RoundUp(fine.x, 8) * fine.y * 8) };
		if (context.MultiFrame())
			buffers.push_back(Buffer(context.uncovered, RoundUp(fine.x, 8) * fine.y * 8));

		context.perFrame = { &context.coarseHead, &context.coarseUp1, &context.coarseUp2, &context.warp, &context.refineHead, &context.flow,
			&context.splat, &context.stem };
		if (context.MultiFrame())
			context.perFrame.push_back(&context.uncovered);
		for (auto* tensors : { &context.coarse, &context.refine })
			for (auto& tensor : std::span(*tensors).first(context.FlowLayers()))
				context.perFrame.push_back(&tensor);
		for (auto& tensor : context.warped)
			context.perFrame.push_back(&tensor);
		for (auto& tensor : context.unet)
			context.perFrame.push_back(&tensor);

		return Place(context, D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES, textures) && Place(context, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS, buffers) &&
			Place(context, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS, { Buffer(context.splat, output.Count() * 8) });
	}

	bool CreateHeaps(Context& context)
	{
		D3D12_DESCRIPTOR_HEAP_DESC heap{};
		heap.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
		heap.NumDescriptors = 1;
		if (!Check(context.device->CreateDescriptorHeap(&heap, IID_PPV_ARGS(&context.clearHeap)), "creating the descriptor heap for clears"))
			return false;

		heap.NumDescriptors = Evaluations * DescriptorsPerEvaluation;
		heap.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
		context.descriptorSize = context.device->GetDescriptorHandleIncrementSize(heap.Type);
		return Check(context.device->CreateDescriptorHeap(&heap, IID_PPV_ARGS(&context.heap)), "creating the descriptor heap");
	}

	// ---- The network's numbers as the shaders read them

	using Bytes = std::vector<uint8_t>;

	// Puts each weight at the place at(output, tap, input) of size bytes
	template <class At> Bytes Arrange(const Weights::Numbers& numbers, size_t size, At&& at)
	{
		Bytes bytes(size);
		size_t from = 0;
		for (uint32_t output = 0; output < numbers.outputs; output++)
			for (uint32_t tap = 0; tap < numbers.taps; tap++)
				for (uint32_t input = 0; input < numbers.inputs; input++, from++)
					if (const size_t to = at(output, tap, input); to < size)
						bytes[to] = uint8_t(numbers.weights[from]);
		return bytes;
	}

	// The flow nets' convolutions': [slice][chunk][output / 4][tap][dword][output % 4][input % 4]
	Bytes FlowConvWeights(const Weights::Numbers& numbers, uint32_t slices, uint32_t perSlice, uint32_t dwords)
	{
		const uint32_t chunks = DivideUp(numbers.inputs, dwords * 4);
		return Arrange(numbers, size_t(slices) * perSlice * numbers.taps * chunks * dwords * 4, [=](uint32_t output, uint32_t tap, uint32_t input)
			{
				const uint32_t dword = input / 4;
				return ((((size_t(output / perSlice) * chunks + dword / dwords) * (perSlice / 4) + output % perSlice / 4) * 9 + tap) * dwords +
					dword % dwords) * 16 + output % 4 * 4 + input % 4;
			});
	}

	// Their heads': [input / 4][output][input % 4]
	Bytes FlowHeadWeights(const Weights::Numbers& numbers)
	{
		return Arrange(numbers, numbers.weights.size(), [&](uint32_t output, uint32_t, uint32_t input)
			{ return (size_t(input / 4) * numbers.outputs + output) * 4 + input % 4; });
	}

	// The stem's: [input][output][pixel of the 2x2]
	Bytes StemWeights(const Weights::Numbers& numbers)
	{
		return Arrange(numbers, numbers.weights.size(), [&](uint32_t output, uint32_t tap, uint32_t input)
			{ return (size_t(input) * numbers.outputs + output) * 4 + tap; });
	}

	// The U-Net's: [slice out][slice in][tap][dword][output / 4][output % 4][input % 4]
	Bytes UNetWeights(const Weights::Numbers& numbers)
	{
		return Arrange(numbers, numbers.weights.size(), [&](uint32_t output, uint32_t tap, uint32_t input)
			{
				return ((((size_t(output / 16) * (numbers.inputs / 16) + input / 16) * 9 + tap) * 4 + input % 16 / 4) * 4 + output % 16 / 4) * 16 +
					output % 4 * 4 + input % 4;
			});
	}

	constexpr uint32_t DitherSide = 32;

	// Copies data to a new buffer, and the dither from its place in there on to a texture. All lists of a D3D12OnVk device are the game's command
	// buffer, which keeps what they use alive
	bool Upload(Context& context, std::span<const uint8_t> data, uint64_t dither)
	{
		ID3D12Device* device = context.device.Get();
		D3D12_HEAP_PROPERTIES heap{ D3D12_HEAP_TYPE_UPLOAD };
		D3D12_RESOURCE_DESC desc{};
		desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
		desc.Width = data.size();
		desc.Height = desc.DepthOrArraySize = desc.MipLevels = 1;
		desc.SampleDesc.Count = 1;
		desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;

		ComPtr<ID3D12Resource> source;
		void* mapped = nullptr;
		const D3D12_RANGE nothing{};
		if (!Check(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
				IID_PPV_ARGS(&source)), "creating the upload buffer") || !Check(source->Map(0, &nothing, &mapped), "mapping the upload buffer"))
			return false;

		memcpy(mapped, data.data(), data.size());
		source->Unmap(0, nullptr);

		heap.Type = D3D12_HEAP_TYPE_DEFAULT;
		D3D12_RESOURCE_DESC ditherDesc{};
		ditherDesc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
		ditherDesc.Format = DXGI_FORMAT_R8_UNORM;
		ditherDesc.Width = ditherDesc.Height = DitherSide;
		ditherDesc.DepthOrArraySize = ditherDesc.MipLevels = 1;
		ditherDesc.SampleDesc.Count = 1;
		D3D12_COMMAND_QUEUE_DESC queueDesc{};
		queueDesc.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
		ComPtr<ID3D12CommandQueue> queue;
		ComPtr<ID3D12CommandAllocator> allocator;
		ComPtr<ID3D12GraphicsCommandList> list;
		ComPtr<ID3D12Fence> fence;
		if (!Check(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, nullptr,
				IID_PPV_ARGS(&context.numbers)), "creating the network's buffer") ||
			!Check(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &ditherDesc, D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
				IID_PPV_ARGS(&context.dither)), "creating the dither") ||
			!Check(device->CreateCommandQueue(&queueDesc, IID_PPV_ARGS(&queue)), "creating a queue") ||
			!Check(device->CreateCommandAllocator(queueDesc.Type, IID_PPV_ARGS(&allocator)), "creating a command allocator") ||
			!Check(device->CreateCommandList(0, queueDesc.Type, allocator.Get(), nullptr, IID_PPV_ARGS(&list)), "creating a command list") ||
			!Check(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)), "creating a fence"))
			return false;

		list->CopyBufferRegion(context.numbers.Get(), 0, source.Get(), 0, data.size());
		D3D12_TEXTURE_COPY_LOCATION to{}, from{};
		to.pResource = context.dither.Get();
		to.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
		from.pResource = source.Get();
		from.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
		from.PlacedFootprint = { dither, { ditherDesc.Format, DitherSide, DitherSide, 1, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT } };
		list->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
		// On D3D12OnVk nothing else keeps the first pass behind the copy
		Barrier(list.Get(), context.numbers.Get(), D3D12_RESOURCE_STATE_COPY_DEST, ReadState | D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER);
		Barrier(list.Get(), context.dither.Get(), D3D12_RESOURCE_STATE_COPY_DEST, ReadState);
		if (!Check(list->Close(), "closing the upload's list"))
			return false;

		ID3D12CommandList* const lists[] = { list.Get() };
		queue->ExecuteCommandLists(1, lists);

		// Without an event it returns once the GPU is there
		return Check(queue->Signal(fence.Get(), 1), "signaling the upload's end") &&
			Check(fence->SetEventOnCompletion(1, nullptr), "waiting for the upload") &&
			Check(device->GetDeviceRemovedReason(), "the upload");
	}

	bool UploadNumbers(Context& context)
	{
		const auto& network = context.network->numbers;
		Bytes data;

		const auto add = [&data](const void* from, size_t size, uint32_t stride)
			{
				View view{ nullptr, View::Structured, DXGI_FORMAT_UNKNOWN, uint32_t(data.size() / stride), uint32_t(size / stride), stride };
				data.insert(data.end(), static_cast<const uint8_t*>(from), static_cast<const uint8_t*>(from) + size);
				// Constant buffers need multiples of 256. XeFG has a buffer for each, so they lie this far apart there
				constexpr size_t Apart = D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT;
				data.resize((data.size() + Apart - 1) / Apart * Apart);
				return view;
			};
		constexpr uint32_t Vector = 16; // bytes, of four uints or floats
		const auto addLayer = [&](uint32_t layer, const Bytes& weights, uint32_t stride, uint32_t outputs)
			{
				auto biases = network.layers[layer].biases, scales = network.layers[layer].scales;
				biases.resize(outputs), scales.resize(outputs);
				context.layers[layer] = { add(weights.data(), weights.size(), stride), add(biases.data(), biases.size() * 4, Vector),
					add(scales.data(), scales.size() * 4, Vector) };
			};

		// The coarse net's first layer has 16 more outputs in XeFG's shader than the network, which are 0 and nobody reads
		constexpr struct { uint32_t slices, perSlice, dwords; } FirstLayers[] = { { 16, 8, 1 }, { 2, 16, 2 } }, Others[] = { { 28, 8, 4 }, { 4, 16, 4 } };
		for (uint32_t net = 0; net < 2; net++)
			for (uint32_t i = 0; i < context.FlowLayers(); i++)
			{
				const uint32_t layer = (net == 0 ? Weights::CoarseIn : Weights::RefineIn) + i;
				const auto& shape = i == 0 ? FirstLayers[net] : Others[net];
				addLayer(layer, FlowConvWeights(network.layers[layer], shape.slices, shape.perSlice, shape.dwords), Vector, shape.slices * shape.perSlice);
			}

		for (const uint32_t layer : { Weights::CoarseHead, Weights::RefineHead })
			addLayer(layer, FlowHeadWeights(network.layers[layer]), 4, network.layers[layer].outputs);
		addLayer(Weights::Stem, StemWeights(network.layers[Weights::Stem]), Vector, network.layers[Weights::Stem].outputs);
		for (uint32_t layer = Weights::UNet0; layer < Weights::UNet0 + UNetLayers; layer++)
			addLayer(layer, UNetWeights(network.layers[layer]), Vector, network.layers[layer].outputs);
		const auto& blend = network.layers[Weights::Blend].weights;
		addLayer(Weights::Blend, Bytes(blend.begin(), blend.end()), Vector, network.layers[Weights::Blend].outputs);

		auto& stem = context.layers[Weights::Stem];
		stem.weights.kind = stem.biases.kind = stem.scales.kind = View::Constants;

		const std::array<uint8_t, 256> nothing{};
		context.zeros = add(nothing.data(), nothing.size(), Vector);
		context.zeros.kind = View::Constants;

		// A copy to a texture wants its rows apart
		data.resize((data.size() + D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT - 1) & ~size_t(D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT - 1));
		const size_t dither = data.size();
		data.resize(dither + DitherSide * D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
		for (size_t row = 0; row < DitherSide; row++)
			std::copy_n(network.dither.data() + row * DitherSide, DitherSide, data.data() + dither + row * D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);

		if (!Upload(context, data, dither))
			return false;

		for (auto& layer : context.layers)
			if (layer.weights.count)
				layer.weights.resource = layer.biases.resource = layer.scales.resource = context.numbers.Get();
		context.zeros.resource = context.numbers.Get();
		return true;
	}

	// ---- Recording

	// What to read a game's texture as. Colors are their codes, FrameGenerator keeps sRGB formats away from here
	View Texture(const xefgd_resource_t& texture)
	{
		DXGI_FORMAT format = TypedFormat(texture.pResource->GetDesc().Format);

		if (format == DXGI_FORMAT_R32G32B32A32_TYPELESS)
			format = DXGI_FORMAT_R32G32B32A32_FLOAT;
		// Of depth and stencil the depth
		else if (format == DXGI_FORMAT_R24G8_TYPELESS || format == DXGI_FORMAT_D24_UNORM_S8_UINT)
			format = DXGI_FORMAT_R24_UNORM_X8_TYPELESS;
		else if (format == DXGI_FORMAT_R32G8X24_TYPELESS || format == DXGI_FORMAT_D32_FLOAT_S8X24_UINT)
			format = DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS;

		return { texture.pResource, View::Texture, format };
	}

	void DescribeRead(ID3D12Device* device, const View& view, D3D12_CPU_DESCRIPTOR_HANDLE at)
	{
		if (view.kind == View::Constants)
		{
			// Each starts on a multiple of 64 KB, what follows up to the next is free
			const D3D12_CONSTANT_BUFFER_VIEW_DESC constants{ view.resource->GetGPUVirtualAddress() + UINT64(view.first) * view.stride,
				(view.count * view.stride + 255) & ~255u };
			return device->CreateConstantBufferView(&constants, at);
		}

		D3D12_SHADER_RESOURCE_VIEW_DESC desc{};
		desc.Format = view.format;
		desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;

		switch (view.kind)
		{
		case View::Texture:
			desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
			desc.Texture2D.MipLevels = 1;
			break;
		case View::Array:
			desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
			desc.Texture2DArray.MipLevels = 1;
			desc.Texture2DArray.ArraySize = view.count;
			break;
		default:
			desc.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
			desc.Buffer.FirstElement = view.first;
			desc.Buffer.NumElements = view.count;
			desc.Buffer.StructureByteStride = view.stride;
			if (view.kind == View::Raw)
			{
				desc.Format = DXGI_FORMAT_R32_TYPELESS;
				desc.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
			}
		}

		device->CreateShaderResourceView(view.resource, &desc, at);
	}

	void DescribeWritten(ID3D12Device* device, const View& view, D3D12_CPU_DESCRIPTOR_HANDLE at)
	{
		D3D12_UNORDERED_ACCESS_VIEW_DESC desc{};
		desc.Format = view.format;

		switch (view.kind)
		{
		case View::Texture:
			desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
			break;
		case View::Array:
			desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
			desc.Texture2DArray.ArraySize = view.count;
			break;
		default:
			desc.Format = DXGI_FORMAT_R32_TYPELESS;
			desc.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
			desc.Buffer.NumElements = view.count;
			desc.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
		}

		device->CreateUnorderedAccessView(view.resource, nullptr, &desc, at);
	}

	// Records the passes of one generated frame, with XeFG's bindings and root constants: the network port takes what it needs from them
	class Recorder
	{
	public:
		Recorder(Context& context, ID3D12GraphicsCommandList* cmdList)
			: context(context), cmdList(cmdList), first(context.evaluation++ % Evaluations * DescriptorsPerEvaluation), next(first)
		{
		}

		// written: bound as u0, u1 .., and for reading from then on, until the frame's end
		void Dispatch(const Id& shader, const Words& constants, std::initializer_list<Binding> read, std::initializer_list<const Tensor*> written,
			Size groups, uint32_t depth = 1)
		{
			std::vector<Binding> bindings(read);
			for (UINT i = 0; const Tensor* tensor : written)
				bindings.push_back({ { 'u', i++ }, *tensor });
			Record(shader, constants, bindings, groups, depth);
			Transition({ written.begin(), written.size() }, WrittenState, ReadState);
		}

		// The frame isn't the context's, who gave it waits for it
		void DispatchToFrame(const Id& shader, const Words& constants, std::initializer_list<Binding> bindings, Size groups)
		{
			Record(shader, constants, bindings, groups, 1);
		}

		void Transition(std::span<const Tensor* const> tensors, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after)
		{
			std::vector<D3D12_RESOURCE_BARRIER> barriers(tensors.size());
			for (size_t i = 0; i < tensors.size(); i++)
			{
				barriers[i].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
				barriers[i].Transition = { tensors[i]->resource.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, before, after };
			}
			cmdList->ResourceBarrier(UINT(barriers.size()), barriers.data());
		}

		// The first count uints of a buffer
		void Clear(const Tensor& buffer, uint32_t count)
		{
			View view = buffer;
			view.count = count;
			const auto [cpu, gpu] = Slots(1);
			const auto hidden = context.clearHeap->GetCPUDescriptorHandleForHeapStart();
			DescribeWritten(context.device.Get(), view, cpu);
			DescribeWritten(context.device.Get(), view, hidden);

			D3D12_RESOURCE_BARRIER barrier{};
			barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
			barrier.UAV.pResource = view.resource;
			constexpr UINT Zero[4]{};
			cmdList->ResourceBarrier(1, &barrier);
			cmdList->ClearUnorderedAccessViewUint(gpu, hidden, view.resource, Zero, 0, nullptr);
			cmdList->ResourceBarrier(1, &barrier);
		}

	private:
		// Descriptors side by side
		std::pair<D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_GPU_DESCRIPTOR_HANDLE> Slots(uint32_t count)
		{
			if (next + count > first + DescriptorsPerEvaluation)
			{
				Log::ErrorCounted("XeFG: a frame takes more than {} descriptors", DescriptorsPerEvaluation);
				next = first;
			}
			const UINT64 offset = UINT64(std::exchange(next, next + count)) * context.descriptorSize;
			auto cpu = context.heap->GetCPUDescriptorHandleForHeapStart();
			auto gpu = context.heap->GetGPUDescriptorHandleForHeapStart();
			cpu.ptr += SIZE_T(offset);
			gpu.ptr += offset;
			return { cpu, gpu };
		}

		void Record(const Id& shader, const Words& constants, std::span<const Binding> bindings, Size groups, uint32_t depth)
		{
			const Pipeline& pipeline = context.pipelines->made.at(shader);
			if (constants.words.size() != pipeline.constants)
				return Log::ErrorCounted("XeFG: its shader {} takes {} root constants, not {}", shader.size, pipeline.constants, constants.words.size());

			cmdList->SetComputeRootSignature(pipeline.rootSignature.Get());
			cmdList->SetPipelineState(pipeline.state.Get());
			cmdList->SetComputeRoot32BitConstants(pipeline.constantsAt, UINT(constants.words.size()), constants.words.data(), 0);

			for (const auto& [parameter, registers] : pipeline.tables)
			{
				auto [cpu, gpu] = Slots(uint32_t(registers.size()));
				cmdList->SetComputeRootDescriptorTable(parameter, gpu);
				for (const Register& at : registers)
				{
					const auto binding = std::ranges::find(bindings, at, &Binding::at);
					if (binding == bindings.end())
						Log::ErrorCounted("XeFG: nothing for {}{} of its shader {}", at.kind, at.number, shader.size);
					else if (at.kind == 'u')
						DescribeWritten(context.device.Get(), binding->view, cpu);
					else
						DescribeRead(context.device.Get(), binding->view, cpu);
					cpu.ptr += context.descriptorSize;
				}
			}

			cmdList->Dispatch(groups.x, groups.y, depth);
		}

		Context& context;
		ID3D12GraphicsCommandList* cmdList;
		uint32_t first, next; // descriptor
	};

	constexpr Register T(UINT i) { return { 't', i }; }
	constexpr Register B(UINT i) { return { 'b', i }; }

	// The motion from both real frames to the generated one, without the game's vectors: a coarse flow net on 1/16 of the image's size, then
	// a second net that corrects it on 1/4
	void RecordFlow(Context& context, Recorder& recorder, const Grids& grids, const xefgd_resource_t& previous,
		const xefgd_resource_t& nextFrame, const xefgd_resource_t& depth, uint32_t splatWords, float time)
	{
		const bool multiFrame = context.MultiFrame();
		const auto& network = context.network->numbers;
		const uint32_t layers = context.FlowLayers();
		const uint32_t coarseCell = multiFrame ? 2 : 4, refineCell = multiFrame ? 4 : 8;
		constexpr uint32_t Cells = 32; // no shader but the refinement net's first reads these
		const uint32_t timeByte = uint32_t(time * 127.0f);

		// For all frames of the pair. The state follows what is recorded: a list that never runs leaves it wrong, as XeFG's own does
		const Context::Pair pair{ previous.pResource, nextFrame.pResource, SizeOf(previous.base), SizeOf(nextFrame.base), SizeOf(nextFrame.size) };
		if (context.features != pair)
		{
			const Tensor* const features[] = { &context.coarseFeatures, &context.fineFeatures, &context.lowDepth };
			if (context.features.next)
				recorder.Transition({ features, multiFrame ? 3u : 2u }, ReadState, WrittenState);
			context.features = pair;
			recorder.Dispatch(Features, Words() << previous.base << previous.size << nextFrame.base << nextFrame.size << grids.padding,
				{ { T(0), Texture(previous) }, { T(1), Texture(nextFrame) } }, { &context.coarseFeatures, &context.fineFeatures },
				DivideUp(grids.quarter, 8));
			if (multiFrame)
				recorder.Dispatch(LowerDepth, Words() << depth.base << depth.size << grids.quarter,
					{ { T(0), Texture(depth) } }, { &context.lowDepth }, DivideUp(grids.quarter, 8));
		}

		// For the splat, which comes later. XeFG does it here, and between two passes it costs least
		recorder.Clear(context.splat, splatWords);
		if (multiFrame)
			recorder.Clear(context.uncovered, grids.rowQuarter * grids.quarter.y * 2);

		// A convolution's shader. For model 18 by the power of two its sums are divided by, model 16 has more of them
		const auto shaderOf = [&](bool refine, uint32_t i, int32_t shift) -> const Id&
			{
				const auto& set = refine ? context.flowShaders->refine : context.flowShaders->coarse;
				if (!multiFrame)
					return set[i < 2 ? i : shift == 15 ? 2 : 3];
				if (i == 0)
					return refine ? Port::RefineIn : Port::CoarseIn;
				if (i == 1)
					return refine ? set[1] : Port::CoarseDown;
				if (refine)
					return shift == 14 ? set[3] : Port::Refine13;
				return shift == 15 ? set[2] : shift == 13 ? Port::Coarse13 : Port::Coarse12;
			};
		// Convolution i of a net from source, whose texture has inputTexture pixels
		using Net = Tensor[Weights::MostFlowLayers];
		const auto conv = [&](bool refine, const Net& net, uint32_t i, const View& source, const View& second,
			Size inputTexture, Size inputSize, Size outputSize, Size offset, uint32_t cell)
			{
				const uint32_t layer = (refine ? Weights::RefineIn : Weights::CoarseIn) + i;
				const auto& numbers = network.layers[layer];
				const auto& views = context.layers[layer];
				recorder.Dispatch(shaderOf(refine, i, numbers.shift), Words() << inputTexture << inputSize << outputSize << offset << cell
					<< numbers.positive << (numbers.shift | numbers.shift << 8) << timeByte, { { T(0), source }, { T(1), views.weights },
					{ T(2), views.biases }, { T(3), views.scales }, { T(4), second } }, { &net[i] }, DivideUp(outputSize, 8), net[i].view.count);
			};
		// A net's layers after the first, which is as large as before
		const auto rest = [&](bool refine, const Net& net, Size before, Size size)
			{
				const auto texture = [](Size s, uint32_t rows) { return Size{ RoundUp(s.x, rows), s.y + 1 }; };
				conv(refine, net, 1, net[0], {}, texture(before, 8), before, size, {}, Cells);
				for (uint32_t i = 2; i < layers; i++)
					conv(refine, net, i, net[i - 1], {}, texture(size, i == 2 ? 8 : 16), size, size, {}, Cells);
			};
		const auto head = [&](const Id& shader, Weights::Layer layer, const Net& net, Size size, uint32_t cells, Size target, const Tensor& output)
			{
				const auto& numbers = network.layers[layer];
				const auto& views = context.layers[layer];
				const Words words = Words() << RoundUp(size.x, 16) << size.y + 1 << cells << target.y << target << Cells << numbers.positive
					<< numbers.shift;
				// Model 18's adds the net's second layer
				if (multiFrame)
					recorder.Dispatch(shader, words, { { T(0), net[layers - 1] }, { T(1), views.weights }, { T(2), views.biases } }, { &output },
						DivideUp(size, 8));
				else
					recorder.Dispatch(shader, words, { { T(0), net[layers - 1] }, { T(1), net[1] }, { T(2), views.weights }, { T(3), views.biases } },
						{ &output }, DivideUp(size, 8));
			};

		conv(false, context.coarse, 0, context.coarseFeatures, {}, grids.sixteenth, grids.sixteenth, grids.thirtySecond, grids.coarsePadding,
			coarseCell);
		rest(false, context.coarse, grids.thirtySecond, grids.sixtyFourth);
		head(multiFrame ? Port::CoarseHead : CoarseHead, Weights::CoarseHead, context.coarse, grids.sixtyFourth, grids.rowThirtySecond,
			grids.thirtySecond, context.coarseHead);
		recorder.Dispatch(multiFrame ? Port::CoarseUp1 : CoarseUp1, (Words() << grids.rowThirtySecond << grids.thirtySecond.y << grids.thirtySecond
			<< grids.rowSixteenth << grids.sixteenth.y << grids.sixteenth).Ratio(grids.thirtySecond, grids.sixteenth)
			.Ratio(grids.sixteenth, grids.thirtySecond) << grids.rowThirtySecond, { { T(0), context.coarseHead } }, { &context.coarseUp1 },
			DivideUp(grids.sixteenth, 8));
		recorder.Dispatch(multiFrame ? Port::CoarseUp2 : CoarseUp2, (Words() << grids.rowSixteenth << grids.sixteenth.y << grids.sixteenth
			<< grids.rowQuarter << grids.quarter.y + 1 << grids.quarter << Size()).Ratio(grids.sixteenth, grids.quarter)
			.Ratio(grids.quarter, grids.sixteenth), { { T(0), context.coarseUp1 } }, { &context.coarseUp2 }, DivideUp(grids.quarter, 8));

		recorder.Dispatch(multiFrame ? Port::Warp : Warp, Words() << grids.quarter << grids.rowQuarter << grids.quarter.y + 1,
			{ { T(0), context.fineFeatures }, { T(1), context.coarseUp2 } }, { &context.warp }, DivideUp(grids.quarter, 8));

		conv(true, context.refine, 0, context.coarseUp2, context.warp, { grids.rowQuarter, grids.quarter.y + 1 }, grids.quarter, grids.eighth, {},
			refineCell);
		rest(true, context.refine, grids.eighth, grids.sixteenth);
		head(multiFrame ? Port::RefineHead : RefineHead, Weights::RefineHead, context.refine, grids.sixteenth, grids.rowEighth, grids.eighth,
			context.refineHead);
		recorder.Dispatch(multiFrame ? Port::FlowUp : FlowUp, (Words() << grids.rowEighth << grids.eighth.y << grids.eighth << grids.rowQuarter
			<< grids.quarter.y << grids.quarter).Ratio(grids.eighth, grids.quarter).Ratio(grids.quarter, grids.eighth) << grids.rowQuarter,
			{ { T(0), context.refineHead }, { T(1), context.coarseUp2 } }, { &context.flow }, DivideUp(grids.quarter, 8));
	}

	// Which images show what at the frame's end
	struct Ui
	{
		uint32_t mode = 0;
		bool hudlessNetwork = false; // the network sees the images without UI
	};

	// xefgd_init_params_t::uiMode, after 0 (by the inputs there are)
	enum UiMode : uint32_t
	{
		NoUi = 1,
		BackBufferUi = 2,
		HudlessUi = 3,
		BackBufferHudless = 4,
		BackBufferHudlessUi = 5,
	};

	const xefgd_resource_t& NetworkImage(const xefgd_frame_t& frame, const Ui& ui)
	{
		return ui.hudlessNetwork ? frame.hudlessColor : frame.backBuffer;
	}

	void RecordFrame(Context& context, ID3D12GraphicsCommandList* cmdList, const xefgd_exec_params_t& params, const Ui& ui, uint32_t index,
		float time)
	{
		const auto& previous = params.prev;
		const auto& next = params.next;
		const auto& previousImage = NetworkImage(previous, ui);
		const auto& nextImage = NetworkImage(next, ui);
		const Size image = SizeOf(next.backBuffer.size), vectorSize = SizeOf(next.motionVectors.size);
		const Size cells{ (std::min)(image.x, vectorSize.x), (std::min)(image.y, vectorSize.y) };
		const Grids grids(image);
		const View vectors = Texture(next.motionVectors), depth = Texture(next.depth);
		const float vectorScale[2] = { next.motionVectorScale[0] * (1.0f - time), next.motionVectorScale[1] * (1.0f - time) };
		Recorder recorder(context, cmdList);

		if (index == 0)
			context.features.size = {}; // a new pair, even if its textures are the ones of the pair before the last
		const bool multiFrame = context.MultiFrame();
		RecordFlow(context, recorder, grids, previousImage, nextImage, next.depth, cells.Count() * 2, time);

		// The game's vectors at the frame's time
		recorder.Dispatch(Splats[context.variant.inverted], Words() << vectorSize << cells << vectorScale << next.motionVectors.base << next.depth.base,
			{ { T(0), vectors }, { T(1), depth } }, { &context.splat }, DivideUp(vectorSize, 8));
		// What of the scene the flows uncover between the two real frames
		constexpr float QuarterCell = 4.0f;
		if (multiFrame)
			recorder.Dispatch(Uncovered, (Words() << grids.quarter).Ratio(grids.eighth, image) << grids.rowQuarter << QuarterCell,
				{ { T(0), context.lowDepth }, { T(1), context.flow } }, { &context.uncovered }, DivideUp(grids.quarter, 8));

		// The candidates, and the U-Net's input
		constexpr Size One{ 1, 1 };
		const auto textureOf = [](const xefgd_resource_t& texture)
			{
				const auto desc = texture.pResource->GetDesc();
				return Size{ uint32_t(desc.Width), desc.Height };
			};
		const Size half = context.unetSizes[0], padded = context.unetPadded[0];
		const bool small = vectorSize.x < image.x && vectorSize.y < image.y;
		Words stem;
		stem << previousImage.base << previousImage.size << nextImage.base << nextImage.size;
		for (const Size size : { image, vectorSize, cells })
			(stem << size).Ratio(One, size);
		(stem << vectorScale << next.jitterOffset << previous.jitterOffset).Ratio(image, vectorSize) << DivideUp(image, 2)
			<< (multiFrame ? Size{ padded.x + 2, padded.y + 2 } : half) << next.motionVectors.base << next.depth.base << grids.quarter;
		(stem << image).Ratio(One, image).Ratio(One, textureOf(previousImage)).Ratio(One, textureOf(nextImage));
		const auto sameSize = uint32_t(vectorSize == image);
		if (multiFrame)
			stem << grids.rowQuarter << 0u << sameSize << time << QuarterCell;
		else
			stem << grids.rowQuarter << QuarterCell << 0u << sameSize << time;

		const auto& stemLayer = context.layers[Weights::Stem];
		const auto& warped = context.warped;
		if (multiFrame)
			// It writes zeros behind the image
			recorder.Dispatch(Port::Stems[context.variant.tenBit][context.variant.inverted], stem, { { T(0), context.flow }, { T(8), context.splat },
				{ T(9), context.uncovered }, { T(2), Texture(previousImage) }, { T(3), Texture(nextImage) }, { T(4), vectors }, { T(6), depth },
				{ T(7), { context.dither.Get(), View::Texture, DXGI_FORMAT_R8_UNORM } }, { B(1), context.zeros }, { B(2), stemLayer.weights }, { B(3), stemLayer.scales },
				{ B(4), stemLayer.biases } }, { &context.stem, &warped[0], &warped[1], &warped[2], &warped[3] }, DivideUp(padded, Size{ 8, 16 }));
		else
			recorder.Dispatch(StemFor(context.variant, small), stem, { { T(0), context.flow }, { T(8), context.splat }, { T(2), Texture(previousImage) },
				{ T(3), Texture(nextImage) }, { T(4), vectors }, { T(5), depth }, { T(6), { context.dither.Get(), View::Texture, DXGI_FORMAT_R8_UNORM } },
				{ B(1), context.zeros }, { B(2), stemLayer.weights }, { B(3), stemLayer.scales }, { B(4), stemLayer.biases } },
				{ &context.stem, &warped[0], &warped[1], &warped[2], &warped[3] }, DivideUp(half, Size{ 8, 16 }));

		// The U-Net
		for (uint32_t i = 0; i < UNetLayers; i++)
		{
			const auto& layer = UNet[i];
			const auto& views = context.layers[Weights::UNet0 + i];
			const Tensor& before = i == 0 ? context.stem : context.unet[i - 1];
			const Tensor& skip = layer.skip == NoSkip ? before : layer.skip == StemSkip ? context.stem : context.unet[layer.skip];
			const Size size = context.UNetSize(i, layer.outputScale <= layer.inputScale);
			// The last two words aren't read
			recorder.Dispatch(layer.shader, Words() << size << Size(), { { T(0), before }, { T(1), views.weights }, { T(2), views.scales },
				{ T(3), views.biases }, { T(4), skip } }, { &context.unet[i] }, DivideUp(size, layer.pixels));
		}

		// The frame. What it shows of a real one is from the nearer
		const auto& nearer = 2 * (index + 1) < params.numInterpolatedFrames + 1 ? previous : next;
		const bool hasUi = previous.uiTexture.pResource && next.uiTexture.pResource;
		const auto& blendLayer = context.layers[Weights::Blend];
		const auto baseOf = [](const xefgd_resource_t& texture) { return texture.pResource ? texture.base : xefgd_2d_t{}; };
		// XeFG takes all bases from the next frame, also for what is the previous one's
		recorder.DispatchToFrame(Blends[context.variant.tenBit], Words() << next.backBuffer.base << baseOf(next.uiTexture) << baseOf(next.hudlessColor)
			<< nextImage.base << params.pOutputBases[index] << half << image << ui.mode << uint32_t(debugLines) << index << half.x,
			{ { T(0), context.unet[UNetLayers - 1] }, { T(1), warped[0] }, { T(2), warped[1] }, { T(3), warped[2] }, { T(4), warped[3] },
				{ T(5), blendLayer.weights }, { T(6), blendLayer.scales }, { T(7), blendLayer.biases }, { T(8), Texture(NetworkImage(nearer, ui)) },
				{ T(9), Texture(hasUi ? nearer.uiTexture : nearer.backBuffer) }, { T(10), Texture(nearer.backBuffer) },
				{ T(11), Texture(previousImage) }, { T(12), Texture(nextImage) },
				{ { 'u', 0 }, { params.ppOutputs[index], View::Texture, context.format } } }, DivideUp(image, 8));

		recorder.Transition(std::vector<const Tensor*>(context.perFrame.begin(), context.perFrame.end()), ReadState, WrittenState);
	}

	// ---- libxess_fg.dll

	constexpr const char* DllName = "libxess_fg.dll";

	// The dll in a folder. Linux knows upper from lower case, who put it there may not
	std::filesystem::path DllIn(const std::filesystem::path& folder)
	{
		std::error_code error;
		if (std::filesystem::is_regular_file(folder / DllName, error))
			return folder / DllName;
		for (auto entry = std::filesystem::directory_iterator(folder, error); !error && entry != std::filesystem::directory_iterator();
			entry.increment(error))
			if (strcasecmp(entry->path().filename().c_str(), DllName) == 0)
				return entry->path();
		return {};
	}

	// Next to this library, else in <folder> when this is in <folder>/custom/<any name>/dlssg
	std::vector<std::filesystem::path> DllPaths()
	{
		std::vector<std::filesystem::path> paths;
		const auto own = ThisModulePath().parent_path(), custom = own.parent_path().parent_path();
		if (auto path = DllIn(own); !path.empty())
			paths.push_back(std::move(path));
		if (strcasecmp(own.filename().c_str(), "dlssg") == 0 && strcasecmp(custom.filename().c_str(), "custom") == 0)
			if (auto path = DllIn(custom.parent_path()); !path.empty())
				paths.push_back(std::move(path));
		return paths;
	}

	// All of a file, nothing if that fails
	std::vector<uint8_t> ReadFile(const std::filesystem::path& path)
	{
		constexpr std::streamoff Largest = 256 << 20;
		std::ifstream file(path, std::ios::binary | std::ios::ate);
		const auto size = file ? std::streamoff(file.tellg()) : 0;
		std::vector<uint8_t> bytes(size > 0 && size <= Largest ? size_t(size) : 0);
		file.seekg(0);
		file.read(reinterpret_cast<char*>(bytes.data()), std::streamsize(bytes.size()));
		return file ? bytes : std::vector<uint8_t>();
	}

	// The file's version, from its resources
	void ReadVersion(std::span<const uint8_t> file, XeFG::LibraryInfo& info)
	{
		constexpr uint32_t Start[] = { 0xFEEF04BD, 0x00010000 }; // of a VS_FIXEDFILEINFO, the file's version follows
		for (size_t at = 0; at + 16 <= file.size(); at += 4)
			if (memcmp(&file[at], Start, sizeof(Start)) == 0)
			{
				uint16_t version[4];
				memcpy(version, &file[at + sizeof(Start)], sizeof(version));
				info.major = version[1], info.minor = version[0], info.patch = version[3];
				return;
			}
	}

	// ---- What Execute is asked for

	// Whether the camera turned so far that nothing is where it was
	bool IsSceneCut(const float (&previous)[16], const float (&next)[16])
	{
		constexpr float Threshold = 0.7f;
		constexpr uint32_t X = 2, Y = 6, Z = 10; // the forward axis

		if (previous[X] == 0 && previous[Y] == 0 && previous[Z] == 0 && next[X] == 0 && next[Y] == 0 && next[Z] == 0)
			return false;

		return (previous[Y] * next[Y] + previous[X] * next[X]) + previous[Z] * next[Z] < Threshold;
	}

	// Shows the next real frame instead
	void RecordSceneCut(ID3D12GraphicsCommandList* cmdList, const xefgd_exec_params_t& params, uint32_t first, uint32_t count)
	{
		for (uint32_t i = first; i < first + count; i++)
			Copy(cmdList, params.ppOutputs[i], WrittenState, params.next.backBuffer.pResource, ReadState);
	}

	bool IsValid(const xefgd_frame_t& frame)
	{
		const auto empty = [](const xefgd_resource_t& texture) { return texture.pResource && (texture.size.x == 0 || texture.size.y == 0); };
		const auto other = [&](const xefgd_resource_t& texture)
			{ return texture.pResource && SizeOf(texture.size) != SizeOf(frame.backBuffer.size); };

		return frame.backBuffer.pResource && frame.motionVectors.pResource && frame.depth.pResource && !empty(frame.backBuffer) &&
			!empty(frame.motionVectors) && !empty(frame.depth) && SizeOf(frame.motionVectors.size) == SizeOf(frame.depth.size) &&
			!other(frame.hudlessColor) && !other(frame.uiTexture) && frame.motionVectorScale[0] != 0 && frame.motionVectorScale[1] != 0;
	}

	bool HasOutputs(const xefgd_exec_params_t& params)
	{
		if (!params.ppOutputs || !params.pOutputBases || params.numInterpolatedFrames == 0 || params.numInterpolatedFrames > MaxFrames)
			return false;
		const std::span outputs(params.ppOutputs, params.numInterpolatedFrames);
		return std::ranges::all_of(outputs, [&](ID3D12Resource* output) { return output && std::ranges::count(outputs, output) == 1; });
	}

	xefgd_result_t PickUi(const xefgd_init_params_t& init, const xefgd_exec_params_t& params, Ui& ui)
	{
		const bool hasUi = params.prev.uiTexture.pResource && params.next.uiTexture.pResource;
		const bool hasHudless = params.prev.hudlessColor.pResource && params.next.hudlessColor.pResource;
		const uint32_t asked = init.uiMode;

		if (((asked == BackBufferUi || asked == HudlessUi || asked == BackBufferHudlessUi) && !hasUi) ||
			((asked == HudlessUi || asked == BackBufferHudless || asked == BackBufferHudlessUi) && !hasHudless))
			return MissingUiInputs;

		if (!params.uiCompositionEnabled)
			ui.mode = NoUi;
		else if (asked != XEFGD_UI_MODE_AUTO)
			ui.mode = asked;
		else if (hasHudless)
			ui.mode = hasUi ? HudlessUi : BackBufferHudless;
		else
			ui.mode = hasUi ? BackBufferUi : NoUi;

		// 8 bits of UI over a 10-bit frame would band
		const auto tenBit = [](const xefgd_resource_t& texture)
			{ return TypedFormat(texture.pResource->GetDesc().Format) == DXGI_FORMAT_R10G10B10A2_UNORM; };
		if (ui.mode == HudlessUi && tenBit(params.next.backBuffer) && !tenBit(params.next.uiTexture))
			ui.mode = BackBufferHudless;

		ui.hudlessNetwork = ui.mode == HudlessUi || ui.mode == BackBufferHudless || ui.mode == BackBufferHudlessUi;
		return XEFGD_RESULT_SUCCESS;
	}
} // namespace

// The shaders of xefg_mfg_programs that are wanted, whatever their files are called. Fewer where some aren't there
static StockShaders::Shaders ReadPrograms(const std::filesystem::path& folder, const std::vector<Id>& wanted)
{
	StockShaders::Shaders found;
	std::error_code error;
	for (auto entry = std::filesystem::directory_iterator(folder, error); !error && entry != std::filesystem::directory_iterator(); entry.increment(error))
	{
		std::error_code unknown;
		const auto size = entry->file_size(unknown);
		if (unknown || std::ranges::none_of(wanted, [&](const Id& id) { return id.size == size; }))
			continue;
		auto shader = ReadFile(entry->path());
		const Id id{ uint32_t(shader.size()), StockShaders::HashOf(shader) };
		if (std::ranges::find(wanted, id) != wanted.end())
			found.try_emplace(id, std::move(shader));
	}
	return found;
}

static std::unique_ptr<Network> ReadMultiFrame(std::span<const uint8_t> file, std::string& error)
{
	constexpr auto Model = Weights::Model::MultiFrame;
	const auto folder = ThisModulePath().parent_path() / "xefg_mfg_programs";
	const auto wanted = PortShaders();
	auto read = std::make_unique<Network>();
	read->model = Model;
	read->shaders = ReadPrograms(folder, wanted);
	if (read->shaders.size() < wanted.size())
	{
		error = std::format("{} of its {} shaders are in {}", read->shaders.size(), wanted.size(), folder.string());
		return nullptr;
	}

	auto numbers = Weights::Read(file, Model, error);
	if (!numbers)
		return nullptr;
	read->numbers = std::move(*numbers);
	auto stock = StockShaders::Unpack(file, StockShadersOf(Model), error);
	if (stock.empty())
		return nullptr;
	read->shaders.merge(stock);
	return read;
}

bool XeFG::Load()
{
	static const bool loaded = []
		{
			const auto paths = DllPaths();
			for (const auto& path : paths)
			{
				Log::Info("Reading XeFG from {}", path.string());
				const auto bytes = ReadFile(path);
				std::string error = "can't read the file";
				auto read = bytes.empty() ? std::nullopt : Weights::Read(bytes, Weights::Model::Default, error);
				if (read)
				{
					defaultNetwork.shaders = StockShaders::Unpack(bytes, StockShadersOf(Weights::Model::Default), error);
					if (!defaultNetwork.shaders.empty())
					{
						defaultNetwork.numbers = std::move(*read);
						library.path = path;
						ReadVersion(bytes, library);
						Log::Info("XeFG {}.{}.{}: its network and {} shaders", library.major, library.minor, library.patch, defaultNetwork.shaders.size());
						multiFrameNetwork = ReadMultiFrame(bytes, noMultiFrame);
						if (multiFrameNetwork)
							noMultiFrame.clear();
						Log::Info("Model 16: {}", multiFrameNetwork ? "there" : noMultiFrame);
						state = LoadState::Loaded;
						return true;
					}
				}

				Log::Warn("Not this one: {}", error);
			}

			if (paths.empty())
				Log::Error("There is no libxess_fg.dll next to {} or in the folder that has custom in it", ThisModulePath().string());
			else
				Log::Error("No libxess_fg.dll with the network that is known here. 1.3.1 and 1.3.4 have it");
			state = LoadState::Failed;
			return false;
		}();

	return loaded;
}

XeFG::LoadState XeFG::State() { return state; }
const XeFG::LibraryInfo& XeFG::Library() { return library; }
std::string XeFG::WithoutMultiFrame() { return state == LoadState::Loaded ? noMultiFrame : "XeFG isn't loaded yet"; }
void XeFG::SetDebugLines(bool enable) { debugLines = enable; }

void XeFG::Prepare(ID3D12Device* device, bool multiFrame)
{
	if (!Load())
		return;
	const ULONGLONG start = GetTickCount64();
	// The most usual ones: no jitter in the vectors, near is 1
	const auto& network = multiFrame && multiFrameNetwork ? *multiFrameNetwork : defaultNetwork;
	CreatePipelines(device, *PipelinesOf(device), network.shaders, ShadersFor(device, network.model, { false, true, false }));
	Log::Info("XeFG: pipelines created in {} ms", GetTickCount64() - start);
}

void XeFG::Release(ID3D12Device* device)
{
	std::scoped_lock guard(pipelinesLock);
	pipelines.erase(device);
}

xefgd_result_t XeFG::CreateContext(ID3D12Device* device, const xefgd_init_params_t& params, xefgd_handle_t* handle)
{
	if (!Load())
		return Failed;

	const DXGI_FORMAT format = TypedFormat(DXGI_FORMAT(params.backBufferFormat));
	if (params.maxInterpolatedFrames == 0 || params.maxInterpolatedFrames > MaxFrames || params.uiMode > BackBufferHudlessUi ||
		(format != DXGI_FORMAT_R8G8B8A8_UNORM && format != DXGI_FORMAT_B8G8R8A8_UNORM && format != DXGI_FORMAT_R10G10B10A2_UNORM) ||
		(params.initFlags & ~(XEFGD_INIT_FLAG_INVERTED_DEPTH | XEFGD_INIT_FLAG_JITTERED_MV)) ||
		(params.multiFrame && (!multiFrameNetwork || (params.initFlags & XEFGD_INIT_FLAG_JITTERED_MV))))
	{
		Log::Error("XeFG: can't be created with format {}, flags {:X}, UI mode {}, {} frames, model {}", params.backBufferFormat, params.initFlags,
			params.uiMode, params.maxInterpolatedFrames, params.multiFrame ? 16 : 18);
		return InvalidArgument;
	}

	auto context = std::make_unique<Context>();
	context->device = device;
	context->params = params;
	context->format = format;
	context->network = params.multiFrame ? multiFrameNetwork.get() : &defaultNetwork;
	context->variant = { format == DXGI_FORMAT_R10G10B10A2_UNORM, (params.initFlags & XEFGD_INIT_FLAG_INVERTED_DEPTH) != 0,
		(params.initFlags & XEFGD_INIT_FLAG_JITTERED_MV) != 0 };
	context->flowShaders = IsAmd(device) && !params.multiFrame ? &AmdFlow : &OtherFlow;
	context->pipelines = PipelinesOf(device);

	if (params.outputResolution.x == 0 || params.outputResolution.y == 0 ||
		!CreatePipelines(device, *context->pipelines, context->network->shaders, ShadersFor(device, context->network->model, context->variant)) || !CreateHeaps(*context) ||
		!CreateTensors(*context) || !UploadNumbers(*context))
		return Failed;

	NetworkPort::ContextCreated(device);
	*handle = reinterpret_cast<xefgd_handle_t>(context.release());
	return XEFGD_RESULT_SUCCESS;
}

xefgd_result_t XeFG::Execute(xefgd_handle_t handle, ID3D12GraphicsCommandList* cmdList, const xefgd_exec_params_t& params, float time)
{
	Context& context = *From(handle);
	if (!IsValid(params.prev) || !IsValid(params.next))
		return InvalidArgument;

	const Size image = SizeOf(params.next.backBuffer.size), largest = SizeOf(context.params.outputResolution);
	if (SizeOf(params.prev.backBuffer.size) != image || image.x > largest.x || image.y > largest.y)
		return SizesDiffer;
	if (!HasOutputs(params))
		return InvalidArgument;

	Ui ui;
	if (const auto result = PickUi(context.params, params, ui); result != XEFGD_RESULT_SUCCESS)
		return result;

	const uint32_t frames = params.numInterpolatedFrames;
	const uint32_t first = params.frameCount ? params.firstFrameIndex : 0, count = params.frameCount ? params.frameCount : frames;
	if (first >= frames || count > frames - first)
		return InvalidArgument;

	if (IsSceneCut(params.prev.viewMatrix, params.next.viewMatrix))
	{
		RecordSceneCut(cmdList, params, first, count);
		return XEFGD_RESULT_SUCCESS;
	}

	ID3D12DescriptorHeap* const heaps[] = { context.heap.Get() };
	cmdList->SetDescriptorHeaps(1, heaps);

	for (uint32_t i = first; i < first + count; i++)
	{
		// In XeFG's order, for the same last bit
		const float step = time > 0.0f && params.frameCount == 1 ? time / float(i + 1) : 1.0f / float(frames + 1);
		RecordFrame(context, cmdList, params, ui, i, float(i + 1) * step);
	}

	return XEFGD_RESULT_SUCCESS;
}

void XeFG::Destroy(xefgd_handle_t handle) { delete From(handle); }
