#pragma once

// The scene of bridge_games.h in a Direct3D 12 game that has FSR 2 in its engine: no dll that could be hooked, only passes on the game's own list. They
// do what FSR 2's do as far as anybody can tell from outside, which is who reads and writes what, in which sizes and with which numbers. The picture
// itself is only stretched, and a corner of it has a color of its own, by which it can be told from what super resolution makes in its place.
// Included by standalone_test.cpp, 64-bit only.

constexpr char kBuiltShader[] = R"(
cbuffer Numbers : register(b0)
{
	int2 renderSize, mostSize, displaySize, colorSize, mipSize;
	int mip, frame;
	float4 toDepth;
	float2 jitter, vectorScale, ratio, rest;
};
Texture2D<float4> t0 : register(t0);
Texture2D<float4> t1 : register(t1);
Texture2D<float4> t2 : register(t2);
Texture2D<float4> t3 : register(t3);
RWTexture2D<float4> u0 : register(u0);
RWTexture2D<float4> u1 : register(u1);

[numthreads(8, 8, 1)] void PyramidCs(uint2 id : SV_DispatchThreadID)
{
	u0[id] = dot(t0.Load(int3(id * 2u, 0)).rgb, 0.333);
	if (!any(id))
		u1[id] = 1.0;
}
[numthreads(8, 8, 1)] void PrepareCs(uint2 id : SV_DispatchThreadID)
{
	u0[id] = t0.Load(int3(id, 0));
	u1[id] = t1.Load(int3(id, 0));
}
[numthreads(8, 8, 1)] void AccumulateCs(uint2 id : SV_DispatchThreadID)
{
	const int3 at = int3((float2(id) + 0.5) * ratio + jitter, 0);
	const bool never = t2.Load(at).x > 2.0 || abs(t1.Load(at).x) > 1e3;
	u0[id] = never ? t3.Load(int3(id, 0)) : t0.Load(at);
}
[numthreads(16, 16, 1)] void SharpenCs(uint2 id : SV_DispatchThreadID)
{
	u0[id] = all(int2(id) >= displaySize - 4) ? float4(1, 0, 1, 1) : t0.Load(int3(id, 0));
}
)";

class BuiltGame final : public BridgeGame12
{
public:
	uint32_t own = 0u, taken = 0u, wrong = 0u; // pictures from the game's own last pass, from another's, and those whose plain ground hasn't its color

	bool Frame(int x) override
	{
		bar = x;
		return BridgeGame12::Frame(x);
	}

protected:
	bool Ready() override
	{
		D3D12_DESCRIPTOR_RANGE ranges[2]{ { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, kReads, 0, 0, 0 }, { D3D12_DESCRIPTOR_RANGE_TYPE_UAV, kWrites, 0, 0, kReads } };
		D3D12_ROOT_PARAMETER p[2]{};
		p[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
		p[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
		p[1].DescriptorTable = { 2, ranges };
		const D3D12_ROOT_SIGNATURE_DESC desc{ 2, p, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE };
		const D3D12_DESCRIPTOR_HEAP_DESC h{ D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 3u * kPasses * kViews, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0 };
		ComPtr<ID3DBlob> blob, error;
		if (FAILED(D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &error)) ||
			FAILED(device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&passRoot))) || FAILED(device->CreateDescriptorHeap(&h, IID_PPV_ARGS(&views))))
			return false;
		const char* const names[kPasses] = { "PyramidCs", "PrepareCs", "AccumulateCs", "SharpenCs" };
		for (UINT i = 0; i < kPasses; ++i)
		{
			const auto code = ShaderCode(kBuiltShader, sizeof(kBuiltShader) - 1u, names[i], "cs_5_0");
			D3D12_COMPUTE_PIPELINE_STATE_DESC d{};
			d.pRootSignature = passRoot.Get();
			if (code)
				d.CS = { code->GetBufferPointer(), code->GetBufferSize() };
			if (!code || FAILED(device->CreateComputePipelineState(&d, IID_PPV_ARGS(&passes[i]))))
				return false;
		}
		return Buffer(D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, numbers) && Buffer(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, seen) &&
			SUCCEEDED(numbers->Map(0, nullptr, reinterpret_cast<void**>(&written)));
	}
	bool Sized() override
	{
		const auto make = [&](ComPtr<ID3D12Resource>& r, UINT w, UINT h, DXGI_FORMAT format, D3D12_RESOURCE_STATES state) {
			const D3D12_HEAP_PROPERTIES hp{ D3D12_HEAP_TYPE_DEFAULT };
			const D3D12_RESOURCE_DESC d{ D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, w, h, 1, 1, format, { 1, 0 }, D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS };
			return SUCCEEDED(device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, state, nullptr, IID_PPV_ARGS(r.ReleaseAndGetAddressOf())));
		};
		std::fill(std::begin(asked), std::end(asked), false);
		return make(pyramid, rw / 2u, rh / 2u, DXGI_FORMAT_R16_FLOAT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS) &&
			make(exposure, 1u, 1u, DXGI_FORMAT_R32G32_FLOAT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS) &&
			make(ownVelocity, rw, rh, DXGI_FORMAT_R16G16_FLOAT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS) &&
			make(ownDepth, rw, rh, DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS) &&
			make(images[0], width, height, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE) &&
			make(images[1], width, height, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
	}
	void Upscale(UINT i, std::pair<float, float> jitter) override
	{
		if (asked[i]) // the graphics card is through with it
			Look(i);
		const struct
		{
			int32_t render[2], most[2], display[2], color[2], mipSize[2], mip, frame;
			float toDepth[4], jitter[2], scale[2], ratio[2], rest[2];
		} n{ { static_cast<int>(rw), static_cast<int>(rh) }, { static_cast<int>(rw), static_cast<int>(rh) }, { static_cast<int>(width), static_cast<int>(height) },
			{ static_cast<int>(rw), static_cast<int>(rh) }, { static_cast<int>(rw / 2u), static_cast<int>(rh / 2u) }, 4, static_cast<int>(bridge.calls), { 0.0f, 0.5f, 1.0f, 1.0f },
			{ jitter.first, jitter.second }, { 1.0f, 1.0f }, { static_cast<float>(rw) / static_cast<float>(width), static_cast<float>(rh) / static_cast<float>(height) }, {} };
		static_assert(sizeof(n) == 96u);
		std::memcpy(written + i * kEach, &n, sizeof(n));
		auto& now = images[bridge.calls % 2u];
		auto& before = images[(bridge.calls + 1u) % 2u];
		++bridge.calls;

		constexpr auto kWrite = D3D12_RESOURCE_STATE_UNORDERED_ACCESS, kRead = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
		const auto move = [&](std::initializer_list<ID3D12Resource*> all, D3D12_RESOURCE_STATES from, D3D12_RESOURCE_STATES to) {
			for (ID3D12Resource* const r : all)
			{
				D3D12_RESOURCE_BARRIER b{};
				b.Transition = { r, 0, from, to };
				list->ResourceBarrier(1, &b);
			}
		};
		ID3D12DescriptorHeap* const heaps[] = { views.Get() };
		list->SetDescriptorHeaps(1, heaps);
		list->SetComputeRootSignature(passRoot.Get());
		list->SetComputeRootConstantBufferView(0, numbers->GetGPUVirtualAddress() + i * kEach);
		using View = std::pair<ID3D12Resource*, DXGI_FORMAT>;
		const auto pass = [&](UINT which, std::initializer_list<View> reads, std::initializer_list<View> writes, UINT x, UINT y) {
			const UINT step = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV), first = (i * kPasses + which) * kViews;
			auto at = views->GetCPUDescriptorHandleForHeapStart();
			auto table = views->GetGPUDescriptorHandleForHeapStart();
			at.ptr += static_cast<SIZE_T>(first) * step;
			table.ptr += static_cast<UINT64>(first) * step;
			for (UINT n = 0; n < kViews; ++n, at.ptr += step)
			{
				const bool write = n >= kReads;
				const auto& all = write ? writes : reads;
				const UINT index = write ? n - kReads : n;
				const View v = index < all.size() ? all.begin()[index] : View{ nullptr, DXGI_FORMAT_R8G8B8A8_UNORM };
				if (write)
				{
					D3D12_UNORDERED_ACCESS_VIEW_DESC d{};
					d.Format = v.second;
					d.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
					device->CreateUnorderedAccessView(v.first, nullptr, &d, at);
				}
				else
				{
					D3D12_SHADER_RESOURCE_VIEW_DESC d{};
					d.Format = v.second;
					d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
					d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
					d.Texture2D.MipLevels = 1;
					device->CreateShaderResourceView(v.first, &d, at);
				}
			}
			list->SetPipelineState(passes[which].Get());
			list->SetComputeRootDescriptorTable(1, table);
			list->Dispatch(x, y, 1);
		};
		const auto groups = [](UINT size, UINT group) { return (size + group - 1u) / group; };
		pass(0u, { { scene.Get(), DXGI_FORMAT_R8G8B8A8_UNORM } }, { { pyramid.Get(), DXGI_FORMAT_R16_FLOAT }, { exposure.Get(), DXGI_FORMAT_R32G32_FLOAT } }, groups(rw / 2u, 8u), groups(rh / 2u, 8u));
		pass(1u, { { velocity.Get(), DXGI_FORMAT_R16G16_FLOAT }, { depth.Get(), DXGI_FORMAT_R32_FLOAT } },
			{ { ownVelocity.Get(), DXGI_FORMAT_R16G16_FLOAT }, { ownDepth.Get(), DXGI_FORMAT_R32_FLOAT } }, groups(rw, 8u), groups(rh, 8u));
		move({ ownVelocity.Get(), ownDepth.Get() }, kWrite, kRead);
		move({ now.Get() }, kRead, kWrite);
		pass(2u, { { scene.Get(), DXGI_FORMAT_R8G8B8A8_UNORM }, { ownVelocity.Get(), DXGI_FORMAT_R16G16_FLOAT }, { ownDepth.Get(), DXGI_FORMAT_R32_FLOAT }, { before.Get(), DXGI_FORMAT_R16G16B16A16_FLOAT } },
			{ { now.Get(), DXGI_FORMAT_R16G16B16A16_FLOAT } }, groups(width, 8u), groups(height, 8u));
		move({ now.Get() }, kWrite, kRead);
		pass(3u, { { now.Get(), DXGI_FORMAT_R16G16B16A16_FLOAT } }, { { output.Get(), DXGI_FORMAT_R8G8B8A8_UNORM } }, groups(width, 16u), groups(height, 16u));
		move({ ownVelocity.Get(), ownDepth.Get() }, kRead, kWrite);

		// The end of a row near the bottom, to be looked at when this back buffer's turn comes again
		D3D12_TEXTURE_COPY_LOCATION to{}, from{};
		to.pResource = seen.Get();
		to.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
		to.PlacedFootprint = { static_cast<UINT64>(i) * kEach * 2u, { DXGI_FORMAT_R8G8B8A8_UNORM, kLooks, 1, 1, kEach } };
		from.pResource = output.Get();
		from.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
		const D3D12_BOX box{ width - kLooks, height - 2u, 0, width, height - 1u, 1 };
		move({ output.Get() }, kWrite, D3D12_RESOURCE_STATE_COPY_SOURCE);
		list->CopyTextureRegion(&to, 0, 0, 0, &from, &box);
		move({ output.Get() }, D3D12_RESOURCE_STATE_COPY_SOURCE, kWrite);
		asked[i] = true;
		bars[i] = bar;
	}

private:
	static constexpr UINT kPasses = 4u, kReads = 4u, kWrites = 2u, kViews = kReads + kWrites, kEach = 256u, kLooks = 64u;
	void Look(UINT i)
	{
		const D3D12_RANGE read{ static_cast<SIZE_T>(i) * kEach * 2u, static_cast<SIZE_T>(i) * kEach * 2u + kEach }, none{};
		uint8_t* data = nullptr;
		if (FAILED(seen->Map(0, &read, reinterpret_cast<void**>(&data))))
			return;
		const uint8_t* const ground = data + read.Begin;
		const uint8_t* const corner = ground + (kLooks - 2u) * 4u;
		const bool theirs = !(corner[0] > 200u && corner[1] < 50u && corner[2] > 200u);
		++(theirs ? taken : own);
		const auto is = [&](int red, int green, int blue) { return std::abs(ground[0] - red) <= 10 && std::abs(ground[1] - green) <= 10 && std::abs(ground[2] - blue) <= 10; };
		// The bar passes there after some 65 pictures. Where its edge is, super resolution makes a color between the two, within a few pixels
		const auto edge = [&](int x) { return std::abs(x - static_cast<int>(width - kLooks)) <= 6; };
		const float share = static_cast<float>(ground[0] - 16) / 224.0f;
		const bool between = theirs && (edge(bars[i]) || edge(bars[i] + kBar)) && share > -0.05f && share < 1.05f &&
			is(ground[0], static_cast<int>(32.0f + 192.0f * share), static_cast<int>(64.0f + 128.0f * share));
		wrong += !is(16, 32, 64) && !is(240, 224, 192) && !between; // the second is the bar's
		seen->Unmap(0, &none);
	}
	bool Buffer(D3D12_HEAP_TYPE type, D3D12_RESOURCE_STATES state, ComPtr<ID3D12Resource>& r)
	{
		const D3D12_HEAP_PROPERTIES hp{ type };
		const D3D12_RESOURCE_DESC d{ D3D12_RESOURCE_DIMENSION_BUFFER, 0, 6u * kEach, 1, 1, 1, DXGI_FORMAT_UNKNOWN, { 1, 0 }, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_RESOURCE_FLAG_NONE };
		return SUCCEEDED(device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, state, nullptr, IID_PPV_ARGS(&r)));
	}
	ComPtr<ID3D12RootSignature> passRoot;
	ComPtr<ID3D12PipelineState> passes[kPasses];
	ComPtr<ID3D12DescriptorHeap> views;
	ComPtr<ID3D12Resource> numbers, seen, pyramid, exposure, ownVelocity, ownDepth, images[2];
	uint8_t* written = nullptr;
	bool asked[3]{};
	int bar = 0, bars[3]{}; // where the bar is, and where it was in the pictures that are to be looked at
};

// says: whether a log has this by now, anew: the motion's record is of a picture after now, upscale: super resolution on or off
template <class Says, class Anew, class Play, class Upscale>
void BuiltChecks(BuiltGame& game, const std::wstring& motion, const Says& says, const Anew& anew, const Play& play, const Upscale& upscale)
{
	const bool found = says("motion is the game's") && anew();
	Check("the depth and the motion vectors of FSR 2 in the engine are taken", found, std::to_string(game.bridge.calls) + " pictures");
	if (!found || !play(24))
		return;
	int wall = 0, right = 0;
	std::string wrong;
	std::istringstream in(Text(motion));
	std::string line;
	while (std::getline(in, line))
	{
		float x = 0.0f, y = 0.0f, mx = 0.0f, my = 0.0f, depth = 0.0f;
		if (sscanf_s(line.c_str(), "%f,%f,%f,%f,%f", &x, &y, &mx, &my, &depth) != 5 || std::fabs(depth - (1.0f - kBarDepth)) < 0.02f)
			continue;
		++wall;
		const bool is = std::fabs(depth - (1.0f - kWallDepth)) < 0.02f && std::fabs(mx + static_cast<float>(kPan)) < 0.3f && std::fabs(my) < 0.3f;
		right += is;
		if (!is && wrong.size() < 200u)
			wrong += " " + line;
	}
	Check("the wall has its motion and its depth", wall >= 60 && right * 20 >= wall * 19, std::to_string(right) + " of " + std::to_string(wall) + wrong);
	const auto counts = [&] { return std::to_string(game.own) + " of the game's own, " + std::to_string(game.taken) + " others, " + std::to_string(game.wrong) + " wrong"; };
	Check("as long as super resolution is off the picture is the game's own", game.own >= 24u && game.taken == 0u && game.wrong == 0u, counts());
	upscale(true);
	const bool made = says("super resolution: DittoSR, 400x225 to 800x450") && play(6);
	game.own = game.taken = game.wrong = 0u;
	const bool played = made && play(16);
	Check("super resolution takes the last pass's place", played && game.taken >= 15u && game.own <= 1u && game.wrong == 0u, counts());
	upscale(false);
	// The ini is read once a second, and on a fast machine twelve pictures can take less than that
	const bool after = says("super resolution: off") && play(6);
	game.own = game.taken = game.wrong = 0u;
	const bool back = after && play(12);
	Check("switched off, the game's own is back", back && game.own == 12u && game.taken == 0u && game.wrong == 0u, counts());
}
