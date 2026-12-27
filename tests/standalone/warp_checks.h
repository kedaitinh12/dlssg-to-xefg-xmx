// SPDX-License-Identifier: GPL-3.0-or-later
//
// Frame Warp's shaders by themselves: a scene that is known in every direction, two pictures of it from a view that turns, and a frame between them
// that is turned further. What it shows is held against the scene from there. Included by standalone_test.cpp, after upscale_checks.h.

#include "../../src/standalone/Dx12.h"
#include "../../src/warp/WarpPolicy.h"

#include "XemfgHostWarpDraw.h"
#include "XemfgHostWarpTake.h"
#include "XemfgWarpHold.h"

namespace warp_checks
{
using upscale_checks::Bench;
using namespace xemfg_warp;
constexpr UINT kWidth = 640u, kHeight = 360u, kMapWidth = kWidth / 2u, kMapHeight = kHeight / 2u;
constexpr auto kRead = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
constexpr auto kWrite = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
constexpr int kSign[4] = { 600, 20, 640, 60 }; // the interface, at the edge that the scene comes in from
constexpr BYTE kSignColor = 255;

inline double Focal360() { return Focal(kHeight, 1.03); }
inline double Scene(double x, double y) { return 0.4 + 0.15 * std::sin(x / 6.0) + 0.15 * std::cos(y / 8.0) + 0.1 * std::sin((x + y) / 21.0); }
inline bool Sign(int x, int y) { return x >= kSign[0] && x < kSign[2] && y >= kSign[1] && y < kSign[3]; }

// From a view that is turned so far
using Image = std::vector<BYTE>;
inline Image Look(const Turn& view, bool sign)
{
	Image all(size_t{ kWidth } * kHeight);
	for (int y = 0; y < static_cast<int>(kHeight); ++y)
		for (int x = 0; x < static_cast<int>(kWidth); ++x)
		{
			const Place p = Turned({ x + 0.5 - kWidth * 0.5, y + 0.5 - kHeight * 0.5 }, view.right, view.down, Focal360());
			all[static_cast<size_t>(y) * kWidth + x] = sign && Sign(x, y) ? kSignColor : static_cast<BYTE>(std::lround(255.0 * Scene(p.x, p.y)));
		}
	return all;
}

// One dispatch of a shader with the textures that go into it, and what came out of its first one. Each is the red of 8 bits a channel, or 8 bits alone
struct In
{
	const Image* image;
	UINT width, height;
	bool map; // 8 bits
};
inline bool Pass(Bench& bench, const void* code, size_t bytes, const void* constants, uint32_t count, const std::vector<In>& in, uint32_t out, bool map, const float (*motion)[4], Image& got)
{
	const UINT ow = map ? kMapWidth : kWidth, oh = map ? kMapHeight : kHeight, pitch = (kWidth * 4u + 255u) & ~255u;
	const auto srvs = static_cast<uint32_t>(in.size()) + (motion ? 1u : 0u);
	ComPtr<ID3D12RootSignature> root;
	ComPtr<ID3D12PipelineState> pso;
	ComPtr<ID3D12DescriptorHeap> heap;
	D3D12_COMPUTE_PIPELINE_STATE_DESC p{};
	const D3D12_DESCRIPTOR_HEAP_DESC h{ D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, srvs + out, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0 };
	if (FAILED(xemfg_standalone::MakeRootSignature(bench.device.Get(), count, srvs, out, root)))
		return false;
	p.pRootSignature = root.Get();
	p.CS = { code, bytes };
	if (FAILED(bench.device->CreateComputePipelineState(&p, IID_PPV_ARGS(&pso))) || FAILED(bench.device->CreateDescriptorHeap(&h, IID_PPV_ARGS(&heap))))
		return false;
	const UINT size = bench.device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
	const auto view = [&](UINT n) {
		auto at = heap->GetCPUDescriptorHandleForHeapStart();
		at.ptr += static_cast<SIZE_T>(n) * size;
		return at;
	};
	const auto place = [&](ID3D12Resource* buffer, UINT64 offset, DXGI_FORMAT f, UINT tw, UINT th) {
		D3D12_TEXTURE_COPY_LOCATION at{};
		at.pResource = buffer;
		at.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
		at.PlacedFootprint.Offset = offset;
		at.PlacedFootprint.Footprint = { f, tw, th, 1u, pitch };
		return at;
	};
	const auto up = bench.Make(D3D12_HEAP_TYPE_UPLOAD, 0, 0, DXGI_FORMAT_UNKNOWN, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, UINT64{ srvs } * pitch * kHeight);
	const auto back = bench.Make(D3D12_HEAP_TYPE_READBACK, 0, 0, DXGI_FORMAT_UNKNOWN, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, UINT64{ pitch } * kHeight);
	BYTE* data = nullptr;
	if (!up || !back || FAILED(up->Map(0, nullptr, reinterpret_cast<void**>(&data))))
		return false;
	std::vector<ComPtr<ID3D12Resource>> textures;
	std::vector<D3D12_RESOURCE_BARRIER> b;
	const auto load = [&](UINT n, UINT tw, UINT th, DXGI_FORMAT f) {
		textures.push_back(bench.Make(D3D12_HEAP_TYPE_DEFAULT, tw, th, f, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST));
		D3D12_TEXTURE_COPY_LOCATION to{};
		to.pResource = textures.back().Get();
		const auto from = place(up.Get(), UINT64{ n } * pitch * kHeight, f, tw, th);
		bench.list->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
		b.push_back(xemfg_standalone::Transition(textures.back().Get(), D3D12_RESOURCE_STATE_COPY_DEST, kRead));
		bench.device->CreateShaderResourceView(textures.back().Get(), nullptr, view(n));
	};
	if (motion) // the same as far as a row of it goes, and 0 beyond
	{
		for (UINT y = 0u; y < kMapHeight; ++y)
			for (UINT x = 0u; x < pitch / 16u && x < kMapWidth; ++x)
				std::memcpy(data + static_cast<size_t>(y) * pitch + x * 16u, *motion, 16u);
		load(0u, pitch / 16u, kMapHeight, DXGI_FORMAT_R32G32B32A32_FLOAT);
	}
	for (size_t i = 0u; i < in.size(); ++i)
	{
		const UINT n = static_cast<UINT>(i) + (motion ? 1u : 0u);
		for (UINT y = 0u; y < in[i].height; ++y)
			for (UINT x = 0u; x < in[i].width; ++x)
			{
				BYTE* const to = data + (static_cast<size_t>(n) * kHeight + y) * pitch;
				const BYTE v = (*in[i].image)[static_cast<size_t>(y) * in[i].width + x];
				if (in[i].map)
					to[x] = v;
				else
					to[x * 4u] = to[x * 4u + 1u] = to[x * 4u + 2u] = v, to[x * 4u + 3u] = 255;
			}
		load(n, in[i].width, in[i].height, in[i].map ? DXGI_FORMAT_R8_UNORM : DXGI_FORMAT_R8G8B8A8_UNORM);
	}
	up->Unmap(0, nullptr);
	const DXGI_FORMAT f = map ? DXGI_FORMAT_R8_UNORM : DXGI_FORMAT_R8G8B8A8_UNORM;
	std::vector<ComPtr<ID3D12Resource>> outs;
	for (uint32_t i = 0u; i < out; ++i)
	{
		outs.push_back(bench.Make(D3D12_HEAP_TYPE_DEFAULT, ow, oh, f, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, kWrite));
		bench.device->CreateUnorderedAccessView(outs.back().Get(), nullptr, nullptr, view(srvs + i));
	}
	bench.list->ResourceBarrier(static_cast<UINT>(b.size()), b.data());
	ID3D12DescriptorHeap* heaps[] = { heap.Get() };
	bench.list->SetDescriptorHeaps(1, heaps);
	bench.list->SetComputeRootSignature(root.Get());
	bench.list->SetPipelineState(pso.Get());
	bench.list->SetComputeRoot32BitConstants(0, count, constants, 0);
	bench.list->SetComputeRootDescriptorTable(1, heap->GetGPUDescriptorHandleForHeapStart());
	bench.list->Dispatch((ow + 7u) / 8u, (oh + 7u) / 8u, 1);
	const auto after = xemfg_standalone::Transition(outs.back().Get(), kWrite, D3D12_RESOURCE_STATE_COPY_SOURCE);
	bench.list->ResourceBarrier(1, &after);
	D3D12_TEXTURE_COPY_LOCATION from{};
	from.pResource = outs.back().Get();
	const auto to = place(back.Get(), 0u, f, ow, oh);
	bench.list->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
	if (!bench.Run() || FAILED(back->Map(0, nullptr, reinterpret_cast<void**>(&data))))
		return false;
	got.resize(size_t{ ow } * oh);
	for (UINT y = 0u; y < oh; ++y)
		for (UINT x = 0u; x < ow; ++x)
			got[static_cast<size_t>(y) * ow + x] = data[static_cast<size_t>(y) * pitch + x * (map ? 1u : 4u)];
	back->Unmap(0, nullptr);
	return true;
}

struct Shown
{
	bool ran = false;
	int worst = 0;                 // the most that a place is off
	double strip = 0.0, rest = 0.0; // how far it is off on average: at the edge that the scene comes in from, and elsewhere
	int signs = 0;                 // places with the interface's color that aren't its own
	std::string Say() const
	{
		char text[120];
		std::snprintf(text, sizeof(text), "%.1f of 255 off at the edge, %.1f elsewhere, %d at most, %d of the interface", strip, rest, worst, signs);
		return text;
	}
};

// The frame lies at `share` between two pictures, whose views are `seen` apart, and is turned by `turn` more. newer, older: ConstantsOf()
inline Shown Turn2(Bench& bench, const Turn& seen, double share, const Turn& turn, int newer, int older, bool sign)
{
	const Image frame = Look({}, sign), after = Look(ToNewer(seen, share), sign && newer != 2), before = Look(ToOlder(seen, share), sign && older != 2), wanted = Look(turn, sign);
	Image wide(size_t{ kMapWidth } * kMapHeight), got;
	for (int y = 0; sign && y < static_cast<int>(kMapHeight); ++y)
		for (int x = 0; x < static_cast<int>(kMapWidth); ++x)
			wide[static_cast<size_t>(y) * kMapWidth + x] = Sign(x * 2 - 2, y * 2 - 2) || Sign(x * 2 + 2, y * 2 + 2) ? 255 : 0;
	const PictureConstants c = ConstantsOf(kWidth, kHeight, Focal360(), turn, seen, share, newer, older);
	Shown s;
	s.ran = Pass(bench, g_XemfgHostWarpDraw, sizeof(g_XemfgHostWarpDraw), &c, sizeof(c) / 4u, { { &frame, kWidth, kHeight, false }, { &wide, kMapWidth, kMapHeight, true },
		{ &after, kWidth, kHeight, false }, { &before, kWidth, kHeight, false } }, 1u, false, nullptr, got);
	int strips = 0, rests = 0;
	for (int y = 40; s.ran && y < static_cast<int>(kHeight) - 40; ++y)
		for (int x = 40; x < static_cast<int>(kWidth); ++x)
		{
			if (sign && x >= kSign[0] - 60 && y < kSign[3] + 8)
			{
				s.signs += !Sign(x, y) && got[static_cast<size_t>(y) * kWidth + x] > 225;
				continue; // next to what is held it is stretched
			}
			const size_t at = static_cast<size_t>(y) * kWidth + x;
			const int off = std::abs(got[at] - wanted[at]);
			s.worst = (std::max)(s.worst, off);
			x >= static_cast<int>(kWidth) - 48 ? (s.strip += off, ++strips) : (s.rest += off, ++rests);
		}
	s.strip /= (std::max)(strips, 1);
	s.rest /= (std::max)(rests, 1);
	return s;
}

// HostWarpTake.hlsl and WarpHold.hlsl behind it, as HostWarp.cpp runs them: 0 to 255, how much is held. The view turns by 12 pixels and a weapon comes
// along with the scene, so the pictures don't tell the two apart. By its depth it is near
struct Near
{
	bool ran = false;
	int weapon = -1, limit = -1, scene = -1, sign = -1; // limit: what is just as far away as it says
	std::string Say() const { return std::to_string(weapon) + ", " + std::to_string(limit) + ", " + std::to_string(scene) + ", " + std::to_string(sign); }
};
// bits: the depth is of integers. bare: there is a picture without the interface
inline Near HoldNear(Bench& bench, double limit, bool bits, bool bare)
{
	constexpr int kStep = 12;
	constexpr DXGI_FORMAT kColor = DXGI_FORMAT_R8G8B8A8_UNORM;
	const Image sharp = Look({}, true), scene = Look({}, false);
	std::vector<uint32_t> now(sharp.size()), before(sharp.size()), without(sharp.size());
	for (int y = 0; y < static_cast<int>(kHeight); ++y)
		for (int x = 0; x < static_cast<int>(kWidth); ++x)
		{
			const auto at = [&](int to) { return static_cast<size_t>(y) * kWidth + static_cast<size_t>(std::clamp(to, 0, static_cast<int>(kWidth) - 1)); };
			now[at(x)] = sharp[at(x)] * 0x010101u | 0xFF000000u;
			without[at(x)] = scene[at(x)] * 0x010101u | 0xFF000000u;
			before[at(x)] = (Sign(x, y) ? kSignColor : scene[at(x - kStep)]) * 0x010101u | 0xFF000000u;
		}
	constexpr double kBegin = 0.1; // and it doesn't end: 1 is near
	std::vector<float> motion(size_t{ kMapWidth } * kMapHeight * 2u), depth(size_t{ kMapWidth } * kMapHeight), nothing(size_t{ kMapWidth } * kMapHeight);
	for (UINT y = 0u; y < kMapHeight; ++y)
		for (UINT x = 0u; x < kMapWidth; ++x)
		{
			const size_t i = static_cast<size_t>(y) * kMapWidth + x;
			motion[i * 2u] = static_cast<float>(kStep);
			depth[i] = static_cast<float>(kBegin / (y < 90u || x < 60u || x >= 180u ? 5.0 : x < 120u ? 0.4 : 0.75));
		}

	Near n;
	std::vector<ComPtr<ID3D12Resource>> alive;
	const auto texture = [&](UINT w, UINT h, DXGI_FORMAT f, D3D12_RESOURCE_FLAGS flags, D3D12_RESOURCE_STATES state) {
		alive.push_back(bench.Make(D3D12_HEAP_TYPE_DEFAULT, w, h, f, flags, state));
		return alive.back().Get();
	};
	bool ok = true;
	const auto load = [&](UINT w, UINT h, DXGI_FORMAT f, UINT bytes, const void* from) {
		const UINT pitch = (w * bytes + 255u) & ~255u;
		ID3D12Resource* const t = texture(w, h, f, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
		alive.push_back(bench.Make(D3D12_HEAP_TYPE_UPLOAD, 0, 0, DXGI_FORMAT_UNKNOWN, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, UINT64{ pitch } * h));
		BYTE* data = nullptr;
		if (!t || !alive.back() || FAILED(alive.back()->Map(0, nullptr, reinterpret_cast<void**>(&data))))
		{
			ok = false;
			return t;
		}
		for (UINT y = 0u; y < h; ++y)
			std::memcpy(data + size_t{ y } * pitch, static_cast<const BYTE*>(from) + size_t{ y } * w * bytes, size_t{ w } * bytes);
		alive.back()->Unmap(0, nullptr);
		D3D12_TEXTURE_COPY_LOCATION to{}, at{};
		to.pResource = t;
		at.pResource = alive.back().Get();
		at.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
		at.PlacedFootprint.Footprint = { f, w, h, 1u, pitch };
		bench.list->CopyTextureRegion(&to, 0, 0, 0, &at, nullptr);
		const auto b = xemfg_standalone::Transition(t, D3D12_RESOURCE_STATE_COPY_DEST, kRead);
		bench.list->ResourceBarrier(1, &b);
		return t;
	};
	const auto uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
	ID3D12Resource* const inputs[7] = { load(kMapWidth, kMapHeight, DXGI_FORMAT_R32G32_FLOAT, 8u, motion.data()), load(kWidth, kHeight, kColor, 4u, now.data()),
		load(kWidth, kHeight, kColor, 4u, before.data()), bare ? load(kWidth, kHeight, kColor, 4u, without.data()) : nullptr, nullptr,
		bits ? nullptr : load(kMapWidth, kMapHeight, DXGI_FORMAT_R32_FLOAT, 4u, depth.data()), bits ? load(kMapWidth, kMapHeight, DXGI_FORMAT_R32_UINT, 4u, depth.data()) : nullptr };
	constexpr DXGI_FORMAT formats[7] = { DXGI_FORMAT_R32G32_FLOAT, kColor, kColor, kColor, kColor, DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32_UINT };
	ID3D12Resource* const kept = texture(kMapWidth, kMapHeight, DXGI_FORMAT_R16G16B16A16_FLOAT, uav, kWrite);
	ID3D12Resource* const held = texture(kMapWidth, kMapHeight, DXGI_FORMAT_R8_UNORM, uav, kWrite);
	ID3D12Resource* const wide = texture(kMapWidth, kMapHeight, DXGI_FORMAT_R8_UNORM, uav, kWrite);
	ID3D12Resource* const old = load(kMapWidth, kMapHeight, DXGI_FORMAT_R32_FLOAT, 4u, nothing.data());
	constexpr UINT kPlaces = 32u * 18u, kPitch = (kMapWidth + 255u) & ~255u;
	const auto places = bench.Make(D3D12_HEAP_TYPE_DEFAULT, 0, 0, DXGI_FORMAT_UNKNOWN, uav, D3D12_RESOURCE_STATE_COMMON, UINT64{ kPlaces } * 16u);
	const auto back = bench.Make(D3D12_HEAP_TYPE_READBACK, 0, 0, DXGI_FORMAT_UNKNOWN, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, UINT64{ kPitch } * kMapHeight);

	ComPtr<ID3D12RootSignature> takeRoot, holdRoot;
	ComPtr<ID3D12PipelineState> takePso, holdPso;
	ComPtr<ID3D12DescriptorHeap> heap;
	const D3D12_DESCRIPTOR_HEAP_DESC h{ D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 14u, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0 };
	const auto pipeline = [&](const void* code, size_t bytes, ID3D12RootSignature* root, ComPtr<ID3D12PipelineState>& out) {
		D3D12_COMPUTE_PIPELINE_STATE_DESC p{};
		p.pRootSignature = root;
		p.CS = { code, bytes };
		return SUCCEEDED(bench.device->CreateComputePipelineState(&p, IID_PPV_ARGS(&out)));
	};
	if (!ok || !kept || !held || !wide || !old || !places || !back || FAILED(bench.device->CreateDescriptorHeap(&h, IID_PPV_ARGS(&heap))) ||
		FAILED(xemfg_standalone::MakeRootSignature(bench.device.Get(), 22u, 7u, 2u, takeRoot)) || FAILED(xemfg_standalone::MakeRootSignature(bench.device.Get(), 50u, 3u, 2u, holdRoot)) ||
		!pipeline(g_XemfgHostWarpTake, sizeof(g_XemfgHostWarpTake), takeRoot.Get(), takePso) || !pipeline(g_XemfgWarpHold, sizeof(g_XemfgWarpHold), holdRoot.Get(), holdPso))
		return n;
	const UINT size = bench.device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
	const auto cpu = [&](UINT i) {
		auto at = heap->GetCPUDescriptorHandleForHeapStart();
		at.ptr += SIZE_T{ i } * size;
		return at;
	};
	const auto see = [&](ID3D12Resource* t, DXGI_FORMAT f, UINT i) {
		D3D12_SHADER_RESOURCE_VIEW_DESC v{};
		v.Format = f;
		v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
		v.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
		v.Texture2D.MipLevels = 1;
		bench.device->CreateShaderResourceView(t, &v, cpu(i));
	};
	for (UINT i = 0u; i < 7u; ++i)
		see(inputs[i], formats[i], i);
	bench.device->CreateUnorderedAccessView(kept, nullptr, nullptr, cpu(7u));
	D3D12_UNORDERED_ACCESS_VIEW_DESC u{};
	u.Format = DXGI_FORMAT_R32G32B32A32_FLOAT;
	u.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
	u.Buffer.NumElements = kPlaces;
	bench.device->CreateUnorderedAccessView(places.Get(), nullptr, &u, cpu(8u));
	see(kept, DXGI_FORMAT_R16G16B16A16_FLOAT, 9u);
	see(old, DXGI_FORMAT_R32_FLOAT, 10u);
	see(nullptr, DXGI_FORMAT_R32_FLOAT, 11u);
	bench.device->CreateUnorderedAccessView(held, nullptr, nullptr, cpu(12u));
	bench.device->CreateUnorderedAccessView(wide, nullptr, nullptr, cpu(13u));

	const Nearer nearer = NearerThan(limit, PlanesOf(kBegin, std::numeric_limits<double>::infinity()), true);
	const struct
	{
		uint32_t size[2], grid[2], picture[2], motionBase[2], motionSize[2];
		float motionScale[2];
		uint32_t hasScene, hasInterface, hasBefore, unused, depthBase[2], depthSize[2];
		Nearer nearer;
	} take{ { kMapWidth, kMapHeight }, { 32u, 18u }, { kWidth, kHeight }, {}, { kMapWidth, kMapHeight }, { 1.0f, 1.0f }, bare ? 1u : 0u, 0u, 1u, 0u, {}, { kMapWidth, kMapHeight }, nearer };
	const double turn = std::atan(kStep / Focal360());
	const struct
	{
		uint32_t size[2];
		float picture[2], turn[4], focal;
		uint32_t learn, fresh, nearby;
		std::array<uint32_t, 36u> cells;
		Nearer nearer;
	} hold{ { kMapWidth, kMapHeight }, { static_cast<float>(kWidth), static_cast<float>(kHeight) }, { static_cast<float>(std::sin(turn)), static_cast<float>(std::cos(turn)), 0.0f, 1.0f },
		static_cast<float>(Focal360()), 1u, 1u, nearer.scale != 0.0f ? 1u : 0u, {}, {} };
	const auto run = [&](ID3D12RootSignature* root, ID3D12PipelineState* pso, UINT count, const void* constants, UINT views) {
		auto at = heap->GetGPUDescriptorHandleForHeapStart();
		at.ptr += UINT64{ views } * size;
		bench.list->SetComputeRootSignature(root);
		bench.list->SetPipelineState(pso);
		bench.list->SetComputeRoot32BitConstants(0, count, constants, 0);
		bench.list->SetComputeRootDescriptorTable(1, at);
		bench.list->Dispatch((kMapWidth + 7u) / 8u, (kMapHeight + 7u) / 8u, 1);
	};
	ID3D12DescriptorHeap* heaps[] = { heap.Get() };
	bench.list->SetDescriptorHeaps(1, heaps);
	run(takeRoot.Get(), takePso.Get(), sizeof(take) / 4u, &take, 0u);
	D3D12_RESOURCE_BARRIER b = xemfg_standalone::Transition(kept, kWrite, kRead);
	bench.list->ResourceBarrier(1, &b);
	run(holdRoot.Get(), holdPso.Get(), sizeof(hold) / 4u, &hold, 9u);
	b = xemfg_standalone::Transition(wide, kWrite, D3D12_RESOURCE_STATE_COPY_SOURCE);
	bench.list->ResourceBarrier(1, &b);
	D3D12_TEXTURE_COPY_LOCATION from{}, to{};
	from.pResource = wide;
	to.pResource = back.Get();
	to.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
	to.PlacedFootprint.Footprint = { DXGI_FORMAT_R8_UNORM, kMapWidth, kMapHeight, 1u, kPitch };
	bench.list->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
	const BYTE* data = nullptr;
	if (!bench.Run() || FAILED(back->Map(0, nullptr, reinterpret_cast<void**>(const_cast<BYTE**>(&data)))))
		return n;
	const auto at = [&](UINT x, UINT y) { return static_cast<int>(data[size_t{ y } * kPitch + x]); };
	n = { true, at(90u, 130u), at(150u, 130u), at(230u, 130u), at((kSign[0] + kSign[2]) / 4u, (kSign[1] + kSign[3]) / 4u) };
	back->Unmap(0, nullptr);
	return n;
}

inline void Run()
{
	Bench bench;
	if (!bench.Open())
	{
		Check("Frame Warp's picture: the bench opens", false);
		return;
	}
	// 15 pixels of the scene come in from the right. The newer picture has all of it
	const Turn seen{ 0.06, 0.0, true }, turn{ 0.04, 0.0, true };
	const Shown none = Turn2(bench, seen, 0.25, turn, 0, 0, false), real = Turn2(bench, seen, 0.25, turn, 1, 1, false), sign = Turn2(bench, seen, 0.25, turn, 1, 1, true),
		bare = Turn2(bench, seen, 0.25, turn, 2, 2, true), own = Turn2(bench, seen, 0.25, turn, 0, 0, true); // own: what the frame's own interface leaves beside it
	Check("Frame Warp: what comes in at the edge is the game's own picture", none.ran && real.ran && real.strip < 2.0 && real.worst < 12 && none.strip > real.strip * 8.0, real.Say() + "; stretched " + none.Say());
	Check("Frame Warp: the interface of that picture isn't taken along", sign.ran && bare.ran && sign.signs <= own.signs && bare.signs <= own.signs && own.signs < 30 && sign.strip < 2.0 && bare.strip < 2.0, sign.Say() + "; without one " + bare.Say() + "; without them " + own.Say());
	// The view turned back: the older one has it. And further than either has: only what they lack is stretched
	const Shown back = Turn2(bench, { -0.06, 0.0, true }, 0.75, turn, 1, 1, false), partly = Turn2(bench, { 0.03, 0.0, true }, 0.25, turn, 1, 1, false);
	Check("Frame Warp: the older picture has it when the view turns back", back.ran && back.strip < 2.0 && back.worst < 12, back.Say());
	Check("Frame Warp: only what neither has is stretched", partly.ran && partly.strip < none.strip * 0.75 && partly.rest <= none.rest + 0.1, partly.Say());

	// WarpHold.hlsl: cells that are held, that aren't and that are sooner, over places that say nothing or the opposite themselves
	struct
	{
		uint32_t size[2];
		float picture[2];
		float turn[4];
		float focal;
		uint32_t learn, fresh, nearby;
		std::array<uint32_t, 36u> cells;
		Nearer nearer;
	} c{ { kMapWidth, kMapHeight }, { static_cast<float>(kWidth), static_cast<float>(kHeight) }, { 0.0f, 1.0f, 0.0f, 1.0f }, static_cast<float>(Focal360()), 0u, 0u, 0u, {}, {} };
	const auto cell = [&](uint32_t x, uint32_t y, uint32_t what) { c.cells[(y * 32u + x) / 16u] |= what << ((y * 32u + x) % 16u * 2u); };
	for (uint32_t y = 4u; y < 14u; ++y)
		for (uint32_t x = 0u; x < 4u; ++x)
			cell(4u + x, y, 1u), cell(14u + x, y, 2u), cell(24u + x, y, 3u);
	Image held(size_t{ kMapWidth } * kMapHeight), depth(held.size(), 255), out; // the depth isn't looked at
	for (UINT y = 0u; y < kMapHeight; ++y)
		for (UINT x = 0u; x < kMapWidth; ++x)
			held[static_cast<size_t>(y) * kMapWidth + x] = x < 100u ? 0 : x < 200u ? 255 : 77; // none of it, all of it, three tenths
	constexpr float motion[4] = { 0.0f, 0.0f, -1.0f, 1.0f };
	const bool ran = Pass(bench, g_XemfgWarpHold, sizeof(g_XemfgWarpHold), &c, sizeof(c) / 4u, { { &held, kMapWidth, kMapHeight, true }, { &depth, kMapWidth, kMapHeight, true } }, 2u, true, &motion, out);
	const auto at = [&](uint32_t x, uint32_t y) { return ran ? static_cast<int>(out[size_t{ y * 10u + 5u } * kMapWidth + x * 10u + 5u]) : -1; }; // the middle of a cell
	const int whole = at(5u, 8u), beside = at(1u, 8u), dropped = at(15u, 8u), kept = at(11u, 8u), sooner = at(25u, 8u), itself = at(30u, 8u);
	Check("Frame Warp: a figure is held whole or not at all", whole > 250 && beside == 0 && dropped >= 0 && dropped < 5 && kept > 250 && sooner > 148 && sooner < 160 && itself > 72 && itself < 82,
		std::to_string(whole) + ", " + std::to_string(beside) + ", " + std::to_string(dropped) + ", " + std::to_string(kept) + ", " + std::to_string(sooner) + ", " + std::to_string(itself));

	const Near off = HoldNear(bench, 0.0, false, false), is = HoldNear(bench, 0.75, false, false), bits = HoldNear(bench, 0.75, true, false), known = HoldNear(bench, 0.75, false, true),
		less = HoldNear(bench, 0.3, false, true);
	const auto held3 = [](const Near& n) { return n.ran && n.weapon > 250 && n.limit > 118 && n.limit < 137 && n.scene < 5; };
	Check("Frame Warp: what is nearer than the limit is held, and nothing without one", off.ran && off.weapon < 5 && off.limit < 5 && off.scene < 5 && held3(is) && held3(bits), off.Say() + "; " + is.Say() + "; as integers " + bits.Say());
	Check("Frame Warp: beside an interface that is known", held3(known) && known.sign > 250 && less.ran && less.weapon < 5 && less.limit < 5 && less.sign > 250, known.Say() + "; nearer than anything " + less.Say());
	upscale_checks::Messages(bench);
}
} // namespace warp_checks
