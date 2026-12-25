// SPDX-License-Identifier: GPL-3.0-or-later
//
// Frame Warp's shaders by themselves: a scene that is known in every direction, two pictures of it from a view that turns, and a frame between them
// that is turned further. What it shows is held against the scene from there. Included by standalone_test.cpp, after upscale_checks.h.

#include "../../src/standalone/Dx12.h"
#include "../../src/warp/WarpPolicy.h"

#include "XemfgHostWarpDraw.h"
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
		uint32_t learn, fresh, unused;
		std::array<uint32_t, 36u> cells;
	} c{ { kMapWidth, kMapHeight }, { static_cast<float>(kWidth), static_cast<float>(kHeight) }, { 0.0f, 1.0f, 0.0f, 1.0f }, static_cast<float>(Focal360()), 0u, 0u, 0u, {} };
	const auto cell = [&](uint32_t x, uint32_t y, uint32_t what) { c.cells[(y * 32u + x) / 16u] |= what << ((y * 32u + x) % 16u * 2u); };
	for (uint32_t y = 4u; y < 14u; ++y)
		for (uint32_t x = 0u; x < 4u; ++x)
			cell(4u + x, y, 1u), cell(14u + x, y, 2u), cell(24u + x, y, 3u);
	Image held(size_t{ kMapWidth } * kMapHeight), out;
	for (UINT y = 0u; y < kMapHeight; ++y)
		for (UINT x = 0u; x < kMapWidth; ++x)
			held[static_cast<size_t>(y) * kMapWidth + x] = x < 100u ? 0 : x < 200u ? 255 : 77; // none of it, all of it, three tenths
	constexpr float motion[4] = { 0.0f, 0.0f, -1.0f, 1.0f };
	const bool ran = Pass(bench, g_XemfgWarpHold, sizeof(g_XemfgWarpHold), &c, sizeof(c) / 4u, { { &held, kMapWidth, kMapHeight, true } }, 2u, true, &motion, out);
	const auto at = [&](uint32_t x, uint32_t y) { return ran ? static_cast<int>(out[size_t{ y * 10u + 5u } * kMapWidth + x * 10u + 5u]) : -1; }; // the middle of a cell
	const int whole = at(5u, 8u), beside = at(1u, 8u), dropped = at(15u, 8u), kept = at(11u, 8u), sooner = at(25u, 8u), itself = at(30u, 8u);
	Check("Frame Warp: a figure is held whole or not at all", whole > 250 && beside == 0 && dropped >= 0 && dropped < 5 && kept > 250 && sooner > 148 && sooner < 160 && itself > 72 && itself < 82,
		std::to_string(whole) + ", " + std::to_string(beside) + ", " + std::to_string(dropped) + ", " + std::to_string(kept) + ", " + std::to_string(sooner) + ", " + std::to_string(itself));
	upscale_checks::Messages(bench);
}
} // namespace warp_checks
