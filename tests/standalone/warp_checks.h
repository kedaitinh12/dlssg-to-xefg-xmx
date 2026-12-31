// SPDX-License-Identifier: GPL-3.0-or-later
//
// Frame Warp's shaders by themselves: a scene that is known in every direction, two pictures of it from a view that turns, and a frame between them
// that is turned further. What it shows is held against the scene from there. Included by standalone_test.cpp, after upscale_checks.h.

#include "../../src/standalone/Dx12.h"
#include "../../src/warp/LateTurn.h"
#include "../../src/warp/WarpPolicy.h"

#include <functional>

#include "orbit_scene.h"
#include "XemfgHostWarpDraw.h"
#include "XemfgHostWarpHold.h"
#include "XemfgHostWarpKeep.h"
#include "XemfgHostWarpNear.h"
#include "XemfgHostWarpOrbit.h"
#include "XemfgHostWarpRecall.h"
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
			const Place p = Turned({ x + 0.5 - kWidth * 0.5, y + 0.5 - kHeight * 0.5 }, view, Focal360());
			all[static_cast<size_t>(y) * kWidth + x] = sign && Sign(x, y) ? kSignColor : static_cast<BYTE>(std::lround(255.0 * Scene(p.x, p.y)));
		}
	return all;
}

// The constants by LateTurn.h, as they are when the list is recorded. then: comes when the list is sent, and the graphics card begins with it behind that
struct Late
{
	LateTurn& by;
	const Turn& turn;
	std::function<void(ID3D12Fence* fence, UINT64 value)> then;
};
constexpr uint32_t kLateSlot = 5u;
inline bool RunHeld(Bench& bench, const Late& late)
{
	ComPtr<ID3D12Fence> gate;
	ID3D12CommandList* lists[] = { bench.list.Get() };
	if (FAILED(bench.device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&gate))) || FAILED(bench.list->Close()))
		return false;
	bench.queue->Wait(gate.Get(), 1u);
	bench.queue->ExecuteCommandLists(1, lists);
	bench.queue->Signal(bench.fence.Get(), ++bench.done);
	late.then(bench.fence.Get(), bench.done);
	const bool held = bench.fence->GetCompletedValue() < bench.done;
	gate->Signal(1u);
	if (bench.fence->GetCompletedValue() < bench.done && SUCCEEDED(bench.fence->SetEventOnCompletion(bench.done, bench.event)))
		WaitForSingleObject(bench.event, 60000);
	return held && SUCCEEDED(bench.device->GetDeviceRemovedReason()) && SUCCEEDED(bench.allocator->Reset()) && SUCCEEDED(bench.list->Reset(bench.allocator.Get(), nullptr));
}

// One dispatch of a shader with the textures that go into it, and what came out of its first one. Each is the red of 8 bits a channel, or 8 bits alone
struct In
{
	const Image* image;
	UINT width, height;
	bool map; // 8 bits
	const std::vector<float>* numbers = nullptr; // these instead, of 32 bits
	bool none = false; // nothing is there, for a shader that takes whole numbers
};
// The scene by direction, which stays from one to the next. tiles: HostWarpKeep.hlsl writes these of it, and nothing else comes out. Null: it is read, for good
struct Square
{
	ID3D12Resource* of;
	const std::vector<std::array<uint32_t, 2>>* tiles;
};
inline bool Pass(Bench& bench, const void* code, size_t bytes, const void* constants, uint32_t count, const std::vector<In>& in, uint32_t out, bool map, const float (*motion)[4], Image& got, const Square* square = nullptr, const Late* late = nullptr)
{
	const UINT ow = map ? kMapWidth : kWidth, oh = map ? kMapHeight : kHeight, pitch = (kWidth * 4u + 255u) & ~255u;
	const auto srvs = static_cast<uint32_t>(in.size()) + (motion ? 1u : 0u) + (square && !square->tiles ? 1u : 0u);
	ComPtr<ID3D12RootSignature> root;
	ComPtr<ID3D12PipelineState> pso;
	ComPtr<ID3D12DescriptorHeap> heap;
	D3D12_COMPUTE_PIPELINE_STATE_DESC p{};
	const D3D12_DESCRIPTOR_HEAP_DESC h{ D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, srvs + out, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0 };
	if (FAILED(xemfg_standalone::MakeRootSignature(bench.device.Get(), late ? 0u : count, srvs, out, root)))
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
		if (in[i].none)
		{
			D3D12_SHADER_RESOURCE_VIEW_DESC nothing{};
			nothing.Format = DXGI_FORMAT_R32_UINT;
			nothing.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
			nothing.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
			nothing.Texture2D.MipLevels = 1u;
			bench.device->CreateShaderResourceView(nullptr, &nothing, view(n));
			continue;
		}
		for (UINT y = 0u; in[i].numbers && y < in[i].height; ++y)
			std::memcpy(data + (static_cast<size_t>(n) * kHeight + y) * pitch, in[i].numbers->data() + static_cast<size_t>(y) * in[i].width, size_t{ in[i].width } * sizeof(float));
		for (UINT y = 0u; !in[i].numbers && y < in[i].height; ++y)
			for (UINT x = 0u; x < in[i].width; ++x)
			{
				BYTE* const to = data + (static_cast<size_t>(n) * kHeight + y) * pitch;
				const BYTE v = (*in[i].image)[static_cast<size_t>(y) * in[i].width + x];
				if (in[i].map)
					to[x] = v;
				else
					to[x * 4u] = to[x * 4u + 1u] = to[x * 4u + 2u] = v, to[x * 4u + 3u] = 255;
			}
		load(n, in[i].width, in[i].height, in[i].numbers ? DXGI_FORMAT_R32_FLOAT : in[i].map ? DXGI_FORMAT_R8_UNORM : DXGI_FORMAT_R8G8B8A8_UNORM);
	}
	up->Unmap(0, nullptr);
	const DXGI_FORMAT f = map ? DXGI_FORMAT_R8_UNORM : DXGI_FORMAT_R8G8B8A8_UNORM;
	std::vector<ComPtr<ID3D12Resource>> outs;
	if (square && square->tiles)
		bench.device->CreateUnorderedAccessView(square->of, nullptr, nullptr, view(srvs));
	else if (square)
	{
		bench.device->CreateShaderResourceView(square->of, nullptr, view(srvs - 1u));
		b.push_back(xemfg_standalone::Transition(square->of, kWrite, kRead));
	}
	for (uint32_t i = 0u; i < out && !(square && square->tiles); ++i)
	{
		outs.push_back(bench.Make(D3D12_HEAP_TYPE_DEFAULT, ow, oh, f, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, kWrite));
		bench.device->CreateUnorderedAccessView(outs.back().Get(), nullptr, nullptr, view(srvs + i));
	}
	bench.list->ResourceBarrier(static_cast<UINT>(b.size()), b.data());
	ID3D12DescriptorHeap* heaps[] = { heap.Get() };
	bench.list->SetDescriptorHeaps(1, heaps);
	const D3D12_GPU_VIRTUAL_ADDRESS taken = late ? late->by.Take(bench.list.Get(), kLateSlot, constants, count * 4u, late->turn, 1000) : 0u;
	bench.list->SetComputeRootSignature(root.Get());
	bench.list->SetPipelineState(pso.Get());
	late ? bench.list->SetComputeRootConstantBufferView(0, taken) : bench.list->SetComputeRoot32BitConstants(0, count, constants, 0);
	bench.list->SetComputeRootDescriptorTable(1, heap->GetGPUDescriptorHandleForHeapStart());
	if (square && square->tiles)
	{
		for (const auto& tile : *square->tiles)
		{
			bench.list->SetComputeRoot32BitConstants(0, 2u, tile.data(), 20u);
			bench.list->Dispatch(SeenBefore::kTile / 8u, SeenBefore::kTile / 8u, 1);
		}
		return bench.Run();
	}
	bench.list->Dispatch((ow + 7u) / 8u, (oh + 7u) / 8u, 1);
	const auto after = xemfg_standalone::Transition(outs.back().Get(), kWrite, D3D12_RESOURCE_STATE_COPY_SOURCE);
	bench.list->ResourceBarrier(1, &after);
	D3D12_TEXTURE_COPY_LOCATION from{};
	from.pResource = outs.back().Get();
	const auto to = place(back.Get(), 0u, f, ow, oh);
	bench.list->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
	if (!(late ? RunHeld(bench, *late) : bench.Run()) || FAILED(back->Map(0, nullptr, reinterpret_cast<void**>(&data))))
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
// dark: how much the logarithm of the light falls to the corners of each picture, told: and whether that is known. line: each has a white line of two pixels
// all around, as a game's outlines leave it, that isn't wanted in what comes in
inline Shown Turn2(Bench& bench, const Turn& seen, double share, const Turn& turn, int newer, int older, bool sign, double dark = 0.0, bool told = true, bool line = false)
{
	const auto look = [&](const Turn& view, bool with) {
		Image all = Look(view, with);
		for (int y = 0; dark != 0.0 && y < static_cast<int>(kHeight); ++y)
			for (int x = 0; x < static_cast<int>(kWidth); ++x)
			{
				const double px = x + 0.5 - kWidth * 0.5, py = y + 0.5 - kHeight * 0.5;
				BYTE& is = all[static_cast<size_t>(y) * kWidth + x];
				is = static_cast<BYTE>(std::lround(is * std::exp(-dark * 4.0 * (px * px + py * py) / (static_cast<double>(kWidth) * kWidth + static_cast<double>(kHeight) * kHeight))));
			}
		return all;
	};
	Image frame = look({}, sign), after = look(ToNewer(seen, share), sign && newer != 2), before = look(ToOlder(seen, share), sign && older != 2);
	const Image wanted = look(turn, sign);
	for (Image* const all : { &frame, &after, &before })
		for (size_t i = 0u; line && i < all->size(); ++i)
			if (const size_t x = i % kWidth, y = i / kWidth; x < 2u || y < 2u || x + 2u >= kWidth || y + 2u >= kHeight)
				(*all)[i] = 255;
	Image wide(size_t{ kMapWidth } * kMapHeight), got;
	for (int y = 0; sign && y < static_cast<int>(kMapHeight); ++y)
		for (int x = 0; x < static_cast<int>(kMapWidth); ++x)
			wide[static_cast<size_t>(y) * kMapWidth + x] = Sign(x * 2 - 2, y * 2 - 2) || Sign(x * 2 + 2, y * 2 + 2) ? 255 : 0;
	PictureConstants c = ConstantsOf(kWidth, kHeight, Focal360(), turn, seen, share, newer, older);
	c.rim[0] = told ? static_cast<float>(dark) : 0.0f;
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

// A view that went to the left by 0.1 in each of three pictures and turns back at once, further than the two pictures around the frame show. It has seen all
// that comes in at the right edge, by HostWarpKeep.hlsl and HostWarpRecall.hlsl. sign: with the interface, which is held. dark: as in Turn2()
inline Shown Remembered(Bench& bench, bool remembers, bool sign, double dark = 0.0)
{
	constexpr double kStep = 0.1, kLead = 0.22;
	const double focal = Focal360();
	const auto shade = [&](Image all) {
		for (int y = 0; dark != 0.0 && y < static_cast<int>(kHeight); ++y)
			for (int x = 0; x < static_cast<int>(kWidth); ++x)
			{
				const double px = x + 0.5 - kWidth * 0.5, py = y + 0.5 - kHeight * 0.5;
				BYTE& is = all[static_cast<size_t>(y) * kWidth + x];
				is = static_cast<BYTE>(std::lround(is * std::exp(-dark * 4.0 * (px * px + py * py) / (static_cast<double>(kWidth) * kWidth + static_cast<double>(kHeight) * kHeight))));
			}
		return all;
	};
	Image wide(size_t{ kMapWidth } * kMapHeight), got, pictures[4];
	for (int y = 0; sign && y < static_cast<int>(kMapHeight); ++y)
		for (int x = 0; x < static_cast<int>(kMapWidth); ++x)
			wide[static_cast<size_t>(y) * kMapWidth + x] = Sign(x * 2 - 2, y * 2 - 2) || Sign(x * 2 + 2, y * 2 + 2) ? 255 : 0;
	const auto square = bench.Make(D3D12_HEAP_TYPE_DEFAULT, SeenBefore::kSide, SeenBefore::kSide, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, kWrite);
	Shown s;
	if (!square)
		return s;
	SeenBefore seen;
	for (uint64_t i = 0u; i < 4u; ++i)
	{
		pictures[i] = shade(Look(Turn{ 0.3 - kStep * static_cast<double>(i), 0.0, true }, sign));
		seen.Next(i + 1u, i != 0u, Turn{ -kStep, 0.0, true }, static_cast<int64_t>(i), 60);
		struct
		{
			float size[2], focal, side, view[3][4], rim[3], stamp;
			uint32_t tile[2];
		} c{ { static_cast<float>(kWidth), static_cast<float>(kHeight) }, static_cast<float>(focal), static_cast<float>(SeenBefore::kSide), {}, { static_cast<float>(dark), 0.0f, 0.0f }, 0.0f, {} };
		const Rotation to = Inverse(seen.View());
		for (int row = 0; row < 3; ++row)
			for (int column = 0; column < 3; ++column)
				c.view[row][column] = static_cast<float>(to.m[row][column]);
		const auto rows = seen.Tiles(kWidth, kHeight, focal);
		std::vector<std::array<uint32_t, 2>> tiles, all;
		for (uint32_t y = 0u; y < SeenBefore::kTiles; ++y)
			for (uint32_t x = 0u; x < SeenBefore::kTiles; ++x)
			{
				all.push_back({ x * SeenBefore::kTile, y * SeenBefore::kTile });
				if (rows[y] >> x & 1u)
					tiles.push_back(all.back());
			}
		const std::vector<In> in{ { &pictures[i], kWidth, kHeight, false }, { &wide, kMapWidth, kMapHeight, true } };
		const Square every{ square.Get(), &all }, some{ square.Get(), &tiles };
		if (seen.Empties() && !Pass(bench, g_XemfgHostWarpKeep, sizeof(g_XemfgHostWarpKeep), &c, sizeof(c) / 4u, in, 1u, false, nullptr, got, &every))
			return s;
		c.stamp = static_cast<float>(seen.Stamp());
		if (!Pass(bench, g_XemfgHostWarpKeep, sizeof(g_XemfgHostWarpKeep), &c, sizeof(c) / 4u, in, 1u, false, nullptr, got, &some))
			return s;
		seen.Took();
	}
	// Half way between the last two
	const Turn step{ -kStep, 0.0, true }, lead{ kLead, 0.0, true }, frame{ kStep * 0.5, 0.0, true };
	const Image shown = shade(Look(frame, sign)), wanted = shade(Look(Turn{ frame.right + kLead, 0.0, true }, sign));
	RecallConstants r{ ConstantsOf(kWidth, kHeight, focal, lead, step, 0.5, 1, 1), {} };
	r.picture.rim[0] = static_cast<float>(dark);
	const SeenBefore::Has has = remembers ? seen.Of(4u, Back(ToNewer(step, 0.5), 1.0), kWidth, kHeight, focal, { r.picture.beyond[0], r.picture.beyond[1], r.picture.beyond[2], r.picture.beyond[3] }) : SeenBefore::Has{};
	if (remembers)
	{
		const double beyond[4] = { has.beyond.left, has.beyond.top, has.beyond.right, has.beyond.bottom };
		for (int i = 0; i < 4; ++i)
			r.picture.beyond[i] = static_cast<float>(beyond[i]);
		for (int row = 0; row < 3; ++row)
			for (int column = 0; column < 3; ++column)
				r.view[row][column] = static_cast<float>(has.view.m[row][column]);
		r.view[0][3] = static_cast<float>(has.from);
		r.view[1][3] = static_cast<float>(has.to);
	}
	const Square read{ square.Get(), nullptr };
	s.ran = Pass(bench, g_XemfgHostWarpRecall, sizeof(g_XemfgHostWarpRecall), &r, sizeof(r) / 4u, { { &shown, kWidth, kHeight, false }, { &wide, kMapWidth, kMapHeight, true },
		{ &pictures[3], kWidth, kHeight, false }, { &pictures[2], kWidth, kHeight, false } }, 1u, false, nullptr, got, &read);
	int strips = 0, rests = 0;
	for (int y = 40; s.ran && y < static_cast<int>(kHeight) - 40; ++y)
		for (int x = 40; x < static_cast<int>(kWidth); ++x)
		{
			if (sign && y < kSign[3] + 12)
			{
				s.signs += !Sign(x, y) && got[static_cast<size_t>(y) * kWidth + x] > 225;
				continue; // what was behind it a moment ago isn't known
			}
			const size_t at = static_cast<size_t>(y) * kWidth + x;
			const int off = std::abs(got[at] - wanted[at]);
			s.worst = (std::max)(s.worst, off);
			x >= static_cast<int>(kWidth) - 90 ? (s.strip += off, ++strips) : (s.rest += off, ++rests);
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
	int depths = 0, looks = 0; // places whose depth was read back right, and those that say right that it goes along with the scene or stands still, also where it's held
	std::string Say() const { return std::to_string(weapon) + ", " + std::to_string(limit) + ", " + std::to_string(scene) + ", " + std::to_string(sign) + " (" + std::to_string(depths) + ", " + std::to_string(looks) + ")"; }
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
	ID3D12Resource* const held = texture(kMapWidth, kMapHeight, DXGI_FORMAT_R8G8_UNORM, uav, kWrite);
	ID3D12Resource* const wide = texture(kMapWidth, kMapHeight, DXGI_FORMAT_R8_UNORM, uav, kWrite);
	ID3D12Resource* const old = load(kMapWidth, kMapHeight, DXGI_FORMAT_R32_FLOAT, 4u, nothing.data());
	constexpr UINT kPlaces = 32u * 18u, kPitch = (kMapWidth + 255u) & ~255u;
	const auto places = bench.Make(D3D12_HEAP_TYPE_DEFAULT, 0, 0, DXGI_FORMAT_UNKNOWN, uav, D3D12_RESOURCE_STATE_COMMON, UINT64{ kPlaces } * 32u);
	const auto back = bench.Make(D3D12_HEAP_TYPE_READBACK, 0, 0, DXGI_FORMAT_UNKNOWN, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, UINT64{ kPitch } * kMapHeight),
			   read = bench.Make(D3D12_HEAP_TYPE_READBACK, 0, 0, DXGI_FORMAT_UNKNOWN, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, UINT64{ kPlaces } * 32u);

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
	if (!ok || !kept || !held || !wide || !old || !places || !back || !read || FAILED(bench.device->CreateDescriptorHeap(&h, IID_PPV_ARGS(&heap))) ||
		FAILED(xemfg_standalone::MakeRootSignature(bench.device.Get(), 22u, 7u, 2u, takeRoot)) || FAILED(xemfg_standalone::MakeRootSignature(bench.device.Get(), 52u, 3u, 2u, holdRoot)) ||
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
	u.Buffer.NumElements = kPlaces * 2u;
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
		uint32_t hasScene, hasInterface, hasBefore, hasDepth, depthBase[2], depthSize[2];
		Nearer nearer;
	} take{ { kMapWidth, kMapHeight }, { 32u, 18u }, { kWidth, kHeight }, {}, { kMapWidth, kMapHeight }, { 1.0f, 1.0f }, bare ? 1u : 0u, 0u, 1u, 1u, {}, { kMapWidth, kMapHeight }, nearer };
	const double turn = std::atan(kStep / Focal360());
	const struct
	{
		uint32_t size[2];
		float picture[2], turn[4], focal;
		uint32_t learn, fresh, nearby;
		std::array<uint32_t, 36u> cells;
		Nearer nearer;
		float sway[2];
	} hold{ { kMapWidth, kMapHeight }, { static_cast<float>(kWidth), static_cast<float>(kHeight) }, { static_cast<float>(std::sin(turn)) },
		static_cast<float>(Focal360()), 1u, 1u, nearer.scale != 0.0f ? 1u : 0u, {}, {}, {} };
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
	b = xemfg_standalone::Transition(places.Get(), kWrite, D3D12_RESOURCE_STATE_COPY_SOURCE);
	bench.list->ResourceBarrier(1, &b);
	bench.list->CopyResource(read.Get(), places.Get());
	const BYTE* data = nullptr;
	if (!bench.Run() || FAILED(back->Map(0, nullptr, reinterpret_cast<void**>(const_cast<BYTE**>(&data)))))
		return n;
	const auto at = [&](UINT x, UINT y) { return static_cast<int>(data[size_t{ y } * kPitch + x]); };
	n = { true, at(90u, 130u), at(150u, 130u), at(230u, 130u), at((kSign[0] + kSign[2]) / 4u, (kSign[1] + kSign[3]) / 4u) };
	back->Unmap(0, nullptr);
	const float* rows = nullptr;
	if (FAILED(read->Map(0, nullptr, reinterpret_cast<void**>(const_cast<float**>(&rows)))))
		return n;
	for (UINT i = 0u; i < kPlaces; ++i)
	{
		const UINT x = ((i % 32u) * 2u + 1u) * kMapWidth / 64u, y = ((i / 32u) * 2u + 1u) * kMapHeight / 36u;
		const float* const place = rows + size_t{ kPlaces + i } * 4u;
		n.depths += place[2] == depth[size_t{ y } * kMapWidth + x];
		n.looks += Sign(static_cast<int>(x) * 2, static_cast<int>(y) * 2) ? place[3] > 0.5f : place[3] < 0.5f;
	}
	read->Unmap(0, nullptr);
	return n;
}

// How a frame is stretched towards an edge that nothing is known behind: its colors rise from left to right (or down), so they say where each was taken from
struct Stretched
{
	bool ran = false;
	double middle = 0.0; // pixels that the picture's middle was turned by
	int folded = 0;      // places that were taken from before the one beside them
};
inline Stretched Stretch(Bench& bench, const Turn& turn, bool down)
{
	const auto along = [down](UINT x, UINT y) { return down ? y : x; };
	const UINT last = along(kWidth, kHeight) - 1u;
	Image frame(size_t{ kWidth } * kHeight), wide(size_t{ kMapWidth } * kMapHeight), got;
	for (UINT y = 0u; y < kHeight; ++y)
		for (UINT x = 0u; x < kWidth; ++x)
			frame[size_t{ y } * kWidth + x] = static_cast<BYTE>((along(x, y) * 255u + last / 2u) / last);
	const PictureConstants c = ConstantsOf(kWidth, kHeight, Focal360(), turn, {}, 0.5, 0, 0);
	Stretched s;
	s.ran = Pass(bench, g_XemfgHostWarpDraw, sizeof(g_XemfgHostWarpDraw), &c, sizeof(c) / 4u, { { &frame, kWidth, kHeight, false }, { &wide, kMapWidth, kMapHeight, true },
		{ &frame, kWidth, kHeight, false }, { &frame, kWidth, kHeight, false } }, 1u, false, nullptr, got);
	if (!s.ran)
		return s;
	s.middle = got[size_t{ kHeight / 2u } * kWidth + kWidth / 2u] / 255.0 * last - along(kWidth / 2u, kHeight / 2u);
	for (UINT y = 1u; y < kHeight; ++y)
		for (UINT x = 1u; x < kWidth; ++x)
			s.folded += got[size_t{ y } * kWidth + x] + 1 < got[(down ? size_t{ y } - 1u : size_t{ y }) * kWidth + (down ? x : x - 1u)];
	return s;
}

// An axe in front of the scene that sways after a view that swings from side to side, over some pictures: HostWarpTake.hlsl, WarpHold.hlsl and
// HostWarpDraw.hlsl, with the figure in between, as HostWarp.cpp runs them. Each picture is then turned further by six tenths of its own turn
struct Axe
{
	bool ran = false;
	int pictures = 0;
	double scene = 0.0; // how much of the scene is held along with it, by its own size
	double lost = 0.0;  // how much of it isn't held
	double off = 0.0;   // how far the scene close beside it is from what it should be, of 255
	std::string Say() const
	{
		char text[120];
		std::snprintf(text, sizeof(text), "%.3f of the scene held with it, %.3f of it not held, %.1f of 255 off beside it", scene, lost, off);
		return text;
	}
};
// bare: the game has a picture without its interface, so that alone says what the interface is
inline Axe Swing(Bench& bench, bool bare)
{
	constexpr DXGI_FORMAT kColor = DXGI_FORMAT_R8G8B8A8_UNORM;
	constexpr UINT kPlaces = 32u * 18u, kMapPitch = (kMapWidth + 255u) & ~255u, kPitch = (kWidth * 4u + 255u) & ~255u;
	const double focal = Focal360();
	const auto axe = [](double x, double y) {
		const double grip = 380.0 - (360.0 - y) * 0.12;
		return (y > 165.0 && std::fabs(x - grip) < 7.0) || (y > 150.0 && y < 215.0 && x > 320.0 && x < grip + 3.0 && std::fabs(y - 182.5) < 12.5 + (grip - x) * 0.33);
	};
	const auto scene = [&](double x, double y, double yaw) {
		const double across = std::atan(x / focal), u = (across + yaw) * focal, v = std::atan(y / focal * std::cos(across)) * focal;
		return 0.45 + 0.13 * std::sin(u / 6.0) + 0.13 * std::cos(v / 8.0) + 0.1 * std::sin((u + v) / 21.0) + 0.08 * std::sin(u / 47.0 - v / 33.0);
	};
	const auto gray = [](double c) { return static_cast<uint32_t>(std::clamp(std::lround(c * 255.0), 0L, 255L)) * 0x010101u | 0xFF000000u; };

	const auto uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
	const auto texture = [&](UINT w, UINT h, DXGI_FORMAT f, D3D12_RESOURCE_FLAGS flags, D3D12_RESOURCE_STATES s) { return bench.Make(D3D12_HEAP_TYPE_DEFAULT, w, h, f, flags, s); };
	const auto none = D3D12_RESOURCE_FLAG_NONE;
	const ComPtr<ID3D12Resource> color[2] = { texture(kWidth, kHeight, kColor, none, kRead), texture(kWidth, kHeight, kColor, none, kRead) }, motion = texture(kMapWidth, kMapHeight, DXGI_FORMAT_R32G32_FLOAT, none, kRead),
		kept = texture(kMapWidth, kMapHeight, DXGI_FORMAT_R16G16B16A16_FLOAT, uav, kRead), held[2] = { texture(kMapWidth, kMapHeight, DXGI_FORMAT_R8G8_UNORM, uav, kRead), texture(kMapWidth, kMapHeight, DXGI_FORMAT_R8G8_UNORM, uav, kRead) },
		wide = texture(kMapWidth, kMapHeight, DXGI_FORMAT_R8_UNORM, uav, kRead), shown = texture(kWidth, kHeight, kColor, uav, kWrite), places = bench.Make(D3D12_HEAP_TYPE_DEFAULT, 0, 0, DXGI_FORMAT_UNKNOWN, uav, kWrite, UINT64{ kPlaces } * 16u),
		up = bench.Make(D3D12_HEAP_TYPE_UPLOAD, 0, 0, DXGI_FORMAT_UNKNOWN, none, D3D12_RESOURCE_STATE_GENERIC_READ, UINT64{ kPitch } * kHeight * 2u),
		back = bench.Make(D3D12_HEAP_TYPE_READBACK, 0, 0, DXGI_FORMAT_UNKNOWN, none, D3D12_RESOURCE_STATE_COPY_DEST, UINT64{ kPitch } * kHeight * 2u);
	ComPtr<ID3D12RootSignature> roots[3];
	ComPtr<ID3D12PipelineState> passes[3];
	const std::pair<const void*, size_t> code[3] = { { g_XemfgHostWarpTake, sizeof(g_XemfgHostWarpTake) }, { g_XemfgWarpHold, sizeof(g_XemfgWarpHold) }, { g_XemfgHostWarpDraw, sizeof(g_XemfgHostWarpDraw) } };
	constexpr UINT counts[3][3] = { { 22u, 7u, 2u }, { 52u, 3u, 2u }, { 24u, 4u, 1u } };
	Axe a;
	for (int i = 0; i < 3; ++i)
	{
		D3D12_COMPUTE_PIPELINE_STATE_DESC p{};
		if (FAILED(xemfg_standalone::MakeRootSignature(bench.device.Get(), counts[i][0], counts[i][1], counts[i][2], roots[i])))
			return a;
		p.pRootSignature = roots[i].Get();
		p.CS = { code[i].first, code[i].second };
		if (FAILED(bench.device->CreateComputePipelineState(&p, IID_PPV_ARGS(&passes[i]))))
			return a;
	}
	ComPtr<ID3D12DescriptorHeap> heap;
	const D3D12_DESCRIPTOR_HEAP_DESC h{ D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 19u, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0 };
	BYTE* rows = nullptr;
	if (!color[0] || !color[1] || !motion || !kept || !held[0] || !held[1] || !wide || !shown || !places || !up || !back || FAILED(bench.device->CreateDescriptorHeap(&h, IID_PPV_ARGS(&heap))) ||
		FAILED(up->Map(0, nullptr, reinterpret_cast<void**>(&rows))))
		return a;
	const UINT size = bench.device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
	const auto see = [&](ID3D12Resource* t, DXGI_FORMAT f, UINT i) {
		D3D12_SHADER_RESOURCE_VIEW_DESC v{};
		v.Format = f;
		v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
		v.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
		v.Texture2D.MipLevels = 1;
		auto at = heap->GetCPUDescriptorHandleForHeapStart();
		at.ptr += SIZE_T{ i } * size;
		bench.device->CreateShaderResourceView(t, &v, at);
	};
	const auto write = [&](ID3D12Resource* t, UINT i, const D3D12_UNORDERED_ACCESS_VIEW_DESC* v = nullptr) {
		auto at = heap->GetCPUDescriptorHandleForHeapStart();
		at.ptr += SIZE_T{ i } * size;
		bench.device->CreateUnorderedAccessView(t, nullptr, v, at);
	};
	const auto turnTo = [&](ID3D12Resource* t, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after) {
		const auto b = xemfg_standalone::Transition(t, before, after);
		bench.list->ResourceBarrier(1, &b);
	};
	const auto run = [&](int i, const void* constants, UINT views, UINT w, UINT height) {
		ID3D12DescriptorHeap* heaps[] = { heap.Get() };
		bench.list->SetDescriptorHeaps(1, heaps);
		auto at = heap->GetGPUDescriptorHandleForHeapStart();
		at.ptr += UINT64{ views } * size;
		bench.list->SetComputeRootSignature(roots[i].Get());
		bench.list->SetPipelineState(passes[i].Get());
		bench.list->SetComputeRoot32BitConstants(0, counts[i][0], constants, 0);
		bench.list->SetComputeRootDescriptorTable(1, at);
		bench.list->Dispatch((w + 7u) / 8u, (height + 7u) / 8u, 1);
	};
	const auto place = [](ID3D12Resource* buffer, UINT64 offset, DXGI_FORMAT f, UINT w, UINT height, UINT pitch) {
		D3D12_TEXTURE_COPY_LOCATION at{};
		at.pResource = buffer;
		at.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
		at.PlacedFootprint = { offset, { f, w, height, 1u, pitch } };
		return at;
	};
	const auto whole = [](ID3D12Resource* t) {
		D3D12_TEXTURE_COPY_LOCATION at{};
		at.pResource = t;
		return at;
	};

	Figure figure;
	std::vector<uint8_t> weapon(size_t{ kWidth } * kHeight);
	double yaw = 0.0, sway = 0.0;
	for (int n = 0; n < 34; ++n)
	{
		const double by = n < 4 ? 0.0 : 22.0 * std::sin((n - 4) * 0.21) / focal, now = yaw + by, moved = n < 4 ? 0.0 : (-12.0 * std::sin((n - 4) * 0.21) - sway) * 0.35;
		const Turn turn{ by, 0.0, true };
		sway += moved;
		for (UINT y = 0u; y < kHeight; ++y)
			for (UINT x = 0u; x < kWidth; ++x)
			{
				const double px = x + 0.5 - kWidth * 0.5, py = y + 0.5 - kHeight * 0.5, ax = x + 0.5 - sway, ay = y + 0.5;
				const bool on = weapon[size_t{ y } * kWidth + x] = axe(ax, ay);
				const uint32_t c = gray(on ? 0.35 + 0.2 * std::sin(ax / 2.5) * std::cos(ay / 3.5) + 0.15 * std::sin((ax - ay) / 6.5) : scene(px, py, now));
				std::memcpy(rows + size_t{ y } * kPitch + x * 4u, &c, 4u);
				if ((x & 1u) == 0u || (y & 1u) == 0u)
					continue;
				const Place was = Turned({ px, py }, by, 0.0, focal);
				const float v[2] = { static_cast<float>(on ? -moved : was.x - px), static_cast<float>(on ? 0.0 : was.y - py) };
				std::memcpy(rows + size_t{ kPitch } * kHeight + size_t{ y / 2u } * kPitch + x / 2u * 8u, v, 8u);
			}
		ID3D12Resource *const is = color[n % 2].Get(), *const before = color[(n + 1) % 2].Get();
		for (ID3D12Resource* const t : { is, motion.Get() })
		{
			turnTo(t, kRead, D3D12_RESOURCE_STATE_COPY_DEST);
			const auto to = whole(t), from = t == is ? place(up.Get(), 0u, kColor, kWidth, kHeight, kPitch) : place(up.Get(), UINT64{ kPitch } * kHeight, DXGI_FORMAT_R32G32_FLOAT, kMapWidth, kMapHeight, kPitch);
			bench.list->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
			turnTo(t, D3D12_RESOURCE_STATE_COPY_DEST, kRead);
		}
		// HostWarpTake.hlsl, and what the processor makes of its places
		const struct
		{
			uint32_t size[2], grid[2], picture[2], motionBase[2], motionSize[2];
			float motionScale[2];
			uint32_t hasScene, hasInterface, hasBefore, unused, depthBase[2], depthSize[2];
			Nearer nearer;
		} take{ { kMapWidth, kMapHeight }, { 32u, 18u }, { kWidth, kHeight }, {}, { kMapWidth, kMapHeight }, { 1.0f, 1.0f }, bare ? 1u : 0u, 0u, n ? 1u : 0u, 0u, {}, { kMapWidth, kMapHeight }, {} };
		see(motion.Get(), DXGI_FORMAT_R32G32_FLOAT, 0u);
		see(is, kColor, 1u);
		see(before, kColor, 2u);
		see(bare ? is : nullptr, kColor, 3u); // there is no interface here
		see(nullptr, kColor, 4u);
		see(nullptr, DXGI_FORMAT_R32_FLOAT, 5u);
		see(nullptr, DXGI_FORMAT_R32_UINT, 6u);
		write(kept.Get(), 7u);
		D3D12_UNORDERED_ACCESS_VIEW_DESC u{};
		u.Format = DXGI_FORMAT_R32G32B32A32_FLOAT;
		u.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
		u.Buffer.NumElements = kPlaces;
		write(places.Get(), 8u, &u);
		turnTo(kept.Get(), kRead, kWrite);
		run(0, &take, 0u, kMapWidth, kMapHeight);
		turnTo(kept.Get(), kWrite, kRead);
		turnTo(places.Get(), kWrite, D3D12_RESOURCE_STATE_COPY_SOURCE);
		bench.list->CopyBufferRegion(back.Get(), 0u, places.Get(), 0u, UINT64{ kPlaces } * 16u);
		turnTo(places.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, kWrite);
		const float* data = nullptr;
		if (!bench.Run() || FAILED(back->Map(0, nullptr, reinterpret_cast<void**>(const_cast<float**>(&data)))))
			return a;
		std::array<MotionSample, kPlaces> samples{};
		std::array<float, kPlaces> stands{};
		for (UINT i = 0u; i < kPlaces; ++i)
		{
			const UINT x = (i % 32u * 2u + 1u) * kMapWidth / 64u, y = (i / 32u * 2u + 1u) * kMapHeight / 36u;
			samples[i] = { static_cast<float>(x * 2u + 1u) - kWidth * 0.5f, static_cast<float>(y * 2u + 1u) - kHeight * 0.5f, data[i * 4u], data[i * 4u + 1u] };
			stands[i] = data[i * 4u + 3u] > 0.0f ? data[i * 4u + 2u] : -1.0f;
		}
		back->Unmap(0, nullptr);
		if (n)
			figure.Learn(samples, stands.data(), turn, focal);

		const struct
		{
			uint32_t size[2];
			float picture[2], turn[4], focal;
			uint32_t learn, fresh, nearby;
			std::array<uint32_t, 36u> cells;
			Nearer nearer;
			float sway[2];
		} hold{ { kMapWidth, kMapHeight }, { static_cast<float>(kWidth), static_cast<float>(kHeight) }, { static_cast<float>(std::sin(by)) }, static_cast<float>(focal), n ? 1u : 0u,
			n ? 0u : 1u, 0u, figure.Packed(), {}, { static_cast<float>(figure.Sway().x), static_cast<float>(figure.Sway().y) } };
		see(kept.Get(), DXGI_FORMAT_R16G16B16A16_FLOAT, 9u);
		see(held[n % 2].Get(), DXGI_FORMAT_R8G8_UNORM, 10u);
		see(nullptr, DXGI_FORMAT_R32_FLOAT, 11u);
		write(held[(n + 1) % 2].Get(), 12u);
		write(wide.Get(), 13u);
		turnTo(held[(n + 1) % 2].Get(), kRead, kWrite);
		turnTo(wide.Get(), kRead, kWrite);
		run(1, &hold, 9u, kMapWidth, kMapHeight);
		turnTo(held[(n + 1) % 2].Get(), kWrite, kRead);
		turnTo(wide.Get(), kWrite, kRead);

		const Turn on{ by * 0.6, 0.0, true };
		const PictureConstants c = ConstantsOf(kWidth, kHeight, focal, on, turn, 1.0, 1, 1); // the game's own picture is shown: the one before is behind it
		see(is, kColor, 14u);
		see(wide.Get(), DXGI_FORMAT_R8_UNORM, 15u);
		see(is, kColor, 16u);
		see(before, kColor, 17u);
		write(shown.Get(), 18u);
		run(2, &c, 14u, kWidth, kHeight);
		turnTo(shown.Get(), kWrite, D3D12_RESOURCE_STATE_COPY_SOURCE);
		turnTo(wide.Get(), kRead, D3D12_RESOURCE_STATE_COPY_SOURCE);
		const auto from = whole(shown.Get()), map = whole(wide.Get()), to = place(back.Get(), 0u, kColor, kWidth, kHeight, kPitch), mapTo = place(back.Get(), UINT64{ kPitch } * kHeight, DXGI_FORMAT_R8_UNORM, kMapWidth, kMapHeight, kMapPitch);
		bench.list->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
		bench.list->CopyTextureRegion(&mapTo, 0, 0, 0, &map, nullptr);
		turnTo(shown.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, kWrite);
		turnTo(wide.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, kRead);
		const BYTE* got = nullptr;
		if (!bench.Run() || FAILED(back->Map(0, nullptr, reinterpret_cast<void**>(const_cast<BYTE**>(&got)))))
			return a;
		if (n > 8 && std::fabs(by) * focal > 3.0)
		{
			int area = 0, lost = 0, along = 0, beside = 0;
			double off = 0.0;
			for (UINT y = 100u; y < 350u; ++y)
				for (UINT x = 150u; x < 500u; ++x)
				{
					const bool is1 = weapon[size_t{ y } * kWidth + x] != 0, keeps = got[size_t{ kPitch } * kHeight + size_t{ y / 2u } * kMapPitch + x / 2u] > 127;
					area += is1;
					lost += is1 && !keeps;
					along += !is1 && keeps;
					bool close = false;
					for (int j = -12; !is1 && !close && j <= 12; j += 3)
						for (int i = -12; !close && i <= 12; i += 3)
							close = weapon[static_cast<size_t>(std::clamp(static_cast<int>(y) + j, 0, static_cast<int>(kHeight) - 1)) * kWidth + static_cast<size_t>(static_cast<int>(x) + i)] != 0;
					if (!close)
						continue;
					++beside;
					off += std::abs(static_cast<int>(got[size_t{ y } * kPitch + x * 4u]) - static_cast<int>(gray(scene(x + 0.5 - kWidth * 0.5, y + 0.5 - kHeight * 0.5, now + on.right)) & 255u));
				}
			a.scene += static_cast<double>(along) / area;
			a.lost += static_cast<double>(lost) / area;
			a.off += off / beside;
			++a.pictures;
		}
		back->Unmap(0, nullptr);
		yaw = now;
	}
	up->Unmap(0, nullptr);
	a.ran = a.pictures > 15;
	for (double* const of : { &a.scene, &a.lost, &a.off })
		*of /= (std::max)(a.pictures, 1);
	return a;
}

// A frame in the middle between two pictures of a camera that goes around a hero, and is to go on. How far it is off on average from what the camera shows then,
// of 255: as it is, turned as a whole with the hero held, and each place by how far away it is
struct Around
{
	bool ran = false;
	double stays = 0.0, turned = 0.0, orbits = 0.0, hero = 0.0; // hero: of the last one, where the hero is
	std::string Say() const
	{
		char text[120];
		std::snprintf(text, sizeof(text), "%.2f of 255 off, turned as a whole %.2f, as it is %.2f, the hero %.2f", orbits, turned, stays, hero);
		return text;
	}
};
inline Around GoAround(Bench& bench, double between, double further)
{
	constexpr double kDistance = 3.5, kBegin = 0.5, kPitch = 0.1;
	const double focal = Focal360();
	const auto behind = [&](double yaw) { return orbit_scene::Behind({}, yaw, kPitch, kDistance); };
	const auto picture = [&](const orbit_scene::Camera& c, std::vector<bool>* hero) {
		Image all(size_t{ kWidth } * kHeight);
		for (UINT y = 0u; y < kHeight; ++y)
			for (UINT x = 0u; x < kWidth; ++x)
			{
				double sum = 0.0;
				bool of = false;
				for (int i = 0; i < 4; ++i)
				{
					const orbit_scene::Seen seen = orbit_scene::Look(c, (x + 0.25 + (i & 1) * 0.5 - kWidth * 0.5) / focal, (y + 0.25 + (i >> 1) * 0.5 - kHeight * 0.5) / focal, {}, true);
					sum += seen.light;
					of |= seen.hero;
				}
				all[size_t{ y } * kWidth + x] = static_cast<BYTE>(std::lround(std::clamp(sum * 0.25, 0.0, 1.0) * 255.0));
				if (hero)
					hero->push_back(of);
			}
		return all;
	};
	const auto turnOf = [](const orbit_scene::Camera& from, const orbit_scene::Camera& to) {
		// How the axes of the one lie in the other: to the right, down, ahead
		const orbit_scene::V3 mine[3] = { to.right, to.down, to.ahead }, its[3] = { from.right, from.down, from.ahead };
		double m[3][3];
		for (int i = 0; i < 3; ++i)
			for (int j = 0; j < 3; ++j)
				m[i][j] = orbit_scene::Dot(mine[i], its[j]);
		const Turn t = Lens::OfMatrix(m, true);
		return t;
	};
	const orbit_scene::Camera older = behind(-between * 0.5), newer = behind(between * 0.5), frame = behind(0.0), shown = behind(further);
	std::vector<bool> hero, heroNow;
	const Image was = picture(older, nullptr), is = picture(newer, nullptr), now = picture(frame, &heroNow), wanted = picture(shown, &hero);
	std::vector<float> nearness(size_t{ kMapWidth } * kMapHeight);
	Image wide(nearness.size()), free(nearness.size()), whole, each;
	for (UINT y = 0u; y < kMapHeight; ++y)
		for (UINT x = 0u; x < kMapWidth; ++x)
		{
			const orbit_scene::Seen seen = orbit_scene::Look(newer, (x * 2.0 + 1.0 - kWidth * 0.5) / focal, (y * 2.0 + 1.0 - kHeight * 0.5) / focal, {}, true);
			const size_t i = size_t{ y } * kMapWidth + x;
			nearness[i] = static_cast<float>(kBegin / seen.far_);
			wide[i] = seen.hero ? 255 : 0;
		}
	const Turn turn = turnOf(shown, frame), seen = turnOf(newer, older);
	const PictureConstants c = ConstantsOf(kWidth, kHeight, focal, turn, seen, 0.5, 1, 1);
	const OrbitConstants o = OrbitOf(c, turn, seen, 0.5, Way{ 0.0, 0.0, kDistance / kBegin });
	Around a;
	a.ran = Pass(bench, g_XemfgHostWarpDraw, sizeof(g_XemfgHostWarpDraw), &c, sizeof(c) / 4u, { { &now, kWidth, kHeight, false }, { &wide, kMapWidth, kMapHeight, true }, { &is, kWidth, kHeight, false }, { &was, kWidth, kHeight, false } }, 1u, false, nullptr, whole) &&
		Pass(bench, g_XemfgHostWarpOrbit, sizeof(g_XemfgHostWarpOrbit), &o, sizeof(o) / 4u, { { &now, kWidth, kHeight, false }, { &free, kMapWidth, kMapHeight, true }, { &is, kWidth, kHeight, false }, { &was, kWidth, kHeight, false }, { nullptr, kMapWidth, kMapHeight, true, &nearness } }, 1u, false, nullptr, each);
	size_t n = 0u, of = 0u;
	for (UINT y = 8u; a.ran && y < kHeight - 8u; ++y)
		for (UINT x = 56u; x < kWidth - 56u; ++x) // what comes in at an edge is another matter
		{
			const size_t i = size_t{ y } * kWidth + x;
			const auto off = [&](const Image& got) { return std::abs(static_cast<double>(got[i]) - wanted[i]); };
			if (hero[i] && heroNow[i])
			{
				a.hero += off(each);
				++of;
				continue;
			}
			a.stays += off(now);
			a.turned += off(whole);
			a.orbits += off(each);
			++n;
		}
	for (double* const sum : { &a.stays, &a.turned, &a.orbits })
		*sum /= static_cast<double>((std::max)(n, size_t{ 1u }));
	a.hero /= static_cast<double>((std::max)(of, size_t{ 1u }));
	return a;
}

// The turn that the graphics card takes by itself (LateTurn.h). It is held back while newer ones are put there, more than there are cells
inline void LateChecks(Bench& bench)
{
	const Turn seen{ 0.06, 0.01, true }, old{ 0.01, 0.0, true }, newest{ 0.045, -0.012, true };
	const Image frame = Look({}, false), after = Look(ToNewer(seen, 0.5), false), before = Look(ToOlder(seen, 0.5), false), wide(size_t{ kMapWidth } * kMapHeight);
	const auto constants = [&](const Turn& turn) { return ConstantsOf(kWidth, kHeight, Focal360(), turn, seen, 0.5, 1, 1); };
	const auto draw = [&](const Turn& turn, const Late* late) {
		const PictureConstants c = constants(turn);
		Image got;
		const bool ran = Pass(bench, g_XemfgHostWarpDraw, sizeof(g_XemfgHostWarpDraw), &c, sizeof(c) / 4u, { { &frame, kWidth, kHeight, false }, { &wide, kMapWidth, kMapHeight, true },
			{ &after, kWidth, kHeight, false }, { &before, kWidth, kHeight, false } }, 1u, false, nullptr, got, nullptr, late);
		return ran ? got : Image{};
	};
	const Image first = draw(old, nullptr), last = draw(newest, nullptr);

	constexpr int kEnough = static_cast<int>(LateTurn::kCells) * 2 + 3;
	std::atomic<int> times{ 0 };
	LateTurn* by = nullptr;
	LateTurn late([&] { // from its own thread: on the way to the newest one, which it stays at
		const int n = (std::min)(++times, kEnough);
		const double share = static_cast<double>(n) / kEnough;
		const Turn turn = n == kEnough ? newest : Turn{ old.right + (newest.right - old.right) * share, newest.down * share, true };
		const PictureConstants c = constants(turn);
		by->Put(&c, sizeof(c), turn, 1000 + n);
	});
	by = &late;
	const bool made = SUCCEEDED(late.Make(bench.device.Get()));
	const auto differs = [](const Image& a, const Image& b) {
		size_t n = a.size() != b.size() || a.empty() ? ~size_t{ 0u } : 0u;
		for (size_t i = 0u; n != ~size_t{ 0u } && i < a.size(); ++i)
			n += a[i] != b[i];
		return n;
	};
	const Late stays{ late, old, [](ID3D12Fence*, UINT64) {} };
	const Image untouched = made ? draw(old, &stays) : Image{};
	const Late follows{ late, old, [&](ID3D12Fence* fence, UINT64 value) {
		late.Follow(fence, value);
		for (int i = 0; i < 2000 && times < kEnough; ++i)
			Sleep(1);
	} };
	const Image followed = made ? draw(old, &follows) : Image{};
	const int put = times;
	const LateTurn::Cell took = made ? late.Took(kLateSlot) : LateTurn::Cell{};
	Sleep(50);
	const int more = times;
	const Late rests{ late, old, [&](ID3D12Fence* fence, UINT64 value) { // told to rest before the thread is awake, or after it: either way nothing comes any more
		late.Follow(fence, value);
		late.Rest();
		Sleep(30);
		times = 0;
		Sleep(30);
	} };
	const Image rested = made ? draw(newest, &rests) : Image{};
	const int none = times;
	late.Leave();
	Check("Frame Warp: the constants from memory give the picture of those in the list", differs(first, last) > 1000u && differs(untouched, first) == 0u, std::to_string(differs(untouched, first)) + " pixels differ, " +
		std::to_string(differs(first, last)) + " between the two turns");
	Check("Frame Warp: a list that waited has the newest turn", put >= kEnough && differs(followed, last) == 0u && took.right == static_cast<float>(newest.right) && took.at == 1000 + kEnough,
		std::to_string(differs(followed, last)) + " pixels differ, " + std::to_string(put) + " turns were put there");
	Check("Frame Warp: and nothing comes once the graphics card is through with it, or it rests", more <= put + 1 && none == 0 && !rested.empty(), std::to_string(more - put) + " and " + std::to_string(none));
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
	const Shown lined = Turn2(bench, seen, 0.25, turn, 1, 1, false, 0.0, true, true);
	Check("Frame Warp: a line at the edges of the game's pictures doesn't come in with them", lined.ran && lined.strip < 2.0 && lined.worst < 12, lined.Say());
	Check("Frame Warp: the interface of that picture isn't taken along", sign.ran && bare.ran && sign.signs <= own.signs && bare.signs <= own.signs && own.signs < 30 && sign.strip < 2.0 && bare.strip < 2.0, sign.Say() + "; without one " + bare.Say() + "; without them " + own.Say());
	// A dark rim stays the picture's own, also in what comes from the game's pictures at the edge
	const Shown rim = Turn2(bench, seen, 0.25, turn, 1, 1, false, 0.7), along = Turn2(bench, seen, 0.25, turn, 1, 1, false, 0.7, false);
	Check("Frame Warp: the picture's dark rim stays where it is", rim.ran && along.ran && rim.rest < 1.5 && rim.strip < 2.0 && along.rest > rim.rest * 1.5, rim.Say() + "; taken along " + along.Say());
	// A camera that looks 34 degrees down goes over as it turns
	const Shown above = Turn2(bench, Lens::About(0.6, seen), 0.25, Lens::About(0.6, turn), 1, 1, false), level = Turn2(bench, seen, 0.25, turn, 1, 1, false);
	Check("Frame Warp: a camera that looks down turns about the upright axis", above.ran && above.rest < level.rest + 1.0 && above.strip < none.strip * 0.5, above.Say());
	// The view turned back: the older one has it. And further than either has: only what they lack is stretched
	const Shown back = Turn2(bench, { -0.06, 0.0, true }, 0.75, turn, 1, 1, false), partly = Turn2(bench, { 0.038, 0.0, true }, 0.25, turn, 1, 1, false); // the newer one has six pixels more there, without its last two
	Check("Frame Warp: the older picture has it when the view turns back", back.ran && back.strip < 2.0 && back.worst < 12, back.Say());
	// The further it may be turned, the further the middle gets, up to the furthest that there is, and nothing is folded over
	for (const bool down : { false, true })
	{
		bool ran = true, further = true;
		int folded = 0;
		double before = 0.0, least = 1.0;
		std::string all;
		for (const int degrees : { 3, 7, 11, 15, 20, 25 })
		{
			const Turn way{ down ? 0.0 : 1.0, down ? 1.0 : 0.0, true };
			const double by = MostOf(way, degrees, kWidth, kHeight, Focal360()), asked = std::tan(by) * Focal360();
			const Stretched s = Stretch(bench, { way.right * by, way.down * by, true }, down);
			ran = ran && s.ran;
			further = further && s.middle > before + 5.0;
			before = s.middle;
			least = (std::min)(least, s.middle / asked);
			folded += s.folded;
			char text[48];
			std::snprintf(text, sizeof(text), "%s%.0f of %.0f", all.empty() ? "" : ", ", s.middle, asked);
			all += text;
		}
		Check(down ? "Frame Warp: down, a larger limit turns the middle further and folds nothing" : "Frame Warp: a larger limit turns the middle further and folds nothing", ran && further && least > 0.8 && folded == 0, all + " pixels, " + std::to_string(folded) + " folded");
	}
	const Shown forgets = Remembered(bench, false, false), remembers = Remembered(bench, true, false), signs = Remembered(bench, true, true), darkens = Remembered(bench, true, false, 0.4);
	Check("Frame Warp: a view that turns back finds what was at the edge a moment ago", forgets.ran && remembers.ran && remembers.strip < 4.0 && remembers.rest < 2.0 && forgets.strip > remembers.strip * 5.0, remembers.Say() + "; without " + forgets.Say());
	Check("Frame Warp: and not the interface that was there", signs.ran && signs.signs < 30 && signs.strip < 4.0, signs.Say());
	Check("Frame Warp: nor how dark the picture's rim made it", darkens.ran && darkens.strip < 5.0, darkens.Say());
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
		float sway[2];
	} c{ { kMapWidth, kMapHeight }, { static_cast<float>(kWidth), static_cast<float>(kHeight) }, { 0.0f, 1.0f, 0.0f, 1.0f }, static_cast<float>(Focal360()), 0u, 0u, 0u, {}, {}, {} };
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
	const auto told = [](const Near& n) { return n.depths == 576 && n.looks > 550; }; // a place at the edge where the scene comes in has nothing before it
	Check("Frame Warp: how near everything is, and what stands still by the pictures", told(off) && told(is) && told(bits) && told(known), off.Say() + "; " + is.Say() + "; as integers " + bits.Say() + "; " + known.Say());
	Check("Frame Warp: beside an interface that is known", held3(known) && known.sign > 250 && less.ran && less.weapon < 5 && less.limit < 5 && less.sign > 250, known.Say() + "; nearer than anything " + less.Say());
	// Before the weapon's own sway counted it was 0.24, 0.30 and 13 of 255 here: a rim of the scene hung on, and the weapon went along with the view now and then
	const Axe swings = Swing(bench, false), without = Swing(bench, true);
	Check("Frame Warp: a weapon that sways keeps its edge in a quick turn", swings.ran && swings.scene < 0.17 && swings.lost < 0.1 && swings.off < 7.0, swings.Say());
	Check("Frame Warp: and beside an interface that is known", without.ran && without.scene < 0.17 && without.lost < 0.1 && without.off < 7.0, without.Say());

	// A camera that goes around the hero, one way and the other, and one that nothing more is missing of
	const Around one = GoAround(bench, 0.03, 0.03), other = GoAround(bench, 0.03, -0.05), rests = GoAround(bench, 0.03, 0.0);
	Check("Frame Warp: around a hero each place is turned by as much as it is far away", one.ran && other.ran && one.orbits < one.turned * 0.5 && one.orbits < one.stays * 0.4 && other.orbits < other.turned * 0.5 && other.orbits < other.stays * 0.4 && one.hero < 6.0 && other.hero < 8.0,
		one.Say() + "; the other way " + other.Say());
	Check("Frame Warp: and a frame that lacks nothing stays as it is", rests.ran && rests.orbits < 0.3 && rests.hero < 0.3, rests.Say());

	// How near a place is, of a depth that is 1 where the picture begins, and of one that is 0 there
	const Planes planes{ 0.5, 100.0 };
	bool near_ = true;
	int worst = 0;
	for (const bool reversed : { false, true })
	{
		std::vector<float> depths(size_t{ kMapWidth } * kMapHeight);
		const auto far_ = [](UINT x) { return 0.5 + x * 0.05; };
		for (size_t i = 0u; i < depths.size(); ++i)
		{
			const double share = (1.0 / far_(static_cast<UINT>(i % kMapWidth)) - 0.01) / (2.0 - 0.01); // 1 / distance from the one to the other
			depths[i] = static_cast<float>(reversed ? share : 1.0 - share);
		}
		const struct
		{
			uint32_t size[2], depthBase[2], depthSize[2];
			Nearer toNear;
		} n{ { kMapWidth, kMapHeight }, {}, { kMapWidth, kMapHeight }, NearnessOf(planes, reversed) };
		Image got;
		near_ = near_ && Pass(bench, g_XemfgHostWarpNear, sizeof(g_XemfgHostWarpNear), &n, sizeof(n) / 4u, { { nullptr, kMapWidth, kMapHeight, true, &depths }, { nullptr, kMapWidth, kMapHeight, true, nullptr, true } }, 1u, true, nullptr, got);
		for (size_t i = 0u; near_ && i < got.size(); ++i)
			worst = (std::max)(worst, std::abs(got[i] - static_cast<int>(std::lround(255.0 * 0.5 / far_(static_cast<UINT>(i % kMapWidth))))));
	}
	Check("Frame Warp: how near a place is, by either way round of the depth", near_ && worst <= 1, std::to_string(worst) + " of 255 off");

	// Nothing moves although the view turns by 12 pixels: as near as the hero that's what the camera does, and far away it's the interface
	struct
	{
		uint32_t size[2];
		float picture[2], turn[4], focal;
		uint32_t learn, fresh, nearby;
		std::array<uint32_t, 36u> cells;
		Nearer nearer;
		float sway[2], around[4];
	} h{ { kMapWidth, kMapHeight }, { static_cast<float>(kWidth), static_cast<float>(kHeight) }, {}, static_cast<float>(Focal360()), 1u, 1u, 0u, {}, {}, {}, {} };
	const Turn by{ std::atan(12.0 / Focal360()), 0.0, true };
	Turning(by, h.turn);
	const Way way = WayOf(Rotation(by), { 0.0, 0.0, 7.0 });
	h.around[0] = static_cast<float>(way.x), h.around[1] = static_cast<float>(way.y), h.around[2] = static_cast<float>(way.z);
	std::vector<float> places(size_t{ kMapWidth } * kMapHeight);
	for (size_t i = 0u; i < places.size(); ++i)
		places[i] = i % kMapWidth < 160u ? static_cast<float>(1.0 / 7.0) : 0.0f;
	Image nothing(places.size()), wideNow;
	constexpr float rest[4] = { 0.0f, 0.0f, -1.0f, 1.0f };
	const bool held4 = Pass(bench, g_XemfgHostWarpHold, sizeof(g_XemfgHostWarpHold), &h, sizeof(h) / 4u, { { &nothing, kMapWidth, kMapHeight, true }, { nullptr, kMapWidth, kMapHeight, true, &places } }, 2u, true, &rest, wideNow);
	const int hero = held4 ? wideNow[size_t{ 80u } * kMapWidth + 150u] : -1, sign2 = held4 ? wideNow[size_t{ 80u } * kMapWidth + 200u] : -1;
	Check("Frame Warp: what is as near as the hero isn't taken for the interface", held4 && hero == 0 && sign2 > 40, std::to_string(hero) + " of 255 held, the interface " + std::to_string(sign2));
	LateChecks(bench);
	upscale_checks::Messages(bench);
}
} // namespace warp_checks
