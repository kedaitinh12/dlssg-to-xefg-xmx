// SPDX-License-Identifier: GPL-3.0-or-later
//
// The standalone host's frames by Frayxel (Frayxel.h) instead of XeFG: for graphics cards that XeFG doesn't run on, for when libxess_fg.dll isn't
// there, and to compare the two. It needs nothing but the pictures, and takes the game's own motion vectors where it is given them.

#include "Generator.h"

#include "Dx12.h"
#include "Frayxel.h"
#include "PacerPolicy.h"

#include <utility>

using Microsoft::WRL::ComPtr;

namespace xemfg_standalone
{
namespace
{
constexpr auto kRead = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;

class FrayxelGenerator final : public Generator
{
public:
	FrayxelGenerator(ID3D12Device* d, const Frayxel::Extras& extras) : device(d) { frayxel.Use(extras); }
	const char* Name() const noexcept override { return "Frayxel"; }
	const char* OnlyEvenSteps() noexcept override { return nullptr; }
	bool FindsMotion() const noexcept override { return true; }

	bool Create(ID3D12GraphicsCommandList*, uint32_t, uint32_t, std::string&) override { return true; } // the first picture says of what format it is

	void Destroy() noexcept override
	{
		frayxel.Release();
		for (auto& p : own)
			p.Reset();
	}

	bool Make(ID3D12GraphicsCommandList* list, const GeneratorInputs& in, ID3D12Resource* frame, uint32_t index, uint32_t count, float share) override
	{
		if (index == 1u && !Next(list, in))
			return false;
		if (alone)
			Copy(list, in.picture, frame, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
		else
			frayxel.Frame(list, own[turn ^ 1u].Get(), own[turn].Get(), frame, share > 0.0f ? share : EvenShare(index, count));
		return true;
	}

	bool MakesPairs() const noexcept override { return true; }
	bool MakePair(ID3D12GraphicsCommandList* list, const GeneratorInputs& in, ID3D12Resource* frame, ID3D12Resource* mirrored, uint32_t index, uint32_t count) override
	{
		if (index == 1u && !Next(list, in))
			return false;
		if (alone)
		{
			Copy(list, in.picture, frame, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
			Copy(list, in.picture, mirrored, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
		}
		else
			frayxel.Both(list, own[turn ^ 1u].Get(), own[turn].Get(), frame, mirrored, EvenShare(index, count));
		return true;
	}

private:
	// The last two pictures are kept: the host's own are written over once they have been shown
	bool Next(ID3D12GraphicsCommandList* list, const GeneratorInputs& in)
	{
		alone = in.restart;
		if (!own[0] || !own[1])
		{
			const D3D12_RESOURCE_DESC d = in.picture->GetDesc();
			std::string error;
			if (!frayxel.Prepare(device.Get(), in.width, in.height, d.Format, in.pq, error))
				return false;
			for (auto& p : own)
				if (FAILED(MakeResource(device.Get(), TextureDesc(in.width, in.height, d.Format, D3D12_RESOURCE_FLAG_NONE), D3D12_HEAP_TYPE_DEFAULT,
						D3D12_HEAP_FLAG_NONE, kRead, p)))
					return false;
			alone = true;
		}
		turn ^= 1u;
		Copy(list, in.picture, own[turn].Get(), kRead);
		if (alone)
			return true;
		D3D12_RESOURCE_BARRIER b = Transition(in.motion, D3D12_RESOURCE_STATE_COPY_DEST, kRead);
		if (in.games)
			list->ResourceBarrier(1u, &b);
		frayxel.Search(list, own[turn ^ 1u].Get(), own[turn].Get(), in.games ? in.motion : nullptr, in.found);
		std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
		if (in.games)
			list->ResourceBarrier(1u, &b);
		return true;
	}

	static void Copy(ID3D12GraphicsCommandList* list, ID3D12Resource* picture, ID3D12Resource* to, D3D12_RESOURCE_STATES is) noexcept
	{
		D3D12_RESOURCE_BARRIER b[2] = { Transition(picture, kRead, D3D12_RESOURCE_STATE_COPY_SOURCE), Transition(to, is, D3D12_RESOURCE_STATE_COPY_DEST) };
		list->ResourceBarrier(2u, b);
		list->CopyResource(to, picture);
		for (auto& t : b)
			std::swap(t.Transition.StateBefore, t.Transition.StateAfter);
		list->ResourceBarrier(2u, b);
	}

	ComPtr<ID3D12Device> device;
	Frayxel frayxel;
	ComPtr<ID3D12Resource> own[2];
	uint32_t turn = 0u;
	bool alone = true;
};
} // namespace

std::unique_ptr<Generator> MakeFrayxelGenerator(ID3D12Device* device, bool rails, bool parts, bool sharp, bool still, bool rank)
{
	return std::make_unique<FrayxelGenerator>(device, Frayxel::Extras{ rails, parts, sharp, still, rank });
}

} // namespace xemfg_standalone
