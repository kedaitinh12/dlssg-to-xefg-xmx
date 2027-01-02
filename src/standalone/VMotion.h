#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// V Motion: where everything in a picture was in the picture before, found in the two pictures alone. It is made of what Optical F5Low, Frayxel, Laminar and AeonSR each
// do best, as measured on scenes whose motion is known, and none of it is an average of two of them: a place has one vector, the one that fits it. Plain compute shaders of Direct3D
// 12's feature level 11. What is from whom is in NOTICE.md, how it goes in shaders/VMotion.hlsli.

#include <d3d12.h>
#include <wrl/client.h>

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace xemfg_standalone
{

class VMotion
{
public:
	// What the picture's values mean: as for a display, scRGB or HDR10's
	enum class Encoding : uint32_t { Srgb, ScRgb, Pq };

	bool Init(ID3D12Device* device, std::string& error);
	// The motion from this picture to the one that the last call had. picture: to be read by a compute shader, and it stays so. False: nothing was recorded, Error() says why
	bool Dispatch(ID3D12GraphicsCommandList* list, ID3D12Resource* picture, DXGI_FORMAT format, Encoding encoding) noexcept;
	// The next one has nothing to do with the last
	void Reset() noexcept { have = followed = valid = false; }
	// While it is on a picture is only kept, for the one after it
	void KeepOnly(bool on) noexcept { keepOnly = on; }
	// Which of the two it makes
	void Want(bool aFlow, bool aPairs) noexcept { wantFlow = aFlow, wantPairs = aPairs; }

	// All of these are readable by a compute shader between two calls
	bool FlowValid() const noexcept { return valid; }
	// Half the picture's size, xy: to where it was in the picture before, in the picture's pixels. R16G16B16A16_FLOAT, as OpticalFlowDx12's
	ID3D12Resource* Flow() const noexcept { return flow.texture.Get(); }
	// One for 4 x 4 pixels, both ways: as Frayxel::Vectors(), and what was hidden keeps what fits it best, as Frayxel makes its frames from that
	ID3D12Resource* Pairs() const noexcept { return pairs.texture.Get(); }
	// The brightness at half the size, in the red channel
	static constexpr DXGI_FORMAT kLightFormat = DXGI_FORMAT_R10G10B10A2_UNORM;
	ID3D12Resource* LumaOfLastFrame() const noexcept { return light[now].empty() ? nullptr : light[now].front().texture.Get(); }
	ID3D12Resource* LumaOfFrameBefore() const noexcept { return light[now ^ 1u].empty() ? nullptr : light[now ^ 1u].front().texture.Get(); }
	const std::string& Error() const noexcept { return error; }

private:
	enum Kernel : uint32_t { Light, Shrink, Cut, Coarse, Step, Fine, Spread, Whole, Mend, Widen, Pair, Kernels };
	struct Tex
	{
		Microsoft::WRL::ComPtr<ID3D12Resource> texture;
		uint32_t width = 0u, height = 0u;
		D3D12_RESOURCE_STATES is = D3D12_RESOURCE_STATE_COMMON;
	};
	struct Constants // cbuffer Settings
	{
		uint32_t size[2], cells[2], parents[2];
		float scale, unused;
		uint32_t flags, encoding;
		uint32_t padding[54];
	};
	static_assert(sizeof(Constants) == 256u);
	using Both = std::array<Tex, 2>; // from the newer picture to the older one, and the other way
	static constexpr uint32_t kViews = 8u, kRuns = 384u; // of a pass; passes that the graphics card may have at once: 48 at most for a picture

	bool Prepare(uint32_t w, uint32_t h) noexcept;
	void Turn(ID3D12GraphicsCommandList* list, std::initializer_list<Tex*> textures, D3D12_RESOURCE_STATES to) noexcept;
	void Run(ID3D12GraphicsCommandList* list, Kernel kernel, const Constants& c, const std::array<ID3D12Resource*, 6>& in, Tex& out, uint32_t group = 8u) noexcept;
	void HandOn(ID3D12GraphicsCommandList* list, size_t level) noexcept;

	Microsoft::WRL::ComPtr<ID3D12Device> device;
	Microsoft::WRL::ComPtr<ID3D12RootSignature> root;
	std::array<Microsoft::WRL::ComPtr<ID3D12PipelineState>, Kernels> pso;
	Microsoft::WRL::ComPtr<ID3D12DescriptorHeap> heap;
	Microsoft::WRL::ComPtr<ID3D12Resource> constants;
	uint8_t* mapped = nullptr;
	uint32_t viewSize = 0u, width = 0u, height = 0u, run = 0u, now = 0u;
	std::vector<Tex> light[2];       // half the picture's size first. [now]: of the newest
	std::vector<Both> vectors, other; // one for 4 x 4 of these
	Both before;                      // the last pair's, of the first size
	Both whole;                       // what most of the picture does
	Tex flow, pairs, cut;
	DXGI_FORMAT pictureFormat = DXGI_FORMAT_UNKNOWN;
	bool have = false, followed = false, valid = false, keepOnly = false, wantFlow = true, wantPairs = false;
	std::string error;
};

} // namespace xemfg_standalone
