#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Light that bounces from one surface to another, and the shade where they hide each other, for games that have neither: from the picture and its
// depth, before the game's upscaler gets them. The upscaler then evens out what is left of the noise, and the interface isn't in the picture yet.
// Only what is on the screen gives light and shade. It takes compute shaders and nothing else, so it runs on every Direct3D 12 graphics card. On
// native Vulkan it runs on the mod's own Direct3D 12 there (src/vulkan/xvk.h), with its shaders as SPIR-V.
//
// The search is after two papers, see SsgiGather.hlsl.

#include "SsgiChoice.h"

#include <d3d12.h>
#include <wrl/client.h>

#include <cstdint>
#include <initializer_list>
#include <memory>
#include <string>
#include <vector>

namespace xemfg_ssgi
{

struct Inputs
{
	ID3D12GraphicsCommandList* list = nullptr;
	ID3D12Resource *color = nullptr, *depth = nullptr, *motion = nullptr;
	D3D12_RESOURCE_STATES colorState{}, depthState{}, motionState{}; // they're left in them
	uint32_t width = 0u, height = 0u;             // the part from the top left that the game draws
	uint32_t motionWidth = 0u, motionHeight = 0u; // the same for the motion vectors
	float motionScaleX = 1.0f, motionScaleY = 1.0f; // to pixels of width and height, from this picture to the one before
	bool inverted = false; // 1 is near
	bool linear = true;    // the picture's numbers are light. Otherwise they're what a display gets
	bool restart = false;  // the picture before was of something else
	float nearPlane = 0.0f, farPlane = 0.0f; // 0: not known
	float verticalFov = 0.0f;                // in radians. 0: not known
	// Of an Unreal game that draws this picture, both of its size, or nullptr. The normals in the world, 0 to 1 for -1 to 1. Metallic, specular,
	// roughness. They're taken only if they agree with the depth
	ID3D12Resource *normals = nullptr, *material = nullptr;
	D3D12_RESOURCE_STATES normalsState{}, materialState{};
};

class Ssgi
{
public:
	// For pictures like these and smaller ones in the same texture. nullptr, and why: not here. spirv: for native Vulkan, one for each of kProgramNames
	static std::unique_ptr<Ssgi> Make(ID3D12Device* device, const Inputs& first, std::string& why, const std::vector<std::vector<uint32_t>>* spirv = nullptr);
	static constexpr const char* kProgramNames[] = { "prepare", "shrink", "gather", "keep", "smooth", "compose", "mirror", "turn", "relief" };
	bool Fits(const Inputs& in) const noexcept;
	// Onto the open list. The picture with the light, of the size and format that the game's has, in kState. It is written again by the next call.
	// The caller lets go of this only when the graphics card is through with its lists
	ID3D12Resource* Record(const Inputs& in, const Settings& settings) noexcept;
	// How the game's own normals went with the depth's, some pictures ago: agree is 1 where they are the same but for relief, sure from 0 to 1 whether
	// the camera's turn is known, share how many places had both
	struct Agreement
	{
		bool known = false;
		float agree = 0.0f, sure = 0.0f, share = 0.0f;
	};
	Agreement Agreed() const noexcept { return agreed; }
	static constexpr uint32_t kLeast = 64u; // pixels, either way
	static constexpr D3D12_RESOURCE_STATES kState = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;

private:
	static constexpr uint32_t kLevels = 5u, kSrvs = 9u, kUavs = 4u, kTable = kSrvs + kUavs, kPasses = 15u, kRing = 16u; // kRing: calls until a table is written again
	struct View
	{
		ID3D12Resource* resource = nullptr;
		DXGI_FORMAT format{};
		uint32_t level = 0u, levels = 1u;
	};
	struct Constants
	{
		uint32_t size[2];
		float tangent[2], motionScale[2], depthTo[2];
		uint32_t flags, frame;
		float radius, thickness, light, shade;
		uint32_t slices, steps, reach;
		float most;
		uint32_t show;
		float mirrors, motionTo[2], resized[2], blur, relief, fadeFrom, ceiling, bright;
	};
	static_assert(sizeof(Constants) == 29u * 4u);

	bool Open(ID3D12Device* d, const Inputs& first, std::string& why, const std::vector<std::vector<uint32_t>>* spirv);
	HRESULT Texture(const wchar_t* name, DXGI_FORMAT f, Microsoft::WRL::ComPtr<ID3D12Resource>& out, UINT16 levels = 1u, D3D12_RESOURCE_FLAGS more = D3D12_RESOURCE_FLAG_NONE, UINT w = 0u, UINT h = 0u) noexcept;
	bool Relief(bool bounce) noexcept; // its textures are there
	void Tell(ID3D12GraphicsCommandList* list) noexcept;
	void Pass(ID3D12GraphicsCommandList* list, uint32_t which, const Constants& c, std::initializer_list<View> read, std::initializer_list<View> write, uint32_t w, uint32_t h) noexcept;

	Microsoft::WRL::ComPtr<ID3D12Device> device;
	D3D12_RESOURCE_DESC made{};
	uint32_t width = 0u, height = 0u; // of the last picture
	Microsoft::WRL::ComPtr<ID3D12RootSignature> root;
	Microsoft::WRL::ComPtr<ID3D12PipelineState> programs[9];
	Microsoft::WRL::ComPtr<ID3D12DescriptorHeap> heap;
	Microsoft::WRL::ComPtr<ID3D12Resource> spare[2]; // native Vulkan: what is bound where nothing is, to be read and to be written
	Microsoft::WRL::ComPtr<ID3D12Resource> distance, light, facing, found, smooth, lit, kept[2], keptFar[2], keptAge[2];
	uint32_t turn = 0u, pass = 0u;
	Microsoft::WRL::ComPtr<ID3D12Resource> mirrored; // from the first time that it is asked for
	bool any = false; // there is light of a picture before
	bool dull = false; // mirrored can't be made
	// From the first time that there is relief: which way everything faces with it, how the camera is turned, and where the light comes from, as
	// found, kept and evened out
	Microsoft::WRL::ComPtr<ID3D12Resource> tilted, turned, whence, whenceKept[2], whenceSmooth;
	Microsoft::WRL::ComPtr<ID3D12Resource> told; // kRing times what turned has, for Agreed
	const uint8_t* tells = nullptr;
	uint64_t toldAt = 0u; // the slots of it that were written, a bit each
	Agreement agreed;
	bool flat = false;   // they can't be made
	bool turnedTo = false; // whenceKept has the picture before
};

} // namespace xemfg_ssgi
