// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include "NGX.h"

#include <d3d12.h>
#include <wrl/client.h>

#include <cstdint>

// A game with lens distortion, as Monster Hunter Wilds, gives a distorted picture, the depth and the motion vectors from before that, and a field
// that leads from one to the other. XeFG has no input for such a field, and what it makes near the picture's edges has copies. Here the two are
// distorted like the picture first, and the frame generator gets them in place of the game's, through its parameters (shader and rules: upstream
// dlssg-to-xefg by FakeMichau, build 36, FrameGenerator::DistortInputs). In games without a field nothing of this runs.
class LensInputs
{
public:
	LensInputs() = default;
	~LensInputs();
	LensInputs(const LensInputs&) = delete;
	LensInputs& operator=(const LensInputs&) = delete;

	// Whether the game gives a field. XEFG_LENS_FIELD=0 says no for all
	static bool Needs(const NGXParameter& game) noexcept;
	static bool Allowed() noexcept; // by that. Native Vulkan has a pass of its own (VulkanRuntime.cpp)

	// Before the generator's evaluation, on the same lists. Null: it can't be done, the generator gets the game's own
	const NGXParameter* Begin(ID3D12Device* device, ID3D12GraphicsCommandList* list, const NGXParameter& game);
	// After it
	void End();
	// The game gives no field any more: gives the textures back
	void Drop();
	bool Holds() const noexcept { return depth != nullptr; }

private:
	template <class T> using ComPtr = Microsoft::WRL::ComPtr<T>;
	static constexpr uint32_t Sets = 16; // of descriptors, handed out in turn: lists recorded a few frames back still use theirs
	static constexpr uint32_t Views = 5;

	// The game's parameters with the distorted two, which are whole textures of the same size with vectors in their pixels
	class Parameters final : public NGXParameter
	{
	public:
		NGXParameter* game = nullptr;
		ID3D12Resource* depth = nullptr;
		ID3D12Resource* vectors = nullptr;

		void Set(const char* name, unsigned long long value) override { game->Set(name, value); }
		void Set(const char* name, float value) override { game->Set(name, value); }
		void Set(const char* name, double value) override { game->Set(name, value); }
		void Set(const char* name, unsigned int value) override { game->Set(name, value); }
		void Set(const char* name, int value) override { game->Set(name, value); }
		void Set(const char* name, ID3D11Resource* value) override { game->Set(name, value); }
		void Set(const char* name, ID3D12Resource* value) override { game->Set(name, value); }
		void Set(const char* name, void* value) override { game->Set(name, value); }
		NGXResult Get(const char* name, unsigned long long* value) const override { return game->Get(name, value); }
		NGXResult Get(const char* name, float* value) const override;
		NGXResult Get(const char* name, double* value) const override { return game->Get(name, value); }
		NGXResult Get(const char* name, unsigned int* value) const override;
		NGXResult Get(const char* name, int* value) const override { return game->Get(name, value); }
		NGXResult Get(const char* name, ID3D11Resource** value) const override { return game->Get(name, value); }
		NGXResult Get(const char* name, ID3D12Resource** value) const override;
		NGXResult Get(const char* name, void** value) const override;
		void Reset() override { game->Reset(); }

	private:
		ID3D12Resource* Own(const char* name) const noexcept;
	};

	struct Pass
	{
		ComPtr<ID3D12RootSignature> rootSignature;
		ComPtr<ID3D12PipelineState> pipeline;
		ComPtr<ID3D12DescriptorHeap> heap;
		uint32_t next = 0;
		bool failed = false;
	};

	bool CreatePass(Pass& pass, bool integers);
	void Retire(ComPtr<ID3D12Resource>& texture);
	bool Ensure(ComPtr<ID3D12Resource>& texture, uint32_t width, uint32_t height, DXGI_FORMAT format, const wchar_t* name);
	bool Distort(ID3D12GraphicsCommandList* list, const NGXParameter& game, ID3D12Resource* field, ID3D12Resource* gameDepth, ID3D12Resource* gameVectors);

	ComPtr<ID3D12Device> device;
	Pass passes[2]; // 1: for a depth that is a texture of integers
	ComPtr<ID3D12Resource> depth, vectors; // in the state the generator takes the game's in
	Parameters parameters;
	bool valid = false;    // they are this real frame's
	bool captured = false; // into OptiScaler's capture list
};
