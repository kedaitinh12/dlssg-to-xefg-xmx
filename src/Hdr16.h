// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include "NGX.h"

#include <d3d12.h>
#include <wrl/client.h>

#include <cstdint>

// 16-bit HDR (scRGB) back buffers, which XeFG doesn't take. The frame generator gets HDR10 ones made from them, through its parameters, and
// what it generates is written to the game's output as 16-bit HDR again (shaders and conversion: upstream dlssg-to-xefg by FakeMichau, after
// build 25). Real frames never go through the conversion, they are copied as the game made them.
class Hdr16
{
public:
	Hdr16() = default;
	~Hdr16();
	Hdr16(const Hdr16&) = delete;
	Hdr16& operator=(const Hdr16&) = delete;

	// Whether a frame with this back buffer goes through here. XEFG_HDR16=0 says no for all
	static bool Needs(ID3D12Resource* backbuffer) noexcept;

	// Before the generator's evaluation, on the same lists. Null: it can't be converted, the generator gets the game's own
	const NGXParameter* Begin(ID3D12Device* device, ID3D12GraphicsCommandList* list, const NGXParameter& game);
	// After it
	void End(ID3D12GraphicsCommandList* list, bool succeeded);
	// The game went back to colors XeFG takes: gives the textures back
	void Drop();
	bool Holds() const noexcept { return backbuffer != nullptr; }

private:
	template <class T> using ComPtr = Microsoft::WRL::ComPtr<T>;
	static constexpr uint32_t MaxFrames = 5;
	static constexpr uint32_t Sets = 128; // of descriptors, handed out in turn: lists recorded a few frames back still use theirs

	// The game's parameters with other textures for some names
	class Parameters final : public NGXParameter
	{
	public:
		NGXParameter* game = nullptr;
		ID3D12Resource* backbuffer = nullptr;
		ID3D12Resource* hudless = nullptr;
		ID3D12Resource* output = nullptr;

		void Set(const char* name, unsigned long long value) override { game->Set(name, value); }
		void Set(const char* name, float value) override { game->Set(name, value); }
		void Set(const char* name, double value) override { game->Set(name, value); }
		void Set(const char* name, unsigned int value) override { game->Set(name, value); }
		void Set(const char* name, int value) override { game->Set(name, value); }
		void Set(const char* name, ID3D11Resource* value) override { game->Set(name, value); }
		void Set(const char* name, ID3D12Resource* value) override { game->Set(name, value); }
		void Set(const char* name, void* value) override { game->Set(name, value); }
		NGXResult Get(const char* name, unsigned long long* value) const override { return game->Get(name, value); }
		NGXResult Get(const char* name, float* value) const override { return game->Get(name, value); }
		NGXResult Get(const char* name, double* value) const override { return game->Get(name, value); }
		NGXResult Get(const char* name, unsigned int* value) const override { return game->Get(name, value); }
		NGXResult Get(const char* name, int* value) const override { return game->Get(name, value); }
		NGXResult Get(const char* name, ID3D11Resource** value) const override { return game->Get(name, value); }
		NGXResult Get(const char* name, ID3D12Resource** value) const override;
		NGXResult Get(const char* name, void** value) const override;
		void Reset() override { game->Reset(); }

	private:
		bool Own(const char* name, ID3D12Resource*& value) const noexcept;
	};

	bool CreatePass(ID3D12Device* device);
	void Retire(ComPtr<ID3D12Resource>& texture);
	bool Ensure(ComPtr<ID3D12Resource>& texture, const D3D12_RESOURCE_DESC& like, DXGI_FORMAT format, D3D12_RESOURCE_STATES state, const wchar_t* name);
	void Convert(ID3D12GraphicsCommandList* list, ID3D12Resource* target, D3D12_RESOURCE_STATES targetState, ID3D12Resource* source,
		D3D12_RESOURCE_STATES sourceState, uint32_t baseX, uint32_t baseY, bool toPq);

	ComPtr<ID3D12Device> device;
	ComPtr<ID3D12RootSignature> rootSignature;
	ComPtr<ID3D12PipelineState> pipeline;
	ComPtr<ID3D12DescriptorHeap> heap;
	uint32_t next = 0;
	bool failed = false;

	Parameters parameters;
	ComPtr<ID3D12Resource> backbuffer, hudless, outputs[MaxFrames]; // HDR10, in the states the generator takes the game's in
	// The game's back buffer as it is, for real frames written once the game may be writing the next one. Two in turn: with overlapping
	// sets the last one's real frame may still be read while the next set is captured
	ComPtr<ID3D12Resource> exact[2];
	uint32_t exactAt = 0;
	ComPtr<ID3D12Resource> writable; // for an output of the game's no shader can write
	bool keepExact = false, exactValid = false;
	ID3D12Resource* realWritten = nullptr; // this set's real frame is there already. Only compared: it may be the swap chain's

	// Of the evaluation under way
	ID3D12Resource* gameOutput = nullptr;
	ID3D12Resource* gameBackbuffer = nullptr;
	uint32_t index = 0;
	bool interpolates = false;
	bool captured = false; // into OptiScaler's capture list
};
