// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include "EvenSteps.h"

#include <d3d12.h>
#include <wrl/client.h>

#include <vector>

// Has some rows of some frames copied for EvenSteps.h and tells the log what came of them, on D3D12: in a game with DLSS-G, behind OptiScaler's XeFG
// output and in the standalone, not in a Vulkan game (src/vulkan/VulkanRuntime.cpp). Only while there is a log. Nothing waits: what was copied is read a
// few real frames later. XEFG_STEPS=2 in the environment looks at every second pair of real frames that it can in place of every 300th, for a test, and 0 at none.
// XEFG_STEPS=2,3 tells after three of them, not eight
class StepWatch
{
public:
	~StepWatch() { Reset(); }

	// Before the first generated frame of a pair of real ones
	void Next() noexcept;
	// Whether the frames of this pair are to be given to Frame
	bool Wants() const noexcept { return wants_; }
	// Each generated frame, once it's as it is going to be shown, from index 1 on. generated: in UNORDERED_ACCESS, older and newer, the real ones, in
	// NON_PIXEL_SHADER_RESOURCE, which they stay in. All are whole pictures of the same size and format, or nothing is done
	void Frame(ID3D12Device* device, ID3D12GraphicsCommandList* list, uint32_t index, uint32_t count, ID3D12Resource* generated, ID3D12Resource* older, ID3D12Resource* newer) noexcept;
	void Reset() noexcept;

private:
	static constexpr uint32_t kLatency = 8u; // real frames until the CPU reads them

	struct Often { uint32_t every = EvenSteps::kEvery, pairs = EvenSteps::kPairs; };
	static const Often& How() noexcept;
	bool Ready(ID3D12Device* device, const D3D12_RESOURCE_DESC& desc) noexcept;
	void Read() noexcept;
	void Take(ID3D12GraphicsCommandList* list, ID3D12Resource* frame, D3D12_RESOURCE_STATES state, uint32_t place) noexcept;

	ID3D12Device* device_ = nullptr; // only to be compared. The next one keeps it
	Microsoft::WRL::ComPtr<ID3D12Resource> back_;
	D3D12_RESOURCE_DESC of_{}; // the frames
	uint64_t pair_ = 0u, due_ = 0u, next_ = 0u;
	uint32_t rowBytes_ = 0u, taken_ = 0u, count_ = 0u; // how many of the pair's frames are copied, and of how many generated ones
	bool wants_ = false;
	EvenSteps steps_;
	std::vector<float> light_;
};
