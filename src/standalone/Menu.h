#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// The standalone menu: this mod's tab (PluginBridge.h) and one with the standalone's own settings, drawn by the host over the frame that it
// is about to show. The front hands it the mouse and the keyboard (Protocol.h).

#include "HostSettings.h"
#include "Protocol.h"

#include <d3d12.h>
#include <wrl/client.h>

#include <cstdint>

struct ImGuiContext;

namespace xemfg_standalone
{

enum class MenuColors
{
	Srgb,
	Pq,    // HDR10
	ScRgb, // half floats, 1.0 is 80 nits
};

class Menu
{
public:
	~Menu() { Stop(); }
	// On the thread that shows the frames, all of it
	bool Draw(ID3D12Device* device, ID3D12CommandQueue* queue, ID3D12GraphicsCommandList* list, D3D12_CPU_DESCRIPTOR_HANDLE target, DXGI_FORMAT format,
		uint32_t width, uint32_t height, MenuColors colors, const Block& block, HostSettings& settings, bool& on, const char* warp) noexcept;
	void Stop() noexcept; // the GPU is done with it

private:
	bool Start(ID3D12Device* device, ID3D12CommandQueue* queue, DXGI_FORMAT format) noexcept;
	void Feed(const Block& block, uint32_t width, uint32_t height) noexcept;
	void Own(const Block& block, HostSettings& settings, bool& on, const char* warp) noexcept;

	ImGuiContext* context = nullptr;
	Microsoft::WRL::ComPtr<ID3D12DescriptorHeap> heap;
	DXGI_FORMAT madeFor = DXGI_FORMAT_UNKNOWN;
	uint32_t taken = 0u; // the inputs that were read
	int64_t last = 0;
	bool failed = false;
};

} // namespace xemfg_standalone
