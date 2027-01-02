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
#include <optional>
#include <string>
#include <utility>

struct ImGuiContext;

namespace xemfg_standalone
{

enum class MenuColors
{
	Srgb,
	Pq,    // HDR10
	ScRgb, // half floats, 1.0 is 80 nits
};

// What the host has to say
struct MenuNews
{
	bool open = false;            // the menu itself. Without it only the notice is drawn
	const char* notice = nullptr; // a line on the screen
	const char* warp = nullptr;   // Frame Warp's state
	bool tooMuch = false;         // the graphics card can't keep up
	float easedTo = 0.0f;         // pictures a second that the game is held to, to give it room. 0: it isn't
	const char* evenSteps = nullptr; // why a steady rate isn't possible
	bool byItself = false;           // the game reaches the steady rate alone, so no frames are made
	bool standsIn = false;           // Frayxel makes the frames because XeFG can't
	uint64_t repeated = 0u;       // pictures that were left out
	const char* table = nullptr;  // the measurements, in a corner of the screen
	const char* file = "";        // that they're written to
	const char* latency = nullptr; // what the latency test says
	bool testing = false;          // it is at work
	bool recording = false;        // "Record a test" is (TestRunPolicy.h)
	bool radeon = false;           // whose driver can be told of the generated frames
	bool twoCards = false;         // the frames are made on another card than the game's
	float acrossMs = 0.0f;         // and this is how long a picture needs to get out of the game's
	const class MenuPad* pad = nullptr; // the gamepad, for the menu itself
};

class Menu
{
public:
	~Menu() { Stop(); }
	// On the thread that shows the frames, all of it
	bool Draw(ID3D12Device* device, ID3D12CommandQueue* queue, ID3D12GraphicsCommandList* list, D3D12_CPU_DESCRIPTOR_HANDLE target, DXGI_FORMAT format,
		uint32_t width, uint32_t height, MenuColors colors, const Block& block, HostSettings& settings, bool& on, const MenuNews& news) noexcept;
	bool WantsLatency() noexcept { return std::exchange(wantsLatency, false); } // its button was pressed
	bool WantsTest() noexcept { return std::exchange(wantsTest, false); }
	void Stop() noexcept; // the GPU is done with it

private:
	bool Start(ID3D12Device* device, ID3D12CommandQueue* queue, DXGI_FORMAT format) noexcept;
	void Feed(const Block& block, uint32_t width, uint32_t height) noexcept;
	void Own(const Block& block, HostSettings& settings, bool& on, const MenuNews& news) noexcept;

	ImGuiContext* context = nullptr;
	Microsoft::WRL::ComPtr<ID3D12DescriptorHeap> heap;
	DXGI_FORMAT madeFor = DXGI_FORMAT_UNKNOWN;
	uint32_t taken = 0u; // the inputs that were read
	int64_t last = 0;
	std::optional<std::string> fontFor; // the language that the font was picked for
	bool failed = false, wantsLatency = false, wantsTest = false;
};

} // namespace xemfg_standalone
