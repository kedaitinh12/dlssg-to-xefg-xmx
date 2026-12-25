#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Super resolution for games that have none: what upscales the picture that the scene feed takes out of the game (Scene.cpp), with the depth,
// the motion vectors and the jitter that go with it. The feed asks an OptiScaler for that, through OptiFgAttach. 64-bit only.
//
// DittoSR is in the standalone. XeSS, FSR and DLSS come from their makers' dlls, if they are in the folder XeMFG-SR beside it, and DLSS on Radeon
// from OpenSR's.

#include "../Dx12.h"

#include "../../../third_party/scene_feed/optiscaler_plugin.h"

#include <Windows.h>
#include <d3d11.h>
#include <d3d12.h>

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace xemfg_standalone
{

enum class Sr : uint32_t // SuperResolution in the ini
{
	Off = 0,
	Ditto = 1,
	Xess = 2,
	Fsr = 3,
	Dlss = 4,
};
inline constexpr uint32_t kSrs = 5u;

inline const char* NameOf(Sr sr) noexcept
{
	return sr == Sr::Off ? "off" : sr == Sr::Ditto ? "DittoSR" : sr == Sr::Xess ? "XeSS" : sr == Sr::Fsr ? "FSR" : "DLSS";
}

class SrBackend
{
public:
	virtual ~SrBackend() = default;
	virtual const char* Name() const noexcept = 0;
	virtual bool Fits(const OptiUpscale& u) const noexcept = 0; // false: these sizes or flags need another one
	// Onto the open list. The textures are left in the states they come in
	virtual uint32_t Record(const OptiUpscale& u, std::string& why) = 0; // OptiUpscaleResult_*
};

// For pictures like this one. nullptr, and why: not here
std::unique_ptr<SrBackend> MakeDittoSr(ID3D12Device* device, const OptiUpscale& first, std::string& why);
std::unique_ptr<SrBackend> MakeXess(ID3D12Device* device, const OptiUpscale& first, const std::wstring& folder, std::string& why);
// folder: or the upscaler's dll itself. sizesChange: the game draws more or fewer pixels from one picture to the next
std::unique_ptr<SrBackend> MakeFsr(ID3D12Device* device, const OptiUpscale& first, const std::wstring& folder, bool sizesChange, std::string& why);
// preset: of the network, as NVIDIA counts them (A is 1). 0: its own choice
std::unique_ptr<SrBackend> MakeDlss(ID3D12Device* device, const OptiUpscale& first, const std::wstring& folder, uint32_t preset, std::string& why);

// Behind any of them, for outputs like this one
class SrSharpener : public SrBackend
{
public:
	virtual void Strength(float share) noexcept = 0; // 0 to 1
};
std::unique_ptr<SrSharpener> MakeSharpener(ID3D12Device* device, const OptiUpscale& first, std::string& why);

// XeSS on a game's own Direct3D 11 device, without the way through Direct3D 12 and back. Intel's libxess_dx11.dll only runs on Intel's graphics
// cards. It works on the immediate context, whose state is the caller's to keep. `u` has the sizes and the rest, not the textures
struct Textures11
{
	ID3D11Resource *color, *depth, *motion, *exposure, *output; // exposure may be null
};
class SrBackend11
{
public:
	virtual ~SrBackend11() = default;
	virtual const char* Name() const noexcept = 0;
	virtual bool Fits(const OptiUpscale& u, bool exposed) const noexcept = 0;
	virtual bool Run(const OptiUpscale& u, const Textures11& t, std::string& why) = 0;
};
std::unique_ptr<SrBackend11> MakeXess11(ID3D11Device* device, const OptiUpscale& first, bool exposed, const std::wstring& folder, std::string& why);

// The textures of a call in the states that an upscaler wants them in, and back
class Borrowed
{
public:
	ID3D12Resource* Take(const OptiFgTexture& t, D3D12_RESOURCE_STATES state) noexcept
	{
		auto* const resource = static_cast<ID3D12Resource*>(t.resource);
		const auto now = static_cast<D3D12_RESOURCE_STATES>(t.state);
		if (resource && (now & state) != state)
			barriers[count++] = Transition(resource, now, state);
		return resource;
	}
	void Begin(ID3D12GraphicsCommandList* list) noexcept
	{
		if (count != 0u)
			list->ResourceBarrier(count, barriers);
	}
	void End(ID3D12GraphicsCommandList* list) noexcept
	{
		for (UINT i = 0u; i < count; ++i)
			std::swap(barriers[i].Transition.StateBefore, barriers[i].Transition.StateAfter);
		Begin(list);
	}

private:
	D3D12_RESOURCE_BARRIER barriers[5]{}; // color, depth, motion, exposure, output
	UINT count = 0u;
};

class Upscaler
{
public:
	void Open(ID3D12Device* d, std::wstring dlls, Sr wanted, uint32_t dlssPreset = 0u, uint32_t sharpness = 0u) noexcept;
	void Close() noexcept; // the graphics card is through with it
	void Select(Sr wanted, uint32_t dlssPreset, uint32_t sharpness) noexcept // 0 to 100
	{
		sharp.store(sharpness, std::memory_order_relaxed);
		preset.store(dlssPreset, std::memory_order_relaxed);
		asked.store(static_cast<uint32_t>(wanted), std::memory_order_relaxed);
	}
	static bool Running() noexcept { return running; } // on this thread, so it isn't the game that calls an upscaler

	// The attach's entry points. context: the Upscaler
	static uint32_t Upscale(void* context, const OptiUpscale* upscale, OptiUpscaleInfo* info);
	static void Release(void* context);

private:
	uint32_t Run(const OptiUpscale& u, std::string& why);
	void Retire(std::unique_ptr<SrBackend> old) noexcept;
	void Sharpen(const OptiUpscale& u);

	static constexpr uint32_t kFramesInFlight = 16u; // calls until the graphics card can't be at something any more
	ID3D12Device* device = nullptr; // the feed's, which outlives this
	std::wstring folder;
	static constexpr uint64_t kPauseMs = 500u; // behind that much time without a picture the ones before have nothing to do with it
	std::atomic<uint32_t> asked{ 0u }, preset{ 0u }, sharp{ 0u };
	static inline thread_local bool running = false;
	Sr made = Sr::Off;
	uint32_t madePreset = 0u;
	uint32_t before[4]{}; // the sizes of the last call
	bool sizesChange = false;
	std::unique_ptr<SrBackend> backend;
	std::unique_ptr<SrSharpener> sharpener;
	bool dull = false;    // no sharpener here
	uint64_t last = 0u;   // GetTickCount64() of the last call
	std::string instead; // why DittoSR runs although another one was asked for
	std::vector<std::pair<std::unique_ptr<SrBackend>, uint64_t>> retired;
	uint64_t calls = 0u;
};

} // namespace xemfg_standalone
