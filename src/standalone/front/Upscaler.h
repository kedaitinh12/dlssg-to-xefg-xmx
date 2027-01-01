#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Super resolution for games that have none: what upscales the picture that the scene feed takes out of the game (Scene.cpp), with the depth,
// the motion vectors and the jitter that go with it. The feed asks an OptiScaler for that, through OptiFgAttach. 64-bit only.
//
// DittoSR is in the standalone. XeSS, FSR and DLSS come from their makers' dlls, if they are in the folder XeMFG-SR beside it, and DLSS on Radeon
// from OpenSR's.

#include "../Dx12.h"
#include "../../ChoiceTrial.h"
#include "../../ssgi/Ssgi.h"

#include "../../../third_party/scene_feed/optiscaler_plugin.h"

#include <Windows.h>
#include <d3d11.h>
#include <d3d12.h>

#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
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

// The formats that a view can't have
inline DXGI_FORMAT ViewFormat(DXGI_FORMAT f) noexcept
{
	switch (f)
	{
	case DXGI_FORMAT_R32G8X24_TYPELESS:
	case DXGI_FORMAT_D32_FLOAT_S8X24_UINT: return DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS;
	case DXGI_FORMAT_R24G8_TYPELESS:
	case DXGI_FORMAT_D24_UNORM_S8_UINT: return DXGI_FORMAT_R24_UNORM_X8_TYPELESS;
	case DXGI_FORMAT_R32_TYPELESS:
	case DXGI_FORMAT_D32_FLOAT: return DXGI_FORMAT_R32_FLOAT;
	case DXGI_FORMAT_R16_TYPELESS:
	case DXGI_FORMAT_D16_UNORM: return DXGI_FORMAT_R16_UNORM;
	case DXGI_FORMAT_R16G16_TYPELESS: return DXGI_FORMAT_R16G16_FLOAT;
	case DXGI_FORMAT_R32G32_TYPELESS: return DXGI_FORMAT_R32G32_FLOAT;
	case DXGI_FORMAT_R16G16B16A16_TYPELESS: return DXGI_FORMAT_R16G16B16A16_FLOAT;
	case DXGI_FORMAT_R10G10B10A2_TYPELESS: return DXGI_FORMAT_R10G10B10A2_UNORM;
	case DXGI_FORMAT_R8G8B8A8_TYPELESS: return DXGI_FORMAT_R8G8B8A8_UNORM;
	case DXGI_FORMAT_B8G8R8A8_TYPELESS: return DXGI_FORMAT_B8G8R8A8_UNORM;
	case DXGI_FORMAT_B8G8R8X8_TYPELESS: return DXGI_FORMAT_B8G8R8X8_UNORM;
	default: return f;
	}
}

// Pictures without the HDR flag that hold more than 0 to 1 all the same
inline bool Float(DXGI_FORMAT f) noexcept
{
	return f == DXGI_FORMAT_R16G16B16A16_FLOAT || f == DXGI_FORMAT_R11G11B10_FLOAT || f == DXGI_FORMAT_R32G32B32A32_FLOAT || f == DXGI_FORMAT_R32G32B32_FLOAT;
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
// shaders: 0: the dlls in the folder, 1: the upscaler in its folder exact, 2: in lossy (FSR 4 for older Radeons, docs/STANDALONE.md)
inline constexpr uint32_t kFsrShaders = 3u;
std::unique_ptr<SrBackend> MakeFsr(ID3D12Device* device, const OptiUpscale& first, const std::wstring& folder, bool sizesChange, std::string& why, uint32_t shaders = 0u);
// preset: of the network, as NVIDIA counts them (A is 1). 0: its own choice
std::unique_ptr<SrBackend> MakeDlss(ID3D12Device* device, const OptiUpscale& first, const std::wstring& folder, uint32_t preset, std::string& why);

// Behind any of them, for outputs like this one
class SrSharpener : public SrBackend
{
public:
	virtual void Strength(float share) noexcept = 0; // 0 to 1
};
// Around any of them, for sizes and outputs like these: UpscalerSteady.cpp
struct SrExtras
{
	bool trails = false; // less of a trail behind what moves fast
	uint32_t steady = 0u; // 0 to 100: fewer dots that blink
	xemfg_ssgi::Choice light; // before it: light and shade between what is on the screen
	bool clean = true; // before all of it: no numbers in the picture that are none, UpscalerClean.cpp
	bool Any() const noexcept { return trails || steady != 0u; } // of UpscalerSteady.cpp's
};
class SrSteadier
{
public:
	virtual ~SrSteadier() = default;
	virtual bool Fits(const OptiUpscale& u) const noexcept = 0;
	virtual void Before(OptiUpscale& u) = 0; // for trails: u gets other motion vectors
	virtual void Behind(const OptiUpscale& u, bool trails, float share) = 0; // u as the game gave it. share: of steady, 0 to 1
	virtual void Next() noexcept = 0; // behind both
};
class SrCleaner
{
public:
	struct Found // since the call before, some calls late
	{
		uint32_t pixels = 0u, vectors = 0u;
	};
	virtual ~SrCleaner() = default;
	virtual bool Fits(const OptiUpscale& u) const noexcept = 0;
	virtual Found Before(OptiUpscale& u) = 0; // u gets another picture and other motion vectors, where theirs can have such numbers
};
std::unique_ptr<SrCleaner> MakeCleaner(ID3D12Device* device, const OptiUpscale& first, std::string& why);
std::unique_ptr<SrSteadier> MakeSteadier(ID3D12Device* device, const OptiUpscale& first, std::string& why);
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
	Upscaler() = default;
	~Upscaler() { Close(); }
	Upscaler(const Upscaler&) = delete;
	Upscaler& operator=(const Upscaler&) = delete;
	// kind: which of DLSS's networks, or which of FSR's shaders
	void Open(ID3D12Device* d, std::wstring dlls, Sr wanted, uint32_t kind = 0u, uint32_t sharpness = 0u, SrExtras extras = {}) noexcept;
	void Close() noexcept; // the graphics card is through with it
	void Select(Sr wanted, uint32_t kind, uint32_t sharpness, SrExtras extras = {}) noexcept // sharpness: 0 to 100
	{
		trails.store(extras.trails, std::memory_order_relaxed);
		steady.store(extras.steady, std::memory_order_relaxed);
		light.store(extras.light.Pack(), std::memory_order_relaxed);
		clean.store(extras.clean, std::memory_order_relaxed);
		sharp.store(sharpness, std::memory_order_relaxed);
		preset.store(kind, std::memory_order_relaxed);
		asked.store(static_cast<uint32_t>(wanted), std::memory_order_relaxed);
		if (trial)
			trial->Wanted(ChoiceOf(wanted, kind));
	}
	static void ProcessEnds() noexcept; // by itself, and not in an upscaler
	static bool Running() noexcept { return running; } // on this thread, so it isn't the game that calls an upscaler

	// The attach's entry points. context: the Upscaler
	static uint32_t Upscale(void* context, const OptiUpscale* upscale, OptiUpscaleInfo* info);
	static void Release(void* context);

private:
	// For ChoiceTrial.h. 0: DittoSR, which is this mod's own
	static uint64_t ChoiceOf(Sr sr, uint32_t kind) noexcept
	{
		return sr == Sr::Off || sr == Sr::Ditto ? 0u : static_cast<uint64_t>(sr) << 32u | (sr == Sr::Xess ? 0u : kind);
	}
	uint32_t Run(const OptiUpscale& u, std::string& why);
	void Retire(std::shared_ptr<void> old) noexcept;
	SrSteadier* Steadier(const OptiUpscale& u, const SrExtras& extras);
	void Clean(OptiUpscale& u);
	void Light(OptiUpscale& u);
	void Sharpen(const OptiUpscale& u);

	static constexpr uint32_t kFramesInFlight = 16u; // calls until the graphics card can't be at something any more
	ID3D12Device* device = nullptr; // the feed's, which outlives this
	std::wstring folder;
	static constexpr uint64_t kPauseMs = 500u; // behind that much time without a picture the ones before have nothing to do with it
	std::atomic<uint32_t> asked{ 0u }, preset{ 0u }, sharp{ 0u }, steady{ 0u };
	std::atomic<uint64_t> light{ 0u };
	std::atomic<bool> trails{ false }, clean{ true };
	static inline thread_local bool running = false;
	Sr made = Sr::Off;
	uint32_t madePreset = 0u;
	uint32_t before[4]{}; // the sizes of the last call
	bool sizesChange = false;
	std::unique_ptr<SrBackend> backend;
	std::unique_ptr<SrSharpener> sharpener;
	std::unique_ptr<SrSteadier> steadier;
	std::unique_ptr<xemfg_ssgi::Ssgi> lamp;
	std::unique_ptr<SrCleaner> cleaner;
	bool asTheyAre = false; // no cleaner here
	uint64_t brokenPictures = 0u, sayAt = 1u;
	bool unlit = false;   // the picture before had no light of the lamp's
	bool dark = false;    // no lamp here
	std::optional<bool> agrees; // the game's own normals and the depth, as was last said
	bool dull = false;    // no sharpener here
	bool shaky = false;   // no steadier here
	uint32_t steadied = 0u, hasty = 0u; // calls since one was made, and how often in a row it didn't last for 30
	uint64_t last = 0u;   // GetTickCount64() of the last call
	std::string instead; // why DittoSR runs although another one was asked for
	choice_trial::Trial* trial = nullptr; // one for each folder, for as long as the process lives
	const char* ended = nullptr; // the one that was asked for, if it ended the last game
	std::vector<std::pair<std::shared_ptr<void>, uint64_t>> retired;
	uint64_t calls = 0u;
};

} // namespace xemfg_standalone
