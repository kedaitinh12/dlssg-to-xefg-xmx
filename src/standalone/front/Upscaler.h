#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Super resolution for games that have none: what upscales the picture that the scene feed takes out of the game (Scene.cpp), with the depth,
// the motion vectors and the jitter that go with it. The feed asks an OptiScaler for that, through OptiFgAttach. 64-bit only.
//
// DittoSR is in the standalone. XeSS and FSR come from their makers' dlls, if they are in the folder XeMFG-SR beside it.

#include "../../../third_party/scene_feed/optiscaler_plugin.h"

#include <Windows.h>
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
};
inline constexpr uint32_t kSrs = 4u;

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
std::unique_ptr<SrBackend> MakeFsr(ID3D12Device* device, const OptiUpscale& first, const std::wstring& folder, std::string& why);

class Upscaler
{
public:
	void Open(ID3D12Device* d, std::wstring dlls, Sr wanted) noexcept;
	void Close() noexcept; // the graphics card is through with it
	void Select(Sr wanted) noexcept { asked.store(static_cast<uint32_t>(wanted), std::memory_order_relaxed); }

	// The attach's entry points. context: the Upscaler
	static uint32_t Upscale(void* context, const OptiUpscale* upscale, OptiUpscaleInfo* info);
	static void Release(void* context);

private:
	uint32_t Run(const OptiUpscale& u, std::string& why);
	void Retire() noexcept;

	static constexpr uint32_t kFramesInFlight = 16u; // calls until the graphics card can't be at something any more
	ID3D12Device* device = nullptr; // the feed's, which outlives this
	std::wstring folder;
	std::atomic<uint32_t> asked{ 0u };
	Sr made = Sr::Off;
	std::unique_ptr<SrBackend> backend;
	std::string instead; // why DittoSR runs although another one was asked for
	std::vector<std::pair<std::unique_ptr<SrBackend>, uint64_t>> retired;
	uint64_t calls = 0u;
};

} // namespace xemfg_standalone
