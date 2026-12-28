#pragma once
// XeMFG, with XEMFG_SURFACES: what draws into several targets at once is told of (src/standalone/front/Surfaces.h), for an engine that writes there which
// way its surfaces face. Nothing is called until somebody asks for it. What a function does on the game's list or context isn't followed by the feed.
#include <d3d11.h>
#include <d3d12.h>
#include <atomic>
#include <cstdint>

namespace scene_feed::surfaces_hook
{
// The list's next draws go to these targets, mip 0 of each. One that isn't known is null
inline std::atomic<void (*)(ID3D12Resource* const* targets, uint32_t count) noexcept> bound12{nullptr};
// Before the game's barriers are recorded on a direct list
inline std::atomic<void (*)(ID3D12GraphicsCommandList* list, UINT count, const D3D12_RESOURCE_BARRIER* barriers) noexcept> barriers12{nullptr};
// Before the immediate context gets other targets
inline std::atomic<void (*)(ID3D11DeviceContext* context, UINT count, ID3D11RenderTargetView* const* views) noexcept> bound11{nullptr};
}
