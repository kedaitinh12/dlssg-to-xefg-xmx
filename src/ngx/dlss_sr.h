#pragma once
// SPDX-License-Identifier: MIT
//
// Copyright (c) 2026 Michael Robles
// From MFG-Unlocker 1.8.1 (github.com/dashdogy/MFG-Unlocker, source/native/dlss_sr.h), without the part that writes into NVIDIA's dll
// (dlss_sr_override.h). Its license is in NOTICE.md.

#include "dlss_sr_policy.h"

#include "../NGX.h"

#include <Windows.h>
#include <d3d12.h>

#include <cstddef>
#include <cstdint>

struct ID3D11DeviceContext;

// DLSS Super Resolution and Ray Reconstruction detection and live preset
// switching on the NGX runtime D3D12, Vulkan and D3D11 routes (see dlss_sr_policy.h).
// What hooks the runtime (nv_dlss.cpp) calls in here for SuperSampling and
// RayReconstruction features only.
namespace dlss_sr
{
// NVIDIA's names for what ../NGX.h declares, and the few that aren't in it
using NVSDK_NGX_Result = NGXResult;
using NVSDK_NGX_Parameter = NGXParameter;
struct NVSDK_NGX_Handle;
enum NVSDK_NGX_Feature : uint32_t { NVSDK_NGX_Feature_SuperSampling = 1, NVSDK_NGX_Feature_RayReconstruction = 13 };
inline constexpr NVSDK_NGX_Result NVSDK_NGX_Result_Success = NGX_SUCCESS;
inline constexpr NVSDK_NGX_Result NVSDK_NGX_Result_Fail = NGX_FAIL;
inline constexpr NVSDK_NGX_Result NVSDK_NGX_Result_FAIL_NotInitialized = NGX_FAIL_NOT_INITIALIZED;
inline constexpr NVSDK_NGX_Result NVSDK_NGX_Result_FAIL_InvalidParameter = NGX_FAIL_INVALID_PARAMETER;

using CreateFn = NVSDK_NGX_Result(__cdecl*)(ID3D12GraphicsCommandList*, NVSDK_NGX_Feature,
    const NVSDK_NGX_Parameter*, NVSDK_NGX_Handle**);
// NVSDK_NGX_VULKAN_CreateFeature (VkCommandBuffer) and _CreateFeature1
// (VkDevice, VkCommandBuffer); the Vulkan handles stay opaque here.
using VkCreateFn = NVSDK_NGX_Result(__cdecl*)(void*, NVSDK_NGX_Feature, const NVSDK_NGX_Parameter*,
    NVSDK_NGX_Handle**);
using VkCreate1Fn = NVSDK_NGX_Result(__cdecl*)(void*, void*, NVSDK_NGX_Feature, const NVSDK_NGX_Parameter*,
    NVSDK_NGX_Handle**);
// NVSDK_NGX_D3D11_CreateFeature.
using D3D11CreateFn = NVSDK_NGX_Result(__cdecl*)(ID3D11DeviceContext*, NVSDK_NGX_Feature,
    const NVSDK_NGX_Parameter*, NVSDK_NGX_Handle**);
using ReleaseFn = NVSDK_NGX_Result(__cdecl*)(NVSDK_NGX_Handle*);

// A runtime route's D3D11 features are tracked under its index plus this: its D3D12 entries can serve something else in
// the same process.
inline constexpr size_t kD3D11Routes = 64;

// One route's Create entries on the game's own recording.
// D3D12 uses `d3d12` with an ID3D12GraphicsCommandList; Vulkan uses `vulkan`
// (CreateFeature) or `vulkan1` (CreateFeature1, with `device`) with a
// VkCommandBuffer; D3D11 uses `d3d11` with the game's ID3D11DeviceContext.
// `api` names the entry of a Create; for an Evaluate it names the API, and the
// re-create enters the entry the game's own Create used.
struct CreateCall
{
    CreateApi api = CreateApi::eD3D12;
    CreateFn d3d12 = nullptr;
    VkCreateFn vulkan = nullptr;
    VkCreate1Fn vulkan1 = nullptr;
    void* device = nullptr;
    void* command = nullptr;
    D3D11CreateFn d3d11 = nullptr;
};
using LogCallback = void (*)(const wchar_t*);
// Installs the NvAPI DRS read hook for the game's D3D12 device (null on
// Vulkan, whose VkPhysicalDevice already selected the GPU); true once it is in place.
using DrsHookInstaller = bool (*)(ID3D12Device* device) noexcept;

// SR: 0 = game/driver, 10..13 = presets J..M. RR: 0 = game/driver, 4..6 =
// presets D..F. Any other value selects 0.
void SetRequested(uint32_t preset) noexcept;
uint32_t Requested() noexcept;
void SetRequestedRr(uint32_t preset) noexcept;
uint32_t RequestedRr() noexcept;
uint32_t RequestedFor(Kind kind) noexcept;
// Reads the saved selections when NGX or a Create comes before the control
// worker published them. Called at most until SetRequested* runs, outside every lock.
using InitialSelectionLoader = uint32_t (*)() noexcept;
void SetInitialSelectionLoader(InitialSelectionLoader loader) noexcept;
void SetInitialRrSelectionLoader(InitialSelectionLoader loader) noexcept;
void SetLogCallback(LogCallback callback) noexcept;
void SetDrsHookInstaller(DrsHookInstaller installer) noexcept;

// The providers read their DRS preset keys when NGX initializes them, so the
// read hook must be in place before NVSDK_NGX_D3D12_Init: call this from that
// boundary with the game's device (Creates call it again, for a later NGX
// initialization). Idempotent; outside every lock.
void PrepareForDevice(ID3D12Device* device) noexcept;
// The same before NVSDK_NGX_VULKAN_Init*, once the host's verified
// VkPhysicalDevice has selected the GPU family (the installer gets no device).
void PrepareForVulkan() noexcept;

// Any SR/RR feature or replaced handle is tracked (cheap, lock-free).
bool Active() noexcept;

constexpr bool Handles(NVSDK_NGX_Feature feature) noexcept
{
    return feature == NVSDK_NGX_Feature_SuperSampling || feature == NVSDK_NGX_Feature_RayReconstruction;
}

// A runtime-route Create of SR or RR through `call` (its entry and recording).
NVSDK_NGX_Result Create(size_t route, const CreateCall& call, NVSDK_NGX_Feature feature,
    const NVSDK_NGX_Parameter* parameters, NVSDK_NGX_Handle** output) noexcept;

// The handle a runtime-route Evaluate passes on: the game's own, or the
// feature of ours that replaced it. May re-create (with the route's own
// Create of the game's entry, on this Evaluate's command list or buffer) or
// release due replaced handles (with this API's own Release) first, on the
// calling render thread. Untracked handles come back unchanged.
const NVSDK_NGX_Handle* Evaluate(size_t route, const CreateCall& create, ReleaseFn release,
    const NVSDK_NGX_Handle* handle, const NVSDK_NGX_Parameter* parameters) noexcept;

// The D3D12 forms of Create and Evaluate.
inline NVSDK_NGX_Result Create(size_t route, CreateFn original, ID3D12GraphicsCommandList* command,
    NVSDK_NGX_Feature feature, const NVSDK_NGX_Parameter* parameters, NVSDK_NGX_Handle** output) noexcept
{
    CreateCall call{};
    call.d3d12 = original;
    call.command = command;
    return Create(route, call, feature, parameters, output);
}
inline const NVSDK_NGX_Handle* Evaluate(size_t route, CreateFn create, ReleaseFn release,
    ID3D12GraphicsCommandList* command, const NVSDK_NGX_Handle* handle,
    const NVSDK_NGX_Parameter* parameters) noexcept
{
    CreateCall call{};
    call.d3d12 = create;
    call.command = command;
    return Evaluate(route, call, release, handle, parameters);
}

// Around the game's own runtime-route Release: our replacements go first.
void BeforeRelease(size_t route, ReleaseFn release, NVSDK_NGX_Handle* handle) noexcept;
void AfterRelease(size_t route, NVSDK_NGX_Handle* handle, NVSDK_NGX_Result result) noexcept;

// NvAPI DRS_GetSetting filter for the SR and RR preset keys, after the driver
// answered. Acts only on reads made by an NGX feature provider (a module that
// exports NVSDK_NGX_GetSnippetVersion); returns the result the caller receives.
int32_t FilterDrsRead(uint32_t id, int32_t result, dlssg_preset::Setting* setting, bool writable,
    HMODULE caller) noexcept;

// One provider's DRS preset read per session: seen, the driver's (NVIDIA app)
// value, answered "not set" because a preset was selected, and whether that
// value fixes the preset.
struct DrsView
{
    bool observed = false;
    bool driverValueValid = false;
    uint32_t driverValue = 0;
    bool suppressed = false;
    bool fixedByDriver = false;
    uint64_t reads = 0;
    uint64_t suppressedReads = 0;
};

struct Snapshot
{
    uint32_t requested = 0;
    uint32_t requestedRr = 0;
    bool detected = false;
    bool rrDetected = false;
    bool running = false;
    bool rayReconstructionRunning = false;
    Counters counters{};
    FeatureView primary{};
    FeatureView rrPrimary{};
    DrsView sr{};
    DrsView rr{};
    // SR/RR preset key reads left alone because they came from no NGX provider
    // or the buffer was not owned.
    uint64_t drsNotProvider = 0;
    uint64_t drsNotWritable = 0;
    // Game Creates DLSS refused with our preset and accepted with the game's own.
    uint64_t createRetries = 0;
};
Snapshot Read() noexcept;

#if defined(XEFG_DLSS_SR_TESTING)
namespace testing
{
using Clock = uint64_t (*)() noexcept;
void SetClock(Clock clock) noexcept;
using ProviderCheck = bool (*)(HMODULE) noexcept;
void SetProviderCheck(ProviderCheck check) noexcept;
void Reset() noexcept;
}
#endif
}
